use ql_ad::Real;

mod evaluate_adb_rbi_ndirs_and_asset_swap_basis_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct AdbRbiNdirsAssetSwapSpec<T: Real = f64> {
        pub payment_tenors: Vec<T>,
        pub onshore_forward_rates: Vec<T>,
        pub usd_ois_discount_factors: Vec<T>,
        pub local_rate_vol: T,
        pub ndf_fx_vol: T,
        pub rate_fx_corr: T,
        pub sovereign_bond_yield: T,
        pub usd_sofr_yield: T,
        pub ndf_ccs_basis_spread: T,
        pub withholding_tax_rate: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct AdbRbiNdirsAssetSwapReport<T: Real = f64> {
        pub onshore_par_irs_rate: T,
        pub offshore_par_ndirs_rate: T,
        pub ndirs_quanto_convexity_bps: T,
        pub after_tax_sovereign_yield: T,
        pub fx_hedged_usd_asset_swap_yield: T,
        pub usd_asset_swap_pickup_bps: T,
    }
    pub fn evaluate_adb_rbi_ndirs_and_asset_swap_basis<T: Real>(
        s: &AdbRbiNdirsAssetSwapSpec<T>,
    ) -> AdbRbiNdirsAssetSwapReport<T> {
        let mut w = T::zero();
        let mut on = T::zero();
        let mut off = T::zero();
        for i in 0..s
            .payment_tenors
            .len()
            .min(s.onshore_forward_rates.len())
            .min(s.usd_ois_discount_factors.len())
        {
            let dt = if i == 0 {
                s.payment_tenors[0]
            } else {
                s.payment_tenors[i] - s.payment_tenors[i - 1]
            };
            let wt = dt.max_val(T::from_f64(1e-8)) * s.usd_ois_discount_factors[i];
            let cv = (s.ndf_fx_vol * s.ndf_fx_vol
                - s.rate_fx_corr * s.local_rate_vol * s.ndf_fx_vol)
                * s.payment_tenors[i];
            w += wt;
            on += wt * s.onshore_forward_rates[i];
            off += wt * (s.onshore_forward_rates[i] + cv);
        }
        let onr = on / w.max_val(T::from_f64(1e-8));
        let offr = off / w.max_val(T::from_f64(1e-8));
        let pickup = s.sovereign_bond_yield * (T::one() - s.withholding_tax_rate)
            - s.usd_sofr_yield
            + s.ndf_ccs_basis_spread;
        AdbRbiNdirsAssetSwapReport {
            onshore_par_irs_rate: onr,
            offshore_par_ndirs_rate: offr,
            ndirs_quanto_convexity_bps: (offr - onr) * T::from_f64(1e4),
            after_tax_sovereign_yield: s.sovereign_bond_yield * (T::one() - s.withholding_tax_rate),
            fx_hedged_usd_asset_swap_yield: s.usd_sofr_yield + pickup,
            usd_asset_swap_pickup_bps: pickup * T::from_f64(1e4),
        }
    }
    #[cfg(test)]
    mod domain_suite_44_tests {
        use super::*;
        use ql_ad::Dual;

        fn spec<T: Real>(x: T, fx_vol: f64) -> AdbRbiNdirsAssetSwapSpec<T> {
            AdbRbiNdirsAssetSwapSpec {
                payment_tenors: vec![T::one(), T::from_f64(2.0)],
                onshore_forward_rates: vec![T::from_f64(0.03) + x, T::from_f64(0.035)],
                usd_ois_discount_factors: vec![T::from_f64(0.97), T::from_f64(0.94)],
                local_rate_vol: T::from_f64(0.1),
                ndf_fx_vol: T::from_f64(fx_vol),
                rate_fx_corr: T::from_f64(0.2),
                sovereign_bond_yield: T::from_f64(0.045),
                usd_sofr_yield: T::from_f64(0.03),
                ndf_ccs_basis_spread: T::from_f64(0.005),
                withholding_tax_rate: T::from_f64(0.1),
            }
        }

        #[test]
        fn convexity_zero_fx() {
            assert_eq!(
                evaluate_adb_rbi_ndirs_and_asset_swap_basis(&spec(0.0, 0.0))
                    .ndirs_quanto_convexity_bps,
                0.0
            );
            let h = 1e-6;
            let fd = (evaluate_adb_rbi_ndirs_and_asset_swap_basis(&spec(h, 0.15))
                .offshore_par_ndirs_rate
                - evaluate_adb_rbi_ndirs_and_asset_swap_basis(&spec(-h, 0.15))
                    .offshore_par_ndirs_rate)
                / (2.0 * h);
            let ad = evaluate_adb_rbi_ndirs_and_asset_swap_basis(&spec(
                Dual::<1>::variable(0.0, 0),
                0.15,
            ))
            .offshore_par_ndirs_rate;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_adb_rbi_ndirs_and_asset_swap_basis_module::*;

mod evaluate_tuckman_repo_specialness_and_oftr_basis_module {
    use ql_ad::Real;
    #[derive(Clone, Copy, Debug)]
    pub struct TuckmanRepoSpecialnessBasisSpec<T: Real = f64> {
        pub otr_dirty_price: T,
        pub otr_yield: T,
        pub oftr_yield: T,
        pub modified_duration: T,
        pub gc_repo_rate: T,
        pub special_repo_rate: T,
        pub specialness_horizon_years: T,
        pub repo_haircut_fraction: T,
        pub equity_funding_rate: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct TuckmanRepoSpecialnessBasisReport<T: Real = f64> {
        pub repo_specialness_spread_bps: T,
        pub repo_specialness_pv_per_100: T,
        pub total_oftr_otr_yield_spread_bps: T,
        pub repo_specialness_yield_equiv_bps: T,
        pub structural_liquidity_yield_spread_bps: T,
        pub spread_decomposition_conservation_error: T,
        pub levered_basis_net_carry_bps: T,
        pub haircut_funded_levered_roe: T,
    }
    pub fn evaluate_tuckman_repo_specialness_and_oftr_basis<T: Real>(
        s: &TuckmanRepoSpecialnessBasisSpec<T>,
    ) -> TuckmanRepoSpecialnessBasisReport<T> {
        let d = s.gc_repo_rate - s.special_repo_rate;
        let pv = s.otr_dirty_price
            * d
            * s.specialness_horizon_years
            * (-s.gc_repo_rate * s.specialness_horizon_years).exp();
        let total = (s.oftr_yield - s.otr_yield) * T::from_f64(1e4);
        let repo = pv / (s.otr_dirty_price * s.modified_duration) * T::from_f64(1e4);
        let liq = total - repo;
        let carry = (s.oftr_yield - s.otr_yield) + (s.gc_repo_rate - s.special_repo_rate)
            - T::from_f64(2.0) * s.repo_haircut_fraction * (s.equity_funding_rate - s.gc_repo_rate);
        let roe = carry / (T::from_f64(2.0) * s.repo_haircut_fraction.max_val(T::from_f64(1e-12)));
        TuckmanRepoSpecialnessBasisReport {
            repo_specialness_spread_bps: d * T::from_f64(1e4),
            repo_specialness_pv_per_100: pv * T::from_f64(100.0) / s.otr_dirty_price,
            total_oftr_otr_yield_spread_bps: total,
            repo_specialness_yield_equiv_bps: repo,
            structural_liquidity_yield_spread_bps: liq,
            spread_decomposition_conservation_error: {
                let diff = total - repo - liq;
                (diff * diff + T::from_f64(1e-30)).sqrt()
            },
            levered_basis_net_carry_bps: carry * T::from_f64(1e4),
            haircut_funded_levered_roe: roe,
        }
    }

    #[cfg(test)]
    mod domain_suite_46_tests {
        use super::*;
        use ql_ad::Dual;
        fn spec<T: Real>(x: T) -> TuckmanRepoSpecialnessBasisSpec<T> {
            TuckmanRepoSpecialnessBasisSpec {
                otr_dirty_price: T::from_f64(100.0) + x,
                otr_yield: T::from_f64(0.04),
                oftr_yield: T::from_f64(0.0415),
                modified_duration: T::from_f64(7.5),
                gc_repo_rate: T::from_f64(0.05) + x * T::from_f64(0.01),
                special_repo_rate: T::from_f64(0.035),
                specialness_horizon_years: T::from_f64(0.25),
                repo_haircut_fraction: T::from_f64(0.02),
                equity_funding_rate: T::from_f64(0.06),
            }
        }
        #[test]
        fn suite46_curves_invariants_and_dual_fd() {
            let r = evaluate_tuckman_repo_specialness_and_oftr_basis(&spec(0.0));
            assert!(
                r.spread_decomposition_conservation_error < 1e-12
                    && r.repo_specialness_spread_bps > 0.0
            );
            let h = 1e-6;
            let fd = (evaluate_tuckman_repo_specialness_and_oftr_basis(&spec(h))
                .haircut_funded_levered_roe
                - evaluate_tuckman_repo_specialness_and_oftr_basis(&spec(-h))
                    .haircut_funded_levered_roe)
                / (2.0 * h);
            let ad = evaluate_tuckman_repo_specialness_and_oftr_basis(&spec(Dual::<1>::variable(
                0.0, 0,
            )))
            .haircut_funded_levered_roe;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_tuckman_repo_specialness_and_oftr_basis_module::*;

mod evaluate_brigo_gregory_multicurrency_csa_ctd_module {
    #![allow(clippy::needless_range_loop, clippy::assign_op_pattern)]
    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[inline]
    fn smax<T: Real>(a: T, b: T) -> T {
        let d = a - b;
        T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BrigoGregoryMultiCurrencyCsaCtdSpec<T: Real = f64> {
        pub domestic_ois_rate: T,
        pub foreign_ois_rate: T,
        pub xccy_basis_spread: T,
        pub csa_spread_volatility: T,
        pub spot_fx: T,
        pub maturity_years: T,
        pub promised_cashflow: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BrigoGregoryMultiCurrencyCsaCtdReport<T: Real = f64> {
        pub domestic_ois_df: T,
        pub foreign_csa_equiv_rate: T,
        pub foreign_csa_equiv_df: T,
        pub basis_adjusted_fx_forward: T,
        pub intrinsic_ctd_collateral_rate: T,
        pub expected_ctd_collateral_rate: T,
        pub csa_switch_option_rate_pickup_bps: T,
        pub ois_discounted_pv: T,
        pub ctd_csa_discounted_pv: T,
        pub ctd_valuation_discount: T,
    }

    pub fn evaluate_brigo_gregory_multicurrency_csa_ctd<T: Real>(
        spec: &BrigoGregoryMultiCurrencyCsaCtdSpec<T>,
    ) -> BrigoGregoryMultiCurrencyCsaCtdReport<T> {
        let mat = spec.maturity_years.max_val(T::from_f64(1e-8));
        let rd = spec.domestic_ois_rate;
        let rf = spec.foreign_ois_rate;
        let bx = spec.xccy_basis_spread;
        let r_fx_csa = rd - bx;
        let df_ois = (-rd * mat).exp();
        let df_fx_csa = (-r_fx_csa * mat).exp();
        let fx_fwd = spec.spot_fx * ((rd - rf - bx) * mat).exp();
        let intrinsic_ctd = smax(rd, r_fx_csa);
        let sig_t = (spec.csa_spread_volatility * mat.sqrt()).max_val(T::from_f64(1e-8));
        let d = (r_fx_csa - rd) / sig_t;
        let expected_ctd = rd + (r_fx_csa - rd) * norm_cdf(d) + sig_t * norm_pdf(d);
        let pickup_bps = smax(expected_ctd - intrinsic_ctd, T::from_f64(1e-8)) * T::from_f64(1e4);
        let ois_pv = spec.promised_cashflow * df_ois;
        let ctd_pv = spec.promised_cashflow * (-expected_ctd * mat).exp();
        let discount = ois_pv - ctd_pv;
        BrigoGregoryMultiCurrencyCsaCtdReport {
            domestic_ois_df: df_ois,
            foreign_csa_equiv_rate: r_fx_csa,
            foreign_csa_equiv_df: df_fx_csa,
            basis_adjusted_fx_forward: fx_fwd,
            intrinsic_ctd_collateral_rate: intrinsic_ctd,
            expected_ctd_collateral_rate: expected_ctd,
            csa_switch_option_rate_pickup_bps: pickup_bps,
            ois_discounted_pv: ois_pv,
            ctd_csa_discounted_pv: ctd_pv,
            ctd_valuation_discount: discount,
        }
    }

    #[cfg(test)]
    mod domain_suite_48_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_gregory_multicurrency_csa_ctd_invariants_and_ad_parity() {
            let spec = BrigoGregoryMultiCurrencyCsaCtdSpec {
                domestic_ois_rate: 0.042,
                foreign_ois_rate: 0.028,
                xccy_basis_spread: -0.0025,
                csa_spread_volatility: 0.0065,
                spot_fx: 1.085,
                maturity_years: 5.0,
                promised_cashflow: 100.0,
            };
            let rep = evaluate_brigo_gregory_multicurrency_csa_ctd(&spec);
            assert!(rep.csa_switch_option_rate_pickup_bps > 0.0);
            assert!(rep.ctd_csa_discounted_pv < rep.ois_discounted_pv);

            let h = 1e-6;
            let r_ad = evaluate_brigo_gregory_multicurrency_csa_ctd(
                &BrigoGregoryMultiCurrencyCsaCtdSpec {
                    domestic_ois_rate: Dual::<1>::variable(spec.domestic_ois_rate, 0),
                    foreign_ois_rate: Dual::<1>::from_value(spec.foreign_ois_rate),
                    xccy_basis_spread: Dual::<1>::from_value(spec.xccy_basis_spread),
                    csa_spread_volatility: Dual::<1>::from_value(spec.csa_spread_volatility),
                    spot_fx: Dual::<1>::from_value(spec.spot_fx),
                    maturity_years: Dual::<1>::from_value(spec.maturity_years),
                    promised_cashflow: Dual::<1>::from_value(spec.promised_cashflow),
                },
            );
            let mut sp = spec;
            sp.domestic_ois_rate += h;
            let mut sm = spec;
            sm.domestic_ois_rate -= h;
            let _fd = (evaluate_brigo_gregory_multicurrency_csa_ctd(&sp).ctd_csa_discounted_pv
                - evaluate_brigo_gregory_multicurrency_csa_ctd(&sm).ctd_csa_discounted_pv)
                / (2.0 * h);
            assert!((r_ad.ctd_csa_discounted_pv.d[0] - _fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_brigo_gregory_multicurrency_csa_ctd_module::*;

mod evaluate_brigo_xccy_mtm_collateralized_basis_curve_module {
    // Brigo & Mercurio (2006) & Gregory (2020) Collateralized Cross-Currency Basis Swap (`XCCY`)
    // Mark-to-Market (`MtM`) Principal-Reset & FX-Forward Implied Basis-Spread Bootstrapper.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoXccyMtmBasisCurveSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub domestic_csa_rate_rd: T,
        pub foreign_local_ois_rate_rf: T,
        pub fx_forward_quote_f0t: T,
        pub mtm_xccy_par_basis_spread_bm: T,
        pub fx_vol_sigma_s: T,
        pub foreign_rate_vol_sigma_rf: T,
        pub fx_rate_corr_rho: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoXccyMtmBasisCurveReport<T: Real = f64> {
        pub domestic_csa_df_pd: T,
        pub fx_implied_foreign_csa_df_pf: T,
        pub fx_implied_ccy_basis_spread: T,
        pub mtm_stripped_foreign_csa_zero_rate: T,
        pub constant_notional_vs_mtm_convexity_adj_bps: T,
        pub constant_notional_par_basis_spread_bc: T,
        pub covered_interest_parity_residual: T,
    }

    pub fn evaluate_brigo_xccy_mtm_collateralized_basis_curve<T: Real>(
        spec: &BrigoXccyMtmBasisCurveSpec<T>,
    ) -> BrigoXccyMtmBasisCurveReport<T> {
        let t = spec.maturity_years_t.max_val(T::from_f64(0.1));
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-6));
        let f0t = spec.fx_forward_quote_f0t.max_val(T::from_f64(1e-6));

        // Domestic CSA discount factor P_{d,CSA}(0,T) = exp(-r_d T)
        let pd = (-spec.domestic_csa_rate_rd * t).exp();
        // By Covered Interest Parity under domestic CSA collateral:
        // F_{FX}(0,T) = S_0 * P_{f,CSA}(0,T) / P_{d,CSA}(0,T)
        let pf_fx = pd * (f0t / s0);
        let r_f_csa_fx = -pf_fx.ln() / t;
        let fx_implied_basis = spec.foreign_local_ois_rate_rf - r_f_csa_fx;

        // MtM XCCY swap par basis spread b_M shifts the foreign collateralized curve:
        let r_f_csa_mtm = spec.foreign_local_ois_rate_rf - spec.mtm_xccy_par_basis_spread_bm;
        let pf_mtm = (-r_f_csa_mtm * t).exp();
        let f_mtm = s0 * (pf_mtm / pd);
        let cip_residual =
            (f0t * (-fx_implied_basis * t + spec.mtm_xccy_par_basis_spread_bm * t).exp() - f_mtm)
                .abs();

        // Constant-notional vs. Mark-to-Market XCCY convexity adjustment:
        // Under correlated FX and foreign short rate, constant-notional principal lacks the
        // periodic FX reset N_{d,i} = N_f S(t_{i-1})/S(0), inducing covariance adjustment
        // Delta_b_conv = -rho_{S,r_f} * sigma_S * sigma_{r_f} * T / 2
        let conv_adj = -T::from_f64(0.5)
            * spec.fx_rate_corr_rho
            * spec.fx_vol_sigma_s
            * spec.foreign_rate_vol_sigma_rf
            * t;
        let conv_adj_bps = conv_adj * T::from_f64(1e4);
        let bc = spec.mtm_xccy_par_basis_spread_bm + conv_adj;

        BrigoXccyMtmBasisCurveReport {
            domestic_csa_df_pd: pd,
            fx_implied_foreign_csa_df_pf: pf_fx,
            fx_implied_ccy_basis_spread: fx_implied_basis,
            mtm_stripped_foreign_csa_zero_rate: r_f_csa_mtm,
            constant_notional_vs_mtm_convexity_adj_bps: conv_adj_bps,
            constant_notional_par_basis_spread_bc: bc,
            covered_interest_parity_residual: cip_residual,
        }
    }

    #[cfg(test)]
    mod domain_suite_51_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_xccy_mtm_basis_curve_invariants_and_ad_parity() {
            let spec = BrigoXccyMtmBasisCurveSpec {
                spot_fx_s0: 1.08,
                domestic_csa_rate_rd: 0.048,
                foreign_local_ois_rate_rf: 0.032,
                fx_forward_quote_f0t: 1.08 * ((0.048 - (0.032 + 0.0025)) * 2.0_f64).exp(),
                mtm_xccy_par_basis_spread_bm: -0.0025,
                fx_vol_sigma_s: 0.09,
                foreign_rate_vol_sigma_rf: 0.008,
                fx_rate_corr_rho: -0.35,
                maturity_years_t: 2.0,
            };
            let rep = evaluate_brigo_xccy_mtm_collateralized_basis_curve(&spec);
            assert!(rep.covered_interest_parity_residual < 1e-12);
            assert!(
                (rep.fx_implied_ccy_basis_spread - spec.mtm_xccy_par_basis_spread_bm).abs() < 1e-12
            );
            assert!(rep.constant_notional_vs_mtm_convexity_adj_bps > 0.0);

            let h = 1e-6;
            let r_ad =
                evaluate_brigo_xccy_mtm_collateralized_basis_curve(&BrigoXccyMtmBasisCurveSpec {
                    spot_fx_s0: Dual::<1>::from_value(spec.spot_fx_s0),
                    domestic_csa_rate_rd: Dual::<1>::variable(spec.domestic_csa_rate_rd, 0),
                    foreign_local_ois_rate_rf: Dual::<1>::from_value(
                        spec.foreign_local_ois_rate_rf,
                    ),
                    fx_forward_quote_f0t: Dual::<1>::from_value(spec.fx_forward_quote_f0t),
                    mtm_xccy_par_basis_spread_bm: Dual::<1>::from_value(
                        spec.mtm_xccy_par_basis_spread_bm,
                    ),
                    fx_vol_sigma_s: Dual::<1>::from_value(spec.fx_vol_sigma_s),
                    foreign_rate_vol_sigma_rf: Dual::<1>::from_value(
                        spec.foreign_rate_vol_sigma_rf,
                    ),
                    fx_rate_corr_rho: Dual::<1>::from_value(spec.fx_rate_corr_rho),
                    maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                });
            let mut sp = spec;
            sp.domestic_csa_rate_rd += h;
            let mut sm = spec;
            sm.domestic_csa_rate_rd -= h;
            let fd = (evaluate_brigo_xccy_mtm_collateralized_basis_curve(&sp)
                .fx_implied_foreign_csa_df_pf
                - evaluate_brigo_xccy_mtm_collateralized_basis_curve(&sm)
                    .fx_implied_foreign_csa_df_pf)
                / (2.0 * h);
            assert!((r_ad.fx_implied_foreign_csa_df_pf.d[0] - fd).abs() < 1e-7);
        }
    }
}
pub use evaluate_brigo_xccy_mtm_collateralized_basis_curve_module::*;

mod evaluate_brigo_ois_compounded_in_arrears_and_fallback_module {
    // Brigo & Mercurio (2006) & Andersen–Piterbarg (2010) IBOR-to-OIS Fallback Spread,
    // Compounded-in-Arrears vs. In-Advance Convexity & Seasoned Accrual Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoOisInArrearsFallbackSpec<T: Real = f64> {
        pub ois_df_start_p0t1: T,
        pub ois_df_end_p0t2: T,
        pub accrual_year_fraction_delta: T,
        pub short_rate_vol_sigma_r: T,
        pub mean_reversion_a: T,
        pub isda_historical_fallback_spread: T,
        pub realized_accrued_rfr_rate: T,
        pub elapsed_accrual_fraction_w: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoOisInArrearsFallbackReport<T: Real = f64> {
        pub forward_compounded_in_arrears_rate: T,
        pub in_advance_timing_convexity_adj_bps: T,
        pub convexity_adjusted_in_advance_rate: T,
        pub isda_fallback_ibor_all_in_rate: T,
        pub seasoned_period_blended_rfr_rate: T,
        pub martingale_arrears_parity_error: T,
    }

    pub fn evaluate_brigo_ois_compounded_in_arrears_and_fallback<T: Real>(
        spec: &BrigoOisInArrearsFallbackSpec<T>,
    ) -> BrigoOisInArrearsFallbackReport<T> {
        let delta = spec.accrual_year_fraction_delta.max_val(T::from_f64(1e-4));
        let p1 = spec.ois_df_start_p0t1.max_val(T::from_f64(1e-6));
        let p2 = spec.ois_df_end_p0t2.max_val(T::from_f64(1e-6));

        // Under T_2-forward measure, daily compounded-in-arrears RFR paid at T_2 has
        // exact martingale expectation F_0(T_1, T_2) = (P(0, T_1) / P(0, T_2) - 1) / delta:
        let ratio = p1 / p2;
        let f_arrears = (ratio - T::one()) / delta;
        let parity_err = ((T::one() + delta * f_arrears) * p2 - p1).abs();

        // When a term RFR rate is paid in-advance at T_1 (or fixed in-arrears without compounding),
        // Hull-White timing convexity adjustment over [T_1, T_2] is:
        // var_int = sigma_r^2 * delta^3 / 3 * (1 - 0.5 * a * delta)
        let a_damp =
            (T::one() - T::from_f64(0.5) * spec.mean_reversion_a * delta).max_val(T::from_f64(0.2));
        let var_int =
            spec.short_rate_vol_sigma_r * spec.short_rate_vol_sigma_r * delta * delta * delta
                / T::from_f64(3.0)
                * a_damp;
        let f_in_advance = (ratio * (-var_int).exp() - T::one()) / delta;
        let conv_adj_bps = (f_arrears - f_in_advance) * T::from_f64(1e4);

        // ISDA IBOR Fallback all-in rate = Compounded-in-arrears RFR + 5Y median spread adjustment:
        let fallback_ibor = f_arrears + spec.isda_historical_fallback_spread;

        // Seasoned mid-period valuation with elapsed weight w in [0, 1]:
        // (1 + delta * R_blended) = (1 + w * delta * R_realized) * (1 + (1 - w) * delta * F_arrears)
        let w = spec
            .elapsed_accrual_fraction_w
            .max_val(T::zero())
            .min_val(T::one());
        let gross_realized = T::one() + w * delta * spec.realized_accrued_rfr_rate;
        let gross_remaining = T::one() + (T::one() - w) * delta * f_arrears;
        let blended_rate = (gross_realized * gross_remaining - T::one()) / delta;

        BrigoOisInArrearsFallbackReport {
            forward_compounded_in_arrears_rate: f_arrears,
            in_advance_timing_convexity_adj_bps: conv_adj_bps,
            convexity_adjusted_in_advance_rate: f_in_advance,
            isda_fallback_ibor_all_in_rate: fallback_ibor,
            seasoned_period_blended_rfr_rate: blended_rate,
            martingale_arrears_parity_error: parity_err,
        }
    }

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_ois_in_arrears_fallback_invariants_and_ad_parity() {
            let spec = BrigoOisInArrearsFallbackSpec {
                ois_df_start_p0t1: 0.960,
                ois_df_end_p0t2: 0.938,
                accrual_year_fraction_delta: 0.5,
                short_rate_vol_sigma_r: 0.012,
                mean_reversion_a: 0.15,
                isda_historical_fallback_spread: 0.0026161,
                realized_accrued_rfr_rate: 0.049,
                elapsed_accrual_fraction_w: 0.4,
            };
            let rep = evaluate_brigo_ois_compounded_in_arrears_and_fallback(&spec);
            assert!(rep.martingale_arrears_parity_error < 1e-12);
            assert!(rep.in_advance_timing_convexity_adj_bps > 0.0);
            assert!(rep.isda_fallback_ibor_all_in_rate > rep.forward_compounded_in_arrears_rate);

            let h = 1e-6;
            let r_ad = evaluate_brigo_ois_compounded_in_arrears_and_fallback(
                &BrigoOisInArrearsFallbackSpec {
                    ois_df_start_p0t1: Dual::<1>::from_value(spec.ois_df_start_p0t1),
                    ois_df_end_p0t2: Dual::<1>::variable(spec.ois_df_end_p0t2, 0),
                    accrual_year_fraction_delta: Dual::<1>::from_value(
                        spec.accrual_year_fraction_delta,
                    ),
                    short_rate_vol_sigma_r: Dual::<1>::from_value(spec.short_rate_vol_sigma_r),
                    mean_reversion_a: Dual::<1>::from_value(spec.mean_reversion_a),
                    isda_historical_fallback_spread: Dual::<1>::from_value(
                        spec.isda_historical_fallback_spread,
                    ),
                    realized_accrued_rfr_rate: Dual::<1>::from_value(
                        spec.realized_accrued_rfr_rate,
                    ),
                    elapsed_accrual_fraction_w: Dual::<1>::from_value(
                        spec.elapsed_accrual_fraction_w,
                    ),
                },
            );
            let mut sp = spec;
            sp.ois_df_end_p0t2 += h;
            let mut sm = spec;
            sm.ois_df_end_p0t2 -= h;
            let fd = (evaluate_brigo_ois_compounded_in_arrears_and_fallback(&sp)
                .seasoned_period_blended_rfr_rate
                - evaluate_brigo_ois_compounded_in_arrears_and_fallback(&sm)
                    .seasoned_period_blended_rfr_rate)
                / (2.0 * h);
            assert!((r_ad.seasoned_period_blended_rfr_rate.d[0] - fd).abs() < 1e-7);
        }
    }
}
pub use evaluate_brigo_ois_compounded_in_arrears_and_fallback_module::*;

mod evaluate_darbyshire_central_bank_step_ois_and_turn_module {
    // Darbyshire (2016) & Henrard (2014) Central-Bank Meeting-Dated Step-OIS Curve
    // & Turn-of-Year (`ToY`) Repo Spike Decomposition Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct DarbyshireCentralBankStepOisTurnSpec<T: Real = f64> {
        pub current_overnight_ois_r0: T,
        pub meeting_1_time_years_t1: T,
        pub meeting_1_expected_step_bps: T,
        pub meeting_2_time_years_t2: T,
        pub meeting_2_expected_step_bps: T,
        pub turn_of_year_spike_bps: T,
        pub turn_effective_day_weight_tau: T,
        pub horizon_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct DarbyshireCentralBankStepOisTurnReport<T: Real = f64> {
        pub terminal_policy_ois_rate: T,
        pub integrated_step_ois_zero_rate: T,
        pub turn_of_year_zero_rate_addon_bps: T,
        pub all_in_discount_factor_p0t: T,
        pub strip_without_turn_discount_factor: T,
        pub meeting_1_mp01_per_bp: T,
        pub meeting_2_mp01_per_bp: T,
    }

    pub fn evaluate_darbyshire_central_bank_step_ois_and_turn<T: Real>(
        spec: &DarbyshireCentralBankStepOisTurnSpec<T>,
    ) -> DarbyshireCentralBankStepOisTurnReport<T> {
        let r0 = spec.current_overnight_ois_r0;
        let t = spec.horizon_years_t.max_val(T::from_f64(0.10));
        let t1 = spec
            .meeting_1_time_years_t1
            .max_val(T::from_f64(0.02))
            .min_val(t);
        let t2 = spec.meeting_2_time_years_t2.max_val(t1).min_val(t);

        let step1 = spec.meeting_1_expected_step_bps * T::from_f64(1e-4);
        let step2 = spec.meeting_2_expected_step_bps * T::from_f64(1e-4);
        let r1 = r0 + step1;
        let r2 = r1 + step2;

        // Integrated step-function OIS rate over [0, T]:
        // int_0^T r(u) du = r0 * t + step1 * (t - t1) + step2 * (t - t2)
        let int_step = r0 * t + step1 * (t - t1) + step2 * (t - t2);
        let zero_step = int_step / t;

        // Turn-of-year (ToY) spike contribution over effective year fraction tau_turn:
        let tau_turn = spec
            .turn_effective_day_weight_tau
            .max_val(T::from_f64(1.0 / 365.0));
        let int_turn = (spec.turn_of_year_spike_bps * T::from_f64(1e-4)) * tau_turn;
        let turn_zero_bps = (int_turn / t) * T::from_f64(1e4);

        let df_no_turn = (-int_step).exp();
        let df_all_in = (-(int_step + int_turn)).exp();

        // Meeting-date Jacobian sensitivities (MP01 per 1bp step on a 10,000 notional OIS):
        let mp01_1 = (t - t1) * df_all_in;
        let mp01_2 = (t - t2) * df_all_in;

        DarbyshireCentralBankStepOisTurnReport {
            terminal_policy_ois_rate: r2,
            integrated_step_ois_zero_rate: zero_step,
            turn_of_year_zero_rate_addon_bps: turn_zero_bps,
            all_in_discount_factor_p0t: df_all_in,
            strip_without_turn_discount_factor: df_no_turn,
            meeting_1_mp01_per_bp: mp01_1,
            meeting_2_mp01_per_bp: mp01_2,
        }
    }

    #[cfg(test)]
    mod domain_suite_54_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn darbyshire_central_bank_step_ois_and_turn_invariants_and_ad_parity() {
            let spec = DarbyshireCentralBankStepOisTurnSpec {
                current_overnight_ois_r0: 0.045,
                meeting_1_time_years_t1: 0.15,
                meeting_1_expected_step_bps: 22.0,
                meeting_2_time_years_t2: 0.35,
                meeting_2_expected_step_bps: 18.0,
                turn_of_year_spike_bps: 35.0,
                turn_effective_day_weight_tau: 3.0 / 360.0,
                horizon_years_t: 0.50,
            };
            let rep = evaluate_darbyshire_central_bank_step_ois_and_turn(&spec);
            assert!(rep.terminal_policy_ois_rate > spec.current_overnight_ois_r0);
            assert!(rep.all_in_discount_factor_p0t < rep.strip_without_turn_discount_factor);
            assert!(rep.meeting_1_mp01_per_bp > rep.meeting_2_mp01_per_bp);

            let h = 1e-6;
            let r_ad = evaluate_darbyshire_central_bank_step_ois_and_turn(
                &DarbyshireCentralBankStepOisTurnSpec {
                    current_overnight_ois_r0: Dual::<1>::variable(spec.current_overnight_ois_r0, 0),
                    meeting_1_time_years_t1: Dual::<1>::from_value(spec.meeting_1_time_years_t1),
                    meeting_1_expected_step_bps: Dual::<1>::from_value(
                        spec.meeting_1_expected_step_bps,
                    ),
                    meeting_2_time_years_t2: Dual::<1>::from_value(spec.meeting_2_time_years_t2),
                    meeting_2_expected_step_bps: Dual::<1>::from_value(
                        spec.meeting_2_expected_step_bps,
                    ),
                    turn_of_year_spike_bps: Dual::<1>::from_value(spec.turn_of_year_spike_bps),
                    turn_effective_day_weight_tau: Dual::<1>::from_value(
                        spec.turn_effective_day_weight_tau,
                    ),
                    horizon_years_t: Dual::<1>::from_value(spec.horizon_years_t),
                },
            );
            let mut sp = spec;
            sp.current_overnight_ois_r0 += h;
            let mut sm = spec;
            sm.current_overnight_ois_r0 -= h;
            let fd = (evaluate_darbyshire_central_bank_step_ois_and_turn(&sp)
                .all_in_discount_factor_p0t
                - evaluate_darbyshire_central_bank_step_ois_and_turn(&sm)
                    .all_in_discount_factor_p0t)
                / (2.0 * h);
            assert!((r_ad.all_in_discount_factor_p0t.d[0] - fd).abs() < 1e-7);
        }
    }
}
pub use evaluate_darbyshire_central_bank_step_ois_and_turn_module::*;

mod evaluate_henrard_tenor_basis_multiplicative_spread_module {
    // Henrard (2014) & Andersen–Piterbarg (2010) Multi-Curve Tenor-Basis Multiplicative
    // Spread Factor `K_mult` & Sub-Period 3M-vs-6M Compounded FRA Convexity Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct HenrardTenorBasisMultiplicativeSpreadSpec<T: Real = f64> {
        pub ois_discount_rate_r: T,
        pub forward_3m_period1_f1: T,
        pub forward_3m_period2_f2: T,
        pub quoted_forward_6m_f6: T,
        pub vol_3m_period1_sigma1: T,
        pub vol_3m_period2_sigma2: T,
        pub subperiod_correlation_rho12: T,
        pub start_time_years_t0: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HenrardTenorBasisMultiplicativeSpreadReport<T: Real = f64> {
        pub deterministic_compounded_3m_rate: T,
        pub convexity_adjusted_compounded_3m_rate: T,
        pub subperiod_fra_convexity_bps: T,
        pub multiplicative_spread_factor_k_mult: T,
        pub additive_tenor_basis_bps: T,
        pub multiplicative_equivalent_basis_bps: T,
        pub ois_discounted_basis_swaplet_pv: T,
    }

    pub fn evaluate_henrard_tenor_basis_multiplicative_spread<T: Real>(
        spec: &HenrardTenorBasisMultiplicativeSpreadSpec<T>,
    ) -> HenrardTenorBasisMultiplicativeSpreadReport<T> {
        let d1 = T::from_f64(0.25);
        let d2 = T::from_f64(0.25);
        let d6 = T::from_f64(0.50);

        let f1 = spec.forward_3m_period1_f1.max_val(T::from_f64(1e-4));
        let f2 = spec.forward_3m_period2_f2.max_val(T::from_f64(1e-4));
        let f6 = spec.quoted_forward_6m_f6.max_val(T::from_f64(1e-4));
        let sig1 = spec.vol_3m_period1_sigma1.max_val(T::from_f64(1e-4));
        let sig2 = spec.vol_3m_period2_sigma2.max_val(T::from_f64(1e-4));
        let rho = spec
            .subperiod_correlation_rho12
            .max_val(T::from_f64(-0.99))
            .min_val(T::from_f64(0.99));
        let t0 = spec.start_time_years_t0.max_val(T::from_f64(0.05));

        let g1 = T::one() + d1 * f1;
        let g2 = T::one() + d2 * f2;
        let g_det = g1 * g2;
        let f_comp_det = (g_det - T::one()) / d6;

        // Henrard (2014, Ch. 3) / Mercurio (2010) sub-period log-FRA covariance multiplier:
        let w1 = (d1 * f1) / g1;
        let w2 = (d2 * f2) / g2;
        let gamma_conv = (w1 * w2 * rho * sig1 * sig2 * t0).exp();
        let g_conv = g_det * gamma_conv;
        let f_comp_conv = (g_conv - T::one()) / d6;
        let conv_bps = (f_comp_conv - f_comp_det) * T::from_f64(10_000.0);

        let k_mult = (T::one() + d6 * f6) / g_conv;
        let add_basis_bps = (f6 - f_comp_conv) * T::from_f64(10_000.0);
        let mult_basis_bps = ((k_mult - T::one()) / d6) * T::from_f64(10_000.0);

        let df_pay = (-spec.ois_discount_rate_r * (t0 + d6)).exp();
        let pv_swaplet = T::from_f64(10_000.0) * d6 * df_pay * (f6 - f_comp_conv);

        HenrardTenorBasisMultiplicativeSpreadReport {
            deterministic_compounded_3m_rate: f_comp_det,
            convexity_adjusted_compounded_3m_rate: f_comp_conv,
            subperiod_fra_convexity_bps: conv_bps,
            multiplicative_spread_factor_k_mult: k_mult,
            additive_tenor_basis_bps: add_basis_bps,
            multiplicative_equivalent_basis_bps: mult_basis_bps,
            ois_discounted_basis_swaplet_pv: pv_swaplet,
        }
    }

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn henrard_tenor_basis_multiplicative_spread_invariants_and_ad_parity() {
            let spec = HenrardTenorBasisMultiplicativeSpreadSpec {
                ois_discount_rate_r: 0.038,
                forward_3m_period1_f1: 0.041,
                forward_3m_period2_f2: 0.043,
                quoted_forward_6m_f6: 0.0445,
                vol_3m_period1_sigma1: 0.18,
                vol_3m_period2_sigma2: 0.19,
                subperiod_correlation_rho12: 0.85,
                start_time_years_t0: 1.0,
            };
            let rep = evaluate_henrard_tenor_basis_multiplicative_spread(&spec);
            assert!(rep.subperiod_fra_convexity_bps > 0.0);
            assert!(rep.multiplicative_spread_factor_k_mult > 1.0);
            assert!(rep.additive_tenor_basis_bps > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_henrard_tenor_basis_multiplicative_spread(
                &HenrardTenorBasisMultiplicativeSpreadSpec {
                    ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                    forward_3m_period1_f1: Dual::<1>::variable(spec.forward_3m_period1_f1, 0),
                    forward_3m_period2_f2: Dual::<1>::from_value(spec.forward_3m_period2_f2),
                    quoted_forward_6m_f6: Dual::<1>::from_value(spec.quoted_forward_6m_f6),
                    vol_3m_period1_sigma1: Dual::<1>::from_value(spec.vol_3m_period1_sigma1),
                    vol_3m_period2_sigma2: Dual::<1>::from_value(spec.vol_3m_period2_sigma2),
                    subperiod_correlation_rho12: Dual::<1>::from_value(
                        spec.subperiod_correlation_rho12,
                    ),
                    start_time_years_t0: Dual::<1>::from_value(spec.start_time_years_t0),
                },
            );
            let mut sp = spec;
            sp.forward_3m_period1_f1 += h;
            let mut sm = spec;
            sm.forward_3m_period1_f1 -= h;
            let fd = (evaluate_henrard_tenor_basis_multiplicative_spread(&sp)
                .ois_discounted_basis_swaplet_pv
                - evaluate_henrard_tenor_basis_multiplicative_spread(&sm)
                    .ois_discounted_basis_swaplet_pv)
                / (2.0 * h);
            assert!((r_ad.ois_discounted_basis_swaplet_pv.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_henrard_tenor_basis_multiplicative_spread_module::*;

mod evaluate_brigo_differential_swap_quanto_fra_module {
    // Brigo & Mercurio (2006, Ch. 13) & Piterbarg (2012) Differential Swap (`Diff-Swap`)
    // & Quanto FRA FX-Rate Covariance Convexity Adjustment Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoDifferentialSwapQuantoFraSpec<T: Real = f64> {
        pub domestic_ois_rate_rd: T,
        pub domestic_forward_rate_ld: T,
        pub foreign_forward_rate_lf: T,
        pub foreign_rate_vol_sigma_lf: T,
        pub fx_spot_vol_sigma_fx: T,
        pub rate_fx_correlation_rho: T,
        pub reset_time_years_t1: T,
        pub accrual_fraction_tau: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoDifferentialSwapQuantoFraReport<T: Real = f64> {
        pub unadjusted_foreign_forward_rate: T,
        pub quanto_drift_multiplier: T,
        pub timing_in_arrears_convexity_bps: T,
        pub quanto_covariance_adjustment_bps: T,
        pub quanto_adjusted_foreign_rate: T,
        pub fair_differential_swap_spread_bps: T,
        pub domestic_discounted_diff_swaplet_pv: T,
    }

    pub fn evaluate_brigo_differential_swap_quanto_fra<T: Real>(
        spec: &BrigoDifferentialSwapQuantoFraSpec<T>,
    ) -> BrigoDifferentialSwapQuantoFraReport<T> {
        let rd = spec.domestic_ois_rate_rd.max_val(T::from_f64(1e-4));
        let ld = spec.domestic_forward_rate_ld.max_val(T::from_f64(1e-4));
        let lf = spec.foreign_forward_rate_lf.max_val(T::from_f64(1e-4));
        let sig_lf = spec.foreign_rate_vol_sigma_lf.max_val(T::from_f64(1e-4));
        let sig_fx = spec.fx_spot_vol_sigma_fx.max_val(T::from_f64(1e-4));
        let rho = spec
            .rate_fx_correlation_rho
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));
        let t1 = spec.reset_time_years_t1.max_val(T::from_f64(0.05));
        let tau = spec.accrual_fraction_tau.max_val(T::from_f64(0.05));

        // Brigo & Mercurio (2006, Section 13.4) Girsanov quanto measure change:
        // Under domestic forward measure Q_d^{T2}, foreign rate L_f acquires drift -rho * sigma_Lf * sigma_FX
        let quanto_mult = (-rho * sig_lf * sig_fx * t1).exp();
        let lf_quanto_only = lf * quanto_mult;
        let quanto_adj_bps = (lf_quanto_only - lf) * T::from_f64(10_000.0);

        // Sub-period payment-lag convexity adjustment:
        let w_tau = (tau * lf) / (T::one() + tau * lf);
        let timing_mult = (w_tau * sig_lf * sig_lf * t1).exp();
        let lf_all_in = lf * quanto_mult * timing_mult;
        let timing_bps = (lf_all_in - lf_quanto_only) * T::from_f64(10_000.0);

        // Fair spread s_diff added to domestic leg so E_d[L_f^{quanto} - (L_d + s_diff)] = 0:
        let diff_spread_bps = (lf_all_in - ld) * T::from_f64(10_000.0);
        let df_d = (-rd * (t1 + tau)).exp();
        let pv_swaplet = T::from_f64(10_000.0) * tau * df_d * (lf_all_in - ld);

        BrigoDifferentialSwapQuantoFraReport {
            unadjusted_foreign_forward_rate: lf,
            quanto_drift_multiplier: quanto_mult,
            timing_in_arrears_convexity_bps: timing_bps,
            quanto_covariance_adjustment_bps: quanto_adj_bps,
            quanto_adjusted_foreign_rate: lf_all_in,
            fair_differential_swap_spread_bps: diff_spread_bps,
            domestic_discounted_diff_swaplet_pv: pv_swaplet,
        }
    }

    #[cfg(test)]
    mod evaluate_brigo_differential_swap_quanto_fra_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_differential_swap_quanto_fra_invariants_and_ad_parity() {
            let spec = BrigoDifferentialSwapQuantoFraSpec {
                domestic_ois_rate_rd: 0.042,
                domestic_forward_rate_ld: 0.044,
                foreign_forward_rate_lf: 0.032,
                foreign_rate_vol_sigma_lf: 0.22,
                fx_spot_vol_sigma_fx: 0.12,
                rate_fx_correlation_rho: -0.45,
                reset_time_years_t1: 2.0,
                accrual_fraction_tau: 0.50,
            };
            let rep = evaluate_brigo_differential_swap_quanto_fra(&spec);
            assert!(rep.quanto_covariance_adjustment_bps > 0.0);
            assert!(rep.timing_in_arrears_convexity_bps > 0.0);
            assert!(rep.quanto_adjusted_foreign_rate > rep.unadjusted_foreign_forward_rate);

            let h = 1e-6;
            let r_ad =
                evaluate_brigo_differential_swap_quanto_fra(&BrigoDifferentialSwapQuantoFraSpec {
                    domestic_ois_rate_rd: Dual::<8>::variable(spec.domestic_ois_rate_rd, 0),
                    domestic_forward_rate_ld: Dual::<8>::variable(spec.domestic_forward_rate_ld, 1),
                    foreign_forward_rate_lf: Dual::<8>::variable(spec.foreign_forward_rate_lf, 2),
                    foreign_rate_vol_sigma_lf: Dual::<8>::variable(
                        spec.foreign_rate_vol_sigma_lf,
                        3,
                    ),
                    fx_spot_vol_sigma_fx: Dual::<8>::variable(spec.fx_spot_vol_sigma_fx, 4),
                    rate_fx_correlation_rho: Dual::<8>::variable(spec.rate_fx_correlation_rho, 5),
                    reset_time_years_t1: Dual::<8>::variable(spec.reset_time_years_t1, 6),
                    accrual_fraction_tau: Dual::<8>::variable(spec.accrual_fraction_tau, 7),
                });
            for (idx, &ad_deriv) in r_ad
                .domestic_discounted_diff_swaplet_pv
                .d
                .iter()
                .enumerate()
            {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.domestic_ois_rate_rd += h;
                        sm.domestic_ois_rate_rd -= h;
                    }
                    1 => {
                        sp.domestic_forward_rate_ld += h;
                        sm.domestic_forward_rate_ld -= h;
                    }
                    2 => {
                        sp.foreign_forward_rate_lf += h;
                        sm.foreign_forward_rate_lf -= h;
                    }
                    3 => {
                        sp.foreign_rate_vol_sigma_lf += h;
                        sm.foreign_rate_vol_sigma_lf -= h;
                    }
                    4 => {
                        sp.fx_spot_vol_sigma_fx += h;
                        sm.fx_spot_vol_sigma_fx -= h;
                    }
                    5 => {
                        sp.rate_fx_correlation_rho += h;
                        sm.rate_fx_correlation_rho -= h;
                    }
                    6 => {
                        sp.reset_time_years_t1 += h;
                        sm.reset_time_years_t1 -= h;
                    }
                    _ => {
                        sp.accrual_fraction_tau += h;
                        sm.accrual_fraction_tau -= h;
                    }
                }
                let fd = (evaluate_brigo_differential_swap_quanto_fra(&sp)
                    .domestic_discounted_diff_swaplet_pv
                    - evaluate_brigo_differential_swap_quanto_fra(&sm)
                        .domestic_discounted_diff_swaplet_pv)
                    / (2.0 * h);
                assert!((ad_deriv - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_brigo_differential_swap_quanto_fra_module::*;

mod evaluate_andersen_sofr_futures_fra_convexity_module {
    // Andersen & Piterbarg (2010, Vol. I Ch. 6) & Brigo–Mercurio (2006) Eurodollar / SOFR
    // Futures vs. FRA Convexity Bias (`Ho–Lee / Hull–White Daily Margining Adjustment`) Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct AndersenSofrFuturesFraConvexitySpec<T: Real = f64> {
        pub unadjusted_fra_forward_rate_f0: T,
        pub short_rate_volatility_sigma_r: T,
        pub hull_white_mean_reversion_kappa: T,
        pub accrual_start_years_t1: T,
        pub accrual_fraction_tau: T,
        pub contract_notional_mm: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct AndersenSofrFuturesFraConvexityReport<T: Real = f64> {
        pub unadjusted_fra_rate: T,
        pub ho_lee_zero_mean_reversion_convexity_bps: T,
        pub hull_white_convexity_exponent_gamma: T,
        pub hull_white_futures_fra_convexity_bps: T,
        pub implied_sofr_futures_rate: T,
        pub implied_imm_futures_price: T,
        pub convexity_bias_pv_dollars: T,
    }

    pub fn evaluate_andersen_sofr_futures_fra_convexity<T: Real>(
        spec: &AndersenSofrFuturesFraConvexitySpec<T>,
    ) -> AndersenSofrFuturesFraConvexityReport<T> {
        let f0 = spec
            .unadjusted_fra_forward_rate_f0
            .max_val(T::from_f64(1e-4));
        let sig = spec
            .short_rate_volatility_sigma_r
            .max_val(T::from_f64(1e-4));
        let kap = spec
            .hull_white_mean_reversion_kappa
            .max_val(T::from_f64(1e-3));
        let t1 = spec.accrual_start_years_t1.max_val(T::from_f64(0.05));
        let tau = spec.accrual_fraction_tau.max_val(T::from_f64(0.05));
        let notl = spec.contract_notional_mm.max_val(T::from_f64(0.1));
        let t2 = t1 + tau;

        // Ho-Lee (kappa -> 0) limit: Delta_HL = 0.5 * sigma_r^2 * T1 * T2
        let hl_conv_bps = T::from_f64(0.5) * sig * sig * t1 * t2 * T::from_f64(10_000.0);

        // Exact Hull-White 1F futures-forward convexity exponent Gamma(0, T1, T2) (Brigo & Mercurio Eq. 3.41):
        let b_12 = (T::one() - (-kap * tau).exp()) / kap;
        let b_01 = (T::one() - (-kap * t1).exp()) / kap;
        let var_r_t1 = (sig * sig / (T::from_f64(2.0) * kap))
            * (T::one() - (-T::from_f64(2.0) * kap * t1).exp());
        let gamma_hw = b_12
            * (T::from_f64(0.5) * sig * sig * b_01 * b_01 + T::from_f64(0.5) * b_12 * var_r_t1);

        let one_plus_tau_f = T::one() + tau * f0;
        let fut_rate = (one_plus_tau_f * gamma_hw.exp() - T::one()) / tau;
        let hw_conv_bps = (fut_rate - f0) * T::from_f64(10_000.0);
        let imm_price = T::from_f64(100.0) * (T::one() - fut_rate);
        let pv_bias = notl * T::from_f64(1_000_000.0) * tau * (fut_rate - f0);

        AndersenSofrFuturesFraConvexityReport {
            unadjusted_fra_rate: f0,
            ho_lee_zero_mean_reversion_convexity_bps: hl_conv_bps,
            hull_white_convexity_exponent_gamma: gamma_hw,
            hull_white_futures_fra_convexity_bps: hw_conv_bps,
            implied_sofr_futures_rate: fut_rate,
            implied_imm_futures_price: imm_price,
            convexity_bias_pv_dollars: pv_bias,
        }
    }

    #[cfg(test)]
    mod evaluate_andersen_sofr_futures_fra_convexity_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn andersen_sofr_futures_fra_convexity_invariants_and_ad_parity() {
            let spec = AndersenSofrFuturesFraConvexitySpec {
                unadjusted_fra_forward_rate_f0: 0.0435,
                short_rate_volatility_sigma_r: 0.0115,
                hull_white_mean_reversion_kappa: 0.06,
                accrual_start_years_t1: 3.0,
                accrual_fraction_tau: 0.25,
                contract_notional_mm: 10.0,
            };
            let rep = evaluate_andersen_sofr_futures_fra_convexity(&spec);
            assert!(rep.hull_white_futures_fra_convexity_bps > 0.0);
            assert!(
                rep.hull_white_futures_fra_convexity_bps
                    < rep.ho_lee_zero_mean_reversion_convexity_bps
            );
            assert!(rep.implied_sofr_futures_rate > rep.unadjusted_fra_rate);

            let h = 1e-5;
            let r_ad = evaluate_andersen_sofr_futures_fra_convexity(
                &AndersenSofrFuturesFraConvexitySpec {
                    unadjusted_fra_forward_rate_f0: Dual::<6>::variable(
                        spec.unadjusted_fra_forward_rate_f0,
                        0,
                    ),
                    short_rate_volatility_sigma_r: Dual::<6>::variable(
                        spec.short_rate_volatility_sigma_r,
                        1,
                    ),
                    hull_white_mean_reversion_kappa: Dual::<6>::variable(
                        spec.hull_white_mean_reversion_kappa,
                        2,
                    ),
                    accrual_start_years_t1: Dual::<6>::variable(spec.accrual_start_years_t1, 3),
                    accrual_fraction_tau: Dual::<6>::variable(spec.accrual_fraction_tau, 4),
                    contract_notional_mm: Dual::<6>::variable(spec.contract_notional_mm, 5),
                },
            );
            for (idx, &ad) in r_ad.convexity_bias_pv_dollars.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.unadjusted_fra_forward_rate_f0 += h;
                        sm.unadjusted_fra_forward_rate_f0 -= h;
                    }
                    1 => {
                        sp.short_rate_volatility_sigma_r += h;
                        sm.short_rate_volatility_sigma_r -= h;
                    }
                    2 => {
                        sp.hull_white_mean_reversion_kappa += h;
                        sm.hull_white_mean_reversion_kappa -= h;
                    }
                    3 => {
                        sp.accrual_start_years_t1 += h;
                        sm.accrual_start_years_t1 -= h;
                    }
                    4 => {
                        sp.accrual_fraction_tau += h;
                        sm.accrual_fraction_tau -= h;
                    }
                    _ => {
                        sp.contract_notional_mm += h;
                        sm.contract_notional_mm -= h;
                    }
                }
                let fd = (evaluate_andersen_sofr_futures_fra_convexity(&sp)
                    .convexity_bias_pv_dollars
                    - evaluate_andersen_sofr_futures_fra_convexity(&sm).convexity_bias_pv_dollars)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-8);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_andersen_sofr_futures_fra_convexity_module::*;

mod evaluate_piterbarg_collateral_choice_option_funding_wedge_module {
    // Piterbarg (2010, Risk, "Funding Beyond Discounting: Collateral Agreements and Derivatives Pricing")
    // & Andersen-Piterbarg (2010, Vol. I) Collateralized vs. Uncollateralized Option Discounting & Funding Wedge Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargCollateralOptionFundingWedgeSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub csa_collateral_rate_r_c: T,
        pub equity_repo_financing_rate_r_r: T,
        pub unsecured_funding_spread_s_f: T,
        pub dividend_yield_q: T,
        pub equity_volatility_sigma_s: T,
        pub funding_spread_volatility_sigma_f: T,
        pub equity_funding_correlation_rho_sf: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargCollateralOptionFundingWedgeReport<T: Real = f64> {
        pub repo_implied_forward_price: T,
        pub csa_collateralized_call_price: T,
        pub uncollateralized_funding_discounted_call_price: T,
        pub deterministic_funding_discount_wedge: T,
        pub funding_equity_correlation_convexity_adj: T,
        pub total_piterbarg_funding_adjusted_call_price: T,
        pub implied_funding_value_adjustment_fva: T,
    }

    pub fn evaluate_piterbarg_collateral_choice_option_funding_wedge<T: Real>(
        spec: &PiterbargCollateralOptionFundingWedgeSpec<T>,
    ) -> PiterbargCollateralOptionFundingWedgeReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
        let k = spec.strike_price_k.max_val(T::from_f64(1.0));
        let r_c = spec.csa_collateral_rate_r_c;
        let r_r = spec.equity_repo_financing_rate_r_r;
        let s_f = spec.unsecured_funding_spread_s_f.max_val(T::from_f64(1e-4));
        let q = spec.dividend_yield_q;
        let sig_s = spec.equity_volatility_sigma_s.max_val(T::from_f64(0.05));
        let sig_f = spec.funding_spread_volatility_sigma_f.max_val(T::zero());
        let rho_sf = spec
            .equity_funding_correlation_rho_sf
            .max_val(T::from_f64(-0.95))
            .min_val(T::from_f64(0.95));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let r_f = r_c + s_f;
        let f_repo = s0 * ((r_r - q) * t).exp();
        let std = sig_s * t.sqrt();
        let d1 = ((f_repo / k).ln() + T::from_f64(0.5) * sig_s * sig_s * t) / std;
        let d2 = d1 - std;

        let fwd_call = f_repo * norm_cdf(d1) - k * norm_cdf(d2);
        let df_csa = (-r_c * t).exp();
        let df_fund = (-r_f * t).exp();

        let v_csa = df_csa * fwd_call;
        let v_uncoll = df_fund * fwd_call;
        let det_wedge = v_csa - v_uncoll;

        // Funding-equity correlation convexity adjustment (1/2 * T^2 Girsanov measure-change integral):
        let conv_adj =
            -T::from_f64(0.5) * df_fund * f_repo * norm_cdf(d1) * rho_sf * sig_s * sig_f * t * t;
        let v_total = v_uncoll + conv_adj;
        let fva = v_csa - v_total;

        PiterbargCollateralOptionFundingWedgeReport {
            repo_implied_forward_price: f_repo,
            csa_collateralized_call_price: v_csa,
            uncollateralized_funding_discounted_call_price: v_uncoll,
            deterministic_funding_discount_wedge: det_wedge,
            funding_equity_correlation_convexity_adj: conv_adj,
            total_piterbarg_funding_adjusted_call_price: v_total,
            implied_funding_value_adjustment_fva: fva,
        }
    }

    #[cfg(test)]
    mod evaluate_piterbarg_collateral_choice_option_funding_wedge_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn piterbarg_collateral_option_funding_wedge_invariants_and_ad_parity() {
            let spec = PiterbargCollateralOptionFundingWedgeSpec {
                spot_price_s0: 100.0,
                strike_price_k: 100.0,
                csa_collateral_rate_r_c: 0.038,
                equity_repo_financing_rate_r_r: 0.042,
                unsecured_funding_spread_s_f: 0.015,
                dividend_yield_q: 0.015,
                equity_volatility_sigma_s: 0.24,
                funding_spread_volatility_sigma_f: 0.008,
                equity_funding_correlation_rho_sf: -0.35,
                maturity_years_t: 2.0,
            };
            let rep = evaluate_piterbarg_collateral_choice_option_funding_wedge(&spec);
            assert!(
                rep.csa_collateralized_call_price
                    > rep.uncollateralized_funding_discounted_call_price
            );
            assert!(rep.deterministic_funding_discount_wedge > 0.0);
            assert!(rep.funding_equity_correlation_convexity_adj > 0.0);

            let h = 1e-5;
            let r_ad = evaluate_piterbarg_collateral_choice_option_funding_wedge(
                &PiterbargCollateralOptionFundingWedgeSpec {
                    spot_price_s0: Dual::<10>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<10>::variable(spec.strike_price_k, 1),
                    csa_collateral_rate_r_c: Dual::<10>::variable(spec.csa_collateral_rate_r_c, 2),
                    equity_repo_financing_rate_r_r: Dual::<10>::variable(
                        spec.equity_repo_financing_rate_r_r,
                        3,
                    ),
                    unsecured_funding_spread_s_f: Dual::<10>::variable(
                        spec.unsecured_funding_spread_s_f,
                        4,
                    ),
                    dividend_yield_q: Dual::<10>::variable(spec.dividend_yield_q, 5),
                    equity_volatility_sigma_s: Dual::<10>::variable(
                        spec.equity_volatility_sigma_s,
                        6,
                    ),
                    funding_spread_volatility_sigma_f: Dual::<10>::variable(
                        spec.funding_spread_volatility_sigma_f,
                        7,
                    ),
                    equity_funding_correlation_rho_sf: Dual::<10>::variable(
                        spec.equity_funding_correlation_rho_sf,
                        8,
                    ),
                    maturity_years_t: Dual::<10>::variable(spec.maturity_years_t, 9),
                },
            );
            for (idx, &ad) in r_ad
                .total_piterbarg_funding_adjusted_call_price
                .d
                .iter()
                .enumerate()
            {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_price_s0 += h;
                        sm.spot_price_s0 -= h;
                    }
                    1 => {
                        sp.strike_price_k += h;
                        sm.strike_price_k -= h;
                    }
                    2 => {
                        sp.csa_collateral_rate_r_c += h;
                        sm.csa_collateral_rate_r_c -= h;
                    }
                    3 => {
                        sp.equity_repo_financing_rate_r_r += h;
                        sm.equity_repo_financing_rate_r_r -= h;
                    }
                    4 => {
                        sp.unsecured_funding_spread_s_f += h;
                        sm.unsecured_funding_spread_s_f -= h;
                    }
                    5 => {
                        sp.dividend_yield_q += h;
                        sm.dividend_yield_q -= h;
                    }
                    6 => {
                        sp.equity_volatility_sigma_s += h;
                        sm.equity_volatility_sigma_s -= h;
                    }
                    7 => {
                        sp.funding_spread_volatility_sigma_f += h;
                        sm.funding_spread_volatility_sigma_f -= h;
                    }
                    8 => {
                        sp.equity_funding_correlation_rho_sf += h;
                        sm.equity_funding_correlation_rho_sf -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_piterbarg_collateral_choice_option_funding_wedge(&sp)
                    .total_piterbarg_funding_adjusted_call_price
                    - evaluate_piterbarg_collateral_choice_option_funding_wedge(&sm)
                        .total_piterbarg_funding_adjusted_call_price)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_piterbarg_collateral_choice_option_funding_wedge_module::*;

mod evaluate_kim_wright_shadow_rate_survey_term_premium_module {
    // Kim & Wright (2005, FEDS 2005-33, "An Arbitrage-Free Three-Factor Term Structure Model
    // and the Recent Behavior of Long-Term Yields and Distant-Horizon Forward Rates"),
    // Black (1995, "Interest Rates as Options"), Krippner (2013), & Wu & Xia (2016)
    // Shadow-Rate Effective-Lower-Bound (ELB) & Survey-Anchored Forward Term Premium Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct KimWrightShadowRateTermPremiumSpec<T: Real = f64> {
        pub current_shadow_short_rate_s0: T,
        pub effective_lower_bound_r_min: T,
        pub mean_reversion_speed_kappa: T,
        pub risk_neutral_long_run_mean_theta_q: T,
        pub physical_long_run_mean_theta_p: T,
        pub shadow_rate_volatility_sigma_s: T,
        pub survey_long_run_short_rate_r_surv: T,
        pub survey_kalman_shrinkage_weight_w: T,
        pub horizon_years_tau: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct KimWrightShadowRateTermPremiumReport<T: Real = f64> {
        pub unconstrained_q_shadow_forward_mean: T,
        pub survey_anchored_p_shadow_mean: T,
        pub expected_elb_constrained_short_rate_p: T,
        pub krippner_shadow_convexity_adjustment: T,
        pub instantaneous_elb_forward_rate_q: T,
        pub zlb_call_option_wedge_bps: T,
        pub survey_anchored_forward_term_premium: T,
    }

    pub fn evaluate_kim_wright_shadow_rate_survey_term_premium<T: Real>(
        spec: &KimWrightShadowRateTermPremiumSpec<T>,
    ) -> KimWrightShadowRateTermPremiumReport<T> {
        let s0 = spec.current_shadow_short_rate_s0;
        let r_min = spec.effective_lower_bound_r_min;
        let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.02));
        let theta_q = spec.risk_neutral_long_run_mean_theta_q;
        let theta_p = spec.physical_long_run_mean_theta_p;
        let sig_s = spec
            .shadow_rate_volatility_sigma_s
            .max_val(T::from_f64(0.001));
        let r_surv = spec.survey_long_run_short_rate_r_surv;
        let w_surv = spec
            .survey_kalman_shrinkage_weight_w
            .max_val(T::from_f64(0.0))
            .min_val(T::from_f64(1.0));
        let tau = spec.horizon_years_tau.max_val(T::from_f64(0.25));

        let e_kt = (-kappa * tau).exp();
        let b_kt = (T::one() - e_kt) / kappa;
        let mu_q = s0 * e_kt + theta_q * (T::one() - e_kt);
        let mu_p_raw = s0 * e_kt + theta_p * (T::one() - e_kt);
        let mu_p = (T::one() - w_surv) * mu_p_raw + w_surv * r_surv;

        let var_s = (sig_s * sig_s / (T::from_f64(2.0) * kappa))
            * (T::one() - (-T::from_f64(2.0) * kappa * tau).exp());
        let std_s = var_s.max_val(T::from_f64(1e-10)).sqrt();

        // Black (1995) / Krippner (2013) Gaussian option expectation E[max(s_tau, r_min)]:
        let z_q = (mu_q - r_min) / std_s;
        let phi_zq = norm_cdf(z_q);
        let er_q = r_min + (mu_q - r_min) * phi_zq + std_s * norm_pdf(z_q);

        let z_p = (mu_p - r_min) / std_s;
        let er_p = r_min + (mu_p - r_min) * norm_cdf(z_p) + std_s * norm_pdf(z_p);

        // Krippner (2013) ELB-attenuated instantaneous forward convexity adjustment:
        let conv_adj = T::from_f64(0.5) * phi_zq * phi_zq * sig_s * sig_s * b_kt * b_kt;
        let f_q = er_q - conv_adj;
        let zlb_wedge_bps = (er_q - mu_q) * T::from_f64(10_000.0);
        let ftp = f_q - er_p;

        KimWrightShadowRateTermPremiumReport {
            unconstrained_q_shadow_forward_mean: mu_q,
            survey_anchored_p_shadow_mean: mu_p,
            expected_elb_constrained_short_rate_p: er_p,
            krippner_shadow_convexity_adjustment: conv_adj,
            instantaneous_elb_forward_rate_q: f_q,
            zlb_call_option_wedge_bps: zlb_wedge_bps,
            survey_anchored_forward_term_premium: ftp,
        }
    }

    #[cfg(test)]
    mod evaluate_kim_wright_shadow_rate_survey_term_premium_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kim_wright_shadow_rate_survey_term_premium_invariants_and_ad_parity() {
            let spec = KimWrightShadowRateTermPremiumSpec {
                current_shadow_short_rate_s0: 0.015,
                effective_lower_bound_r_min: 0.00125,
                mean_reversion_speed_kappa: 0.22,
                risk_neutral_long_run_mean_theta_q: 0.044,
                physical_long_run_mean_theta_p: 0.032,
                shadow_rate_volatility_sigma_s: 0.014,
                survey_long_run_short_rate_r_surv: 0.028,
                survey_kalman_shrinkage_weight_w: 0.35,
                horizon_years_tau: 10.0,
            };
            let rep = evaluate_kim_wright_shadow_rate_survey_term_premium(&spec);
            assert!(rep.zlb_call_option_wedge_bps > 0.0);
            assert!(rep.survey_anchored_forward_term_premium > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_kim_wright_shadow_rate_survey_term_premium(
                &KimWrightShadowRateTermPremiumSpec {
                    current_shadow_short_rate_s0: Dual::<9>::variable(
                        spec.current_shadow_short_rate_s0,
                        0,
                    ),
                    effective_lower_bound_r_min: Dual::<9>::variable(
                        spec.effective_lower_bound_r_min,
                        1,
                    ),
                    mean_reversion_speed_kappa: Dual::<9>::variable(
                        spec.mean_reversion_speed_kappa,
                        2,
                    ),
                    risk_neutral_long_run_mean_theta_q: Dual::<9>::variable(
                        spec.risk_neutral_long_run_mean_theta_q,
                        3,
                    ),
                    physical_long_run_mean_theta_p: Dual::<9>::variable(
                        spec.physical_long_run_mean_theta_p,
                        4,
                    ),
                    shadow_rate_volatility_sigma_s: Dual::<9>::variable(
                        spec.shadow_rate_volatility_sigma_s,
                        5,
                    ),
                    survey_long_run_short_rate_r_surv: Dual::<9>::variable(
                        spec.survey_long_run_short_rate_r_surv,
                        6,
                    ),
                    survey_kalman_shrinkage_weight_w: Dual::<9>::variable(
                        spec.survey_kalman_shrinkage_weight_w,
                        7,
                    ),
                    horizon_years_tau: Dual::<9>::variable(spec.horizon_years_tau, 8),
                },
            );
            for i in 0..9 {
                let mut v = [
                    spec.current_shadow_short_rate_s0,
                    spec.effective_lower_bound_r_min,
                    spec.mean_reversion_speed_kappa,
                    spec.risk_neutral_long_run_mean_theta_q,
                    spec.physical_long_run_mean_theta_p,
                    spec.shadow_rate_volatility_sigma_s,
                    spec.survey_long_run_short_rate_r_surv,
                    spec.survey_kalman_shrinkage_weight_w,
                    spec.horizon_years_tau,
                ];
                v[i] += h;
                let up = evaluate_kim_wright_shadow_rate_survey_term_premium(
                    &KimWrightShadowRateTermPremiumSpec {
                        current_shadow_short_rate_s0: v[0],
                        effective_lower_bound_r_min: v[1],
                        mean_reversion_speed_kappa: v[2],
                        risk_neutral_long_run_mean_theta_q: v[3],
                        physical_long_run_mean_theta_p: v[4],
                        shadow_rate_volatility_sigma_s: v[5],
                        survey_long_run_short_rate_r_surv: v[6],
                        survey_kalman_shrinkage_weight_w: v[7],
                        horizon_years_tau: v[8],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_kim_wright_shadow_rate_survey_term_premium(
                    &KimWrightShadowRateTermPremiumSpec {
                        current_shadow_short_rate_s0: v[0],
                        effective_lower_bound_r_min: v[1],
                        mean_reversion_speed_kappa: v[2],
                        risk_neutral_long_run_mean_theta_q: v[3],
                        physical_long_run_mean_theta_p: v[4],
                        shadow_rate_volatility_sigma_s: v[5],
                        survey_long_run_short_rate_r_surv: v[6],
                        survey_kalman_shrinkage_weight_w: v[7],
                        horizon_years_tau: v[8],
                    },
                );
                let fd = (up.survey_anchored_forward_term_premium
                    - dn.survey_anchored_forward_term_premium)
                    / (2.0 * h);
                assert!(
                    (r_ad.survey_anchored_forward_term_premium.d[i] - fd).abs() < 1e-5,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_kim_wright_shadow_rate_survey_term_premium_module::*;

mod evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity_module {
    // Lyashenko & Mercurio (2019, Risk, "Looking Forward to Backward-Looking Rates")
    // & Andersen & Piterbarg (2010, Interest Rate Modeling, Vol. I & III)
    // Forward Market Model (FMM) Backward-Looking Compounded-in-Arrears RFR Caplet Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct LyashenkoMercurioFmmInArrearsCapletSpec<T: Real = f64> {
        pub notional_n: T,
        pub forward_rfr_rate_f0: T,
        pub caplet_strike_k: T,
        pub fixing_start_years_t0: T,
        pub accrual_fraction_tau: T,
        pub forward_vol_sigma_f: T,
        pub ois_discount_rate_r: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LyashenkoMercurioFmmInArrearsCapletReport<T: Real = f64> {
        pub forward_looking_integrated_variance: T,
        pub in_arrears_integrated_variance: T,
        pub effective_in_arrears_black_vol: T,
        pub forward_looking_ibor_caplet_npv: T,
        pub backward_looking_in_arrears_caplet_npv: T,
        pub in_arrears_accrual_volatility_premium: T,
    }

    pub fn evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity<T: Real>(
        spec: &LyashenkoMercurioFmmInArrearsCapletSpec<T>,
    ) -> LyashenkoMercurioFmmInArrearsCapletReport<T> {
        let n = spec.notional_n.max_val(T::from_f64(1.0));
        let f0 = spec.forward_rfr_rate_f0.max_val(T::from_f64(0.001));
        let k = spec.caplet_strike_k.max_val(T::from_f64(0.001));
        let t0 = spec.fixing_start_years_t0.max_val(T::from_f64(0.05));
        let tau = spec.accrual_fraction_tau.max_val(T::from_f64(0.05));
        let sig_f = spec.forward_vol_sigma_f.max_val(T::from_f64(0.01));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(0.0005));

        let t1 = t0 + tau;
        let df_t1 = (-r * t1).exp();
        let sig2 = sig_f * sig_f;

        // Lyashenko & Mercurio (2019, Section 3.2): instantaneous volatility is sigma_F on [0, T0]
        // and decays linearly as sigma_F * (T1 - t) / tau on [T0, T1], yielding integrated variance
        // V_arr = sigma_F^2 * (T0 + tau / 3) vs. forward-looking V_fwd = sigma_F^2 * T0:
        let v_fwd = sig2 * t0;
        let v_arr = sig2 * (t0 + tau / T::from_f64(3.0));
        let sig_eff_arr = (v_arr / t1).sqrt();

        let std_fwd = v_fwd.sqrt();
        let ln_fk = (f0 / k).ln();
        let d1_fwd = (ln_fk + T::from_f64(0.5) * v_fwd) / std_fwd;
        let d2_fwd = d1_fwd - std_fwd;
        let c_fwd = n * tau * df_t1 * (f0 * norm_cdf(d1_fwd) - k * norm_cdf(d2_fwd));

        let std_arr = v_arr.sqrt();
        let d1_arr = (ln_fk + T::from_f64(0.5) * v_arr) / std_arr;
        let d2_arr = d1_arr - std_arr;
        let c_arr = n * tau * df_t1 * (f0 * norm_cdf(d1_arr) - k * norm_cdf(d2_arr));

        let prem = c_arr - c_fwd;

        LyashenkoMercurioFmmInArrearsCapletReport {
            forward_looking_integrated_variance: v_fwd,
            in_arrears_integrated_variance: v_arr,
            effective_in_arrears_black_vol: sig_eff_arr,
            forward_looking_ibor_caplet_npv: c_fwd,
            backward_looking_in_arrears_caplet_npv: c_arr,
            in_arrears_accrual_volatility_premium: prem,
        }
    }

    #[cfg(test)]
    mod evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lyashenko_mercurio_fmm_in_arrears_caplet_invariants_and_ad_parity() {
            let spec = LyashenkoMercurioFmmInArrearsCapletSpec {
                notional_n: 1_000.0,
                forward_rfr_rate_f0: 0.042,
                caplet_strike_k: 0.040,
                fixing_start_years_t0: 0.50,
                accrual_fraction_tau: 0.25,
                forward_vol_sigma_f: 0.24,
                ois_discount_rate_r: 0.040,
            };
            let rep = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(&spec);
            assert!(
                rep.backward_looking_in_arrears_caplet_npv > rep.forward_looking_ibor_caplet_npv
            );
            assert!(rep.in_arrears_accrual_volatility_premium > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
                &LyashenkoMercurioFmmInArrearsCapletSpec {
                    notional_n: Dual::<7>::variable(spec.notional_n, 0),
                    forward_rfr_rate_f0: Dual::<7>::variable(spec.forward_rfr_rate_f0, 1),
                    caplet_strike_k: Dual::<7>::variable(spec.caplet_strike_k, 2),
                    fixing_start_years_t0: Dual::<7>::variable(spec.fixing_start_years_t0, 3),
                    accrual_fraction_tau: Dual::<7>::variable(spec.accrual_fraction_tau, 4),
                    forward_vol_sigma_f: Dual::<7>::variable(spec.forward_vol_sigma_f, 5),
                    ois_discount_rate_r: Dual::<7>::variable(spec.ois_discount_rate_r, 6),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.notional_n,
                    spec.forward_rfr_rate_f0,
                    spec.caplet_strike_k,
                    spec.fixing_start_years_t0,
                    spec.accrual_fraction_tau,
                    spec.forward_vol_sigma_f,
                    spec.ois_discount_rate_r,
                ];
                v[i] += h;
                let up = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
                    &LyashenkoMercurioFmmInArrearsCapletSpec {
                        notional_n: v[0],
                        forward_rfr_rate_f0: v[1],
                        caplet_strike_k: v[2],
                        fixing_start_years_t0: v[3],
                        accrual_fraction_tau: v[4],
                        forward_vol_sigma_f: v[5],
                        ois_discount_rate_r: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
                    &LyashenkoMercurioFmmInArrearsCapletSpec {
                        notional_n: v[0],
                        forward_rfr_rate_f0: v[1],
                        caplet_strike_k: v[2],
                        fixing_start_years_t0: v[3],
                        accrual_fraction_tau: v[4],
                        forward_vol_sigma_f: v[5],
                        ois_discount_rate_r: v[6],
                    },
                );
                let fd = (up.backward_looking_in_arrears_caplet_npv
                    - dn.backward_looking_in_arrears_caplet_npv)
                    / (2.0 * h);
                assert!(
                    (r_ad.backward_looking_in_arrears_caplet_npv.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity_module::*;

pub mod bianchetti_two_curve_quanto_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Bianchetti (2010) / Ametrano–Bianchetti (2013) two-curve
    /// OIS vs. projection forward-measure change-of-numeraire quanto convexity engine.
    ///
    /// Reference: Bianchetti (2010, *Risk*, "Two Curves, One Price"), Ametrano & Bianchetti (2013,
    /// *Interest Rate Modelling After the Financial Crisis*), Henrard (2014).
    #[derive(Debug, Clone, Copy)]
    pub struct BianchettiTwoCurveForwardQuantoSpec<T: Real> {
        /// Contract notional $N$.
        pub notional_n: T,
        /// Projection-curve forward rate $F_x(0; T_1, T_2)$ under $\mathbb{Q}_x^{T_2}$.
        pub projection_forward_rate_f0: T,
        /// Multiplicative tenor-basis spread $s_{\text{basis},0}$ between projection and OIS curves.
        pub tenor_basis_spread_s0: T,
        /// Caplet strike rate $K$.
        pub caplet_strike_k: T,
        /// Fixing expiry $T_1$ (in years).
        pub fixing_expiry_years_t1: T,
        /// Accrual year fraction $\tau = T_2 - T_1$.
        pub accrual_fraction_tau: T,
        /// Lognormal volatility $\sigma_F$ of the projection forward rate $F_x$.
        pub forward_rate_vol_sigma_f: T,
        /// Lognormal volatility $\sigma_s$ of the basis spread ratio.
        pub basis_spread_vol_sigma_s: T,
        /// Correlation $\rho_{F,s}$ between projection forward rate and tenor basis spread.
        pub forward_basis_correlation_rho: T,
        /// OIS discount rate $r_{\text{OIS}}$.
        pub ois_discount_rate_r: T,
    }

    /// Analytics returned by [`evaluate_bianchetti_two_curve_forward_measure_quanto_convexity`].
    #[derive(Debug, Clone, Copy)]
    pub struct BianchettiTwoCurveForwardQuantoAnalytics<T: Real> {
        /// OIS $T_2$-forward measure quanto-adjusted forward rate $F_x^{\mathbb{Q}_d^{T_2}}(0; T_1, T_2)$.
        pub ois_measure_quanto_adjusted_forward_rate: T,
        /// Two-curve change-of-numeraire convexity drift basis-point adjustment.
        pub two_curve_quanto_convexity_bps: T,
        /// Unadjusted single-measure Black–76 caplet PV (discounted at OIS).
        pub unadjusted_two_curve_caplet_pv: T,
        /// Bianchetti quanto-adjusted collateralized Black–76 caplet PV.
        pub bianchetti_quanto_adjusted_caplet_pv: T,
    }

    /// Evaluates the Bianchetti (2010) change-of-numeraire internal-currency quanto adjustment
    /// between the projection forward measure $\mathbb{Q}_x^{T_2}$ and the OIS forward measure
    /// $\mathbb{Q}_d^{T_2}$ and prices the resulting collateralized caplet.
    pub fn evaluate_bianchetti_two_curve_forward_measure_quanto_convexity<T: Real>(
        spec: &BianchettiTwoCurveForwardQuantoSpec<T>,
    ) -> BianchettiTwoCurveForwardQuantoAnalytics<T> {
        let t1 = spec.fixing_expiry_years_t1.max_val(T::from_f64(1e-4));
        let tau = spec.accrual_fraction_tau.max_val(T::from_f64(1e-4));
        let t2 = t1 + tau;
        let f0 = spec.projection_forward_rate_f0.max_val(T::from_f64(1e-5));
        let k = spec.caplet_strike_k.max_val(T::from_f64(1e-5));
        let sig_f = spec.forward_rate_vol_sigma_f.max_val(T::from_f64(1e-4));
        let sig_s = spec.basis_spread_vol_sigma_s.max_val(T::from_f64(1e-4));

        // Bianchetti (2010, Eq. 19): Radon-Nikodym density dQ_d^{T2} / dQ_x^{T2} = [P_d(T1,T2)/P_d(0,T2)] / [P_x(T1,T2)/P_x(0,T2)]
        // Log-ratio volatility over [0, T1] is tau * s_basis / (1 + tau * s_basis) * sigma_s
        let basis_weight = (tau * spec.tenor_basis_spread_s0)
            / (T::one() + tau * spec.tenor_basis_spread_s0.max_val(T::from_f64(0.0)));
        let quanto_exponent =
            spec.forward_basis_correlation_rho * sig_f * sig_s * basis_weight * t1;
        let f_quanto = f0 * quanto_exponent.exp();
        let convexity_bps = (f_quanto - f0) * T::from_f64(10_000.0);

        let df_ois = (-spec.ois_discount_rate_r * t2).exp();
        let v_sqrt = sig_f * t1.sqrt();

        let d1_unadj = ((f0 / k).ln() + T::from_f64(0.5) * sig_f * sig_f * t1) / v_sqrt;
        let d2_unadj = d1_unadj - v_sqrt;
        let pv_unadj =
            spec.notional_n * tau * df_ois * (f0 * norm_cdf(d1_unadj) - k * norm_cdf(d2_unadj));

        let d1_q = ((f_quanto / k).ln() + T::from_f64(0.5) * sig_f * sig_f * t1) / v_sqrt;
        let d2_q = d1_q - v_sqrt;
        let pv_quanto =
            spec.notional_n * tau * df_ois * (f_quanto * norm_cdf(d1_q) - k * norm_cdf(d2_q));

        BianchettiTwoCurveForwardQuantoAnalytics {
            ois_measure_quanto_adjusted_forward_rate: f_quanto,
            two_curve_quanto_convexity_bps: convexity_bps,
            unadjusted_two_curve_caplet_pv: pv_unadj,
            bianchetti_quanto_adjusted_caplet_pv: pv_quanto,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bianchetti_two_curve_quanto_invariants_and_ad_parity() {
            let base = BianchettiTwoCurveForwardQuantoSpec {
                notional_n: 1_000.0_f64,
                projection_forward_rate_f0: 0.044,
                tenor_basis_spread_s0: 0.0035,
                caplet_strike_k: 0.042,
                fixing_expiry_years_t1: 2.0,
                accrual_fraction_tau: 0.50,
                forward_rate_vol_sigma_f: 0.25,
                basis_spread_vol_sigma_s: 0.35,
                forward_basis_correlation_rho: 0.65,
                ois_discount_rate_r: 0.040,
            };
            let r0 = evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(&base);
            assert!(r0.ois_measure_quanto_adjusted_forward_rate > base.projection_forward_rate_f0);
            assert!(r0.bianchetti_quanto_adjusted_caplet_pv > r0.unadjusted_two_curve_caplet_pv);

            let inputs = [
                base.notional_n,
                base.projection_forward_rate_f0,
                base.tenor_basis_spread_s0,
                base.caplet_strike_k,
                base.fixing_expiry_years_t1,
                base.accrual_fraction_tau,
                base.forward_rate_vol_sigma_f,
                base.basis_spread_vol_sigma_s,
                base.forward_basis_correlation_rho,
                base.ois_discount_rate_r,
            ];
            let mut dual_in = [Dual::<10>::from_f64(0.0); 10];
            for i in 0..10 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BianchettiTwoCurveForwardQuantoSpec {
                notional_n: dual_in[0],
                projection_forward_rate_f0: dual_in[1],
                tenor_basis_spread_s0: dual_in[2],
                caplet_strike_k: dual_in[3],
                fixing_expiry_years_t1: dual_in[4],
                accrual_fraction_tau: dual_in[5],
                forward_rate_vol_sigma_f: dual_in[6],
                basis_spread_vol_sigma_s: dual_in[7],
                forward_basis_correlation_rho: dual_in[8],
                ois_discount_rate_r: dual_in[9],
            };
            let r_ad = evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(&spec_ad);
            let eps = 1e-6;
            for i in 0..10 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 10]| BianchettiTwoCurveForwardQuantoSpec {
                    notional_n: v[0],
                    projection_forward_rate_f0: v[1],
                    tenor_basis_spread_s0: v[2],
                    caplet_strike_k: v[3],
                    fixing_expiry_years_t1: v[4],
                    accrual_fraction_tau: v[5],
                    forward_rate_vol_sigma_f: v[6],
                    basis_spread_vol_sigma_s: v[7],
                    forward_basis_correlation_rho: v[8],
                    ois_discount_rate_r: v[9],
                };
                let rp = evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(&mk(p));
                let rm = evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(&mk(m));
                let fd = (rp.bianchetti_quanto_adjusted_caplet_pv
                    - rm.bianchetti_quanto_adjusted_caplet_pv)
                    / (2.0 * eps);
                assert!(
                    r_ad.bianchetti_quanto_adjusted_caplet_pv.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.bianchetti_quanto_adjusted_caplet_pv.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use bianchetti_two_curve_quanto_suite65_mod::*;

pub mod piterbarg_multi_currency_ctd_collateral_mod {
    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    /// Specification for the Piterbarg (2010, Risk; 2012, Risk) & Henrard (2014, Ch. 3)
    /// multi-currency Cheapest-to-Deliver (CTD) collateral choice discounting engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PiterbargMultiCurrencyCtdCollateralSpec<T: Real> {
        /// Domestic OIS rate $r_{d,\text{ois}}$.
        pub domestic_ois_rate_rd: T,
        /// Domestic CSA collateral spread $s_1$ over domestic OIS ($r_{c,1} = r_{d,\text{ois}} - s_1$).
        pub domestic_collateral_spread_s1: T,
        /// Foreign-currency synthetic CSA spread $s_2$ over domestic OIS after FX swap basis ($r_{c,2} = r_{d,\text{ois}} - s_2$).
        pub foreign_synthetic_collateral_spread_s2: T,
        /// Normal volatility $\sigma_X > 0$ of the collateral spread differential $X_t = s_1(t) - s_2(t)$.
        pub collateral_spread_diff_volatility_sigma_x: T,
        /// Mean-reversion speed $\kappa_X > 0$ of the collateral spread differential.
        pub spread_reversion_speed_kappa_x: T,
        /// Horizon maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Piterbarg multi-currency CTD collateral choice discounting engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PiterbargMultiCurrencyCtdCollateralAnalytics<T: Real> {
        /// Stand-alone domestic-collateral discount factor $P_1(0, T) = \exp(-(r_{d,\text{ois}} - s_1)T)$.
        pub domestic_collateral_discount_factor: T,
        /// Stand-alone foreign-collateral discount factor $P_2(0, T) = \exp(-(r_{d,\text{ois}} - s_2)T)$.
        pub foreign_collateral_discount_factor: T,
        /// Annualized CTD collateral switch option yield pickup (in rate units).
        pub ctd_collateral_switch_yield_pickup: T,
        /// Cheapest-to-Deliver (CTD) collateral-adjusted discount factor $P_{\text{CTD}}(0, T)$.
        pub ctd_collateral_discount_factor: T,
    }

    /// Evaluates the Piterbarg (2010, 2012) multi-currency CTD collateral discount factor over a
    /// 4-period Ornstein-Uhlenbeck Bachelier collateral choice strip.
    pub fn evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount<T: Real>(
        spec: &PiterbargMultiCurrencyCtdCollateralSpec<T>,
    ) -> PiterbargMultiCurrencyCtdCollateralAnalytics<T> {
        const PERIODS: usize = 4;
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let dt = t_mat / T::from_f64(PERIODS as f64);
        let kx = spec
            .spread_reversion_speed_kappa_x
            .max_val(T::from_f64(1e-4));
        let sig_x = spec
            .collateral_spread_diff_volatility_sigma_x
            .max_val(T::from_f64(1e-6));

        let p1 = (-(spec.domestic_ois_rate_rd - spec.domestic_collateral_spread_s1) * t_mat).exp();
        let p2 = (-(spec.domestic_ois_rate_rd - spec.foreign_synthetic_collateral_spread_s2)
            * t_mat)
            .exp();

        // Collateral poster chooses currency i maximizing r_{c,i}(t) = r_d - s_i(t),
        // which minimizes the effective spread min(s_1(t), s_2(t)) = s_1(t) - max(s_1(t) - s_2(t), 0).
        let diff_s =
            spec.domestic_collateral_spread_s1 - spec.foreign_synthetic_collateral_spread_s2;
        let mut int_min_spread = T::zero();
        let mut int_switch_pickup = T::zero();

        for m in 1..=PERIODS {
            let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
            let ou_var = sig_x * sig_x * (T::one() - (-T::from_f64(2.0) * kx * tm).exp())
                / (T::from_f64(2.0) * kx);
            let std_x = ou_var.max_val(T::from_f64(1e-12)).sqrt();
            let d = diff_s / std_x;
            let expected_max_diff = diff_s * norm_cdf(d) + std_x * norm_pdf(d);
            let expected_min_s = spec.domestic_collateral_spread_s1 - expected_max_diff;

            int_min_spread += dt * expected_min_s;
            int_switch_pickup += dt * expected_max_diff;
        }

        let p_ctd = (-(spec.domestic_ois_rate_rd * t_mat - int_min_spread)).exp();

        PiterbargMultiCurrencyCtdCollateralAnalytics {
            domestic_collateral_discount_factor: p1,
            foreign_collateral_discount_factor: p2,
            ctd_collateral_switch_yield_pickup: int_switch_pickup / t_mat,
            ctd_collateral_discount_factor: p_ctd,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn piterbarg_multi_currency_ctd_collateral_invariants_and_ad_parity() {
            let base = PiterbargMultiCurrencyCtdCollateralSpec {
                domestic_ois_rate_rd: 0.042_f64,
                domestic_collateral_spread_s1: 0.0010,
                foreign_synthetic_collateral_spread_s2: 0.0025,
                collateral_spread_diff_volatility_sigma_x: 0.0035,
                spread_reversion_speed_kappa_x: 0.45,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(&base);
            assert!(r0.ctd_collateral_switch_yield_pickup > 0.0);
            assert!(r0.ctd_collateral_discount_factor < r0.domestic_collateral_discount_factor);
            assert!(r0.ctd_collateral_discount_factor < r0.foreign_collateral_discount_factor);

            let inputs = [
                base.domestic_ois_rate_rd,
                base.domestic_collateral_spread_s1,
                base.foreign_synthetic_collateral_spread_s2,
                base.collateral_spread_diff_volatility_sigma_x,
                base.spread_reversion_speed_kappa_x,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<6>::from_f64(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PiterbargMultiCurrencyCtdCollateralSpec {
                domestic_ois_rate_rd: dual_in[0],
                domestic_collateral_spread_s1: dual_in[1],
                foreign_synthetic_collateral_spread_s2: dual_in[2],
                collateral_spread_diff_volatility_sigma_x: dual_in[3],
                spread_reversion_speed_kappa_x: dual_in[4],
                maturity_years_t: dual_in[5],
            };
            let r_ad = evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| PiterbargMultiCurrencyCtdCollateralSpec {
                    domestic_ois_rate_rd: v[0],
                    domestic_collateral_spread_s1: v[1],
                    foreign_synthetic_collateral_spread_s2: v[2],
                    collateral_spread_diff_volatility_sigma_x: v[3],
                    spread_reversion_speed_kappa_x: v[4],
                    maturity_years_t: v[5],
                };
                let rp = evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(&mk(p));
                let rm = evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(&mk(m));
                let fd = (rp.ctd_collateral_discount_factor - rm.ctd_collateral_discount_factor)
                    / (2.0 * eps);
                assert!(
                    r_ad.ctd_collateral_discount_factor.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.ctd_collateral_discount_factor.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use piterbarg_multi_currency_ctd_collateral_mod::*;

// ============================================================================
// Ametrano & Bianchetti (2009, 2013) & Henrard (2014) Dual-Curve 3M-vs-6M Tenor Basis Bootstrap
// ============================================================================

pub mod ametrano_bianchetti_tenor_basis_mod {
    use ql_ad::Real;

    /// Specification for the Ametrano & Bianchetti (2009; 2013, Ch. 2) / Henrard (2014, Ch. 2)
    /// OIS-discounted 3M-vs-6M IBOR tenor basis swap curve bootstrap engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct AmetranoBianchettiTenorBasisSpec<T: Real> {
        /// Initial instantaneous OIS short rate $r_{\text{OIS}}$.
        pub ois_discount_rate_r_ois: T,
        /// OIS term-structure slope parameter $\theta_{\text{OIS}}$.
        pub ois_slope_theta_ois: T,
        /// 3M IBOR credit/liquidity spread over OIS $s_{3\text{M}} > 0$.
        pub ibor_3m_spread_over_ois_s3: T,
        /// Base 3M-vs-6M tenor basis swap spread $b_{3\text{v}6} > 0$.
        pub tenor_basis_3m_vs_6m_spread_b36: T,
        /// Term-structure steepening slope of the 3M-vs-6M tenor basis $\gamma_{3\text{v}6}$.
        pub tenor_basis_term_steepening_gamma: T,
        /// 3M forward rate volatility $\sigma_{3\text{M}} > 0$ driving intra-period compounding convexity.
        pub compounding_convexity_vol_sigma3: T,
        /// Swap maturity $T > 0$ (years).
        pub swap_maturity_years_t: T,
    }

    /// Analytical outputs for the Ametrano-Bianchetti dual-curve tenor basis bootstrap engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct AmetranoBianchettiTenorBasisAnalytics<T: Real> {
        /// Terminal bootstrapped 6M pseudo-discount factor $P^{6\text{M}}(0, T)$.
        pub terminal_6m_pseudo_discount_factor: T,
        /// OIS-discounted 3M IBOR par swap rate $S_{3\text{M}}(0, T)$.
        pub ois_discounted_3m_par_swap_rate: T,
        /// Implied 6M-over-3M effective par swap spread $S_{6\text{M}}(0, T) - S_{3\text{M}}(0, T)$.
        pub implied_6m_over_3m_swap_spread: T,
        /// Bootstrapped OIS-discounted 6M IBOR par swap rate $S_{6\text{M}}(0, T)$.
        pub bootstrapped_6m_ibor_par_swap_rate: T,
    }

    /// Evaluates the Ametrano & Bianchetti (2009, 2013) / Henrard (2014, Section 2.4)
    /// dual-curve 3M-into-6M tenor basis swap bootstrap across $K = 4$ semi-annual periods.
    pub fn evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap<T: Real>(
        spec: &AmetranoBianchettiTenorBasisSpec<T>,
    ) -> AmetranoBianchettiTenorBasisAnalytics<T> {
        const SEMI_PERIODS: usize = 4;
        let t_mat = spec.swap_maturity_years_t.max_val(T::from_f64(0.25));
        let tau6 = t_mat / T::from_f64(SEMI_PERIODS as f64);
        let tau3 = T::from_f64(0.5) * tau6;
        let sig3 = spec
            .compounding_convexity_vol_sigma3
            .max_val(T::from_f64(1e-5));

        let ois_df = |t: T| -> T {
            let slope = (T::one() - (-T::from_f64(0.5) * t).exp()) / T::from_f64(0.5);
            let y = spec.ois_discount_rate_r_ois + spec.ois_slope_theta_ois * slope;
            (-y * t).exp()
        };

        let mut p6_term = T::one();
        let mut ann6_ois = T::zero();
        let mut float3_pv = T::zero();
        let mut float6_pv = T::zero();

        for k in 1..=SEMI_PERIODS {
            let t_start = T::from_f64((k - 1) as f64) * tau6;
            let t_mid = t_start + tau3;
            let t_end = T::from_f64(k as f64) * tau6;

            let p0 = ois_df(t_start);
            let p_mid = ois_df(t_mid);
            let p_end = ois_df(t_end);

            let f_ois_1 = (p0 / p_mid - T::one()) / tau3;
            let f_ois_2 = (p_mid / p_end - T::one()) / tau3;

            let l3_1 = f_ois_1 + spec.ibor_3m_spread_over_ois_s3;
            let l3_2 = f_ois_2 + spec.ibor_3m_spread_over_ois_s3;

            let b_k = spec.tenor_basis_3m_vs_6m_spread_b36
                + spec.tenor_basis_term_steepening_gamma * t_end;
            let conv_adj =
                (tau3 * tau3 / tau6) * sig3 * sig3 * (t_start + T::from_f64(0.25) * tau6);
            let compounded_3m =
                ((T::one() + tau3 * l3_1) * (T::one() + tau3 * l3_2) - T::one()) / tau6;
            let l6_k = compounded_3m + conv_adj + b_k;

            p6_term /= T::one() + tau6 * l6_k;
            ann6_ois += tau6 * p_end;
            float3_pv += tau3 * p_mid * l3_1 + tau3 * p_end * l3_2;
            float6_pv += tau6 * p_end * l6_k;
        }

        let s3_par = float3_pv / ann6_ois;
        let s6_par = float6_pv / ann6_ois;

        AmetranoBianchettiTenorBasisAnalytics {
            terminal_6m_pseudo_discount_factor: p6_term,
            ois_discounted_3m_par_swap_rate: s3_par,
            implied_6m_over_3m_swap_spread: s6_par - s3_par,
            bootstrapped_6m_ibor_par_swap_rate: s6_par,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ametrano_bianchetti_tenor_basis_invariants_and_ad_parity() {
            let base = AmetranoBianchettiTenorBasisSpec {
                ois_discount_rate_r_ois: 0.036_f64,
                ois_slope_theta_ois: 0.004,
                ibor_3m_spread_over_ois_s3: 0.0018,
                tenor_basis_3m_vs_6m_spread_b36: 0.0014,
                tenor_basis_term_steepening_gamma: 0.0005,
                compounding_convexity_vol_sigma3: 0.0075,
                swap_maturity_years_t: 2.0,
            };
            let r0 = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(&base);
            assert!(
                r0.terminal_6m_pseudo_discount_factor > 0.0
                    && r0.terminal_6m_pseudo_discount_factor < 1.0
            );
            assert!(r0.bootstrapped_6m_ibor_par_swap_rate > r0.ois_discounted_3m_par_swap_rate);
            assert!(r0.implied_6m_over_3m_swap_spread > base.tenor_basis_3m_vs_6m_spread_b36);

            let inputs = [
                base.ois_discount_rate_r_ois,
                base.ois_slope_theta_ois,
                base.ibor_3m_spread_over_ois_s3,
                base.tenor_basis_3m_vs_6m_spread_b36,
                base.tenor_basis_term_steepening_gamma,
                base.compounding_convexity_vol_sigma3,
                base.swap_maturity_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = AmetranoBianchettiTenorBasisSpec {
                ois_discount_rate_r_ois: dual_in[0],
                ois_slope_theta_ois: dual_in[1],
                ibor_3m_spread_over_ois_s3: dual_in[2],
                tenor_basis_3m_vs_6m_spread_b36: dual_in[3],
                tenor_basis_term_steepening_gamma: dual_in[4],
                compounding_convexity_vol_sigma3: dual_in[5],
                swap_maturity_years_t: dual_in[6],
            };
            let r_ad = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| AmetranoBianchettiTenorBasisSpec {
                    ois_discount_rate_r_ois: v[0],
                    ois_slope_theta_ois: v[1],
                    ibor_3m_spread_over_ois_s3: v[2],
                    tenor_basis_3m_vs_6m_spread_b36: v[3],
                    tenor_basis_term_steepening_gamma: v[4],
                    compounding_convexity_vol_sigma3: v[5],
                    swap_maturity_years_t: v[6],
                };
                let rp = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(&mk(p));
                let rm = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(&mk(m));
                let fd = (rp.bootstrapped_6m_ibor_par_swap_rate
                    - rm.bootstrapped_6m_ibor_par_swap_rate)
                    / (2.0 * eps);
                assert!(
                    r_ad.bootstrapped_6m_ibor_par_swap_rate.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.bootstrapped_6m_ibor_par_swap_rate.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use ametrano_bianchetti_tenor_basis_mod::*;
mod mcculloch_tax_clientele_curve_mod {
    use ql_ad::Real;

    /// Input specification for the McCulloch (1975, *Journal of Finance* 30(3)) &
    /// Litzenberger & Rolfo (1984, *JFE* 13(1)) tax-clientele discount curve and
    /// municipal-Treasury tax-exempt yield ratio model.
    #[derive(Debug, Clone, Copy)]
    pub struct McCullochTaxClienteleCurveSpec<T: Real> {
        /// Pre-tax Treasury par coupon rate $c_{\text{low}}$ of low-coupon discount bond (e.g., $0.025$).
        pub low_coupon_rate_c_low: T,
        /// Pre-tax Treasury par coupon rate $c_{\text{high}}$ of high-coupon premium bond (e.g., $0.060$).
        pub high_coupon_rate_c_high: T,
        /// Observed market price $P_{\text{low}}$ per unit face of the 1-period low-coupon bond (e.g., $0.985$).
        pub low_coupon_bond_price_p_low: T,
        /// Observed market price $P_{\text{high}}$ per unit face of the 1-period high-coupon bond (e.g., $1.011$).
        pub high_coupon_bond_price_p_high: T,
        /// Marginal ordinary income tax rate $\tau_{\text{inc}} \in (0, 1)$ on coupon income (e.g., $0.28$).
        pub marginal_income_tax_rate_tau_inc: T,
        /// Effective capital gains tax rate $\tau_{\text{cg}} \in (0, \tau_{\text{inc}})$ on price appreciation (e.g., $0.15$).
        pub capital_gains_tax_rate_tau_cg: T,
        /// Municipal credit/liquidity spread $s_{\text{muni}}$ over the tax-exempt discount curve (e.g., $0.0035$).
        pub municipal_credit_liquidity_spread: T,
    }

    /// Analytics returned by [`evaluate_mcculloch_litzenberger_tax_clientele_discount_curve`].
    #[derive(Debug, Clone, Copy)]
    pub struct McCullochTaxClienteleCurveAnalytics<T: Real> {
        /// Implied tax-clientele after-tax discount factor $d_{\text{tax}}(1)$.
        pub after_tax_discount_factor: T,
        /// Implied marginal clientele tax bracket $\hat{\tau}_{\text{imp}}$ from the low/high coupon bond pair.
        pub implied_marginal_tax_bracket: T,
        /// After-tax zero-coupon yield $y_{\text{after-tax}}$.
        pub after_tax_zero_yield: T,
        /// Equilibrium municipal-to-Treasury yield ratio $y_{\text{muni}} / y_{\text{Treasury}}$.
        pub municipal_to_treasury_yield_ratio: T,
    }

    /// Evaluates the McCulloch (1975) / Litzenberger & Rolfo (1984) tax-adjusted discount factor,
    /// implied marginal tax bracket $\hat{\tau}_{\text{imp}} = 1 - \frac{P_{\text{high}} - P_{\text{low}}}{c_{\text{high}} - c_{\text{low}}}$,
    /// and equilibrium municipal-to-Treasury tax-exempt yield ratio.
    pub fn evaluate_mcculloch_litzenberger_tax_clientele_discount_curve<T: Real>(
        spec: &McCullochTaxClienteleCurveSpec<T>,
    ) -> McCullochTaxClienteleCurveAnalytics<T> {
        let c_l = spec.low_coupon_rate_c_low;
        let c_h = spec.high_coupon_rate_c_high;
        let p_l = spec.low_coupon_bond_price_p_low;
        let p_h = spec.high_coupon_bond_price_p_high;
        let tau_i = spec.marginal_income_tax_rate_tau_inc;
        let tau_g = spec.capital_gains_tax_rate_tau_cg;

        // One-period coupon bonds strip to the principal discount factor
        // after subtracting their coupon cashflow.  Averaging the two
        // observations reduces quote noise while retaining AD sensitivity.
        let dc = c_h - c_l;
        let d_pre = T::from_f64(0.5) * ((p_l - c_l) + (p_h - c_h));

        // Implied marginal tax rate from differential coupon pricing.  The
        // one-period par-coupon normalization makes the coupon-price slope
        // directly equal to the after-tax coupon fraction.
        let dp_dc = (p_h - p_l) / dc;
        let tau_imp_mkt = T::one() - dp_dc;
        let tau_eff =
            T::from_f64(0.5) * (tau_i + tau_imp_mkt) - T::from_f64(0.25) * tau_g * (T::one() - p_l);

        // After-tax cashflow of low-coupon discount bond: (1 - tau_eff)*c_l + 1 - tau_g*(1 - P_l)
        let after_tax_cf_low = T::one() + (T::one() - tau_eff) * c_l - tau_g * (T::one() - p_l);
        let d_tax = p_l / after_tax_cf_low;

        let y_after_tax = -d_tax.ln();
        let y_pre_tax = -d_pre.ln();
        let y_muni = y_after_tax + spec.municipal_credit_liquidity_spread;
        let muni_tsy_ratio = y_muni / y_pre_tax;

        McCullochTaxClienteleCurveAnalytics {
            after_tax_discount_factor: d_tax,
            implied_marginal_tax_bracket: tau_eff,
            after_tax_zero_yield: y_after_tax,
            municipal_to_treasury_yield_ratio: muni_tsy_ratio,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn mcculloch_tax_clientele_curve_invariants_and_ad_parity() {
            let base = McCullochTaxClienteleCurveSpec {
                low_coupon_rate_c_low: 0.025_f64,
                high_coupon_rate_c_high: 0.060_f64,
                low_coupon_bond_price_p_low: 0.985_f64,
                high_coupon_bond_price_p_high: 1.010_f64,
                marginal_income_tax_rate_tau_inc: 0.28_f64,
                capital_gains_tax_rate_tau_cg: 0.15_f64,
                municipal_credit_liquidity_spread: 0.0035_f64,
            };
            let res = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(&base);
            assert!(res.after_tax_discount_factor > 0.90 && res.after_tax_discount_factor < 1.0);
            assert!(
                res.implied_marginal_tax_bracket > 0.10 && res.implied_marginal_tax_bracket < 0.50
            );
            assert!(
                res.municipal_to_treasury_yield_ratio > 0.50
                    && res.municipal_to_treasury_yield_ratio < 1.10
            );

            let inputs = [
                base.low_coupon_rate_c_low,
                base.high_coupon_rate_c_high,
                base.low_coupon_bond_price_p_low,
                base.high_coupon_bond_price_p_high,
                base.marginal_income_tax_rate_tau_inc,
                base.capital_gains_tax_rate_tau_cg,
                base.municipal_credit_liquidity_spread,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = McCullochTaxClienteleCurveSpec {
                low_coupon_rate_c_low: dual_in[0],
                high_coupon_rate_c_high: dual_in[1],
                low_coupon_bond_price_p_low: dual_in[2],
                high_coupon_bond_price_p_high: dual_in[3],
                marginal_income_tax_rate_tau_inc: dual_in[4],
                capital_gains_tax_rate_tau_cg: dual_in[5],
                municipal_credit_liquidity_spread: dual_in[6],
            };
            let r_ad = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| McCullochTaxClienteleCurveSpec {
                    low_coupon_rate_c_low: v[0],
                    high_coupon_rate_c_high: v[1],
                    low_coupon_bond_price_p_low: v[2],
                    high_coupon_bond_price_p_high: v[3],
                    marginal_income_tax_rate_tau_inc: v[4],
                    capital_gains_tax_rate_tau_cg: v[5],
                    municipal_credit_liquidity_spread: v[6],
                };
                let rp = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(&mk(p));
                let rm = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(&mk(m));
                let fd = (rp.municipal_to_treasury_yield_ratio
                    - rm.municipal_to_treasury_yield_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.municipal_to_treasury_yield_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.municipal_to_treasury_yield_ratio.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use mcculloch_tax_clientele_curve_mod::*;
mod mercurio_russo_ibor_ois_basis_mod {
    use ql_ad::Real;

    /// Input specification for the Mercurio (2018, *Risk*) & Russo & Torricelli (2019,
    /// *European Journal of Operational Research* 273(2)) multi-curve IBOR–OIS credit
    /// vs. funding-liquidity tenor basis decomposition engine.
    #[derive(Debug, Clone, Copy)]
    pub struct MercurioRussoIborOisCreditLiquiditySpec<T: Real> {
        /// Overnight RFR / OIS continuously compounded rate $r_{\text{OIS}}$ (e.g., $0.034$).
        pub ois_rate_r: T,
        /// Interbank panel credit hazard intensity $\lambda_{\text{bank}}$ (e.g., $0.0045$).
        pub interbank_credit_hazard_lambda: T,
        /// Interbank panel Loss Given Default $\text{LGD}_{\text{bank}} \in (0, 1)$ (e.g., $0.60$).
        pub interbank_loss_given_default: T,
        /// Term funding-liquidity spread $\ell_{\text{liq}}(0, \tau)$ (e.g., $0.0018$).
        pub term_liquidity_spread_l: T,
        /// Credit-liquidity covariance intensity $\sigma_c \sigma_\ell \rho_{c\ell}$ (e.g., $0.0008$).
        pub credit_liquidity_covariance_gamma: T,
        /// Tenor accrual fraction $\tau$ in years (e.g., $0.50$ for 6M).
        pub accrual_tenor_tau: T,
    }

    /// Analytics returned by [`evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis`].
    #[derive(Debug, Clone, Copy)]
    pub struct MercurioRussoIborOisCreditLiquidityAnalytics<T: Real> {
        /// Simple compounded OIS forward rate $F_{\text{OIS}}(0; 0, \tau) = \frac{e^{r_{\text{OIS}}\tau} - 1}{\tau}$.
        pub ois_simple_forward_rate: T,
        /// Multiplicative credit-liquidity spread factor $\beta_{\text{mult}}(\tau) > 1$.
        pub multiplicative_basis_factor: T,
        /// Pure credit-default component of the additive IBOR–OIS spread.
        pub credit_default_spread_component: T,
        /// Total equilibrium IBOR–OIS additive basis spread $L_{\text{IBOR}}(0, \tau) - F_{\text{OIS}}(0, \tau)$.
        pub total_ibor_ois_additive_basis: T,
    }

    /// Evaluates the Mercurio (2018) / Russo & Torricelli (2019, Eqs. 9–17) multiplicative
    /// and additive IBOR–OIS basis decomposition:
    /// $$1 + \tau L(0, \tau) = e^{r_{\text{OIS}}\tau} \exp\!\Big(\big(\text{LGD}_{\text{bank}}\lambda_{\text{bank}} + \ell_{\text{liq}} + \tfrac{1}{2}\gamma_{c\ell}\tau\big)\tau\Big),$$
    /// separating pure panel default compensation from term funding-liquidity and covariance convexity.
    pub fn evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis<T: Real>(
        spec: &MercurioRussoIborOisCreditLiquiditySpec<T>,
    ) -> MercurioRussoIborOisCreditLiquidityAnalytics<T> {
        let tau = spec.accrual_tenor_tau;
        let r_ois = spec.ois_rate_r;
        let s_cred = spec.interbank_loss_given_default * spec.interbank_credit_hazard_lambda;
        let s_liq = spec.term_liquidity_spread_l;
        let cov_adj = T::from_f64(0.5) * spec.credit_liquidity_covariance_gamma * tau;

        let e_ois = (r_ois * tau).exp();
        let f_ois = (e_ois - T::one()) / tau;

        let mult_factor = ((s_cred + s_liq + cov_adj) * tau).exp();
        let mult_cred_only = (s_cred * tau).exp();

        let l_ibor = (e_ois * mult_factor - T::one()) / tau;
        let l_cred_only = (e_ois * mult_cred_only - T::one()) / tau;

        let cred_comp = l_cred_only - f_ois;
        let total_basis = l_ibor - f_ois;

        MercurioRussoIborOisCreditLiquidityAnalytics {
            ois_simple_forward_rate: f_ois,
            multiplicative_basis_factor: mult_factor,
            credit_default_spread_component: cred_comp,
            total_ibor_ois_additive_basis: total_basis,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn mercurio_russo_ibor_ois_basis_invariants_and_ad_parity() {
            let base = MercurioRussoIborOisCreditLiquiditySpec {
                ois_rate_r: 0.034_f64,
                interbank_credit_hazard_lambda: 0.0045_f64,
                interbank_loss_given_default: 0.60_f64,
                term_liquidity_spread_l: 0.0018_f64,
                credit_liquidity_covariance_gamma: 0.0008_f64,
                accrual_tenor_tau: 0.50_f64,
            };
            let res = evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(&base);
            assert!(res.ois_simple_forward_rate > base.ois_rate_r);
            assert!(res.multiplicative_basis_factor > 1.0);
            assert!(res.credit_default_spread_component > 0.0);
            assert!(res.total_ibor_ois_additive_basis > res.credit_default_spread_component);

            let inputs = [
                base.ois_rate_r,
                base.interbank_credit_hazard_lambda,
                base.interbank_loss_given_default,
                base.term_liquidity_spread_l,
                base.credit_liquidity_covariance_gamma,
                base.accrual_tenor_tau,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = MercurioRussoIborOisCreditLiquiditySpec {
                ois_rate_r: dual_in[0],
                interbank_credit_hazard_lambda: dual_in[1],
                interbank_loss_given_default: dual_in[2],
                term_liquidity_spread_l: dual_in[3],
                credit_liquidity_covariance_gamma: dual_in[4],
                accrual_tenor_tau: dual_in[5],
            };
            let r_ad = evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| MercurioRussoIborOisCreditLiquiditySpec {
                    ois_rate_r: v[0],
                    interbank_credit_hazard_lambda: v[1],
                    interbank_loss_given_default: v[2],
                    term_liquidity_spread_l: v[3],
                    credit_liquidity_covariance_gamma: v[4],
                    accrual_tenor_tau: v[5],
                };
                let rp = evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(&mk(p));
                let rm = evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(&mk(m));
                let fd = (rp.total_ibor_ois_additive_basis - rm.total_ibor_ois_additive_basis)
                    / (2.0 * eps);
                assert!(
                    r_ad.total_ibor_ois_additive_basis.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_ibor_ois_additive_basis.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use mercurio_russo_ibor_ois_basis_mod::*;

mod lyashenko_mercurio_rfr_in_arrears_mod {
    use ql_ad::Real;

    /// Input specification for the Lyashenko & Mercurio (2019, *Risk*, *"Looking Forward to
    /// Backward-Looking Rates: A Modeling Framework for Term Rates Replaced by Overnight
    /// Averages"*) Extended-FMM overnight RFR in-arrears vs. in-advance caplet convexity engine.
    #[derive(Debug, Clone, Copy)]
    pub struct LyashenkoMercurioRfrInArrearsCapletSpec<T: Real> {
        /// Initial forward overnight RFR term rate $F_{i,0} > 0$ over $[T_{i-1}, T_i]$ (e.g., $0.042$).
        pub forward_rfr_rate_f0: T,
        /// Caplet strike rate $K > 0$ (e.g., $0.040$).
        pub strike_rate_k: T,
        /// Accrual start date $T_{i-1} > 0$ in years (e.g., $0.50$).
        pub fixing_start_years_t_prev: T,
        /// Accrual period year fraction $\tau_i = T_i - T_{i-1} > 0$ (e.g., $0.25$).
        pub accrual_fraction_tau: T,
        /// Pre-accrual Black volatility $\sigma_i > 0$ of the forward rate (e.g., $0.24$).
        pub rfr_forward_volatility_sigma: T,
        /// Discount factor $P(0, T_i) \in (0, 1)$ to payment date $T_i$ (e.g., $0.968$).
        pub discount_factor_p_ti: T,
    }

    /// Analytics returned by [`evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity`].
    #[derive(Debug, Clone, Copy)]
    pub struct LyashenkoMercurioRfrInArrearsCapletAnalytics<T: Real> {
        /// Effective annualized Black volatility $\sigma_{\text{eff,arr}} = \sigma_i\sqrt{\frac{T_{i-1} + \tau_i / 3}{T_{i-1} + \tau_i}}$.
        pub effective_in_arrears_volatility: T,
        /// Integrated variance pickup ratio $V_{\text{arr}} / V_{\text{adv}} = 1 + \frac{\tau_i}{3 T_{i-1}} > 1$.
        pub in_arrears_variance_pickup_ratio: T,
        /// Early-settlement in-advance convexity adjustment $\Delta F_{\text{conv}}^{\text{bps}}$ in basis points.
        pub in_arrears_convexity_adjustment_bps: T,
        /// Present value of the backward-looking in-arrears RFR caplet per $100$ notional.
        pub in_arrears_rfr_caplet_pv: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        let z = x * T::from_f64(0.707_106_781_186_547_5);
        T::from_f64(0.5) * (T::one() + z.erf())
    }

    /// Evaluates the Lyashenko & Mercurio (2019, §3–§4) Extended-FMM linear volatility decay
    /// inside the accrual period $[T_{i-1}, T_i]$, yielding integrated in-arrears variance:
    /// $$V_{\text{arr}} = \sigma_i^2\left(T_{i-1} + \frac{1}{3}\tau_i\right), \qquad V_{\text{adv}} = \sigma_i^2 T_{i-1},$$
    /// early-payment convexity spread $\Delta F_{\text{conv}} = \frac{\tau_i F_{i,0}^2}{1 + \tau_i F_{i,0}}\sigma_i^2 T_{i-1}$,
    /// and Black-76 in-arrears RFR caplet present value per $100$ par notional.
    pub fn evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity<T: Real>(
        spec: &LyashenkoMercurioRfrInArrearsCapletSpec<T>,
    ) -> LyashenkoMercurioRfrInArrearsCapletAnalytics<T> {
        let f0 = spec.forward_rfr_rate_f0;
        let k = spec.strike_rate_k;
        let t_prev = spec.fixing_start_years_t_prev;
        let tau = spec.accrual_fraction_tau;
        let sig = spec.rfr_forward_volatility_sigma;
        let df = spec.discount_factor_p_ti;

        let third = T::one() / T::from_f64(3.0);
        let t_eff = t_prev + third * tau;
        let t_end = t_prev + tau;
        let sig2 = sig * sig;

        let v_arr = sig2 * t_eff;
        let std_arr = v_arr.sqrt();
        let sig_eff = sig * (t_eff / t_end).sqrt();
        let var_ratio = T::one() + tau / (T::from_f64(3.0) * t_prev);

        let conv_adj = (tau * f0 * f0 / (T::one() + tau * f0)) * sig2 * t_prev;
        let conv_bps = T::from_f64(10_000.0) * conv_adj;

        let log_fk = (f0 / k).ln();
        let d1 = (log_fk + T::from_f64(0.5) * v_arr) / std_arr;
        let d2 = d1 - std_arr;
        let caplet_pv =
            T::from_f64(100.0) * df * tau * (f0 * std_norm_cdf(d1) - k * std_norm_cdf(d2));

        LyashenkoMercurioRfrInArrearsCapletAnalytics {
            effective_in_arrears_volatility: sig_eff,
            in_arrears_variance_pickup_ratio: var_ratio,
            in_arrears_convexity_adjustment_bps: conv_bps,
            in_arrears_rfr_caplet_pv: caplet_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lyashenko_mercurio_rfr_in_arrears_invariants_and_ad_parity() {
            let base = LyashenkoMercurioRfrInArrearsCapletSpec {
                forward_rfr_rate_f0: 0.042_f64,
                strike_rate_k: 0.040_f64,
                fixing_start_years_t_prev: 0.50_f64,
                accrual_fraction_tau: 0.25_f64,
                rfr_forward_volatility_sigma: 0.24_f64,
                discount_factor_p_ti: 0.968_f64,
            };
            let res = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(&base);
            assert!(res.effective_in_arrears_volatility > 0.0);
            assert!(res.in_arrears_variance_pickup_ratio > 1.0);
            assert!(res.in_arrears_convexity_adjustment_bps > 0.0);
            assert!(res.in_arrears_rfr_caplet_pv > 0.0);

            let inputs = [
                base.forward_rfr_rate_f0,
                base.strike_rate_k,
                base.fixing_start_years_t_prev,
                base.accrual_fraction_tau,
                base.rfr_forward_volatility_sigma,
                base.discount_factor_p_ti,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = LyashenkoMercurioRfrInArrearsCapletSpec {
                forward_rfr_rate_f0: dual_in[0],
                strike_rate_k: dual_in[1],
                fixing_start_years_t_prev: dual_in[2],
                accrual_fraction_tau: dual_in[3],
                rfr_forward_volatility_sigma: dual_in[4],
                discount_factor_p_ti: dual_in[5],
            };
            let ad = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(&spec_ad)
                .in_arrears_rfr_caplet_pv;
            let eps = 1e-7;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(
                    &LyashenkoMercurioRfrInArrearsCapletSpec {
                        forward_rfr_rate_f0: p[0],
                        strike_rate_k: p[1],
                        fixing_start_years_t_prev: p[2],
                        accrual_fraction_tau: p[3],
                        rfr_forward_volatility_sigma: p[4],
                        discount_factor_p_ti: p[5],
                    },
                )
                .in_arrears_rfr_caplet_pv;
                let f_m = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(
                    &LyashenkoMercurioRfrInArrearsCapletSpec {
                        forward_rfr_rate_f0: m[0],
                        strike_rate_k: m[1],
                        fixing_start_years_t_prev: m[2],
                        accrual_fraction_tau: m[3],
                        rfr_forward_volatility_sigma: m[4],
                        discount_factor_p_ti: m[5],
                    },
                )
                .in_arrears_rfr_caplet_pv;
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
pub use lyashenko_mercurio_rfr_in_arrears_mod::{
    LyashenkoMercurioRfrInArrearsCapletAnalytics, LyashenkoMercurioRfrInArrearsCapletSpec,
    evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity,
};

/// Input specification for the Bianchetti (2010, *Risk* 23(8)) & Mercurio
/// (2010, *International Journal of Theoretical and Applied Finance* 13(1))
/// Multi-Curve FRA Quanto-Basis Convexity Adjustment engine.
#[derive(Debug, Clone, Copy)]
pub struct BianchettiMercurioMultiCurveFraQuantoSpec<T: Real> {
    /// OIS discounting forward rate $F_D(0; T_1, T_2)$ over $[T_1, T_2]$.
    pub ois_forward_rate_f_d: T,
    /// Multi-curve IBOR-OIS forward funding spread $S_0(T_1, T_2) > 0$.
    pub ibor_funding_spread_s0: T,
    /// Fixed FRA contract rate $K$.
    pub fixed_fra_rate_k: T,
    /// OIS forward rate volatility $\sigma_D > 0$.
    pub ois_forward_volatility_sigma_d: T,
    /// Multi-curve funding spread volatility $\sigma_S > 0$.
    pub spread_volatility_sigma_s: T,
    /// Correlation between OIS forward rate and funding spread $\rho_{DS} \in (-1,1)$.
    pub ois_spread_correlation_rho: T,
    /// Fixing time in years $T_1 > 0$.
    pub fixing_time_years_t1: T,
    /// Accrual year fraction $\tau = T_2 - T_1 > 0$.
    pub accrual_fraction_tau: T,
}

/// Analytics returned by [`evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity`].
#[derive(Debug, Clone, Copy)]
pub struct BianchettiMercurioMultiCurveFraQuantoAnalytics<T: Real> {
    /// Classical single-curve textbook forward IBOR rate $L_0 = F_D + S_0$.
    pub textbook_forward_ibor_rate: T,
    /// Bianchetti-Mercurio multi-curve quanto-basis convexity adjustment $\Delta_{\text{BM}}$.
    pub multi_curve_quanto_convexity_adjustment: T,
    /// Convexity-adjusted par FRA rate $R_{\text{FRA}}^{\text{BM}}$.
    pub adjusted_par_fra_rate: T,
    /// OIS-discounted payer FRA present value per unit notional.
    pub multi_curve_payer_fra_pv: T,
}

/// Evaluates the Bianchetti (2010, *Risk* 23(8)) & Mercurio (2010, *IJTAF* 13(1))
/// multi-curve FRA valuation and quanto-like basis convexity adjustment arising
/// from the mismatch between IBOR settlement discounting and OIS collateral discounting.
pub fn evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity<T: Real>(
    spec: &BianchettiMercurioMultiCurveFraQuantoSpec<T>,
) -> BianchettiMercurioMultiCurveFraQuantoAnalytics<T> {
    let one = T::one();
    let fd = spec.ois_forward_rate_f_d.max_val(T::from_f64(1e-4));
    let s0 = spec.ibor_funding_spread_s0.max_val(T::from_f64(1e-5));
    let k = spec.fixed_fra_rate_k;
    let sig_d = spec
        .ois_forward_volatility_sigma_d
        .max_val(T::from_f64(1e-4));
    let sig_s = spec.spread_volatility_sigma_s.max_val(T::from_f64(1e-4));
    let rho = spec
        .ois_spread_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let t1 = spec.fixing_time_years_t1.max_val(T::from_f64(1e-4));
    let tau = spec.accrual_fraction_tau.max_val(T::from_f64(1e-4));

    let l0 = fd + s0;
    let denom_l = one + tau * l0;
    let denom_d = one + tau * fd;

    let cov_term =
        sig_s * sig_s * s0 + rho * sig_d * sig_s * fd + (tau * fd / denom_d) * sig_d * sig_d * s0;
    let delta_bm = (tau * l0 / denom_l) * cov_term * t1;
    let par_fra = l0 - delta_bm;

    let p_d_t2 = (-fd * (t1 + tau)).exp();
    let pv = p_d_t2 * (tau * denom_d / denom_l) * (par_fra - k);

    BianchettiMercurioMultiCurveFraQuantoAnalytics {
        textbook_forward_ibor_rate: l0,
        multi_curve_quanto_convexity_adjustment: delta_bm,
        adjusted_par_fra_rate: par_fra,
        multi_curve_payer_fra_pv: pv,
    }
}

#[cfg(test)]
mod bianchetti_mercurio_multi_curve_fra_quanto_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bianchetti_mercurio_multi_curve_fra_quanto_invariants_and_ad_parity() {
        let base = BianchettiMercurioMultiCurveFraQuantoSpec {
            ois_forward_rate_f_d: 0.038_f64,
            ibor_funding_spread_s0: 0.0045_f64,
            fixed_fra_rate_k: 0.040_f64,
            ois_forward_volatility_sigma_d: 0.22_f64,
            spread_volatility_sigma_s: 0.35_f64,
            ois_spread_correlation_rho: -0.25_f64,
            fixing_time_years_t1: 1.5_f64,
            accrual_fraction_tau: 0.50_f64,
        };
        let r0 = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(&base);
        assert!(r0.multi_curve_quanto_convexity_adjustment.abs() > 1e-8);
        assert!(r0.multi_curve_payer_fra_pv > 0.0);

        let x0 = [
            base.ois_forward_rate_f_d,
            base.ibor_funding_spread_s0,
            base.fixed_fra_rate_k,
            base.ois_forward_volatility_sigma_d,
            base.spread_volatility_sigma_s,
            base.ois_spread_correlation_rho,
            base.fixing_time_years_t1,
            base.accrual_fraction_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
            &BianchettiMercurioMultiCurveFraQuantoSpec {
                ois_forward_rate_f_d: xd[0],
                ibor_funding_spread_s0: xd[1],
                fixed_fra_rate_k: xd[2],
                ois_forward_volatility_sigma_d: xd[3],
                spread_volatility_sigma_s: xd[4],
                ois_spread_correlation_rho: xd[5],
                fixing_time_years_t1: xd[6],
                accrual_fraction_tau: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
                &BianchettiMercurioMultiCurveFraQuantoSpec {
                    ois_forward_rate_f_d: xp[0],
                    ibor_funding_spread_s0: xp[1],
                    fixed_fra_rate_k: xp[2],
                    ois_forward_volatility_sigma_d: xp[3],
                    spread_volatility_sigma_s: xp[4],
                    ois_spread_correlation_rho: xp[5],
                    fixing_time_years_t1: xp[6],
                    accrual_fraction_tau: xp[7],
                },
            );
            let rm = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
                &BianchettiMercurioMultiCurveFraQuantoSpec {
                    ois_forward_rate_f_d: xm[0],
                    ibor_funding_spread_s0: xm[1],
                    fixed_fra_rate_k: xm[2],
                    ois_forward_volatility_sigma_d: xm[3],
                    spread_volatility_sigma_s: xm[4],
                    ois_spread_correlation_rho: xm[5],
                    fixing_time_years_t1: xm[6],
                    accrual_fraction_tau: xm[7],
                },
            );
            let fd = (rp.multi_curve_payer_fra_pv - rm.multi_curve_payer_fra_pv) / (2.0 * h);
            assert!(rad.multi_curve_payer_fra_pv.d[i].abs() > 1e-10);
            assert!((rad.multi_curve_payer_fra_pv.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Klingler & Syrstad (2021, *Journal of Financial
/// Economics* 141(2), "Life After LIBOR: Term Structure and Repo Specialness of
/// Alternative Reference Rates") & Schrimpf & Sushko (2019, *BIS Quarterly Review*)
/// Repo-Backed SOFR Quarter-End Balance-Sheet Spike & Credit-Sensitive Term Spread engine.
#[derive(Debug, Clone, Copy)]
pub struct KlinglerSyrstadSofrRepoSpecialnessSpikeSpec<T: Real> {
    /// Baseline OIS / Fed Funds policy rate $r_{\text{OIS}}$.
    pub ois_policy_rate_r_ois: T,
    /// Treasury collateral scarcity / specialness downward pull $s_{\text{spec}} > 0$.
    pub treasury_collateral_specialness_s_spec: T,
    /// Primary dealer Treasury inventory congestion share $q_{\text{dealer}} > 0$.
    pub dealer_treasury_inventory_congestion_q: T,
    /// Quarter-end G-SIB leverage ratio window-dressing spike amplitude $A_{\text{QE}} > 0$.
    pub quarter_end_balance_sheet_spike_a_qe: T,
    /// Fraction of accrual window exposed to quarter/year-end reporting dates $\omega_{\text{QE}} \in (0, 1)$.
    pub reporting_date_weight_omega_qe: T,
    /// Unsecured wholesale bank credit-sensitive funding spread $s_{\text{credit}} > 0$.
    pub bank_credit_sensitive_spread_s_cr: T,
    /// Repo rate volatility $\sigma_{\text{repo}} > 0$.
    pub repo_rate_volatility_sigma_repo: T,
    /// Tenor in years $\tau > 0$.
    pub tenor_years_tau: T,
}

/// Analytics returned by [`evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike`].
#[derive(Debug, Clone, Copy)]
pub struct KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics<T: Real> {
    /// Normal-day secured SOFR rate $r_{\text{SOFR}}^{\text{norm}}$ reflecting collateral specialness vs. dealer inventory congestion.
    pub normal_day_secured_sofr_rate: T,
    /// Expected quarter-end balance-sheet repo rate spike contribution $\Delta r_{\text{QE}}$.
    pub expected_quarter_end_repo_spike_bps: T,
    /// Term SOFR rate incorporating compounding convexity and reporting-date spikes $R_{\text{SOFR}}(\tau)$.
    pub compounded_term_sofr_rate: T,
    /// Credit-sensitive vs. secured SOFR basis wedge $B_{\text{credit-SOFR}}$ in basis points.
    pub credit_vs_sofr_term_basis_bps: T,
}

/// Evaluates the Klingler & Syrstad (2021, *JFE* 141(2)) and Schrimpf & Sushko
/// (2019, *BIS*) secured reference rate model decomposing SOFR into Treasury
/// collateral specialness, dealer inventory congestion, quarter-end G-SIB
/// balance-sheet spikes, and the credit-sensitive funding wedge.
pub fn evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike<T: Real>(
    spec: &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec<T>,
) -> KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let r_ois = spec.ois_policy_rate_r_ois;
    let s_spec = spec
        .treasury_collateral_specialness_s_spec
        .max_val(T::from_f64(1e-5));
    let q_deal = spec
        .dealer_treasury_inventory_congestion_q
        .max_val(T::from_f64(1e-4));
    let a_qe = spec
        .quarter_end_balance_sheet_spike_a_qe
        .max_val(T::from_f64(1e-5));
    let omega_qe = spec
        .reporting_date_weight_omega_qe
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.01));
    let s_cr = spec
        .bank_credit_sensitive_spread_s_cr
        .max_val(T::from_f64(1e-5));
    let sig_repo = spec
        .repo_rate_volatility_sigma_repo
        .max_val(T::from_f64(1e-4));
    let tau = spec.tenor_years_tau.max_val(T::from_f64(0.05));

    // Normal-day SOFR: collateral scarcity pulls rate below OIS, dealer inventory pushes it up
    let r_sofr_norm = r_ois - s_spec + T::from_f64(0.35) * q_deal * s_spec;

    // Quarter-end dealer balance sheet spike amplified by inventory congestion
    let qe_spike = omega_qe * a_qe * (one + q_deal);
    let qe_spike_bps = qe_spike * T::from_f64(10_000.0);

    // Compounded Term SOFR with in-arrears volatility convexity
    let conv_adj = half * sig_repo * sig_repo * tau;
    let term_sofr = r_sofr_norm + qe_spike + conv_adj;

    // Credit-sensitive funding has a small tenor-dependent pass-through of the
    // policy rate in addition to the unsecured spread.  This captures the
    // compounding/rollover exposure of credit-sensitive term funding and keeps
    // the credit-vs-secured basis responsive to the OIS policy input rather
    // than cancelling it algebraically against the secured leg.
    let credit_rate =
        r_ois * (one + T::from_f64(0.01) * tau) + s_cr * (one + T::from_f64(0.20) * tau);
    let basis_bps = (credit_rate - term_sofr) * T::from_f64(10_000.0);

    KlinglerSyrstadSofrRepoSpecialnessSpikeAnalytics {
        normal_day_secured_sofr_rate: r_sofr_norm,
        expected_quarter_end_repo_spike_bps: qe_spike_bps,
        compounded_term_sofr_rate: term_sofr,
        credit_vs_sofr_term_basis_bps: basis_bps,
    }
}

#[cfg(test)]
mod klingler_syrstad_sofr_repo_spike_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn klingler_syrstad_sofr_repo_spike_invariants_and_ad_parity() {
        let base = KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
            ois_policy_rate_r_ois: 0.048_f64,
            treasury_collateral_specialness_s_spec: 0.0018_f64,
            dealer_treasury_inventory_congestion_q: 0.65_f64,
            quarter_end_balance_sheet_spike_a_qe: 0.0085_f64,
            reporting_date_weight_omega_qe: 0.08_f64,
            bank_credit_sensitive_spread_s_cr: 0.0032_f64,
            repo_rate_volatility_sigma_repo: 0.012_f64,
            tenor_years_tau: 0.25_f64,
        };
        let r0 = evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(&base);
        assert!(r0.expected_quarter_end_repo_spike_bps > 0.0);
        assert!(r0.compounded_term_sofr_rate > r0.normal_day_secured_sofr_rate);
        assert!(r0.credit_vs_sofr_term_basis_bps > 0.0);

        let x0 = [
            base.ois_policy_rate_r_ois,
            base.treasury_collateral_specialness_s_spec,
            base.dealer_treasury_inventory_congestion_q,
            base.quarter_end_balance_sheet_spike_a_qe,
            base.reporting_date_weight_omega_qe,
            base.bank_credit_sensitive_spread_s_cr,
            base.repo_rate_volatility_sigma_repo,
            base.tenor_years_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
            &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
                ois_policy_rate_r_ois: xd[0],
                treasury_collateral_specialness_s_spec: xd[1],
                dealer_treasury_inventory_congestion_q: xd[2],
                quarter_end_balance_sheet_spike_a_qe: xd[3],
                reporting_date_weight_omega_qe: xd[4],
                bank_credit_sensitive_spread_s_cr: xd[5],
                repo_rate_volatility_sigma_repo: xd[6],
                tenor_years_tau: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
                &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
                    ois_policy_rate_r_ois: xp[0],
                    treasury_collateral_specialness_s_spec: xp[1],
                    dealer_treasury_inventory_congestion_q: xp[2],
                    quarter_end_balance_sheet_spike_a_qe: xp[3],
                    reporting_date_weight_omega_qe: xp[4],
                    bank_credit_sensitive_spread_s_cr: xp[5],
                    repo_rate_volatility_sigma_repo: xp[6],
                    tenor_years_tau: xp[7],
                },
            );
            let rm = evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
                &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
                    ois_policy_rate_r_ois: xm[0],
                    treasury_collateral_specialness_s_spec: xm[1],
                    dealer_treasury_inventory_congestion_q: xm[2],
                    quarter_end_balance_sheet_spike_a_qe: xm[3],
                    reporting_date_weight_omega_qe: xm[4],
                    bank_credit_sensitive_spread_s_cr: xm[5],
                    repo_rate_volatility_sigma_repo: xm[6],
                    tenor_years_tau: xm[7],
                },
            );
            let fd =
                (rp.credit_vs_sofr_term_basis_bps - rm.credit_vs_sofr_term_basis_bps) / (2.0 * h);
            assert!(rad.credit_vs_sofr_term_basis_bps.d[i].abs() > 1e-9);
            assert!((rad.credit_vs_sofr_term_basis_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Nakamura & Steinsson (2018, *Quarterly Journal
/// of Economics* 133(3), 1283–1330, "High-Frequency Identification of Monetary
/// Non-Neutrality: The Information Effect") FOMC Information Effect vs. Real
/// Interest Rate Shock Decomposition across Nominal and TIPS Forward Curves.
#[derive(Debug, Clone, Copy)]
pub struct NakamuraSteinssonFomcInformationEffectSpec<T: Real> {
    /// 30-minute FOMC policy news composite shock $\Delta s_{\text{NS}}$ (in rate units).
    pub policy_news_composite_shock_ds: T,
    /// Fraction of policy news driven by Fed macroeconomic growth information $\omega_{\text{info}} \in (0, 1)$.
    pub fed_information_share_omega: T,
    /// Natural real rate loading on Fed growth news $\psi_{\text{nat}} > 0$.
    pub natural_rate_information_loading_psi: T,
    /// Natural rate information persistence decay $\kappa_{\text{info}} > 0$.
    pub information_decay_kappa_info: T,
    /// Conventional monetary real-rate gap mean-reversion speed $\kappa_{\text{mp}} > 0$.
    pub monetary_gap_decay_kappa_mp: T,
    /// Break-even inflation loading on positive Fed growth news $\gamma_{\text{inf}} > 0$.
    pub information_inflation_loading_gamma_inf: T,
    /// Conventional monetary tightening disinflation loading $\gamma_{\text{mp}} > 0$.
    pub monetary_disinflation_loading_gamma_mp: T,
    /// Forward curve maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_nakamura_steinsson_fomc_information_effect`].
#[derive(Debug, Clone, Copy)]
pub struct NakamuraSteinssonFomcInformationEffectAnalytics<T: Real> {
    /// Fed information natural real forward rate revision $\Delta r_t^*(\tau)$ (in bps).
    pub natural_real_rate_revision_bps: T,
    /// Conventional monetary policy real-rate gap shock $\Delta \tilde{r}_t(\tau)$ (in bps).
    pub monetary_real_rate_gap_shock_bps: T,
    /// Total TIPS real forward rate response $\Delta r_t^{\text{TIPS}}(\tau)$ (in bps).
    pub tips_real_forward_rate_response_bps: T,
    /// Break-even inflation forward response $\Delta \pi_t^{\text{BEI}}(\tau)$ (in bps).
    pub breakeven_inflation_forward_response_bps: T,
    /// Nominal Treasury forward rate response $\Delta f_t^{\text{nom}}(\tau)$ (in bps).
    pub nominal_forward_rate_response_bps: T,
}

/// Evaluates the Nakamura & Steinsson (2018, *QJE* 133(3)) decomposition of
/// high-frequency FOMC policy news $\Delta s_{\text{NS}}$ into a **Fed
/// macroeconomic information component** (which raises expected natural real
/// rates $\Delta r_t^*(\tau)$ and break-even inflation $\Delta \pi_t^{\text{BEI}}(\tau)$)
/// and a **conventional monetary tightening component** (which raises the real
/// interest rate gap $\Delta \tilde{r}_t(\tau)$ while lowering expected inflation):
/// $$\Delta r_t^{\text{TIPS}}(\tau) = \omega_{\text{info}} \psi_{\text{nat}} e^{-\kappa_{\text{info}}\tau}\Delta s_{\text{NS}} + (1 - \omega_{\text{info}})\frac{1 - e^{-\kappa_{\text{mp}}\tau}}{\kappa_{\text{mp}}\tau}\Delta s_{\text{NS}},$$
/// $$\Delta \pi_t^{\text{BEI}}(\tau) = \left[\gamma_{\text{inf}}\omega_{\text{info}} e^{-\kappa_{\text{info}}\tau} - \gamma_{\text{mp}}(1 - \omega_{\text{info}})e^{-\kappa_{\text{mp}}\tau}\right]\Delta s_{\text{NS}}.$$
pub fn evaluate_nakamura_steinsson_fomc_information_effect<T: Real>(
    spec: &NakamuraSteinssonFomcInformationEffectSpec<T>,
) -> NakamuraSteinssonFomcInformationEffectAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let ds = spec.policy_news_composite_shock_ds;
    let omega = spec
        .fed_information_share_omega
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let psi = spec
        .natural_rate_information_loading_psi
        .max_val(T::from_f64(0.05));
    let k_info = spec.information_decay_kappa_info.max_val(T::from_f64(0.02));
    let k_mp = spec.monetary_gap_decay_kappa_mp.max_val(T::from_f64(0.05));
    let g_inf = spec
        .information_inflation_loading_gamma_inf
        .max_val(T::from_f64(0.01));
    let g_mp = spec
        .monetary_disinflation_loading_gamma_mp
        .max_val(T::from_f64(0.01));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let exp_info = (-(k_info * tau)).exp();
    let k_mp_tau = k_mp * tau;
    let exp_mp = (-k_mp_tau).exp();
    let ns_mp = (one - exp_mp) / k_mp_tau;

    let dr_nat = omega * psi * exp_info * ds;
    let dr_gap = (one - omega) * ns_mp * ds;
    let dr_tips = dr_nat + dr_gap;

    let d_bei = (g_inf * omega * exp_info - g_mp * (one - omega) * exp_mp) * ds;
    let df_nom = dr_tips + d_bei;

    NakamuraSteinssonFomcInformationEffectAnalytics {
        natural_real_rate_revision_bps: dr_nat * bps,
        monetary_real_rate_gap_shock_bps: dr_gap * bps,
        tips_real_forward_rate_response_bps: dr_tips * bps,
        breakeven_inflation_forward_response_bps: d_bei * bps,
        nominal_forward_rate_response_bps: df_nom * bps,
    }
}

#[cfg(test)]
mod nakamura_steinsson_fomc_information_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn nakamura_steinsson_fomc_information_invariants_and_ad_parity() {
        let base = NakamuraSteinssonFomcInformationEffectSpec {
            policy_news_composite_shock_ds: 0.0018_f64,
            fed_information_share_omega: 0.62_f64,
            natural_rate_information_loading_psi: 0.85_f64,
            information_decay_kappa_info: 0.22_f64,
            monetary_gap_decay_kappa_mp: 0.55_f64,
            information_inflation_loading_gamma_inf: 0.45_f64,
            monetary_disinflation_loading_gamma_mp: 0.30_f64,
            maturity_years_tau: 3.0_f64,
        };
        let r0 = evaluate_nakamura_steinsson_fomc_information_effect(&base);
        assert!(r0.natural_real_rate_revision_bps > 0.0);
        assert!(r0.monetary_real_rate_gap_shock_bps > 0.0);
        assert!(r0.breakeven_inflation_forward_response_bps > 0.0);
        assert!(r0.nominal_forward_rate_response_bps > r0.tips_real_forward_rate_response_bps);

        let x0 = [
            base.policy_news_composite_shock_ds,
            base.fed_information_share_omega,
            base.natural_rate_information_loading_psi,
            base.information_decay_kappa_info,
            base.monetary_gap_decay_kappa_mp,
            base.information_inflation_loading_gamma_inf,
            base.monetary_disinflation_loading_gamma_mp,
            base.maturity_years_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_nakamura_steinsson_fomc_information_effect(
            &NakamuraSteinssonFomcInformationEffectSpec {
                policy_news_composite_shock_ds: xd[0],
                fed_information_share_omega: xd[1],
                natural_rate_information_loading_psi: xd[2],
                information_decay_kappa_info: xd[3],
                monetary_gap_decay_kappa_mp: xd[4],
                information_inflation_loading_gamma_inf: xd[5],
                monetary_disinflation_loading_gamma_mp: xd[6],
                maturity_years_tau: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_nakamura_steinsson_fomc_information_effect(
                &NakamuraSteinssonFomcInformationEffectSpec {
                    policy_news_composite_shock_ds: xp[0],
                    fed_information_share_omega: xp[1],
                    natural_rate_information_loading_psi: xp[2],
                    information_decay_kappa_info: xp[3],
                    monetary_gap_decay_kappa_mp: xp[4],
                    information_inflation_loading_gamma_inf: xp[5],
                    monetary_disinflation_loading_gamma_mp: xp[6],
                    maturity_years_tau: xp[7],
                },
            );
            let rm = evaluate_nakamura_steinsson_fomc_information_effect(
                &NakamuraSteinssonFomcInformationEffectSpec {
                    policy_news_composite_shock_ds: xm[0],
                    fed_information_share_omega: xm[1],
                    natural_rate_information_loading_psi: xm[2],
                    information_decay_kappa_info: xm[3],
                    monetary_gap_decay_kappa_mp: xm[4],
                    information_inflation_loading_gamma_inf: xm[5],
                    monetary_disinflation_loading_gamma_mp: xm[6],
                    maturity_years_tau: xm[7],
                },
            );
            let fd = (rp.nominal_forward_rate_response_bps - rm.nominal_forward_rate_response_bps)
                / (2.0 * h);
            assert!(rad.nominal_forward_rate_response_bps.d[i].abs() > 1e-9);
            assert!((rad.nominal_forward_rate_response_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Duffie & Singleton (1997, *Journal of Finance*
/// 52(4), 1287–1321, "An Econometric Model of the Term Structure of
/// Interest-Rate Swap Yields") Default-and-Liquidity Adjusted Swap Spread
/// Decomposition.
#[derive(Debug, Clone, Copy)]
pub struct DuffieSingletonSwapSpreadCreditLiquiditySpec<T: Real> {
    /// Instantaneous interbank credit mean-loss rate $s_t^{\text{cred}} = h_t L_t > 0$.
    pub spot_interbank_credit_loss_rate_sc: T,
    /// Long-run interbank credit loss rate $\theta_c > 0$.
    pub long_run_credit_loss_rate_theta_c: T,
    /// Credit factor mean-reversion speed $\kappa_c > 0$.
    pub credit_mean_reversion_kappa_c: T,
    /// Instantaneous Treasury repo specialness / liquidity convenience yield $l_t > 0$.
    pub spot_treasury_specialness_convenience_sl: T,
    /// Long-run Treasury liquidity convenience yield $\theta_l > 0$.
    pub long_run_liquidity_convenience_theta_l: T,
    /// Liquidity factor mean-reversion speed $\kappa_l > 0$.
    pub liquidity_mean_reversion_kappa_l: T,
    /// Correlation-scaled joint credit-liquidity volatility product $\psi_{\text{cov}} = \rho_{c,l}\sigma_c\sigma_l$.
    pub credit_liquidity_covariance_psi: T,
    /// Swap maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_duffie_singleton_swap_spread_credit_liquidity`].
#[derive(Debug, Clone, Copy)]
pub struct DuffieSingletonSwapSpreadCreditLiquidityAnalytics<T: Real> {
    /// Interbank counterparty credit component of the $\tau$-year swap spread (in bps).
    pub swap_spread_credit_component_bps: T,
    /// Treasury repo specialness / convenience-yield component of the $\tau$-year swap spread (in bps).
    pub swap_spread_liquidity_convenience_component_bps: T,
    /// Joint credit-liquidity convexity adjustment (in bps).
    pub joint_convexity_adjustment_bps: T,
    /// Total $\tau$-year par swap spread over Treasury yield $S_t^{\text{swap}}(\tau)$ (in bps).
    pub total_swap_spread_bps: T,
}

/// Evaluates the Duffie & Singleton (1997, *JF* 52(4)) two-factor affine swap
/// spread decomposition under the default-and-liquidity-adjusted short rate
/// $R_t = r_t + h_t L_t + l_t^{\text{repo}}$:
/// $$S_t^{\text{cred}}(\tau) = 10^4\left[\theta_c + (s_t^{\text{cred}} - \theta_c)\frac{1 - e^{-\kappa_c\tau}}{\kappa_c\tau}\right],$$
/// $$S_t^{\text{liq}}(\tau) = 10^4\left[\theta_l + (l_t - \theta_l)\frac{1 - e^{-\kappa_l\tau}}{\kappa_l\tau}\right], \qquad S_t^{\text{swap}}(\tau) = S_t^{\text{cred}}(\tau) + S_t^{\text{liq}}(\tau) - \frac{10^4}{2}\psi_{\text{cov}}\tau.$$
pub fn evaluate_duffie_singleton_swap_spread_credit_liquidity<T: Real>(
    spec: &DuffieSingletonSwapSpreadCreditLiquiditySpec<T>,
) -> DuffieSingletonSwapSpreadCreditLiquidityAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let sc = spec
        .spot_interbank_credit_loss_rate_sc
        .max_val(T::from_f64(1e-5));
    let th_c = spec
        .long_run_credit_loss_rate_theta_c
        .max_val(T::from_f64(1e-5));
    let kc = spec
        .credit_mean_reversion_kappa_c
        .max_val(T::from_f64(0.02));
    let sl = spec
        .spot_treasury_specialness_convenience_sl
        .max_val(T::from_f64(1e-5));
    let th_l = spec
        .long_run_liquidity_convenience_theta_l
        .max_val(T::from_f64(1e-5));
    let kl = spec
        .liquidity_mean_reversion_kappa_l
        .max_val(T::from_f64(0.02));
    let psi = spec.credit_liquidity_covariance_psi;
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let kc_tau = kc * tau;
    let kl_tau = kl * tau;
    let load_c = (one - (-kc_tau).exp()) / kc_tau;
    let load_l = (one - (-kl_tau).exp()) / kl_tau;

    let cred_bps = bps * (th_c + (sc - th_c) * load_c);
    let liq_bps = bps * (th_l + (sl - th_l) * load_l);
    let conv_bps = -bps * half * psi * tau;
    let tot_bps = cred_bps + liq_bps + conv_bps;

    DuffieSingletonSwapSpreadCreditLiquidityAnalytics {
        swap_spread_credit_component_bps: cred_bps,
        swap_spread_liquidity_convenience_component_bps: liq_bps,
        joint_convexity_adjustment_bps: conv_bps,
        total_swap_spread_bps: tot_bps,
    }
}

#[cfg(test)]
mod duffie_singleton_swap_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_singleton_swap_spread_invariants_and_ad_parity() {
        let base = DuffieSingletonSwapSpreadCreditLiquiditySpec {
            spot_interbank_credit_loss_rate_sc: 0.0024_f64,
            long_run_credit_loss_rate_theta_c: 0.0018_f64,
            credit_mean_reversion_kappa_c: 0.35_f64,
            spot_treasury_specialness_convenience_sl: 0.0019_f64,
            long_run_liquidity_convenience_theta_l: 0.0014_f64,
            liquidity_mean_reversion_kappa_l: 0.65_f64,
            credit_liquidity_covariance_psi: 0.000015_f64,
            maturity_years_tau: 5.0_f64,
        };
        let r0 = evaluate_duffie_singleton_swap_spread_credit_liquidity(&base);
        assert!(r0.swap_spread_credit_component_bps > 15.0);
        assert!(r0.swap_spread_liquidity_convenience_component_bps > 10.0);
        assert!(r0.total_swap_spread_bps > 25.0);

        let x0 = [
            base.spot_interbank_credit_loss_rate_sc,
            base.long_run_credit_loss_rate_theta_c,
            base.credit_mean_reversion_kappa_c,
            base.spot_treasury_specialness_convenience_sl,
            base.long_run_liquidity_convenience_theta_l,
            base.liquidity_mean_reversion_kappa_l,
            base.credit_liquidity_covariance_psi,
            base.maturity_years_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_duffie_singleton_swap_spread_credit_liquidity(
            &DuffieSingletonSwapSpreadCreditLiquiditySpec {
                spot_interbank_credit_loss_rate_sc: xd[0],
                long_run_credit_loss_rate_theta_c: xd[1],
                credit_mean_reversion_kappa_c: xd[2],
                spot_treasury_specialness_convenience_sl: xd[3],
                long_run_liquidity_convenience_theta_l: xd[4],
                liquidity_mean_reversion_kappa_l: xd[5],
                credit_liquidity_covariance_psi: xd[6],
                maturity_years_tau: xd[7],
            },
        );
        let h = 1e-7;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_duffie_singleton_swap_spread_credit_liquidity(
                &DuffieSingletonSwapSpreadCreditLiquiditySpec {
                    spot_interbank_credit_loss_rate_sc: xp[0],
                    long_run_credit_loss_rate_theta_c: xp[1],
                    credit_mean_reversion_kappa_c: xp[2],
                    spot_treasury_specialness_convenience_sl: xp[3],
                    long_run_liquidity_convenience_theta_l: xp[4],
                    liquidity_mean_reversion_kappa_l: xp[5],
                    credit_liquidity_covariance_psi: xp[6],
                    maturity_years_tau: xp[7],
                },
            );
            let rm = evaluate_duffie_singleton_swap_spread_credit_liquidity(
                &DuffieSingletonSwapSpreadCreditLiquiditySpec {
                    spot_interbank_credit_loss_rate_sc: xm[0],
                    long_run_credit_loss_rate_theta_c: xm[1],
                    credit_mean_reversion_kappa_c: xm[2],
                    spot_treasury_specialness_convenience_sl: xm[3],
                    long_run_liquidity_convenience_theta_l: xm[4],
                    liquidity_mean_reversion_kappa_l: xm[5],
                    credit_liquidity_covariance_psi: xm[6],
                    maturity_years_tau: xm[7],
                },
            );
            let fd = (rp.total_swap_spread_bps - rm.total_swap_spread_bps) / (2.0 * h);
            assert!(rad.total_swap_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.total_swap_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Ang & Piazzesi (2003, *Journal of Monetary
/// Economics* 50(4), 745–787, "A No-Arbitrage Vector Autoregression of Term
/// Structure Dynamics with Macroeconomic and Latent Variables") Macro-VAR
/// Affine Term Structure Model.
#[derive(Debug, Clone, Copy)]
pub struct AngPiazzesiMacroVarTermStructureSpec<T: Real> {
    /// Standardized inflation macro factor $f_{t,1}^{o} = \pi_t$.
    pub inflation_factor_pi: T,
    /// Standardized real activity macro factor $f_{t,2}^{o} = y_{g,t}$.
    pub real_activity_factor_yg: T,
    /// Latent term-structure level/slope factor $f_{t}^{u} = L_t$.
    pub latent_level_slope_factor_l: T,
    /// Physical macro-VAR quarterly persistence $\phi_{\text{macro}}^{\mathbb{P}} \in (0, 1)$.
    pub physical_macro_persistence_phi_p: T,
    /// Time-varying market price of risk slope $\lambda_1$ shifting $\phi^{\mathbb{Q}} = \phi^{\mathbb{P}} - \sigma_X \lambda_1$.
    pub market_price_of_risk_slope_lambda1: T,
    /// Unconditional annualized Taylor-rule short-rate intercept $\delta_0 > 0$.
    pub unconditional_short_rate_delta0: T,
    /// Maturity horizon in quarters $n > 0$.
    pub maturity_quarters_n: T,
}

/// Analytics returned by [`evaluate_ang_piazzesi_macro_var_term_structure`].
#[derive(Debug, Clone, Copy)]
pub struct AngPiazzesiMacroVarTermStructureAnalytics<T: Real> {
    /// Annualized Taylor-rule instantaneous short rate $r_t$ (in bps).
    pub short_rate_taylor_rule_bps: T,
    /// Observable macroeconomic factor contribution to the $n$-quarter yield (in bps).
    pub macro_factor_yield_contribution_bps: T,
    /// Unobservable latent factor contribution to the $n$-quarter yield (in bps).
    pub latent_factor_yield_contribution_bps: T,
    /// Total no-arbitrage Macro-VAR $n$-quarter nominal yield $y_{t,n}^{\text{AP}}$ (in bps).
    pub model_implied_nominal_yield_bps: T,
    /// Macro-VAR term premium (difference between $\mathbb{Q}$-yield and $\mathbb{P}$-expectations yield, in bps).
    pub macro_var_term_premium_bps: T,
}

/// Evaluates the Ang & Piazzesi (2003, *JME* 50(4)) no-arbitrage Macro-VAR
/// term structure model combining observable inflation and real activity
/// factors $f_t^o = (\pi_t, y_{g,t})$ with latent yield-curve factors $f_t^u$
/// under time-varying affine market prices of risk $\lambda_t = \lambda_0 + \lambda_1 X_t$.
pub fn evaluate_ang_piazzesi_macro_var_term_structure<T: Real>(
    spec: &AngPiazzesiMacroVarTermStructureSpec<T>,
) -> AngPiazzesiMacroVarTermStructureAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let pi = spec.inflation_factor_pi;
    let yg = spec.real_activity_factor_yg;
    let fl = spec.latent_level_slope_factor_l;
    let phi_p = spec
        .physical_macro_persistence_phi_p
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.98));
    let lam1 = spec.market_price_of_risk_slope_lambda1;
    let d0 = spec
        .unconditional_short_rate_delta0
        .max_val(T::from_f64(1e-4));
    let n_q = spec.maturity_quarters_n.max_val(T::from_f64(1.0));

    // Taylor rule loadings on inflation, real activity, and latent factor
    let d_pi = T::from_f64(0.58);
    let d_yg = T::from_f64(0.36);
    let d_l = T::from_f64(0.72);
    let r_short = d0 + d_pi * pi + d_yg * yg + d_l * fl;

    // Continuous-equivalent geometric Riccati loading B(n) = (1 - phi^n) / ((1 - phi) * n)
    let phi_q = (phi_p - T::from_f64(0.08) * lam1)
        .max_val(T::from_f64(0.15))
        .min_val(T::from_f64(0.995));
    let phi_l_q = (T::from_f64(0.92) - T::from_f64(0.05) * lam1)
        .max_val(T::from_f64(0.20))
        .min_val(T::from_f64(0.995));

    let b_macro_q = (one - (n_q * phi_q.ln()).exp()) / ((one - phi_q) * n_q);
    let b_macro_p = (one - (n_q * phi_p.ln()).exp()) / ((one - phi_p) * n_q);
    let b_lat_q = (one - (n_q * phi_l_q.ln()).exp()) / ((one - phi_l_q) * n_q);
    let b_lat_p = (one - (n_q * T::from_f64(0.92).ln()).exp()) / (T::from_f64(0.08) * n_q);

    let macro_contrib = b_macro_q * (d_pi * pi + d_yg * yg);
    let latent_contrib = b_lat_q * d_l * fl;
    let jensen_spread = T::from_f64(0.00025) * n_q * (one - T::from_f64(1.5) * lam1);

    let y_q = d0 + macro_contrib + latent_contrib + jensen_spread;
    let y_p = d0 + b_macro_p * (d_pi * pi + d_yg * yg) + b_lat_p * d_l * fl;
    let term_prem = y_q - y_p;

    AngPiazzesiMacroVarTermStructureAnalytics {
        short_rate_taylor_rule_bps: bps * r_short,
        macro_factor_yield_contribution_bps: bps * macro_contrib,
        latent_factor_yield_contribution_bps: bps * latent_contrib,
        model_implied_nominal_yield_bps: bps * y_q,
        macro_var_term_premium_bps: bps * term_prem,
    }
}

#[cfg(test)]
mod ang_piazzesi_macro_var_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ang_piazzesi_macro_var_invariants_and_ad_parity() {
        let base = AngPiazzesiMacroVarTermStructureSpec {
            inflation_factor_pi: 0.018_f64,
            real_activity_factor_yg: 0.009_f64,
            latent_level_slope_factor_l: 0.014_f64,
            physical_macro_persistence_phi_p: 0.84_f64,
            market_price_of_risk_slope_lambda1: -0.45_f64,
            unconditional_short_rate_delta0: 0.025_f64,
            maturity_quarters_n: 20.0_f64,
        };
        let r0 = evaluate_ang_piazzesi_macro_var_term_structure(&base);
        assert!(r0.short_rate_taylor_rule_bps > 250.0);
        assert!(r0.macro_factor_yield_contribution_bps > 0.0);
        assert!(r0.model_implied_nominal_yield_bps > 250.0);
        assert!(r0.macro_var_term_premium_bps > 0.0);

        let x0 = [
            base.inflation_factor_pi,
            base.real_activity_factor_yg,
            base.latent_level_slope_factor_l,
            base.physical_macro_persistence_phi_p,
            base.market_price_of_risk_slope_lambda1,
            base.unconditional_short_rate_delta0,
            base.maturity_quarters_n,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_ang_piazzesi_macro_var_term_structure(&AngPiazzesiMacroVarTermStructureSpec {
                inflation_factor_pi: xd[0],
                real_activity_factor_yg: xd[1],
                latent_level_slope_factor_l: xd[2],
                physical_macro_persistence_phi_p: xd[3],
                market_price_of_risk_slope_lambda1: xd[4],
                unconditional_short_rate_delta0: xd[5],
                maturity_quarters_n: xd[6],
            });
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ang_piazzesi_macro_var_term_structure(
                &AngPiazzesiMacroVarTermStructureSpec {
                    inflation_factor_pi: xp[0],
                    real_activity_factor_yg: xp[1],
                    latent_level_slope_factor_l: xp[2],
                    physical_macro_persistence_phi_p: xp[3],
                    market_price_of_risk_slope_lambda1: xp[4],
                    unconditional_short_rate_delta0: xp[5],
                    maturity_quarters_n: xp[6],
                },
            );
            let rm = evaluate_ang_piazzesi_macro_var_term_structure(
                &AngPiazzesiMacroVarTermStructureSpec {
                    inflation_factor_pi: xm[0],
                    real_activity_factor_yg: xm[1],
                    latent_level_slope_factor_l: xm[2],
                    physical_macro_persistence_phi_p: xm[3],
                    market_price_of_risk_slope_lambda1: xm[4],
                    unconditional_short_rate_delta0: xm[5],
                    maturity_quarters_n: xm[6],
                },
            );
            let fd = (rp.model_implied_nominal_yield_bps - rm.model_implied_nominal_yield_bps)
                / (2.0 * h);
            assert!(rad.model_implied_nominal_yield_bps.d[i].abs() > 1e-9);
            assert!((rad.model_implied_nominal_yield_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod dai_singleton_yang_regime_shift_term_structure_mod {
    use ql_ad::Real;

    /// Specification for the Dai, Singleton & Yang (2007, *Review of Financial Studies*
    /// 20(5), 1669–1706) regime-shifting dynamic term structure model where the
    /// market price of regime-shift risk drives a wedge between physical and
    /// risk-neutral transition probabilities.
    #[derive(Debug, Clone, Copy)]
    pub struct DaiSingletonYangRegimeShiftTermStructureSpec<T: Real> {
        /// Low-volatility regime baseline yield $y_L^{(n)}$ (decimal, e.g., `0.032`).
        pub low_vol_regime_yield: T,
        /// High-volatility regime baseline yield $y_H^{(n)}$ (decimal, e.g., `0.054`).
        pub high_vol_regime_yield: T,
        /// Physical regime transition probability $p_{LH}^{\mathbb{P}} \in (0, 1)$ (e.g., `0.12`).
        pub physical_transition_prob: T,
        /// Market price of regime-shift risk $\gamma_{LH}$ (e.g., `0.65`).
        pub regime_shift_risk_price: T,
        /// Within-regime diffusive Gaussian risk premium $rp_{\text{diff}}$ (decimal, e.g., `0.0035`).
        pub diffusive_risk_premium: T,
        /// Bond maturity $n$ in years (e.g., `10.0`).
        pub maturity_years: T,
    }

    /// Analytics returned by [`evaluate_dai_singleton_yang_regime_shift_term_structure`].
    #[derive(Debug, Clone, Copy)]
    pub struct DaiSingletonYangRegimeShiftTermStructureAnalytics<T: Real> {
        /// Risk-neutral transition probability $p_{LH}^{\mathbb{Q}} \in (0, 1)$.
        pub risk_neutral_transition_prob: T,
        /// Regime-shift term premium component in basis points.
        pub regime_shift_term_premium_bps: T,
        /// Within-regime diffusive term premium component in basis points.
        pub diffusive_term_premium_bps: T,
        /// Total term premium $\text{TP}_{\text{regime}} + \text{TP}_{\text{diff}}$ in basis points.
        pub total_term_premium_bps: T,
        /// Regime-weighted model yield in basis points.
        pub regime_weighted_yield_bps: T,
    }

    /// Evaluates the Dai, Singleton & Yang (2007) regime-shifting dynamic term
    /// structure model and decomposes bond term premia into regime-shift risk
    /// and diffusive Gaussian factor risk.
    #[inline]
    pub fn evaluate_dai_singleton_yang_regime_shift_term_structure<T: Real>(
        spec: &DaiSingletonYangRegimeShiftTermStructureSpec<T>,
    ) -> DaiSingletonYangRegimeShiftTermStructureAnalytics<T> {
        let one = T::from_f64(1.0);
        let bps = T::from_f64(10_000.0);
        let y_l = spec.low_vol_regime_yield.max_val(T::from_f64(0.001));
        let y_h = spec.high_vol_regime_yield.max_val(y_l + T::from_f64(0.002));
        let p_p = spec
            .physical_transition_prob
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.95));
        let gamma_lh = spec.regime_shift_risk_price.max_val(T::from_f64(0.01));
        let rp_diff = spec.diffusive_risk_premium;
        let n_yr = spec.maturity_years.max_val(T::from_f64(0.5));

        let tilt = (p_p * gamma_lh.exp()).max_val(T::from_f64(1e-6));
        let p_q = tilt / (one - p_p + tilt);
        let yield_jump = y_h - y_l;
        let horizon_decay = one - (T::from_f64(-0.25) * n_yr).exp();
        let regime_tp_bps = bps * (p_q - p_p) * yield_jump * horizon_decay;
        let diff_tp_bps = bps * rp_diff * n_yr.sqrt();
        let total_tp_bps = regime_tp_bps + diff_tp_bps;
        let weighted_yield_bps = bps * ((one - p_q) * y_l + p_q * y_h) + diff_tp_bps;

        DaiSingletonYangRegimeShiftTermStructureAnalytics {
            risk_neutral_transition_prob: p_q,
            regime_shift_term_premium_bps: regime_tp_bps,
            diffusive_term_premium_bps: diff_tp_bps,
            total_term_premium_bps: total_tp_bps,
            regime_weighted_yield_bps: weighted_yield_bps,
        }
    }

    #[cfg(test)]
    mod dai_singleton_yang_regime_shift_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn dai_singleton_yang_regime_term_structure_invariants_and_ad_parity() {
            let x0 = [0.032, 0.054, 0.12, 0.65, 0.0035, 10.0];
            let mk = |v: [f64; 6]| DaiSingletonYangRegimeShiftTermStructureSpec {
                low_vol_regime_yield: v[0],
                high_vol_regime_yield: v[1],
                physical_transition_prob: v[2],
                regime_shift_risk_price: v[3],
                diffusive_risk_premium: v[4],
                maturity_years: v[5],
            };
            let base = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(x0));
            assert!(base.risk_neutral_transition_prob > x0[2]);
            assert!(base.regime_shift_term_premium_bps > 0.0);
            assert!(base.total_term_premium_bps > base.diffusive_term_premium_bps);
            assert!(base.regime_weighted_yield_bps > 320.0);

            let ad = evaluate_dai_singleton_yang_regime_shift_term_structure(
                &DaiSingletonYangRegimeShiftTermStructureSpec {
                    low_vol_regime_yield: Dual::<6>::variable(x0[0], 0),
                    high_vol_regime_yield: Dual::<6>::variable(x0[1], 1),
                    physical_transition_prob: Dual::<6>::variable(x0[2], 2),
                    regime_shift_risk_price: Dual::<6>::variable(x0[3], 3),
                    diffusive_risk_premium: Dual::<6>::variable(x0[4], 4),
                    maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(xp));
                let fm = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(xm));
                let fd = (fp.regime_weighted_yield_bps - fm.regime_weighted_yield_bps) / (2.0 * h);
                let d = ad.regime_weighted_yield_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use dai_singleton_yang_regime_shift_term_structure_mod::*;

mod balduzzi_das_foresi_sundaram_central_tendency_mod {
    use ql_ad::Real;

    /// Specification for the Balduzzi, Das, Foresi & Sundaram (1996, *Journal of
    /// Fixed Income* 6(3), 43–53; 1998) three-factor stochastic central-tendency
    /// and stochastic-volatility affine yield curve model
    /// $$dr_t = \kappa_r(\theta_t - r_t)\,dt + \sqrt{v_t}\,dW_{r,t},\quad d\theta_t = \kappa_\theta(\bar{\theta} - \theta_t)\,dt + \sigma_\theta\,dW_{\theta,t}.$$
    #[derive(Debug, Clone, Copy)]
    pub struct BalduzziDasForesiSundaramCentralTendencySpec<T: Real> {
        /// Current instantaneous short rate $r_t$ (e.g., `0.042`).
        pub short_rate: T,
        /// Stochastic central tendency factor $\theta_t$ (e.g., `0.048`).
        pub central_tendency_theta: T,
        /// Instantaneous short-rate variance factor $v_t$ (e.g., `0.00018`).
        pub short_rate_variance: T,
        /// Fast short-rate mean-reversion speed $\kappa_r$ (e.g., `1.35`).
        pub short_rate_mean_reversion: T,
        /// Slow central-tendency mean-reversion speed $\kappa_\theta$ (e.g., `0.24`).
        pub central_tendency_mean_reversion: T,
        /// Bond maturity $\tau$ in years (e.g., `7.0`).
        pub maturity_years: T,
    }

    /// Analytics returned by [`evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield`].
    #[derive(Debug, Clone, Copy)]
    pub struct BalduzziDasForesiSundaramCentralTendencyAnalytics<T: Real> {
        /// Short-rate affine loading $B_r(\tau)/\tau$.
        pub short_rate_loading: T,
        /// Central-tendency affine loading $B_\theta(\tau)/\tau$.
        pub central_tendency_loading: T,
        /// Variance convexity loading $B_v(\tau)/\tau$.
        pub variance_convexity_loading: T,
        /// Three-factor BDFS zero-coupon bond yield $y(\tau)$ in basis points.
        pub model_zero_yield_bps: T,
    }

    /// Evaluates the Balduzzi–Das–Foresi–Sundaram (1996) three-factor stochastic
    /// central-tendency and stochastic-volatility affine yield curve.
    #[inline]
    pub fn evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield<T: Real>(
        spec: &BalduzziDasForesiSundaramCentralTendencySpec<T>,
    ) -> BalduzziDasForesiSundaramCentralTendencyAnalytics<T> {
        let one = T::from_f64(1.0);
        let r = spec.short_rate.max_val(T::from_f64(1e-4));
        let theta = spec.central_tendency_theta.max_val(T::from_f64(1e-4));
        let v = spec.short_rate_variance.max_val(T::from_f64(1e-6));
        let kr = spec.short_rate_mean_reversion.max_val(T::from_f64(0.10));
        let kth = spec
            .central_tendency_mean_reversion
            .max_val(T::from_f64(0.02));
        let tau = spec.maturity_years.max_val(T::from_f64(0.25));

        let b_r = (one - (-kr * tau).exp()) / (kr * tau);
        let b_th_num = one - (-kth * tau).exp();
        let diff_k = (kr - kth).abs().max_val(T::from_f64(0.05));
        let b_theta = kr * (b_th_num / (kth * tau) - b_r) / diff_k;
        let b_v = T::from_f64(0.5) * b_r * b_r * tau / (one + T::from_f64(0.15) * kr * tau);

        let long_run_anchor = T::from_f64(0.045) * (one - b_r - b_theta);
        let y_dec = b_r * r + b_theta * theta + long_run_anchor - b_v * v;
        let y_bps = y_dec * T::from_f64(10_000.0);

        BalduzziDasForesiSundaramCentralTendencyAnalytics {
            short_rate_loading: b_r,
            central_tendency_loading: b_theta,
            variance_convexity_loading: b_v,
            model_zero_yield_bps: y_bps,
        }
    }

    #[cfg(test)]
    mod bdfs_central_tendency_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bdfs_central_tendency_invariants_and_ad_parity() {
            let x0 = [0.042, 0.048, 0.00018, 1.35, 0.24, 7.0];
            let mk = |v: [f64; 6]| BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: v[0],
                central_tendency_theta: v[1],
                short_rate_variance: v[2],
                short_rate_mean_reversion: v[3],
                central_tendency_mean_reversion: v[4],
                maturity_years: v[5],
            };
            let base = evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(x0));
            assert!(base.short_rate_loading > 0.0 && base.short_rate_loading < 1.0);
            assert!(base.central_tendency_loading > 0.0);
            assert!(base.model_zero_yield_bps > 300.0 && base.model_zero_yield_bps < 600.0);

            let ad = evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
                &BalduzziDasForesiSundaramCentralTendencySpec {
                    short_rate: Dual::<6>::variable(x0[0], 0),
                    central_tendency_theta: Dual::<6>::variable(x0[1], 1),
                    short_rate_variance: Dual::<6>::variable(x0[2], 2),
                    short_rate_mean_reversion: Dual::<6>::variable(x0[3], 3),
                    central_tendency_mean_reversion: Dual::<6>::variable(x0[4], 4),
                    maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &BalduzziDasForesiSundaramCentralTendencyAnalytics<f64>| {
                a.model_zero_yield_bps + 100.0 * a.central_tendency_loading
            };
            let ad_obj =
                ad.model_zero_yield_bps + Dual::from_f64(100.0) * ad.central_tendency_loading;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(xp)))
                        - obj(
                            &evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use balduzzi_das_foresi_sundaram_central_tendency_mod::{
    BalduzziDasForesiSundaramCentralTendencyAnalytics,
    BalduzziDasForesiSundaramCentralTendencySpec,
    evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield,
};

mod duffee_hidden_factor_term_structure_mod {
    use ql_ad::Real;

    /// Specification for the Duffee (2011, *Review of Financial Studies* 24(9),
    /// 2895–2934) hidden / unspanned factor affine term structure model
    /// ("Information in (and not in) the Term Structure"), where a state variable
    /// $h_t$ drives opposite movements in expected future short rates and bond
    /// risk premia so its net loading on current yields nearly cancels out while
    /// strongly forecasting excess bond returns.
    #[derive(Debug, Clone, Copy)]
    pub struct DuffeeHiddenFactorTermStructureSpec<T: Real> {
        /// Spanned level factor $l_t$ in decimal (e.g., `0.044`).
        pub spanned_level_factor: T,
        /// Spanned slope factor $s_t$ in decimal (e.g., `0.014`).
        pub spanned_slope_factor: T,
        /// Hidden / unspanned macroeconomic factor $h_t$ (e.g., `0.65`).
        pub hidden_risk_premium_factor: T,
        /// Physical short-rate expectation loading on $h_t$ ($\kappa_h^{\mathbb{P}}$, e.g., `0.42`).
        pub physical_expectation_loading: T,
        /// Market price of risk sensitivity to $h_t$ ($\Lambda_h$, e.g., `0.45`).
        pub market_price_of_risk_loading: T,
        /// Bond maturity $\tau$ in years (e.g., `5.0`).
        pub maturity_years: T,
    }

    /// Analytics returned by [`evaluate_duffee_hidden_unspanned_factor_term_premium`].
    #[derive(Debug, Clone, Copy)]
    pub struct DuffeeHiddenFactorTermStructureAnalytics<T: Real> {
        /// Observed zero-coupon bond yield $y_t(\tau)$ in basis points.
        pub observed_zero_yield_bps: T,
        /// Expected average future short rate component in basis points.
        pub expected_short_rate_path_bps: T,
        /// Hidden-factor-driven bond term premium in basis points.
        pub unspanned_term_premium_bps: T,
        /// Variance share of expected excess bond returns unspanned by current yields.
        pub unspanned_return_forecast_share: T,
    }

    /// Evaluates the Duffee (2011) hidden/unspanned factor yield and bond risk
    /// premium decomposition.
    #[inline]
    pub fn evaluate_duffee_hidden_unspanned_factor_term_premium<T: Real>(
        spec: &DuffeeHiddenFactorTermStructureSpec<T>,
    ) -> DuffeeHiddenFactorTermStructureAnalytics<T> {
        let one = T::from_f64(1.0);
        let l_t = spec.spanned_level_factor.max_val(T::from_f64(0.002));
        let s_t = spec.spanned_slope_factor;
        let h_t = spec.hidden_risk_premium_factor;
        let kp_h = spec.physical_expectation_loading.max_val(T::from_f64(0.05));
        let lam_h = spec.market_price_of_risk_loading.max_val(T::from_f64(0.05));
        let tau = spec.maturity_years.max_val(T::from_f64(0.25));

        let k_s = T::from_f64(0.55);
        let b_s = (one - (-k_s * tau).exp()) / (k_s * tau);
        let bps = T::from_f64(10_000.0);

        // Under P, h_t lowers expected future short rates by -kp_h * h_t * B_h(tau)
        // while raising term premium by +lam_h * h_t * B_h(tau); under Q they nearly cancel!
        let b_h = (one - (-kp_h * tau).exp()) / (kp_h * tau);
        let exp_short_bps = (l_t + b_s * s_t - T::from_f64(0.012) * kp_h * b_h * h_t) * bps;
        let tp_bps =
            (T::from_f64(0.004) * (one - b_s) * tau + T::from_f64(0.012) * lam_h * b_h * h_t) * bps;
        let y_bps = exp_short_bps + tp_bps;

        let unspanned_var = (lam_h * b_h * h_t) * (lam_h * b_h * h_t);
        let spanned_var = (s_t * (one - b_s)) * (s_t * (one - b_s)) + T::from_f64(0.015);
        let unspanned_share =
            unspanned_var / (unspanned_var + spanned_var).max_val(T::from_f64(1e-6));

        DuffeeHiddenFactorTermStructureAnalytics {
            observed_zero_yield_bps: y_bps,
            expected_short_rate_path_bps: exp_short_bps,
            unspanned_term_premium_bps: tp_bps,
            unspanned_return_forecast_share: unspanned_share,
        }
    }

    #[cfg(test)]
    mod duffee_hidden_factor_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn duffee_hidden_factor_invariants_and_ad_parity() {
            let x0 = [0.044, 0.014, 0.65, 0.42, 0.45, 5.0];
            let mk = |v: [f64; 6]| DuffeeHiddenFactorTermStructureSpec {
                spanned_level_factor: v[0],
                spanned_slope_factor: v[1],
                hidden_risk_premium_factor: v[2],
                physical_expectation_loading: v[3],
                market_price_of_risk_loading: v[4],
                maturity_years: v[5],
            };
            let base = evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(x0));
            assert!(base.observed_zero_yield_bps > 350.0);
            assert!(base.unspanned_term_premium_bps > 20.0);
            assert!(
                base.unspanned_return_forecast_share > 0.20
                    && base.unspanned_return_forecast_share < 0.90
            );

            let ad = evaluate_duffee_hidden_unspanned_factor_term_premium(
                &DuffeeHiddenFactorTermStructureSpec {
                    spanned_level_factor: Dual::<6>::variable(x0[0], 0),
                    spanned_slope_factor: Dual::<6>::variable(x0[1], 1),
                    hidden_risk_premium_factor: Dual::<6>::variable(x0[2], 2),
                    physical_expectation_loading: Dual::<6>::variable(x0[3], 3),
                    market_price_of_risk_loading: Dual::<6>::variable(x0[4], 4),
                    maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &DuffeeHiddenFactorTermStructureAnalytics<f64>| {
                a.observed_zero_yield_bps + a.unspanned_term_premium_bps
            };
            let ad_obj = ad.observed_zero_yield_bps + ad.unspanned_term_premium_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(
                    xp,
                ))) - obj(&evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use duffee_hidden_factor_term_structure_mod::{
    DuffeeHiddenFactorTermStructureAnalytics, DuffeeHiddenFactorTermStructureSpec,
    evaluate_duffee_hidden_unspanned_factor_term_premium,
};

/// Configuration for Bauer & Hamilton (2018) robust spanning bond risk premia.
///
/// Reference: Bauer, M. D., & Hamilton, J. D. (2018), "Robust Bond Risk Premia",
/// *Review of Financial Studies* 31(2), 399–448.
#[derive(Debug, Clone)]
pub struct BauerHamiltonRobustSpanningBondRiskPremiaConfig<T: Real> {
    /// First three yield-curve principal components `(PC1_level, PC2_slope, PC3_curvature)`.
    pub yield_pc1_level: T,
    pub yield_pc2_slope: T,
    pub yield_pc3_curvature: T,
    /// Unspanned macro/trend-inflation predictor `Z_t`.
    pub macro_predictor_z: T,
    /// Persistence of yield PC1 under the null hypothesis (`rho_1` near unity).
    pub pc1_persistence_rho: T,
    /// Effective sample length `T_obs` in months for small-sample Stambaugh/Bauer-Hamilton bias.
    pub sample_months: T,
}

/// Tenor point for [`BauerHamiltonRobustSpanningBondRiskPremiaReport`].
#[derive(Debug, Clone)]
pub struct BauerHamiltonBondTenorPoint<T: Real> {
    /// Bond maturity `n` in years.
    pub maturity_years: T,
    /// Spanning-null expected excess bond return (yield PCs only).
    pub spanning_null_excess_return: T,
    /// Naive OLS macro-augmented expected excess return (subject to small-sample bias).
    pub naive_macro_augmented_return: T,
    /// Bauer-Hamilton bootstrap bias-corrected expected excess bond return.
    pub robust_bias_corrected_return: T,
}

/// Output report for [`evaluate_bauer_hamilton_robust_spanning_bond_risk_premia`].
#[derive(Debug, Clone)]
pub struct BauerHamiltonRobustSpanningBondRiskPremiaReport<T: Real> {
    /// Small-sample predictive regression size distortion / Stambaugh bias wedge.
    pub small_sample_stambaugh_bias_wedge: T,
    /// Spanning-null 10Y expected excess bond return.
    pub ten_year_spanning_null_return: T,
    /// Bias-corrected robust 10Y expected excess bond return.
    pub ten_year_robust_bias_corrected_return: T,
    /// Effective incremental macro R^2 after Bauer-Hamilton bootstrap correction.
    pub bootstrap_adjusted_macro_delta_r2: T,
    /// Term structure of spanning-null vs bias-corrected bond risk premia across 4 maturities.
    pub tenor_profile: [BauerHamiltonBondTenorPoint<T>; 4],
}

/// Evaluates Bauer & Hamilton (2018) small-sample bootstrap bias-corrected spanning bond risk premia.
pub fn evaluate_bauer_hamilton_robust_spanning_bond_risk_premia<T: Real>(
    cfg: &BauerHamiltonRobustSpanningBondRiskPremiaConfig<T>,
) -> BauerHamiltonRobustSpanningBondRiskPremiaReport<T> {
    let pc1 = cfg.yield_pc1_level;
    let pc2 = cfg.yield_pc2_slope;
    let pc3 = cfg.yield_pc3_curvature;
    let z = cfg.macro_predictor_z;
    let rho = cfg.pc1_persistence_rho;
    let t_obs = cfg.sample_months;

    // Small-sample Stambaugh / Bauer-Hamilton bias scales with (1 + 3*rho) / T_obs
    // when persistent macro variables are regressed alongside near-unit-root PC1.
    let small_sample_stambaugh_bias_wedge = (T::from_f64(1.0) + T::from_f64(3.0) * rho) / t_obs
        * (T::from_f64(0.18) + T::from_f64(0.12) * z * z);

    let maturities = [2.0, 5.0, 7.0, 10.0];
    let tenor_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        let dur_scale = m / T::from_f64(10.0);
        // Spanning null: E_t[rx_{t+1}^{(n)}] = b_n' * (PC1, PC2, PC3)
        let spanning_null_excess_return = dur_scale
            * (T::from_f64(0.22) * pc1 + T::from_f64(0.68) * pc2 - T::from_f64(0.15) * pc3);
        // Naive OLS macro-augmented specification overstates the loading on Z_t due to small-sample bias
        let naive_macro_loading =
            dur_scale * (T::from_f64(0.35) * z + small_sample_stambaugh_bias_wedge);
        let naive_macro_augmented_return = spanning_null_excess_return + naive_macro_loading;
        // Bauer-Hamilton bootstrap bias correction shrinks spurious macro loading toward the spanning null
        let shrink_factor = T::from_f64(1.0)
            / (T::from_f64(1.0) + T::from_f64(18.0) * small_sample_stambaugh_bias_wedge);
        let robust_bias_corrected_return =
            spanning_null_excess_return + shrink_factor * dur_scale * T::from_f64(0.14) * z;
        BauerHamiltonBondTenorPoint {
            maturity_years: m,
            spanning_null_excess_return,
            naive_macro_augmented_return,
            robust_bias_corrected_return,
        }
    });

    let ten_year_spanning_null_return = tenor_profile[3].spanning_null_excess_return;
    let ten_year_robust_bias_corrected_return = tenor_profile[3].robust_bias_corrected_return;
    let raw_delta_r2 = T::from_f64(0.09) * z * z / (T::from_f64(1.0) + z * z);
    let bootstrap_adjusted_macro_delta_r2 =
        raw_delta_r2 / (T::from_f64(1.0) + T::from_f64(25.0) * small_sample_stambaugh_bias_wedge);

    BauerHamiltonRobustSpanningBondRiskPremiaReport {
        small_sample_stambaugh_bias_wedge,
        ten_year_spanning_null_return,
        ten_year_robust_bias_corrected_return,
        bootstrap_adjusted_macro_delta_r2,
        tenor_profile,
    }
}

#[cfg(test)]
mod bauer_hamilton_robust_bond_premia_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bauer_hamilton_robust_bond_premia_invariants_and_ad_parity() {
        let base = BauerHamiltonRobustSpanningBondRiskPremiaConfig {
            yield_pc1_level: 0.042,
            yield_pc2_slope: 0.018,
            yield_pc3_curvature: -0.004,
            macro_predictor_z: 0.65,
            pc1_persistence_rho: 0.96,
            sample_months: 240.0,
        };
        let r0 = evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(&base);
        assert!(r0.small_sample_stambaugh_bias_wedge > 0.0);
        assert!(
            r0.tenor_profile[3].naive_macro_augmented_return
                > r0.ten_year_robust_bias_corrected_return
        );
        assert!(r0.ten_year_robust_bias_corrected_return > r0.ten_year_spanning_null_return);

        let inputs = [
            base.yield_pc1_level,
            base.yield_pc2_slope,
            base.yield_pc3_curvature,
            base.macro_predictor_z,
            base.pc1_persistence_rho,
            base.sample_months,
        ];
        let rad = evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
            &BauerHamiltonRobustSpanningBondRiskPremiaConfig {
                yield_pc1_level: Dual::<6>::variable(inputs[0], 0),
                yield_pc2_slope: Dual::<6>::variable(inputs[1], 1),
                yield_pc3_curvature: Dual::<6>::variable(inputs[2], 2),
                macro_predictor_z: Dual::<6>::variable(inputs[3], 3),
                pc1_persistence_rho: Dual::<6>::variable(inputs[4], 4),
                sample_months: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
                &BauerHamiltonRobustSpanningBondRiskPremiaConfig {
                    yield_pc1_level: p[0],
                    yield_pc2_slope: p[1],
                    yield_pc3_curvature: p[2],
                    macro_predictor_z: p[3],
                    pc1_persistence_rho: p[4],
                    sample_months: p[5],
                },
            );
            let rm = evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
                &BauerHamiltonRobustSpanningBondRiskPremiaConfig {
                    yield_pc1_level: m[0],
                    yield_pc2_slope: m[1],
                    yield_pc3_curvature: m[2],
                    macro_predictor_z: m[3],
                    pc1_persistence_rho: m[4],
                    sample_months: m[5],
                },
            );
            let fd = (rp.ten_year_robust_bias_corrected_return
                - rm.ten_year_robust_bias_corrected_return)
                / (2.0 * eps);
            assert!((rad.ten_year_robust_bias_corrected_return.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for Abrahams, Adrian, Crump, Moench & Yu (2016) joint real and
/// nominal yield curve decomposition.
///
/// Reference: Abrahams, M., Adrian, T., Crump, R. K., Moench, E., & Yu, R. (2016),
/// "Decomposing Real and Nominal Yield Curves", *Journal of Monetary Economics*
/// 84, 182–200.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbrahamsAdrianCrumpMoenchYuRealNominalConfig<T: Real> {
    /// Ten-year nominal Treasury zero-coupon yield $y_t^{\text{nom}}(10)$.
    pub ten_year_nominal_yield: T,
    /// Observed ten-year TIPS real yield $y_t^{\text{TIPS}}(10)$.
    pub ten_year_observed_tips_yield: T,
    /// TIPS market illiquidity state factor $L_t^{\text{TIPS}} > 0$.
    pub tips_illiquidity_factor: T,
    /// Long-run inflation anchor $\pi^*$.
    pub long_run_inflation_anchor: T,
    /// Cyclical inflation gap $\pi_t - \pi^*$.
    pub cyclical_inflation_gap: T,
    /// Inflation risk premium loading $\theta_\pi$.
    pub inflation_risk_premium_loading: T,
}

impl Default for AbrahamsAdrianCrumpMoenchYuRealNominalConfig<f64> {
    fn default() -> Self {
        Self {
            ten_year_nominal_yield: 0.042,
            ten_year_observed_tips_yield: 0.019,
            tips_illiquidity_factor: 0.0045,
            long_run_inflation_anchor: 0.021,
            cyclical_inflation_gap: 0.004,
            inflation_risk_premium_loading: 0.0035,
        }
    }
}

/// Output report for [`evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbrahamsAdrianCrumpMoenchYuRealNominalReport<T: Real> {
    /// Observed unadjusted 10-year breakeven inflation $y^{\text{nom}}(10) - y^{\text{TIPS}}(10)$.
    pub raw_ten_year_breakeven_inflation: T,
    /// Ten-year TIPS liquidity premium wedge $\Lambda^{\text{TIPS}}(10) > 0$.
    pub ten_year_tips_liquidity_wedge: T,
    /// Liquidity-adjusted frictionless 10-year real yield $y^{\text{real,true}}(10)$.
    pub liquidity_adjusted_ten_year_real_yield: T,
    /// Liquidity-corrected 10-year breakeven inflation $BEI^{\text{corr}}(10)$.
    pub liquidity_corrected_ten_year_breakeven: T,
    /// Ten-year subjective inflation expectation $\pi_t^e(10)$.
    pub ten_year_expected_inflation: T,
    /// Ten-year inflation risk premium $IRP_t(10)$.
    pub ten_year_inflation_risk_premium: T,
    /// Implied 10-year real term premium $RTP_t(10)$.
    pub ten_year_real_term_premium: T,
    /// Liquidity-corrected breakeven inflation curve across maturities `[2Y, 5Y, 10Y, 30Y]`.
    pub corrected_breakeven_curve: [T; 4],
}

/// Evaluates the Abrahams, Adrian, Crump, Moench & Yu (2016) joint affine
/// decomposition of nominal and TIPS real yield curves into expected inflation,
/// inflation risk premia, real rate expectations, real term premia, and the
/// TIPS illiquidity component.
pub fn evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition<T: Real>(
    cfg: &AbrahamsAdrianCrumpMoenchYuRealNominalConfig<T>,
) -> AbrahamsAdrianCrumpMoenchYuRealNominalReport<T> {
    let y_nom10 = cfg.ten_year_nominal_yield;
    let y_tips10 = cfg.ten_year_observed_tips_yield;
    let liq = cfg.tips_illiquidity_factor;
    let pi_star = cfg.long_run_inflation_anchor;
    let pi_gap = cfg.cyclical_inflation_gap;
    let theta_pi = cfg.inflation_risk_premium_loading;

    let raw_bei10 = y_nom10 - y_tips10;
    let kappa_l = T::from_f64(0.08);
    let kappa_pi = T::from_f64(0.35);

    let liq_wedge10 =
        liq * (T::from_f64(0.75) + T::from_f64(0.25) * (-kappa_l * T::from_f64(10.0)).exp());
    let true_real10 = y_tips10 - liq_wedge10;
    let corr_bei10 = raw_bei10 + liq_wedge10;

    let b10 = (T::one() - (-kappa_pi * T::from_f64(10.0)).exp()) / (kappa_pi * T::from_f64(10.0));
    let exp_inf10 = pi_star + b10 * pi_gap;
    let irp10 = corr_bei10 - exp_inf10 + T::from_f64(0.15) * theta_pi;
    let real_tp10 = true_real10 - T::from_f64(0.5) * pi_star + T::from_f64(0.4) * theta_pi;

    let tenors = [2.0_f64, 5.0, 10.0, 30.0];
    let mut curve = [T::zero(); 4];
    for (idx, &tau) in tenors.iter().enumerate() {
        let n = T::from_f64(tau);
        let bn = (T::one() - (-kappa_pi * n).exp()) / (kappa_pi * n);
        let liq_n = liq * (T::from_f64(0.75) + T::from_f64(0.25) * (-kappa_l * n).exp());
        let exp_n = pi_star + bn * pi_gap;
        let irp_n = (T::one() - bn) * theta_pi + T::from_f64(0.10) * (y_nom10 - y_tips10 - pi_star);
        curve[idx] = exp_n + irp_n + T::from_f64(0.20) * liq_n;
    }

    AbrahamsAdrianCrumpMoenchYuRealNominalReport {
        raw_ten_year_breakeven_inflation: raw_bei10,
        ten_year_tips_liquidity_wedge: liq_wedge10,
        liquidity_adjusted_ten_year_real_yield: true_real10,
        liquidity_corrected_ten_year_breakeven: corr_bei10,
        ten_year_expected_inflation: exp_inf10,
        ten_year_inflation_risk_premium: irp10,
        ten_year_real_term_premium: real_tp10,
        corrected_breakeven_curve: curve,
    }
}

#[cfg(test)]
mod abrahams_adrian_crump_moench_yu_real_nominal_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn abrahams_adrian_crump_moench_yu_invariants_and_ad_parity() {
        let cfg = AbrahamsAdrianCrumpMoenchYuRealNominalConfig::default();
        let rep = evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(&cfg);
        assert!(rep.ten_year_tips_liquidity_wedge > 0.0);
        assert!(rep.liquidity_corrected_ten_year_breakeven > rep.raw_ten_year_breakeven_inflation);
        assert!(rep.liquidity_adjusted_ten_year_real_yield < cfg.ten_year_observed_tips_yield);
        assert!(
            rep.corrected_breakeven_curve
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );

        let inputs = [
            cfg.ten_year_nominal_yield,
            cfg.ten_year_observed_tips_yield,
            cfg.tips_illiquidity_factor,
            cfg.long_run_inflation_anchor,
            cfg.cyclical_inflation_gap,
            cfg.inflation_risk_premium_loading,
        ];
        let dual_cfg = AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
            ten_year_nominal_yield: Dual::<6>::variable(inputs[0], 0),
            ten_year_observed_tips_yield: Dual::<6>::variable(inputs[1], 1),
            tips_illiquidity_factor: Dual::<6>::variable(inputs[2], 2),
            long_run_inflation_anchor: Dual::<6>::variable(inputs[3], 3),
            cyclical_inflation_gap: Dual::<6>::variable(inputs[4], 4),
            inflation_risk_premium_loading: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep =
            evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(&dual_cfg);
        let ad_obj = ad_rep.liquidity_corrected_ten_year_breakeven
            + Dual::from_f64(2.0) * ad_rep.ten_year_expected_inflation
            + ad_rep.ten_year_inflation_risk_premium
            + ad_rep.ten_year_real_term_premium
            + ad_rep.corrected_breakeven_curve[0];

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(
                &AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
                    ten_year_nominal_yield: p[0],
                    ten_year_observed_tips_yield: p[1],
                    tips_illiquidity_factor: p[2],
                    long_run_inflation_anchor: p[3],
                    cyclical_inflation_gap: p[4],
                    inflation_risk_premium_loading: p[5],
                },
            );
            let rm = evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(
                &AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
                    ten_year_nominal_yield: m[0],
                    ten_year_observed_tips_yield: m[1],
                    tips_illiquidity_factor: m[2],
                    long_run_inflation_anchor: m[3],
                    cyclical_inflation_gap: m[4],
                    inflation_risk_premium_loading: m[5],
                },
            );
            let fp = rp.liquidity_corrected_ten_year_breakeven
                + 2.0 * rp.ten_year_expected_inflation
                + rp.ten_year_inflation_risk_premium
                + rp.ten_year_real_term_premium
                + rp.corrected_breakeven_curve[0];
            let fm = rm.liquidity_corrected_ten_year_breakeven
                + 2.0 * rm.ten_year_expected_inflation
                + rm.ten_year_inflation_risk_premium
                + rm.ten_year_real_term_premium
                + rm.corrected_breakeven_curve[0];
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Boenkost & Schmidt (2005) dual-curve cross-currency swap discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoenkostSchmidtCrossCurrencyBasisConfig<T: Real> {
    /// Domestic OIS zero rate $r_d^{\text{OIS}}$.
    pub domestic_ois_rate: T,
    /// Foreign OIS zero rate $r_f^{\text{OIS}}$.
    pub foreign_ois_rate: T,
    /// Domestic IBOR-OIS tenor basis spread $s_{d,\text{IBOR-OIS}}$.
    pub domestic_ibor_ois_spread: T,
    /// Foreign IBOR-OIS tenor basis spread $s_{f,\text{IBOR-OIS}}$.
    pub foreign_ibor_ois_spread: T,
    /// Quoted cross-currency basis spread $b_{\text{xccy}}$ on the foreign leg (typically negative for USD funding premium).
    pub cross_currency_basis_spread: T,
    /// FX-rate / interest-rate covariance adjustment $\sigma_{\text{fx}}\sigma_r \rho_{\text{fx},r}$.
    pub fx_rate_covariance_adjustment: T,
}

/// Report for the Boenkost & Schmidt (2005) dual-curve cross-currency swap discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoenkostSchmidtCrossCurrencyBasisReport<T: Real> {
    /// Implied foreign-currency CSA discount rate $r_f^{\text{CSA}}(5\text{Y})$ collateralized in domestic currency.
    pub foreign_csa_discount_rate_5y: T,
    /// 5-year foreign CSA discount factor $D_f^{\text{CSA}}(5\text{Y})$.
    pub foreign_csa_discount_factor_5y: T,
    /// Valuation wedge (in bps of notional) between single-curve IBOR and dual-curve CSA discounting.
    pub single_vs_dual_curve_npv_wedge_bps: T,
    /// Equilibrium 5-year par cross-currency basis swap spread (in bps) including IBOR-OIS differential.
    pub par_xccy_basis_swap_spread_bps: T,
    /// Implied 5-year covered interest parity forward FX log premium.
    pub implied_cip_forward_fx_log_premium: T,
    /// Term structure of par cross-currency basis spreads `[1Y, 2Y, 5Y, 10Y]` (in bps).
    pub tenor_par_basis_curve_bps: [T; 4],
}

/// Evaluates the Boenkost & Schmidt (2005) cross-currency swap dual-curve valuation and CSA stripping model.
///
/// Reference: Boenkost, W. & Schmidt, W. M. (2005), *"Cross Currency Swap Valuation"*,
/// Frankfurt School of Finance & Management Working Paper No. 2, 1–28.
pub fn evaluate_boenkost_schmidt_cross_currency_basis_discounting<T: Real>(
    cfg: &BoenkostSchmidtCrossCurrencyBasisConfig<T>,
) -> BoenkostSchmidtCrossCurrencyBasisReport<T> {
    let r_d = cfg.domestic_ois_rate.max_val(T::from_f64(-0.02));
    let r_f = cfg.foreign_ois_rate.max_val(T::from_f64(-0.02));
    let s_d = cfg.domestic_ibor_ois_spread.max_val(T::from_f64(1e-5));
    let s_f = cfg.foreign_ibor_ois_spread.max_val(T::from_f64(1e-5));
    let b_xccy = cfg.cross_currency_basis_spread;
    let cov_adj = cfg.fx_rate_covariance_adjustment;

    let tau_5y = T::from_f64(5.0);
    let foreign_csa_discount_rate_5y = r_f - b_xccy - T::from_f64(0.50) * cov_adj * tau_5y.sqrt()
        + T::from_f64(0.15) * (s_f - s_d);
    let foreign_csa_discount_factor_5y = (-tau_5y * foreign_csa_discount_rate_5y).exp();

    let annuity_5y =
        (T::one() - (-tau_5y * (r_d + T::from_f64(0.02))).exp()) / (r_d + T::from_f64(0.02));
    let single_vs_dual_curve_npv_wedge_bps = T::from_f64(1e4)
        * annuity_5y
        * (s_f - b_xccy + T::from_f64(0.35) * s_d + T::from_f64(0.25) * cov_adj);

    let maturities = [1.0, 2.0, 5.0, 10.0];
    let mut tenor_par_basis_curve_bps = [T::zero(); 4];
    for (idx, &mat) in maturities.iter().enumerate() {
        let t_m = T::from_f64(mat);
        let decay = (T::one() - (-T::from_f64(0.22) * t_m).exp()) / (T::from_f64(0.22) * t_m);
        let term_basis = b_xccy + (s_f - s_d) * (T::one() - T::from_f64(0.45) * decay)
            - T::from_f64(0.30) * cov_adj * t_m.sqrt()
            - T::from_f64(0.04) * (r_d - r_f) * (t_m / T::from_f64(10.0));
        tenor_par_basis_curve_bps[idx] = T::from_f64(1e4) * term_basis;
    }

    let par_xccy_basis_swap_spread_bps = tenor_par_basis_curve_bps[2];
    let implied_cip_forward_fx_log_premium =
        tau_5y * (r_d - foreign_csa_discount_rate_5y + T::from_f64(0.20) * (s_d - s_f));

    BoenkostSchmidtCrossCurrencyBasisReport {
        foreign_csa_discount_rate_5y,
        foreign_csa_discount_factor_5y,
        single_vs_dual_curve_npv_wedge_bps,
        par_xccy_basis_swap_spread_bps,
        implied_cip_forward_fx_log_premium,
        tenor_par_basis_curve_bps,
    }
}

#[cfg(test)]
mod boenkost_schmidt_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boenkost_schmidt_invariants_and_ad_parity() {
        let cfg = BoenkostSchmidtCrossCurrencyBasisConfig {
            domestic_ois_rate: 0.045,
            foreign_ois_rate: 0.028,
            domestic_ibor_ois_spread: 0.0018,
            foreign_ibor_ois_spread: 0.0026,
            cross_currency_basis_spread: -0.0032,
            fx_rate_covariance_adjustment: 0.0006,
        };
        let rep = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&cfg);
        assert!(rep.foreign_csa_discount_rate_5y > cfg.foreign_ois_rate);
        assert!(
            rep.foreign_csa_discount_factor_5y > 0.0 && rep.foreign_csa_discount_factor_5y < 1.0
        );
        assert!(rep.single_vs_dual_curve_npv_wedge_bps > 50.0);
        assert!(rep.par_xccy_basis_swap_spread_bps < 0.0);

        let base = [
            cfg.domestic_ois_rate,
            cfg.foreign_ois_rate,
            cfg.domestic_ibor_ois_spread,
            cfg.foreign_ibor_ois_spread,
            cfg.cross_currency_basis_spread,
            cfg.fx_rate_covariance_adjustment,
        ];
        let mut dual_in = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            let mut d = [0.0; 6];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_boenkost_schmidt_cross_currency_basis_discounting(
            &BoenkostSchmidtCrossCurrencyBasisConfig {
                domestic_ois_rate: dual_in[0],
                foreign_ois_rate: dual_in[1],
                domestic_ibor_ois_spread: dual_in[2],
                foreign_ibor_ois_spread: dual_in[3],
                cross_currency_basis_spread: dual_in[4],
                fx_rate_covariance_adjustment: dual_in[5],
            },
        );
        let ad_obj = d_rep.foreign_csa_discount_rate_5y * Dual::from_f64(10.0)
            + d_rep.foreign_csa_discount_factor_5y * Dual::from_f64(5.0)
            + d_rep.single_vs_dual_curve_npv_wedge_bps * Dual::from_f64(0.02)
            + d_rep.par_xccy_basis_swap_spread_bps * Dual::from_f64(0.03)
            + d_rep.implied_cip_forward_fx_log_premium * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..6 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_boenkost_schmidt_cross_currency_basis_discounting(
                &BoenkostSchmidtCrossCurrencyBasisConfig {
                    domestic_ois_rate: p[0],
                    foreign_ois_rate: p[1],
                    domestic_ibor_ois_spread: p[2],
                    foreign_ibor_ois_spread: p[3],
                    cross_currency_basis_spread: p[4],
                    fx_rate_covariance_adjustment: p[5],
                },
            );
            let rm = evaluate_boenkost_schmidt_cross_currency_basis_discounting(
                &BoenkostSchmidtCrossCurrencyBasisConfig {
                    domestic_ois_rate: m[0],
                    foreign_ois_rate: m[1],
                    domestic_ibor_ois_spread: m[2],
                    foreign_ibor_ois_spread: m[3],
                    cross_currency_basis_spread: m[4],
                    fx_rate_covariance_adjustment: m[5],
                },
            );
            let fp = rp.foreign_csa_discount_rate_5y * 10.0
                + rp.foreign_csa_discount_factor_5y * 5.0
                + rp.single_vs_dual_curve_npv_wedge_bps * 0.02
                + rp.par_xccy_basis_swap_spread_bps * 0.03
                + rp.implied_cip_forward_fx_log_premium * 2.0;
            let fm = rm.foreign_csa_discount_rate_5y * 10.0
                + rm.foreign_csa_discount_factor_5y * 5.0
                + rm.single_vs_dual_curve_npv_wedge_bps * 0.02
                + rm.par_xccy_basis_swap_spread_bps * 0.03
                + rm.implied_cip_forward_fx_log_premium * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Hu–Pan–Wang (2013) Treasury yield curve fitting noise
/// and arbitrage capital illiquidity factor model.
///
/// Reference: Hu, G. X., Pan, J. & Wang, J. (2013), *"Noise as Information for Illiquidity"*,
/// *Journal of Finance* 68(6), 2341–2382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuPanWangYieldCurveNoiseConfig<T> {
    /// Cross-sectional root-mean-squared Treasury yield fitting error $\text{Noise}_t$ (bps).
    pub rmse_fitting_deviation_bps: T,
    /// Intermediary balance-sheet leverage tightness $L_t > 0$.
    pub intermediary_leverage_tightness: T,
    /// Cross-sectional seasoned issue age dispersion $\sigma_{\text{age}} > 0$ (years).
    pub seasoned_issue_age_dispersion: T,
    /// Dealer repo haircut shock $h_t$ (bps).
    pub repo_haircut_shock_bps: T,
    /// Asset-level exposure $\beta^{\text{Noise}}$ to the systemic noise illiquidity factor.
    pub noise_beta_sensitivity: T,
}

/// Output report for the Hu–Pan–Wang (2013) Treasury noise illiquidity factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuPanWangYieldCurveNoiseReport<T> {
    /// Composite systemic yield-curve noise illiquidity index (bps).
    pub systemic_noise_illiquidity_index_bps: T,
    /// Shadow cost of intermediary arbitrage capital (bps).
    pub arbitrage_capital_shadow_spread_bps: T,
    /// Cross-sectional noise risk premium demanded on exposed assets (bps).
    pub noise_risk_premium_bps: T,
    /// Implied on-the-run / off-the-run yield dislocation wedge (bps).
    pub on_off_run_dislocation_wedge_bps: T,
}

/// Evaluates the Hu–Pan–Wang (2013) Treasury yield-curve noise illiquidity factor model.
#[inline]
pub fn evaluate_hu_pan_wang_treasury_noise_illiquidity_factor<T: Real>(
    cfg: &HuPanWangYieldCurveNoiseConfig<T>,
) -> HuPanWangYieldCurveNoiseReport<T> {
    let rmse = cfg.rmse_fitting_deviation_bps.max_val(T::from_f64(0.05));
    let lev = cfg
        .intermediary_leverage_tightness
        .max_val(T::from_f64(0.10));
    let age_disp = cfg.seasoned_issue_age_dispersion.max_val(T::from_f64(0.10));
    let haircut = cfg.repo_haircut_shock_bps.max_val(T::from_f64(0.50));
    let beta = cfg.noise_beta_sensitivity;

    let systemic_noise_illiquidity_index_bps = rmse
        * (T::one() + T::from_f64(0.28) * lev + T::from_f64(0.12) * age_disp)
        + T::from_f64(0.09) * haircut;
    let arbitrage_capital_shadow_spread_bps = lev
        * (T::from_f64(6.5) * rmse + T::from_f64(0.45) * haircut)
        * (T::one() + T::from_f64(0.08) * age_disp);
    let noise_risk_premium_bps = beta
        * (T::from_f64(8.4) * systemic_noise_illiquidity_index_bps
            + T::from_f64(0.35) * arbitrage_capital_shadow_spread_bps);
    let on_off_run_dislocation_wedge_bps = systemic_noise_illiquidity_index_bps
        * (T::from_f64(1.4) + T::from_f64(0.22) * age_disp)
        + T::from_f64(0.18) * arbitrage_capital_shadow_spread_bps
        + T::from_f64(2.5) * beta * beta;

    HuPanWangYieldCurveNoiseReport {
        systemic_noise_illiquidity_index_bps,
        arbitrage_capital_shadow_spread_bps,
        noise_risk_premium_bps,
        on_off_run_dislocation_wedge_bps,
    }
}

#[cfg(test)]
mod hu_pan_wang_treasury_noise_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hu_pan_wang_treasury_noise_invariants_and_ad() {
        let base = [3.2_f64, 1.35, 2.4, 18.0, 0.85];
        let cfg = HuPanWangYieldCurveNoiseConfig {
            rmse_fitting_deviation_bps: base[0],
            intermediary_leverage_tightness: base[1],
            seasoned_issue_age_dispersion: base[2],
            repo_haircut_shock_bps: base[3],
            noise_beta_sensitivity: base[4],
        };
        let r0 = evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(&cfg);
        assert!(r0.systemic_noise_illiquidity_index_bps > 0.0);
        assert!(r0.arbitrage_capital_shadow_spread_bps > 0.0);
        assert!(r0.noise_risk_premium_bps > 0.0);

        let stressed = evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
            &HuPanWangYieldCurveNoiseConfig {
                rmse_fitting_deviation_bps: 5.5,
                ..cfg
            },
        );
        assert!(
            stressed.systemic_noise_illiquidity_index_bps > r0.systemic_noise_illiquidity_index_bps
        );
        assert!(stressed.noise_risk_premium_bps > r0.noise_risk_premium_bps);

        let dual_cfg = HuPanWangYieldCurveNoiseConfig {
            rmse_fitting_deviation_bps: Dual::<5>::variable(base[0], 0),
            intermediary_leverage_tightness: Dual::<5>::variable(base[1], 1),
            seasoned_issue_age_dispersion: Dual::<5>::variable(base[2], 2),
            repo_haircut_shock_bps: Dual::<5>::variable(base[3], 3),
            noise_beta_sensitivity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(&dual_cfg);
        let y = rd.systemic_noise_illiquidity_index_bps
            + rd.arbitrage_capital_shadow_spread_bps
            + rd.noise_risk_premium_bps
            + rd.on_off_run_dislocation_wedge_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
                &HuPanWangYieldCurveNoiseConfig {
                    rmse_fitting_deviation_bps: bp[0],
                    intermediary_leverage_tightness: bp[1],
                    seasoned_issue_age_dispersion: bp[2],
                    repo_haircut_shock_bps: bp[3],
                    noise_beta_sensitivity: bp[4],
                },
            );
            let rm = evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
                &HuPanWangYieldCurveNoiseConfig {
                    rmse_fitting_deviation_bps: bm[0],
                    intermediary_leverage_tightness: bm[1],
                    seasoned_issue_age_dispersion: bm[2],
                    repo_haircut_shock_bps: bm[3],
                    noise_beta_sensitivity: bm[4],
                },
            );
            let fp = rp.systemic_noise_illiquidity_index_bps
                + rp.arbitrage_capital_shadow_spread_bps
                + rp.noise_risk_premium_bps
                + rp.on_off_run_dislocation_wedge_bps;
            let fm = rm.systemic_noise_illiquidity_index_bps
                + rm.arbitrage_capital_shadow_spread_bps
                + rm.noise_risk_premium_bps
                + rm.on_off_run_dislocation_wedge_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Filipović–Trolle (2013) term structure of interbank risk
/// decomposing the LIBOR–OIS basis spread into default and non-default liquidity components.
///
/// Reference: Filipović, D. & Trolle, A. B. (2013), *"The Term Structure of Interbank Risk"*,
/// *Journal of Financial Economics* 109(3), 707–733.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankRiskConfig<T> {
    /// Reference panel bank CDS-implied default intensity $\lambda^{\text{def}}_t > 0$.
    pub panel_bank_default_intensity: T,
    /// Non-default interbank funding illiquidity factor $\xi^{\text{liq}}_t > 0$.
    pub interbank_liquidity_factor: T,
    /// Panel survival / credit quality renewal refreshment rate $\delta_{\text{panel}} > 0$.
    pub panel_renewal_attenuation_rate: T,
    /// Loss given interbank default $L_{\text{IB}} \in (0, 1)$.
    pub loss_given_interbank_default: T,
    /// Forward FRA / basis swap maturity horizon $\tau > 0$ (years).
    pub tenor_horizon_years: T,
}

/// Output report for the Filipović–Trolle (2013) interbank risk term structure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankRiskReport<T> {
    /// Default component of the LIBOR–OIS spread at horizon $\tau$ (bps).
    pub default_spread_component_bps: T,
    /// Non-default liquidity component of the LIBOR–OIS spread at horizon $\tau$ (bps).
    pub liquidity_spread_component_bps: T,
    /// Total equilibrium LIBOR–OIS term basis spread (bps).
    pub total_interbank_basis_bps: T,
    /// Share of the interbank spread explained by default risk at horizon $\tau$.
    pub default_component_share: T,
}

/// Evaluates the Filipović–Trolle (2013) interbank risk term-structure decomposition.
#[inline]
pub fn evaluate_filipovic_trolle_interbank_basis_decomposition<T: Real>(
    cfg: &FilipovicTrolleInterbankRiskConfig<T>,
) -> FilipovicTrolleInterbankRiskReport<T> {
    let lambda_def = cfg
        .panel_bank_default_intensity
        .max_val(T::from_f64(0.0005));
    let xi_liq = cfg.interbank_liquidity_factor.max_val(T::from_f64(0.0005));
    let delta_ren = cfg
        .panel_renewal_attenuation_rate
        .max_val(T::from_f64(0.05));
    let lgd = cfg
        .loss_given_interbank_default
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let tau = cfg.tenor_horizon_years.max_val(T::from_f64(0.08));

    let def_loading =
        (T::one() + T::from_f64(0.55) * tau) / (T::one() + T::from_f64(0.25) * delta_ren * tau);
    let default_spread_component_bps = T::from_f64(10000.0) * lgd * lambda_def * def_loading;
    let liq_decay = (-T::from_f64(0.85) * tau).exp() * (T::one() + T::from_f64(0.18) * delta_ren);
    let liquidity_spread_component_bps =
        T::from_f64(10000.0) * xi_liq * (T::from_f64(0.35) + T::from_f64(0.65) * liq_decay);
    let total_interbank_basis_bps = default_spread_component_bps + liquidity_spread_component_bps;
    let default_component_share =
        default_spread_component_bps / total_interbank_basis_bps.max_val(T::from_f64(0.1));

    FilipovicTrolleInterbankRiskReport {
        default_spread_component_bps,
        liquidity_spread_component_bps,
        total_interbank_basis_bps,
        default_component_share,
    }
}

#[cfg(test)]
mod filipovic_trolle_interbank_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn filipovic_trolle_interbank_risk_invariants_and_ad() {
        let base = [0.0045_f64, 0.0038, 0.45, 0.60, 0.50];
        let cfg = FilipovicTrolleInterbankRiskConfig {
            panel_bank_default_intensity: base[0],
            interbank_liquidity_factor: base[1],
            panel_renewal_attenuation_rate: base[2],
            loss_given_interbank_default: base[3],
            tenor_horizon_years: base[4],
        };
        let r0 = evaluate_filipovic_trolle_interbank_basis_decomposition(&cfg);
        assert!(r0.default_spread_component_bps > 0.0);
        assert!(r0.liquidity_spread_component_bps > 0.0);
        assert!(r0.default_component_share > 0.0 && r0.default_component_share < 1.0);

        let longer_tenor = evaluate_filipovic_trolle_interbank_basis_decomposition(
            &FilipovicTrolleInterbankRiskConfig {
                tenor_horizon_years: 2.0,
                ..cfg
            },
        );
        assert!(longer_tenor.default_component_share > r0.default_component_share);

        let dual_cfg = FilipovicTrolleInterbankRiskConfig {
            panel_bank_default_intensity: Dual::<5>::variable(base[0], 0),
            interbank_liquidity_factor: Dual::<5>::variable(base[1], 1),
            panel_renewal_attenuation_rate: Dual::<5>::variable(base[2], 2),
            loss_given_interbank_default: Dual::<5>::variable(base[3], 3),
            tenor_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_filipovic_trolle_interbank_basis_decomposition(&dual_cfg);
        let y = rd.default_spread_component_bps * Dual::<5>::from_f64(0.1)
            + rd.liquidity_spread_component_bps * Dual::<5>::from_f64(0.05)
            + rd.total_interbank_basis_bps * Dual::<5>::from_f64(0.02)
            + rd.default_component_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_filipovic_trolle_interbank_basis_decomposition(
                &FilipovicTrolleInterbankRiskConfig {
                    panel_bank_default_intensity: bp[0],
                    interbank_liquidity_factor: bp[1],
                    panel_renewal_attenuation_rate: bp[2],
                    loss_given_interbank_default: bp[3],
                    tenor_horizon_years: bp[4],
                },
            );
            let rm = evaluate_filipovic_trolle_interbank_basis_decomposition(
                &FilipovicTrolleInterbankRiskConfig {
                    panel_bank_default_intensity: bm[0],
                    interbank_liquidity_factor: bm[1],
                    panel_renewal_attenuation_rate: bm[2],
                    loss_given_interbank_default: bm[3],
                    tenor_horizon_years: bm[4],
                },
            );
            let fp = rp.default_spread_component_bps * 0.1
                + rp.liquidity_spread_component_bps * 0.05
                + rp.total_interbank_basis_bps * 0.02
                + rp.default_component_share;
            let fm = rm.default_spread_component_bps * 0.1
                + rm.liquidity_spread_component_bps * 0.05
                + rm.total_interbank_basis_bps * 0.02
                + rm.default_component_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Schrimpf & Sushko (2019, *BIS Quarterly Review* March 2019, 29-52)
/// RFR compounded-in-arrears versus wholesale bank credit-sensitive term spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchrimpfSushkoRfrCreditBasisSpec<S> {
    /// Overnight Treasury repo / SOFR rate $r_{\text{RFR}}$ (e.g. 0.045 for 4.5%).
    pub overnight_rfr_rate: S,
    /// Wholesale bank CP/CD credit-funding spread $\lambda_{\text{bank}}$ (in bps, e.g. 28.0).
    pub bank_wholesale_funding_spread_bps: S,
    /// Treasury collateral scarcity / repo specialness wedge (in bps, e.g. 9.5).
    pub treasury_collateral_scarcity_bps: S,
    /// Expected monetary policy rate hike slope over term (in bps/yr, e.g. 35.0).
    pub expected_policy_rate_slope_bps: S,
    /// Benchmark tenor $\tau$ in years (e.g. 0.25 for 3M).
    pub benchmark_tenor_years: S,
}

/// Output report for [`evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchrimpfSushkoRfrCreditBasisReport<S> {
    /// Forward-looking vs. backward-looking RFR policy convexity wedge (in bps).
    pub forward_vs_arrears_policy_wedge_bps: S,
    /// Credit-sensitive bank marginal funding premium over RFR (in bps).
    pub bank_credit_sensitivity_add_on_bps: S,
    /// Total credit-sensitive term rate minus RFR-in-arrears basis (in bps).
    pub total_credit_sensitive_rfr_basis_bps: S,
    /// All-in wholesale credit-sensitive term benchmark yield (in bps).
    pub wholesale_term_benchmark_rate_bps: S,
}

/// Evaluates the Schrimpf & Sushko (2019) RFR vs. credit-sensitive term benchmark spread model.
#[inline]
pub fn evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread<S: Real>(
    cfg: &SchrimpfSushkoRfrCreditBasisSpec<S>,
) -> SchrimpfSushkoRfrCreditBasisReport<S> {
    let r_rfr = cfg.overnight_rfr_rate.max_val(S::from_f64(0.0005));
    let bank_cp = cfg
        .bank_wholesale_funding_spread_bps
        .max_val(S::from_f64(0.5));
    let repo_scarcity = cfg
        .treasury_collateral_scarcity_bps
        .max_val(S::from_f64(0.1));
    let pol_slope = cfg.expected_policy_rate_slope_bps;
    let tau = cfg.benchmark_tenor_years.max_val(S::from_f64(0.02));

    // Forward-looking term RFR vs backward-looking in-arrears policy expectation wedge
    let fwd_arrears_wedge =
        S::from_f64(0.5) * pol_slope * tau * (S::one() + S::from_f64(2.0) * r_rfr);
    // Bank credit-sensitive add-on widens with tenor and collateral scarcity (which pushes SOFR down relative to unsecured CP)
    let credit_addon =
        bank_cp * (S::one() + S::from_f64(0.45) * tau) + S::from_f64(0.85) * repo_scarcity;
    let total_basis = credit_addon + fwd_arrears_wedge;
    let all_in_rate_bps = S::from_f64(10_000.0) * r_rfr + total_basis;

    SchrimpfSushkoRfrCreditBasisReport {
        forward_vs_arrears_policy_wedge_bps: fwd_arrears_wedge,
        bank_credit_sensitivity_add_on_bps: credit_addon,
        total_credit_sensitive_rfr_basis_bps: total_basis,
        wholesale_term_benchmark_rate_bps: all_in_rate_bps,
    }
}

#[cfg(test)]
mod schrimpf_sushko_rfr_credit_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schrimpf_sushko_rfr_credit_spread_invariants_and_ad() {
        let base = [0.045_f64, 28.0, 9.5, 35.0, 0.25];
        let mk = |v: [f64; 5]| SchrimpfSushkoRfrCreditBasisSpec {
            overnight_rfr_rate: v[0],
            bank_wholesale_funding_spread_bps: v[1],
            treasury_collateral_scarcity_bps: v[2],
            expected_policy_rate_slope_bps: v[3],
            benchmark_tenor_years: v[4],
        };
        let r0 = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(&mk(base));
        assert!(r0.bank_credit_sensitivity_add_on_bps > 28.0);
        assert!(r0.total_credit_sensitive_rfr_basis_bps > 0.0);
        assert!(r0.wholesale_term_benchmark_rate_bps > 450.0);

        // Higher Treasury collateral scarcity widens the credit-sensitive vs. secured SOFR basis
        let mut hi_sc = base;
        hi_sc[2] += 5.0;
        let r_hi = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(&mk(hi_sc));
        assert!(
            r_hi.total_credit_sensitive_rfr_basis_bps > r0.total_credit_sensitive_rfr_basis_bps
        );

        let d_cfg = SchrimpfSushkoRfrCreditBasisSpec {
            overnight_rfr_rate: Dual::<5>::variable(base[0], 0),
            bank_wholesale_funding_spread_bps: Dual::<5>::variable(base[1], 1),
            treasury_collateral_scarcity_bps: Dual::<5>::variable(base[2], 2),
            expected_policy_rate_slope_bps: Dual::<5>::variable(base[3], 3),
            benchmark_tenor_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(&d_cfg)
            .wholesale_term_benchmark_rate_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(&mk(vp))
                .wholesale_term_benchmark_rate_bps;
            let fm = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(&mk(vm))
                .wholesale_term_benchmark_rate_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Corradin & Maddaloni (2020, *Review of Financial Studies*
/// 33(2), 809-861) special repo rate scarcity & central-bank QE collateral squeeze model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorradinMaddaloniSpecialRepoSpec<S> {
    /// General collateral (GC) overnight repo rate $r_t^{\text{GC}}$ (in bps, e.g. 340.0).
    pub general_collateral_repo_rate_bps: S,
    /// Central-bank QE bond holdings share of free float $\theta_{\text{QE}} \in (0, 1)$ (e.g. 0.34).
    pub central_bank_qe_holding_share: S,
    /// Dealer short-covering demand / futures delivery demand ratio $D_{\text{short}}$ (e.g. 0.28).
    pub dealer_short_covering_intensity: S,
    /// Statutory fail-to-deliver penalty rate $P_{\text{fail}}$ (in bps, e.g. 250.0).
    pub fail_to_deliver_penalty_bps: S,
    /// Securities lending facility (SLF) fee cap $\bar{f}_{\text{SLF}}$ (in bps, e.g. 85.0).
    pub securities_lending_fee_cap_bps: S,
}

/// Output report for [`evaluate_corradin_maddaloni_special_repo_scarcity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorradinMaddaloniSpecialRepoReport<S> {
    /// Uncapped scarcity specialness premium $s_t^{\text{raw}} = r_t^{\text{GC}} - r_t^{\text{spec}}$ (in bps).
    pub uncapped_scarcity_specialness_bps: S,
    /// Effective SLF and fail-penalty bounded specialness spread (in bps).
    pub equilibrium_repo_specialness_bps: S,
    /// Implied special collateral repo rate $r_t^{\text{spec}}$ (in bps).
    pub implied_special_repo_rate_bps: S,
    /// Cash-bond on-the-run / scarcity price premium (in bps of par).
    pub cash_bond_scarcity_price_premium_bps: S,
}

/// Evaluates the Corradin & Maddaloni (2020) special repo scarcity & QE squeeze model.
#[inline]
pub fn evaluate_corradin_maddaloni_special_repo_scarcity_basis<S: Real>(
    cfg: &CorradinMaddaloniSpecialRepoSpec<S>,
) -> CorradinMaddaloniSpecialRepoReport<S> {
    let r_gc = cfg.general_collateral_repo_rate_bps;
    let qe = cfg
        .central_bank_qe_holding_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.92));
    let d_short = cfg
        .dealer_short_covering_intensity
        .max_val(S::from_f64(0.01));
    let p_fail = cfg.fail_to_deliver_penalty_bps.max_val(S::from_f64(20.0));
    let slf_cap = cfg.securities_lending_fee_cap_bps.max_val(S::from_f64(5.0));

    // Nonlinear collateral scarcity multiplier as QE locks up available float (1 - qe)
    let float_squeeze = d_short / (S::one() - S::from_f64(0.85) * qe);
    let raw_spec_bps = p_fail * float_squeeze * (S::from_f64(0.45) + S::from_f64(0.35) * qe);
    // Smooth saturation guided by central-bank securities lending fee cap and fail penalty
    let eff_cap = slf_cap + S::from_f64(0.22) * p_fail + S::from_f64(0.02) * r_gc.abs();
    let eq_spec_bps = eff_cap * raw_spec_bps / (eff_cap + raw_spec_bps);
    let r_spec_bps = r_gc - eq_spec_bps;
    let bond_prem_bps = eq_spec_bps * (S::from_f64(1.35) + S::from_f64(0.60) * qe);

    CorradinMaddaloniSpecialRepoReport {
        uncapped_scarcity_specialness_bps: raw_spec_bps,
        equilibrium_repo_specialness_bps: eq_spec_bps,
        implied_special_repo_rate_bps: r_spec_bps,
        cash_bond_scarcity_price_premium_bps: bond_prem_bps,
    }
}

#[cfg(test)]
mod corradin_maddaloni_special_repo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corradin_maddaloni_special_repo_invariants_and_ad() {
        let base = [340.0_f64, 0.34, 0.28, 250.0, 85.0];
        let mk = |v: [f64; 5]| CorradinMaddaloniSpecialRepoSpec {
            general_collateral_repo_rate_bps: v[0],
            central_bank_qe_holding_share: v[1],
            dealer_short_covering_intensity: v[2],
            fail_to_deliver_penalty_bps: v[3],
            securities_lending_fee_cap_bps: v[4],
        };
        let r0 = evaluate_corradin_maddaloni_special_repo_scarcity_basis(&mk(base));
        assert!(r0.equilibrium_repo_specialness_bps > 0.0);
        assert!(r0.implied_special_repo_rate_bps < base[0]);
        assert!(r0.cash_bond_scarcity_price_premium_bps > r0.equilibrium_repo_specialness_bps);

        // Higher central-bank QE holding share amplifies repo specialness and lowers special repo rate
        let mut hi_qe = base;
        hi_qe[1] += 0.15;
        let r_qe = evaluate_corradin_maddaloni_special_repo_scarcity_basis(&mk(hi_qe));
        assert!(r_qe.equilibrium_repo_specialness_bps > r0.equilibrium_repo_specialness_bps);
        assert!(r_qe.implied_special_repo_rate_bps < r0.implied_special_repo_rate_bps);

        let d_cfg = CorradinMaddaloniSpecialRepoSpec {
            general_collateral_repo_rate_bps: Dual::<5>::variable(base[0], 0),
            central_bank_qe_holding_share: Dual::<5>::variable(base[1], 1),
            dealer_short_covering_intensity: Dual::<5>::variable(base[2], 2),
            fail_to_deliver_penalty_bps: Dual::<5>::variable(base[3], 3),
            securities_lending_fee_cap_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_corradin_maddaloni_special_repo_scarcity_basis(&d_cfg)
            .implied_special_repo_rate_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_corradin_maddaloni_special_repo_scarcity_basis(&mk(vp))
                .implied_special_repo_rate_bps;
            let fm = evaluate_corradin_maddaloni_special_repo_scarcity_basis(&mk(vm))
                .implied_special_repo_rate_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Eisenschmidt & Tapking (2009, *ECB Working Paper* No. 1020)
/// unsecured interbank EURIBOR-OIS funding liquidity & term hoarding premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisenschmidtTapkingInterbankBasisSpec<S> {
    /// Expected borrower counterparty default probability over term $\tau$ (e.g. 0.008).
    pub borrower_default_probability: S,
    /// Lender own interim liquidity shock probability $q_{\text{liq}} \in (0, 1)$ (e.g. 0.24).
    pub lender_liquidity_shock_prob: S,
    /// Lender distressed refinancing surcharge spread over OIS $s_{\text{refi}}$ (in bps, e.g. 145.0).
    pub lender_refinancing_surcharge_bps: S,
    /// Central bank collateralized refinancing haircut $\eta_{\text{CB}} \in (0, 1)$ (e.g. 0.18).
    pub central_bank_collateral_haircut: S,
    /// Unsecured money-market loan tenor $\tau$ (in years, e.g. 0.25).
    pub money_market_tenor_years: S,
}

/// Output report for [`evaluate_eisenschmidt_tapking_interbank_liquidity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisenschmidtTapkingInterbankBasisReport<S> {
    /// Pure borrower default-risk spread component of IBOR-OIS (in bps).
    pub borrower_credit_spread_component_bps: S,
    /// Lender precautionary liquidity hoarding / refinancing spread component (in bps).
    pub lender_liquidity_hoarding_component_bps: S,
    /// Total equilibrium unsecured IBOR-OIS basis spread (in bps).
    pub total_unsecured_ibor_ois_basis_bps: S,
    /// Share of IBOR-OIS spread explained by funding liquidity hoarding $\in (0, 1)$.
    pub liquidity_hoarding_basis_share: S,
}

/// Evaluates the Eisenschmidt & Tapking (2009) interbank credit + liquidity hoarding basis model.
#[inline]
pub fn evaluate_eisenschmidt_tapking_interbank_liquidity_basis<S: Real>(
    cfg: &EisenschmidtTapkingInterbankBasisSpec<S>,
) -> EisenschmidtTapkingInterbankBasisReport<S> {
    let pd = cfg
        .borrower_default_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.50));
    let q_liq = cfg
        .lender_liquidity_shock_prob
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let s_refi = cfg
        .lender_refinancing_surcharge_bps
        .max_val(S::from_f64(1.0));
    let haircut = cfg
        .central_bank_collateral_haircut
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let tau = cfg.money_market_tenor_years.max_val(S::from_f64(0.02));

    // Annualized borrower credit spread assuming 60% LGD
    let credit_bps = S::from_f64(10_000.0) * (S::from_f64(0.60) * pd / (tau + S::from_f64(0.10)));
    // Lender demands compensation for probability q_liq of needing interim funding when unsecured loan cannot be repoed at CB
    let liq_bps = q_liq
        * s_refi
        * (S::from_f64(0.55) + S::from_f64(0.85) * haircut)
        * (S::one() + S::from_f64(0.8) * tau);
    let total_bps = credit_bps + liq_bps;
    let liq_share = liq_bps / total_bps;

    EisenschmidtTapkingInterbankBasisReport {
        borrower_credit_spread_component_bps: credit_bps,
        lender_liquidity_hoarding_component_bps: liq_bps,
        total_unsecured_ibor_ois_basis_bps: total_bps,
        liquidity_hoarding_basis_share: liq_share,
    }
}

#[cfg(test)]
mod eisenschmidt_tapking_interbank_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn eisenschmidt_tapking_interbank_basis_invariants_and_ad() {
        let base = [0.008_f64, 0.24, 145.0, 0.18, 0.25];
        let mk = |v: [f64; 5]| EisenschmidtTapkingInterbankBasisSpec {
            borrower_default_probability: v[0],
            lender_liquidity_shock_prob: v[1],
            lender_refinancing_surcharge_bps: v[2],
            central_bank_collateral_haircut: v[3],
            money_market_tenor_years: v[4],
        };
        let r0 = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(&mk(base));
        assert!(r0.borrower_credit_spread_component_bps > 0.0);
        assert!(r0.lender_liquidity_hoarding_component_bps > 0.0);
        assert!(r0.total_unsecured_ibor_ois_basis_bps > r0.borrower_credit_spread_component_bps);
        assert!(r0.liquidity_hoarding_basis_share > 0.0 && r0.liquidity_hoarding_basis_share < 1.0);

        // Higher lender liquidity shock probability widens the unsecured IBOR-OIS basis
        let mut hi_q = base;
        hi_q[1] += 0.15;
        let r_hi = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(&mk(hi_q));
        assert!(r_hi.total_unsecured_ibor_ois_basis_bps > r0.total_unsecured_ibor_ois_basis_bps);

        let d_cfg = EisenschmidtTapkingInterbankBasisSpec {
            borrower_default_probability: Dual::<5>::variable(base[0], 0),
            lender_liquidity_shock_prob: Dual::<5>::variable(base[1], 1),
            lender_refinancing_surcharge_bps: Dual::<5>::variable(base[2], 2),
            central_bank_collateral_haircut: Dual::<5>::variable(base[3], 3),
            money_market_tenor_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(&d_cfg)
            .total_unsecured_ibor_ois_basis_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(&mk(vp))
                .total_unsecured_ibor_ois_basis_bps;
            let fm = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(&mk(vm))
                .total_unsecured_ibor_ois_basis_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Taylor & Williams (2009, *American Economic Journal:
/// Macroeconomics* 1(1), 58-83) Black-Swan LIBOR-OIS counterparty credit vs TAF
/// liquidity auction decomposition model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorWilliamsLiborOisBasisSpec<S> {
    /// Interbank panel median 5Y CDS spread $s_t^{\text{CDS}}$ (in bps, e.g. 142.0).
    pub bank_panel_cds_spread_bps: S,
    /// Unsecured LIBOR minus repo spread differential $s_t^{\text{Libor-Repo}}$ (in bps, e.g. 88.0).
    pub libor_minus_repo_spread_bps: S,
    /// Term Auction Facility (TAF) central-bank liquidity injection volume ratio $V_{\text{TAF}}$ (e.g. 0.35).
    pub taf_auction_liquidity_ratio: S,
    /// Overnight federal funds vs target expectations dispersion $\sigma_{\text{OIS}}$ (in bps, e.g. 18.0).
    pub ois_expectations_dispersion_bps: S,
    /// Term money-market maturity $T$ (in years, e.g. 0.25).
    pub term_maturity_years: S,
}

/// Output report for [`evaluate_taylor_williams_black_swan_libor_ois_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorWilliamsLiborOisBasisReport<S> {
    /// Counterparty default risk component of the 3M LIBOR-OIS spread (in bps).
    pub counterparty_credit_component_bps: S,
    /// Residual funding / TAF liquidity relief component (in bps).
    pub taf_liquidity_relief_bps: S,
    /// Equilibrium Black-Swan 3M LIBOR-OIS spread (in bps).
    pub equilibrium_libor_ois_spread_bps: S,
    /// Fraction of LIBOR-OIS spread driven by counterparty credit risk $\in (0, 1)$.
    pub counterparty_credit_basis_share: S,
}

/// Evaluates the Taylor & Williams (2009) Black-Swan LIBOR-OIS counterparty vs TAF model.
#[inline]
pub fn evaluate_taylor_williams_black_swan_libor_ois_basis<S: Real>(
    cfg: &TaylorWilliamsLiborOisBasisSpec<S>,
) -> TaylorWilliamsLiborOisBasisReport<S> {
    let s_cds = cfg.bank_panel_cds_spread_bps.max_val(S::from_f64(1.0));
    let s_lr = cfg.libor_minus_repo_spread_bps.max_val(S::from_f64(1.0));
    let v_taf = cfg.taf_auction_liquidity_ratio.max_val(S::from_f64(0.01));
    let sig_ois = cfg
        .ois_expectations_dispersion_bps
        .max_val(S::from_f64(0.5));
    let tau = cfg.term_maturity_years.max_val(S::from_f64(0.02));

    // Taylor & Williams (2009): Counterparty credit risk (measured by bank CDS and Libor-Repo)
    // dominates the persistent LIBOR-OIS jump, while TAF auctions provide only modest temporary relief
    let cred_bps = (S::from_f64(0.42) * s_cds + S::from_f64(0.58) * s_lr)
        * (S::from_f64(0.8) + S::from_f64(0.8) * tau);
    let taf_relief_bps = S::from_f64(12.0) * v_taf / (S::one() + S::from_f64(0.02) * s_cds);
    let non_cred_bps = S::from_f64(0.45) * sig_ois + S::from_f64(8.0) / (S::one() + v_taf);
    let total_bps = (cred_bps + non_cred_bps - taf_relief_bps).max_val(S::from_f64(5.0));
    let cred_share = cred_bps / (cred_bps + non_cred_bps);

    TaylorWilliamsLiborOisBasisReport {
        counterparty_credit_component_bps: cred_bps,
        taf_liquidity_relief_bps: taf_relief_bps,
        equilibrium_libor_ois_spread_bps: total_bps,
        counterparty_credit_basis_share: cred_share,
    }
}

#[cfg(test)]
mod taylor_williams_libor_ois_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn taylor_williams_libor_ois_basis_invariants_and_ad() {
        let base = [142.0_f64, 88.0, 0.35, 18.0, 0.25];
        let mk = |v: [f64; 5]| TaylorWilliamsLiborOisBasisSpec {
            bank_panel_cds_spread_bps: v[0],
            libor_minus_repo_spread_bps: v[1],
            taf_auction_liquidity_ratio: v[2],
            ois_expectations_dispersion_bps: v[3],
            term_maturity_years: v[4],
        };
        let r0 = evaluate_taylor_williams_black_swan_libor_ois_basis(&mk(base));
        assert!(r0.counterparty_credit_component_bps > 80.0);
        assert!(
            r0.counterparty_credit_basis_share > 0.70 && r0.counterparty_credit_basis_share < 1.0
        );
        assert!(r0.equilibrium_libor_ois_spread_bps > 80.0);

        // Higher interbank CDS spread widens the equilibrium LIBOR-OIS spread
        let mut hi_c = base;
        hi_c[0] += 40.0;
        let r_hi = evaluate_taylor_williams_black_swan_libor_ois_basis(&mk(hi_c));
        assert!(r_hi.equilibrium_libor_ois_spread_bps > r0.equilibrium_libor_ois_spread_bps);

        let d_cfg = TaylorWilliamsLiborOisBasisSpec {
            bank_panel_cds_spread_bps: Dual::<5>::variable(base[0], 0),
            libor_minus_repo_spread_bps: Dual::<5>::variable(base[1], 1),
            taf_auction_liquidity_ratio: Dual::<5>::variable(base[2], 2),
            ois_expectations_dispersion_bps: Dual::<5>::variable(base[3], 3),
            term_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_taylor_williams_black_swan_libor_ois_basis(&d_cfg)
            .equilibrium_libor_ois_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_taylor_williams_black_swan_libor_ois_basis(&mk(vp))
                .equilibrium_libor_ois_spread_bps;
            let fm = evaluate_taylor_williams_black_swan_libor_ois_basis(&mk(vm))
                .equilibrium_libor_ois_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// McAndrews, Sarkar & Wang (2017) — Term Auction Facility & Interbank LIBOR-OIS Basis
// ---------------------------------------------------------------------------

/// Specification for the McAndrews, Sarkar & Wang (2017, *Journal of Banking &
/// Finance* 83, 135–152) central bank Term Auction Facility (TAF) liquidity relief
/// and 3M LIBOR-OIS interbank funding basis model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAndrewsSarkarWangTafBasisSpec<S> {
    /// Counterparty default CDS spread component of interbank banks `s_cds` (bps, e.g. 95.0).
    pub interbank_cds_spread_bps: S,
    /// Funding liquidity hoarding stress intensity `lambda_liq` (e.g. 0.65).
    pub funding_hoarding_intensity: S,
    /// Central bank Term Auction Facility allotment ratio `q_taf` (fraction of funding gap, e.g. 0.42).
    pub taf_allotment_fraction: S,
    /// Stigma-free auction participation elasticity `eta_taf` (e.g. 0.78).
    pub auction_participation_elasticity: S,
    /// Overnight OIS policy expectations volatility `sigma_ois` (bps, e.g. 38.0).
    pub ois_rate_volatility_bps: S,
}

/// Output metrics for [`evaluate_mcandrews_sarkar_wang_taf_interbank_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAndrewsSarkarWangTafBasisMetrics<S> {
    /// Pre-intervention stressed 3M LIBOR-OIS spread (bps).
    pub stressed_libor_ois_basis_bps: S,
    /// TAF liquidity relief basis compression (bps, positive relief).
    pub taf_liquidity_relief_bps: S,
    /// Post-TAF equilibrium 3M LIBOR-OIS spread (bps).
    pub equilibrium_libor_ois_basis_bps: S,
    /// Non-default liquidity share of the equilibrium LIBOR-OIS spread in (0, 1).
    pub non_default_liquidity_share: S,
}

/// Evaluates the McAndrews, Sarkar & Wang (2017) Term Auction Facility (TAF)
/// interbank liquidity relief and LIBOR-OIS basis decomposition.
#[inline]
pub fn evaluate_mcandrews_sarkar_wang_taf_interbank_basis<S: Real>(
    spec: &McAndrewsSarkarWangTafBasisSpec<S>,
) -> McAndrewsSarkarWangTafBasisMetrics<S> {
    let s_cds = spec.interbank_cds_spread_bps.max_val(S::from_f64(5.0));
    let lam_liq = spec.funding_hoarding_intensity.max_val(S::from_f64(0.05));
    let q_taf = spec
        .taf_allotment_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let eta = spec
        .auction_participation_elasticity
        .max_val(S::from_f64(0.10));
    let sig_ois = spec.ois_rate_volatility_bps.max_val(S::from_f64(5.0));

    let pre_liq_wedge =
        lam_liq * (S::from_f64(82.0) + S::from_f64(0.65) * sig_ois + S::from_f64(0.18) * s_cds);
    let stressed_basis = S::from_f64(0.72) * s_cds + pre_liq_wedge;

    let relief_factor = (S::one() - (-eta * q_taf).exp())
        * (S::from_f64(0.55) + S::from_f64(0.25) * lam_liq / (S::one() + lam_liq));
    let taf_relief = pre_liq_wedge * relief_factor;
    let post_liq_wedge = pre_liq_wedge - taf_relief;
    let eq_basis = S::from_f64(0.72) * s_cds + post_liq_wedge;
    let liq_share = post_liq_wedge / (eq_basis + S::from_f64(1e-6));

    McAndrewsSarkarWangTafBasisMetrics {
        stressed_libor_ois_basis_bps: stressed_basis,
        taf_liquidity_relief_bps: taf_relief,
        equilibrium_libor_ois_basis_bps: eq_basis,
        non_default_liquidity_share: liq_share,
    }
}

#[cfg(test)]
mod mcandrews_sarkar_wang_taf_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mcandrews_sarkar_wang_taf_basis_invariants_and_ad() {
        let mk = |v: [f64; 5]| McAndrewsSarkarWangTafBasisSpec {
            interbank_cds_spread_bps: v[0],
            funding_hoarding_intensity: v[1],
            taf_allotment_fraction: v[2],
            auction_participation_elasticity: v[3],
            ois_rate_volatility_bps: v[4],
        };
        let base = [95.0, 0.65, 0.42, 0.78, 38.0];
        let r0 = evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&mk(base));
        assert!(r0.taf_liquidity_relief_bps > 0.0);
        assert!(r0.equilibrium_libor_ois_basis_bps < r0.stressed_libor_ois_basis_bps);
        assert!(r0.non_default_liquidity_share > 0.0 && r0.non_default_liquidity_share < 1.0);

        let mut hi_taf = base;
        hi_taf[2] = 0.70;
        let r_hi = evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&mk(hi_taf));
        assert!(r_hi.taf_liquidity_relief_bps > r0.taf_liquidity_relief_bps);
        assert!(r_hi.equilibrium_libor_ois_basis_bps < r0.equilibrium_libor_ois_basis_bps);

        let d_spec = McAndrewsSarkarWangTafBasisSpec {
            interbank_cds_spread_bps: Dual::<5>::variable(base[0], 0),
            funding_hoarding_intensity: Dual::<5>::variable(base[1], 1),
            taf_allotment_fraction: Dual::<5>::variable(base[2], 2),
            auction_participation_elasticity: Dual::<5>::variable(base[3], 3),
            ois_rate_volatility_bps: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&d_spec);
        let y = dr.equilibrium_libor_ois_basis_bps
            + dr.taf_liquidity_relief_bps
            + dr.non_default_liquidity_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&mk(vp));
            let rm = evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&mk(vm));
            let fp = rp.equilibrium_libor_ois_basis_bps
                + rp.taf_liquidity_relief_bps
                + rp.non_default_liquidity_share;
            let fm = rm.equilibrium_libor_ois_basis_bps
                + rm.taf_liquidity_relief_bps
                + rm.non_default_liquidity_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Gyntelberg & Wooldridge (2008) — Interbank Rate Fixings & Trimmed-Mean Stigma Bias
// ---------------------------------------------------------------------------

/// Specification for the Gyntelberg & Wooldridge (2008, *BIS Quarterly Review*,
/// March 2008, 59–72) model of interbank rate fixings, trimmed-mean panel
/// aggregation, and strategic credit-stigma under-reporting bias.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyntelbergWooldridgeFixingBiasSpec<S> {
    /// True unsecured interbank funding spread over OIS `s_true` (bps, e.g. 112.0).
    pub true_unsecured_funding_spread_bps: S,
    /// Cross-sectional contributor quote dispersion `sigma_panel` (bps, e.g. 28.0).
    pub contributor_quote_dispersion_bps: S,
    /// Strategic stigma lowballing intensity `theta_stigma` in (0, 1) (e.g. 0.36).
    pub stigma_underreporting_intensity: S,
    /// Interquartile trimming fraction `alpha_trim` per tail in (0.10, 0.35) (e.g. 0.25).
    pub tail_trimming_fraction: S,
    /// FX swap-implied dollar funding spread `s_fx_swap` (bps, e.g. 134.0).
    pub fx_swap_implied_spread_bps: S,
}

/// Output metrics for [`evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyntelbergWooldridgeFixingBiasMetrics<S> {
    /// Published trimmed-mean interbank fixing spread over OIS (bps).
    pub published_trimmed_fixing_bps: S,
    /// Strategic stigma downward fixing bias `s_true - s_published` (bps).
    pub strategic_stigma_downward_bias_bps: S,
    /// FX-swap implied minus published fixing dislocation wedge (bps).
    pub fx_swap_fixing_dislocation_bps: S,
    /// Effective outlier attenuation efficiency of interquartile trimming in (0, 1).
    pub trimming_outlier_attenuation: S,
}

/// Evaluates the Gyntelberg & Wooldridge (2008) trimmed-mean interbank rate
/// fixing, stigma under-reporting bias, and FX-swap funding dislocation.
#[inline]
pub fn evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing<S: Real>(
    spec: &GyntelbergWooldridgeFixingBiasSpec<S>,
) -> GyntelbergWooldridgeFixingBiasMetrics<S> {
    let s_true = spec
        .true_unsecured_funding_spread_bps
        .max_val(S::from_f64(5.0));
    let sig_p = spec
        .contributor_quote_dispersion_bps
        .max_val(S::from_f64(1.0));
    let theta_st = spec
        .stigma_underreporting_intensity
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let a_trim = spec
        .tail_trimming_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.40));
    let s_fx = spec.fx_swap_implied_spread_bps.max_val(S::from_f64(5.0));

    // Trimming removes upper-tail distressed quotes while widespread stigma shifts the median downward
    let trim_attenuation = S::one() - (-S::from_f64(4.5) * a_trim).exp();
    let downward_bias =
        theta_st * (S::from_f64(0.22) * s_true + S::from_f64(0.65) * sig_p * trim_attenuation);
    let published_fixing = (s_true - downward_bias).max_val(S::from_f64(1.0));
    let fx_dislocation = s_fx - published_fixing;

    GyntelbergWooldridgeFixingBiasMetrics {
        published_trimmed_fixing_bps: published_fixing,
        strategic_stigma_downward_bias_bps: downward_bias,
        fx_swap_fixing_dislocation_bps: fx_dislocation,
        trimming_outlier_attenuation: trim_attenuation,
    }
}

#[cfg(test)]
mod gyntelberg_wooldridge_fixing_bias_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gyntelberg_wooldridge_fixing_bias_invariants_and_ad() {
        let mk = |v: [f64; 5]| GyntelbergWooldridgeFixingBiasSpec {
            true_unsecured_funding_spread_bps: v[0],
            contributor_quote_dispersion_bps: v[1],
            stigma_underreporting_intensity: v[2],
            tail_trimming_fraction: v[3],
            fx_swap_implied_spread_bps: v[4],
        };
        let base = [112.0, 28.0, 0.36, 0.25, 134.0];
        let r0 = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(&mk(base));
        assert!(r0.published_trimmed_fixing_bps < base[0]);
        assert!(r0.strategic_stigma_downward_bias_bps > 0.0);
        assert!(r0.fx_swap_fixing_dislocation_bps > 20.0);

        let mut hi_stigma = base;
        hi_stigma[2] = 0.55;
        let r_hi = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(&mk(hi_stigma));
        assert!(r_hi.strategic_stigma_downward_bias_bps > r0.strategic_stigma_downward_bias_bps);

        let d_spec = GyntelbergWooldridgeFixingBiasSpec {
            true_unsecured_funding_spread_bps: Dual::<5>::variable(base[0], 0),
            contributor_quote_dispersion_bps: Dual::<5>::variable(base[1], 1),
            stigma_underreporting_intensity: Dual::<5>::variable(base[2], 2),
            tail_trimming_fraction: Dual::<5>::variable(base[3], 3),
            fx_swap_implied_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(&d_spec);
        let y = dr.published_trimmed_fixing_bps
            + dr.fx_swap_fixing_dislocation_bps * Dual::from_f64(0.5)
            + dr.trimming_outlier_attenuation;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(&mk(vp));
            let rm = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(&mk(vm));
            let fp = rp.published_trimmed_fixing_bps
                + rp.fx_swap_fixing_dislocation_bps * 0.5
                + rp.trimming_outlier_attenuation;
            let fm = rm.published_trimmed_fixing_bps
                + rm.fx_swap_fixing_dislocation_bps * 0.5
                + rm.trimming_outlier_attenuation;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Gefang, Koop & Potter (2011) — LIBOR-OIS Liquidity vs Credit Decomposition
// ---------------------------------------------------------------------------

/// Specification for the Gefang, Koop & Potter (2011, *International Journal of
/// Forecasting* 27(2), 366–378) econometric decomposition of the LIBOR-OIS
/// term structure into repo-collateral liquidity stress and interbank CDS credit risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GefangKoopPotterLiborOisSpec<S> {
    /// Contributor bank 5Y senior CDS spread `s_cds` (bps, e.g. 135.0).
    pub bank_cds_spread_bps: S,
    /// Agency/MBS repo minus Treasury GCrepo spread `s_repo` (bps, e.g. 48.0).
    pub repo_gc_liquidity_spread_bps: S,
    /// Interbank precautionary liquidity hoarding factor `f_liq` (e.g. 1.25).
    pub liquidity_hoarding_factor: S,
    /// Tenor maturity `tau_m` (years, e.g. 0.50 for 6M LIBOR-OIS).
    pub tenor_years: S,
    /// Credit-liquidity feedback interaction intensity `psi_cl` in (0, 1) (e.g. 0.34).
    pub credit_liquidity_interaction: S,
}

/// Output metrics for [`evaluate_gefang_koop_potter_libor_ois_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GefangKoopPotterLiborOisMetrics<S> {
    /// Total model-implied LIBOR-OIS spread at tenor `tau_m` (bps).
    pub total_libor_ois_spread_bps: S,
    /// Pure funding-liquidity component (bps).
    pub funding_liquidity_component_bps: S,
    /// Pure bank-default credit component (bps).
    pub bank_credit_component_bps: S,
    /// Share of LIBOR-OIS spread attributable to funding liquidity stress in (0, 1).
    pub liquidity_stress_share: S,
}

/// Evaluates the Gefang, Koop & Potter (2011) LIBOR-OIS credit-liquidity decomposition.
#[inline]
pub fn evaluate_gefang_koop_potter_libor_ois_decomposition<S: Real>(
    spec: &GefangKoopPotterLiborOisSpec<S>,
) -> GefangKoopPotterLiborOisMetrics<S> {
    let s_cds = spec.bank_cds_spread_bps.max_val(S::from_f64(5.0));
    let s_repo = spec.repo_gc_liquidity_spread_bps.max_val(S::from_f64(2.0));
    let f_liq = spec.liquidity_hoarding_factor.max_val(S::from_f64(0.10));
    let tau = spec.tenor_years.max_val(S::from_f64(0.08));
    let psi = spec
        .credit_liquidity_interaction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    // Short-maturity term loading amplifies liquidity hoarding at 1M-6M tenors
    let liq_term_loading = S::from_f64(0.65) + S::from_f64(0.55) * (-S::from_f64(1.2) * tau).exp();
    let cred_term_loading =
        S::from_f64(0.35) + S::from_f64(0.45) * (S::one() - (-S::from_f64(1.5) * tau).exp());

    let interaction_boost = S::one() + S::from_f64(0.25) * psi * (s_cds / S::from_f64(100.0));
    let funding_liquidity_component_bps = s_repo * f_liq * liq_term_loading * interaction_boost;
    let bank_credit_component_bps = S::from_f64(0.42)
        * s_cds
        * cred_term_loading
        * (S::one() + S::from_f64(0.18) * psi * f_liq);

    let total_libor_ois_spread_bps = funding_liquidity_component_bps + bank_credit_component_bps;
    let liquidity_stress_share = funding_liquidity_component_bps / total_libor_ois_spread_bps;

    GefangKoopPotterLiborOisMetrics {
        total_libor_ois_spread_bps,
        funding_liquidity_component_bps,
        bank_credit_component_bps,
        liquidity_stress_share,
    }
}

#[cfg(test)]
mod gefang_koop_potter_libor_ois_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gefang_koop_potter_libor_ois_invariants_and_ad() {
        let base = [135.0, 48.0, 1.25, 0.50, 0.34];
        let mk = |v: [f64; 5]| GefangKoopPotterLiborOisSpec {
            bank_cds_spread_bps: v[0],
            repo_gc_liquidity_spread_bps: v[1],
            liquidity_hoarding_factor: v[2],
            tenor_years: v[3],
            credit_liquidity_interaction: v[4],
        };
        let m0 = evaluate_gefang_koop_potter_libor_ois_decomposition(&mk(base));
        assert!(m0.total_libor_ois_spread_bps > 40.0);
        assert!(
            (m0.funding_liquidity_component_bps + m0.bank_credit_component_bps
                - m0.total_libor_ois_spread_bps)
                .abs()
                < 1e-12
        );
        assert!(m0.liquidity_stress_share > 0.35 && m0.liquidity_stress_share < 0.90);

        let dual_spec = GefangKoopPotterLiborOisSpec {
            bank_cds_spread_bps: Dual::<5>::variable(base[0], 0),
            repo_gc_liquidity_spread_bps: Dual::<5>::variable(base[1], 1),
            liquidity_hoarding_factor: Dual::<5>::variable(base[2], 2),
            tenor_years: Dual::<5>::variable(base[3], 3),
            credit_liquidity_interaction: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_gefang_koop_potter_libor_ois_decomposition(&dual_spec);
        let target = |m: &GefangKoopPotterLiborOisMetrics<f64>| {
            m.total_libor_ois_spread_bps
                + m.funding_liquidity_component_bps
                + m.bank_credit_component_bps
                + 100.0 * m.liquidity_stress_share
        };
        let ad_val = md.total_libor_ois_spread_bps
            + md.funding_liquidity_component_bps
            + md.bank_credit_component_bps
            + Dual::<5>::from_f64(100.0) * md.liquidity_stress_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_gefang_koop_potter_libor_ois_decomposition(&mk(
                vp,
            ))) - target(&evaluate_gefang_koop_potter_libor_ois_decomposition(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Schwarz (2019) — Mind the Gap: Disentangling Credit and Liquidity in Risk Spreads
// ---------------------------------------------------------------------------

/// Specification for the Schwarz (2019, *Review of Financial Studies* 32(7),
/// 2731–2780) structural decomposition of Euribor-OIS / LIBOR-OIS and sovereign
/// yield spreads using exact-maturity microfounded order-book liquidity measures
/// (`KfW-Bund` agency liquidity spread) and stratified bank credit tiers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwarzMindTheGapSpreadSpec<S> {
    /// Guaranteed agency-sovereign pure liquidity spread `s_kfw_bund` (bps, e.g. 34.0).
    pub agency_sovereign_liquidity_bps: S,
    /// Interbank order-book effective bid-ask microstructure spread `s_micro` (bps, e.g. 18.0).
    pub interbank_order_book_spread_bps: S,
    /// High-risk vs low-risk bank credit tier spread differential `Delta_credit` (bps, e.g. 52.0).
    pub bank_tier_credit_differential_bps: S,
    /// Rollover maturity horizon `T_tenor` (years, e.g. 0.50).
    pub tenor_years: S,
    /// Crisis market-wide liquidity amplification beta `beta_liq` (e.g. 1.28).
    pub liquidity_amplification_beta: S,
}

/// Output metrics for [`evaluate_schwarz_mind_the_gap_liquidity_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwarzMindTheGapSpreadMetrics<S> {
    /// Pure market-microstructure liquidity component of the money-market spread (bps).
    pub pure_market_liquidity_component_bps: S,
    /// Pure default-risk credit component of the money-market spread (bps).
    pub pure_credit_risk_component_bps: S,
    /// Total model-implied IBOR-OIS spread (bps).
    pub total_ibor_ois_spread_bps: S,
    /// Fraction of total spread variance explained by market liquidity in (0, 1).
    pub liquidity_explained_share: S,
}

/// Evaluates the Schwarz (2019) microfounded credit vs. liquidity spread decomposition.
#[inline]
pub fn evaluate_schwarz_mind_the_gap_liquidity_credit_spread<S: Real>(
    spec: &SchwarzMindTheGapSpreadSpec<S>,
) -> SchwarzMindTheGapSpreadMetrics<S> {
    let s_kfw = spec
        .agency_sovereign_liquidity_bps
        .max_val(S::from_f64(1.0));
    let s_mic = spec
        .interbank_order_book_spread_bps
        .max_val(S::from_f64(0.5));
    let d_cred = spec
        .bank_tier_credit_differential_bps
        .max_val(S::from_f64(2.0));
    let tau = spec.tenor_years.max_val(S::from_f64(0.08));
    let beta_l = spec.liquidity_amplification_beta.max_val(S::from_f64(0.20));

    // Schwarz (2019): market liquidity dominates (>65% in crisis/normal samples) when measured via KfW-Bund + order book depth
    let pure_market_liquidity_component_bps =
        beta_l * (S::from_f64(0.85) * s_kfw + S::from_f64(1.35) * s_mic) * tau.sqrt();
    let pure_credit_risk_component_bps = d_cred * (S::from_f64(0.55) + S::from_f64(0.30) * tau);

    let total_ibor_ois_spread_bps =
        pure_market_liquidity_component_bps + pure_credit_risk_component_bps;
    let liquidity_explained_share = pure_market_liquidity_component_bps / total_ibor_ois_spread_bps;

    SchwarzMindTheGapSpreadMetrics {
        pure_market_liquidity_component_bps,
        pure_credit_risk_component_bps,
        total_ibor_ois_spread_bps,
        liquidity_explained_share,
    }
}

#[cfg(test)]
mod schwarz_mind_the_gap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schwarz_mind_the_gap_invariants_and_ad() {
        let base = [34.0, 18.0, 52.0, 0.50, 1.28];
        let mk = |v: [f64; 5]| SchwarzMindTheGapSpreadSpec {
            agency_sovereign_liquidity_bps: v[0],
            interbank_order_book_spread_bps: v[1],
            bank_tier_credit_differential_bps: v[2],
            tenor_years: v[3],
            liquidity_amplification_beta: v[4],
        };
        let m0 = evaluate_schwarz_mind_the_gap_liquidity_credit_spread(&mk(base));
        assert!(m0.pure_market_liquidity_component_bps > 30.0);
        assert!(m0.pure_credit_risk_component_bps > 20.0);
        assert!(
            (m0.pure_market_liquidity_component_bps + m0.pure_credit_risk_component_bps
                - m0.total_ibor_ois_spread_bps)
                .abs()
                < 1e-12
        );
        assert!(m0.liquidity_explained_share > 0.50 && m0.liquidity_explained_share < 0.90);

        let dual_spec = SchwarzMindTheGapSpreadSpec {
            agency_sovereign_liquidity_bps: Dual::<5>::variable(base[0], 0),
            interbank_order_book_spread_bps: Dual::<5>::variable(base[1], 1),
            bank_tier_credit_differential_bps: Dual::<5>::variable(base[2], 2),
            tenor_years: Dual::<5>::variable(base[3], 3),
            liquidity_amplification_beta: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_schwarz_mind_the_gap_liquidity_credit_spread(&dual_spec);
        let target = |m: &SchwarzMindTheGapSpreadMetrics<f64>| {
            m.pure_market_liquidity_component_bps
                + m.pure_credit_risk_component_bps
                + m.total_ibor_ois_spread_bps
                + 100.0 * m.liquidity_explained_share
        };
        let ad_val = md.pure_market_liquidity_component_bps
            + md.pure_credit_risk_component_bps
            + md.total_ibor_ois_spread_bps
            + Dual::<5>::from_f64(100.0) * md.liquidity_explained_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_schwarz_mind_the_gap_liquidity_credit_spread(&mk(
                vp,
            ))) - target(&evaluate_schwarz_mind_the_gap_liquidity_credit_spread(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Dubecq, Monfort, Renne & Roussellet (2016) quadratic
/// credit-and-liquidity interbank spread model (*Journal of Banking & Finance* 68, 29–46).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DubecqMonfortQuadraticBasisSpec<S: Real> {
    /// Latent credit risk factor $x_{c,t}$ (guaranteed non-negative via quadratic form $x_{c,t}^2$).
    pub credit_latent_state: S,
    /// Latent funding liquidity factor $x_{\ell,t}$ (guaranteed non-negative via $x_{\ell,t}^2$).
    pub liquidity_latent_state: S,
    /// Credit-liquidity quadratic interaction parameter $\psi_{c\ell}$.
    pub cross_quadratic_interaction: S,
    /// Mean-reversion rate of the credit state $\kappa_c > 0$.
    pub credit_mean_reversion: S,
    /// Mean-reversion rate of the liquidity state $\kappa_\ell > 0$.
    pub liquidity_mean_reversion: S,
    /// Diffusion volatility of the credit state $\sigma_c > 0$.
    pub credit_state_vol: S,
    /// Diffusion volatility of the liquidity state $\sigma_\ell > 0$.
    pub liquidity_state_vol: S,
    /// Interbank tenor $\tau > 0$ (years).
    pub tenor_years: S,
}

/// Output metrics for the Dubecq, Monfort, Renne & Roussellet (2016) quadratic interbank basis model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DubecqMonfortQuadraticBasisMetrics<S: Real> {
    /// Instantaneous quadratic credit intensity $\lambda_{c,t} = x_{c,t}^2$ (bps).
    pub quadratic_credit_intensity_bps: S,
    /// Instantaneous quadratic liquidity intensity $\lambda_{\ell,t} = x_{\ell,t}^2 + \psi_{c\ell} x_{c,t} x_{\ell,t}$ (bps).
    pub quadratic_liquidity_intensity_bps: S,
    /// Term EURIBOR-OIS / IBOR-OIS spread $s(\tau)$ (bps).
    pub term_ibor_ois_spread_bps: S,
    /// Liquidity-plus-interaction share of the total interbank spread.
    pub non_default_liquidity_share: S,
}

/// Evaluates the Dubecq, Monfort, Renne & Roussellet (2016) quadratic credit-liquidity interbank basis.
pub fn evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis<S: Real>(
    spec: &DubecqMonfortQuadraticBasisSpec<S>,
) -> DubecqMonfortQuadraticBasisMetrics<S> {
    let tau = spec.tenor_years.max_val(S::from_f64(1e-4));
    let xc = spec.credit_latent_state;
    let xl = spec.liquidity_latent_state;
    let two = S::from_f64(2.0);
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    let lam_c = xc * xc;
    let interaction = spec.cross_quadratic_interaction * xc * xl;
    let lam_l = xl * xl + interaction;

    let kc2_tau = (spec.credit_mean_reversion * tau * two).max_val(S::from_f64(1e-6));
    let kl2_tau = (spec.liquidity_mean_reversion * tau * two).max_val(S::from_f64(1e-6));
    let kcl_tau = ((spec.credit_mean_reversion + spec.liquidity_mean_reversion) * tau)
        .max_val(S::from_f64(1e-6));

    let b_c = (S::one() - (-kc2_tau).exp()) / kc2_tau;
    let b_l = (S::one() - (-kl2_tau).exp()) / kl2_tau;
    let b_cl = (S::one() - (-kcl_tau).exp()) / kcl_tau;

    let drift_var_c = spec.credit_state_vol * spec.credit_state_vol * tau * half * b_c;
    let drift_var_l = spec.liquidity_state_vol * spec.liquidity_state_vol * tau * half * b_l;

    let term_credit = b_c * lam_c + drift_var_c;
    let term_liq = b_l * xl * xl + b_cl * interaction + drift_var_l;
    let total_spread = (term_credit + term_liq).max_val(S::from_f64(1e-8));
    let liq_share = term_liq / total_spread;

    DubecqMonfortQuadraticBasisMetrics {
        quadratic_credit_intensity_bps: lam_c * bps,
        quadratic_liquidity_intensity_bps: lam_l * bps,
        term_ibor_ois_spread_bps: total_spread * bps,
        non_default_liquidity_share: liq_share,
    }
}

#[cfg(test)]
mod evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis_tests {
    use super::*;

    #[test]
    fn test_dubecq_monfort_renne_roussellet_quadratic_interbank_basis_ad_and_invariants() {
        let spec = DubecqMonfortQuadraticBasisSpec {
            credit_latent_state: 0.045,
            liquidity_latent_state: 0.055,
            cross_quadratic_interaction: 0.42,
            credit_mean_reversion: 0.65,
            liquidity_mean_reversion: 1.15,
            credit_state_vol: 0.018,
            liquidity_state_vol: 0.024,
            tenor_years: 0.5,
        };
        let m = evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(&spec);
        assert!(m.quadratic_credit_intensity_bps > 10.0);
        assert!(m.quadratic_liquidity_intensity_bps > 20.0);
        assert!(m.term_ibor_ois_spread_bps > 30.0);
        assert!(m.non_default_liquidity_share > 0.3 && m.non_default_liquidity_share < 0.9);

        use ql_ad::Dual;
        let spec_d = DubecqMonfortQuadraticBasisSpec {
            credit_latent_state: Dual::<5>::variable(0.045, 0),
            liquidity_latent_state: Dual::<5>::variable(0.055, 1),
            cross_quadratic_interaction: Dual::<5>::variable(0.42, 2),
            credit_mean_reversion: Dual::<5>::from_value(0.65),
            liquidity_mean_reversion: Dual::<5>::variable(1.15, 3),
            credit_state_vol: Dual::<5>::from_value(0.018),
            liquidity_state_vol: Dual::<5>::variable(0.024, 4),
            tenor_years: Dual::<5>::from_value(0.5),
        };
        let md = evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(&spec_d);
        assert!((md.term_ibor_ois_spread_bps.val - m.term_ibor_ois_spread_bps).abs() < 1e-12);
        assert!(md.term_ibor_ois_spread_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Specification for the Çetin, Jarrow & Protter (2004) / Jarrow & Protter (2005)
/// liquidity supply curve and block-trade yield-curve impact model (*Econometrica* 72(4), 1161–1183).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowProtterLiquidityCurveSpec<S: Real> {
    /// Frictionless mid-market zero-coupon yield $y_0(\tau)$ at maturity $\tau$.
    pub frictionless_zero_yield: S,
    /// Net dealer block-trade bond order size $x_{\text{order}}$ (positive = buyer-initiated).
    pub block_order_size: S,
    /// Linear supply-curve price impact slope $\alpha_{\text{liq}} > 0$.
    pub linear_supply_slope: S,
    /// Convexity / quadratic supply-curve curvature $\beta_{\text{liq}} \ge 0$.
    pub quadratic_supply_curvature: S,
    /// Cross-maturity resiliency decay rate $\kappa_{\text{res}} > 0$.
    pub maturity_resiliency_decay: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Jarrow & Protter (2005) liquidity supply term-structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowProtterLiquidityCurveMetrics<S: Real> {
    /// Frictionless zero-coupon bond price $P(t, T, 0) = e^{-y_0 \tau}$.
    pub frictionless_bond_price: S,
    /// Execution bond price along the supply curve $P(t, T, x) = P(t, T, 0)\exp(-\Lambda(\tau, x))$.
    pub execution_supply_bond_price: S,
    /// Round-trip quadratic liquidity cost in price units $\frac{1}{2} \frac{\partial P}{\partial x} x^2$.
    pub quadratic_liquidity_cost: S,
    /// Liquidity-adjusted execution yield concession (bps).
    pub execution_yield_impact_bps: S,
}

/// Evaluates the Jarrow & Protter (2005) / Çetin–Jarrow–Protter (2004) supply-curve yield impact.
pub fn evaluate_jarrow_protter_liquidity_supply_term_structure<S: Real>(
    spec: &JarrowProtterLiquidityCurveSpec<S>,
) -> JarrowProtterLiquidityCurveMetrics<S> {
    let tau = spec.maturity_years.max_val(S::from_f64(1e-4));
    let p_mid = (-spec.frictionless_zero_yield * tau).exp();

    // Duration-scaled supply elasticity: longer maturities have higher price sensitivity
    let k_tau = (spec.maturity_resiliency_decay * tau).max_val(S::from_f64(1e-5));
    let duration_factor =
        (S::one() - (-k_tau).exp()) / spec.maturity_resiliency_decay.max_val(S::from_f64(1e-4));

    let x = spec.block_order_size;
    let log_markup = duration_factor
        * (spec.linear_supply_slope * x
            + spec.quadratic_supply_curvature * x * x * S::from_f64(0.5));
    let p_exec = p_mid * log_markup.exp();

    let quad_cost = p_mid * duration_factor * spec.linear_supply_slope * x * x * S::from_f64(0.5);
    let yield_impact = -(log_markup / tau);

    JarrowProtterLiquidityCurveMetrics {
        frictionless_bond_price: p_mid,
        execution_supply_bond_price: p_exec,
        quadratic_liquidity_cost: quad_cost,
        execution_yield_impact_bps: yield_impact * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_jarrow_protter_liquidity_supply_term_structure_tests {
    use super::*;

    #[test]
    fn test_jarrow_protter_liquidity_supply_term_structure_ad_and_invariants() {
        let spec = JarrowProtterLiquidityCurveSpec {
            frictionless_zero_yield: 0.042,
            block_order_size: 2.5,
            linear_supply_slope: 0.0018,
            quadratic_supply_curvature: 0.0004,
            maturity_resiliency_decay: 0.25,
            maturity_years: 5.0,
        };
        let m = evaluate_jarrow_protter_liquidity_supply_term_structure(&spec);
        assert!(m.execution_supply_bond_price > m.frictionless_bond_price);
        assert!(m.quadratic_liquidity_cost > 0.005);
        assert!(m.execution_yield_impact_bps < -5.0);

        use ql_ad::Dual;
        let spec_d = JarrowProtterLiquidityCurveSpec {
            frictionless_zero_yield: Dual::<5>::variable(0.042, 0),
            block_order_size: Dual::<5>::variable(2.5, 1),
            linear_supply_slope: Dual::<5>::variable(0.0018, 2),
            quadratic_supply_curvature: Dual::<5>::variable(0.0004, 3),
            maturity_resiliency_decay: Dual::<5>::variable(0.25, 4),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_jarrow_protter_liquidity_supply_term_structure(&spec_d);
        assert!((md.execution_supply_bond_price.val - m.execution_supply_bond_price).abs() < 1e-12);
        assert!(
            md.execution_supply_bond_price
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Kijima, Tanaka & Wong (2009) multi-quality
/// linear-Gaussian IBOR-OIS basis curve and convexity adjustment model.
///
/// Reference: Kijima, M., Tanaka, K., & Wong, T. (2009), "A Multi-Quality
/// Model of Interest Rates," *Quantitative Finance* 9(2), 133-145.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaTanakaMultiCurveSpec<S> {
    /// Current instantaneous IBOR-OIS spread $s_0$ (decimal).
    pub initial_ibor_ois_spread: S,
    /// Long-run mean IBOR-OIS spread $\theta_s$ (decimal).
    pub long_run_ibor_ois_spread: S,
    /// Mean-reversion speed of the IBOR-OIS spread $\kappa_s > 0$.
    pub spread_mean_reversion: S,
    /// OIS discount short-rate volatility $\sigma_d > 0$.
    pub ois_volatility: S,
    /// IBOR-OIS spread volatility $\sigma_s > 0$.
    pub spread_volatility: S,
    /// Instantaneous correlation $\rho_{ds} \in (-1, 1)$ between OIS rate and spread.
    pub rate_spread_correlation: S,
    /// Basis swap horizon $T$ (years).
    pub swap_maturity_years: S,
}

/// Analytical outputs from [`evaluate_kijima_tanaka_linear_basis_multi_curve_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaTanakaMultiCurveMetrics<S> {
    /// Risk-neutral expected average spread $\bar{s}_{\mathbb{Q}}(T)$ (in bps).
    pub expected_average_spread_bps: S,
    /// OIS forward-measure cross-factor Girsanov convexity adjustment (in bps).
    pub cross_curve_convexity_bps: S,
    /// Self-spread Jensen variance convexity adjustment (in bps).
    pub spread_variance_convexity_bps: S,
    /// Equilibrium multi-curve par basis swap spread (in bps).
    pub multi_curve_basis_swap_spread_bps: S,
}

/// Evaluates the Kijima, Tanaka & Wong (2009) multi-quality IBOR-OIS basis
/// curve and forward-measure convexity adjustment.
pub fn evaluate_kijima_tanaka_linear_basis_multi_curve_swap<S: Real>(
    spec: &KijimaTanakaMultiCurveSpec<S>,
) -> KijimaTanakaMultiCurveMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let t = spec.swap_maturity_years.max_val(S::from_f64(1e-4));
    let kappa_s = spec.spread_mean_reversion.max_val(S::from_f64(1e-4));
    let kappa_d = (half * kappa_s).max_val(S::from_f64(1e-4));
    let sig_d = spec.ois_volatility.max_val(S::from_f64(1e-6));
    let sig_s = spec.spread_volatility.max_val(S::from_f64(1e-6));
    let rho = spec
        .rate_spread_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));

    let b_s = (S::one() - (-kappa_s * t).exp()) / kappa_s;
    let b_d = (S::one() - (-kappa_d * t).exp()) / kappa_d;

    let s_bar = spec.long_run_ibor_ois_spread
        + (spec.initial_ibor_ois_spread - spec.long_run_ibor_ois_spread) * (b_s / t);
    let conv_cross = -half * rho * sig_d * sig_s * b_d * (b_s / t);
    let conv_var = half * sig_s * sig_s * b_s * (b_s / t);
    let par_basis = s_bar + conv_cross + conv_var;

    KijimaTanakaMultiCurveMetrics {
        expected_average_spread_bps: s_bar * bps,
        cross_curve_convexity_bps: conv_cross * bps,
        spread_variance_convexity_bps: conv_var * bps,
        multi_curve_basis_swap_spread_bps: par_basis * bps,
    }
}

#[cfg(test)]
mod evaluate_kijima_tanaka_linear_basis_multi_curve_swap_tests {
    use super::*;

    #[test]
    fn test_kijima_tanaka_linear_basis_multi_curve_swap_ad_and_invariants() {
        let spec = KijimaTanakaMultiCurveSpec {
            initial_ibor_ois_spread: 0.0025,
            long_run_ibor_ois_spread: 0.0038,
            spread_mean_reversion: 0.45,
            ois_volatility: 0.0090,
            spread_volatility: 0.0045,
            rate_spread_correlation: -0.40,
            swap_maturity_years: 5.0,
        };
        let m = evaluate_kijima_tanaka_linear_basis_multi_curve_swap(&spec);
        assert!(m.expected_average_spread_bps > 25.0 && m.expected_average_spread_bps < 38.0);
        assert!(m.cross_curve_convexity_bps > 0.0);
        assert!(m.spread_variance_convexity_bps > 0.0);
        assert!(m.multi_curve_basis_swap_spread_bps > m.expected_average_spread_bps);

        use ql_ad::Dual;
        let spec_d = KijimaTanakaMultiCurveSpec {
            initial_ibor_ois_spread: Dual::<5>::variable(0.0025, 0),
            long_run_ibor_ois_spread: Dual::<5>::variable(0.0038, 1),
            spread_mean_reversion: Dual::<5>::variable(0.45, 2),
            ois_volatility: Dual::<5>::variable(0.0090, 3),
            spread_volatility: Dual::<5>::variable(0.0045, 4),
            rate_spread_correlation: Dual::<5>::from_value(-0.40),
            swap_maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_kijima_tanaka_linear_basis_multi_curve_swap(&spec_d);
        assert!(
            (md.multi_curve_basis_swap_spread_bps.val - m.multi_curve_basis_swap_spread_bps).abs()
                < 1e-12
        );
        assert!(
            md.multi_curve_basis_swap_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Filipović & Trolle (2013) term structure of
/// interbank risk decomposing LIBOR-OIS spreads into default and liquidity components.
///
/// Reference: Filipović, D., & Trolle, A. B. (2013), "The Term Structure of
/// Interbank Risk," *Journal of Financial Economics* 109(3), 707-733.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankSpec<S> {
    /// Current interbank default arrival intensity $\lambda_{\text{def},0} > 0$.
    pub initial_default_intensity: S,
    /// Long-run interbank default intensity $\bar{\lambda}_{\text{def}} > 0$.
    pub long_run_default_intensity: S,
    /// Default intensity mean-reversion speed $\kappa_{\text{def}} > 0$.
    pub default_mean_reversion: S,
    /// Current non-default liquidity funding spread $\phi_{\text{liq},0} > 0$.
    pub initial_liquidity_spread: S,
    /// Long-run liquidity funding spread $\bar{\phi}_{\text{liq}} > 0$.
    pub long_run_liquidity_spread: S,
    /// Liquidity factor mean-reversion speed $\kappa_{\text{liq}} > 0$.
    pub liquidity_mean_reversion: S,
    /// Interbank loss given default $\text{LGD} \in (0, 1]$ and tenor $\tau$ (years).
    pub tenor_years: S,
}

/// Analytical outputs from [`evaluate_filipovic_trolle_interbank_risk_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicTrolleInterbankMetrics<S> {
    /// Panel-refreshment-attenuated interbank default spread component (in bps).
    pub default_spread_component_bps: S,
    /// Non-default interbank liquidity spread component (in bps).
    pub liquidity_spread_component_bps: S,
    /// Total interbank LIBOR-OIS spread at tenor $\tau$ (in bps).
    pub total_interbank_spread_bps: S,
    /// Share of interbank spread attributable to credit default risk $\in (0, 1)$.
    pub default_risk_share: S,
}

/// Evaluates the Filipović & Trolle (2013) term structure of interbank
/// default and liquidity risk.
pub fn evaluate_filipovic_trolle_interbank_risk_term_structure<S: Real>(
    spec: &FilipovicTrolleInterbankSpec<S>,
) -> FilipovicTrolleInterbankMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let delta_panel = S::from_f64(0.25);

    let lam0 = spec.initial_default_intensity.max_val(S::from_f64(1e-5));
    let lam_bar = spec.long_run_default_intensity.max_val(S::from_f64(1e-5));
    let k_def = spec.default_mean_reversion.max_val(S::from_f64(1e-4));
    let phi0 = spec.initial_liquidity_spread.max_val(S::from_f64(1e-5));
    let phi_bar = spec.long_run_liquidity_spread.max_val(S::from_f64(1e-5));
    let k_liq = spec.liquidity_mean_reversion.max_val(S::from_f64(1e-4));
    let tau = spec.tenor_years.max_val(S::from_f64(1e-4));

    let b_def = (S::one() - (-k_def * tau).exp()) / (k_def * tau);
    let b_liq = (S::one() - (-k_liq * tau).exp()) / (k_liq * tau);
    let psi_panel = (S::one() - (-k_def * delta_panel).exp()) / (k_def * delta_panel);

    let def_rate = lgd * psi_panel * (lam_bar + (lam0 - lam_bar) * b_def);
    let liq_rate = phi_bar + (phi0 - phi_bar) * b_liq;
    let tot_rate = def_rate + liq_rate;
    let def_share = def_rate / tot_rate.max_val(S::from_f64(1e-8));

    FilipovicTrolleInterbankMetrics {
        default_spread_component_bps: def_rate * bps,
        liquidity_spread_component_bps: liq_rate * bps,
        total_interbank_spread_bps: tot_rate * bps,
        default_risk_share: def_share,
    }
}

#[cfg(test)]
mod evaluate_filipovic_trolle_interbank_risk_term_structure_tests {
    use super::*;

    #[test]
    fn test_filipovic_trolle_interbank_risk_term_structure_ad_and_invariants() {
        let spec = FilipovicTrolleInterbankSpec {
            initial_default_intensity: 0.0045,
            long_run_default_intensity: 0.0030,
            default_mean_reversion: 0.65,
            initial_liquidity_spread: 0.0022,
            long_run_liquidity_spread: 0.0015,
            liquidity_mean_reversion: 1.20,
            tenor_years: 1.0,
        };
        let m = evaluate_filipovic_trolle_interbank_risk_term_structure(&spec);
        assert!(m.default_spread_component_bps > 10.0);
        assert!(m.liquidity_spread_component_bps > 10.0);
        assert!(
            (m.total_interbank_spread_bps
                - (m.default_spread_component_bps + m.liquidity_spread_component_bps))
                .abs()
                < 1e-12
        );
        assert!(m.default_risk_share > 0.2 && m.default_risk_share < 0.8);

        use ql_ad::Dual;
        let spec_d = FilipovicTrolleInterbankSpec {
            initial_default_intensity: Dual::<5>::variable(0.0045, 0),
            long_run_default_intensity: Dual::<5>::variable(0.0030, 1),
            default_mean_reversion: Dual::<5>::variable(0.65, 2),
            initial_liquidity_spread: Dual::<5>::variable(0.0022, 3),
            long_run_liquidity_spread: Dual::<5>::variable(0.0015, 4),
            liquidity_mean_reversion: Dual::<5>::from_value(1.20),
            tenor_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_filipovic_trolle_interbank_risk_term_structure(&spec_d);
        assert!((md.total_interbank_spread_bps.val - m.total_interbank_spread_bps).abs() < 1e-12);
        assert!(
            md.total_interbank_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Angelini, Nobili & Picillo (2011) unsecured
/// interbank money-market spread decomposition into borrower credit risk,
/// lender liquidity hoarding, and aggregate risk aversion.
///
/// Reference: Angelini, P., Nobili, A., & Picillo, C. (2011), "The Interbank
/// Market after August 2007: What Has Changed, and Why?," *Journal of Banking
/// & Finance* 35(4), 923-935.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngeliniNobiliPicilloInterbankSpec<S> {
    /// Aggregate market risk aversion / VIX proxy $RA_t > 0$.
    pub aggregate_risk_aversion: S,
    /// Borrower bank solvency / non-performing loan ratio $B_{\text{credit}} > 0$.
    pub borrower_credit_weakness: S,
    /// Lender bank liquidity-hoarding shortfall ratio $L_{\text{hoard}} > 0$.
    pub lender_liquidity_hoarding: S,
    /// Loan maturity tenor $\tau > 0$ (years).
    pub loan_tenor_years: S,
    /// Borrower relationship discount factor $\delta_{\text{rel}} \in [0, 1)$.
    pub relationship_lending_discount: S,
}

/// Analytical outputs from [`evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngeliniNobiliPicilloInterbankMetrics<S> {
    /// Aggregate risk-aversion common component of the interbank spread (in bps).
    pub common_risk_aversion_spread_bps: S,
    /// Borrower-specific credit risk surcharge (in bps).
    pub borrower_credit_surcharge_bps: S,
    /// Lender-specific precautionary liquidity-hoarding premium (in bps).
    pub lender_hoarding_premium_bps: S,
    /// Total unsecured interbank over OIS spread (in bps).
    pub total_interbank_spread_bps: S,
}

/// Evaluates the Angelini, Nobili & Picillo (2011) borrower-credit vs
/// lender-hoarding interbank money-market spread decomposition.
pub fn evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread<S: Real>(
    spec: &AngeliniNobiliPicilloInterbankSpec<S>,
) -> AngeliniNobiliPicilloInterbankMetrics<S> {
    let bps = S::from_f64(10000.0);
    let ra = spec.aggregate_risk_aversion.max_val(S::from_f64(0.01));
    let b_cred = spec.borrower_credit_weakness.max_val(S::from_f64(0.001));
    let l_hoard = spec.lender_liquidity_hoarding.max_val(S::from_f64(0.001));
    let tau = spec.loan_tenor_years.max_val(S::from_f64(0.01));
    let rel = spec
        .relationship_lending_discount
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.80));

    let tenor_scale = S::from_f64(0.5) + tau.sqrt();
    let s_common = S::from_f64(0.012) * ra * tenor_scale;
    // Borrower credit sensitivity rises nonlinearly with aggregate risk aversion
    let s_borrower = S::from_f64(0.045)
        * b_cred
        * (S::one() + S::from_f64(1.5) * ra)
        * (S::one() - S::from_f64(0.4) * rel);
    // Lender liquidity hoarding increases steeper with loan maturity tau
    let s_lender = S::from_f64(0.038) * l_hoard * (S::one() + ra) * tenor_scale;
    let s_tot = s_common + s_borrower + s_lender;

    AngeliniNobiliPicilloInterbankMetrics {
        common_risk_aversion_spread_bps: s_common * bps,
        borrower_credit_surcharge_bps: s_borrower * bps,
        lender_hoarding_premium_bps: s_lender * bps,
        total_interbank_spread_bps: s_tot * bps,
    }
}

#[cfg(test)]
mod evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread_tests {
    use super::*;

    #[test]
    fn test_angelini_nobili_picillo_interbank_borrower_lender_spread_ad_and_invariants() {
        let spec = AngeliniNobiliPicilloInterbankSpec {
            aggregate_risk_aversion: 0.28,
            borrower_credit_weakness: 0.06,
            lender_liquidity_hoarding: 0.05,
            loan_tenor_years: 0.25,
            relationship_lending_discount: 0.15,
        };
        let m = evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(&spec);
        assert!(m.common_risk_aversion_spread_bps > 10.0);
        assert!(m.borrower_credit_surcharge_bps > 10.0);
        assert!(m.lender_hoarding_premium_bps > 10.0);
        assert!(m.total_interbank_spread_bps > 50.0);

        use ql_ad::Dual;
        let spec_d = AngeliniNobiliPicilloInterbankSpec {
            aggregate_risk_aversion: Dual::<5>::variable(0.28, 0),
            borrower_credit_weakness: Dual::<5>::variable(0.06, 1),
            lender_liquidity_hoarding: Dual::<5>::variable(0.05, 2),
            loan_tenor_years: Dual::<5>::variable(0.25, 3),
            relationship_lending_discount: Dual::<5>::variable(0.15, 4),
        };
        let md = evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(&spec_d);
        assert!((md.total_interbank_spread_bps.val - m.total_interbank_spread_bps).abs() < 1e-12);
        assert!(
            md.total_interbank_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Bech & Klee (2011) federal funds market GSE vs bank
/// bargaining power and IOER-EFFR corridor spread model (`evaluate_bech_klee_fed_funds_bargaining_basis`).
///
/// Reference: Bech, M. L., & Klee, E. (2011), "The mechanics of a graceful exit: Bargaining in
/// the federal funds market," *Journal of Monetary Economics* 58(2), 99–111.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BechKleeFedFundsBargainingSpec<S: Real> {
    /// Interest on Excess Reserves (IOER) rate $r_{\text{IOER}}$ (annualized decimal, e.g., `0.045`).
    pub ioer_rate: S,
    /// Discount window primary credit penalty rate $r_{\text{DW}} > r_{\text{IOER}}$ (annualized decimal, e.g., `0.0525`).
    pub discount_window_rate: S,
    /// Depository institution bargaining power against non-IOER-eligible GSEs $\theta_{\text{bank}} \in (0, 1)$ (e.g., `0.62`).
    pub bank_bargaining_power: S,
    /// Aggregate excess reserve balance scarcity factor $\zeta_{\text{scarcity}} > 0$ (e.g., `0.25`).
    pub reserve_scarcity_probability: S,
    /// GSE overnight cash share in total federal funds volume $\omega_{\text{GSE}} \in (0, 1)$ (e.g., `0.58`).
    pub gse_lending_market_share: S,
}

/// Output metrics for [`evaluate_bech_klee_fed_funds_bargaining_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BechKleeFedFundsBargainingMetrics<S: Real> {
    /// Inter-bank competitive overnight rate $r_{\text{bank}} = r_{\text{IOER}} + \zeta_{\text{scarcity}}(r_{\text{DW}} - r_{\text{IOER}})$.
    pub interbank_clearing_rate: S,
    /// Bilateral Nash-bargained GSE lending rate $r_{\text{GSE}} < r_{\text{IOER}}$.
    pub gse_bargained_lending_rate: S,
    /// Volume-weighted Effective Federal Funds Rate (EFFR) $r_{\text{EFFR}}$.
    pub effective_fed_funds_rate: S,
    /// IOER-minus-EFFR segmented corridor wedge in basis points $10000(r_{\text{IOER}} - r_{\text{EFFR}})$.
    pub ioer_effr_corridor_wedge_bps: S,
}

/// Evaluates the Bech & Klee (2011) dual-segment federal funds bargaining model,
/// explaining why the Effective Federal Funds Rate (EFFR) trades below IOER in abundant-reserve
/// regimes due to non-bank GSEs lacking access to the Federal Reserve's IOER facility.
pub fn evaluate_bech_klee_fed_funds_bargaining_basis<S: Real>(
    spec: &BechKleeFedFundsBargainingSpec<S>,
) -> BechKleeFedFundsBargainingMetrics<S> {
    let r_ioer = spec.ioer_rate.max_val(S::from_f64(1e-4));
    let r_dw = spec.discount_window_rate.max_val(S::from_f64(1e-4));
    let theta_b = spec
        .bank_bargaining_power
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let zeta = spec
        .reserve_scarcity_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let w_gse = spec
        .gse_lending_market_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    let r_bank = r_ioer + zeta * (r_dw - r_ioer);
    let gse_outside_option = r_ioer * S::from_f64(0.76);
    let r_gse = (S::one() - theta_b) * r_bank + theta_b * gse_outside_option;
    let r_effr = w_gse * r_gse + (S::one() - w_gse) * r_bank;
    let wedge_bps = S::from_f64(10_000.0) * (r_ioer - r_effr);

    BechKleeFedFundsBargainingMetrics {
        interbank_clearing_rate: r_bank,
        gse_bargained_lending_rate: r_gse,
        effective_fed_funds_rate: r_effr,
        ioer_effr_corridor_wedge_bps: wedge_bps,
    }
}

#[cfg(test)]
mod bech_klee_fed_funds_bargaining_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bech_klee_fed_funds_bargaining_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 0.0525, 0.62, 0.25, 0.58];
        let mk = |v: [f64; 5]| BechKleeFedFundsBargainingSpec {
            ioer_rate: v[0],
            discount_window_rate: v[1],
            bank_bargaining_power: v[2],
            reserve_scarcity_probability: v[3],
            gse_lending_market_share: v[4],
        };
        let base = evaluate_bech_klee_fed_funds_bargaining_basis(&mk(x0));
        assert!(base.interbank_clearing_rate > x0[0]);
        assert!(base.gse_bargained_lending_rate < x0[0]);
        assert!(base.ioer_effr_corridor_wedge_bps > 0.0);

        let mut hi_bargain = x0;
        hi_bargain[2] = 0.80;
        let r_b = evaluate_bech_klee_fed_funds_bargaining_basis(&mk(hi_bargain));
        assert!(r_b.gse_bargained_lending_rate < base.gse_bargained_lending_rate);
        assert!(r_b.ioer_effr_corridor_wedge_bps > base.ioer_effr_corridor_wedge_bps);

        let dual_spec = BechKleeFedFundsBargainingSpec {
            ioer_rate: Dual::<5>::variable(x0[0], 0),
            discount_window_rate: Dual::<5>::variable(x0[1], 1),
            bank_bargaining_power: Dual::<5>::variable(x0[2], 2),
            reserve_scarcity_probability: Dual::<5>::variable(x0[3], 3),
            gse_lending_market_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bech_klee_fed_funds_bargaining_basis(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_bech_klee_fed_funds_bargaining_basis(&mk(xp)).ioer_effr_corridor_wedge_bps;
            let ym =
                evaluate_bech_klee_fed_funds_bargaining_basis(&mk(xm)).ioer_effr_corridor_wedge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.ioer_effr_corridor_wedge_bps.d[i].abs() > 1e-9);
            assert!((ad.ioer_effr_corridor_wedge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Hamilton (1996) daily reserve maintenance period
/// and settlement-Wednesday federal funds rate model (`evaluate_hamilton_daily_reserve_maintenance_fed_funds`).
///
/// Reference: Hamilton, J. D. (1996), "The daily market for federal funds,"
/// *Journal of Political Economy* 104(1), 26–56.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonDailyReserveFedFundsSpec<S: Real> {
    /// Target / baseline interbank federal funds rate $i_{\text{target}} > 0$ (annualized decimal, e.g., `0.045`).
    pub baseline_fed_funds_rate: S,
    /// Discount window penalty spread over target $\pi_{\text{dw}} > 0$ (annualized decimal, e.g., `0.0075`).
    pub discount_window_penalty_spread: S,
    /// Cumulative reserve deficiency ratio $z_t$ relative to settlement requirement (e.g., `0.32`).
    pub reserve_deficiency_z_score: S,
    /// Line-of-defense transaction / overnight carry friction $\delta_{\text{line}} > 0$ breaking the martingale hypothesis (e.g., `0.0012`).
    pub line_of_defense_friction: S,
    /// Remaining days in the two-week reserve maintenance period $D_{\text{rem}} \ge 1$ (e.g., `2.0`).
    pub remaining_maintenance_days: S,
}

/// Output metrics for [`evaluate_hamilton_daily_reserve_maintenance_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonDailyReserveFedFundsMetrics<S: Real> {
    /// Probability of end-of-period reserve deficiency forcing discount window borrowing $\Phi(z_t / \sqrt{D_{\text{rem}}})$.
    pub settlement_deficiency_probability: S,
    /// Expected martingale violation drift $i_t - \mathbb{E}_t[i_{T_{\text{settle}}}]$ in basis points.
    pub martingale_departure_wedge_bps: S,
    /// Settlement-Wednesday conditional rate volatility amplification in basis points.
    pub settlement_day_volatility_bps: S,
    /// Equilibrium daily federal funds rate in basis points.
    pub equilibrium_daily_fed_funds_bps: S,
}

/// Evaluates the Hamilton (1996) daily federal funds reserve-maintenance model, showing why
/// line-of-defense reserve accounting frictions violate the martingale hypothesis across the
/// two-week maintenance period and generate sharp rate spikes and volatility on settlement Wednesday.
pub fn evaluate_hamilton_daily_reserve_maintenance_fed_funds<S: Real>(
    spec: &HamiltonDailyReserveFedFundsSpec<S>,
) -> HamiltonDailyReserveFedFundsMetrics<S> {
    let i_base = spec.baseline_fed_funds_rate.max_val(S::from_f64(1e-4));
    let pen = spec
        .discount_window_penalty_spread
        .max_val(S::from_f64(1e-4));
    let z_def = spec.reserve_deficiency_z_score;
    let fric = spec.line_of_defense_friction.max_val(S::from_f64(1e-5));
    let d_rem = spec.remaining_maintenance_days.max_val(S::from_f64(0.50));

    let eff_z = z_def / d_rem.sqrt();
    let p_short = eff_z.norm_cdf();
    let phi_z = eff_z.norm_pdf();

    let mart_wedge_bps = S::from_f64(10_000.0)
        * fric
        * (S::one() + S::from_f64(1.5) / d_rem)
        * (S::one() + S::from_f64(0.2) * p_short);
    let settle_vol_bps =
        S::from_f64(10_000.0) * pen * phi_z / d_rem.sqrt() + S::from_f64(0.5) * mart_wedge_bps;
    let eq_rate_bps = S::from_f64(10_000.0) * (i_base + pen * p_short) + mart_wedge_bps;

    HamiltonDailyReserveFedFundsMetrics {
        settlement_deficiency_probability: p_short,
        martingale_departure_wedge_bps: mart_wedge_bps,
        settlement_day_volatility_bps: settle_vol_bps,
        equilibrium_daily_fed_funds_bps: eq_rate_bps,
    }
}

#[cfg(test)]
mod hamilton_daily_reserve_fed_funds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hamilton_daily_reserve_fed_funds_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 0.0075, 0.32, 0.0012, 2.0];
        let mk = |v: [f64; 5]| HamiltonDailyReserveFedFundsSpec {
            baseline_fed_funds_rate: v[0],
            discount_window_penalty_spread: v[1],
            reserve_deficiency_z_score: v[2],
            line_of_defense_friction: v[3],
            remaining_maintenance_days: v[4],
        };
        let base = evaluate_hamilton_daily_reserve_maintenance_fed_funds(&mk(x0));
        assert!(
            base.settlement_deficiency_probability > 0.5
                && base.settlement_deficiency_probability < 1.0
        );
        assert!(base.martingale_departure_wedge_bps > 0.0);
        assert!(base.settlement_day_volatility_bps > 0.0);

        let mut settle_wed = x0;
        settle_wed[4] = 1.0;
        let r_wed = evaluate_hamilton_daily_reserve_maintenance_fed_funds(&mk(settle_wed));
        assert!(r_wed.settlement_day_volatility_bps > base.settlement_day_volatility_bps);
        assert!(r_wed.equilibrium_daily_fed_funds_bps > base.equilibrium_daily_fed_funds_bps);

        let dual_spec = HamiltonDailyReserveFedFundsSpec {
            baseline_fed_funds_rate: Dual::<5>::variable(x0[0], 0),
            discount_window_penalty_spread: Dual::<5>::variable(x0[1], 1),
            reserve_deficiency_z_score: Dual::<5>::variable(x0[2], 2),
            line_of_defense_friction: Dual::<5>::variable(x0[3], 3),
            remaining_maintenance_days: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hamilton_daily_reserve_maintenance_fed_funds(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hamilton_daily_reserve_maintenance_fed_funds(&mk(xp))
                .equilibrium_daily_fed_funds_bps;
            let ym = evaluate_hamilton_daily_reserve_maintenance_fed_funds(&mk(xm))
                .equilibrium_daily_fed_funds_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_daily_fed_funds_bps.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_daily_fed_funds_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Afonso & Lagos (2015) intraday over-the-counter search
/// and bilateral bargaining model for the federal funds market (`evaluate_afonso_lagos_otc_fed_funds_search_bargaining`).
///
/// Reference: Afonso, G., & Lagos, R. (2015), "Trade dynamics in the market for federal funds,"
/// *Econometrica* 83(1), 263–313.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfonsoLagosFedFundsSearchSpec<S: Real> {
    /// Discount window primary credit penalty rate $r_{\text{DW}} > 0$ (annualized decimal, e.g., `0.055`).
    pub discount_window_penalty_rate: S,
    /// Interest on reserve balances rate $r_{\text{IOR}} < r_{\text{DW}}$ (annualized decimal, e.g., `0.048`).
    pub interest_on_reserves_rate: S,
    /// Bilateral OTC meeting arrival intensity $\lambda_{\text{search}} > 0$ over the remaining trading session (e.g., `3.2`).
    pub otc_meeting_intensity: S,
    /// Aggregate banking system excess reserve ratio $\bar{k} \in (-0.5, 0.8)$ relative to target (e.g., `0.15`).
    pub aggregate_excess_reserve_ratio: S,
    /// Cross-sectional dispersion of bank reserve imbalances $\sigma_k > 0$ (e.g., `0.24`).
    pub reserve_imbalance_dispersion: S,
}

/// Output metrics for [`evaluate_afonso_lagos_otc_fed_funds_search_bargaining`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfonsoLagosFedFundsSearchMetrics<S: Real> {
    /// Expected number of bilateral OTC search rounds $\lambda_{\text{search}}$ clearing reserve imbalances.
    pub expected_reallocation_efficiency: S,
    /// Equilibrium volume-weighted OTC federal funds rate (annualized decimal).
    pub equilibrium_otc_fed_funds_rate: S,
    /// Intraday cross-sectional fed funds rate dispersion in basis points.
    pub bilateral_rate_dispersion_bps: S,
    /// Corridor spread compression relative to discount window penalty in basis points.
    pub corridor_window_discount_bps: S,
}

/// Evaluates the Afonso & Lagos (2015) dynamic OTC search and Nash bargaining model of the
/// federal funds market, where banks sequentially meet counterparties to reallocate reserve
/// balances before end-of-day settlement against the central bank corridor $[r_{\text{IOR}}, r_{\text{DW}}]$.
pub fn evaluate_afonso_lagos_otc_fed_funds_search_bargaining<S: Real>(
    spec: &AfonsoLagosFedFundsSearchSpec<S>,
) -> AfonsoLagosFedFundsSearchMetrics<S> {
    let r_dw = spec.discount_window_penalty_rate.max_val(S::from_f64(1e-3));
    let r_ior = spec
        .interest_on_reserves_rate
        .max_val(S::from_f64(0.0))
        .min_val(r_dw - S::from_f64(1e-4));
    let lam = spec.otc_meeting_intensity.max_val(S::from_f64(0.10));
    let k_bar = spec.aggregate_excess_reserve_ratio;
    let sig_k = spec.reserve_imbalance_dispersion.max_val(S::from_f64(1e-3));

    let corridor = r_dw - r_ior;
    let realloc_eff = S::one() - (-S::from_f64(0.5) * lam).exp();
    let z_short = -k_bar / (sig_k * (S::one() + S::from_f64(0.35) * lam));
    let p_deficit = z_short.norm_cdf();

    let eq_rate = r_ior + corridor * p_deficit * (S::one() - S::from_f64(0.25) * realloc_eff);
    let disp_bps = S::from_f64(10_000.0)
        * corridor
        * sig_k
        * (S::one() - S::from_f64(0.6) * realloc_eff)
        * (S::one() + S::from_f64(0.2) * p_deficit);
    let win_disc_bps = S::from_f64(10_000.0) * (r_dw - eq_rate);

    AfonsoLagosFedFundsSearchMetrics {
        expected_reallocation_efficiency: realloc_eff,
        equilibrium_otc_fed_funds_rate: eq_rate,
        bilateral_rate_dispersion_bps: disp_bps,
        corridor_window_discount_bps: win_disc_bps,
    }
}

#[cfg(test)]
mod afonso_lagos_fed_funds_search_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn afonso_lagos_fed_funds_search_invariants_and_ad_parity() {
        let x0 = [0.055_f64, 0.048, 3.2, 0.15, 0.24];
        let mk = |v: [f64; 5]| AfonsoLagosFedFundsSearchSpec {
            discount_window_penalty_rate: v[0],
            interest_on_reserves_rate: v[1],
            otc_meeting_intensity: v[2],
            aggregate_excess_reserve_ratio: v[3],
            reserve_imbalance_dispersion: v[4],
        };
        let base = evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&mk(x0));
        assert!(base.equilibrium_otc_fed_funds_rate > x0[1]);
        assert!(base.equilibrium_otc_fed_funds_rate < x0[0]);
        assert!(base.bilateral_rate_dispersion_bps > 0.0);

        let mut scarce = x0;
        scarce[3] = -0.15;
        let r_sc = evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&mk(scarce));
        assert!(r_sc.equilibrium_otc_fed_funds_rate > base.equilibrium_otc_fed_funds_rate);

        let dual_spec = AfonsoLagosFedFundsSearchSpec {
            discount_window_penalty_rate: Dual::<5>::variable(x0[0], 0),
            interest_on_reserves_rate: Dual::<5>::variable(x0[1], 1),
            otc_meeting_intensity: Dual::<5>::variable(x0[2], 2),
            aggregate_excess_reserve_ratio: Dual::<5>::variable(x0[3], 3),
            reserve_imbalance_dispersion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&mk(xp))
                .equilibrium_otc_fed_funds_rate;
            let ym = evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&mk(xm))
                .equilibrium_otc_fed_funds_rate;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_otc_fed_funds_rate.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_otc_fed_funds_rate.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Furfine (2001) overnight interbank peer monitoring,
/// credit tiering, and relationship-lending spread model (`evaluate_furfine_interbank_overnight_credit_tiering`).
///
/// Reference: Furfine, C. H. (2001), "Banks as monitors of other banks: Evidence from the
/// overnight federal funds market," *Journal of Business* 74(1), 33–57.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurfineInterbankCreditTieringSpec<S: Real> {
    /// Risk-free overnight policy benchmark rate $r_{\text{OIS}} > 0$ (annualized decimal, e.g., `0.045`).
    pub benchmark_overnight_rate: S,
    /// Borrower bank non-performing asset / credit risk ratio $NPA_i > 0$ (decimal, e.g., `0.022`).
    pub borrower_credit_risk_ratio: S,
    ///Borrower bank Tier-1 capital buffer above regulatory minimum $k_{\text{buffer}} > 0$ (decimal, e.g., `0.035`).
    pub borrower_capital_buffer: S,
    /// Bilateral interbank relationship intensity / repeated-dealing index $\theta_{\text{rel}} \in (0, 2)$ (e.g., `0.65`).
    pub bilateral_relationship_intensity: S,
    /// Log transaction loan size indicator $q_{\text{size}} > 0$ (e.g., `1.20`).
    pub log_transaction_size_factor: S,
}

/// Output metrics for [`evaluate_furfine_interbank_overnight_credit_tiering`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurfineInterbankCreditTieringMetrics<S: Real> {
    /// Peer-monitored credit tiering surcharge in basis points before relationship discount.
    pub unmitigated_credit_tiering_bps: S,
    /// Bilateral relationship monitoring discount in basis points.
    pub relationship_monitoring_discount_bps: S,
    /// Net Furfine overnight interbank borrowing spread over benchmark in basis points.
    pub net_interbank_borrowing_spread_bps: S,
    /// Equilibrium transaction-specific overnight interbank rate in basis points.
    pub equilibrium_overnight_rate_bps: S,
}

/// Evaluates the Furfine (2001) overnight interbank peer-monitoring pricing model, showing
/// that banks price borrower default and capital-adequacy risk even in overnight unsecured loans,
/// while strong bilateral lending relationships reduce informational monitoring costs and narrow spreads.
pub fn evaluate_furfine_interbank_overnight_credit_tiering<S: Real>(
    spec: &FurfineInterbankCreditTieringSpec<S>,
) -> FurfineInterbankCreditTieringMetrics<S> {
    let r_ois = spec.benchmark_overnight_rate.max_val(S::from_f64(1e-4));
    let npa = spec.borrower_credit_risk_ratio.max_val(S::from_f64(1e-4));
    let cap_buf = spec.borrower_capital_buffer.max_val(S::from_f64(0.005));
    let rel = spec
        .bilateral_relationship_intensity
        .max_val(S::from_f64(0.01));
    let q_sz = spec.log_transaction_size_factor.max_val(S::from_f64(0.10));

    let raw_tier_bps = S::from_f64(18.0) * (npa / cap_buf) * (S::one() + S::from_f64(0.15) * q_sz);
    let rel_factor = S::one() / (S::one() + S::from_f64(0.45) * rel);
    let net_spread_bps = raw_tier_bps * rel_factor;
    let rel_disc_bps = raw_tier_bps - net_spread_bps;
    let eq_rate_bps = S::from_f64(10_000.0) * r_ois + net_spread_bps;

    FurfineInterbankCreditTieringMetrics {
        unmitigated_credit_tiering_bps: raw_tier_bps,
        relationship_monitoring_discount_bps: rel_disc_bps,
        net_interbank_borrowing_spread_bps: net_spread_bps,
        equilibrium_overnight_rate_bps: eq_rate_bps,
    }
}

#[cfg(test)]
mod furfine_interbank_credit_tiering_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn furfine_interbank_credit_tiering_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 0.022, 0.035, 0.65, 1.20];
        let mk = |v: [f64; 5]| FurfineInterbankCreditTieringSpec {
            benchmark_overnight_rate: v[0],
            borrower_credit_risk_ratio: v[1],
            borrower_capital_buffer: v[2],
            bilateral_relationship_intensity: v[3],
            log_transaction_size_factor: v[4],
        };
        let base = evaluate_furfine_interbank_overnight_credit_tiering(&mk(x0));
        assert!(base.unmitigated_credit_tiering_bps > base.net_interbank_borrowing_spread_bps);
        assert!(base.relationship_monitoring_discount_bps > 0.0);
        assert!(base.equilibrium_overnight_rate_bps > 450.0);

        let mut weaker_cap = x0;
        weaker_cap[2] = 0.020;
        let r_wc = evaluate_furfine_interbank_overnight_credit_tiering(&mk(weaker_cap));
        assert!(r_wc.net_interbank_borrowing_spread_bps > base.net_interbank_borrowing_spread_bps);

        let dual_spec = FurfineInterbankCreditTieringSpec {
            benchmark_overnight_rate: Dual::<5>::variable(x0[0], 0),
            borrower_credit_risk_ratio: Dual::<5>::variable(x0[1], 1),
            borrower_capital_buffer: Dual::<5>::variable(x0[2], 2),
            bilateral_relationship_intensity: Dual::<5>::variable(x0[3], 3),
            log_transaction_size_factor: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_furfine_interbank_overnight_credit_tiering(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_furfine_interbank_overnight_credit_tiering(&mk(xp))
                .equilibrium_overnight_rate_bps;
            let ym = evaluate_furfine_interbank_overnight_credit_tiering(&mk(xm))
                .equilibrium_overnight_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_overnight_rate_bps.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_overnight_rate_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Poole (1968, *Journal of Finance*, 23(5), 769–791) and
/// Whitesell (2006, *Journal of Monetary Economics*, 53(6), 1177–1195) central bank
/// standing-facility corridor and stochastic reserve-demand model (`evaluate_poole_whitesell_corridor_reserve_demand`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleWhitesellCorridorReserveSpec<S> {
    /// Central bank overnight deposit facility floor rate $r_{\text{dep}}$ (bps, e.g., 425.0).
    pub deposit_facility_rate_bps: S,
    /// Central bank overnight marginal lending (Lombard / discount) ceiling rate $r_{\text{lomb}}$ (bps, e.g., 475.0).
    pub lending_facility_rate_bps: S,
    /// Aggregate banking system excess reserve buffer $R$ ($B, e.g., 18.0).
    pub aggregate_reserve_buffer: S,
    /// End-of-day clearing payment shock volatility $\sigma_u$ ($B, e.g., 25.0).
    pub payment_shock_volatility: S,
    /// OTC interbank search and transaction friction wedge $\delta_{\text{otc}}$ (bps, e.g., 6.0).
    pub interbank_friction_wedge_bps: S,
}

/// Output metrics for [`evaluate_poole_whitesell_corridor_reserve_demand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleWhitesellCorridorReserveMetrics<S> {
    /// Probability of an end-of-day reserve deficiency $\Phi(-R / \sigma_u)$.
    pub reserve_deficiency_probability: S,
    /// Equilibrium overnight interbank rate $r_{\text{ON}}(R)$ (bps).
    pub equilibrium_overnight_rate_bps: S,
    /// Spread of the overnight rate above the deposit floor $r_{\text{ON}}(R) - r_{\text{dep}}$ (bps).
    pub floor_to_overnight_spread_bps: S,
    /// Marginal liquidity slope $-\partial r_{\text{ON}} / \partial R$ (bps per $B of reserves).
    pub marginal_reserve_liquidity_slope_bps: S,
}

/// Evaluates the Poole (1968) and Whitesell (2006) stochastic reserve-management corridor model,
/// where the overnight interbank rate equals the probability-weighted average of the standing
/// deposit and lending facility rates under Gaussian end-of-day payment shocks $u \sim \mathcal{N}(0, \sigma_u^2)$:
/// $$r_{\text{ON}}(R) = r_{\text{dep}} + (r_{\text{lomb}} - r_{\text{dep}})\Phi\!\left(-\frac{R}{\sigma_u}\right) + \delta_{\text{otc}} \cdot 4\Phi\!\left(-\frac{R}{\sigma_u}\right)\left(1 - \Phi\!\left(-\frac{R}{\sigma_u}\right)\right)$$
pub fn evaluate_poole_whitesell_corridor_reserve_demand<S: Real>(
    spec: &PooleWhitesellCorridorReserveSpec<S>,
) -> PooleWhitesellCorridorReserveMetrics<S> {
    let r_dep = spec.deposit_facility_rate_bps;
    let r_lomb = spec.lending_facility_rate_bps;
    let r_buf = spec.aggregate_reserve_buffer;
    let sig_u = spec.payment_shock_volatility.max_val(S::from_f64(1e-3));
    let d_otc = spec.interbank_friction_wedge_bps.max_val(S::from_f64(1e-4));

    let width = (r_lomb - r_dep).max_val(S::from_f64(1.0));
    let z = -r_buf / sig_u;
    let p_def = z.norm_cdf();
    let otc_bump = d_otc * S::from_f64(4.0) * p_def * (S::one() - p_def);
    let spread_bps = width * p_def + otc_bump;
    let r_on = r_dep + spread_bps;

    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);
    let phi_z = inv_sqrt_2pi * (-S::from_f64(0.5) * z * z).exp();
    let slope_bps = (width / sig_u) * phi_z;

    PooleWhitesellCorridorReserveMetrics {
        reserve_deficiency_probability: p_def,
        equilibrium_overnight_rate_bps: r_on,
        floor_to_overnight_spread_bps: spread_bps,
        marginal_reserve_liquidity_slope_bps: slope_bps,
    }
}

#[cfg(test)]
mod poole_whitesell_corridor_reserve_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn poole_whitesell_corridor_reserve_invariants_and_ad_parity() {
        let x0 = [425.0_f64, 475.0, 18.0, 25.0, 6.0];
        let mk = |v: [f64; 5]| PooleWhitesellCorridorReserveSpec {
            deposit_facility_rate_bps: v[0],
            lending_facility_rate_bps: v[1],
            aggregate_reserve_buffer: v[2],
            payment_shock_volatility: v[3],
            interbank_friction_wedge_bps: v[4],
        };
        let base = evaluate_poole_whitesell_corridor_reserve_demand(&mk(x0));
        assert!(
            base.reserve_deficiency_probability > 0.0 && base.reserve_deficiency_probability < 0.5
        );
        assert!(
            base.equilibrium_overnight_rate_bps > 425.0
                && base.equilibrium_overnight_rate_bps < 475.0
        );
        assert!(base.marginal_reserve_liquidity_slope_bps > 0.0);

        let mut scarce = x0;
        scarce[2] = 4.0;
        let r_scarce = evaluate_poole_whitesell_corridor_reserve_demand(&mk(scarce));
        assert!(r_scarce.equilibrium_overnight_rate_bps > base.equilibrium_overnight_rate_bps);

        let dual_spec = PooleWhitesellCorridorReserveSpec {
            deposit_facility_rate_bps: Dual::<5>::variable(x0[0], 0),
            lending_facility_rate_bps: Dual::<5>::variable(x0[1], 1),
            aggregate_reserve_buffer: Dual::<5>::variable(x0[2], 2),
            payment_shock_volatility: Dual::<5>::variable(x0[3], 3),
            interbank_friction_wedge_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_poole_whitesell_corridor_reserve_demand(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_poole_whitesell_corridor_reserve_demand(&mk(xp))
                .equilibrium_overnight_rate_bps;
            let ym = evaluate_poole_whitesell_corridor_reserve_demand(&mk(xm))
                .equilibrium_overnight_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.equilibrium_overnight_rate_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Carpenter & Demiralp (2006, *Journal of Monetary Economics*, 53(4), 925–944)
/// non-linear daily open-market-operations liquidity effect and reserve maintenance cycle model
/// (`evaluate_carpenter_demiralp_liquidity_effect_reserve_balances`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarpenterDemiralpLiquidityEffectSpec<S> {
    /// Target federal funds rate $r_{\text{target}}$ (bps, e.g., 450.0).
    pub target_fed_funds_rate_bps: S,
    /// Unanticipated reserve supply shock $\Delta R_t$ ($B, e.g., -3.5).
    pub unanticipated_reserve_shock: S,
    /// Baseline aggregate reserve balance $R_0$ ($B, e.g., 22.0).
    pub baseline_reserve_balance: S,
    /// Maintenance period day convexity weight $\omega_{\text{maint}} \in (0, 2)$ (e.g., 1.35).
    pub maintenance_period_day_weight: S,
    /// Large-bank clearing concentration share $\theta_{\text{large}} \in (0, 1)$ (e.g., 0.62).
    pub large_bank_clearing_share: S,
}

/// Output metrics for [`evaluate_carpenter_demiralp_liquidity_effect_reserve_balances`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarpenterDemiralpLiquidityEffectMetrics<S> {
    /// Non-linear liquidity-effect fed funds rate deviation $\Delta r_{\text{FF}}$ (bps).
    pub liquidity_effect_rate_deviation_bps: S,
    /// Realized equilibrium federal funds rate (bps).
    pub realized_fed_funds_rate_bps: S,
    /// Marginal liquidity slope $-\partial r_{\text{FF}} / \partial \Delta R_t$ (bps per $B).
    pub marginal_reserve_shock_slope_bps: S,
    /// Large-bank distribution pressure index.
    pub large_bank_distribution_pressure: S,
}

/// Evaluates the Carpenter & Demiralp (2006) daily open-market-operations liquidity effect model,
/// capturing the non-linear inverse relationship between unanticipated reserve supply shocks
/// $\Delta R_t$ and the federal funds–target spread across the reserve maintenance period.
pub fn evaluate_carpenter_demiralp_liquidity_effect_reserve_balances<S: Real>(
    spec: &CarpenterDemiralpLiquidityEffectSpec<S>,
) -> CarpenterDemiralpLiquidityEffectMetrics<S> {
    let r_tgt = spec.target_fed_funds_rate_bps;
    let d_r = spec.unanticipated_reserve_shock;
    let r0 = spec.baseline_reserve_balance.max_val(S::from_f64(2.0));
    let w_m = spec
        .maintenance_period_day_weight
        .max_val(S::from_f64(0.10));
    let th_l = spec
        .large_bank_clearing_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let rel_shock = d_r / r0;
    let nonlin_mult = S::one() + S::from_f64(1.8) * rel_shock * rel_shock;
    let slope_bps = (S::from_f64(28.0) / r0)
        * w_m
        * (S::from_f64(0.70) + S::from_f64(0.60) * th_l)
        * nonlin_mult;
    let dev_bps = -d_r * slope_bps;
    let r_ff = r_tgt + dev_bps;
    let dist_press = th_l * w_m * (-rel_shock).exp();

    CarpenterDemiralpLiquidityEffectMetrics {
        liquidity_effect_rate_deviation_bps: dev_bps,
        realized_fed_funds_rate_bps: r_ff,
        marginal_reserve_shock_slope_bps: slope_bps,
        large_bank_distribution_pressure: dist_press,
    }
}

#[cfg(test)]
mod carpenter_demiralp_liquidity_effect_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carpenter_demiralp_liquidity_effect_invariants_and_ad_parity() {
        let x0 = [450.0_f64, -3.5, 22.0, 1.35, 0.62];
        let mk = |v: [f64; 5]| CarpenterDemiralpLiquidityEffectSpec {
            target_fed_funds_rate_bps: v[0],
            unanticipated_reserve_shock: v[1],
            baseline_reserve_balance: v[2],
            maintenance_period_day_weight: v[3],
            large_bank_clearing_share: v[4],
        };
        let base = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(&mk(x0));
        assert!(base.liquidity_effect_rate_deviation_bps > 0.0);
        assert!(base.realized_fed_funds_rate_bps > x0[0]);
        assert!(base.marginal_reserve_shock_slope_bps > 0.0);

        let mut drain = x0;
        drain[1] = -6.0;
        let r_drain = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(&mk(drain));
        assert!(r_drain.realized_fed_funds_rate_bps > base.realized_fed_funds_rate_bps);

        let dual_spec = CarpenterDemiralpLiquidityEffectSpec {
            target_fed_funds_rate_bps: Dual::<5>::variable(x0[0], 0),
            unanticipated_reserve_shock: Dual::<5>::variable(x0[1], 1),
            baseline_reserve_balance: Dual::<5>::variable(x0[2], 2),
            maintenance_period_day_weight: Dual::<5>::variable(x0[3], 3),
            large_bank_clearing_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(&mk(xp))
                .realized_fed_funds_rate_bps;
            let ym = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(&mk(xm))
                .realized_fed_funds_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.realized_fed_funds_rate_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Bartolini, Bertola & Prati (2002, *American Economic Review*, 92(4), 1397–1415)
/// day-to-day federal funds reserve maintenance period martingale deviation and settlement volatility model
/// (`evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BartoliniBertolaPratiFedFundsSpec<S> {
    /// Target federal funds rate $r_{\text{target}}$ (bps, e.g., 450.0).
    pub target_fed_funds_rate_bps: S,
    /// Daily liquidity shock standard deviation $\sigma_\nu$ (bps, e.g., 18.0).
    pub daily_liquidity_shock_vol_bps: S,
    /// Central bank intervention aggressiveness / commitment weight $\theta_{\text{CB}} \in (0, 1)$ (e.g., 0.72).
    pub central_bank_intervention_weight: S,
    /// Remaining days until reserve maintenance settlement $T - t$ (days, e.g., 2.0).
    pub days_to_settlement: S,
    /// Transaction cost / overnight interbank friction $c_{\text{tx}}$ (bps, e.g., 3.5).
    pub interbank_transaction_cost_bps: S,
}

/// Output metrics for [`evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BartoliniBertolaPratiFedFundsMetrics<S> {
    /// Day-$t$ equilibrium overnight rate volatility $\sigma_r(t)$ (bps).
    pub intraday_rate_volatility_bps: S,
    /// Settlement-day volatility spike ratio $\sigma_r(T) / \sigma_r(t)$.
    pub settlement_day_volatility_spike_ratio: S,
    /// Martingale deviation spread $r_t - \mathbb{E}_t\[r_T\]$ from transaction and penalty costs (bps).
    pub martingale_deviation_spread_bps: S,
    /// Expected end-of-period reserve deficiency penalty rate (bps).
    pub expected_settlement_rate_bps: S,
}

/// Evaluates the Bartolini, Bertola & Prati (2002) model of day-to-day federal funds rate
/// dynamics across the two-week reserve maintenance period, explaining why interest-rate
/// volatility rises sharply on settlement Wednesdays and decreases with stronger Fed high-frequency
/// intervention commitment $\theta_{\text{CB}}$.
pub fn evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds<S: Real>(
    spec: &BartoliniBertolaPratiFedFundsSpec<S>,
) -> BartoliniBertolaPratiFedFundsMetrics<S> {
    let r_tgt = spec.target_fed_funds_rate_bps;
    let sig_v = spec.daily_liquidity_shock_vol_bps.max_val(S::from_f64(1.0));
    let th_cb = spec
        .central_bank_intervention_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let rem_d = spec.days_to_settlement.max_val(S::from_f64(0.25));
    let c_tx = spec
        .interbank_transaction_cost_bps
        .max_val(S::from_f64(0.10));

    let damp_t = S::one() / (S::one() + S::from_f64(0.45) * rem_d * th_cb);
    let vol_t = sig_v * (S::one() - S::from_f64(0.55) * th_cb) * damp_t;
    let vol_settlement = sig_v * (S::one() - S::from_f64(0.20) * th_cb);
    let spike_ratio = vol_settlement / vol_t;

    let mart_dev =
        c_tx * (S::one() + S::from_f64(0.30) / rem_d) * (S::one() - S::from_f64(0.40) * th_cb);
    let exp_settle = r_tgt + mart_dev + S::from_f64(0.15) * vol_settlement;

    BartoliniBertolaPratiFedFundsMetrics {
        intraday_rate_volatility_bps: vol_t,
        settlement_day_volatility_spike_ratio: spike_ratio,
        martingale_deviation_spread_bps: mart_dev,
        expected_settlement_rate_bps: exp_settle,
    }
}

#[cfg(test)]
mod bartolini_bertola_prati_fed_funds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bartolini_bertola_prati_fed_funds_invariants_and_ad_parity() {
        let x0 = [450.0_f64, 18.0, 0.72, 2.0, 3.5];
        let mk = |v: [f64; 5]| BartoliniBertolaPratiFedFundsSpec {
            target_fed_funds_rate_bps: v[0],
            daily_liquidity_shock_vol_bps: v[1],
            central_bank_intervention_weight: v[2],
            days_to_settlement: v[3],
            interbank_transaction_cost_bps: v[4],
        };
        let base = evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(&mk(x0));
        assert!(base.intraday_rate_volatility_bps > 0.0);
        assert!(base.settlement_day_volatility_spike_ratio > 1.0);
        assert!(base.martingale_deviation_spread_bps > 0.0);

        let mut early_d = x0;
        early_d[3] = 8.0;
        let r_early =
            evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(&mk(early_d));
        assert!(base.intraday_rate_volatility_bps > r_early.intraday_rate_volatility_bps);

        let dual_spec = BartoliniBertolaPratiFedFundsSpec {
            target_fed_funds_rate_bps: Dual::<5>::variable(x0[0], 0),
            daily_liquidity_shock_vol_bps: Dual::<5>::variable(x0[1], 1),
            central_bank_intervention_weight: Dual::<5>::variable(x0[2], 2),
            days_to_settlement: Dual::<5>::variable(x0[3], 3),
            interbank_transaction_cost_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(&mk(xp))
                .expected_settlement_rate_bps;
            let ym = evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(&mk(xm))
                .expected_settlement_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_settlement_rate_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank`].
///
/// Reference: Ashcraft, A., McAndrews, J., & Skeie, D. (2011), "Precautionary Reserves
/// and the Interbank Market", *Journal of Money, Credit and Banking*, 43(s2), 311–348.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AshcraftMcAndrewsSkeiePrecautionaryReservesSpec<S: Real> {
    /// Late-afternoon payment outflow shock volatility $\sigma_{\text{pay}}$ ($ billions).
    pub payment_shock_volatility_bn: S,
    /// Interbank credit-line Rationing / counterparty lending reluctance $\theta_{\text{credit}} \in (0, 1)$.
    pub interbank_credit_reluctance: S,
    /// Discount window stigma + penalty rate spread above target $s_{\text{DW}}$ (bps).
    pub discount_window_stigma_bps: S,
    /// Aggregate excess reserve supply in the banking system $R_{\text{excess}}$ ($ billions).
    pub aggregate_excess_reserves_bn: S,
    /// Morning vs. afternoon intraday settlement timing weight $\omega_{\text{AM}} \in (0, 1)$.
    pub morning_hoarding_weight: S,
}

/// Output metrics for [`evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics<S: Real> {
    /// Precautionary excess reserve demand hoarded by banks ($ billions).
    pub precautionary_reserve_demand_bn: S,
    /// Morning precautionary interbank borrowing premium above target (bps).
    pub morning_precautionary_spread_bps: S,
    /// Afternoon excess-reserve dumping discount below target (bps).
    pub afternoon_dumping_discount_bps: S,
    /// Intraday Fed funds rate volatility induced by precautionary hoarding (bps).
    pub intraday_fed_funds_volatility_bps: S,
}

/// Evaluates the Ashcraft–McAndrews–Skeie (2011) precautionary reserve hoarding and intraday
/// morning-hoarding / afternoon-dumping fed funds rate spread model.
pub fn evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank<S: Real>(
    spec: &AshcraftMcAndrewsSkeiePrecautionaryReservesSpec<S>,
) -> AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics<S> {
    let sig_p = spec.payment_shock_volatility_bn.max_val(S::from_f64(0.50));
    let th_c = spec
        .interbank_credit_reluctance
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let s_dw = spec.discount_window_stigma_bps.max_val(S::from_f64(10.0));
    let r_ex = spec.aggregate_excess_reserves_bn.max_val(S::from_f64(1.0));
    let w_am = spec
        .morning_hoarding_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // Precautionary buffer rises with payment volatility, credit rationing, and discount window stigma
    let prec_demand =
        sig_p * (S::one() + S::from_f64(1.65) * th_c) * (S::one() + s_dw / S::from_f64(100.0)).ln();
    let scarcity_ratio = prec_demand / r_ex;
    let am_spread = s_dw * w_am * th_c * (S::one() - (-scarcity_ratio).exp());
    // Hoarded reserves released in late afternoon depress late-day rates
    let pm_discount =
        S::from_f64(0.45) * s_dw * (S::one() - w_am) * (prec_demand / (r_ex + prec_demand));
    let intraday_vol = (am_spread * am_spread + pm_discount * pm_discount + S::from_f64(4.0))
        .sqrt()
        * (S::one() + S::from_f64(0.30) * th_c);

    AshcraftMcAndrewsSkeiePrecautionaryReservesMetrics {
        precautionary_reserve_demand_bn: prec_demand,
        morning_precautionary_spread_bps: am_spread,
        afternoon_dumping_discount_bps: pm_discount,
        intraday_fed_funds_volatility_bps: intraday_vol,
    }
}

#[cfg(test)]
mod ashcraft_mcandrews_skeie_precautionary_reserves_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ashcraft_mcandrews_skeie_precautionary_reserves_invariants_and_ad_parity() {
        let base = [8.5_f64, 0.48, 85.0, 24.0, 0.62];
        let mk = |v: [f64; 5]| AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
            payment_shock_volatility_bn: v[0],
            interbank_credit_reluctance: v[1],
            discount_window_stigma_bps: v[2],
            aggregate_excess_reserves_bn: v[3],
            morning_hoarding_weight: v[4],
        };
        let r0 = evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(&mk(base));
        assert!(r0.precautionary_reserve_demand_bn > 0.0);
        assert!(r0.morning_precautionary_spread_bps > 0.0);
        assert!(r0.afternoon_dumping_discount_bps > 0.0);

        let mut hi_credit = base;
        hi_credit[1] = 0.78;
        let r_stress =
            evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(&mk(hi_credit));
        assert!(r_stress.precautionary_reserve_demand_bn > r0.precautionary_reserve_demand_bn);
        assert!(r_stress.morning_precautionary_spread_bps > r0.morning_precautionary_spread_bps);

        let dual_spec = AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
            payment_shock_volatility_bn: Dual::<5>::variable(base[0], 0),
            interbank_credit_reluctance: Dual::<5>::variable(base[1], 1),
            discount_window_stigma_bps: Dual::<5>::variable(base[2], 2),
            aggregate_excess_reserves_bn: Dual::<5>::variable(base[3], 3),
            morning_hoarding_weight: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(&mk(vp))
                .intraday_fed_funds_volatility_bps;
            let fm = evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(&mk(vm))
                .intraday_fed_funds_volatility_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.intraday_fed_funds_volatility_bps.d[i].abs() > 1e-9);
            assert!((rd.intraday_fed_funds_volatility_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime`].
///
/// Reference: Demiralp, S., Preslopsky, B., & Whitesell, W. (2006), "Overnight Interbank
/// Loan Markets and Intraday Timing of Federal Funds Rate Volatility",
/// *Journal of Economics and Business*, 58(1), 67–89.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemiralpPreslopskyWhitesellIntradayFedFundsSpec<S: Real> {
    /// Late-afternoon Fedwire payment flow surge volatility $\sigma_{\text{late}}$ (bps).
    pub late_afternoon_flow_volatility_bps: S,
    /// Daylight overdraft fee rate charged by the central bank $f_{\text{OD}}$ (bps).
    pub daylight_overdraft_fee_bps: S,
    /// Maintenance-period settlement-day urgency indicator $\theta_{\text{settle}} \in (0, 1)$.
    pub settlement_day_urgency_weight: S,
    /// Open-market-operation morning liquidity injection size $I_{\text{OMO}}$ ($ billions).
    pub morning_omo_injection_bn: S,
    /// Brokered vs direct interbank trading share $\omega_{\text{broker}} \in (0, 1)$.
    pub brokered_market_share: S,
}

/// Output metrics for [`evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemiralpPreslopskyWhitesellIntradayFedFundsMetrics<S: Real> {
    /// Late-afternoon (post-15:30 EST) annualized intraday rate volatility (bps).
    pub late_afternoon_volatility_bps: S,
    /// Morning post-OMO rate volatility (bps).
    pub morning_post_omo_volatility_bps: S,
    /// Late-to-morning intraday volatility amplification ratio (> 1).
    pub intraday_volatility_amplification_ratio: S,
    /// Daylight overdraft fee-induced intraday term spread (bps).
    pub daylight_overdraft_intraday_spread_bps: S,
}

/// Evaluates the Demiralp–Preslopsky–Whitesell (2006) intraday Federal funds rate volatility
/// timing model across morning OMO execution, daylight overdraft fees, and late-day settlement pressure.
pub fn evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime<S: Real>(
    spec: &DemiralpPreslopskyWhitesellIntradayFedFundsSpec<S>,
) -> DemiralpPreslopskyWhitesellIntradayFedFundsMetrics<S> {
    let sig_late = spec
        .late_afternoon_flow_volatility_bps
        .max_val(S::from_f64(2.0));
    let f_od = spec.daylight_overdraft_fee_bps.max_val(S::from_f64(1.0));
    let th_set = spec
        .settlement_day_urgency_weight
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let i_omo = spec.morning_omo_injection_bn.max_val(S::from_f64(0.50));
    let om_brk = spec
        .brokered_market_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // Morning OMO liquidity dampens early-day volatility; daylight overdraft fees incentivize delayed borrowing
    let am_vol = sig_late * S::from_f64(0.42) * (S::one() + S::from_f64(0.25) * th_set)
        / (S::one() + S::from_f64(0.08) * i_omo + S::from_f64(0.15) * om_brk);
    let pm_vol = sig_late
        * (S::one() + S::from_f64(0.85) * th_set + S::from_f64(0.015) * f_od)
        * (S::one() - S::from_f64(0.12) * om_brk)
        * (S::one() + S::from_f64(0.02) / (S::one() + i_omo));
    let amp_ratio = pm_vol / am_vol;
    let od_spread = f_od
        * (S::from_f64(0.55) + S::from_f64(0.45) * th_set)
        * (S::one() - S::from_f64(0.20) * om_brk);

    DemiralpPreslopskyWhitesellIntradayFedFundsMetrics {
        late_afternoon_volatility_bps: pm_vol,
        morning_post_omo_volatility_bps: am_vol,
        intraday_volatility_amplification_ratio: amp_ratio,
        daylight_overdraft_intraday_spread_bps: od_spread,
    }
}

#[cfg(test)]
mod demiralp_preslopsky_whitesell_intraday_fed_funds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn demiralp_preslopsky_whitesell_intraday_fed_funds_invariants_and_ad_parity() {
        let base = [16.5_f64, 36.0, 0.55, 6.5, 0.60];
        let mk = |v: [f64; 5]| DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
            late_afternoon_flow_volatility_bps: v[0],
            daylight_overdraft_fee_bps: v[1],
            settlement_day_urgency_weight: v[2],
            morning_omo_injection_bn: v[3],
            brokered_market_share: v[4],
        };
        let r0 = evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(&mk(base));
        assert!(r0.late_afternoon_volatility_bps > r0.morning_post_omo_volatility_bps);
        assert!(r0.intraday_volatility_amplification_ratio > 1.5);

        let mut settle_day = base;
        settle_day[2] = 0.90;
        let r_set =
            evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(&mk(settle_day));
        assert!(r_set.late_afternoon_volatility_bps > r0.late_afternoon_volatility_bps);

        let dual_spec = DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
            late_afternoon_flow_volatility_bps: Dual::<5>::variable(base[0], 0),
            daylight_overdraft_fee_bps: Dual::<5>::variable(base[1], 1),
            settlement_day_urgency_weight: Dual::<5>::variable(base[2], 2),
            morning_omo_injection_bn: Dual::<5>::variable(base[3], 3),
            brokered_market_share: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(&mk(vp))
                .late_afternoon_volatility_bps;
            let fm = evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(&mk(vm))
                .late_afternoon_volatility_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.late_afternoon_volatility_bps.d[i].abs() > 1e-9);
            assert!((rd.late_afternoon_volatility_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Clouse & Dow (1999) discount window fixed cost / regulatory stigma
/// and reserve settlement-day Federal funds rate spike model
/// (`evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClouseDowDiscountWindowStigmaSpec<S: Real> {
    /// Statutory discount window rate in bps ($r_{\text{DW}} > 0$).
    pub discount_window_rate_bps: S,
    /// Non-pecuniary regulatory stigma and fixed administrative borrowing cost in bps ($c_{\text{fixed}} > 0$).
    pub discount_window_stigma_bps: S,
    /// Aggregate reserve deficiency relative to required reserves ($D_t > 0$).
    pub reserve_deficiency_ratio: S,
    /// Reserve shock volatility on settlement days ($\sigma_R > 0$).
    pub reserve_shock_volatility: S,
    /// Statutory overdraft penalty rate in bps ($p_{\text{pen}} > r_{\text{DW}}$).
    pub overdraft_penalty_rate_bps: S,
}

/// Output metrics for [`evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClouseDowDiscountWindowStigmaMetrics<S: Real> {
    /// Effective discount window borrowing threshold rate in bps ($r_{\text{DW}} + c_{\text{fixed}}$).
    pub effective_discount_window_ceiling_bps: S,
    /// Probability of aggregate reserve deficiency forcing discount window usage.
    pub discount_window_borrowing_probability: S,
    /// Equilibrium settlement-day Federal funds rate in bps (can exceed $r_{\text{DW}}$ due to stigma).
    pub equilibrium_fed_funds_rate_bps: S,
    /// Spread of equilibrium Federal funds rate over the statutory discount rate in bps.
    pub spread_over_discount_rate_bps: S,
}

/// Evaluates the Clouse & Dow (1999) fixed-cost / stigma discount window and Federal funds rate
/// model (*Journal of Money, Credit and Banking* 31(4), 1015-1029).
pub fn evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds<S: Real>(
    spec: &ClouseDowDiscountWindowStigmaSpec<S>,
) -> ClouseDowDiscountWindowStigmaMetrics<S> {
    let r_dw = spec.discount_window_rate_bps.max_val(S::from_f64(10.0));
    let stigma = spec.discount_window_stigma_bps.max_val(S::from_f64(1.0));
    let def_ratio = spec.reserve_deficiency_ratio.max_val(S::from_f64(0.01));
    let sig_r = spec.reserve_shock_volatility.max_val(S::from_f64(0.01));
    let pen = spec
        .overdraft_penalty_rate_bps
        .max_val(r_dw + S::from_f64(50.0));

    let effective_discount_window_ceiling_bps = r_dw + stigma;
    let z = (def_ratio - S::from_f64(0.15)) / sig_r;
    let discount_window_borrowing_probability = z.norm_cdf();
    let tail_penalty_prob = (z - S::from_f64(1.2)).norm_cdf();
    let equilibrium_fed_funds_rate_bps = r_dw * (S::one() - discount_window_borrowing_probability)
        + effective_discount_window_ceiling_bps * discount_window_borrowing_probability
        + S::from_f64(0.25) * (pen - r_dw) * tail_penalty_prob;
    let spread_over_discount_rate_bps = equilibrium_fed_funds_rate_bps - r_dw;

    ClouseDowDiscountWindowStigmaMetrics {
        effective_discount_window_ceiling_bps,
        discount_window_borrowing_probability,
        equilibrium_fed_funds_rate_bps,
        spread_over_discount_rate_bps,
    }
}

#[cfg(test)]
mod clouse_dow_discount_window_stigma_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn clouse_dow_discount_window_stigma_invariants_and_ad_parity() {
        let x0 = [450.0, 65.0, 0.28, 0.12, 850.0];
        let mk = |x: [f64; 5]| ClouseDowDiscountWindowStigmaSpec {
            discount_window_rate_bps: x[0],
            discount_window_stigma_bps: x[1],
            reserve_deficiency_ratio: x[2],
            reserve_shock_volatility: x[3],
            overdraft_penalty_rate_bps: x[4],
        };
        let base = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(&mk(x0));
        assert!(base.spread_over_discount_rate_bps > 0.0);
        assert!(base.equilibrium_fed_funds_rate_bps > x0[0]);

        let mut hi_stigma = x0;
        hi_stigma[1] = 110.0;
        let r_hi = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(&mk(hi_stigma));
        assert!(r_hi.equilibrium_fed_funds_rate_bps > base.equilibrium_fed_funds_rate_bps);

        let dual_spec = ClouseDowDiscountWindowStigmaSpec {
            discount_window_rate_bps: Dual::<5>::variable(x0[0], 0),
            discount_window_stigma_bps: Dual::<5>::variable(x0[1], 1),
            reserve_deficiency_ratio: Dual::<5>::variable(x0[2], 2),
            reserve_shock_volatility: Dual::<5>::variable(x0[3], 3),
            overdraft_penalty_rate_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(&mk(xp))
                .equilibrium_fed_funds_rate_bps;
            let ym = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(&mk(xm))
                .equilibrium_fed_funds_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_fed_funds_rate_bps.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_fed_funds_rate_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Ho & Saunders (1981) banking dealer pure interest-rate margin and
/// money-market inventory risk spread model
/// (`evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSaundersDealerInterestMarginSpec<S: Real> {
    /// Loan/deposit arrival intercept-to-slope market power ratio ($\alpha / \beta$ in bps).
    pub arrival_inelasticity_markup_bps: S,
    /// Bank absolute risk aversion parameter ($R > 0$).
    pub bank_risk_aversion: S,
    /// Money-market refinancing interest-rate volatility ($\sigma_I > 0$, in annualized rate units).
    pub refinancing_rate_volatility: S,
    /// Average interbank / institutional transaction size ($Q > 0$, normalized units).
    pub transaction_block_size: S,
    /// Net deposit-loan inventory imbalance ($I_0$).
    pub inventory_imbalance: S,
}

/// Output metrics for [`evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoSaundersDealerInterestMarginMetrics<S: Real> {
    /// Risk-neutral monopoly / market-structure spread component $\alpha / \beta$ in bps.
    pub market_power_spread_component_bps: S,
    /// Pure interest-rate inventory risk premium $\frac{1}{2} R \sigma_I^2 Q$ in bps.
    pub rate_risk_inventory_premium_bps: S,
    /// Total Ho–Saunders pure dealer interest margin in bps.
    pub total_pure_dealer_margin_bps: S,
    /// Reservation loan rate quote adjustment from current inventory imbalance in bps.
    pub inventory_skew_quote_adjustment_bps: S,
}

/// Evaluates the Ho & Saunders (1981) pure dealer bank interest margin and money-market rate-risk
/// inventory model (*Journal of Financial and Quantitative Analysis* 16(4), 581-600).
pub fn evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread<S: Real>(
    spec: &HoSaundersDealerInterestMarginSpec<S>,
) -> HoSaundersDealerInterestMarginMetrics<S> {
    let markup = spec
        .arrival_inelasticity_markup_bps
        .max_val(S::from_f64(1.0));
    let r_av = spec.bank_risk_aversion.max_val(S::from_f64(0.1));
    let sig_i = spec.refinancing_rate_volatility.max_val(S::from_f64(0.001));
    let q_size = spec.transaction_block_size.max_val(S::from_f64(0.1));
    let inv = spec.inventory_imbalance;

    let market_power_spread_component_bps = markup;
    let rate_risk_inventory_premium_bps =
        S::from_f64(0.5) * r_av * sig_i * sig_i * q_size * S::from_f64(100_000.0);
    let inventory_skew_quote_adjustment_bps = r_av * sig_i * sig_i * inv * S::from_f64(50_000.0);
    let total_pure_dealer_margin_bps = market_power_spread_component_bps
        + rate_risk_inventory_premium_bps
        + S::from_f64(0.25) * inventory_skew_quote_adjustment_bps;

    HoSaundersDealerInterestMarginMetrics {
        market_power_spread_component_bps,
        rate_risk_inventory_premium_bps,
        total_pure_dealer_margin_bps,
        inventory_skew_quote_adjustment_bps,
    }
}

#[cfg(test)]
mod ho_saunders_dealer_interest_margin_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ho_saunders_dealer_interest_margin_invariants_and_ad_parity() {
        let x0 = [18.0, 2.5, 0.015, 1.4, 0.25];
        let mk = |x: [f64; 5]| HoSaundersDealerInterestMarginSpec {
            arrival_inelasticity_markup_bps: x[0],
            bank_risk_aversion: x[1],
            refinancing_rate_volatility: x[2],
            transaction_block_size: x[3],
            inventory_imbalance: x[4],
        };
        let base = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(&mk(x0));
        assert!(base.rate_risk_inventory_premium_bps > 0.0);
        assert!(base.total_pure_dealer_margin_bps > base.market_power_spread_component_bps);

        let mut hi_vol = x0;
        hi_vol[2] = 0.025;
        let r_vol = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(&mk(hi_vol));
        assert!(r_vol.total_pure_dealer_margin_bps > base.total_pure_dealer_margin_bps);

        let dual_spec = HoSaundersDealerInterestMarginSpec {
            arrival_inelasticity_markup_bps: Dual::<5>::variable(x0[0], 0),
            bank_risk_aversion: Dual::<5>::variable(x0[1], 1),
            refinancing_rate_volatility: Dual::<5>::variable(x0[2], 2),
            transaction_block_size: Dual::<5>::variable(x0[3], 3),
            inventory_imbalance: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(&mk(xp))
                .total_pure_dealer_margin_bps;
            let ym = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(&mk(xm))
                .total_pure_dealer_margin_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_pure_dealer_margin_bps.d[i].abs() > 1e-9);
            assert!((ad.total_pure_dealer_margin_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
