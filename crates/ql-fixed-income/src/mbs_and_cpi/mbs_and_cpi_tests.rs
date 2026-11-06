#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn bond_asw_and_z_spread_identities_and_ift_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let ois = FlatForwardCurve::new(d, 0.03);
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let taus = vec![1.0; 5];
        let mut theo = 0.0;
        for &t in &times {
            theo += 0.04 * ois.discount_factor(t);
        }
        theo += ois.discount_factor(5.0);
        let at_theo = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: theo,
                accrued_interest: 0.0,
                coupon_rate: 0.04,
                payment_times: times.clone(),
                accrual_fractions: taus.clone(),
            },
            &ois,
        );
        assert!(at_theo.par_asset_swap_spread.abs() < 1e-12);
        assert!(at_theo.market_value_asset_swap_spread.abs() < 1e-12);
        assert!(at_theo.z_spread.abs() < 1e-12);

        let at_par = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: 1.0,
                accrued_interest: 0.0,
                coupon_rate: 0.04,
                payment_times: times.clone(),
                accrual_fractions: taus.clone(),
            },
            &ois,
        );
        assert!(
            (at_par.par_asset_swap_spread - at_par.market_value_asset_swap_spread).abs() < 1e-12
        );

        let h = 1e-5;
        let eval_z = |p: f64| {
            analyze_bond_asset_swap_and_z_spread(
                &BondAssetSwapSpec {
                    clean_price: p,
                    accrued_interest: 0.01,
                    coupon_rate: 0.04,
                    payment_times: times.clone(),
                    accrual_fractions: taus.clone(),
                },
                &ois,
            )
            .z_spread
        };
        let fd = (eval_z(0.96 + h) - eval_z(0.96 - h)) / (2.0 * h);
        type D = Dual<1>;
        let ois_d = FlatForwardCurve::new(d, D::from_value(0.03));
        let rep_d = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: D::variable(0.96, 0),
                accrued_interest: D::from_value(0.01),
                coupon_rate: D::from_value(0.04),
                payment_times: times,
                accrual_fractions: taus,
            },
            &ois_d,
        );
        assert!((rep_d.z_spread.d[0] - fd).abs() < 1e-6);
        assert!((rep_d.z_spread.d[0] + 1.0 / rep_d.spread_dv01.val).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn mbs_burnout_oas_zero_recovery_burnout_monotonicity_and_ift_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let curve = FlatForwardCurve::new(d, 0.035);
        let mut spec = MbsBurnoutOasSpec {
            market_price: 100.0,
            original_balance: 100.0,
            wac: 0.060,
            pass_through_rate: 0.055,
            term_months: 60,
            seasoning_months: 12,
            turnover_cpr: 0.06,
            max_refi_cpr: 0.35,
            refi_slope: 80.0,
            refi_incentive_threshold: 0.005,
            burnout_beta: 12.0,
            primary_secondary_spread: 0.010,
        };
        let (p0, wal_with_burnout, b_term) = price_mbs_with_burnout(&spec, &curve, 0.0);
        spec.market_price = p0;
        let rep0 = analyze_mbs_burnout_oas_ad(&spec, &curve);
        assert!(rep0.oas.abs() < 1e-9);
        assert!(b_term < 1.0 && b_term > 0.0);
        assert!(rep0.option_adjusted_duration > 0.0);

        let mut no_burn = spec.clone();
        no_burn.burnout_beta = 0.0;
        let (_, wal_no_burnout, b_no) = price_mbs_with_burnout(&no_burn, &curve, 0.0);
        assert!((b_no - 1.0).abs() < 1e-12);
        // Burnout slows in-the-money refinancing over time, extending WAL
        assert!(wal_with_burnout > wal_no_burnout);

        let h = 1e-5;
        let eval_oas = |mp: f64| {
            let mut s = spec.clone();
            s.market_price = mp;
            analyze_mbs_burnout_oas_ad(&s, &curve).oas
        };
        let fd = (eval_oas(101.5 + h) - eval_oas(101.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let curve_d = FlatForwardCurve::new(d, D::from_value(0.035));
        let spec_d = MbsBurnoutOasSpec {
            market_price: D::variable(101.5, 0),
            original_balance: D::from_value(100.0),
            wac: D::from_value(0.060),
            pass_through_rate: D::from_value(0.055),
            term_months: 60,
            seasoning_months: 12,
            turnover_cpr: D::from_value(0.06),
            max_refi_cpr: D::from_value(0.35),
            refi_slope: D::from_value(80.0),
            refi_incentive_threshold: D::from_value(0.005),
            burnout_beta: D::from_value(12.0),
            primary_secondary_spread: D::from_value(0.010),
        };
        let ad = analyze_mbs_burnout_oas_ad(&spec_d, &curve_d).oas;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(r: T) -> DavidsonLevinIoPoStripMbsSpec<T> {
        DavidsonLevinIoPoStripMbsSpec {
            notional: T::from_f64(100.0),
            wac_annual: T::from_f64(0.065),
            pass_through_coupon_annual: T::from_f64(0.06),
            current_mortgage_rate: r,
            discount_rate_annual: T::from_f64(0.04),
            remaining_months: 24,
            loan_age_months: 12,
            turnover_base_cpr: T::from_f64(0.04),
            max_refi_cpr: T::from_f64(0.45),
            refi_slope: T::from_f64(80.0),
            refi_threshold_spread: T::from_f64(0.005),
            burnout_exponent: T::from_f64(1.0),
            rate_bump_bps: T::from_f64(1.0),
        }
    }
    #[test]
    fn suite36_mbs_invariants_and_ad() {
        let s = mk(0.055);
        let r = analyze_davidson_levin_mbs_io_po_strips(&s);
        assert!(r.strip_replication_error.abs() < 1e-11);
        assert!(r.io_effective_duration < 0.);
        assert!(
            r.po_effective_duration > r.pass_through_effective_duration
                && r.pass_through_effective_duration > 0.
        );
        let h = 1e-5;
        let fd = (analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 + h)).io_strip_price
            - analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 - h)).io_strip_price)
            / (2.0 * h);
        let ad = analyze_davidson_levin_mbs_io_po_strips(&mk(Dual::<1>::variable(0.055, 0)))
            .io_strip_price;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        assert!((r.io_strip_price + r.po_strip_price - r.pass_through_price).abs() < 1e-10);
        let fd_po = (analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 + h)).po_strip_price
            - analyze_davidson_levin_mbs_io_po_strips(&mk(0.055 - h)).po_strip_price)
            / (2.0 * h);
        let ad_po = analyze_davidson_levin_mbs_io_po_strips(&mk(Dual::<1>::variable(0.055, 0)))
            .po_strip_price;
        assert!((ad_po.d[0] - fd_po).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(p: T) -> TuckmanBurghardtTreasuryWildcardBasisSpec<T> {
        TuckmanBurghardtTreasuryWildcardBasisSpec {
            futures_settlement_price: p,
            delivery_horizon_years: T::from_f64(0.25),
            general_collateral_repo_rate: T::from_f64(0.03),
            repo_specialness_spread: T::from_f64(0.002),
            bond1_clean_price: T::from_f64(95.0),
            bond1_conversion_factor: T::from_f64(0.85),
            bond1_modified_duration: T::from_f64(6.0),
            bond1_yield_beta: T::one(),
            bond2_clean_price: T::from_f64(101.0),
            bond2_conversion_factor: T::from_f64(0.9),
            bond2_modified_duration: T::from_f64(7.0),
            bond2_yield_beta: T::from_f64(1.1),
            afternoon_wildcard_vol_annual: T::from_f64(0.1),
            eom_delivery_window_days: 5,
        }
    }
    #[test]
    fn wildcard_invariants_and_dual_fd() {
        let r = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0));
        assert!(
            r.quality_switch_option_value > 0.0
                && r.afternoon_wildcard_option_value > 0.0
                && r.eom_timing_carry_option_value > 0.0
        );
        assert!(r.special_repo_carry_pickup > 0.0);
        let h = 1e-5;
        let fd = (evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0 + h))
            .theoretical_net_basis_ctd
            - evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(100.0 - h))
                .theoretical_net_basis_ctd)
            / (2.0 * h);
        let ad = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&spec(
            Dual::<1>::variable(100.0, 0),
        ))
        .theoretical_net_basis_ctd;
        assert!(ad.d[0].abs() > 1e-4 && (ad.d[0] - fd).abs() < 1e-5);
        let mut up = spec(100.0);
        let mut dn = spec(100.0);
        up.bond1_clean_price += h;
        dn.bond1_clean_price -= h;
        let fd_q = (evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&up)
            .quality_switch_option_value
            - evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&dn)
                .quality_switch_option_value)
            / (2.0 * h);
        let mut sd = spec(Dual::<1>::from_f64(100.0));
        sd.bond1_clean_price = Dual::<1>::variable(95.0, 0);
        let ad_q = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(&sd)
            .quality_switch_option_value;
        println!(
            "q fd={} ad={} base={}",
            fd_q, ad_q.d[0], r.quality_switch_option_value
        );
        assert!(ad_q.d[0].abs() > 1e-4 && (ad_q.d[0] - fd_q).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn veronesi_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> VeronesiFabozziConvexityPrepaymentSpec<T> {
            VeronesiFabozziConvexityPrepaymentSpec {
                forward_rate: x,
                short_rate_vol: T::from_f64(0.2),
                mean_reversion_kappa: T::from_f64(0.1),
                fixing_time_t1: T::one(),
                maturity_time_t2: T::from_f64(2.0),
                wac_coupon: T::from_f64(0.05),
                current_mortgage_rate: T::from_f64(0.04),
                min_cpr_turnover: T::from_f64(0.02),
                max_cpr_refi: T::from_f64(0.3),
                refi_steepness_gamma: T::from_f64(8.0),
                refi_incentive_threshold: T::zero(),
                pool_age_months: T::from_f64(24.0),
                psa_ramp_months: T::from_f64(30.0),
            }
        }
        let r = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03));
        assert!(r.futures_forward_convexity_bias_bps > 0.0);
        let h = 1e-5;
        let fd = (evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03 + h))
            .implied_futures_rate
            - evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(0.03 - h))
                .implied_futures_rate)
            / (2.0 * h);
        let ad = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&mk(
            Dual::<1>::variable(0.03, 0),
        ))
        .implied_futures_rate;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        let mut zero = mk(0.03);
        zero.short_rate_vol = 0.0;
        let rz = evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(&zero);
        assert!(rz.futures_forward_convexity_bias_bps.abs() < 1e-12);
        assert!(
            (1.0 - (1.0 - rz.single_monthly_mortality_smm).powi(12) - rz.scurve_cpr).abs() < 1e-12
        );
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn specified_pool_and_tba_invariants() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let c = FlatForwardCurve::new(d, 0.03);
        let s = TbaDollarRollSpec {
            front_clean_price: 99.0,
            back_clean_price: 98.5,
            wac: 0.04,
            pass_through_rate: 0.035,
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0 / 12.0,
            assumed_cpr: 0.06,
            repo_rate: 0.02,
        };
        let r = analyze_tba_dollar_roll(&s);
        let mut s2 = s;
        s2.back_clean_price = 99.0 - r.breakeven_drop;
        let r2 = analyze_tba_dollar_roll(&s2);
        assert!(r2.net_roll_advantage.abs() < 1e-10);
        assert!((r2.implied_repo_rate - s.repo_rate).abs() < 1e-10);
        let h = 1e-5;
        let mut s_up = s;
        let mut s_dn = s;
        s_up.front_clean_price += h;
        s_dn.front_clean_price -= h;
        let fd = (analyze_tba_dollar_roll(&s_up).implied_repo_rate
            - analyze_tba_dollar_roll(&s_dn).implied_repo_rate)
            / (2.0 * h);
        let sd = TbaDollarRollSpec::<Dual<1>> {
            front_clean_price: Dual::variable(99.0, 0),
            back_clean_price: Dual::from_value(98.5),
            wac: Dual::from_value(0.04),
            pass_through_rate: Dual::from_value(0.035),
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0 / 12.0,
            assumed_cpr: Dual::from_value(0.06),
            repo_rate: Dual::from_value(0.02),
        };
        let ad = analyze_tba_dollar_roll(&sd).implied_repo_rate;
        assert!((ad.d[0] - fd).abs() < 1e-6);
        let m = SpecifiedPoolMbsSpec {
            original_balance: 100.0,
            wac: 0.04,
            pass_through_rate: 0.035,
            term_months: 12,
            seasoning_months: 30,
            cpr_min: 0.06,
            cpr_max: 0.06,
            refi_slope: 0.0,
            refi_inflection: 0.0,
            primary_secondary_spread: 0.0,
            cdr: 0.01,
            loss_severity: 0.4,
        };
        let val = price_specified_pool_mbs(&m, &c, 0.0);
        assert!(val.pv > 90.0 && val.wal > 0.4 && val.wal <= 1.0);
    }
}

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn treasury_ctd_and_cmo_waterfall_conservation() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let c = FlatForwardCurve::new(d, 0.035);
        let basket = TreasuryFuturesBasketSpec {
            futures_price: 98.5,
            delivery_time: 0.25,
            repo_rate: 0.03,
            notional_standard_yield: 0.06,
            deliverables: vec![
                TreasuryFutureDeliverable {
                    clean_price: 99.2,
                    coupon_rate: 0.06,
                    remaining_semiannual_periods: 16,
                    accrued_interest_spot: 0.5,
                    accrued_interest_delivery: 1.0,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 6.5,
                },
                TreasuryFutureDeliverable {
                    clean_price: 89.0,
                    coupon_rate: 0.045,
                    remaining_semiannual_periods: 18,
                    accrued_interest_spot: 0.4,
                    accrued_interest_delivery: 0.8,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 7.2,
                },
            ],
        };
        let ctd = analyze_treasury_futures_ctd(&basket);
        assert!((ctd.bond_metrics[0].conversion_factor - 1.0).abs() < 1e-12);
        let dirty0 =
            basket.deliverables[0].clean_price + basket.deliverables[0].accrued_interest_spot;
        let bnoc0 = dirty0
            * basket.delivery_time
            * (basket.repo_rate - ctd.bond_metrics[0].implied_repo_rate);
        assert!((ctd.bond_metrics[0].net_basis - bnoc0).abs() < 1e-12);
        assert!(ctd.switch_option_value > 0.0);
        let cmo = CmoWaterfallSpec {
            original_balance: 100.0,
            wac: 0.055,
            pass_through_rate: 0.05,
            term_months: 60,
            psa_speed: 150.0,
            pac_collar_psa: Some((100.0, 300.0)),
            tranches: vec![
                CmoTrancheSpec {
                    initial_balance: 60.0,
                    coupon_rate: 0.045,
                    is_pac: true,
                },
                CmoTrancheSpec {
                    initial_balance: 40.0,
                    coupon_rate: 0.045,
                    is_pac: false,
                },
            ],
        };
        let w1 = price_cmo_waterfall(&cmo, &c, 0.0);
        let mut cmo2 = cmo.clone();
        cmo2.psa_speed = 250.0;
        let w2 = price_cmo_waterfall(&cmo2, &c, 0.0);
        assert!((w1.total_structure_pv - w1.pool_pv).abs() < 1e-10);
        assert!((w1.tranches[0].wal - w2.tranches[0].wal).abs() < 1e-10);
        let h = 1e-5;
        let mut b_up = basket.clone();
        let mut b_dn = basket.clone();
        b_up.futures_price += h;
        b_dn.futures_price -= h;
        let fd = (analyze_treasury_futures_ctd(&b_up).ctd_implied_repo_rate
            - analyze_treasury_futures_ctd(&b_dn).ctd_implied_repo_rate)
            / (2.0 * h);
        type D = Dual<1>;
        let bd = TreasuryFuturesBasketSpec {
            futures_price: D::variable(98.5, 0),
            delivery_time: 0.25,
            repo_rate: D::from_value(0.03),
            notional_standard_yield: 0.06,
            deliverables: basket
                .deliverables
                .iter()
                .map(|x| TreasuryFutureDeliverable {
                    clean_price: D::from_value(x.clean_price),
                    coupon_rate: D::from_value(x.coupon_rate),
                    remaining_semiannual_periods: x.remaining_semiannual_periods,
                    accrued_interest_spot: D::from_value(x.accrued_interest_spot),
                    accrued_interest_delivery: D::from_value(x.accrued_interest_delivery),
                    interim_coupon: D::from_value(x.interim_coupon),
                    yield_vol: D::from_value(x.yield_vol),
                    modified_duration: D::from_value(x.modified_duration),
                })
                .collect(),
        };
        let ad = analyze_treasury_futures_ctd(&bd).ctd_implied_repo_rate;
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod gabaix_krishnamurthy_vigneron_mbs_oas_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_krishnamurthy_vigneron_mbs_oas_invariants_and_ad_parity() {
        let base = GabaixKrishnamurthyVigneronMbsOasSpec {
            mortgage_coupon_wac: 0.055_f64,
            current_refi_rate_r: 0.050_f64,
            prepayment_s_curve_slope_beta: 25.0_f64,
            rate_volatility_sigma_r: 0.012_f64,
            aggregate_mbs_outstanding_share_w: 0.65_f64,
            intermediary_risk_aversion_gamma: 18.0_f64,
            pass_through_duration_d0: 5.4_f64,
            liquidity_hedging_cost_lambda: 3.5_f64,
        };
        let r0 = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(&base);
        assert!(r0.mbs_negative_rate_convexity < 0.0);
        assert!(r0.equilibrium_mbs_total_oas_bps > r0.intermediary_capital_oas_bps);

        let x0 = [
            base.mortgage_coupon_wac,
            base.current_refi_rate_r,
            base.prepayment_s_curve_slope_beta,
            base.rate_volatility_sigma_r,
            base.aggregate_mbs_outstanding_share_w,
            base.intermediary_risk_aversion_gamma,
            base.pass_through_duration_d0,
            base.liquidity_hedging_cost_lambda,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
            &GabaixKrishnamurthyVigneronMbsOasSpec {
                mortgage_coupon_wac: xd[0],
                current_refi_rate_r: xd[1],
                prepayment_s_curve_slope_beta: xd[2],
                rate_volatility_sigma_r: xd[3],
                aggregate_mbs_outstanding_share_w: xd[4],
                intermediary_risk_aversion_gamma: xd[5],
                pass_through_duration_d0: xd[6],
                liquidity_hedging_cost_lambda: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
                &GabaixKrishnamurthyVigneronMbsOasSpec {
                    mortgage_coupon_wac: xp[0],
                    current_refi_rate_r: xp[1],
                    prepayment_s_curve_slope_beta: xp[2],
                    rate_volatility_sigma_r: xp[3],
                    aggregate_mbs_outstanding_share_w: xp[4],
                    intermediary_risk_aversion_gamma: xp[5],
                    pass_through_duration_d0: xp[6],
                    liquidity_hedging_cost_lambda: xp[7],
                },
            );
            let rm = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
                &GabaixKrishnamurthyVigneronMbsOasSpec {
                    mortgage_coupon_wac: xm[0],
                    current_refi_rate_r: xm[1],
                    prepayment_s_curve_slope_beta: xm[2],
                    rate_volatility_sigma_r: xm[3],
                    aggregate_mbs_outstanding_share_w: xm[4],
                    intermediary_risk_aversion_gamma: xm[5],
                    pass_through_duration_d0: xm[6],
                    liquidity_hedging_cost_lambda: xm[7],
                },
            );
            let fd =
                (rp.equilibrium_mbs_total_oas_bps - rm.equilibrium_mbs_total_oas_bps) / (2.0 * h);
            assert!(rad.equilibrium_mbs_total_oas_bps.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_mbs_total_oas_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod fleckenstein_longstaff_lustig_tips_puzzle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fleckenstein_longstaff_lustig_tips_puzzle_invariants_and_ad_parity() {
        let base = FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
            nominal_treasury_yield_y_nom: 0.042_f64,
            tips_real_yield_y_tips: 0.021_f64,
            zero_coupon_inflation_swap_rate_s_cpi: 0.024_f64,
            tips_deflation_floor_strike_k_floor: 0.0_f64,
            cpi_inflation_volatility_sigma_pi: 0.015_f64,
            repo_specialness_differential_delta_repo: 0.0012_f64,
            dealer_balance_sheet_leverage_cost_eta: 0.35_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(&base);
        // TIPS real yield (2.1%) > synthetic real yield (4.2% - 2.4% = 1.8%), positive TIPS-Treasury puzzle
        assert!(r0.raw_tips_treasury_mispricing_bps > 0.0);
        assert!(r0.embedded_deflation_floor_yield_value > 0.0);
        assert!(r0.tips_treasury_arbitrage_wedge_per_100 > 0.0);

        let x0 = [
            base.nominal_treasury_yield_y_nom,
            base.tips_real_yield_y_tips,
            base.zero_coupon_inflation_swap_rate_s_cpi,
            base.tips_deflation_floor_strike_k_floor,
            base.cpi_inflation_volatility_sigma_pi,
            base.repo_specialness_differential_delta_repo,
            base.dealer_balance_sheet_leverage_cost_eta,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
            &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                nominal_treasury_yield_y_nom: xd[0],
                tips_real_yield_y_tips: xd[1],
                zero_coupon_inflation_swap_rate_s_cpi: xd[2],
                tips_deflation_floor_strike_k_floor: xd[3],
                cpi_inflation_volatility_sigma_pi: xd[4],
                repo_specialness_differential_delta_repo: xd[5],
                dealer_balance_sheet_leverage_cost_eta: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
                &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                    nominal_treasury_yield_y_nom: xp[0],
                    tips_real_yield_y_tips: xp[1],
                    zero_coupon_inflation_swap_rate_s_cpi: xp[2],
                    tips_deflation_floor_strike_k_floor: xp[3],
                    cpi_inflation_volatility_sigma_pi: xp[4],
                    repo_specialness_differential_delta_repo: xp[5],
                    dealer_balance_sheet_leverage_cost_eta: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
                &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                    nominal_treasury_yield_y_nom: xm[0],
                    tips_real_yield_y_tips: xm[1],
                    zero_coupon_inflation_swap_rate_s_cpi: xm[2],
                    tips_deflation_floor_strike_k_floor: xm[3],
                    cpi_inflation_volatility_sigma_pi: xm[4],
                    repo_specialness_differential_delta_repo: xm[5],
                    dealer_balance_sheet_leverage_cost_eta: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd = (rp.tips_treasury_arbitrage_wedge_per_100
                - rm.tips_treasury_arbitrage_wedge_per_100)
                / (2.0 * h);
            assert!(rad.tips_treasury_arbitrage_wedge_per_100.d[i].abs() > 1e-9);
            assert!((rad.tips_treasury_arbitrage_wedge_per_100.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod boyarchenko_fuster_lucca_mortgage_oas_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boyarchenko_fuster_lucca_mortgage_oas_invariants_and_ad_parity() {
        let base = BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
            coupon_moneyness_m: 0.0085_f64,
            interest_rate_volatility_sigma_r: 0.0095_f64,
            prepayment_incentive_slope_gamma: 35.0_f64,
            prepayment_risk_smile_factor_xi: 0.85_f64,
            dealer_balance_sheet_cost_s_cap: 0.0022_f64,
            originator_pipeline_markup_s_orig: 0.0065_f64,
            effective_mbs_duration_d: 4.8_f64,
        };
        let r0 = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(&base);
        let atm = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
            &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                coupon_moneyness_m: 0.0,
                ..base
            },
        );
        // OAS smile: ITM/OTM coupons have strictly higher OAS than par (m = 0)
        assert!(r0.option_adjusted_spread_oas_bps > atm.option_adjusted_spread_oas_bps);
        assert!(r0.secondary_tba_yield_spread_bps > r0.option_adjusted_spread_oas_bps);
        assert!(r0.primary_secondary_mortgage_spread_bps > 0.0);

        let x0 = [
            base.coupon_moneyness_m,
            base.interest_rate_volatility_sigma_r,
            base.prepayment_incentive_slope_gamma,
            base.prepayment_risk_smile_factor_xi,
            base.dealer_balance_sheet_cost_s_cap,
            base.originator_pipeline_markup_s_orig,
            base.effective_mbs_duration_d,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
            &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                coupon_moneyness_m: xd[0],
                interest_rate_volatility_sigma_r: xd[1],
                prepayment_incentive_slope_gamma: xd[2],
                prepayment_risk_smile_factor_xi: xd[3],
                dealer_balance_sheet_cost_s_cap: xd[4],
                originator_pipeline_markup_s_orig: xd[5],
                effective_mbs_duration_d: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
                &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                    coupon_moneyness_m: xp[0],
                    interest_rate_volatility_sigma_r: xp[1],
                    prepayment_incentive_slope_gamma: xp[2],
                    prepayment_risk_smile_factor_xi: xp[3],
                    dealer_balance_sheet_cost_s_cap: xp[4],
                    originator_pipeline_markup_s_orig: xp[5],
                    effective_mbs_duration_d: xp[6],
                },
            );
            let rm = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
                &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                    coupon_moneyness_m: xm[0],
                    interest_rate_volatility_sigma_r: xm[1],
                    prepayment_incentive_slope_gamma: xm[2],
                    prepayment_risk_smile_factor_xi: xm[3],
                    dealer_balance_sheet_cost_s_cap: xm[4],
                    originator_pipeline_markup_s_orig: xm[5],
                    effective_mbs_duration_d: xm[6],
                },
            );
            let gp = rp.secondary_tba_yield_spread_bps + rp.primary_secondary_mortgage_spread_bps;
            let gm = rm.secondary_tba_yield_spread_bps + rm.primary_secondary_mortgage_spread_bps;
            let gad =
                rad.secondary_tba_yield_spread_bps + rad.primary_secondary_mortgage_spread_bps;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod damico_fan_kitsul_tips_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn damico_fan_kitsul_tips_invariants_and_ad_parity() {
        let base = DamicoFanKitsulTipsLiquidityPremiumSpec {
            nominal_treasury_yield_y_nom: 0.0425_f64,
            tips_real_yield_y_tips: 0.0210_f64,
            tips_repo_bid_ask_wedge_s_repo: 0.0022_f64,
            flight_to_safety_stress_v_fts: 0.24_f64,
            inflation_volatility_sigma_pi: 0.0065_f64,
            inflation_risk_premium_loading_beta: 0.55_f64,
            liquidity_decay_kappa_l: 0.25_f64,
            maturity_years_tau: 10.0_f64,
        };
        let r0 = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(&base);
        assert!(r0.tips_liquidity_premium_bps > 0.0);
        assert!(r0.inflation_risk_premium_bps > 0.0);
        assert!(
            (r0.raw_breakeven_inflation_bps
                - (r0.true_expected_inflation_bps + r0.inflation_risk_premium_bps
                    - r0.tips_liquidity_premium_bps))
                .abs()
                < 1e-10
        );

        let x0 = [
            base.nominal_treasury_yield_y_nom,
            base.tips_real_yield_y_tips,
            base.tips_repo_bid_ask_wedge_s_repo,
            base.flight_to_safety_stress_v_fts,
            base.inflation_volatility_sigma_pi,
            base.inflation_risk_premium_loading_beta,
            base.liquidity_decay_kappa_l,
            base.maturity_years_tau,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
            &DamicoFanKitsulTipsLiquidityPremiumSpec {
                nominal_treasury_yield_y_nom: xd[0],
                tips_real_yield_y_tips: xd[1],
                tips_repo_bid_ask_wedge_s_repo: xd[2],
                flight_to_safety_stress_v_fts: xd[3],
                inflation_volatility_sigma_pi: xd[4],
                inflation_risk_premium_loading_beta: xd[5],
                liquidity_decay_kappa_l: xd[6],
                maturity_years_tau: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
                &DamicoFanKitsulTipsLiquidityPremiumSpec {
                    nominal_treasury_yield_y_nom: xp[0],
                    tips_real_yield_y_tips: xp[1],
                    tips_repo_bid_ask_wedge_s_repo: xp[2],
                    flight_to_safety_stress_v_fts: xp[3],
                    inflation_volatility_sigma_pi: xp[4],
                    inflation_risk_premium_loading_beta: xp[5],
                    liquidity_decay_kappa_l: xp[6],
                    maturity_years_tau: xp[7],
                },
            );
            let rm = evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
                &DamicoFanKitsulTipsLiquidityPremiumSpec {
                    nominal_treasury_yield_y_nom: xm[0],
                    tips_real_yield_y_tips: xm[1],
                    tips_repo_bid_ask_wedge_s_repo: xm[2],
                    flight_to_safety_stress_v_fts: xm[3],
                    inflation_volatility_sigma_pi: xm[4],
                    inflation_risk_premium_loading_beta: xm[5],
                    liquidity_decay_kappa_l: xm[6],
                    maturity_years_tau: xm[7],
                },
            );
            let fd = (rp.true_expected_inflation_bps - rm.true_expected_inflation_bps) / (2.0 * h);
            assert!(rad.true_expected_inflation_bps.d[i].abs() > 1e-9);
            assert!((rad.true_expected_inflation_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod krishnamurthy_vissing_jorgensen_convenience_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kvj_treasury_convenience_invariants_and_ad_parity() {
        let base = KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
            treasury_debt_to_gdp_ratio_d: 0.65_f64,
            convenience_asymptote_bps_b: 165.0_f64,
            debt_supply_saturation_slope_eta: 1.45_f64,
            liquidity_share_of_convenience_omega: 0.62_f64,
            volatility_demand_shifter_v: 0.22_f64,
            cyclical_default_spread_bps: 115.0_f64,
        };
        let r0 = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(&base);
        assert!(r0.total_treasury_convenience_yield_bps > 40.0);
        assert!(r0.liquidity_convenience_yield_bps > r0.safety_convenience_yield_bps);
        assert!(r0.predicted_baa_treasury_spread_bps > r0.total_treasury_convenience_yield_bps);

        let x0 = [
            base.treasury_debt_to_gdp_ratio_d,
            base.convenience_asymptote_bps_b,
            base.debt_supply_saturation_slope_eta,
            base.liquidity_share_of_convenience_omega,
            base.volatility_demand_shifter_v,
            base.cyclical_default_spread_bps,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
            &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                treasury_debt_to_gdp_ratio_d: xd[0],
                convenience_asymptote_bps_b: xd[1],
                debt_supply_saturation_slope_eta: xd[2],
                liquidity_share_of_convenience_omega: xd[3],
                volatility_demand_shifter_v: xd[4],
                cyclical_default_spread_bps: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: xp[0],
                    convenience_asymptote_bps_b: xp[1],
                    debt_supply_saturation_slope_eta: xp[2],
                    liquidity_share_of_convenience_omega: xp[3],
                    volatility_demand_shifter_v: xp[4],
                    cyclical_default_spread_bps: xp[5],
                },
            );
            let rm = evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: xm[0],
                    convenience_asymptote_bps_b: xm[1],
                    debt_supply_saturation_slope_eta: xm[2],
                    liquidity_share_of_convenience_omega: xm[3],
                    volatility_demand_shifter_v: xm[4],
                    cyclical_default_spread_bps: xm[5],
                },
            );
            let fd = (rp.predicted_baa_treasury_spread_bps - rm.predicted_baa_treasury_spread_bps)
                / (2.0 * h);
            assert!(rad.predicted_baa_treasury_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.predicted_baa_treasury_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod gurkaynak_sack_wright_tips_breakeven_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gsw_tips_breakeven_invariants_and_ad_parity() {
        let base = GurkaynakSackWrightTipsBreakevenSpec {
            nominal_svensson_yield: 0.0425_f64,
            tips_real_svensson_yield: 0.0195_f64,
            tips_bid_ask_illiquidity_wedge_bps: 28.0_f64,
            nominal_on_the_run_repo_specialness_bps: 18.0_f64,
            inflation_volatility_sigma_pi: 0.014_f64,
            horizon_years_n: 10.0_f64,
        };
        let r0 = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(&base);
        assert!((r0.raw_breakeven_inflation_bps - 230.0).abs() < 1e-6);
        assert!(r0.tips_illiquidity_discount_bps > 20.0);
        assert!(r0.inflation_risk_premium_bps > 15.0);
        assert!(r0.liquidity_adjusted_expected_inflation_bps > 200.0);

        let x0 = [
            base.nominal_svensson_yield,
            base.tips_real_svensson_yield,
            base.tips_bid_ask_illiquidity_wedge_bps,
            base.nominal_on_the_run_repo_specialness_bps,
            base.inflation_volatility_sigma_pi,
            base.horizon_years_n,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
            &GurkaynakSackWrightTipsBreakevenSpec {
                nominal_svensson_yield: xd[0],
                tips_real_svensson_yield: xd[1],
                tips_bid_ask_illiquidity_wedge_bps: xd[2],
                nominal_on_the_run_repo_specialness_bps: xd[3],
                inflation_volatility_sigma_pi: xd[4],
                horizon_years_n: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: xp[0],
                    tips_real_svensson_yield: xp[1],
                    tips_bid_ask_illiquidity_wedge_bps: xp[2],
                    nominal_on_the_run_repo_specialness_bps: xp[3],
                    inflation_volatility_sigma_pi: xp[4],
                    horizon_years_n: xp[5],
                },
            );
            let rm = evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: xm[0],
                    tips_real_svensson_yield: xm[1],
                    tips_bid_ask_illiquidity_wedge_bps: xm[2],
                    nominal_on_the_run_repo_specialness_bps: xm[3],
                    inflation_volatility_sigma_pi: xm[4],
                    horizon_years_n: xm[5],
                },
            );
            let fd = (rp.liquidity_adjusted_expected_inflation_bps
                - rm.liquidity_adjusted_expected_inflation_bps)
                / (2.0 * h);
            assert!(rad.liquidity_adjusted_expected_inflation_bps.d[i].abs() > 1e-9);
            assert!((rad.liquidity_adjusted_expected_inflation_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod chernov_dunn_longstaff_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chernov_dunn_longstaff_mbs_invariants_and_ad_parity() {
        let base = ChernovDunnLongstaffMacroPrepaymentMbsConfig {
            mortgage_coupon_rate: 0.060,
            refinancing_mortgage_rate: 0.048,
            macro_housing_turnover_factor: 1.15,
            prepayment_risk_premium_lambda: 0.32,
            maturity_years: 12.0,
        };
        let r0 = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(&base);
        assert!(r0.risk_neutral_cpr_rate > r0.physical_cpr_rate);
        assert!(r0.prepayment_risk_premium_cpr_wedge > 0.0);
        assert!(r0.macro_kernel_mbs_price > 100.0);

        let inputs = [
            base.mortgage_coupon_rate,
            base.refinancing_mortgage_rate,
            base.macro_housing_turnover_factor,
            base.prepayment_risk_premium_lambda,
            base.maturity_years,
        ];
        let rad = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
            &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                mortgage_coupon_rate: Dual::<5>::variable(inputs[0], 0),
                refinancing_mortgage_rate: Dual::<5>::variable(inputs[1], 1),
                macro_housing_turnover_factor: Dual::<5>::variable(inputs[2], 2),
                prepayment_risk_premium_lambda: Dual::<5>::variable(inputs[3], 3),
                maturity_years: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.macro_kernel_mbs_price
            + Dual::<5>::from_f64(100.0) * rad.prepayment_risk_premium_cpr_wedge;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
                &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                    mortgage_coupon_rate: p[0],
                    refinancing_mortgage_rate: p[1],
                    macro_housing_turnover_factor: p[2],
                    prepayment_risk_premium_lambda: p[3],
                    maturity_years: p[4],
                },
            );
            let rm = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
                &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                    mortgage_coupon_rate: m[0],
                    refinancing_mortgage_rate: m[1],
                    macro_housing_turnover_factor: m[2],
                    prepayment_risk_premium_lambda: m[3],
                    maturity_years: m[4],
                },
            );
            let obj_p = rp.macro_kernel_mbs_price + 100.0 * rp.prepayment_risk_premium_cpr_wedge;
            let obj_m = rm.macro_kernel_mbs_price + 100.0 * rm.prepayment_risk_premium_cpr_wedge;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kang_pflueger_corporate_inflation_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kang_pflueger_invariants_and_ad_parity() {
        let cfg = KangPfluegerCorporateInflationRiskConfig::default();
        let rep = evaluate_kang_pflueger_corporate_bond_inflation_risk(&cfg);
        assert!(rep.debt_deflation_volatility_spread_bps > 0.0);
        assert!(rep.stagflation_cyclicality_spread_bps > 0.0);
        assert!(rep.equilibrium_nominal_credit_spread_bps > cfg.baseline_real_credit_spread_bps);
        assert!(rep.nominal_to_real_default_amplification > 1.15);
        assert!(rep.leverage_tier_credit_spreads_bps[3] > rep.leverage_tier_credit_spreads_bps[0]);

        let inputs = [
            cfg.baseline_real_credit_spread_bps,
            cfg.inflation_volatility,
            cfg.stock_inflation_correlation,
            cfg.firm_leverage_ratio,
            cfg.real_asset_volatility,
        ];
        let dual_cfg = KangPfluegerCorporateInflationRiskConfig {
            baseline_real_credit_spread_bps: Dual::<5>::variable(inputs[0], 0),
            inflation_volatility: Dual::<5>::variable(inputs[1], 1),
            stock_inflation_correlation: Dual::<5>::variable(inputs[2], 2),
            firm_leverage_ratio: Dual::<5>::variable(inputs[3], 3),
            real_asset_volatility: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_kang_pflueger_corporate_bond_inflation_risk(&dual_cfg);
        let ad_obj = ad_rep.equilibrium_nominal_credit_spread_bps
            + ad_rep.total_inflation_credit_wedge_bps
            + ad_rep.nominal_to_real_default_amplification;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_kang_pflueger_corporate_bond_inflation_risk(
                &KangPfluegerCorporateInflationRiskConfig {
                    baseline_real_credit_spread_bps: p[0],
                    inflation_volatility: p[1],
                    stock_inflation_correlation: p[2],
                    firm_leverage_ratio: p[3],
                    real_asset_volatility: p[4],
                },
            );
            let rm = evaluate_kang_pflueger_corporate_bond_inflation_risk(
                &KangPfluegerCorporateInflationRiskConfig {
                    baseline_real_credit_spread_bps: m[0],
                    inflation_volatility: m[1],
                    stock_inflation_correlation: m[2],
                    firm_leverage_ratio: m[3],
                    real_asset_volatility: m[4],
                },
            );
            let fp = rp.equilibrium_nominal_credit_spread_bps
                + rp.total_inflation_credit_wedge_bps
                + rp.nominal_to_real_default_amplification;
            let fm = rm.equilibrium_nominal_credit_spread_bps
                + rm.total_inflation_credit_wedge_bps
                + rm.nominal_to_real_default_amplification;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod kitsul_wright_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kitsul_wright_invariants_and_ad_parity() {
        let cfg = KitsulWrightInflationOptionDensityConfig {
            mean_inflation_expectation: 0.019,
            atm_inflation_volatility: 0.014,
            deflation_wing_skew: 0.35,
            tail_kurtosis_parameter: 0.28,
            deflation_state_price_aversion: 0.65,
        };
        let rep = evaluate_kitsul_wright_inflation_caps_floors_density(&cfg);
        assert!(rep.risk_neutral_deflation_prob > rep.physical_deflation_prob);
        assert!(rep.physical_deflation_prob > 0.02);
        assert!(rep.risk_neutral_high_inflation_prob > 0.02);
        assert!(rep.deflation_radon_nikodym_wedge > 1.2);
        assert!(rep.strike_tail_probability_curve[3] > rep.strike_tail_probability_curve[2]);
        assert!(rep.strike_tail_probability_curve[2] > rep.strike_tail_probability_curve[1]);
        assert!(rep.strike_tail_probability_curve[1] > rep.strike_tail_probability_curve[0]);

        let base = [
            cfg.mean_inflation_expectation,
            cfg.atm_inflation_volatility,
            cfg.deflation_wing_skew,
            cfg.tail_kurtosis_parameter,
            cfg.deflation_state_price_aversion,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_kitsul_wright_inflation_caps_floors_density(
            &KitsulWrightInflationOptionDensityConfig {
                mean_inflation_expectation: dual_in[0],
                atm_inflation_volatility: dual_in[1],
                deflation_wing_skew: dual_in[2],
                tail_kurtosis_parameter: dual_in[3],
                deflation_state_price_aversion: dual_in[4],
            },
        );
        let ad_obj = d_rep.risk_neutral_deflation_prob * Dual::from_f64(4.0)
            + d_rep.physical_deflation_prob * Dual::from_f64(3.0)
            + d_rep.risk_neutral_high_inflation_prob * Dual::from_f64(5.0)
            + d_rep.deflation_radon_nikodym_wedge * Dual::from_f64(1.5);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_kitsul_wright_inflation_caps_floors_density(
                &KitsulWrightInflationOptionDensityConfig {
                    mean_inflation_expectation: p[0],
                    atm_inflation_volatility: p[1],
                    deflation_wing_skew: p[2],
                    tail_kurtosis_parameter: p[3],
                    deflation_state_price_aversion: p[4],
                },
            );
            let rm = evaluate_kitsul_wright_inflation_caps_floors_density(
                &KitsulWrightInflationOptionDensityConfig {
                    mean_inflation_expectation: m[0],
                    atm_inflation_volatility: m[1],
                    deflation_wing_skew: m[2],
                    tail_kurtosis_parameter: m[3],
                    deflation_state_price_aversion: m[4],
                },
            );
            let fp = rp.risk_neutral_deflation_prob * 4.0
                + rp.physical_deflation_prob * 3.0
                + rp.risk_neutral_high_inflation_prob * 5.0
                + rp.deflation_radon_nikodym_wedge * 1.5;
            let fm = rm.risk_neutral_deflation_prob * 4.0
                + rm.physical_deflation_prob * 3.0
                + rm.risk_neutral_high_inflation_prob * 5.0
                + rm.deflation_radon_nikodym_wedge * 1.5;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod schwartz_torous_proportional_hazards_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schwartz_torous_proportional_hazards_mbs_invariants_and_ad() {
        let base = [3.5_f64, 0.012, -0.15, 2.2, 0.28];
        let cfg = SchwartzTorousProportionalHazardsMbsConfig {
            pool_age_years: base[0],
            refinancing_incentive_spread: base[1],
            burnout_log_balance_ratio: base[2],
            log_logistic_shape_p: base[3],
            log_logistic_scale_gamma: base[4],
        };
        let r0 = evaluate_schwartz_torous_proportional_hazards_mbs(&cfg);
        assert!(r0.baseline_seasoning_hazard > 0.0);
        assert!(r0.annualized_cpr > 0.0 && r0.annualized_cpr < 1.0);
        assert!(r0.mbs_passthrough_price > 90.0);

        let higher_refi = evaluate_schwartz_torous_proportional_hazards_mbs(
            &SchwartzTorousProportionalHazardsMbsConfig {
                refinancing_incentive_spread: 0.025,
                ..cfg
            },
        );
        assert!(higher_refi.annualized_cpr > r0.annualized_cpr);

        let dual_cfg = SchwartzTorousProportionalHazardsMbsConfig {
            pool_age_years: Dual::<5>::variable(base[0], 0),
            refinancing_incentive_spread: Dual::<5>::variable(base[1], 1),
            burnout_log_balance_ratio: Dual::<5>::variable(base[2], 2),
            log_logistic_shape_p: Dual::<5>::variable(base[3], 3),
            log_logistic_scale_gamma: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_schwartz_torous_proportional_hazards_mbs(&dual_cfg);
        let y = rd.baseline_seasoning_hazard
            + rd.covariate_prepayment_multiplier
            + rd.annualized_cpr
            + rd.mbs_passthrough_price * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_schwartz_torous_proportional_hazards_mbs(
                &SchwartzTorousProportionalHazardsMbsConfig {
                    pool_age_years: bp[0],
                    refinancing_incentive_spread: bp[1],
                    burnout_log_balance_ratio: bp[2],
                    log_logistic_shape_p: bp[3],
                    log_logistic_scale_gamma: bp[4],
                },
            );
            let rm = evaluate_schwartz_torous_proportional_hazards_mbs(
                &SchwartzTorousProportionalHazardsMbsConfig {
                    pool_age_years: bm[0],
                    refinancing_incentive_spread: bm[1],
                    burnout_log_balance_ratio: bm[2],
                    log_logistic_shape_p: bm[3],
                    log_logistic_scale_gamma: bm[4],
                },
            );
            let fp = rp.baseline_seasoning_hazard
                + rp.covariate_prepayment_multiplier
                + rp.annualized_cpr
                + rp.mbs_passthrough_price * 0.01;
            let fm = rm.baseline_seasoning_hazard
                + rm.covariate_prepayment_multiplier
                + rm.annualized_cpr
                + rm.mbs_passthrough_price * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kau_keenan_muller_epperson_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kau_keenan_muller_epperson_mortgage_invariants_and_ad() {
        let base = [103.5_f64, 0.82, 0.012, 0.14, 0.011];
        let mk = |v: [f64; 5]| KauKeenanMullerEppersonMortgageSpec {
            straight_mortgage_present_value: v[0],
            current_loan_to_value_ratio: v[1],
            refinancing_rate_incentive: v[2],
            house_price_volatility: v[3],
            interest_rate_volatility: v[4],
        };
        let r0 = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(base));
        assert!(r0.prepayment_refinancing_call_value > 0.0);
        assert!(r0.default_ruthless_put_value > 0.0);
        assert!(r0.compound_termination_interaction > 0.0);
        assert!(r0.two_state_mortgage_value < base[0] && r0.two_state_mortgage_value > 80.0);

        // Higher LTV increases default put value and reduces mortgage value
        let mut hi_ltv = base;
        hi_ltv[1] += 0.10;
        let r_ltv = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(hi_ltv));
        assert!(r_ltv.default_ruthless_put_value > r0.default_ruthless_put_value);
        assert!(r_ltv.two_state_mortgage_value < r0.two_state_mortgage_value);

        let d_cfg = KauKeenanMullerEppersonMortgageSpec {
            straight_mortgage_present_value: Dual::<5>::variable(base[0], 0),
            current_loan_to_value_ratio: Dual::<5>::variable(base[1], 1),
            refinancing_rate_incentive: Dual::<5>::variable(base[2], 2),
            house_price_volatility: Dual::<5>::variable(base[3], 3),
            interest_rate_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_kau_keenan_muller_epperson_two_state_mortgage(&d_cfg).two_state_mortgage_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(vp))
                .two_state_mortgage_value;
            let fm = evaluate_kau_keenan_muller_epperson_two_state_mortgage(&mk(vm))
                .two_state_mortgage_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod downing_stanton_wallace_two_factor_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn downing_stanton_wallace_two_factor_mbs_invariants_and_ad() {
        let base = [95.0_f64, 0.84, 0.13, 0.011, -0.22];
        let mk = |v: [f64; 5]| DowningStantonWallaceMbsOasSpec {
            single_factor_interest_rate_oas_bps: v[0],
            borrower_loan_to_value_ratio: v[1],
            house_price_volatility: v[2],
            refinancing_rate_spread: v[3],
            rate_house_price_correlation: v[4],
        };
        let r0 = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(base));
        assert!(r0.omitted_house_price_default_spread_bps > 0.0);
        assert!(r0.collateral_lockout_refi_dampening_bps > 0.0);
        assert!(r0.true_two_factor_mbs_oas_bps < base[0] && r0.true_two_factor_mbs_oas_bps > 0.0);
        assert!(
            r0.house_price_oas_explanatory_share > 0.0
                && r0.house_price_oas_explanatory_share < 1.0
        );

        // Higher house price volatility increases omitted default spread
        let mut hi_h = base;
        hi_h[2] += 0.05;
        let r_hi = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(hi_h));
        assert!(
            r_hi.omitted_house_price_default_spread_bps > r0.omitted_house_price_default_spread_bps
        );

        let d_cfg = DowningStantonWallaceMbsOasSpec {
            single_factor_interest_rate_oas_bps: Dual::<5>::variable(base[0], 0),
            borrower_loan_to_value_ratio: Dual::<5>::variable(base[1], 1),
            house_price_volatility: Dual::<5>::variable(base[2], 2),
            refinancing_rate_spread: Dual::<5>::variable(base[3], 3),
            rate_house_price_correlation: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_downing_stanton_wallace_two_factor_mbs_oas(&d_cfg).true_two_factor_mbs_oas_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(vp))
                .true_two_factor_mbs_oas_bps;
            let fm = evaluate_downing_stanton_wallace_two_factor_mbs_oas(&mk(vm))
                .true_two_factor_mbs_oas_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod duarte_mortgage_convexity_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duarte_mortgage_convexity_vol_invariants_and_ad() {
        let base = [85.0_f64, 1.65, 0.44, 0.52, 0.35];
        let mk = |v: [f64; 5]| DuarteMortgageConvexityVolSpec {
            fundamental_rate_volatility_bps: v[0],
            aggregate_mbs_negative_convexity: v[1],
            active_dealer_hedging_share: v[2],
            dealer_risk_absorption_friction: v[3],
            refinancing_cusp_distance: v[4],
        };
        let r0 = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(base));
        assert!(r0.convexity_hedging_amplification_ratio > 1.0);
        assert!(r0.equilibrium_amplified_rate_vol_bps > base[0]);
        assert!(r0.swaption_convexity_vol_surcharge_bps > 0.0);

        // Higher active MBS delta-hedging share amplifies equilibrium interest-rate volatility
        let mut hi_h = base;
        hi_h[2] += 0.20;
        let r_hi = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(hi_h));
        assert!(r_hi.equilibrium_amplified_rate_vol_bps > r0.equilibrium_amplified_rate_vol_bps);

        let d_cfg = DuarteMortgageConvexityVolSpec {
            fundamental_rate_volatility_bps: Dual::<5>::variable(base[0], 0),
            aggregate_mbs_negative_convexity: Dual::<5>::variable(base[1], 1),
            active_dealer_hedging_share: Dual::<5>::variable(base[2], 2),
            dealer_risk_absorption_friction: Dual::<5>::variable(base[3], 3),
            refinancing_cusp_distance: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_duarte_mortgage_convexity_hedging_volatility(&d_cfg)
            .equilibrium_amplified_rate_vol_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(vp))
                .equilibrium_amplified_rate_vol_bps;
            let fm = evaluate_duarte_mortgage_convexity_hedging_volatility(&mk(vm))
                .equilibrium_amplified_rate_vol_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod boudoukh_whitelaw_richardson_stanton_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boudoukh_whitelaw_richardson_stanton_mbs_invariants_and_ad() {
        let base = [0.012_f64, 0.014, 0.35, 0.011, 104.8];
        let mk = |v: [f64; 5]| BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: v[0],
            yield_curve_slope_factor: v[1],
            historical_burnout_state: v[2],
            interest_rate_level_vol: v[3],
            option_free_mortgage_pv: v[4],
        };
        let r0 = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(base));
        assert!(r0.multifactor_prepayment_cpr > 0.05 && r0.multifactor_prepayment_cpr < 0.60);
        assert!(r0.embedded_prepayment_option_value > 0.0);
        assert!(r0.equilibrium_mbs_passthrough_price < base[4]);
        assert!(r0.effective_mbs_negative_convexity < 0.0);

        // Higher pool burnout lowers conditional prepayment speed and raises MBS price
        let mut hi_b = base;
        hi_b[2] += 0.30;
        let r_hi = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(hi_b));
        assert!(r_hi.multifactor_prepayment_cpr < r0.multifactor_prepayment_cpr);
        assert!(r_hi.equilibrium_mbs_passthrough_price > r0.equilibrium_mbs_passthrough_price);

        let d_cfg = BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: Dual::<5>::variable(base[0], 0),
            yield_curve_slope_factor: Dual::<5>::variable(base[1], 1),
            historical_burnout_state: Dual::<5>::variable(base[2], 2),
            interest_rate_level_vol: Dual::<5>::variable(base[3], 3),
            option_free_mortgage_pv: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&d_cfg)
            .equilibrium_mbs_passthrough_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(vp))
                .equilibrium_mbs_passthrough_price;
            let fm = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(&mk(vm))
                .equilibrium_mbs_passthrough_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod dunn_spatt_mortgage_contracting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dunn_spatt_mortgage_contracting_invariants_and_ad() {
        let mk = |v: [f64; 5]| DunnSpattMortgageContractingSpec {
            frictionless_par_coupon: v[0],
            prepayment_penalty_fraction: v[1],
            borrower_mobility_hazard: v[2],
            due_on_sale_strictness: v[3],
            rate_volatility: v[4],
        };
        let base = [0.068, 0.025, 0.11, 0.85, 0.014];
        let r0 = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(base));
        assert!(r0.optimal_refinancing_threshold_bps > 15.0);
        assert!(r0.equilibrium_contract_coupon < base[0]);

        let mut hi_pen = base;
        hi_pen[1] = 0.045;
        let r_hi = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(hi_pen));
        assert!(r_hi.optimal_refinancing_threshold_bps > r0.optimal_refinancing_threshold_bps);
        assert!(r_hi.equilibrium_contract_coupon < r0.equilibrium_contract_coupon);

        let d_spec = DunnSpattMortgageContractingSpec {
            frictionless_par_coupon: Dual::<5>::variable(base[0], 0),
            prepayment_penalty_fraction: Dual::<5>::variable(base[1], 1),
            borrower_mobility_hazard: Dual::<5>::variable(base[2], 2),
            due_on_sale_strictness: Dual::<5>::variable(base[3], 3),
            rate_volatility: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&d_spec);
        let y = dr.optimal_refinancing_threshold_bps
            + dr.due_on_sale_lender_gain_bps
            + dr.equilibrium_contract_coupon;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(vp));
            let rm = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&mk(vm));
            let fp = rp.optimal_refinancing_threshold_bps
                + rp.due_on_sale_lender_gain_bps
                + rp.equilibrium_contract_coupon;
            let fm = rm.optimal_refinancing_threshold_bps
                + rm.due_on_sale_lender_gain_bps
                + rm.equilibrium_contract_coupon;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod fuster_lo_willen_mortgage_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fuster_lo_willen_mortgage_spread_invariants_and_ad() {
        let base = [485.0, 1.35, 25.0, 5.4, 0.44];
        let mk = |v: [f64; 5]| FusterLoWillenMortgageSpreadSpec {
            secondary_mbs_yield_bps: v[0],
            application_pipeline_utilization: v[1],
            contractual_servicing_fee_bps: v[2],
            expected_msr_duration_years: v[3],
            originator_capacity_elasticity: v[4],
        };
        let m0 = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&mk(base));
        assert!(m0.primary_secondary_spread_bps > 40.0);
        assert!(m0.equilibrium_primary_mortgage_rate_bps > base[0]);
        assert!(m0.capitalized_msr_multiple > 2.5 && m0.capitalized_msr_multiple < 6.0);
        assert!(m0.intermediation_markup_share > 0.15 && m0.intermediation_markup_share < 0.85);

        // Surge in refinancing pipeline utilization widens the primary-secondary spread
        let mut surge = base;
        surge[1] = 2.10;
        let m_surge = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&mk(surge));
        assert!(m_surge.primary_secondary_spread_bps > m0.primary_secondary_spread_bps);

        let dual_spec = FusterLoWillenMortgageSpreadSpec {
            secondary_mbs_yield_bps: Dual::<5>::variable(base[0], 0),
            application_pipeline_utilization: Dual::<5>::variable(base[1], 1),
            contractual_servicing_fee_bps: Dual::<5>::variable(base[2], 2),
            expected_msr_duration_years: Dual::<5>::variable(base[3], 3),
            originator_capacity_elasticity: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_fuster_lo_willen_intermediary_mortgage_spread(&dual_spec);
        let target = |m: &FusterLoWillenMortgageSpreadMetrics<f64>| {
            m.primary_secondary_spread_bps
                + m.equilibrium_primary_mortgage_rate_bps
                + 10.0 * m.capitalized_msr_multiple
                + 100.0 * m.intermediation_markup_share
        };
        let ad_val = md.primary_secondary_spread_bps
            + md.equilibrium_primary_mortgage_rate_bps
            + Dual::<5>::from_f64(10.0) * md.capitalized_msr_multiple
            + Dual::<5>::from_f64(100.0) * md.intermediation_markup_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_fuster_lo_willen_intermediary_mortgage_spread(
                &mk(vp),
            )) - target(&evaluate_fuster_lo_willen_intermediary_mortgage_spread(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_tests {
    use super::*;

    #[test]
    fn test_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_ad_and_invariants() {
        let spec = BoudoukhRichardsonMbsDensitySpec {
            mortgage_coupon_rate: 0.058,
            ten_year_yield_level: 0.048,
            yield_curve_slope: 0.012,
            level_volatility: 0.016,
            slope_volatility: 0.011,
            burnout_slope_sensitivity: 0.45,
            effective_maturity_years: 7.0,
        };
        let m = evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(&spec);
        assert!(m.straight_annuity_value > 100.0);
        assert!(m.negative_convexity_prepayment_cost > 1.0);
        assert!(m.mbs_passthrough_price < m.straight_annuity_value);
        assert!(m.empirical_mbs_duration > 1.0 && m.empirical_mbs_duration < 7.0);

        use ql_ad::Dual;
        let spec_d = BoudoukhRichardsonMbsDensitySpec {
            mortgage_coupon_rate: Dual::<5>::variable(0.058, 0),
            ten_year_yield_level: Dual::<5>::variable(0.048, 1),
            yield_curve_slope: Dual::<5>::variable(0.012, 2),
            level_volatility: Dual::<5>::variable(0.016, 3),
            slope_volatility: Dual::<5>::from_value(0.011),
            burnout_slope_sensitivity: Dual::<5>::variable(0.45, 4),
            effective_maturity_years: Dual::<5>::from_value(7.0),
        };
        let md = evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(&spec_d);
        assert!((md.mbs_passthrough_price.val - m.mbs_passthrough_price).abs() < 1e-12);
        assert!(md.mbs_passthrough_price.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_stanton_rational_prepayment_heterogeneous_mbs_tests {
    use super::*;

    #[test]
    fn test_stanton_rational_prepayment_heterogeneous_mbs_ad_and_invariants() {
        let spec = StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: 0.065,
            current_refinancing_rate: 0.048,
            mean_transaction_cost: 0.045,
            transaction_cost_dispersion: 0.030,
            decision_attention_hazard: 0.45,
            remaining_maturity_years: 10.0,
        };
        let m = evaluate_stanton_rational_prepayment_heterogeneous_mbs(&spec);
        assert!(m.refinancing_incentive_ratio > 0.10);
        assert!(
            m.optimal_refinancing_pool_fraction > 0.50 && m.optimal_refinancing_pool_fraction < 1.0
        );
        assert!(m.annualized_cpr > 0.20 && m.annualized_cpr < 0.80);
        assert!(m.equilibrium_mbs_price > 100.0 && m.equilibrium_mbs_price < 110.0);

        use ql_ad::Dual;
        let spec_d = StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: Dual::<5>::variable(0.065, 0),
            current_refinancing_rate: Dual::<5>::variable(0.048, 1),
            mean_transaction_cost: Dual::<5>::variable(0.045, 2),
            transaction_cost_dispersion: Dual::<5>::variable(0.030, 3),
            decision_attention_hazard: Dual::<5>::variable(0.45, 4),
            remaining_maturity_years: Dual::<5>::from_value(10.0),
        };
        let md = evaluate_stanton_rational_prepayment_heterogeneous_mbs(&spec_d);
        assert!((md.equilibrium_mbs_price.val - m.equilibrium_mbs_price).abs() < 1e-12);
        assert!(md.equilibrium_mbs_price.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod archer_ling_mcgill_constrained_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn archer_ling_mcgill_constrained_mbs_invariants_and_ad_parity() {
        let x0 = [0.014_f64, 0.82, 0.29, 0.065, 12.0];
        let mk = |v: [f64; 5]| ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: v[0],
            current_ltv_ratio: v[1],
            payment_to_income_ratio: v[2],
            baseline_mobility_turnover: v[3],
            remaining_maturity_years: v[4],
        };
        let base = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(x0));
        assert!(base.underwriting_qualification_probability > 0.0);
        assert!(base.underwriting_qualification_probability < 1.0);
        assert!(base.constrained_effective_cpr < base.unconstrained_refinancing_cpr);

        let mut hi_ltv = x0;
        hi_ltv[1] = 0.98;
        let r_ltv = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(hi_ltv));
        assert!(r_ltv.constrained_effective_cpr < base.constrained_effective_cpr);

        let dual_spec = ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: Dual::<5>::variable(x0[0], 0),
            current_ltv_ratio: Dual::<5>::variable(x0[1], 1),
            payment_to_income_ratio: Dual::<5>::variable(x0[2], 2),
            baseline_mobility_turnover: Dual::<5>::variable(x0[3], 3),
            remaining_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(xp))
                .constrained_mbs_pool_price;
            let ym = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(&mk(xm))
                .constrained_mbs_pool_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constrained_mbs_pool_price.d[i].abs() > 1e-9);
            assert!((ad.constrained_mbs_pool_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mattey_wallace_housing_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mattey_wallace_housing_mbs_invariants_and_ad_parity() {
        let x0 = [0.015_f64, 0.08, 0.18, 0.35, 6.5];
        let mk = |v: [f64; 5]| MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: v[0],
            cumulative_house_price_growth: v[1],
            regional_price_dispersion: v[2],
            cumulative_pool_burnout: v[3],
            effective_duration_years: v[4],
        };
        let base = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(x0));
        assert!(
            base.positive_equity_eligible_share > 0.5 && base.positive_equity_eligible_share < 1.0
        );
        assert!(base.housing_adjusted_cpr > 0.05);
        assert!(base.equity_burnout_cpr_attenuation > 0.0);

        let mut hi_burn = x0;
        hi_burn[3] = 0.65;
        let r_burn = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(hi_burn));
        assert!(r_burn.housing_adjusted_cpr < base.housing_adjusted_cpr);

        let dual_spec = MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: Dual::<5>::variable(x0[0], 0),
            cumulative_house_price_growth: Dual::<5>::variable(x0[1], 1),
            regional_price_dispersion: Dual::<5>::variable(x0[2], 2),
            cumulative_pool_burnout: Dual::<5>::variable(x0[3], 3),
            effective_duration_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(xp))
                .pass_through_pool_price;
            let ym = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(&mk(xm))
                .pass_through_pool_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.pass_through_pool_price.d[i].abs() > 1e-9);
            assert!((ad.pass_through_pool_price.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ambrose_buttimer_mortgage_options_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ambrose_buttimer_mortgage_options_invariants_and_ad_parity() {
        let x0 = [0.86_f64, 0.011, 0.14, 0.015, 6.0];
        let mk = |v: [f64; 5]| AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: v[0],
            refinancing_rate_incentive: v[1],
            house_price_volatility: v[2],
            interest_rate_volatility: v[3],
            remaining_duration_years: v[4],
        };
        let base = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(x0));
        assert!(base.embedded_prepayment_call_value > 0.0);
        assert!(base.embedded_default_put_value > 0.0);
        assert!(base.competing_risk_interaction_discount > 0.0);

        let mut hi_ltv = x0;
        hi_ltv[0] = 1.05;
        let r_ltv = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(hi_ltv));
        assert!(r_ltv.embedded_default_put_value > base.embedded_default_put_value);
        assert!(r_ltv.embedded_prepayment_call_value < base.embedded_prepayment_call_value);

        let dual_spec = AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: Dual::<5>::variable(x0[0], 0),
            refinancing_rate_incentive: Dual::<5>::variable(x0[1], 1),
            house_price_volatility: Dual::<5>::variable(x0[2], 2),
            interest_rate_volatility: Dual::<5>::variable(x0[3], 3),
            remaining_duration_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(xp))
                .mortgage_contract_fair_value;
            let ym = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(&mk(xm))
                .mortgage_contract_fair_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.mortgage_contract_fair_value.d[i].abs() > 1e-9);
            assert!((ad.mortgage_contract_fair_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod lacour_little_credit_migration_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lacour_little_credit_migration_mbs_invariants_and_ad_parity() {
        let x0 = [0.55_f64, 0.012, 0.024, 0.14];
        let mk = |v: [f64; 4]| LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: v[0],
            rate_refinancing_incentive: v[1],
            origination_credit_spread_premium: v[2],
            home_price_appreciation: v[3],
        };
        let base = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(x0));
        assert!(base.rate_driven_refinancing_cpr > 0.05);
        assert!(base.credit_cure_prepayment_cpr > 0.05);
        assert!(base.total_credit_migration_cpr > base.rate_driven_refinancing_cpr);

        let mut hi_upgrade = x0;
        hi_upgrade[0] = 1.15;
        let r_up = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(hi_upgrade));
        assert!(r_up.total_credit_migration_cpr > base.total_credit_migration_cpr);

        let dual_spec = LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: Dual::<4>::variable(x0[0], 0),
            rate_refinancing_incentive: Dual::<4>::variable(x0[1], 1),
            origination_credit_spread_premium: Dual::<4>::variable(x0[2], 2),
            home_price_appreciation: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_lacour_little_borrower_credit_migration_prepayment(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(xp))
                .total_credit_migration_cpr;
            let ym = evaluate_lacour_little_borrower_credit_migration_prepayment(&mk(xm))
                .total_credit_migration_cpr;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_credit_migration_cpr.d[i].abs() > 1e-9);
            assert!((ad.total_credit_migration_cpr.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod green_shoven_mortgage_lock_in_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn green_shoven_mortgage_lock_in_invariants_and_ad_parity() {
        let x0 = [0.035_f64, 0.068, 0.11, 28.0, 22.0];
        let mk = |v: [f64; 5]| GreenShovenMortgageLockInSpec {
            contract_coupon_rate: v[0],
            current_market_mortgage_rate: v[1],
            baseline_mobility_cpr: v[2],
            lock_in_sensitivity_beta: v[3],
            remaining_amortization_years: v[4],
        };
        let base = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(x0));
        assert!(base.borrower_lock_in_capital_gain_pct > 0.0);
        assert!(base.lock_in_attenuated_cpr < x0[2]);
        assert!(base.lock_in_effective_duration_years > 0.0);

        let mut hi_mkt = x0;
        hi_mkt[1] = 0.080;
        let r_hi = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(hi_mkt));
        assert!(r_hi.lock_in_attenuated_cpr < base.lock_in_attenuated_cpr);

        let dual_spec = GreenShovenMortgageLockInSpec {
            contract_coupon_rate: Dual::<5>::variable(x0[0], 0),
            current_market_mortgage_rate: Dual::<5>::variable(x0[1], 1),
            baseline_mobility_cpr: Dual::<5>::variable(x0[2], 2),
            lock_in_sensitivity_beta: Dual::<5>::variable(x0[3], 3),
            remaining_amortization_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(xp))
                .seasoned_pool_fair_value_pct;
            let ym = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(&mk(xm))
                .seasoned_pool_fair_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.seasoned_pool_fair_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod titman_torous_commercial_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn titman_torous_commercial_mortgage_invariants_and_ad_parity() {
        let x0 = [0.72_f64, 0.17, 0.065, 0.014, 7.0];
        let mk = |v: [f64; 5]| TitmanTorousCommercialMortgageSpec {
            commercial_property_ltv: v[0],
            property_asset_volatility: v[1],
            net_operating_income_yield: v[2],
            interest_rate_volatility: v[3],
            remaining_balloon_maturity_years: v[4],
        };
        let base = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(x0));
        assert!(base.commercial_default_spread_bps > 0.0);
        assert!(base.prepayment_option_spread_bps > 0.0);
        assert!(base.total_commercial_mortgage_spread_bps > base.commercial_default_spread_bps);

        let mut hi_ltv = x0;
        hi_ltv[0] = 0.85;
        let r_ltv = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(hi_ltv));
        assert!(r_ltv.commercial_default_spread_bps > base.commercial_default_spread_bps);

        let dual_spec = TitmanTorousCommercialMortgageSpec {
            commercial_property_ltv: Dual::<5>::variable(x0[0], 0),
            property_asset_volatility: Dual::<5>::variable(x0[1], 1),
            net_operating_income_yield: Dual::<5>::variable(x0[2], 2),
            interest_rate_volatility: Dual::<5>::variable(x0[3], 3),
            remaining_balloon_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_titman_torous_commercial_mortgage_contingent_claims(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(xp))
                .total_commercial_mortgage_spread_bps;
            let ym = evaluate_titman_torous_commercial_mortgage_contingent_claims(&mk(xm))
                .total_commercial_mortgage_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_commercial_mortgage_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod caplin_freeman_tracy_collateral_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn caplin_freeman_tracy_collateral_mbs_invariants_and_ad_parity() {
        let x0 = [0.28_f64, -0.08, 0.84, 0.14, 0.90];
        let mk = |v: [f64; 5]| CaplinFreemanTracyCollateralMbsSpec {
            unconstrained_refinancing_cpr: v[0],
            regional_house_price_change: v[1],
            initial_pool_ltv: v[2],
            regional_equity_dispersion: v[3],
            underwriting_ltv_cap: v[4],
        };
        let base =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(x0));
        assert!(base.mark_to_market_regional_ltv > x0[2]);
        assert!(base.collateral_constrained_cpr < x0[0]);
        assert!(base.collateral_lock_in_premium_surcharge_pct > 0.0);

        let mut boom = x0;
        boom[1] = 0.12;
        let r_boom =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(boom));
        assert!(r_boom.collateral_constrained_cpr > base.collateral_constrained_cpr);

        let dual_spec = CaplinFreemanTracyCollateralMbsSpec {
            unconstrained_refinancing_cpr: Dual::<5>::variable(x0[0], 0),
            regional_house_price_change: Dual::<5>::variable(x0[1], 1),
            initial_pool_ltv: Dual::<5>::variable(x0[2], 2),
            regional_equity_dispersion: Dual::<5>::variable(x0[3], 3),
            underwriting_ltv_cap: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(xp))
                    .collateral_constrained_cpr;
            let ym =
                evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(&mk(xm))
                    .collateral_constrained_cpr;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.collateral_constrained_cpr.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod hendershott_van_order_contingent_claims_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_van_order_contingent_claims_mortgage_invariants_and_ad_parity() {
        let base = [0.065_f64, 0.052, 0.014, 0.022, 0.06];
        let mk = |v: [f64; 5]| HendershottVanOrderMortgageSpec {
            contract_coupon_rate: v[0],
            current_market_mortgage_rate: v[1],
            interest_rate_volatility: v[2],
            refinancing_transaction_cost_pct: v[3],
            exogenous_turnover_hazard: v[4],
        };
        let r0 = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(base));
        assert!(r0.embedded_prepayment_call_value_pct > 0.0);
        assert!(r0.callable_mortgage_price_pct < r0.straight_noncallable_value_pct);

        let mut hi_vol = base;
        hi_vol[2] = 0.024;
        let r_vol =
            evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(hi_vol));
        assert!(r_vol.embedded_prepayment_call_value_pct > r0.embedded_prepayment_call_value_pct);
        assert!(r_vol.callable_mortgage_price_pct < r0.callable_mortgage_price_pct);

        let dual_spec = HendershottVanOrderMortgageSpec {
            contract_coupon_rate: Dual::<5>::variable(base[0], 0),
            current_market_mortgage_rate: Dual::<5>::variable(base[1], 1),
            interest_rate_volatility: Dual::<5>::variable(base[2], 2),
            refinancing_transaction_cost_pct: Dual::<5>::variable(base[3], 3),
            exogenous_turnover_hazard: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(vp))
                .callable_mortgage_price_pct;
            let fm = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(&mk(vm))
                .callable_mortgage_price_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.callable_mortgage_price_pct.d[i].abs() > 1e-9);
            assert!((rd.callable_mortgage_price_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mcconnell_singh_rational_cmo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mcconnell_singh_rational_cmo_invariants_and_ad_parity() {
        let x0 = [0.068, 0.055, 0.014, 0.06, 0.22];
        let mk = |x: [f64; 5]| McConnellSinghRationalCmoSpec {
            mortgage_pool_coupon_rate: x[0],
            prevailing_mortgage_rate: x[1],
            interest_rate_volatility: x[2],
            background_turnover_cpr: x[3],
            companion_support_share: x[4],
        };
        let base = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(x0));
        assert!(base.companion_tranche_oas_bps > base.pac_tranche_oas_bps);
        assert!(base.companion_convexity_surcharge_bps > 0.0);

        let mut larger_comp = x0;
        larger_comp[4] = 0.35;
        let r_comp =
            evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(larger_comp));
        assert!(r_comp.pac_tranche_oas_bps < base.pac_tranche_oas_bps);

        let dual_spec = McConnellSinghRationalCmoSpec {
            mortgage_pool_coupon_rate: Dual::<5>::variable(x0[0], 0),
            prevailing_mortgage_rate: Dual::<5>::variable(x0[1], 1),
            interest_rate_volatility: Dual::<5>::variable(x0[2], 2),
            background_turnover_cpr: Dual::<5>::variable(x0[3], 3),
            companion_support_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(xp))
                .companion_convexity_surcharge_bps;
            let ym = evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(&mk(xm))
                .companion_convexity_surcharge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.companion_convexity_surcharge_bps.d[i].abs() > 1e-9);
            assert!((ad.companion_convexity_surcharge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
