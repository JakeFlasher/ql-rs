use ql_credit::*;
use ql_curves::FlatForwardCurve;
use ql_time::Date;

#[test]
fn index_exercise_includes_loss_before_applying_the_strike() {
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, 0.0);
    for pre in [0.02_f64, 40.0, 1000.0] {
        let curve = SurvivalProbabilityCurve::new(start, vec![1.0, 2.0], vec![pre, 0.02]);
        let curves = [curve.clone(), curve];
        let survival = (-pre).exp();
        let annuity = 0.5 * survival * (1.0 + (-0.02_f64).exp());
        let protection = -survival * (-0.02_f64).exp_m1();
        for include_fep in [false, true] {
            let fep = if include_fep { -(-pre).exp_m1() } else { 0.0 };
            for is_payer in [false, true] {
                let spec = IndexCdsSwaptionSpec {
                    notional: 1e6,
                    index_coupon: 0.20,
                    strike_spread: 0.20,
                    option_expiry: 1.0,
                    maturity: 2.0,
                    payment_times: vec![2.0],
                    constituent_weights: vec![f64::MAX; 2],
                    constituent_recoveries: vec![0.0; 2],
                    vol: 0.0,
                    is_payer,
                    include_fep,
                };
                let value = price_index_cds_swaption(&spec, &discount, &curves);
                let signed =
                    (protection + fep - 0.20 * annuity) * if is_payer { 1.0 } else { -1.0 };
                assert!((value.npv - 1e6 * signed.max(0.0)).abs() < 1e-9);
                assert!((value.pool_fep_pv - fep).abs() < 1e-15);
                assert_eq!(value.expected_surviving_factor, survival);
                if annuity == 0.0 {
                    assert_eq!(value.fep_adjusted_forward_spread, 0.0);
                }
            }
        }
    }
}

#[test]
fn zero_strike_swaptions_recover_default_cash_at_any_positive_annuity_and_weight_scale() {
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, 0.0);
    for (pre, post, weight, fep) in [
        (0.01, 0.02, 1e-20, false),
        (40.0, 0.02, 1.0, false),
        (1e-18, 1e-18, 1.0, true),
    ] {
        let curve = SurvivalProbabilityCurve::new(start, vec![1.0, 2.0], vec![pre, post]);
        let single = CdsSwaptionSpec {
            notional: 1e6,
            strike_spread: 0.0,
            option_expiry: 1.0,
            maturity: 2.0,
            recovery: 0.4,
            running_spread: 0.0,
            vol: 0.0,
            payment_times: vec![0.5, 1.0, 2.0, 3.0],
            knocks_out_on_default: !fep,
            is_payer: true,
        };
        let index = IndexCdsSwaptionSpec {
            notional: single.notional,
            index_coupon: 0.0,
            strike_spread: 0.0,
            option_expiry: single.option_expiry,
            maturity: single.maturity,
            payment_times: single.payment_times.clone(),
            constituent_weights: vec![weight],
            constituent_recoveries: vec![single.recovery],
            vol: 0.0,
            is_payer: true,
            include_fep: fep,
        };
        let s = price_cds_swaption_from_curves(&single, &discount, &curve);
        let i = price_index_cds_swaption(&index, &discount, &[curve]);
        let expected = if fep {
            -600_000.0 * (-(pre + post)).exp_m1()
        } else {
            -600_000.0 * (-pre).exp() * (-post).exp_m1()
        };
        for npv in [s.npv, i.npv] {
            assert!((npv / expected - 1.0).abs() < 1e-13, "{npv} vs {expected}");
        }
        assert_eq!(i.expected_surviving_factor, (-pre).exp());
        assert_eq!(i.pool_risky_annuity, s.risky_annuity);
    }
}

#[test]
fn morini_brigo_zero_expiry_and_full_recovery_have_no_front_end_loss() {
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, 0.0);
    let curve = SurvivalProbabilityCurve::new(start, vec![2.0], vec![0.2]);
    let spec = MoriniBrigoIndexOptionSpec {
        notional: 1e6,
        strike_spread: 0.0,
        option_expiry: 0.0,
        payment_times: vec![1.0, 2.0],
        recovery_rate: 0.4,
        spread_vol: 0.5,
        num_constituents: 1,
        systemic_copula_corr: 0.0,
        is_payer: true,
    };
    let value = price_morini_brigo_credit_index_option(&spec, &discount, &curve);
    assert_eq!(value.armageddon_probability, 0.0);
    assert!((value.npv + 600_000.0 * (-0.4_f64).exp_m1()).abs() < 1e-9);
    let certain = price_morini_brigo_credit_index_option(
        &MoriniBrigoIndexOptionSpec {
            option_expiry: 2.,
            payment_times: vec![3.],
            systemic_copula_corr: 0.8,
            num_constituents: 2,
            ..spec.clone()
        },
        &discount,
        &SurvivalProbabilityCurve::new(start, vec![2., 3.], vec![f64::MAX, 0.02]),
    );
    assert_eq!(certain.armageddon_probability, 1.);
    assert_eq!(certain.risky_annuity, 0.);
    assert_eq!(certain.npv, 600_000.);
    let full = price_morini_brigo_credit_index_option(
        &MoriniBrigoIndexOptionSpec {
            option_expiry: 0.5,
            recovery_rate: 1.0,
            ..spec
        },
        &discount,
        &curve,
    );
    assert_eq!(
        (
            full.npv,
            full.standard_market_npv,
            full.armageddon_pv_term_o2
        ),
        (0.0, 0.0, 0.0)
    );
}

#[test]
fn all_name_default_matches_gaussian_orthants_and_perfect_dependence() {
    use ql_ad::Dual2;
    use std::f64::consts::{LN_2, PI};
    let c = Dual2::<1>::from_value;
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, c(0.0));
    let price = |n, hazard, rho| {
        let curve = SurvivalProbabilityCurve::new(start, vec![1.0, 2.0], vec![c(hazard), c(0.02)]);
        price_morini_brigo_credit_index_option(
            &MoriniBrigoIndexOptionSpec {
                notional: c(1e6),
                strike_spread: c(0.2),
                option_expiry: 1.0,
                payment_times: vec![2.0],
                recovery_rate: c(0.4),
                spread_vol: c(0.0),
                num_constituents: n,
                systemic_copula_corr: Dual2::variable(rho, 0),
                is_payer: true,
            },
            &discount,
            &curve,
        )
    };
    // At 50% PD and correlation 1/2 the conditional PD is uniform.
    for n in [100, usize::MAX] {
        let p = price(n, LN_2, 0.5).armageddon_probability;
        assert!((p.val * (n as f64 + 1.0) - 1.0).abs() < 1e-12);
    }
    // Trivariate normal orthant formula, including both sides of the factor switch.
    for rho in [1e-12, 0.2, 0.5 - 1e-8, 0.5, 0.5 + 1e-8, 0.95, 1.0 - 1e-8] {
        let p = price(3, LN_2, rho).armageddon_probability;
        let v = (1.0 - rho) * (1.0 + rho);
        let slope = 3.0 / (4.0 * PI * v.sqrt());
        assert!((p.val - 0.125 - 3.0 * rho.asin() / (4.0 * PI)).abs() < 1e-13);
        assert!((p.d1[0] / slope - 1.0).abs() < 1e-12);
        let curvature = slope * rho / v;
        assert!((p.d2[0][0] - curvature).abs() < 1e-14 * curvature.max(1.0));
    }
    let all = price(100, -0.9_f64.ln(), 1.0);
    assert!((all.armageddon_probability.val - 0.1).abs() < 1e-15);
    assert!((all.npv.val - 60_000.0).abs() < 1e-9);
}

#[test]
fn two_name_correlation_derivatives_match_the_bivariate_density() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let date = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(date, c(0.));
    for a in [0_f64, -1.] {
        let h = -(-a).norm_cdf().ln();
        let curve = SurvivalProbabilityCurve::new(date, vec![1., 2.], vec![c(h), c(0.02)]);
        for rho in [0_f64, 1e-12, 0.2, 0.5, 0.50001, 0.8] {
            let spec = MoriniBrigoIndexOptionSpec {
                notional: c(1e6),
                strike_spread: c(0.2),
                option_expiry: 1.,
                payment_times: vec![2.],
                recovery_rate: c(0.4),
                spread_vol: c(0.3),
                num_constituents: 2,
                systemic_copula_corr: J::variable(Dual2::variable(rho, 0)),
                is_payer: true,
            };
            let p = price_morini_brigo_credit_index_option(&spec, &discount, &curve)
                .armageddon_probability;
            // Plackett's identity gives dP/dρ = φ₂(a, a; ρ).
            let v = 1. - rho * rho;
            let density = (-a * a / (1. + rho)).exp() / (std::f64::consts::TAU * v.sqrt());
            let slope = rho / v + a * a / (1. + rho).powi(2);
            let curvature = (1. + rho * rho) / v.powi(2) - 2. * a * a / (1. + rho).powi(3);
            assert!((p.dv.val - density).abs() < 1e-13);
            assert!((p.dv.d1[0] - density * slope).abs() < 1e-12);
            let third = density * (slope * slope + curvature);
            assert!((p.dv.d2[0][0] - third).abs() < 1e-11, "{a} {rho} {p:?}");
        }
    }
}

#[test]
fn continuous_credit_swaptions_obey_deterministic_and_zero_strike_limits() {
    // At r = −hazard each covered year contributes one risky annuity unit.
    for (hazard, expiry, tenor, recovery, k) in [
        (0.02, 0.01, 0.1, 0.4, 0.),
        (0., 1., 3., 0.4, 0.),
        (0.02, 1., 2., 1., 0.01),
        (0.02, 1., 2., 0.4, 0.012),
    ] {
        let single = evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(
            &SchonbucherJamshidianCdsSwaptionSpec {
                notional_n: 1.,
                short_term_hazard_rate_lambda0: hazard,
                forward_hazard_rate_lambda_fwd: hazard,
                strike_spread_k: k,
                spread_volatility_sigma_s: 0.,
                recovery_rate_rec: recovery,
                risk_free_rate_r: -hazard,
                option_expiry_years_ta: expiry,
                cds_maturity_years_tb: expiry + tenor,
            },
        );
        let index = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
            hazard_rate_lambda: hazard,
            recovery_rate: recovery,
            risk_free_rate: -hazard,
            option_expiry_te: expiry,
            swap_tenor_tm: tenor,
            strike_spread_k: k,
            spread_lognormal_vol_sigma: 0.,
        });
        let f = (1. - recovery) * hazard;
        let intrinsic = (f - k).max(0.) * tenor;
        assert!((single.forward_risky_annuity_rpv01 - tenor).abs() < 2e-15);
        assert!((single.knockout_payer_swaption_pv - intrinsic).abs() < 2e-16);
        assert!((single.full_non_knockout_swaption_pv - (intrinsic + f * expiry)).abs() < 2e-16);
        assert!((index.knockout_payer_swaption_bps * 1e-4 - intrinsic).abs() < 2e-16);
        assert!(
            (index.non_knockout_payer_swaption_bps * 1e-4 - ((f - k) * tenor + f * expiry).max(0.))
                .abs()
                < 2e-16
        );
    }
    let stressed = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
        hazard_rate_lambda: 40.,
        recovery_rate: 0.4,
        risk_free_rate: 0.,
        option_expiry_te: 1.,
        swap_tenor_tm: 2.,
        strike_spread_k: 0.,
        spread_lognormal_vol_sigma: 0.3,
    });
    assert!((stressed.non_knockout_payer_swaption_bps - 6000.).abs() < 3e-11);
}

#[test]
fn fep_repricing_keeps_sub_ulp_losses_and_original_strike_gap() {
    let v = evaluate_pedersen_brigo_cds_index_option_fep_swaption(
        &PedersenBrigoCdsIndexOptionFepSpec {
            current_index_spread_s0: 0.01,
            strike_spread_k: 0.01,
            index_running_coupon_c: 0.01,
            forward_rpv01_annuity_a0: 4.,
            spread_volatility_sigma_s: 1e-12,
            recovery_rate_r: 0.4,
            risk_free_rate_rf: 0.03,
            option_expiry_years_te: 1e-18,
        },
    );
    assert!((v.front_end_protection_pv_pct / 1e-18 - 1.).abs() < 2e-15);
    assert_eq!(v.payer_exercise_probability_nd2, 1.);
    assert!((v.cds_index_payer_swaption_pv_pct / 1e-18 - 1.).abs() < 2e-15);
    let v =
        evaluate_brigo_morini_cmcds_and_credit_index_option(&BrigoMoriniCmcdsCreditOptionSpec {
            reset_times: vec![1.],
            forward_cds_spreads: vec![0.031],
            spread_volatility: 0.,
            annuity_convexity_gamma: 0.25,
            flat_par_cds_spread: 0.031,
            option_expiry: 1.,
            option_strike_spread: 0.03,
            risky_pv01_annuity: 1e-20,
            hazard_rate: 0.02,
            recovery_rate: 0.4,
            risk_free_rate: 0.,
        });
    assert!(
        (v.fep_adjusted_forward_spread / (v.front_end_protection_pv / 1e-20) - 1.).abs() < 2e-15
    );
    assert!((v.morini_brigo_payer_swaption_pv / 1e-23 - 1.).abs() < 3e-15);
    assert_eq!(
        v.morini_brigo_payer_swaption_pv,
        v.naive_unadjusted_swaption_pv
    );
}

#[test]
fn constant_maturity_credit_keeps_the_signed_annuity_clock_and_notional_scaling() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let r = D::variable(-0.1, 0);
    for face in [1., 1e-10] {
        let v = evaluate_brigo_morini_constant_maturity_cds_convexity(&BrigoMoriniCmcdsSpec {
            notional_n: c(face),
            forward_reference_cds_spread_s0: c(0.015),
            reference_cds_tenor_tau_cm: c(2.),
            cds_spread_volatility_sigma_s: c(0.2),
            survival_hazard_rate_lambda: c(0.1),
            loss_given_default_lgd: c(0.6),
            cmcds_cap_strike_k: c(1e-20),
            risk_free_rate_r: r,
            contract_maturity_years_t: c(4.),
        });
        let raw = v.unadjusted_cmcds_floating_leg_pv;
        assert!((raw.val / face - 4. * 1.05 * 0.015).abs() < 1e-14);
        assert!((raw.d1[0] / face + 10. * 1.05 * 0.015).abs() < 1e-14);
        assert!((raw.d2[0][0] / face - 30. * 1.05 * 0.015).abs() < 1e-14);
        // At zero combined rate the annuity's duration is half the two-year tenor.
        let adjusted: f64 = (1..=4)
            .map(|year| 1.05 * 0.015 * (0.1 * 0.04 * f64::from(year)).exp())
            .sum();
        assert!(
            (v.credit_annuity_convexity_wedge_pv.val / face - (adjusted - raw.val / face)).abs()
                < 1e-15
        );
        assert!((v.fair_cmcds_participation_rate.val - 0.24 / adjusted).abs() < 2e-14);
        assert!((v.capped_cmcds_floating_leg_pv.val / (face * 1e-20) - 4.2).abs() < 1e-14);
    }
}

#[test]
fn defaultable_spread_range_retains_deterministic_and_tail_probabilities() {
    let quote = |hazard, vol, lo, hi| {
        evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(
            &SchonbucherDefaultableRangeAccrualCapSpec {
                notional: 1.,
                payment_times: vec![1.],
                risk_free_rate: 0.,
                initial_hazard_rates: vec![hazard],
                base_recovery_rate: 0.,
                spread_volatilities: vec![vol],
                spread_cap_strike: 0.01,
                accrual_spread_lower: lo,
                accrual_spread_upper: hi,
                range_accrual_coupon_rate: 0.01,
                recovery_spread_correlation: 0.,
            },
        )
    };
    let deterministic = quote(0.01, 0., 0.015, 0.02);
    assert_eq!(deterministic.credit_spread_cap_npv, 0.);
    assert_eq!(deterministic.credit_spread_floor_npv, 0.);
    assert_eq!(deterministic.defaultable_range_accrual_note_npv, 0.);
    let rare = quote(1e-20, 0., 0., 0.01);
    assert_eq!(rare.forward_credit_spreads[0], 1e-20);
    assert_eq!(rare.survival_range_accrual_probabilities[0], 1.);
    assert!((rare.stochastic_recovery_markdown_pv / 1e-22 - 1.).abs() < 1e-15);
    let at = |z: f64| 0.01 * (0.2 * z - 0.02).exp();
    let tail = quote(0.01, 0.2, at(9.), at(10.));
    // 90-digit independent Gaussian integral over [9,10].
    assert!(
        (tail.survival_range_accrual_probabilities[0] / 1.128512207423599e-19 - 1.).abs() < 2e-13
    );
    let low = at(0.);
    let narrow = quote(0.01, 0.2, low, low.next_up());
    let mass = ((low.next_up() - low) / low).ln_1p() / 0.2 / std::f64::consts::TAU.sqrt();
    assert!((narrow.survival_range_accrual_probabilities[0] / mass - 1.).abs() < 3e-15);
}

#[test]
fn dealer_and_index_models_use_small_positive_market_inputs_in_their_own_units() {
    let index = evaluate_rutkowski_armstrong_credit_default_swaption_fep(
        &RutkowskiArmstrongCdsSwaptionFepSpec {
            forward_cds_spread_bps: 100.,
            strike_spread_bps: 100.,
            spread_volatility: 0.005,
            option_expiry_years: 0.01,
            forward_risky_annuity: 0.1,
            loss_given_default: 0.01,
        },
    );
    let std_dev = 0.005 * 0.1;
    let atm = std_dev / std::f64::consts::TAU.sqrt()
        * (1. - std_dev * std_dev / 24. + std_dev.powi(4) / 640.);
    let option = 0.1 * (-0.01_f64).exp() * 100. * atm;
    assert!((index.knockout_payer_swaption_bps / option - 1.).abs() < 1e-11);
    let fep = -100. * (-0.01_f64).exp_m1() * (-0.0004_f64).exp();
    assert!((index.front_end_protection_value_bps / fep - 1.).abs() < 2e-15);
    // With no dealer shock or imbalance the combined discount rate can be exactly zero.
    let dealer = evaluate_siriwardane_dealer_capital_cds_spread(&SiriwardaneDealerCapitalCdsSpec {
        physical_hazard_rate: 0.025,
        recovery_rate: 0.99,
        net_protection_imbalance_ratio: 0.,
        dealer_concentration_herfindahl: 0.1,
        dealer_capital_risk_aversion: 1.,
        seller_capital_contraction_shock: 0.,
        cds_spread_volatility: 0.4,
        option_strike_spread: 1e-20,
        risk_free_rate: -0.0275,
        option_expiry: 0.5,
        cds_tenor: 0.125,
    });
    let cash = 1e4 * 0.125 * 0.000275 * 0.01375_f64.exp();
    assert!((dealer.payer_cds_option_value_bps / cash - 1.).abs() < 3e-15);
}

#[test]
fn market_model_single_period_dates_reprice_default_cash_even_at_saturated_survival() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, c(-0.02));
    for (pre, post) in [(0., 1e-20), (40., 0.02), (0., 40.), (0., 1000.)] {
        let credit =
            SurvivalProbabilityCurve::new(start, vec![1., 2.], vec![c(pre), D::variable(post, 0)]);
        let s = CmCdsMarketModelSpec {
            notional: c(1e18),
            grid_times: vec![0., 1., 2.],
            start_idx: 1,
            end_idx: 2,
            cm_tenor_periods: 0,
            participation_rate: c(1.),
            lgd: c(0.6),
            forward_cds_vols: vec![c(0.2); 2],
            forward_cds_corr: c(0.5),
        };
        let v = price_cmcds_market_model(&s, &discount, &credit);
        let unit = 6e17 * (0.04 - pre).exp();
        for cash in [v.protection_leg_pv, v.cmcds_premium_leg_pv] {
            assert!(
                (cash.val / (-unit * (-post).exp_m1()) - 1.).abs() < 3e-15,
                "{cash:?}"
            );
            assert!((cash.d1[0] / unit - (-post).exp()).abs() < 2e-15);
            assert!((cash.d2[0][0] / unit + (-post).exp()).abs() < 2e-15);
        }
        assert_eq!(v.fair_participation_rate.val, 1.);
        assert_eq!(v.convexity_adjustment_pv.val, 0.);
        if post < 700. {
            assert!((v.projected_cm_rates[0].val / (0.6 * post.exp_m1()) - 1.).abs() < 3e-15);
        }
    }
}

#[test]
fn market_model_convexity_is_direct_drift_on_later_spreads_only() {
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, 0.);
    for pre in [0., 40., 1000.] {
        let credit = SurvivalProbabilityCurve::new(start, vec![1., 2., 3.], vec![pre, 0.2, 0.4]);
        for vol in [1e-12, 0.3] {
            let mut s = CmCdsMarketModelSpec {
                notional: 1.,
                grid_times: vec![0., 1., 2., 3.],
                start_idx: 1,
                end_idx: 2,
                cm_tenor_periods: 1,
                participation_rate: 1.,
                lgd: 0.6,
                forward_cds_vols: vec![vol; 3],
                forward_cds_corr: 0.5,
            };
            let v = price_cmcds_market_model(&s, &discount, &credit);
            let first = 0.6 * 0.2_f64.exp_m1();
            let second = 0.6 * 0.4_f64.exp_m1();
            let weight = 1. / (1. + 0.4_f64.exp());
            let drift = -0.5 * vol * vol * (-0.4_f64).exp_m1();
            let adjusted = first * (1. - weight) + weight * second * drift.exp();
            assert!((v.projected_cm_rates[0] / adjusted - 1.).abs() < 3e-15);
            let wedge = (-pre - 0.2).exp() * second * weight * drift.exp_m1();
            if wedge > 0. {
                assert!(
                    (v.convexity_adjustment_pv / wedge - 1.).abs() < 4e-15,
                    "{} vs {wedge}",
                    v.convexity_adjustment_pv
                );
            }
            s.cm_tenor_periods = usize::MAX;
            assert!(
                price_cmcds_market_model(&s, &discount, &credit)
                    .projected_cm_rates
                    .is_empty()
            );
        }
    }
}

#[test]
fn single_name_receiver_has_no_front_end_protection_and_maturity_is_inclusive() {
    let d = Date::from_ymd(2026, 8, 17).unwrap();
    let discount = FlatForwardCurve::new(d, 0.);
    let credit = SurvivalProbabilityCurve::new(d, vec![2.], vec![0.03]);
    let mut spec = CdsSwaptionSpec {
        notional: 1e6,
        strike_spread: 0.08,
        option_expiry: 1.,
        maturity: 2.,
        recovery: 0.4,
        running_spread: 0.,
        vol: 0.2,
        payment_times: vec![2.],
        knocks_out_on_default: true,
        is_payer: false,
    };
    let price = |s: &CdsSwaptionSpec| price_cds_swaption_from_curves(s, &discount, &credit);
    let at_maturity = price(&spec);
    assert!(at_maturity.npv > 0.);
    spec.knocks_out_on_default = false;
    assert_eq!(price(&spec), at_maturity);
    spec.payment_times = vec![spec.maturity.next_up()];
    assert_eq!(price(&spec).risky_annuity, 0.);
    assert_eq!(price(&spec).npv, 0.);
}

#[test]
fn fixed_atm_cds_spread_retains_right_vega_and_its_mixed_derivative() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let [f, k, v] = TapeScope::with_active(|t| [t.input(0.02), t.input(0.02), t.input(0.)]);
    let c = TapeVar::from_f64;
    let price = |strike| {
        black_cds_option_price(
            f,
            strike,
            c(3.),
            v,
            c(1.),
            c(0.),
            c(1.),
            c(0.4),
            c(10.),
            true,
            true,
        )
    };
    let (fixed, independent) = (price(f), price(k));
    let tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&fixed, &[f, v]);
    let scale = 30. / std::f64::consts::TAU.sqrt();
    assert!((g[1] - 0.02 * scale).abs() < 1e-13);
    assert!((h[0][1] - scale).abs() < 1e-13);
    assert_eq!(
        tape.value_grad_and_hessian(&independent, &[f, k, v]).1,
        [30., -30., 0.]
    );
}

#[test]
fn spread_option_prices_keep_currency_scale_through_the_black_tail() {
    for (n, f, k, a, v, expected) in [
        (1e300, 1e-180, 0., 1e-180, 0., 1e-60),
        (1e-300, 1e180, 0., 1e180, 0., 1e60),
        (1e300, 0.01, 0.5, 1., 0.1, 8.784429878635438e-39),
    ] {
        let p = black_cds_option_price(f, k, a, v, 1., 0., 1., 0.4, n, true, true);
        assert!(
            (p / expected - 1_f64).abs() < 2e-13,
            "{p:e} vs {expected:e}"
        );
    }
    let p = black_cds_option_price(0., 1., 1., 0., 1., 1e-200, 1e300, 0., 1e-200, true, false);
    assert!((p / 1e-100 - 1_f64).abs() < 2e-15);
}

#[test]
fn finite_hazard_preserves_survivors_and_all_default_risk() {
    use ql_ad::{Dual2, Real};
    let c = Dual2::<2>::from_value;
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let discount = FlatForwardCurve::new(start, c(0.0));
    let eval = |n, hazard, rho| {
        let curve = SurvivalProbabilityCurve::new(
            start,
            vec![1.0, 2.0],
            vec![Dual2::variable(hazard, 0), c(0.02)],
        );
        price_morini_brigo_credit_index_option(
            &MoriniBrigoIndexOptionSpec {
                notional: c(1e6),
                strike_spread: c(0.2),
                option_expiry: 1.0,
                payment_times: vec![2.0],
                recovery_rate: c(0.4),
                spread_vol: c(0.0),
                num_constituents: n,
                systemic_copula_corr: Dual2::variable(rho, 1),
                is_payer: false,
            },
            &discount,
            &curve,
        )
    };
    let close = |x: f64, expected: f64| {
        assert!((x / expected - 1.).abs() < 2e-12, "{x:e} vs {expected:e}");
    };
    let q = (-40.0_f64).exp();
    let a = -ql_math::inv_norm_cdf_f64(q);
    let independent = eval(2, 40., 0.).no_armageddon_forward_spread;
    close(independent.d1[0], 0.6 * q * 0.02_f64.exp());
    close(independent.d2[0][0], -0.6 * q * 0.02_f64.exp());
    for n in [3, 125] {
        let value = eval(n, 40., 0.);
        let p = value.armageddon_probability;
        let n = n as f64;
        let log_p = (-q).ln_1p();
        assert_eq!(p.val, (n * log_p).exp());
        let dh = n * q * ((n - 1.) * log_p).exp();
        close(p.d1[0], dh);
        close(p.d2[0][0], dh * ((n - 1.) * q / (1. - q) - 1.));
        close(
            p.d1[1],
            n * (n - 1.) / 2. * a.norm_pdf().powi(2) * ((n - 2.) * log_p).exp(),
        );
        let any_survive = -(n * log_p).exp_m1();
        close(
            value.no_armageddon_forward_spread.val,
            0.6 * (any_survive / q * 0.02_f64.exp() - 1.),
        );
        assert_eq!(value.npv.val, 0.);
    }
    // At two names the hazard derivative conditions on one default at
    // the boundary. The correlation derivative is the bivariate density.
    for rho in [0., 0.25, 0.5, 0.75, 0.999999] {
        let p = eval(2, 40., rho).armageddon_probability;
        let k = ((1. - rho) / (1. + rho)).sqrt();
        let dh = 2. * q * (a * k).norm_cdf();
        close(p.d1[0], dh);
        close(
            p.d2[0][0],
            -dh + 2. * q * q * k * (a * k).norm_pdf() / a.norm_pdf(),
        );
        let density = (-a * a / (1. + rho)).exp()
            / (std::f64::consts::TAU * ((1. - rho) * (1. + rho)).sqrt());
        close(p.d1[1], density);
    }
    // Independent integration against the largest of n normal draws.
    // Conditioning on two boundary names gives the curvature from dP/dρ.
    for (n, rho, forward, dh_ratio, dr) in [
        (
            3,
            0.25,
            1.2363624120159467,
            0.9999999999718278,
            1.0974135258386002e-26,
        ),
        (
            3,
            0.75,
            1.2345330846543252,
            0.9988529109031152,
            3.360542736379676e-19,
        ),
        (
            125,
            0.25,
            75.91510041875479,
            0.9999999982537477,
            2.8349754396667915e-23,
        ),
        (
            125,
            0.75,
            73.25331855085496,
            0.9608593482132389,
            3.914875715635119e-16,
        ),
    ] {
        let pool = eval(n, 40., rho);
        let p = pool.armageddon_probability;
        let dh = n as f64 * q * dh_ratio;
        close(pool.no_armageddon_forward_spread.val, forward);
        close(p.d1[0], dh);
        close(p.d1[1], dr);
        close(
            p.d2[0][0],
            -dh + 2. * (1. - rho) * (q / a.norm_pdf()).powi(2) * dr,
        );
    }
    // Plackett's density remains positive when the leading survivor
    // probability is insensitive to correlation.
    let remote = eval(2, 120., 0.50000001);
    close(remote.armageddon_probability.d1[1], 7.755753910070624e-69);
    // With two names, the protected front-end probability is 2 Owen's
    // T(a, sqrt((1-rho)/(1+rho))). Integrate after dividing by survival.
    for (h, rho, forward) in [
        (745., 0., 0.6242416080321069),
        (745., 0.999999, 0.025417951506315584),
        (1000., 0.99, 0.6232900587062632),
    ] {
        let value = eval(2, h, rho);
        close(value.no_armageddon_forward_spread.val, forward);
        assert!(value.no_armageddon_forward_spread.all_lanes_finite());
        let receiver = (0.2 - forward).max(0.) * (1e6_f64.ln() - h - 0.02).exp();
        assert!((value.npv.val - receiver).abs() <= f64::from_bits(1));
    }
    let z = eval(3, 0.0, 0.25).armageddon_probability;
    assert_eq!((z.val, z.d1, z.d2[0][0]), (0.0, [0.0, 0.0], 0.0));
    let indep = eval(2, 0.0, 0.0).armageddon_probability;
    assert_eq!((indep.val, indep.d1), (0.0, [0.0, 0.0]));
    assert!((indep.d2[0][0] - 2.0).abs() < 1e-14);
}

#[test]
fn compact_index_reports_use_the_present_annuity_once() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let r = D::variable(0.08, 0);
    let p = evaluate_pedersen_brigo_cds_index_option_fep_swaption(
        &PedersenBrigoCdsIndexOptionFepSpec {
            current_index_spread_s0: c(0.03),
            strike_spread_k: c(0.03),
            index_running_coupon_c: c(0.03),
            forward_rpv01_annuity_a0: c(4.15),
            spread_volatility_sigma_s: c(0.),
            recovery_rate_r: c(0.4),
            risk_free_rate_rf: r,
            option_expiry_years_te: c(2.),
        },
    );
    let pv = p.cds_index_payer_swaption_pv_pct;
    assert!((pv.val - p.front_end_protection_pv_pct.val).abs() < 3e-15);
    assert!((pv.d1[0] + pv.val).abs() < 3e-15); // midpoint loss paid at t=1
    let mut s = BrigoMoriniCmcdsCreditOptionSpec {
        reset_times: vec![1.],
        forward_cds_spreads: vec![0.01],
        spread_volatility: 0.,
        annuity_convexity_gamma: 0.25,
        flat_par_cds_spread: 0.02,
        option_expiry: 2.,
        option_strike_spread: 0.015,
        risky_pv01_annuity: 4.,
        hazard_rate: 0.01,
        recovery_rate: 0.4,
        risk_free_rate: 0.08,
    };
    let v = evaluate_brigo_morini_cmcds_and_credit_index_option(&s);
    assert!((v.morini_brigo_payer_swaption_pv - 0.02).abs() < 1e-16);
    assert_eq!(
        v.naive_unadjusted_swaption_pv,
        v.morini_brigo_payer_swaption_pv
    );
    s.spread_volatility = 0.2;
    let v = evaluate_brigo_morini_cmcds_and_credit_index_option(&s);
    let adjusted = 0.01 * 0.01f64.exp();
    assert!((v.cmcds_convexity_uplift_bps - (adjusted - 0.01) * 1e4).abs() < 1e-13);
    assert!((v.cmcds_equilibrium_participation_rate * adjusted - 0.02).abs() < 1e-16);
}

#[test]
fn defaultable_range_accrual_counts_each_default_once() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let h = D::variable(0.8, 0);
    for (times, hazards) in [
        (vec![1., 2.], vec![h, c(0.01)]),
        (vec![0.5, 1., 1., 2.], vec![h, h, h, c(0.01)]),
    ] {
        let report = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(
            &SchonbucherDefaultableRangeAccrualCapSpec {
                notional: c(1e6),
                payment_times: times.into_iter().map(c).collect(),
                risk_free_rate: c(0.),
                spread_volatilities: vec![c(0.); hazards.len()],
                initial_hazard_rates: hazards,
                base_recovery_rate: c(0.4),
                spread_cap_strike: c(0.02),
                accrual_spread_lower: c(0.),
                accrual_spread_upper: c(1.),
                range_accrual_coupon_rate: c(0.02),
                recovery_spread_correlation: c(0.),
            },
        );
        let q = (-0.81f64).exp();
        let survival = report.survival_discount_factors.last().unwrap();
        assert!((survival.val - q).abs() < 1e-15 && (survival.d1[0] + q).abs() < 1e-15);
        let loss = report.stochastic_recovery_markdown_pv;
        assert!((loss.val - 6000. * (1. - q)).abs() < 2e-12);
        assert!(
            (loss.d1[0] - 6000. * q).abs() < 2e-12 && (loss.d2[0][0] + 6000. * q).abs() < 2e-12
        );
    }
}

#[test]
fn bilateral_first_default_and_funding_are_grid_invariant() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for rate in [-0.125, 0.03] {
        let k: f64 = rate + 0.125;
        let annuity = if k == 0. { 2. } else { -(-k * 2.).exp_m1() / k };
        for times in [vec![2.], vec![0.25, 1., 2.]] {
            let v = evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(
                &CrepeyBurgardKjaerBilateralFvaSpec {
                    epe_profile: vec![c(10.); times.len()],
                    ene_profile: vec![c(4.); times.len()],
                    time_grid: times.into_iter().map(c).collect(),
                    cpty_hazard_rate: c(0.1),
                    bank_hazard_rate: c(0.025),
                    cpty_recovery_rate: c(0.4),
                    bank_recovery_rate: c(0.2),
                    risk_free_rate: D::variable(rate, 0),
                    liquidity_funding_spread: c(0.01),
                    burgard_kjaer_alpha: c(0.5),
                },
            );
            for (cash, scale) in [
                (v.bilateral_cva, 0.6),
                (v.bilateral_dva, 0.08),
                (v.funding_cost_adjustment_fca, 0.2),
                (v.funding_benefit_adjustment_fba, 0.04),
                (v.total_burgard_kjaer_xva_charge, 0.68),
            ] {
                assert!((cash.val - scale * annuity).abs() < 1e-15);
                if k == 0. {
                    assert!((cash.d1[0] + scale * 2.).abs() < 1e-15);
                    assert!((cash.d2[0][0] - scale * 8. / 3.).abs() < 1e-15);
                }
            }
        }
    }
}

#[test]
fn merton_and_pseudo_firm_claims_share_cash_units_and_hedge() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for scale in [1., 0.001, 1e-120, 1e120] {
        let m = evaluate_merton_kmv_distance_to_default_credit_equity_hedge(
            &MertonKmvDistanceToDefaultHedgeSpec {
                asset_value_v_a: D::variable(100. * scale, 0),
                short_term_debt_std: c(40. * scale),
                long_term_debt_ltd: c(60. * scale),
                physical_asset_drift_mu_a: c(0.05),
                risk_free_rate_r: c(0.03),
                asset_volatility_sigma_a: c(0.3),
                horizon_years_t: c(1.),
            },
        );
        let p = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
            &CulpNozawaVeronesiPseudoFirmCreditSpec {
                asset_spot_value_a0: 100. * scale,
                pseudo_debt_face_value_k: 70. * scale,
                risk_free_rate_r: 0.03,
                left_tail_put_implied_vol_sigma: 0.3,
                maturity_years_t: 1.,
                observed_corporate_spread_bps: 200.,
            },
        );
        let equity = m.merton_equity_value;
        let debt = m.merton_risky_debt_value;
        assert!(((equity.val + debt.val) / scale - 100.).abs() < 1e-12);
        assert!((m.physical_expected_default_freq_edf.val - 0.11398913038798526).abs() < 2e-15);
        assert!((debt.val / scale - 66.78756962817162).abs() < 1e-12);
        assert!((p.pseudo_bond_price / debt.val - 1.).abs() < 1e-14);
        assert!(
            ((p.pseudo_bond_price + p.pseudo_debt_default_put_value) / scale
                - 70. * (-0.03f64).exp())
            .abs()
                < 1e-12
        );
        for bps in [
            p.pseudo_firm_credit_spread_bps,
            m.structural_credit_spread_bps.val,
        ] {
            assert!((bps - 169.782622330293).abs() < 2e-11);
        }
        assert!((debt.d1[0] / equity.d1[0] - m.debt_to_equity_hedge_ratio_delta.val).abs() < 1e-13);
        assert!((debt.d2[0][0] + equity.d2[0][0]).abs() * scale < 1e-14);
    }
}

#[test]
fn recovery_basis_uses_signed_discount_and_actual_hazard() {
    for (r, lambda, rec, t) in [
        (0., 0., 0.4, 5.),
        (-0.02, 0.02, 0.4, 0.05),
        (-0.02, 0.02, 0., 1.),
        (0.03, 0.2, 1., 2.),
        (0., 1e-18, 0.4, 1.),
    ] {
        let d = evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
            &DuffieSingletonRmvRfvBasisSpec {
                risk_free_rate_r: r,
                hazard_rate_lambda: lambda,
                recovery_rate_rec: rec,
                bond_coupon_rate_c: 0.05,
                deliverable_recovery_dispersion_sigma_r: 0.,
                maturity_years_t: t,
            },
        );
        let triangle = evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(
            &SchonbucherLandoRecoveryConventionSpec {
                par_amount: 1.,
                risk_free_rate: r,
                hazard_rate_lambda: lambda,
                recovery_rate: rec,
                coupon_rate: 0.05,
                maturity_years: t,
            },
        );
        assert!(
            (d.rfv_risky_coupon_bond_price - triangle.rfv_coupon_bond_fair_value).abs() < 3e-15
        );
        assert!(
            (d.rt_zero_coupon_credit_spread * 1e4 - triangle.rt_implied_spread_bps).abs()
                <= 1e-10 * lambda
        );
        assert_eq!(d.rmv_credit_spread, lambda * (1. - rec));
        assert_eq!(d.mod_r_restructuring_cds_basis_bps, 0.);
        assert!(
            (d.rfv_minus_rmv_bond_price_basis_pts
                - (d.rfv_risky_coupon_bond_price - d.rmv_risky_coupon_bond_price) * 100.)
                .abs()
                < 4e-14
        );
    }
}

#[test]
fn carr_wu_implied_vol_reprices_the_default_and_surviving_claims() {
    use ql_ad::{Dual2, Real};
    type D = Dual2<1>;
    let c = D::from_value;
    for m in [0.5, 0.8, 1.2] {
        let hazard = D::variable(0.024, 0);
        let v = evaluate_carr_wu_joint_stock_option_cds_valuation(&CarrWuJointOptionCdsSpec {
            diffusive_equity_volatility: c(0.3),
            default_arrival_intensity: hazard,
            hazard_variance_co_movement: c(0.45),
            put_moneyness_ratio: c(m),
            bond_recovery_rate: c(0.4),
            maturity_years: c(1.),
        });
        let df = c((-0.035f64).exp());
        let q = (-(hazard + 0.45 * 0.09)).exp();
        let put = ql_vol::black76_price(
            c(1.) / df,
            c(m),
            v.default_adjusted_put_implied_vol,
            c(1.),
            df,
            false,
        );
        let live = ql_vol::black76_price(c(1.) / (df * q), c(m), c(0.3), c(1.), df * q, false);
        let err = put - (v.jump_to_default_put_floor + live);
        assert!(put.val >= v.jump_to_default_put_floor.val);
        assert!(
            err.val.abs() < 1e-14 && err.d1[0].abs() < 1e-13 && err.d2[0][0].abs() < 1e-12,
            "{err:?}"
        );
    }
}

#[test]
fn cir_reports_keep_deterministic_survival_and_no_correlation_on_a_fixed_leg() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for k in [0., 0.1, 500.] {
        for y in [0., 1e-20, 0.02] {
            let hazard = D::variable(y, 0);
            let legacy = evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
                &BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                    initial_intensity_y0: hazard,
                    mean_reversion_speed_kappa: c(k),
                    long_run_intensity_theta: hazard,
                    intensity_volatility_sigma: c(0.),
                    deterministic_shift_psi: c(0.),
                    rates_credit_correlation_rho: c(0.7),
                    short_rate_volatility_sigma_r: c(0.1),
                    risk_free_rate_r: c(0.05),
                    recovery_rate_rec: c(0.4),
                    maturity_years_t: c(5.),
                },
            );
            let corr = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
                &BrigoAlfonsiCorrelatedCirCdsSpec {
                    initial_short_rate_r0: c(0.05),
                    initial_default_intensity_lambda0: hazard,
                    intensity_mean_reversion_kappa: c(k),
                    intensity_long_run_theta: hazard,
                    intensity_volatility_sigma_lambda: c(0.),
                    rate_volatility_sigma_r: c(0.),
                    rate_intensity_correlation_rho: c(0.7),
                    loss_given_default_lgd: c(0.6),
                },
            );
            let expected = (-5f64 * y).exp();
            for q in [
                legacy.terminal_cir_survival_probability,
                corr.standalone_cir_survival_probability,
            ] {
                assert!((q.val - expected).abs() < 2e-15);
                assert!((q.d1[0] + 5. * expected).abs() < 1e-14);
                assert!((q.d2[0][0] - 25. * expected).abs() < 1e-13);
            }
            assert_eq!(legacy.credit_rates_correlation_convexity_bps.val, 0.);
            let spread = corr.correlated_ssrd_par_cds_spread_bps;
            assert_eq!(corr.rate_intensity_correlation_correction.val, 1.);
            assert!((spread.val - 6000. * y).abs() <= 1e-10 * y);
            assert!((spread.d1[0] - 6000.).abs() < 1e-10);
            assert!((spread.d2[0][0]).abs() < 1e-9);
            if y > 0. {
                // Four intervals retain their endpoint-average premium convention.
                let legacy_bps = 6000. * 2. * (y * 1.25 / 2.).tanh() / 1.25;
                assert!(
                    (legacy.uncorrelated_cds_fair_spread_bps.val / legacy_bps - 1.).abs() < 1e-13
                );
            }
        }
    }
}

#[test]
fn frozen_rate_cir_uses_the_default_density_and_refuses_negative_conditional_loss() {
    let mut spec = BrigoAlfonsiCorrelatedCirCdsSpec {
        initial_short_rate_r0: 0.05,
        initial_default_intensity_lambda0: 0.022,
        intensity_mean_reversion_kappa: 0.65,
        intensity_long_run_theta: 0.028,
        intensity_volatility_sigma_lambda: 0.18,
        rate_volatility_sigma_r: 0.08,
        rate_intensity_correlation_rho: -0.35,
        loss_given_default_lgd: 0.6,
    };
    // 60-digit CIR A/B and 80-point integration of discounted survival and hazard.
    for (k, sigma, rho, annuity, spread, q, mult) in [
        (
            0.65,
            0.18,
            -0.35,
            4.172890867960891,
            154.40492286093428,
            0.8794342560709244,
            0.997297456454419,
        ),
        (
            500.,
            0.10,
            -0.35,
            4.146467133748739,
            167.98263729403234,
            0.8693686701927876,
            0.9999976783660847,
        ),
        (
            0.10,
            0.18,
            0.5,
            4.214831866617242,
            124.39473387491282,
            0.8986513486246587,
            1.0083437944236175,
        ),
    ] {
        spec.intensity_mean_reversion_kappa = k;
        spec.intensity_volatility_sigma_lambda = sigma;
        spec.rate_intensity_correlation_rho = rho;
        let v = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(&spec);
        assert!((v.standalone_cir_survival_probability - q).abs() < 2e-15);
        assert!((v.rate_intensity_correlation_correction - mult).abs() < 2e-15);
        assert!((v.correlated_risky_rpv01_annuity - annuity).abs() < 4e-13);
        assert!(
            (v.correlated_ssrd_par_cds_spread_bps - spread).abs() < 2e-10,
            "{v:?}"
        );
    }
    spec.initial_default_intensity_lambda0 = 0.0001;
    spec.intensity_long_run_theta = 0.0001;
    spec.rate_volatility_sigma_r = 1.;
    spec.intensity_volatility_sigma_lambda = 0.5;
    spec.rate_intensity_correlation_rho = 0.8;
    let v = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(&spec);
    assert!(v.correlated_ssrd_par_cds_spread_bps.is_nan());
}

#[test]
fn seller_common_shock_is_feasible_and_limits_reprice_clean_protection() {
    let quote = |reference, seller, rho, recovery, vol| {
        evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&HullBrigoWwrCdsSpec {
            reference_entity_hazard_lambda_ref: reference,
            protection_seller_hazard_lambda_cp: seller,
            default_correlation_rho_wwr: rho,
            reference_recovery_rate_r_ref: 0.4,
            counterparty_recovery_rate_r_cp: recovery,
            cds_spread_volatility_sigma_s: vol,
            risk_free_rate_r: 0.035,
            maturity_years_t: 5.,
        })
    };
    let bad = quote(0.01, 0.2, 0.9, 0.4, 0.2);
    assert!(bad.systemic_joint_default_intensity.is_nan());
    assert!(bad.wrong_way_adjusted_cds_par_spread.is_nan());
    for v in [
        quote(0.024, 0., 0., 0.35, 0.42),
        quote(0.024, 0.016, 0.45, 1., 0.42),
        quote(0.024, 0.016, 0., 0.35, 0.),
    ] {
        assert_eq!(
            v.clean_risk_free_cds_spread,
            v.wrong_way_adjusted_cds_par_spread
        );
        assert_eq!(v.wrong_way_cva_spread_haircut, 0.);
    }
    // With no seller-only shock, the common default claim pays just seller recovery.
    let all = quote(0.02, 0.02, 1., 0.35, 0.42);
    assert!((all.wrong_way_adjusted_cds_par_spread - 0.02 * 0.6 * 0.35).abs() < 2e-16);
    // Independent 144-point integration of the original positive-exposure call.
    for (rho, expected) in [(0.45, 0.010968406625860204), (0., 0.014332548235119008)] {
        let v = quote(0.024, 0.016, rho, 0.35, 0.42);
        assert!(
            (v.wrong_way_adjusted_cds_par_spread - expected).abs() < 5e-14,
            "{v:?}"
        );
    }
}

#[test]
fn heterogeneous_credit_reduces_to_one_firm_and_keeps_a_signed_wedge() {
    let report = |l, sigma, dispersion, sharpe, loss| {
        evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
            &FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: l,
                mean_asset_volatility: sigma,
                cross_sectional_dd_dispersion: dispersion,
                asset_sharpe_ratio: sharpe,
                loss_given_default: loss,
                maturity_years: 5.,
            },
        )
    };
    for l in [0.1, 0.34] {
        let v = report(l, 0.2, 0., 0., 0.6);
        assert_eq!(v.heterogeneity_jensen_wedge_bps, 0.);
        assert_eq!(
            v.representative_firm_spread_bps,
            v.heterogeneous_cohort_spread_bps
        );
        assert_eq!(v.risk_neutral_default_multiplier, 1.);
    }
    // Independent Gaussian integration of the reflection formula, including
    // names initially through the barrier. Leverage is held fixed in mean.
    for (v, spread, wedge, ratio) in [
        (
            report(0.34, 0.23, 0.62, 0.28, 0.55),
            69.28165908225346,
            29.355605870242734,
            2.636503793861105,
        ),
        (
            report(0.9, 0.5, 0.9, 0.28, 0.6),
            857.7857609109172,
            -761.3622598778305,
            1.1933518727310004,
        ),
    ] {
        assert!(
            (v.heterogeneous_cohort_spread_bps - spread).abs() < 2e-11,
            "{v:?}"
        );
        assert!((v.heterogeneity_jensen_wedge_bps - wedge).abs() < 2e-11);
        assert!((v.risk_neutral_default_multiplier - ratio).abs() < 2e-12);
    }
}

#[test]
fn carr_wu_transmission_has_the_zero_hazard_vega_limit() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for h in [0., 1e-20, 1e-12] {
        let v = evaluate_carr_wu_joint_stock_option_cds_valuation(&CarrWuJointOptionCdsSpec {
            diffusive_equity_volatility: c(0.3),
            default_arrival_intensity: D::variable(h, 0),
            hazard_variance_co_movement: c(0.),
            put_moneyness_ratio: c(0.8),
            bond_recovery_rate: c(0.4),
            maturity_years: c(1.),
        });
        // At zero hazard the secant is the IV derivative. Its derivative
        // is half the second derivative of the IV.
        let beta = v.put_skew_to_cds_transmission;
        let iv = v.default_adjusted_put_implied_vol;
        assert!((beta.val - 2.4561515345329723).abs() < 2e-11, "{beta:?}");
        assert!((beta.val - iv.d1[0]).abs() < 2e-11);
        assert!(
            (beta.d1[0] - iv.d2[0][0] * 0.5).abs() < 1e-8,
            "{beta:?} {iv:?}"
        );
    }
}

#[test]
fn survival_underflow_preserves_a_representable_credit_spread_and_cohort_ratio() {
    // At equal spot and discounted face and width 100, the debt is 2 Φ(−50).
    let debt = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
        &CulpNozawaVeronesiPseudoFirmCreditSpec {
            asset_spot_value_a0: 1.,
            pseudo_debt_face_value_k: 1.,
            risk_free_rate_r: 0.,
            left_tail_put_implied_vol_sigma: 100.,
            maturity_years_t: 1.,
            observed_corporate_spread_bps: 200.,
        },
    );
    let bps = -(std::f64::consts::LN_2 + ql_math::normal_log_cdf(-50.)) * 1e4;
    assert!((debt.pseudo_firm_credit_spread_bps / bps - 1.).abs() < 1e-14);
    let fs = evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
        &FeldhutterSchaeferCreditSpreadSpec {
            mean_leverage_ratio: (-1f64).exp(),
            mean_asset_volatility: 0.02,
            cross_sectional_dd_dispersion: 0.,
            asset_sharpe_ratio: 0.,
            loss_given_default: 0.6,
            maturity_years: 1.,
        },
    );
    assert_eq!(fs.risk_neutral_default_multiplier, 1.);
}

#[test]
fn par_coupon_haircut_risk_matches_reverse_mode_and_a_fresh_solve() {
    use ql_ad::{Dual2, Real, TapeScope};
    fn quote<T: Real>(rho: T) -> T {
        let c = T::from_f64;
        evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&HullBrigoWwrCdsSpec {
            reference_entity_hazard_lambda_ref: c(0.024),
            protection_seller_hazard_lambda_cp: c(0.016),
            default_correlation_rho_wwr: rho,
            reference_recovery_rate_r_ref: c(0.4),
            counterparty_recovery_rate_r_cp: c(0.35),
            cds_spread_volatility_sigma_s: c(0.42),
            risk_free_rate_r: c(0.035),
            maturity_years_t: c(5.),
        })
        .wrong_way_adjusted_cds_par_spread
    }
    let rho = 0.45;
    let mark = quote(Dual2::<1>::variable(rho, 0));
    let h = 1e-4;
    let risk = (quote(rho + h) - quote(rho - h)) / (2. * h);
    assert!((mark.d1[0] - risk).abs() < 5e-11);
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(rho));
    let y = quote(x);
    let tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&y, &[x]);
    assert!((g[0] - mark.d1[0]).abs() < 2e-14);
    assert!((h[0][0] - mark.d2[0][0]).abs() < 2e-14);
}

#[test]
fn single_shock_attribution_has_no_implicit_variance_or_loading_floor() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    for scale in [1e-200, 1., 1e200] {
        let v = evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
            &CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
                firm_leverage_change_dl: c(0.01 * scale),
                treasury_rate_change_dr: c(0.),
                yield_curve_slope_change_dslope: c(0.),
                vix_volatility_change_dvix: c(0.),
                equity_jump_skew_change_djump: c(0.),
                latent_common_credit_factor_f_cdgm: c(0.001 * scale),
                latent_factor_loading_beta_cdgm: D::variable(0.05, 0),
            },
        );
        let share = v.latent_common_factor_dominance_share;
        assert!((v.latent_common_factor_spread_change_bps.val / scale - 0.5).abs() < 2e-15);
        assert!((share.val - 0.25 / (0.25 + 3.2 * 3.2)).abs() < 2e-15);
        assert!((share.d1[0] - 40. * share.val * (1. - share.val)).abs() < 2e-14);
    }
    let aug =
        evaluate_augustin_sovereign_cds_global_local_slope(&AugustinSovereignCdsTermSlopeSpec {
            global_financial_variance: 0.,
            domestic_fiscal_distress_intensity: 0.018,
            domestic_reversion_speed_kappa: 0.,
            global_risk_premium_loading: 0.42,
            sovereign_loss_given_default: 0.55,
        });
    assert_eq!(aug.global_factor_variance_share, 0.);
    assert_eq!(aug.sovereign_cds_10y_1y_slope_bps, 0.);
    assert!((aug.long_10y_sovereign_cds_bps - 99.).abs() < 1e-13);
}

#[test]
fn basis_and_lead_lag_reports_honor_actual_costs_and_missing_equity_loadings() {
    let v = evaluate_buhler_trapp_bond_cds_liquidity_basis(&BuhlerTrappBondCdsLiquidityBasisSpec {
        fundamental_default_intensity_bps: 200.,
        bond_illiquidity_spread_bps: 10.,
        cds_illiquidity_premium_bps: 10.,
        ctd_recovery_dispersion: 0.1,
        counterparty_default_correlation: 0.2,
    });
    assert_eq!(v.liquidity_wedge_basis_share, 0.);
    assert!((v.cds_minus_bond_basis_bps - 1.2).abs() < 1e-13);
    for ret in [0., -0.045] {
        let hp = evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(
            &HilscherPolletWilsonLeadLagSpec {
                equity_return_shock: ret,
                structural_cds_equity_elasticity: -4.2,
                cds_bid_ask_cost_bps: 0.2,
                equity_bid_ask_cost_bps: 1.,
                credit_event_news_intensity: 1.35,
            },
        );
        let move_bps = hp.delayed_lead_lag_cds_change_bps;
        assert!((hp.net_cds_trading_edge_bps - (move_bps.abs() - 0.2)).abs() < 1e-15);
        assert!((move_bps + hp.contemporaneous_cds_change_bps + 420. * ret * 1.27).abs() < 1e-13);
    }
    for scale in [1., 1e-4] {
        let fp = evaluate_forte_pena_stock_implied_cds_price_discovery(
            &FortePenaStockCdsDiscoverySpec {
                stock_implied_credit_spread_bps: 148. * scale,
                observed_cds_spread_bps: 132. * scale,
                cash_bond_credit_spread_bps: 156. * scale,
                cds_error_correction_speed: 0.34,
                bond_error_correction_speed: 0.52,
            },
        );
        assert!(fp.stock_market_discovery_share.is_nan());
        assert!((fp.cds_over_bond_leadership_share - 0.52 / 0.86).abs() < 1e-15);
        assert!((fp.vecm_adjusted_cds_spread_bps / scale - 139.312).abs() < 1e-12);
    }
}

#[test]
fn deterministic_cir_shift_can_cancel_the_entire_intensity() {
    let report = |shift| {
        evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
            &BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                initial_intensity_y0: 0.02,
                mean_reversion_speed_kappa: 0.5,
                long_run_intensity_theta: 0.02,
                intensity_volatility_sigma: 0.,
                deterministic_shift_psi: shift,
                rates_credit_correlation_rho: 0.7,
                short_rate_volatility_sigma_r: 0.,
                risk_free_rate_r: 0.05,
                recovery_rate_rec: 0.4,
                maturity_years_t: 5.,
            },
        )
    };
    let zero = report(-0.02);
    assert_eq!(zero.terminal_cir_survival_probability, 1.);
    assert_eq!(zero.correlated_ssrd_cds_fair_spread_bps, 0.);
    let invalid = report(-0.03);
    assert!(invalid.terminal_cir_survival_probability.is_nan());
    assert!(invalid.default_protection_leg_pv.is_nan());
}

#[test]
fn cohort_reflection_keeps_the_probability_ratio_through_tail_underflow() {
    let quote = |x: f64, s, a| {
        evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
            &FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: (-0.2f64 * x).exp(),
                mean_asset_volatility: 0.2,
                cross_sectional_dd_dispersion: s,
                asset_sharpe_ratio: a,
                loss_given_default: 0.6,
                maturity_years: 1.,
            },
        )
        .risk_neutral_default_multiplier
    };
    // Reflection principle at 37σ and independent 256-node Gaussian integration.
    assert!((quote(37., 0., 2.) / 1.0118460991841954e33 - 1.).abs() < 1e-12);
    assert!((quote(78., 1.2, 0.5) / 9_387_104.305855 - 1.).abs() < 1e-12);
    assert!((quote(2., 4., 10.) - 1.3026519808062935).abs() < 2e-13);
    assert!(quote(2., -0.1, 0.2).is_nan());
}

#[test]
fn bucket_profiles_require_aligned_finite_inputs_without_synthetic_periods() {
    let v = SchonbucherDefaultableRangeAccrualCapSpec {
        notional: 1e6,
        payment_times: vec![1., 2.],
        risk_free_rate: -0.02,
        initial_hazard_rates: vec![0.05, 0.1],
        base_recovery_rate: 0.4,
        spread_volatilities: vec![0.2, 0.],
        spread_cap_strike: 0.02,
        accrual_spread_lower: 0.,
        accrual_spread_upper: 1.,
        range_accrual_coupon_rate: 0.02,
        recovery_spread_correlation: 0.4,
    };
    let price = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap;
    assert!(price(&v).credit_spread_cap_npv > 0.);
    for bad in [
        SchonbucherDefaultableRangeAccrualCapSpec {
            payment_times: vec![2., 1.],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            initial_hazard_rates: vec![0.05],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            initial_hazard_rates: vec![0.05, f64::NAN],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            spread_volatilities: vec![],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            spread_volatilities: vec![0.2],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            spread_volatilities: vec![0.2, -0.1],
            ..v.clone()
        },
        SchonbucherDefaultableRangeAccrualCapSpec {
            base_recovery_rate: 1.2,
            ..v.clone()
        },
    ] {
        let p = price(&bad);
        assert!(p.forward_credit_spreads.is_empty() && p.survival_discount_factors.is_empty());
        assert!(p.credit_spread_cap_npv.is_nan() && p.defaultable_range_accrual_note_npv.is_nan());
    }
    let mut x = CrepeyBurgardKjaerBilateralFvaSpec {
        time_grid: vec![1., 2.],
        epe_profile: vec![0., 1000000.],
        ene_profile: vec![0.],
        cpty_hazard_rate: 0.1,
        bank_hazard_rate: 0.,
        cpty_recovery_rate: 0.4,
        bank_recovery_rate: 0.4,
        risk_free_rate: 0.,
        liquidity_funding_spread: 0.,
        burgard_kjaer_alpha: 0.,
    };
    let cva = |s: &CrepeyBurgardKjaerBilateralFvaSpec| {
        evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(s).bilateral_cva
    };
    assert!(cva(&x).is_nan());
    x.ene_profile.push(0.);
    assert!(cva(&x) > 0.);
    x.time_grid.reverse();
    assert!(cva(&x).is_nan());
    x.time_grid.reverse();
    x.cpty_hazard_rate = -0.1;
    assert!(cva(&x).is_nan());
}

#[test]
fn curve_swaptions_filter_dates_without_reordering_or_reweighting_the_trade() {
    let date = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = FlatForwardCurve::new(date, -0.02);
    let curve = SurvivalProbabilityCurve::new(date, vec![4.], vec![0.1]);
    let mut s = CdsSwaptionSpec {
        notional: 1e6,
        running_spread: 0.01,
        strike_spread: 0.01,
        option_expiry: 1.,
        maturity: 3.,
        payment_times: vec![2., 3.],
        recovery: 0.4,
        vol: 0.3,
        is_payer: true,
        knocks_out_on_default: false,
    };
    let price = |spec: &CdsSwaptionSpec| price_cds_swaption_from_curves(spec, &discount, &curve);
    let original = price(&s);
    s.payment_times = vec![0.5, 1., 2., 2., 3., 4.];
    assert_eq!(price(&s), original);
    s.notional = -s.notional;
    assert_eq!(price(&s).npv, -original.npv);
    for times in [vec![3., 2., 3.], vec![1., f64::NAN, 3.], vec![]] {
        s.payment_times = times;
        assert!(price(&s).npv.is_nan());
    }
    let mut i = IndexCdsSwaptionSpec {
        notional: 1e6,
        index_coupon: 0.01,
        strike_spread: 0.01,
        option_expiry: 1.,
        maturity: 3.,
        payment_times: vec![2., 3.],
        constituent_weights: vec![1., 1.],
        constituent_recoveries: vec![0.4, 0.2],
        vol: 0.3,
        is_payer: true,
        include_fep: true,
    };
    let curves = [curve.clone(), curve];
    let price =
        |spec: &IndexCdsSwaptionSpec| price_index_cds_swaption(spec, &discount, &curves).npv;
    let base = price(&i);
    i.notional = -i.notional;
    assert_eq!(price(&i), -base);
    i.constituent_weights[1] = -0.5;
    assert!(price(&i).is_nan());
    i.constituent_weights[1] = 1.;
    i.constituent_recoveries.pop();
    assert!(price(&i).is_nan());
}

#[test]
fn compact_reports_do_not_substitute_tenors_annuity_or_missing_spreads() {
    let mut v = BrigoMoriniCmcdsCreditOptionSpec {
        reset_times: vec![1., 2.],
        forward_cds_spreads: vec![0.01],
        spread_volatility: 0.2,
        annuity_convexity_gamma: 0.25,
        flat_par_cds_spread: 0.02,
        option_expiry: 1.,
        option_strike_spread: 0.02,
        risky_pv01_annuity: 4.,
        hazard_rate: 0.01,
        recovery_rate: 0.4,
        risk_free_rate: -0.01,
    };
    let bad = evaluate_brigo_morini_cmcds_and_credit_index_option(&v);
    assert!(bad.cmcds_convexity_uplift_bps.is_nan());
    assert!(bad.morini_brigo_payer_swaption_pv.is_finite());
    v.forward_cds_spreads.push(0.01);
    v.risky_pv01_annuity = 0.;
    let bad = evaluate_brigo_morini_cmcds_and_credit_index_option(&v);
    assert!(bad.cmcds_convexity_uplift_bps.is_finite());
    assert!(
        bad.fep_adjusted_forward_spread.is_nan() && bad.morini_brigo_payer_swaption_pv.is_nan()
    );
    let bad = evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(
        &SchonbucherJamshidianCdsSwaptionSpec {
            notional_n: 1e6,
            short_term_hazard_rate_lambda0: 0.01,
            forward_hazard_rate_lambda_fwd: 0.03,
            strike_spread_k: 0.01,
            spread_volatility_sigma_s: 0.2,
            recovery_rate_rec: 0.4,
            risk_free_rate_r: 0.,
            option_expiry_years_ta: 2.,
            cds_maturity_years_tb: 1.,
        },
    );
    assert!(bad.forward_risky_annuity_rpv01.is_nan() && bad.knockout_payer_swaption_pv.is_nan());
}

#[test]
fn signed_deterministic_cir_discount_and_unsupported_stochastic_rate_domain() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let quote = |sr| {
        evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
            &BrigoAlfonsiCorrelatedCirCdsSpec {
                initial_short_rate_r0: D::variable(-0.02, 0),
                initial_default_intensity_lambda0: c(0.02),
                intensity_mean_reversion_kappa: c(0.5),
                intensity_long_run_theta: c(0.02),
                intensity_volatility_sigma_lambda: c(0.),
                rate_volatility_sigma_r: c(sr),
                rate_intensity_correlation_rho: c(0.7),
                loss_given_default_lgd: c(0.6),
            },
        )
    };
    let y = quote(0.);
    let a = y.correlated_risky_rpv01_annuity;
    assert!(
        (a.val - 5.).abs() < 1e-13
            && (a.d1[0] + 12.5).abs() < 2e-13
            && (a.d2[0][0] - 125. / 3.).abs() < 1e-12
    );
    let x = quote(0.08);
    assert_eq!(
        x.standalone_cir_survival_probability,
        y.standalone_cir_survival_probability
    );
    assert!(
        x.correlated_risky_rpv01_annuity.val.is_nan()
            && x.correlated_ssrd_par_cds_spread_bps.val.is_nan()
    );
}

#[test]
fn rejected_profile_keeps_reverse_tape_and_checks_every_input_lane() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(0.05));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|g| g.len());
    let p = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(
        &SchonbucherDefaultableRangeAccrualCapSpec {
            notional: c(1e6),
            payment_times: vec![c(1.)],
            risk_free_rate: c(0.),
            initial_hazard_rates: vec![x],
            base_recovery_rate: c(0.4),
            spread_volatilities: vec![],
            spread_cap_strike: c(0.02),
            accrual_spread_lower: c(0.),
            accrual_spread_upper: c(1.),
            range_accrual_coupon_rate: c(0.02),
            recovery_spread_correlation: c(0.),
        },
    );
    assert!(p.credit_spread_cap_npv.val().is_nan());
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let value = x * x;
    let tape = guard.stop().unwrap();
    let (_, d, h) = tape.value_grad_and_hessian(&value, &[x]);
    assert_eq!((d[0], h[0][0]), (0.1, 2.));
    let c = Dual2::<1>::from_value;
    let mut vol = c(0.2);
    vol.d2[0][0] = f64::INFINITY;
    let pv = black_cds_option_price(
        c(0.02),
        c(0.01),
        c(3.),
        vol,
        c(1.),
        c(0.),
        c(1.),
        c(0.4),
        c(10.),
        true,
        true,
    );
    assert!(pv.val.is_nan());
}

#[test]
fn zero_or_missing_reference_spreads_are_distinct() {
    let cm = |s| {
        evaluate_brigo_morini_constant_maturity_cds_convexity(&BrigoMoriniCmcdsSpec {
            notional_n: 1e6,
            forward_reference_cds_spread_s0: s,
            reference_cds_tenor_tau_cm: 2.,
            cds_spread_volatility_sigma_s: 0.2,
            survival_hazard_rate_lambda: 0.,
            loss_given_default_lgd: 0.6,
            cmcds_cap_strike_k: 0.1,
            risk_free_rate_r: 0.03,
            contract_maturity_years_t: 5.,
        })
    };
    let zero = cm(0.);
    assert_eq!(zero.unadjusted_cmcds_floating_leg_pv, 0.);
    assert_eq!(zero.capped_cmcds_floating_leg_pv, 0.);
    assert!(cm(f64::NAN).fair_cmcds_participation_rate.is_nan());
    let bad = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
        hazard_rate_lambda: 0.,
        recovery_rate: 0.4,
        risk_free_rate: -0.01,
        option_expiry_te: 1.,
        swap_tenor_tm: 2.,
        strike_spread_k: 0.01,
        spread_lognormal_vol_sigma: f64::NAN,
    });
    assert_eq!(bad.front_end_protection_pv, 0.);
    assert!(bad.knockout_payer_swaption_bps.is_nan() && bad.receiver_swaption_bps.is_nan());
}

#[test]
fn strike_reduction_settles_residual_fep_at_zero_strike_or_expiry() {
    for (expiry, k) in [(0., 0.), (0., 0.1), (0.5, 0.), (0.5, 0.1)] {
        let v = evaluate_rutkowski_armstrong_credit_default_swaption_fep(
            &RutkowskiArmstrongCdsSwaptionFepSpec {
                forward_cds_spread_bps: 100.,
                strike_spread_bps: k,
                spread_volatility: 0.,
                option_expiry_years: expiry,
                forward_risky_annuity: 4.,
                loss_given_default: 1.,
            },
        );
        let fep = -10000. * (-0.01f64 * expiry).exp_m1() * (-0.04 * expiry).exp();
        assert!((v.front_end_protection_value_bps - fep).abs() < 2e-14);
        assert!(v.fep_adjusted_strike_bps >= 0. && v.fep_adjusted_strike_bps <= k);
        assert!(
            (v.total_fep_payer_swaption_bps - v.knockout_payer_swaption_bps - fep).abs() < 1e-13
        );
    }
}

#[test]
fn reset_grids_require_positive_tenors_while_index_payments_are_filtered() {
    let date = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = FlatForwardCurve::new(date, 0.);
    let credit = SurvivalProbabilityCurve::new(date, vec![4.], vec![0.05]);
    let mut m = CmCdsMarketModelSpec {
        notional: -1e6,
        grid_times: vec![0., 1., 2., 3.],
        start_idx: 1,
        end_idx: 2,
        cm_tenor_periods: 1,
        participation_rate: 1.,
        lgd: 0.6,
        forward_cds_vols: vec![0.; 3],
        forward_cds_corr: 0.,
    };
    let cm = |s: &CmCdsMarketModelSpec| price_cmcds_market_model(s, &discount, &credit);
    assert!(cm(&m).protection_leg_pv < 0.);
    m.grid_times[3] = 2.;
    assert!(cm(&m).seller_npv.is_nan() && cm(&m).projected_cm_rates.is_empty());
    m.grid_times[3] = 3.;
    m.forward_cds_vols.pop();
    assert!(cm(&m).seller_npv.is_nan());

    let mut s = MoriniBrigoIndexOptionSpec {
        notional: 1e6,
        strike_spread: 0.01,
        option_expiry: 1.,
        payment_times: vec![2., 3.],
        recovery_rate: 0.4,
        spread_vol: 0.3,
        num_constituents: 3,
        systemic_copula_corr: 0.25,
        is_payer: true,
    };
    let price = |spec: &MoriniBrigoIndexOptionSpec| {
        price_morini_brigo_credit_index_option(spec, &discount, &credit)
    };
    let forward = price(&s);
    s.payment_times = vec![0.5, 1., 2., 2., 3.];
    assert_eq!(price(&s), forward);
    s.notional = -s.notional;
    assert_eq!(price(&s).npv, -forward.npv);
    s.payment_times = vec![3., 2.];
    assert!(price(&s).risky_annuity.is_nan());
    s.payment_times = vec![2., 3.];
    s.num_constituents = 0;
    assert!(price(&s).armageddon_probability.is_nan());
}

#[test]
fn unavailable_rates_and_barriers_leave_independent_marks_intact() {
    let v = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
        hazard_rate_lambda: 0.02,
        recovery_rate: 0.4,
        risk_free_rate: f64::INFINITY,
        option_expiry_te: 1.,
        swap_tenor_tm: 2.,
        strike_spread_k: 0.01,
        spread_lognormal_vol_sigma: 0.4,
    });
    assert_eq!(v.knockout_forward_cds_spread, 0.012);
    assert!(v.forward_risky_annuity_rpv01.is_nan() && v.front_end_protection_pv.is_nan());
    assert!(v.fep_adjusted_forward_spread.is_nan() && v.non_knockout_payer_swaption_bps.is_nan());
    let mut s = SchonbucherDefaultableRangeAccrualCapSpec {
        notional: -1.,
        payment_times: vec![1.],
        risk_free_rate: -0.02,
        initial_hazard_rates: vec![0.02],
        base_recovery_rate: 0.4,
        spread_volatilities: vec![0.],
        spread_cap_strike: 0.01,
        accrual_spread_lower: 0.02,
        accrual_spread_upper: 0.01,
        range_accrual_coupon_rate: 0.02,
        recovery_spread_correlation: 0.,
    };
    let price = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap;
    let v = price(&s);
    assert_eq!(v.credit_spread_cap_npv, -0.002);
    assert!(v.defaultable_range_accrual_note_npv.is_nan());
    s.accrual_spread_lower = s.accrual_spread_upper;
    assert_eq!(price(&s).defaultable_range_accrual_note_npv, 0.);
}

#[test]
fn nearly_total_credit_loss_and_short_annuity_keep_their_one_bp_changes() {
    use ql_ad::Dual2;
    fn value(s: f64, r: f64, c: f64, rec: f64, t: f64) -> OKaneIsdaStandardCdsUpfrontReport {
        evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
            notional_amount: 1e6,
            market_par_spread_s: s,
            standard_running_coupon_c: c,
            recovery_rate_r: rec,
            ois_zero_rate_r: r,
            maturity_years_t: t,
            accrued_fraction_alpha: 0.,
        })
    }
    let rec = 0.99;
    let v = value(0.1, 0., 0., rec, 5.);
    let jtd = 1e6 * (1. - rec) * (-0.5 / (1. - rec)).exp();
    let cs01 = jtd * (-(-0.0005 / (1. - rec)).exp_m1());
    assert!((v.jump_to_default_jtd_exposure / jtd - 1.).abs() < 1e-14);
    assert!((v.credit_cs01_per_bp / cs01 - 1.).abs() < 1e-14);
    let v = value(0.01, -0.01, 0.005, 0.5, 1e-14);
    let ir01 = -1e6 * 0.005 * 1e-4 * 1e-28 / 2.;
    assert!((v.interest_rate_ir01_per_bp / ir01 - 1.).abs() < 2e-15);

    let d = Dual2::<1>::from_value;
    let (s, c, lgd, bp, t) = (0.01_f64, 0.005, 0.5, 1e-4, 1e-14);
    let v = evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
        notional_amount: d(1e6),
        market_par_spread_s: d(s),
        standard_running_coupon_c: d(c),
        recovery_rate_r: Dual2::variable(0.5, 0),
        ois_zero_rate_r: d(-0.01),
        maturity_years_t: d(t),
        accrued_fraction_alpha: d(0.),
    });
    let cs01_d1 = -1e6 * bp * (2. * s + bp - c) * t * t / (2. * lgd * lgd);
    let cs01_d2 = -1e6 * bp * (2. * s + bp - c) * t * t / (lgd * lgd * lgd);
    assert!((v.credit_cs01_per_bp.d1[0] / cs01_d1 - 1.).abs() < 1e-12);
    assert!((v.credit_cs01_per_bp.d2[0][0] / cs01_d2 - 1.).abs() < 1e-12);
    let jtd_d1 = -1e6 + 1e6 * (s - c) * s * t * t / (2. * lgd * lgd);
    let jtd_d2 = 1e6 * (s - c) * s * t * t / (lgd * lgd * lgd);
    assert!((v.jump_to_default_jtd_exposure.d1[0] / jtd_d1 - 1.).abs() < 1e-12);
    assert!((v.jump_to_default_jtd_exposure.d2[0][0] / jtd_d2 - 1.).abs() < 1e-12);
    let ir01_d1 = 1e6 * (s - c) * bp * (t * t * t / 3.) * s / (lgd * lgd);
    let ir01_d2 = 1e6 * (s - c) * bp * (2. * t * t * t / 3.) * s / (lgd * lgd * lgd);
    assert!((v.interest_rate_ir01_per_bp.d1[0] / ir01_d1 - 1.).abs() < 1e-11);
    assert!((v.interest_rate_ir01_per_bp.d2[0][0] / ir01_d2 - 1.).abs() < 1e-11);

    // Negative-rate JTD (x < 0 with clean_upfront_frac > 0.5 * lgd): Dual2 & TapeVar vs FD.
    let neg_r =
        evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
            notional_amount: d(1e6),
            market_par_spread_s: d(0.01 + 1e-16),
            standard_running_coupon_c: d(0.01),
            recovery_rate_r: d(0.5),
            ois_zero_rate_r: Dual2::variable(-2.0, 0),
            maturity_years_t: d(25.0),
            accrued_fraction_alpha: d(0.),
        })
        .jump_to_default_jtd_exposure;
    // Exact 80-digit value at IEEE-754 inputs s = 0.01 + 1e-16, c = 0.01, rec = 0.5, r = -2, t = 25.
    let ref_jtd = -1.597_969_752_580_688_8e11;
    assert!(
        (neg_r.val / ref_jtd - 1.).abs() < 1e-13,
        "neg_r.val = {:e}, ref_jtd = {:e}",
        neg_r.val,
        ref_jtd
    );
    let h = 1e-5;
    let jp = value(0.01 + 1e-16, -2.0 + h, 0.01, 0.5, 25.0).jump_to_default_jtd_exposure;
    let jm = value(0.01 + 1e-16, -2.0 - h, 0.01, 0.5, 25.0).jump_to_default_jtd_exposure;
    let fd_d1 = (jp - jm) / (2. * h);
    let fd_d2 = (jp - 2. * neg_r.val + jm) / (h * h);
    assert!((neg_r.d1[0] / fd_d1 - 1.).abs() < 1e-7);
    assert!((neg_r.d2[0][0] / fd_d2 - 1.).abs() < 1e-5);
    {
        use ql_ad::{Real, TapeScope, TapeVar};
        let guard = TapeScope::guard_with_hessian();
        let r_tv = TapeScope::with_active(|tape| tape.input(-2.0));
        let ct = TapeVar::from_f64;
        let out_tv =
            evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: ct(1e6),
                market_par_spread_s: ct(0.01 + 1e-16),
                standard_running_coupon_c: ct(0.01),
                recovery_rate_r: ct(0.5),
                ois_zero_rate_r: r_tv,
                maturity_years_t: ct(25.0),
                accrued_fraction_alpha: ct(0.),
            })
            .jump_to_default_jtd_exposure;
        let (val, grad, hess) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&out_tv, &[r_tv]);
        assert!((val / neg_r.val - 1.).abs() < 1e-14);
        assert!((grad[0] / neg_r.d1[0] - 1.).abs() < 1e-13);
        assert!((hess[0][0] / neg_r.d2[0][0] - 1.).abs() < 1e-12);
    }

    // Continuity across x = (r + lam) * t == 0 where clean_upfront_frac > 0.5 * lgd.
    let j_neg =
        evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
            notional_amount: d(1e6),
            market_par_spread_s: d(0.01),
            standard_running_coupon_c: d(0.0),
            recovery_rate_r: d(0.5),
            ois_zero_rate_r: Dual2::variable(-0.02 - 1e-13, 0),
            maturity_years_t: d(30.0),
            accrued_fraction_alpha: d(0.),
        })
        .jump_to_default_jtd_exposure;
    let j_pos =
        evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
            notional_amount: d(1e6),
            market_par_spread_s: d(0.01),
            standard_running_coupon_c: d(0.0),
            recovery_rate_r: d(0.5),
            ois_zero_rate_r: Dual2::variable(-0.02 + 1e-13, 0),
            maturity_years_t: d(30.0),
            accrued_fraction_alpha: d(0.),
        })
        .jump_to_default_jtd_exposure;
    assert!((j_neg.val - j_pos.val).abs() < 1e-4);
    assert!((j_neg.d1[0] / j_pos.d1[0] - 1.).abs() < 1e-10);
    assert!((j_neg.d2[0][0] / j_pos.d2[0][0] - 1.).abs() < 1e-10);
}

#[test]
fn loss_adjusted_index_exercise_nets_cash_before_rounding_the_two_quotes() {
    // At exercise survival over the next year is exactly one half. With
    // K = 1/2 the forward protection and strike×annuity cancel. A loss of
    // 10⁻²⁰ per unit should still change exercise on 10²⁰ face.
    let date = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = FlatForwardCurve::new(date, 0.);
    let curve =
        SurvivalProbabilityCurve::new(date, vec![1., 2.], vec![1e-20, std::f64::consts::LN_2]);
    for vol in [0., 1e-21] {
        for (coupon, expected) in [(0.5, 0.75), (0., 1.125), (2., -0.375)] {
            for payer in [true, false] {
                let v = price_index_cds_swaption(
                    &IndexCdsSwaptionSpec {
                        notional: -1e20,
                        index_coupon: coupon,
                        strike_spread: 0.5,
                        option_expiry: 1.,
                        maturity: 2.,
                        payment_times: vec![0.5, 1., 2., 3.],
                        constituent_weights: vec![1.],
                        constituent_recoveries: vec![0.25],
                        vol,
                        is_payer: payer,
                        include_fep: true,
                    },
                    &discount,
                    std::slice::from_ref(&curve),
                );
                let intrinsic = if payer { expected } else { -expected };
                assert!((v.npv + f64::max(intrinsic, 0.)).abs() < 5e-15, "{v:?}");
            }
        }
        let v = price_morini_brigo_credit_index_option(
            &MoriniBrigoIndexOptionSpec {
                notional: 1e20,
                strike_spread: 0.5,
                option_expiry: 1.,
                payment_times: vec![2.],
                recovery_rate: 0.5,
                spread_vol: vol,
                num_constituents: 125,
                systemic_copula_corr: 0.,
                is_payer: true,
            },
            &discount,
            &curve,
        );
        assert!(
            (v.npv - 0.5).abs() < 2e-15 && (v.standard_market_npv - 0.5).abs() < 2e-15,
            "{v:?}"
        );
    }
}

#[test]
fn continuous_index_swaption_keeps_front_end_loss_and_zero_hazard_sensitivity() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let price = |rate, strike, expiry, vol| {
        evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
            hazard_rate_lambda: rate,
            recovery_rate: c(0.4),
            risk_free_rate: c(0.),
            option_expiry_te: c(expiry),
            swap_tenor_tm: c(2.),
            strike_spread_k: c(strike),
            spread_lognormal_vol_sigma: c(vol),
        })
    };
    let x = Dual2::variable(0., 0);
    for vol in [0., 0.3] {
        let v = price(x, 0., 1., vol);
        // Knockout pays .6 (Q(1) − Q(3)), non-knockout pays .6 (1 − Q(3)).
        assert_eq!(v.knockout_payer_swaption_bps.d1, [12000.]);
        assert_eq!(v.knockout_payer_swaption_bps.d2, [[-48000.]]);
        assert_eq!(v.receiver_swaption_bps.d1, [0.]);
        assert!((v.non_knockout_payer_swaption_bps.d1[0] - 18000.).abs() < 1e-10);
        let v = price(x, 0.05, 1., vol);
        assert_eq!(v.receiver_swaption_bps.d1, [-14000.]);
        assert!((v.receiver_swaption_bps.d2[0][0] - 52333.333333333336).abs() < 1e-9);
    }
    let v = price(c(0.02), 0.012, 1e-20, 0.);
    assert_eq!(v.knockout_payer_swaption_bps.val, 0.);
    assert!((v.non_knockout_payer_swaption_bps.val / 1.2e-18 - 1.).abs() < 3e-15);
}
