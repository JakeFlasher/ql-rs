use ql_ad::{Dual, Dual2};
use ql_fixed_income::*;

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual:.17e} vs {expected:.17e}"
    );
}

#[test]
fn proportional_hazards_retain_absent_and_rare_terminations() {
    for h in [0., 1e-12] {
        let v = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
            &DengQuigleyVanOrderCompetingRisksMbsSpec {
                baseline_prepayment_hazard: h,
                baseline_default_hazard: 2. * h,
                call_option_moneyness: 0.,
                negative_equity_probability: 0.,
                borrower_heterogeneity_dispersion: 0.,
                pool_age_years: 0.,
            },
        );
        assert_eq!(v.prepayment_hazard_rate, h);
        assert_eq!(v.default_hazard_rate, 2. * h);
        assert_eq!(v.one_year_survival_probability, (-3. * h).exp());
    }
}

#[test]
fn log_logistic_hazard_matches_both_sides_of_the_scale_and_rare_cpr() {
    for (age, shape, scale, expected) in [
        (
            0.1,
            1.05,
            0.01,
            0.0105 * 0.001_f64.powf(0.05) / (1. + 0.001_f64.powf(1.05)),
        ),
        (0.1, 2., 1e-10, 2e-21),
        (2., 1200., 1., 600.),
    ] {
        let v = evaluate_schwartz_torous_proportional_hazards_mbs(
            &SchwartzTorousProportionalHazardsMbsConfig {
                pool_age_years: age,
                refinancing_incentive_spread: 0.,
                burnout_log_balance_ratio: 0.,
                log_logistic_shape_p: shape,
                log_logistic_scale_gamma: scale,
            },
        );
        near(v.baseline_seasoning_hazard, expected, expected * 1e-14);
        near(v.annualized_cpr, -(-expected).exp_m1(), expected * 1e-14);
    }
}

#[test]
fn refinancing_slope_has_correct_center_curvature_and_no_wing_plateau() {
    type J = Dual2<1>;
    let k = J::from_value;
    for (beta, inc) in [(0.1, 0.), (1000., 0.03)] {
        let v = evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
            &GabaixKrishnamurthyVigneronMbsOasSpec {
                mortgage_coupon_wac: J::variable(inc, 0),
                current_refi_rate_r: k(0.),
                prepayment_s_curve_slope_beta: k(beta),
                rate_volatility_sigma_r: k(0.01),
                aggregate_mbs_outstanding_share_w: k(0.5),
                intermediary_risk_aversion_gamma: k(1.),
                pass_through_duration_d0: k(0.1),
                liquidity_hedging_cost_lambda: k(1.),
            },
        );
        let phi = beta / (4. * (0.5 * beta * inc).cosh().powi(2));
        near(v.prepayment_refi_sensitivity_phi.val, phi, phi * 1e-13);
        near(v.mbs_negative_rate_convexity.val, -0.01 * phi, phi * 1e-14);
        if inc == 0. {
            near(
                v.prepayment_refi_sensitivity_phi.d2[0][0],
                -beta.powi(3) / 8.,
                1e-17,
            );
        }
    }
}

#[test]
fn no_friction_terms_do_not_generate_oas_penalties_or_volatility_feedback() {
    let v = evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
        &BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
            coupon_moneyness_m: 0.,
            interest_rate_volatility_sigma_r: 0.,
            prepayment_incentive_slope_gamma: 1.,
            prepayment_risk_smile_factor_xi: 0.,
            dealer_balance_sheet_cost_s_cap: 0.,
            originator_pipeline_markup_s_orig: 0.,
            effective_mbs_duration_d: 2.,
        },
    );
    assert_eq!(v.secondary_tba_yield_spread_bps, 0.);
    assert_eq!(v.primary_secondary_mortgage_spread_bps, 0.);
    let p = evaluate_dunn_spatt_due_on_sale_prepayment_penalty(&DunnSpattMortgageContractingSpec {
        frictionless_par_coupon: 0.035,
        prepayment_penalty_fraction: 0.,
        borrower_mobility_hazard: 0.,
        due_on_sale_strictness: 0.,
        rate_volatility: 0.,
    });
    assert_eq!(p.equilibrium_contract_coupon, 0.035);
    assert_eq!(p.optimal_refinancing_threshold_bps, 0.);
    for share in [0., 1e-20, 0.01] {
        let hedge = evaluate_duarte_mortgage_convexity_hedging_volatility(
            &DuarteMortgageConvexityVolSpec {
                fundamental_rate_volatility_bps: 70.,
                aggregate_mbs_negative_convexity: 1.2,
                active_dealer_hedging_share: share,
                dealer_risk_absorption_friction: 0.5,
                refinancing_cusp_distance: 0.,
            },
        );
        near(
            hedge.swaption_convexity_vol_surcharge_bps,
            70. * 0.55 * 1.2 * 0.5 * share,
            share * 1e-12,
        );
    }
}

#[test]
fn zero_decision_or_burnout_shuts_down_only_that_stanton_channel() {
    for lambda in [0., 1e-20, 0.5] {
        let v = evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
            &StantonHeterogeneousMbsBurnoutSpec {
                refinancing_rate_incentive: 0.02,
                mean_transaction_cost: 0.03,
                transaction_cost_dispersion: 0.,
                decision_arrival_intensity: lambda,
                cumulative_burnout_exposure: 0.,
                exogenous_turnover_hazard: 0.,
            },
        );
        assert_eq!(v.surviving_active_borrower_share, 1.);
        assert_eq!(v.burnout_oas_attenuation_bps, 0.);
        near(
            v.conditional_prepayment_rate,
            -(-lambda).exp_m1(),
            lambda * 1e-15,
        );
    }
    let p =
        evaluate_stanton_rational_prepayment_heterogeneous_mbs(&StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: 0.06,
            current_refinancing_rate: 0.04,
            mean_transaction_cost: 0.05,
            transaction_cost_dispersion: 0.,
            decision_attention_hazard: 0.,
            remaining_maturity_years: 0.,
        });
    assert_eq!(p.refinancing_incentive_ratio, 0.);
    assert_eq!(p.equilibrium_mbs_price, 100.);
    near(p.annualized_cpr, -(-0.06_f64).exp_m1(), 1e-16);
}

#[test]
fn signed_discount_and_cpr_cancel_smoothly_in_the_macro_prepayment_proxy() {
    type J = Dual2<1>;
    let k = J::from_value;
    let v = evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
        &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
            mortgage_coupon_rate: k(0.055),
            refinancing_mortgage_rate: J::variable(-0.06, 0),
            macro_housing_turnover_factor: k(0.),
            prepayment_risk_premium_lambda: k(0.),
            maturity_years: k(5.),
        },
    );
    // A(r)=integral of exp(-rt) over t=0..5 has derivatives -25/2 and 125/3 at zero.
    near(v.macro_kernel_mbs_price.val, 157.5, 1e-12);
    near(
        v.macro_kernel_mbs_price.d1[0],
        100. * (-5. - 0.115 * 12.5),
        1e-11,
    );
    near(
        v.macro_kernel_mbs_price.d2[0][0],
        100. * (25. + 0.115 * 125. / 3.),
        1e-10,
    );
}

#[test]
fn annual_cpr_is_bounded_and_the_coupon_stack_preserves_the_at_par_premium() {
    let eval = |premium| {
        evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
            &ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                mortgage_coupon_rate: 0.05,
                refinancing_mortgage_rate: 0.05,
                macro_housing_turnover_factor: 1.,
                prepayment_risk_premium_lambda: premium,
                maturity_years: 5.,
            },
        )
    };
    let tiny = eval(1e-20);
    near(tiny.prepayment_risk_premium_cpr_wedge, 0.19 * 1e-20, 1e-35);
    let extreme = eval(3.);
    assert_eq!(extreme.risk_neutral_cpr_rate, 1.);
    assert_eq!(
        extreme.coupon_profile[1].risk_neutral_cpr_speed,
        extreme.risk_neutral_cpr_rate
    );
    assert!(
        extreme
            .coupon_profile
            .iter()
            .all(|p| (0.0..=1.).contains(&p.risk_neutral_cpr_speed))
    );
    assert_eq!(extreme.macro_kernel_mbs_price, 100.);
    let lock = evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(
        &GreenShovenMortgageLockInSpec {
            contract_coupon_rate: 0.12,
            current_market_mortgage_rate: 0.02,
            baseline_mobility_cpr: 0.12,
            lock_in_sensitivity_beta: 30.,
            remaining_amortization_years: 10.,
        },
    );
    assert_eq!(lock.lock_in_attenuated_cpr, 1.);
}

#[test]
fn constrained_prepayment_and_cure_components_respect_their_totals() {
    let cure = evaluate_lacour_little_borrower_credit_migration_prepayment(
        &LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: 2.,
            rate_refinancing_incentive: 0.012,
            origination_credit_spread_premium: 0.22,
            home_price_appreciation: 0.02,
        },
    );
    assert_eq!(cure.total_credit_migration_cpr, 0.85);
    assert!((0.0..=1.).contains(&cure.credit_cure_prepayment_share));
    near(
        cure.rate_driven_refinancing_cpr + cure.credit_cure_prepayment_cpr,
        0.85,
        1e-15,
    );
    near(
        cure.credit_cure_prepayment_share,
        cure.credit_cure_prepayment_cpr / 0.85,
        1e-15,
    );
    let cap = evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(
        &CaplinFreemanTracyCollateralMbsSpec {
            unconstrained_refinancing_cpr: 0.02,
            regional_house_price_change: -0.6,
            initial_pool_ltv: 0.8,
            regional_equity_dispersion: 0.1,
            underwriting_ltv_cap: 0.9,
        },
    );
    assert_eq!(cap.mark_to_market_regional_ltv, 2.);
    assert_eq!(cap.collateral_constrained_cpr, 0.02);
    assert_eq!(cap.collateral_lock_in_premium_surcharge_pct, 0.);
}

#[test]
fn primary_minus_secondary_rate_matches_the_spread_in_basis_points() {
    for y in [10., 0., -350.] {
        let quote = evaluate_fuster_lo_willen_intermediary_mortgage_spread(
            &FusterLoWillenMortgageSpreadSpec {
                secondary_mbs_yield_bps: y,
                application_pipeline_utilization: 0.,
                contractual_servicing_fee_bps: 0.,
                expected_msr_duration_years: 3.,
                originator_capacity_elasticity: 1.,
            },
        );
        near(
            quote.equilibrium_primary_mortgage_rate_bps - y,
            quote.primary_secondary_spread_bps,
            1e-12,
        );
        assert_eq!(quote.intermediation_markup_share, 0.);
        if y == -350. {
            near(quote.capitalized_msr_multiple, 3. * 0.86, 1e-14);
        }
    }
}

#[test]
fn mortgage_option_values_scale_in_units_of_the_supplied_straight_bond() {
    let eval = |value| {
        evaluate_kau_keenan_muller_epperson_two_state_mortgage(
            &KauKeenanMullerEppersonMortgageSpec {
                straight_mortgage_present_value: value,
                current_loan_to_value_ratio: 0.75,
                refinancing_rate_incentive: 0.01,
                house_price_volatility: 0.14,
                interest_rate_volatility: 0.012,
            },
        )
    };
    let ordinary = eval(100.);
    for value in [0., 1e-200, 35., 1e200] {
        let v = eval(value);
        near(
            v.two_state_mortgage_value,
            ordinary.two_state_mortgage_value * (value / 100.),
            value * 1e-14,
        );
        near(
            v.compound_termination_interaction,
            ordinary.compound_termination_interaction * (value / 100.),
            value * 1e-15,
        );
    }
}

#[test]
fn deterministic_prepayment_calls_retain_intrinsic_and_zero_tenor_limits() {
    for (coupon, r, t) in [(0.055, 0.055, 12.), (0.055, 0.045, 0.), (0.055, 0.045, 0.1)] {
        let pv = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
            &DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: coupon,
                current_market_rate: r,
                long_run_rate_mean: r,
                rate_volatility: 0.,
                mobility_prepayment_hazard: 0.,
                remaining_maturity_years: t,
            },
        );
        near(pv.gnma_mbs_fair_price, 100., 1e-13);
        near(
            pv.refinancing_call_option_value,
            pv.straight_amortizing_price - 100.,
            1e-13,
        );
    }
    let at_par = evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(
        &HendershottVanOrderMortgageSpec {
            contract_coupon_rate: 0.03,
            current_market_mortgage_rate: 0.03,
            interest_rate_volatility: 0.,
            refinancing_transaction_cost_pct: 0.001,
            exogenous_turnover_hazard: 0.01,
        },
    );
    assert_eq!(at_par.embedded_prepayment_call_value_pct, 0.);
    assert_eq!(at_par.callable_mortgage_price_pct, 100.);
    assert!(at_par.effective_option_adjusted_duration.is_finite());
}

#[test]
fn gaussian_refinancing_density_uses_actual_volatility_and_signed_yield() {
    let k = Dual::<1>::from_value;
    for vol in [0., 1e-12, 0.02] {
        let v = evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(
            &BoudoukhRichardsonMbsDensitySpec {
                mortgage_coupon_rate: k(0.),
                ten_year_yield_level: k(0.),
                yield_curve_slope: k(0.),
                level_volatility: Dual::variable(vol, 0),
                slope_volatility: k(0.),
                burnout_slope_sensitivity: k(0.5),
                effective_maturity_years: k(0.1),
            },
        );
        let slope = 100. * 0.1 * 0.65 * 0.5 / std::f64::consts::TAU.sqrt();
        assert_eq!(v.straight_annuity_value.val, 100.);
        near(
            v.negative_convexity_prepayment_cost.val,
            vol * slope,
            vol * 1e-12,
        );
        if vol > 0. {
            near(v.negative_convexity_prepayment_cost.d[0], slope, 1e-12);
        }
    }
}

#[test]
fn single_factor_oas_and_mortgage_value_reconcile_at_low_quotes() {
    let v = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(
        &BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: 0.012,
            yield_curve_slope_factor: 0.014,
            historical_burnout_state: 0.35,
            interest_rate_level_vol: 0.01,
            option_free_mortgage_pv: 35.,
        },
    );
    near(
        v.equilibrium_mbs_passthrough_price + v.embedded_prepayment_option_value,
        35.,
        1e-14,
    );
    for rho in [-1., 1.] {
        let v =
            evaluate_downing_stanton_wallace_two_factor_mbs_oas(&DowningStantonWallaceMbsOasSpec {
                single_factor_interest_rate_oas_bps: 2.,
                borrower_loan_to_value_ratio: 0.8,
                house_price_volatility: 0.,
                refinancing_rate_spread: 0.01,
                rate_house_price_correlation: rho,
            });
        near(
            v.omitted_house_price_default_spread_bps,
            48. * 0.8 * 0.8 * (1. - 0.35 * rho),
            1e-13,
        );
        assert_eq!(v.collateral_lockout_refi_dampening_bps, 0.);
        near(
            v.true_two_factor_mbs_oas_bps + v.omitted_house_price_default_spread_bps,
            2.,
            1e-14,
        );
    }
}

#[test]
fn housing_dispersion_and_mobility_keep_rare_and_short_horizon_inputs() {
    let p = evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(
        &MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: 0.006,
            cumulative_house_price_growth: 0.,
            regional_price_dispersion: 0.01,
            cumulative_pool_burnout: 1e-20,
            effective_duration_years: 0.1,
        },
    );
    // 10-sigma left normal tail plus the surviving borrowers' rare burnout.
    near(
        p.equity_burnout_cpr_attenuation,
        0.25 * (7.619_853_024_160_527e-24 + 0.85e-20),
        1e-34,
    );
    let p = evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(
        &ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: 0.,
            current_ltv_ratio: 0.85,
            payment_to_income_ratio: 0.33,
            baseline_mobility_turnover: 0.001,
            remaining_maturity_years: 0.1,
        },
    );
    near(
        p.unconstrained_refinancing_cpr,
        0.001 + 12.5 * 0.0005,
        1e-15,
    );
    near(p.underwriting_qualification_probability, 0.25, 1e-15);
}

#[test]
fn residual_commercial_spread_and_competing_options_vanish_without_their_drivers() {
    for sigma in [0., 1e-6, 0.01] {
        let v = evaluate_titman_torous_commercial_mortgage_contingent_claims(
            &TitmanTorousCommercialMortgageSpec {
                commercial_property_ltv: 0.5,
                property_asset_volatility: 0.10,
                net_operating_income_yield: 0.045,
                interest_rate_volatility: sigma,
                remaining_balloon_maturity_years: 0.25,
            },
        );
        // Default is more than 13 standard deviations away in these controls.
        near(v.prepayment_option_spread_bps, 1800. * sigma, 1e-12);
    }
    let v = evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(
        &AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: 0.75,
            refinancing_rate_incentive: -0.01,
            house_price_volatility: 0.,
            interest_rate_volatility: 0.,
            remaining_duration_years: 0.1,
        },
    );
    assert_eq!(v.embedded_prepayment_call_value, 0.);
    assert_eq!(v.embedded_default_put_value, 0.);
    near(v.mortgage_contract_fair_value, 99.9, 1e-13);
}

#[test]
fn mortgage_option_slope_and_spread_analytics_match_finite_differences_interior() {
    let eval = |r| {
        evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(
            &HendershottVanOrderMortgageSpec {
                contract_coupon_rate: Dual2::<1>::from_value(0.06),
                current_market_mortgage_rate: r,
                interest_rate_volatility: Dual2::from_value(0.014),
                refinancing_transaction_cost_pct: Dual2::from_value(0.01),
                exogenous_turnover_hazard: Dual2::from_value(0.06),
            },
        )
        .callable_mortgage_price_pct
    };
    let r = 0.052;
    let h = 1e-5;
    let v = eval(Dual2::variable(r, 0));
    let up = eval(Dual2::from_value(r + h));
    let down = eval(Dual2::from_value(r - h));
    near(v.d1[0], (up.val - down.val) / (2. * h), 1e-5);
    near(v.d2[0][0], (up.val - 2. * v.val + down.val) / (h * h), 1e-3);
}

#[test]
fn dollar_roll_remains_smooth_at_zero_discount_and_zero_prepayment() {
    type J = Dual2<1>;
    let k = J::from_value;
    let mut s = TuckmanSpecifiedPoolDollarRollSpec {
        net_coupon_rate: k(0.05),
        discount_yield: J::variable(0., 0),
        effective_maturity_years: k(5.),
        ctd_tba_cpr: k(0.),
        llb_pool_cpr_multiplier: k(0.5),
        tba_front_month_price: k(100.),
        tba_back_month_price: k(99.),
        gc_repo_rate: k(0.),
    };
    let r = evaluate_tuckman_specified_pool_payup_and_dollar_roll(&s);
    let price = r.ctd_tba_present_value;
    near(price.val, 125., 1e-13);
    near(price.d1[0], -100. * (5. + 0.05 * 12.5), 1e-12);
    near(price.d2[0][0], 100. * (25. + 0.05 * 125. / 3.), 1e-11);
    assert_eq!(r.specified_pool_payup_points.val, 0.);
    s.ctd_tba_cpr = k(1e-20);
    let small = evaluate_tuckman_specified_pool_payup_and_dollar_roll(&s);
    near(small.specified_pool_payup_points.val, 3.125e-19, 1e-32);
    s.ctd_tba_cpr = k(1.);
    let instant = evaluate_tuckman_specified_pool_payup_and_dollar_roll(&s);
    assert_eq!(instant.ctd_tba_present_value.val, 100.);
}

#[test]
fn annual_io_po_strips_use_borrower_wac_and_surviving_mortgages() {
    for (wac, coupon, cpr, y) in [
        (0.06, 0.04, 0.20, 0.03),
        (0., 0., 0., -0.02),
        (0.05, 0.05, 0.12, 0.05),
    ] {
        let mut io = 0.;
        let mut po = 0.;
        let mut opening = 1.;
        for year in 1..=6 {
            let growth: f64 = 1. + wac;
            let contractual = if wac == 0. {
                (6 - year) as f64 / 6.
            } else {
                (growth.powi(6) - growth.powi(year)) / (growth.powi(6) - 1.)
            };
            let closing = contractual * (1_f64 - cpr).powi(year);
            let df = (1_f64 + y).powi(-year);
            io += opening * coupon * df;
            po += (opening - closing) * df;
            opening = closing;
        }
        for face in [1e-150, 100., 1e150] {
            let a = evaluate_fabozzi_specified_pool_io_po_payup(&FabozziSpecifiedPoolIoPoSpec {
                par_notional: face,
                wac_coupon: wac,
                pass_through_coupon: coupon,
                current_mortgage_rate: 0.03,
                discount_yield: y,
                base_turnover_cpr: cpr,
                max_refi_cpr: cpr,
                s_curve_steepness_kappa: 25.,
                spec_pool_burnout_dampener: 0.,
            });
            let b = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(
                &FabozziHayreIoPoStripSpec {
                    pool_principal_balance: face,
                    weighted_average_coupon_wac: wac,
                    net_passthrough_coupon_c_net: coupon,
                    current_mortgage_market_rate_r_mkt: 0.03,
                    baseline_cpr_min: cpr,
                    peak_refi_cpr_max: cpr,
                    refi_s_curve_steepness_beta: 25.,
                    option_adjusted_spread_oas: y - 0.03,
                },
            );
            near(a.io_strip_pv / face, io, 5e-14);
            near(a.po_strip_pv / face, po, 5e-14);
            near(a.io_po_additivity_error / face, 0., 5e-14);
            assert_eq!(a.specified_pool_payup_32nds, 0.);
            near(b.io_strip_present_value / face, io, 5e-14);
            near(b.po_strip_present_value / face, po, 5e-14);
            near(b.combined_passthrough_mbs_value / face, io + po, 5e-14);
        }
    }
}

#[test]
fn mortgage_strip_models_keep_their_own_refinancing_midpoints() {
    let specified = evaluate_fabozzi_specified_pool_io_po_payup(&FabozziSpecifiedPoolIoPoSpec {
        par_notional: 100.,
        wac_coupon: 0.06,
        pass_through_coupon: 0.04,
        current_mortgage_rate: 0.055,
        discount_yield: 0.04,
        base_turnover_cpr: 0.05,
        max_refi_cpr: 0.35,
        s_curve_steepness_kappa: 25.,
        spec_pool_burnout_dampener: 0.,
    });
    near(specified.generic_tba_cpr, 0.2, 1e-14);
    assert_eq!(specified.specified_pool_cpr, 0.05);
    let hayre = evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(
        &FabozziHayreIoPoStripSpec {
            pool_principal_balance: 100.,
            weighted_average_coupon_wac: 0.06,
            net_passthrough_coupon_c_net: 0.04,
            current_mortgage_market_rate_r_mkt: 0.06,
            baseline_cpr_min: 0.05,
            peak_refi_cpr_max: 0.35,
            refi_s_curve_steepness_beta: 25.,
            option_adjusted_spread_oas: 0.,
        },
    );
    near(hayre.logistic_refinancing_cpr, 0.2, 1e-14);
}

#[test]
fn servicing_values_follow_signed_fees_and_zero_refinancing() {
    for net in [0., -0.002, 0.002] {
        let s = FabozziAgencyMsrValuationSpec {
            gross_servicing_fee_rate: 0.002 + net,
            ancillary_float_income_rate: 0.,
            annual_servicing_cost_rate: 0.002,
            wac_mortgage_coupon: 0.055,
            current_primary_mortgage_rate: 0.045,
            base_turnover_cpr: 0.,
            max_refi_cpr: 0.,
            refi_scurve_steepness_kappa: 20.,
            lender_recapture_fraction_alpha: 1.,
            ois_discount_plus_oas_rate: 0.,
        };
        let r = evaluate_fabozzi_agency_msr_valuation(&s);
        let multiple = -(-0.22_f64).exp_m1() / 0.022;
        assert_eq!(r.scurve_conditional_prepayment_rate, 0.);
        near(r.net_servicing_strip_bps, 1e4 * net, 1e-14);
        near(
            r.recapture_adjusted_msr_fair_value_pct,
            100. * net * multiple,
            1e-14,
        );
        near(r.msr_servicing_multiple_x, multiple, 1e-13);
        assert_eq!(r.effective_mortgage_rate_duration, 0.);
        assert_eq!(r.recapture_value_uplift_bps, 0.);
    }
}

#[test]
fn excess_servicing_preserves_zero_fees_and_annuity_derivatives() {
    type J = Dual2<1>;
    let k = J::from_value;
    let r = evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(
        &FabozziHayreMbsExcessServicingGfeeSpec {
            pool_balance_b0: k(0.1),
            gross_wac_rate_w: k(0.06),
            net_passthrough_coupon_c: k(0.05),
            agency_guaranty_fee_g: k(0.),
            minimum_servicing_fee_s_min: k(0.),
            prepayment_speed_cpr: J::variable(0., 0),
            scheduled_principal_amortization_a: k(0.),
            discount_rate_r: k(0.),
            pool_horizon_years_t: k(0.25),
        },
    );
    let multiple = r.io_annuity_price_multiple;
    assert_eq!(multiple.val, 0.25);
    assert_eq!(multiple.d1[0], -0.25 * 0.25 / 2.);
    near(r.excess_servicing_strip_pv.val, 0.1 * 0.01 * 0.25, 1e-18);
    assert_eq!(r.agency_gfee_strip_pv.val, 0.);
    assert_eq!(r.contractual_base_servicing_pv.val, 0.);
    assert_eq!(r.remittance_float_income_pv.val, 0.);
    near(
        r.io_prepayment_cpr_semi_elasticity.val,
        multiple.d1[0] / multiple.val,
        1e-15,
    );
    near(
        r.io_prepayment_cpr_semi_elasticity.d1[0],
        multiple.d2[0][0] / multiple.val - (multiple.d1[0] / multiple.val).powi(2),
        1e-15,
    );
}

#[test]
fn seasoning_wal_never_exceeds_remaining_maturity() {
    for age in [359., 360.] {
        let r = evaluate_hayre_richard_roll_mbs_prepayment(&HayreRichardRollMbsPrepaymentSpec {
            pool_wac_coupon_rate: 0.005,
            prevailing_mortgage_rate_r_mtg: 0.,
            loan_age_months_wala: age,
            cumulative_burnout_exposure: 10.,
            burnout_sensitivity_beta: 0.,
            s_curve_steepness_gamma: 0.,
            seasonal_turnover_multiplier: 0.,
        });
        near(r.refinancing_incentive_spread_bps, 50., 1e-13);
        assert_eq!(r.pool_burnout_attenuation_factor, 1.);
        assert_eq!(r.annualized_cpr, 0.);
        assert_eq!(r.single_monthly_mortality_smm, 0.);
        let term = (360. - age) / 12.;
        near(
            r.projected_weighted_average_life_years,
            -(-0.045 * term).exp_m1() / 0.045,
            1e-14,
        );
    }
}

#[test]
fn z_accrual_lockout_preserves_balloon_cash_at_any_scale() {
    // All collateral principal is paid at maturity. A receives Z interest
    // for five years, and the final cash to Z is its compounded balance.
    let c = 0.05_f64;
    let mut early = 0.;
    let mut weighted = 0.;
    for year in 1..6 {
        let pay = 0.25 * c * (1. + c).powi(year - 1);
        early += pay;
        weighted += year as f64 * pay;
    }
    let wal = (weighted + 6. * (0.75 - early)) / 0.75;
    for face in [1e-300, 1e-150, 100., 1e150, 1e308] {
        let v = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(
            &FabozziCmoAccrualZBondSpec {
                senior_tranche_initial_balance_ba: 0.75 * face,
                z_bond_initial_balance_bz: 0.25 * face,
                tranche_coupon_rate_c: c,
                conditional_prepayment_rate_cpr: 0.,
                scheduled_amortization_rate: 0.,
                base_discount_yield_y: 0.03,
                z_bond_oas_spread: 0.01,
            },
        );
        near(v.senior_tranche_wal_years, wal, 1e-13);
        near(v.z_bond_wal_years, 6., 1e-13);
        near(v.z_bond_accrued_peak_multiplier, (1. + c).powi(6), 1e-13);
        near(
            v.z_bond_present_value / face,
            0.25 * (1. + c).powi(6) * (-0.24_f64).exp(),
            1e-13,
        );
    }
}

#[test]
fn z_wal_excludes_interest_paid_after_the_senior_class_retires() {
    // A receives 1 of the first coupon. The excess and the next four
    // coupons are interest. All positive principal is in the sixth year.
    for senior in [0., 1., 5., 25., 75.] {
        let v = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(
            &FabozziCmoAccrualZBondSpec {
                senior_tranche_initial_balance_ba: senior,
                z_bond_initial_balance_bz: 100. - senior,
                tranche_coupon_rate_c: 0.1,
                conditional_prepayment_rate_cpr: 0.,
                scheduled_amortization_rate: 0.,
                base_discount_yield_y: 0.,
                z_bond_oas_spread: 0.,
            },
        );
        near(v.z_bond_wal_years, 6., 1e-14);
        if senior == 1. {
            near(v.z_bond_present_value, 8.9 + 4. * 10. + 110., 1e-13);
        }
    }
    // A full first payment redeems even a class below one ULP of A.
    let v = evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(
        &FabozziCmoAccrualZBondSpec {
            senior_tranche_initial_balance_ba: 1e16,
            z_bond_initial_balance_bz: 1.,
            tranche_coupon_rate_c: 0.1,
            conditional_prepayment_rate_cpr: 1.,
            scheduled_amortization_rate: 0.,
            base_discount_yield_y: 0.,
            z_bond_oas_spread: 0.,
        },
    );
    assert_eq!(v.z_bond_wal_years, 1.);
    near(v.z_bond_present_value, 1.1, 1e-14);
}

#[test]
fn deterministic_waterfall_allocates_only_the_actual_coupon_difference_to_io() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let pass = 0.055_f64;
    for coupon in [pass, pass.next_down(), pass.next_up(), 0.07] {
        let s = CmoWaterfallSpec {
            original_balance: 100.,
            wac: 0.06,
            pass_through_rate: pass,
            term_months: 120,
            psa_speed: 0.,
            pac_collar_psa: None,
            tranches: [60., 40.]
                .map(|initial_balance| CmoTrancheSpec {
                    initial_balance,
                    coupon_rate: coupon,
                    is_pac: false,
                })
                .to_vec(),
        };
        let r = price_cmo_waterfall(&s, &curve, 0.);
        // At zero yield, the sum of opening balances is 12 * WAL * face.
        let expected = 100. * r.pool_wal * (pass - coupon).max(0.);
        near(r.io_strip_pv, expected, 1e-13 * expected);
        near(r.total_structure_pv, r.pool_pv, 1e-12);
    }
}

#[test]
fn refinancing_recapture_excludes_background_turnover() {
    let c = Dual2::<1>::from_value;
    let mut s = FabozziAgencyMsrValuationSpec {
        gross_servicing_fee_rate: c(0.003),
        ancillary_float_income_rate: c(0.001),
        annual_servicing_cost_rate: c(0.002),
        wac_mortgage_coupon: c(0.06),
        current_primary_mortgage_rate: c(0.055),
        base_turnover_cpr: c(0.12),
        max_refi_cpr: c(0.12),
        refi_scurve_steepness_kappa: c(20.),
        lender_recapture_fraction_alpha: Dual2::variable(1., 0),
        ois_discount_plus_oas_rate: c(0.025),
    };
    let no_refi = evaluate_fabozzi_agency_msr_valuation(&s);
    assert_eq!(no_refi.recapture_value_uplift_bps.val, 0.);
    assert_eq!(no_refi.recapture_adjusted_msr_fair_value_pct.d1, [0.]);
    s.max_refi_cpr = c(0.32);
    let r = evaluate_fabozzi_agency_msr_valuation(&s);
    near(r.scurve_conditional_prepayment_rate.val, 0.22, 1e-15);
    let k: f64 = 0.025 + 0.12 + (1. - 0.22) * 0.022;
    near(
        r.msr_servicing_multiple_x.val,
        -(-10. * k).exp_m1() / k,
        1e-13,
    );
    near(
        r.recapture_value_uplift_bps.val,
        100. * (r.recapture_adjusted_msr_fair_value_pct.val - r.unmitigated_msr_fair_value_pct.val),
        1e-12,
    );
}

#[test]
fn dollar_roll_needs_surviving_principal_to_identify_a_break_even_drop() {
    let mut terms = TbaDollarRollSpec {
        front_clean_price: 99.,
        back_clean_price: 100.,
        wac: 0.06,
        pass_through_rate: 0.06,
        remaining_months: 1,
        front_accrued_fraction: 0.,
        back_accrued_fraction: 0.,
        roll_period_years: 1. / 12.,
        assumed_cpr: 0.05,
        repo_rate: 0.04,
    };
    for (n, cpr) in [(1, 0.05), (360, 1.)] {
        terms.remaining_months = n;
        terms.assumed_cpr = cpr;
        let r = analyze_tba_dollar_roll(&terms);
        assert_eq!(r.surviving_factor, 0.);
        assert!(r.breakeven_drop.is_nan());
        near(r.implied_repo_rate, 1.5 / (99. / 12.), 1e-14);
        near(r.net_roll_advantage, -1.17, 1e-13);
    }
    terms.assumed_cpr = 0.22;
    terms.remaining_months = 120;
    terms.front_accrued_fraction = 0.15;
    terms.back_accrued_fraction = 0.4;
    terms.back_clean_price =
        terms.front_clean_price - analyze_tba_dollar_roll(&terms).breakeven_drop;
    let r = analyze_tba_dollar_roll(&terms);
    near(r.implied_repo_rate, terms.repo_rate, 2e-14);
    near(r.net_roll_advantage, 0., 2e-13);
}

#[test]
fn monthly_mortality_saturates_at_full_payoff_for_each_pool() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let projected = |cdr| {
        price_specified_pool_mbs(
            &SpecifiedPoolMbsSpec {
                original_balance: 100.,
                wac: 0.,
                pass_through_rate: 0.,
                term_months: 120,
                seasoning_months: 30,
                cpr_min: 1.,
                cpr_max: 1.,
                refi_slope: 1.,
                refi_inflection: 0.,
                primary_secondary_spread: 0.,
                cdr,
                loss_severity: 0.6,
            },
            &curve,
            0.,
        )
    };
    let prepay = projected(0.);
    near(prepay.wal, 1. / 12., 1e-14);
    near(prepay.total_prepaid_principal, 100. * 119. / 120., 1e-13);
    let loss = projected(1.);
    assert_eq!(loss.total_prepaid_principal, 0.);
    assert_eq!(loss.total_credit_loss, 60.);
    let pool = price_cmo_waterfall(
        &CmoWaterfallSpec {
            original_balance: 100.,
            wac: 0.06,
            pass_through_rate: 0.03,
            term_months: 120,
            psa_speed: 50_000.,
            pac_collar_psa: None,
            tranches: vec![CmoTrancheSpec {
                initial_balance: 100.,
                coupon_rate: 0.03,
                is_pac: false,
            }],
        },
        &curve,
        0.,
    );
    // Standard PSA first-month CPR is 0.2%. At 500 times standard, the full balance retires.
    near(pool.pool_wal, 1. / 12., 1e-14);
    near(pool.total_structure_pv, 100.25, 1e-13);
    let s = MbsBurnoutOasSpec {
        market_price: 100.25,
        original_balance: 100.,
        wac: 0.06,
        pass_through_rate: 0.03,
        term_months: 120,
        seasoning_months: 30,
        turnover_cpr: 1.,
        max_refi_cpr: 0.,
        refi_slope: 1.,
        refi_incentive_threshold: 0.,
        burnout_beta: 0.,
        primary_secondary_spread: 0.,
    };
    let q = try_analyze_mbs_burnout_oas_ad(&s, &curve).unwrap();
    near(q.wal, 1. / 12., 1e-14);
    near(q.oas, 0., 1e-14);
}

#[test]
fn burnout_report_includes_the_last_incentive_but_cash_uses_prior_exposure() {
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let terms = MbsBurnoutOasSpec {
        market_price: 100.,
        original_balance: 100.,
        wac: 0.,
        pass_through_rate: 0.,
        term_months: 2,
        seasoning_months: 30,
        turnover_cpr: 0.,
        max_refi_cpr: 0.4,
        refi_slope: 0.,
        refi_incentive_threshold: 0.,
        burnout_beta: 10.,
        primary_secondary_spread: -0.03,
    };
    let report = try_analyze_mbs_burnout_oas_ad(&terms, &curve).unwrap();
    let positive = 0.5 * (0.03 + 0.03_f64.hypot(1e-4));
    near(
        report.terminal_burnout_factor,
        (-10. * positive * 2. / 12.).exp(),
        1e-14,
    );
    near(report.wal, (1. + 0.5 * 0.8_f64.powf(1. / 12.)) / 12., 1e-14);
}

#[test]
fn straight_gnma_uses_level_payments_and_the_unpaid_balance_at_mobility() {
    // At zero mobility the straight price is payment times annuity.
    // With mobility intensity lambda, the homeowner prepays only the
    // outstanding fraction, whose active discount is r + lambda.
    for (coupon, rate, mobility, years, expected) in [
        (0.06, 0.04, 0., 30., 125.57892487987519),
        (0.02, 0.07, 0., 15., 71.66092931804559),
        (0.07, 0.04, 0.03, 10., 113.26412694810897),
        (0.06, 0.03, 0.045, 10., 112.89111529695649),
    ] {
        let v = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
            &DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: coupon,
                current_market_rate: rate,
                long_run_rate_mean: rate,
                rate_volatility: 0.,
                mobility_prepayment_hazard: mobility,
                remaining_maturity_years: years,
            },
        );
        near(v.straight_amortizing_price, expected, 1e-12);
        near(v.gnma_mbs_fair_price, expected.min(100.), 1e-12);
    }
    let c = Dual2::<1>::from_value;
    let rate = Dual2::variable(0., 0);
    let s = DunnMcconnellGnmaMbsPrepaymentSpec {
        mortgage_coupon_rate: c(0.),
        current_market_rate: rate,
        long_run_rate_mean: rate,
        rate_volatility: c(0.),
        mobility_prepayment_hazard: c(0.),
        remaining_maturity_years: c(3.),
    };
    let p = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&s).straight_amortizing_price;
    // At zero coupon the three-year continuous payment density is 1/3.
    near(p.d1[0], -150., 1e-12);
    near(p.d2[0][0], 300., 1e-11);
    // Prepayment of a par mortgage at par leaves value unchanged.
    let par =
        evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&DunnMcconnellGnmaMbsPrepaymentSpec {
            mortgage_coupon_rate: c(0.06),
            current_market_rate: c(0.06),
            long_run_rate_mean: c(0.06),
            mobility_prepayment_hazard: Dual2::variable(0.02, 0),
            remaining_maturity_years: c(30.),
            ..s
        });
    assert_eq!(par.straight_amortizing_price.val, 100.);
    assert_eq!(par.straight_amortizing_price.d1[0], 0.);
    assert_eq!(par.straight_amortizing_price.d2[0][0], 0.);
    let stressed =
        evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&DunnMcconnellGnmaMbsPrepaymentSpec {
            rate_volatility: c(5.),
            ..s
        });
    assert_eq!(stressed.gnma_mbs_fair_price.val, 0.);
}

#[test]
fn prepayment_option_cannot_exceed_the_available_straight_value() {
    let c = Dual::<1>::from_value;
    for x in [0., 1.] {
        let v = evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(
            &BoudoukhWhitelawRichardsonStantonMbsSpec {
                coupon_minus_long_rate_spread: c(0.012),
                yield_curve_slope_factor: c(0.014),
                historical_burnout_state: c(0.35),
                interest_rate_level_vol: c(0.01),
                option_free_mortgage_pv: Dual::variable(x, 0),
            },
        );
        assert_eq!(v.equilibrium_mbs_passthrough_price.val, 0.);
        assert_eq!(v.equilibrium_mbs_passthrough_price.d, [0.]);
        assert_eq!(v.embedded_prepayment_option_value.val, x);
        assert_eq!(v.embedded_prepayment_option_value.d, [1.]);
        assert_eq!(v.effective_mbs_negative_convexity.val, 0.);
    }
}

#[test]
fn companion_charge_preserves_absent_or_small_volatility_and_background_turnover() {
    let report = |wac: f64, market: f64, sigma: f64, turn: f64| {
        evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(
            &McConnellSinghRationalCmoSpec {
                mortgage_pool_coupon_rate: wac,
                prevailing_mortgage_rate: market,
                interest_rate_volatility: sigma,
                background_turnover_cpr: turn,
                companion_support_share: 0.3,
            },
        )
    };
    for (coupon, y, turn, expected) in [
        (0.02, 0.07, 0., 0.),
        (0.06, 0.04, 0., 0.45),
        (0.06, 0.04, 0.6, 0.6),
    ] {
        let r = report(coupon, y, 0., turn);
        assert_eq!(r.rational_pool_cpr, expected);
        assert_eq!(r.pac_tranche_oas_bps, 0.);
        assert_eq!(r.companion_tranche_oas_bps, 0.);
    }
    for sigma in [1e-20, 1e-4] {
        let r = report(0.5 * sigma, 0., sigma, 0.001);
        near(r.rational_pool_cpr, 0.2255, 1e-15);
        let cost = 8500. * sigma * 0.2255 * 1.25;
        near(r.pac_tranche_oas_bps, cost * 0.5, cost * 1e-14);
        near(
            r.companion_tranche_oas_bps,
            cost * (1. + 0.85 / 0.3),
            cost * 1e-14,
        );
    }
    let limit = report(0.05, 0.05, 0., 0.04);
    let near_limit = report(0.05, 0.05, 1e-12, 0.04);
    near(limit.rational_pool_cpr, near_limit.rational_pool_cpr, 1e-15);
}

#[test]
fn borrower_credit_channel_keeps_housing_losses_and_small_appreciation_live() {
    let c = Dual::<1>::from_value;
    let mut previous = 0.;
    for change in [-0.5, 0., 0.005, 0.01, 0.3] {
        let p = evaluate_lacour_little_borrower_credit_migration_prepayment(
            &LaCourLittleCreditMigrationMbsSpec {
                credit_score_upgrade_z: c(0.55),
                rate_refinancing_incentive: c(0.012),
                origination_credit_spread_premium: c(0.),
                home_price_appreciation: Dual::variable(change, 0),
            },
        );
        let z = 1.2 * 0.55 + 2.5 * change - 0.8;
        let slope = 0.32 * 2.5 * (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt();
        assert!(p.credit_cure_prepayment_cpr.val > previous);
        near(p.credit_cure_prepayment_cpr.d[0], slope, 1e-14);
        previous = p.credit_cure_prepayment_cpr.val;
    }
}

#[test]
fn io_po_risk_uses_the_quoted_sub_basis_point_bump() {
    let c = Dual::<1>::from_value;
    // At zero WAC, the second payment has face 50 times first-month
    // survival. Reprice both months with nominal monthly discounting.
    for (bps, io, po, convex, slope) in [
        (
            0.25,
            -603.1143939850239,
            0.12293568261851823,
            -148.84168826486712,
            36.835851273321296,
        ),
        (
            0.00001,
            -815.0028048140508,
            0.12339424307197658,
            -201.13330840539928,
            100.5802753512688,
        ),
    ] {
        let out = analyze_davidson_levin_mbs_io_po_strips(&DavidsonLevinIoPoStripMbsSpec {
            notional: c(100.),
            wac_annual: c(0.),
            pass_through_coupon_annual: c(0.06),
            current_mortgage_rate: Dual::variable(0., 0),
            discount_rate_annual: c(0.),
            remaining_months: 2,
            loan_age_months: 30,
            turnover_base_cpr: c(0.),
            max_refi_cpr: c(0.8),
            refi_slope: c(100_000.),
            refi_threshold_spread: c(0.),
            burnout_exponent: c(0.),
            rate_bump_bps: c(bps),
        });
        near(out.io_effective_duration.val, io, 1e-10);
        near(out.po_effective_duration.val, po, 1e-13);
        near(out.po_effective_duration.d[0], slope, 1e-10);
        near(out.po_effective_convexity.val, convex, 1e-10);
        assert_eq!(out.po_strip_price.val, 100.);
    }
}

#[test]
fn io_po_mortality_respects_both_endpoints() {
    let mut s = DavidsonLevinIoPoStripMbsSpec {
        notional: 100.,
        wac_annual: 0.,
        pass_through_coupon_annual: 0.06,
        current_mortgage_rate: 0.,
        discount_rate_annual: 0.,
        remaining_months: 12,
        loan_age_months: 30,
        turnover_base_cpr: 0.,
        max_refi_cpr: 0.,
        refi_slope: 100.,
        refi_threshold_spread: 0.,
        burnout_exponent: 0.5,
        rate_bump_bps: 0.00001,
    };
    let plain = analyze_davidson_levin_mbs_io_po_strips(&s);
    assert_eq!(plain.initial_cpr, 0.);
    near(plain.weighted_average_life_years, 6.5 / 12., 1e-14);
    near(plain.io_strip_price, 3.25, 1e-14);
    // Seasonality times total annual CPR saturates at one.
    s.turnover_base_cpr = 0.6;
    s.max_refi_cpr = 1.;
    let full = analyze_davidson_levin_mbs_io_po_strips(&s);
    assert_eq!(full.initial_cpr, 1.);
    near(full.weighted_average_life_years, 1. / 12., 1e-14);
    near(full.io_strip_price, 0.5, 1e-14);
    near(full.po_effective_convexity, 2. / 144., 1e-14);
    near(full.io_effective_convexity, 2. / 144., 1e-14);
}
