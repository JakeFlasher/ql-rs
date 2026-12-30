use ql_ad::{Dual2, Real};
use ql_fixed_income::*;

type D = Dual2<1>;

#[test]
fn european_conversion_keeps_coupons_paid_before_redemption_or_default() {
    let c = D::from_value;
    for (spot, hazard) in [(120., 0.), (40., 0.1), (120., 0.1)] {
        let q = evaluate_ayache_forsyth_vetzal_default_coupled_cb(
            &AyacheForsythVetzalConvertibleSpec {
                spot_price: c(spot),
                bond_par: c(100.),
                coupon_rate: D::variable(0.05, 0),
                conversion_ratio: c(1.),
                maturity_years: c(2.),
                risk_free_rate: c(0.),
                dividend_yield: c(0.),
                equity_volatility: c(0.),
                hazard_rate: c(hazard),
                bond_recovery_rate: c(0.4),
                equity_default_jump_loss_eta: c(1.),
            },
        );
        let income = |r: f64| {
            if r == 0. {
                200.
            } else {
                -100. * (-2. * r).exp_m1() / r
            }
        };
        let afv = q.afv_convertible_fair_value;
        let tf = q.tf_convertible_fair_value;
        let expected =
            spot.max(100. * (-2. * hazard).exp()) + (0.05 + 0.4 * hazard) * income(hazard);
        assert!((afv.val - expected).abs() < 3e-13, "{afv:?} vs {expected}");
        assert!((afv.d1[0] - income(hazard)).abs() < 3e-13);
        assert!((tf.d1[0] - income(0.6 * hazard)).abs() < 3e-13);
        assert_eq!((tf.d2[0][0], afv.d2[0][0]), (0., 0.));
        if hazard == 0. {
            assert_eq!(tf.into_parts(), afv.into_parts());
        }
    }
}

#[test]
fn observed_spreads_and_cds_shares_retain_their_sign_and_scale() {
    for (y, r, cds) in [
        (0.04, 0.03, 0.0116),
        (0.03, 0.04, 0.0116),
        (0.03002, 0.03, 0.000002),
        (0.03, 0.03, 0.0116),
    ] {
        let q = evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
            &LongstaffMithalNeisCdsBondLiquidityBasisSpec::<f64> {
                corporate_bond_yield_y_corp: y,
                treasury_benchmark_yield_y_tsy: r,
                cds_default_spread_s_cds: cds,
                corporate_coupon_rate_c: 0.04,
                state_tax_differential_tau: 0.,
                bond_bid_ask_spread_s_ba: 0.,
                issue_turnover_liquidity_factor_l: 1.,
                modified_duration_d: 6.,
            },
        );
        assert_eq!(q.total_corporate_treasury_spread, y - r);
        if y == r {
            assert!(q.default_component_share.is_nan());
        } else {
            assert_eq!(q.default_component_share, cds / (y - r));
        }
        assert_eq!(q.non_default_liquidity_tax_wedge_bps, 0.);
        assert!((q.adjusted_cds_bond_basis_bps - (cds - (y - r)) * 1e4).abs() < 1e-12);
    }
}

#[test]
fn a_pure_bid_ask_bounce_has_unit_roll_ratio_in_any_stress_scenario() {
    let c = D::from_value;
    for (vix, age) in [(0.2, 3.5), (0.8, 20.)] {
        let q = evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
            &BaoPanWangBondAutocovarianceIlliquiditySpec {
                lag1_log_price_autocovariance_cov1: D::variable(-2.5e-7, 0),
                quoted_bid_ask_spread_s_ba: c(0.001),
                market_vix_stress_sigma_vix: c(vix),
                bond_age_years_a: c(age),
                structural_default_spread_s_def: c(0.0095),
                illiquidity_yield_loading_beta_gamma: c(38.),
            },
        );
        assert_eq!(
            q.bao_pan_wang_gamma_illiquidity.into_parts(),
            (2.5e-7, [-1.], [[0.]])
        );
        assert_eq!(q.implied_effective_spread_bps.val, 10.);
        assert_eq!(q.excess_reversal_over_quoted_bid_ask_ratio.val, 1.);
        assert!((q.implied_effective_spread_bps.d1[0] + 2e7).abs() < 1e-8);
        assert!((q.implied_effective_spread_bps.d2[0][0] / -4e13 - 1.).abs() < 1e-14);
    }
}

#[test]
fn symmetric_normal_band_reconstructs_zero_day_share_and_inverse_sensitivities() {
    let c = D::from_value;
    for z in [1e-16, 1e-5, 0.28, 0.95, 0.99, 1_f64.next_down()] {
        let q = evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
            &ChenLesmondWeiLotBondIlliquiditySpec {
                zero_return_day_proportion_z: D::variable(z, 0),
                latent_daily_return_volatility_sigma: c(0.01),
                quoted_bid_ask_spread_bps: c(36.),
                bond_maturity_years_d: c(6.5),
                issuer_leverage_ratio_l: c(0.42),
                lot_yield_spread_loading_beta: c(0.85),
            },
        );
        let band = q.zero_return_threshold_band_bps;
        let x = band.val / 200.;
        // The probability mass of [-x, x] is erf(x / sqrt(2)).
        assert!(
            (Real::erf(x / 2_f64.sqrt()) / z - 1.).abs() < 3e-13,
            "{z}: {band:?}"
        );
        assert!((band.d1[0] * x.norm_pdf() / 100. - 1.).abs() < 4e-13);
        assert!((band.d2[0][0] * x.norm_pdf().powi(2) / (50. * x) - 1.).abs() < 5e-12);
        assert_eq!(
            q.lot_roundtrip_transaction_cost_bps.into_parts(),
            band.into_parts()
        );
    }
}

#[test]
fn treasury_puzzle_cannot_create_a_wedge_from_zero_benefits() {
    for call in [0., 1e-16, 1.8] {
        let q = evaluate_longstaff_callable_treasury_negative_option_puzzle(
            &LongstaffCallableTreasuryPuzzleSpec::<f64> {
                strips_replicated_straight_price: 100.,
                embedded_call_intrinsic_vol_value: call,
                strips_illiquidity_premium: 0.,
                deliverable_ctd_convenience_value: 0.,
                tax_timing_straddle_benefit: 0.,
            },
        );
        assert_eq!(q.callable_treasury_market_price, 100. - call);
        assert_eq!(q.liquidity_adjusted_true_call_value, call);
        assert_eq!(q.naive_implied_call_value, call);
        assert_eq!(q.liquidity_tax_wedge_bps, 0.);
    }
}

#[test]
fn lower_refunding_trigger_discounts_downward_passage() {
    for (r, drift, vol) in [(0.08, 0.02, 0.), (0.08, -0.02, 0.), (0.04, 0.04, 0.2)] {
        let q =
            evaluate_sarkar_callable_bond_refunding_probability(&SarkarCallableRefundingSpec::<
                f64,
            > {
                spot_short_rate: r,
                coupon_rate: 0.07,
                call_price: 1.,
                refunding_cost_rate: 0.,
                corporate_tax_rate: 0.2,
                rate_drift: drift,
                rate_volatility: vol,
                bond_maturity: 30.,
                refunding_horizon: 20.,
            });
        let x = q.critical_refunding_rate_threshold;
        assert!(0. < x && x < r);
        let factor = if vol == 0. {
            if drift > 0. {
                assert_eq!(q.cumulative_call_probability, 0.);
                0.
            } else {
                let crossing = (x / r).ln() / drift;
                assert!(crossing < 20.);
                assert_eq!(q.cumulative_call_probability, 1.);
                (-r * crossing).exp()
            }
        } else {
            // Here exp(-rt) / r_t² is a martingale, so the first-passage factor is (x/r)².
            (x / r).powi(2)
        };
        let surplus = 100. * (0.07 - x) * (-(-30. * x).exp_m1()) / x;
        assert!(
            (q.refunding_option_value_pct - surplus * factor).abs() < 2e-13,
            "{q:?}"
        );
    }
}

#[test]
fn common_date_call_and_put_are_disjoint_and_discounted() {
    let c = D::from_value;
    let q =
        evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(&JordanJorgensenKuipersBondSpec {
            straight_bond_value: D::variable(100., 0),
            call_strike_price: c(100.1),
            put_strike_price: c(99.9),
            bond_price_volatility: c(0.3),
            risk_free_rate: c(0.03),
            option_horizon_years: c(1.),
        });
    let pv = q.callable_puttable_bond_value;
    let discount = (-0.03_f64).exp();
    assert!((discount * 99.9..=discount * 100.1).contains(&pv.val));
    assert_eq!(
        q.call_put_interaction_value.into_parts(),
        c(0.).into_parts()
    );
    // The hedge holds the underlying only inside the exercise corridor.
    let d1 = |k: f64| ((100. / k).ln() + 0.03 + 0.045) / 0.3;
    assert!((pv.d1[0] - (d1(99.9).norm_cdf() - d1(100.1).norm_cdf())).abs() < 3e-15);
    assert!((pv.d2[0][0] - (d1(99.9).norm_pdf() - d1(100.1).norm_pdf()) / 30.).abs() < 1e-15);
}

#[test]
fn treasury_receiver_strike_delta_is_cash_exercise_probability() {
    let c = D::from_value;
    for (f, k, t, v) in [
        (0.04, 0.06, 3.5, 0.16),
        (0.06, 0.06, 3.5, 0.16),
        (0.06, 0.06, 3.5, 0.),
        (0.04, 0.06, 0., 0.2),
        (0.06, 0.04, 0., 0.2),
    ] {
        let a = 4.35;
        let q = evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(
            &BlissRonnCallableTreasurySpec {
                forward_tail_par_yield: c(f),
                callable_bond_coupon_rate: D::variable(k, 0),
                time_to_first_call_years: c(t),
                forward_yield_volatility: c(v),
                tail_annuity_duration: c(a),
            },
        );
        let receiver = q.embedded_call_option_value;
        let p = q.notice_date_call_probability;
        let df = (-f * t).exp();
        let cash = 100. * df * a;
        if t * v > 0. {
            let width = v * t.sqrt();
            let z = (k / f).ln() / width + width / 2.;
            assert!((p.val - z.norm_cdf()).abs() < 1e-14);
            assert!((receiver.d1[0] / cash - p.val).abs() < 2e-14);
            assert!((receiver.d2[0][0] / cash - p.d1[0]).abs() < 2e-12);
        } else {
            assert_eq!(
                p.val,
                if k == f {
                    0.5
                } else if k > f {
                    1.
                } else {
                    0.
                }
            );
            assert!((receiver.val - cash * (k - f).max(0.)).abs() < 1e-14);
        }
        let income = 100. * k * (1. - df) / f;
        let straight = income + 100. * df * (1. + a * (k - f));
        let callable = q.callable_treasury_fair_price.val;
        assert!((callable + receiver.val - straight).abs() < 5e-14);
        let payer = ql_vol::black76_price(f, k, v, t, cash, true);
        assert!((callable + payer - (income + 100. * df)).abs() < 5e-14);
    }
}

#[test]
fn refunding_breakeven_reprices_the_call_outlay_independently_of_current_yield() {
    let c = D::from_value;
    for (coupon, k, fee) in [(0.055, 101., 0.65), (0.003, 106., 0.1)] {
        for y in [0.01, 0.038, 0.25] {
            let q = evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency(
                &KalotayFabozziRefundingEfficiencySpec {
                    notional_par_n: c(100.),
                    existing_coupon_rate_c_old: c(coupon),
                    refunding_market_yield_y_ref: c(y),
                    call_strike_price_k_call: D::variable(k, 0),
                    refunding_issuance_cost_c_iss: c(fee),
                    yield_volatility_sigma_y: c(0.22),
                    deferral_option_horizon_t_c: c(1.5),
                    remaining_maturity_years_t: c(10.),
                },
            );
            let root = q.breakeven_refunding_yield_rate;
            let df = (-root * 10.).exp();
            let price = (df + c(coupon) * (c(1.) - df) / root) * 100.;
            assert!((price.val - k - fee).abs() < 2e-12, "{root:?}: {price:?}");
            assert!((price.d1[0] - 1.).abs() < 1e-12);
            assert!(price.d2[0][0].abs() < 1e-12);
        }
    }
}

#[test]
fn normal_refunding_and_repurchase_payoffs_use_after_tax_cash() {
    let c = D::from_value;
    for tau in [0., 0.25, 1.] {
        let q = evaluate_mauer_lewellen_tax_timing_callable_bond(&MauerLewellenTaxTimingBondSpec {
            straight_bond_price: D::variable(100., 0),
            contractual_call_price: c(100.),
            bond_price_volatility: c(8.),
            corporate_tax_rate: c(tau),
            refunding_transaction_cost: c(0.),
        });
        // At par and a par call strike both option legs reduce to normal half-moments.
        let density = 1. / std::f64::consts::TAU.sqrt();
        let option = q.total_debt_management_option_value;
        assert!((option.val - 8. * density).abs() < 1e-14);
        assert!((option.d1[0] - (0.5 - tau)).abs() < 1e-14);
        assert!((option.d2[0][0] - density / 8.).abs() < 1e-14);
        assert!((q.tax_timing_repurchase_option_value.val - tau * 8. * density).abs() < 1e-14);
    }
    for (spot, call, put) in [(90., 0., 1.5), (104., 2., 0.)] {
        let q = evaluate_mauer_lewellen_tax_timing_callable_bond(&MauerLewellenTaxTimingBondSpec {
            straight_bond_price: spot,
            contractual_call_price: 100.,
            bond_price_volatility: 0.,
            corporate_tax_rate: 0.25,
            refunding_transaction_cost: 1.,
        });
        assert_eq!(
            (
                q.issuer_call_option_value,
                q.tax_timing_repurchase_option_value
            ),
            (call, put)
        );
    }
}

#[test]
fn black_refunding_call_respects_zero_time_volatility_and_units() {
    for s in [1e-80, 1., 1e80] {
        for (price, t, vol) in [
            (100., 1., 0.),
            (100., 0., 0.25),
            (80., 2., 0.),
            (110., 1., 0.),
        ] {
            let q = evaluate_king_callable_coupon_bond_agency_tax_value(
                &KingCallableBondAgencyTaxSpec::<f64> {
                    straight_coupon_bond_price: s * price,
                    effective_call_price: s * 100.,
                    bond_return_volatility: vol,
                    tax_advantage_differential: 0.,
                    agency_cost_mitigation_rate: 0.,
                    call_horizon_years: t,
                },
            );
            assert!((q.interest_rate_call_option_value / s - (price - 100.).max(0.)).abs() < 4e-14);
            assert!((q.callable_coupon_bond_value / s - price.min(100.)).abs() < 4e-14);
        }
    }
}

#[test]
fn call_protection_does_not_extend_bond_maturity() {
    for years in [0., 0.01, 0.1] {
        let maturity = 5. + years;
        let q = evaluate_kish_livingston_callable_debt_determinants_value(
            &KishLivingstonCallableBondSpec::<f64> {
                benchmark_treasury_yield: 0.04,
                interest_rate_volatility: 0.015,
                call_deferment_years: 5.,
                maturity_years: maturity,
                corporate_credit_spread: 0.01,
            },
        );
        let attenuation = (-0.7_f64).exp() * years / maturity;
        assert!((q.deferment_protection_attenuation - attenuation).abs() < 1e-15);
        let annuity = -(-0.05 * maturity).exp_m1() / 0.05;
        assert!(
            (q.call_option_yield_spread_bps * annuity - 100. * q.embedded_call_option_price).abs()
                < 1e-14
        );
        let r = evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(
            &CrabbeCallableCorporateBondUncertaintySpec::<f64> {
                straight_bond_par_yield: 0.04,
                interest_rate_volatility: 0.015,
                call_protection_years: 5.,
                bond_maturity_years: maturity,
                agency_hedging_friction_bps: 0.,
            },
        );
        let bp = 150. * (-0.2_f64).exp() * (5. * years / maturity / std::f64::consts::TAU).sqrt();
        assert!((r.callable_yield_surcharge_bps - bp).abs() < 2e-13);
    }
}

#[test]
fn stress_probabilities_do_not_create_a_minimum_regime_weight() {
    for p in [0., 1e-7, 1. - 1e-8, 1.] {
        let q = evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
            &AcharyaAmihudBharathLiquidityStressBondSpec::<f64> {
                structural_default_spread_s_def: 0.02,
                bond_illiquidity_level_illiq: 0.,
                normal_regime_liquidity_beta_1: -1.,
                stress_regime_liquidity_beta_2: 2.,
                stress_regime_probability_pi_s: p,
                market_illiquidity_risk_price_lambda_l: 0.01,
                flight_to_quality_treasury_wedge_psi: 0.,
                modified_duration_d: 6.,
            },
        );
        assert_eq!(q.regime_weighted_liquidity_beta, 2. * p - 1.);
        assert!((q.expected_stress_return_impact + 0.12 * p).abs() < 1e-15);
    }
}

#[test]
fn liquidity_and_capital_exposures_can_be_signed_or_zero() {
    let c = D::from_value;
    for b in [-0.5, 0., 0.5] {
        let beta = D::variable(b, 0);
        let q = evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(
            &BongaertsDeJongDriessenBondLiquiditySpec {
                transaction_cost_half_spread_bps: c(0.),
                holding_horizon_years: c(0.05),
                systematic_liquidity_beta: beta,
                liquidity_risk_price_bps: c(20.),
                equity_market_beta: beta,
                speculative_grade_amplification: c(0.),
            },
        );
        assert_eq!(q.expected_liquidity_level_spread_bps.val, 0.);
        assert_eq!(
            q.systematic_liquidity_risk_premium_bps.into_parts(),
            (20. * b, [20.], [[0.]])
        );
        assert_eq!(
            q.systematic_market_risk_spread_bps.into_parts(),
            (117. * b, [117.], [[0.]])
        );
        let r = evaluate_he_kelly_manela_intermediary_capital_bond_spread(
            &HeKellyManelaIntermediaryBondSpreadSpec {
                primary_dealer_capital_ratio_eta: c(0.75),
                baseline_dealer_risk_aversion_gamma0: c(1.5),
                intermediary_capital_shock_vol_sigma_eta: c(0.005),
                bond_intermediary_capital_beta: beta,
                bond_market_wealth_beta: c(0.),
                expected_default_loss_bps: c(0.),
            },
        );
        assert_eq!(r.effective_intermediary_risk_aversion.val, 2.);
        assert_eq!(
            r.total_predicted_corporate_bond_spread_bps.into_parts(),
            (0.5 * b, [0.5], [[0.]])
        );
    }
}

#[test]
fn unhedged_risk_shifting_cost_excludes_hedging() {
    let c = D::from_value;
    for high in [0.2, 0.201, 0.32] {
        let q = evaluate_leland_agency_cost_risk_management_debt(&LelandAgencyRiskManagementSpec {
            low_risk_asset_volatility: c(0.20),
            high_risk_asset_volatility: c(high),
            corporate_tax_rate: c(0.28),
            bankruptcy_cost_fraction: c(0.25),
            risk_management_efficiency: D::variable(0.65, 0),
        });
        let unhedged = q.unhedged_agency_cost_pct;
        assert_eq!(unhedged.d1[0], 0.);
        assert!((unhedged.val - 7.86 * (high - 0.20)).abs() < 1e-14);
    }
}

#[test]
fn short_bond_duration_is_conserved_after_call_and_default_reductions() {
    let c = D::from_value;
    let q = evaluate_sarkar_hong_callable_corporate_bond_effective_duration(
        &SarkarHongCallableDurationSpec {
            risk_free_rate: c(0.06),
            firm_coverage_ratio: c(1.1),
            interest_rate_volatility: c(0.02),
            asset_value_volatility: c(0.3),
            straight_bond_duration: D::variable(0.25, 0),
        },
    );
    let realized = q.effective_callable_bond_duration;
    assert!((0. ..=0.25).contains(&realized.val));
    let total = realized + q.call_option_duration_compression + q.default_risk_duration_reduction;
    assert!((total.val - 0.25).abs() < 2e-16);
    assert!((total.d1[0] - 1.).abs() < 5e-16);
}

#[test]
fn refunding_costs_affect_the_decision_but_are_not_paid_to_the_bondholder() {
    let c = D::from_value;
    for (spot, cost, vol) in [
        (100., 0., 0.),
        (103., 4., 0.),
        (105., 4., 0.),
        (99., 0., 0.3),
    ] {
        let q = evaluate_king_mauer_callable_bond_refunding_efficiency(
            &KingMauerCallableRefundingSpec {
                straight_bond_market_value: c(spot),
                effective_call_price: c(100.),
                refunding_transaction_cost: D::variable(cost, 0),
                yield_volatility_sigma: c(vol),
                credit_upgrade_refunding_incentive: c(0.),
            },
        );
        let savings = q.net_refunding_savings_pv;
        assert_eq!(savings.val, spot - 100. - cost);
        assert_eq!(savings.d1[0], -1.);
        let holder = q.callable_bond_equilibrium_price;
        assert_eq!(holder.val, if spot == 105. { 100. } else { spot });
        assert_eq!(holder.d1[0], 0.);
    }
}

#[test]
fn call_announcement_reconciles_with_the_contractual_redemption_cash() {
    let c = D::from_value;
    for (spot, vol) in [(75., 0.), (80., 0.), (95., 0.), (83., 0.015)] {
        let q = evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(
            &VuNonconvertibleBondCallDelaySpec {
                straight_bond_value_pct: c(spot),
                contractual_call_price_pct: c(80.),
                refunding_transaction_cost_pct: D::variable(0., 0),
                covenant_relief_tax_gain_pct: c(0.),
                interest_rate_volatility: c(vol),
            },
        );
        assert_eq!(
            q.net_shareholder_refunding_npv_pct.into_parts(),
            (spot - 80., [-1.], [[0.]])
        );
        let p_hold = if vol == 0. {
            if spot < 80. { 1. } else { 0. }
        } else {
            ((q.optimal_call_trigger_pct.val - spot) / (80. * vol)).norm_cdf()
        };
        assert!(
            (q.bondholder_announcement_wealth_transfer_pct.val - (80. - spot) * p_hold).abs()
                < 1e-14
        );
    }
}

#[test]
fn call_delay_cannot_subtract_an_out_of_the_money_exercise_loss() {
    for (coupon, vol) in [(0.04, 0.015), (0.04, 0.), (0.10, 0.)] {
        let q = evaluate_ederington_stock_refunding_call_optimal_delay_yield(
            &EderingtonStockRefundingCallDelaySpec::<f64> {
                bond_coupon_rate: coupon,
                prevailing_refunding_yield: 0.04,
                interest_rate_volatility: vol,
                notice_and_refunding_friction: 0.,
                remaining_maturity_years: 5.,
            },
        );
        assert!((q.callable_bond_price_pct - 100.).abs() < 2e-14);
        if vol == 0. {
            assert_eq!(q.call_delay_option_value_pct, 0.);
        }
    }
}

#[test]
fn short_new_treasury_pays_the_specialness_earned_by_the_lender() {
    let c = D::from_value;
    for t in [0.25, 0., 1e-300] {
        let q = evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium(
            &DuffieKrishnamurthySpecialRepoTreasurySpec {
                general_collateral_repo_rate: c(0.),
                initial_repo_specialness_s0: c(0.01),
                specialness_decay_rate_kappa: c(0.),
                short_squeeze_sensitivity_gamma: c(0.),
                short_to_float_ratio_q: c(0.4),
                remaining_auction_cycle_years: D::variable(t, 0),
                modified_duration_d_mod: c(5.),
                dealer_intermediation_haircut_h: c(0.2),
            },
        );
        // At zero GC and constant 1% specialness the lender earns one point per year.
        assert_eq!(q.on_the_run_special_repo_price_premium.d1[0], 1.);
        assert_eq!(q.net_convergence_arbitrage_carry.d1[0], -0.8);
        assert!((q.net_convergence_arbitrage_carry.val + 0.8 * t).abs() <= 1e-15 * t);
        assert_eq!(
            q.annualized_specialness_pickup_rate.into_parts(),
            (16., [0.], [[0.]])
        );
    }
}

#[test]
fn three_step_options_keep_cash_below_one_ulp_of_par() {
    let c = D::from_value;
    let q = evaluate_fabozzi_callable_putable_oas_and_convexity(&FabozziCallablePutableOasSpec {
        initial_short_rate: c(0.),
        rate_drift_per_year: c(0.),
        short_rate_vol: c(0.),
        oas_spread: c(0.),
        coupon_rate: c(0.),
        call_strike_price: D::variable(110., 0),
        put_strike_price: D::variable(90., 0),
        maturity_years: c(3.),
        yield_shift_dy: c(0.001),
    });
    // Both dates add width² / (4 * distance), up to a relative correction below 1e-18.
    for (p, sign) in [
        (q.embedded_call_option_value, -1.),
        (q.embedded_put_option_value, 1.),
    ] {
        assert!((p.val / 5e-18 - 1.).abs() < 1e-14);
        assert!((p.d1[0] / 5e-19 - sign).abs() < 1e-14);
        assert!((p.d2[0][0] / 1e-19 - 1.).abs() < 1e-14);
    }
    assert_eq!(
        q.embedded_option_identity_error.val,
        q.embedded_call_option_value.val
    );
}

#[test]
fn a_flat_simple_reset_curve_reprices_a_floating_stub_at_par() {
    let c = D::from_value;
    for tau in [0.01, 0.25, 0.8] {
        let q = |qm, cap| {
            evaluate_fabozzi_collared_frn_discount_margin(&FabozziCollaredFrnDiscountMarginSpec {
                par_face: c(100.),
                index_rate_r: D::variable(0.05, 0),
                quoted_margin_qm: c(qm),
                discount_margin_dm: c(0.01),
                cap_strike: c(cap),
                floor_strike: c(-0.02),
                rate_normal_vol_sigma: c(0.01),
                time_to_next_reset_tau1: c(tau),
            })
        };
        let reset = q(0.01, 0.08);
        let price = reset.straight_frn_price;
        assert!((price.val - 100.).abs() < 5e-14);
        assert!(price.d1[0].abs() < 2e-13 && price.d2[0][0].abs() < 1e-12);
        let other = q(0.02, 0.001);
        assert_eq!(
            reset.par_reset_identity_error.into_parts(),
            other.par_reset_identity_error.into_parts()
        );
        let stub = 1. / (1. + 0.06 * tau);
        let annuity = stub * (tau + 1. / 1.06 + 1. / 1.06_f64.powi(2) + 1. / 1.06_f64.powi(3));
        assert!((other.straight_frn_price.val - 100. - annuity).abs() < 5e-14);
        assert!(
            (other.interest_rate_duration.val
                + other.straight_frn_price.d1[0] / other.straight_frn_price.val)
                .abs()
                < 2e-15
        );
    }
}

#[test]
fn a_negative_breakeven_still_zeroes_immediate_savings() {
    let mut spec = KalotayFabozziRefundingEfficiencySpec::<f64> {
        notional_par_n: 100.,
        existing_coupon_rate_c_old: 0.003,
        refunding_market_yield_y_ref: 0.01,
        call_strike_price_k_call: 106.,
        refunding_issuance_cost_c_iss: 0.1,
        yield_volatility_sigma_y: 0.,
        deferral_option_horizon_t_c: 1.5,
        remaining_maturity_years_t: 10.,
    };
    let solve = evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency;
    spec.refunding_market_yield_y_ref = solve(&spec).breakeven_refunding_yield_rate;
    assert!(spec.refunding_market_yield_y_ref < 0.);
    let rerated = solve(&spec);
    assert!(rerated.net_present_value_refunding_savings.abs() < 1e-12);
    assert_eq!(rerated.forfeited_waiting_option_time_value, 0.);
}

#[test]
fn deeply_discounted_floating_principal_retains_its_spread_duration() {
    let c = D::from_value;
    for y in [10., 1e5, 1e8] {
        let q =
            evaluate_fabozzi_collared_frn_discount_margin(&FabozziCollaredFrnDiscountMarginSpec {
                par_face: c(100.),
                index_rate_r: c(0.),
                quoted_margin_qm: c(0.),
                discount_margin_dm: D::variable(y, 0),
                cap_strike: c(0.),
                floor_strike: c(0.),
                rate_normal_vol_sigma: c(0.),
                time_to_next_reset_tau1: c(0.25),
            });
        let spread = q.spread_duration_dm;
        let stub = 0.25 / (1. + 0.25 * y);
        let annual = 1. / (1. + y);
        assert!((spread.val / (stub + 3. * annual) - 1.).abs() < 1e-14);
        assert!((spread.d1[0] / (stub * stub + 3. * annual * annual) + 1.).abs() < 1e-14);
    }
}
