use ql_ad::{Dual2, Real};
use ql_xva::*;

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-12 * expected.abs(),
        "{got:.17e} vs {expected:.17e}"
    );
}

#[test]
fn positive_receivable_has_no_own_default_gain() {
    type J = Dual2<2>;
    let c = J::from_value;
    for (counterparty, funding) in [(0., 0.), (0.04, 0.01)] {
        let v = evaluate_brigo_francischello_pallavicini_closeout_xva(
            &BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                risk_free_mark_to_market_v0: c(100.),
                counterparty_hazard_rate_lambda_c: c(counterparty),
                institution_hazard_rate_lambda_b: J::variable(0.15, 1),
                counterparty_lgd_c: c(0.6),
                institution_lgd_b: J::variable(0.6, 0),
                uncollateralized_funding_spread_sf: c(funding),
                maturity_years_t: c(5.),
            },
        );
        let loss = 0.6 * counterparty + funding;
        let rate = counterparty + 0.15 + funding;
        let linear = 100. * (1. + loss * (-rate * 5.).exp_m1() / rate);
        let recursive = 100. * (-loss * 5.).exp();
        for (x, expected) in [
            (v.replacement_effective_spread, loss),
            (v.replacement_closeout_valuation, recursive),
            (v.risk_free_closeout_valuation, linear),
            (v.closeout_convention_xva_wedge, recursive - linear),
        ] {
            close(x.val, expected);
            assert_eq!(x.d1[0], 0.);
            assert_eq!(x.d2[0], [0., 0.]);
            if loss == 0. {
                assert_eq!(x.d1[1], 0.);
                assert_eq!(x.d2[1], [0., 0.]);
            }
        }
    }
}

fn closeout<T: Real>(
    mark: T,
    sigma: T,
    own: T,
    rate: T,
    t: T,
) -> BrigoBuescuMoriniCloseoutMetrics<T> {
    evaluate_brigo_buescu_morini_closeout_convention_cva(&BrigoBuescuMoriniCloseoutSpec {
        risk_free_mtm_value: mark,
        exposure_volatility: sigma,
        counterparty_hazard_rate: T::from_f64(0.04),
        institution_hazard_rate: own,
        counterparty_recovery: T::from_f64(0.40),
        institution_recovery: T::from_f64(0.35),
        risk_free_rate: rate,
        maturity: t,
    })
}

#[test]
fn substitution_matches_the_borrowers_unilateral_loss_on_either_side() {
    // Brigo, Buescu & Morini §4.1. A default by the lender leaves
    // the borrower's outstanding debt exposed to its own credit.
    for (mark, hazard, lgd) in [(1., 0.04, 0.6), (-1., 0.1, 0.65), (0., 0.1, 0.65)] {
        let v = closeout(mark, 0., 0.1, 0., 5.);
        let rf = 1e4 * mark * lgd * hazard * (-(-0.7_f64).exp_m1()) / 0.14;
        let rep = 1e4 * mark * lgd * (-(-hazard * 5.).exp_m1());
        close(v.risk_free_closeout_bcva_bps, rf);
        close(v.replacement_closeout_bcva_bps, rep);
        close(v.closeout_convention_discrepancy_bps, rep - rf);
        if mark >= 0. {
            close(v.default_contagion_dva_jump_bps, 0.);
        }
    }
    let short = closeout(1., 0., 1e-20, -0.04, 2.);
    close(
        short.closeout_convention_discrepancy_bps,
        1e4 * 0.6 * 0.04 * 2e-20,
    );
}

#[test]
fn gaussian_closeout_vega_and_signed_discount_are_regular() {
    type J = Dual2<2>;
    let c = J::from_value;
    let v = closeout(
        c(0.),
        J::variable(0.25, 0),
        c(0.),
        J::variable(-0.04, 1),
        c(4.),
    );
    let price = 1e4 * 0.6 * 0.04 * 4. * 0.5 / std::f64::consts::TAU.sqrt();
    for x in [
        v.risk_free_closeout_bcva_bps,
        v.replacement_closeout_bcva_bps,
    ] {
        close(x.val, price);
        close(x.d1[0], price / 0.25);
        close(x.d1[1], -2. * price);
        close(x.d2[1][1], 16. / 3. * price);
        close(x.d2[0][1], -8. * price);
    }
    close(v.closeout_convention_discrepancy_bps.val, 0.);
}

#[test]
fn replacement_weight_restores_only_excluded_joint_default_cash() {
    for (asset, liability) in [(1., 0.), (0., 1.), (1., 1.)] {
        let unilateral = 0.6 * (0.2 * asset - 0.4 * liability);
        for weight in [0., 0.5, 1.] {
            let v =
                evaluate_gregory_german_close_out_convention_xva(&GregoryGermanCloseOutXvaSpec {
                    expected_positive_exposure: asset,
                    expected_negative_exposure: liability,
                    counterparty_default_prob: 0.2,
                    institution_default_prob: 0.4,
                    replacement_closeout_weight: weight,
                });
            let excluded = 0.6 * 0.2 * 0.4 * 0.5 * (asset - liability);
            close(v.risk_free_closeout_bcva, unilateral - excluded);
            close(
                v.replacement_closeout_bcva,
                unilateral - (1. - weight) * excluded,
            );
            close(v.closeout_convention_wedge, weight * excluded);
        }
    }
}

fn bsde<T: Real>(
    v0: T,
    sigma: T,
    alpha: T,
    borrow: T,
) -> CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T> {
    evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(&CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
        clean_derivative_mtm_v0: v0,
        collateralization_fraction_alpha: alpha,
        unsecured_borrowing_spread_s_b: borrow,
        unsecured_lending_spread_s_l: T::from_f64(0.01),
        counterparty_default_spread_s_c: T::from_f64(0.02),
        hedger_default_spread_s_h: T::from_f64(0.02),
        exposure_volatility_sigma_v: sigma,
        maturity_years_t: T::from_f64(5.),
    })
}

#[test]
fn full_variation_margin_covers_both_sides_and_liabilities_do_not_borrow() {
    type J = Dual2<1>;
    let c = J::from_value;
    let borrow = J::variable(0.08, 0);
    for v in [-12.5, 0., 12.5] {
        let covered = bsde(c(v), c(8.5), c(1.), borrow);
        assert_eq!(
            covered.xva_adjusted_all_in_price.into_parts(),
            c(v).into_parts()
        );
    }
    let liability = bsde(c(-100.), c(0.), c(0.5), borrow);
    let factor = -(-0.2_f64).exp_m1() / 0.04 * 0.5;
    let first = -100. * 0.03 * factor;
    close(liability.linear_first_order_xva.val, first);
    close(
        liability.recursive_funding_feedback_wedge.val,
        -first * 0.01 * factor,
    );
    assert_eq!(liability.nonlinear_bsde_total_xva.d1, [0.]);
    let asset = bsde(c(100.), c(0.), c(0.5), borrow);
    close(
        asset.nonlinear_bsde_total_xva.d2[0][0],
        -200. * factor.powi(2),
    );
}

#[test]
fn symmetric_funding_keeps_the_signed_mark_and_tiny_feedback() {
    for sigma in [0., 0.4, 1e20] {
        for alpha in [0.35, 1. - f64::EPSILON] {
            let v = bsde(1., sigma, alpha, 0.01);
            let factor = (1. - alpha) * (-(-0.2_f64).exp_m1()) / 0.04;
            let first = 0.03 * factor;
            close(v.linear_first_order_xva, first);
            close(v.recursive_funding_feedback_wedge, -first * 0.01 * factor);
            close(v.nonlinear_bsde_total_xva, first * (1. - 0.01 * factor));
        }
    }
}

#[test]
fn collateral_reuse_only_mitigates_funding_while_vm_covers_credit() {
    type J = Dual2<2>;
    let c = J::from_value;
    for reuse in [0., 0.78, 1.] {
        let v = evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
            &PallaviciniPeriniBrigoFundingConfig {
                collateralization_fraction: J::variable(0.62, 0),
                csa_remuneration_spread: c(0.0012),
                treasury_borrowing_spread: c(0.0132),
                counterparty_credit_spread: J::variable(0.0215, 1),
                rehypothecation_fraction: c(reuse),
            },
        );
        let value = |a: f64| 7560. * (a * 0.0012 + (1. - a * reuse) * 0.0132 + (1. - a) * 0.0215);
        for (a, x) in [0., 0.35, 0.7, 1.]
            .into_iter()
            .zip(v.collateralization_sweep_xva_bps)
        {
            close(x.val, value(a));
            close(x.d1[1], 7560. * (1. - a));
        }
        close(v.total_nonlinear_xva_bps.val, value(0.62));
        close(v.residual_closeout_cva_bps.d2[0][1], -7560.);
        close(
            v.funding_mitigation_efficiency.val,
            0.62 * (0.0132 * reuse + 0.0215) / 0.0347,
        );
    }
}

#[test]
fn only_the_liquidity_basis_funds_assets_and_debt_gets_one_default_benefit() {
    for (asset, liability) in [(0.058, 0.), (0., 0.046), (0.05, 0.05)] {
        for basis in [0., 38.] {
            let v = evaluate_morini_prampolini_risky_funding_dva_liquidity(
                &MoriniPrampoliniRiskyFundingSpec {
                    positive_asset_exposure: asset,
                    negative_liability_exposure: liability,
                    bank_default_intensity_bps: 95.,
                    bank_funding_liquidity_basis_bps: basis,
                    bank_recovery_rate: 0.4,
                },
            );
            close(v.eliminated_dva_fva_overlap_bps, 57. * asset);
            close(
                v.pure_liquidity_funding_cost_bps,
                basis * (asset - liability),
            );
            close(
                v.net_risky_funding_adjustment_bps,
                basis * (asset - liability) - 57. * liability,
            );
        }
    }
}

#[test]
fn issuer_band_adds_bid_and_ask_to_the_clean_claim() {
    for v0 in [-1., 0., 1.] {
        let s = BichuchCapponiSturmXvaBandSpec {
            clean_derivative_value: v0,
            exposure_volatility: 0.,
            csa_collateral_fraction: 0.5,
            funding_borrowing_spread: 0.,
            funding_lending_spread: 0.,
            counterparty_lgd_hazard: 0.04,
            institution_lgd_hazard: 0.02,
            repo_hedge_spread: 0.,
            maturity_years: 2.,
        };
        let band = evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(&s);
        // At two-thirds LGD, 3% and 6% issuer and counterparty yields give
        // the same loss rates and the same 9% annuity as this proxy.
        let benchmark = compute_bichuch_capponi_sturm_xva_band(&AsymmetricRateXvaBandSpec {
            clean_claim_value: v0,
            clean_delta_notional: 0.,
            asset_vol: 0.,
            collateral_alpha: 0.5,
            maturity: 2.,
            num_steps: 4,
            dividend_discount_rate: 0.,
            repo_borrow_rate: 0.,
            repo_lend_rate: 0.,
            funding_borrow_rate: 0.,
            funding_lend_rate: 0.,
            collateral_borrow_rate: 0.,
            collateral_lend_rate: 0.,
            own_bond_yield_mu_i: 0.03,
            cpty_bond_yield_mu_c: 0.06,
            own_lgd: 2. / 3.,
            cpty_lgd: 2. / 3.,
        });
        close(
            band.seller_ask_xva_bps,
            1e4 * benchmark.seller_super_hedging_xva,
        );
        close(
            band.buyer_bid_xva_bps,
            1e4 * benchmark.buyer_sub_hedging_xva,
        );
        close(
            band.mid_xva_adjusted_value,
            benchmark.seller_reservation_price,
        );
        let b = evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(
            &BichuchCapponiSturmXvaBandSpec {
                funding_borrowing_spread: 0.03,
                funding_lending_spread: 0.01,
                ..s
            },
        );
        let bid = b.buyer_bid_xva_bps;
        let ask = b.seller_ask_xva_bps;
        assert!(bid <= ask);
        close(b.arbitrage_free_band_width_bps, ask - bid);
        close(b.mid_xva_adjusted_value, v0 + 0.5e-4 * (ask + bid));
    }
}

#[test]
fn credited_swap_concession_reports_its_signed_par_rate_slope() {
    type J = Dual2<1>;
    let c = J::from_value;
    for vol in [0., 0.22] {
        let v = evaluate_duffie_huang_asymmetric_defaultable_swap(&DuffieHuangAsymmetricSwapSpec {
            default_free_swap_rate_bps: c(380.),
            party_a_credit_spread_bps: c(45.),
            party_b_credit_spread_bps: J::variable(165., 0),
            swap_rate_volatility: c(vol),
            swap_duration_exposure_factor: c(0.14),
        });
        close(
            v.credit_asymmetry_pass_through.val,
            v.defaultable_par_swap_rate_bps.d1[0],
        );
        close(
            v.bilateral_swap_rate_concession_bps.val,
            120. * 0.12 * 0.14 * vol * 1.19,
        );
    }
    for rho in [0., -0.5, 0.5] {
        let v = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(
            &DuffieLiuFloatingFixedSpreadSpec {
                fixed_rate_credit_spread_bps: 150.,
                rate_hazard_correlation: rho,
                short_rate_volatility: 0.0005,
                hazard_rate_volatility: 0.018,
                maturity_years: 0.1,
            },
        );
        close(v.rate_hazard_covariance_bps, 0.009 * rho);
        close(
            v.floating_minus_fixed_spread_wedge_bps,
            0.45 * 1.3 * 0.009 * rho,
        );
    }
}

#[test]
fn cross_currency_credit_scales_to_zero_with_hazard() {
    type J = Dual2<1>;
    let c = J::from_value;
    for hazard in [0., 1e-10, 0.02] {
        for fx in [0., 0.11] {
            let v = evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(
                &JarrowTurnbullDefaultableCrossCurrencySwapSpec {
                    counterparty_hazard_rate: J::variable(hazard, 0),
                    interest_rate_volatility: c(0.012),
                    fx_exchange_rate_volatility: c(fx),
                    fx_hazard_wrong_way_correlation: c(0.35),
                    maturity_years: c(5.),
                },
            );
            let ir = 6000. * 0.45 * 0.012 * 5. * (5. / std::f64::consts::TAU).sqrt();
            close(v.single_currency_irs_cva_bps.val, ir * hazard);
            if hazard > 0. {
                close(v.single_currency_irs_cva_bps.d1[0], ir);
            }
            if fx == 0. || hazard == 0. {
                close(v.wrong_way_fx_credit_surcharge_bps.val, 0.);
                close(v.xccs_to_irs_cva_multiplier.val, 1.);
                close(v.cross_currency_swap_cva_bps.val, ir * hazard);
            }
        }
    }
}

#[test]
fn no_credit_no_transfer_and_no_rollover_no_dilution() {
    let v = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(
        &CooperMelloRiskySwapWealthTransferSpec {
            risk_free_swap_rate: 0.001,
            risky_bond_credit_spread_bps: 0.,
            swap_rate_volatility: 0.22,
            firm_rate_correlation: -0.25,
            bondholder_pari_passu_dilution_share: 0.4,
        },
    );
    close(v.equilibrium_swap_default_spread_bps, 0.);
    close(v.bondholder_wealth_transfer_bps, 0.);
    close(v.risky_equilibrium_swap_rate, 0.001);
    assert!(v.swap_to_bond_spread_ratio.is_finite());
    let v = evaluate_titman_asymmetric_information_defaultable_swap_choice(
        &TitmanAsymmetricInfoSwapChoiceSpec {
            pooling_long_term_credit_spread_bps: 165.,
            good_borrower_short_spread_bps: 75.,
            floating_rate_distress_cost_bps: 55.,
            interest_rate_volatility: 0.016,
            swap_default_probability: 0.,
        },
    );
    close(v.swapped_short_debt_total_cost_bps, 75.);
    close(v.swap_default_replacement_surcharge_bps, 0.);
    let v = evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
        &BrunnermeierOehmkeMaturityRatRaceXvaSpec {
            interim_signal_volatility: 0.24,
            fire_sale_liquidation_discount: 0.3,
            short_term_debt_fraction: 0.,
            baseline_long_term_spread_bps: 120.,
            rollover_fragility_intensity: 0.45,
        },
    );
    close(v.total_rat_race_xva_spread_bps, 120.);
    close(v.rollover_rat_race_fva_bps, 0.);
}

fn break_clause<T: Real>(
    v0: T,
    sigma: T,
    cap: T,
    hazard: T,
    exercise: T,
) -> CesariAquilinaFilipovicAmericanCvaReport<T> {
    evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
        &CesariAquilinaFilipovicAmericanCvaConfig {
            current_mark_to_market: v0,
            netting_set_exposure_volatility: sigma,
            csa_margin_threshold: cap,
            counterparty_hazard_rate: hazard,
            break_clause_exercise_intensity: exercise,
        },
    )
}

#[test]
fn break_clause_atom_and_competing_hazards_cover_different_horizons() {
    // At 97.5% mass on zero the lower quantile itself is zero.
    let cutoff = 40_f64.ln() / 4.;
    for eta in [0., cutoff.next_down(), cutoff, cutoff.next_up()] {
        let v = break_clause(0.75, 0., 0.5, 0.03, eta);
        close(v.expected_positive_exposure, 0.5 * (-4. * eta).exp());
        close(
            v.potential_future_exposure_975,
            if eta < cutoff { 0.5 } else { 0. },
        );
        let competing = 0.03 / (0.03 + eta) * (-(-5. * (0.03 + eta)).exp_m1());
        close(v.break_clause_mitigated_cva_bps, 3000. * competing);
    }
    let capped = break_clause(0., 2., 0.5, 0.03, 0.);
    close(capped.potential_future_exposure_975, 0.5);
    // Mean of min((4 Z)⁺, 0.5), integrating over 0 < Z < 1/8.
    close(
        capped.expected_positive_exposure,
        4. * (0_f64.norm_pdf() - 0.125_f64.norm_pdf()) + 0.5 * (-0.125_f64).norm_cdf(),
    );
}

#[test]
fn break_clause_quantile_is_taken_over_the_whole_distribution() {
    type J = Dual2<1>;
    let c = J::from_value;
    let eta = 20_f64.ln() / 4.;
    let v = break_clause(c(0.35), c(0.2), c(1.), c(0.), J::variable(eta, 0));
    // With 5% live probability the 97.5% unconditional point is the
    // median on live scenarios. Its slope follows by implicit inversion.
    close(v.potential_future_exposure_975.val, 0.35);
    close(
        v.potential_future_exposure_975.d1[0],
        -0.8 / 0_f64.norm_pdf(),
    );
    close(v.break_clause_mitigated_cva_bps.val, 0.);
}

#[test]
fn zero_or_negative_deterministic_exposure_requires_no_positive_protection() {
    for mark in [0., -0.1, -1.] {
        let v = break_clause(mark, 0., 0.5, 0.024, 0.4);
        close(v.expected_positive_exposure, 0.);
        close(v.potential_future_exposure_975, 0.);
        close(v.break_clause_mitigated_cva_bps, 0.);
        close(v.peak_to_expected_exposure_ratio, 1.);
    }
}

#[test]
fn competing_defaults_preserve_both_margins_and_reverse_with_the_parties() {
    use ql_ad::Dual;
    use ql_math::FarlieGumbelMorgensternCopula;

    let report = |lc, li, theta| {
        evaluate_gregory_two_faced_bilateral_counterparty_cva(&GregoryTwoFacedBilateralCvaSpec {
            expected_positive_exposure: 1.,
            expected_negative_exposure: 1.,
            counterparty_hazard_rate: lc,
            institution_hazard_rate: li,
            default_correlation: theta,
            maturity_years: 5.,
        })
    };
    for theta in [-0.8, 0., 0.8] {
        let c = Dual::<1>::from_value;
        let law = FarlieGumbelMorgensternCopula { theta: c(theta) };
        let lc = 0.04;
        let sc = (-5_f64 * lc).exp();
        for li in [0., 0.017, 0.1] {
            let v = report(lc, li, theta);
            let first = 1. - law.cdf(c(sc), c((-5. * li).exp())).val;
            close(
                v.bilateral_survival_cva_bps + v.bilateral_survival_dva_bps,
                6000. * first,
            );
            close(
                v.net_bilateral_cva_bps,
                -report(li, lc, theta).net_bilateral_cva_bps,
            );
            assert!(v.survival_contingency_offset_bps >= 0.);
            close(
                v.bilateral_survival_cva_bps + v.survival_contingency_offset_bps,
                6000. * (1. - sc),
            );
            // Integrate the partial derivative of the library copula with
            // respect to the counterparty clock using Simpson's rule.
            let step = 5. / 1024.;
            let mut total = 0.;
            for i in 0..=1024 {
                let t = step * i as f64;
                let surv = law.cdf((Dual::variable(t, 0) * -lc).exp(), c((-li * t).exp()));
                let weight = if i == 0 || i == 1024 {
                    1.
                } else if i % 2 == 0 {
                    2.
                } else {
                    4.
                };
                total -= weight * surv.d[0];
            }
            close(v.bilateral_survival_cva_bps, 6000. * step * total / 3.);
        }
        let tiny = report(1e-20, 1e-20, theta);
        close(
            tiny.survival_contingency_offset_bps,
            3000. * (1. + theta) * 25e-40,
        );
    }
}
