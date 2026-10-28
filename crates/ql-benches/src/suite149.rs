use super::*;

/// Suite 149 workload evaluating all 12 domain models over generic `T: Real`.
#[inline]
pub fn suite149_workloads<T: Real>(x: [T; 4]) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let hs = ql_curves::evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(
        &ql_curves::HoSaundersDealerInterestMarginSpec {
            arrival_inelasticity_markup_bps: T::from_f64(18.0) + T::from_f64(1.0) * x0,
            bank_risk_aversion: T::from_f64(2.5) + T::from_f64(0.1) * x1,
            refinancing_rate_volatility: T::from_f64(0.015) + T::from_f64(0.001) * x2,
            transaction_block_size: T::from_f64(1.4) + T::from_f64(0.1) * x3,
            inventory_imbalance: T::from_f64(0.25),
        },
    );

    let mikk = ql_fixed_income::evaluate_mikkelson_convertible_debt_forced_conversion_signaling(
        &ql_fixed_income::MikkelsonConvertibleForcedConversionSpec {
            conversion_value_pct_par: T::from_f64(124.0) + T::from_f64(2.0) * x0,
            call_price_pct_par: T::from_f64(104.0) + T::from_f64(1.0) * x1,
            corporate_tax_rate: T::from_f64(0.28) + T::from_f64(0.01) * x2,
            lost_interest_shield_pct_equity: T::from_f64(3.2) + T::from_f64(0.1) * x3,
            adverse_signaling_intensity: T::from_f64(1.15),
        },
    );

    let fm = ql_credit::evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(
        &ql_credit::FreyMcNeilDependentDefaultsCdoSpec {
            marginal_default_probability: T::from_f64(0.03) + T::from_f64(0.002) * x0,
            latent_factor_correlation: T::from_f64(0.24) + T::from_f64(0.01) * x1,
            inverse_tail_degrees_of_freedom: T::from_f64(0.20) + T::from_f64(0.01) * x2,
            senior_attachment_point: T::from_f64(0.12) + T::from_f64(0.005) * x3,
            loss_given_default: T::from_f64(0.60),
        },
    );

    let rub = ql_vol::evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(
        &ql_vol::RubinsteinImpliedBinomialTreeSmileSpec {
            prior_atm_volatility: T::from_f64(0.22) + T::from_f64(0.01) * x0,
            risk_neutral_skewness: T::from_f64(-0.65) + T::from_f64(0.03) * x1,
            risk_neutral_excess_kurtosis: T::from_f64(1.4) + T::from_f64(0.05) * x2,
            log_moneyness: T::from_f64(-0.15) + T::from_f64(0.01) * x3,
            maturity_years: T::from_f64(0.75),
        },
    );

    let tit = ql_xva::evaluate_titman_asymmetric_information_defaultable_swap_choice(
        &ql_xva::TitmanAsymmetricInfoSwapChoiceSpec {
            pooling_long_term_credit_spread_bps: T::from_f64(165.0) + T::from_f64(5.0) * x0,
            good_borrower_short_spread_bps: T::from_f64(75.0) + T::from_f64(3.0) * x1,
            floating_rate_distress_cost_bps: T::from_f64(55.0) + T::from_f64(2.0) * x2,
            interest_rate_volatility: T::from_f64(0.016) + T::from_f64(0.001) * x3,
            swap_default_probability: T::from_f64(0.04),
        },
    );

    let dus = ql_commodities::evaluate_dusak_commodity_futures_systematic_capm_risk_premium(
        &ql_commodities::DusakCommodityFuturesCapmSpec {
            commodity_standalone_volatility: T::from_f64(0.26) + T::from_f64(0.01) * x0,
            market_portfolio_volatility: T::from_f64(0.16) + T::from_f64(0.005) * x1,
            commodity_market_correlation: T::from_f64(0.08) + T::from_f64(0.01) * x2,
            market_excess_return: T::from_f64(0.06) + T::from_f64(0.002) * x3,
            residual_hedging_imbalance: T::from_f64(0.12),
        },
    );

    let dorn = ql_fx::evaluate_dornbusch_sticky_price_exchange_rate_overshooting(
        &ql_fx::DornbuschExchangeRateOvershootingSpec {
            permanent_monetary_expansion: T::from_f64(0.05) + T::from_f64(0.002) * x0,
            money_demand_interest_semi_elasticity: T::from_f64(1.8) + T::from_f64(0.05) * x1,
            goods_price_adjustment_speed: T::from_f64(0.45) + T::from_f64(0.02) * x2,
            real_exchange_rate_demand_sensitivity: T::from_f64(0.60) + T::from_f64(0.02) * x3,
            elapsed_horizon_years: T::from_f64(0.5),
        },
    );

    let bs = ql_exotics::evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(
        &ql_exotics::BoyleSchwartzEquityLinkedGuaranteeSpec {
            initial_account_value: T::from_f64(100.0) + T::from_f64(2.0) * x0,
            guaranteed_floor_amount: T::from_f64(105.0) + T::from_f64(1.0) * x1,
            equity_fund_volatility: T::from_f64(0.22) + T::from_f64(0.01) * x2,
            risk_free_rate: T::from_f64(0.04) + T::from_f64(0.001) * x3,
            mortality_hazard_rate: T::from_f64(0.009),
            contract_maturity_years: T::from_f64(8.0),
        },
    );

    let bsl = ql_portfolio::evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(
        &ql_portfolio::BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: T::from_f64(0.065) + T::from_f64(0.002) * x0,
            equity_volatility: T::from_f64(0.16) + T::from_f64(0.005) * x1,
            dividend_yield_mean_reversion: T::from_f64(0.25) + T::from_f64(0.01) * x2,
            short_rate_mean_reversion: T::from_f64(0.35) + T::from_f64(0.01) * x3,
            relative_risk_aversion: T::from_f64(3.5),
            horizon_years: T::from_f64(10.0),
        },
    );

    let eo =
        ql_portfolio::evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(
            &ql_portfolio::EasleyOHaraTradeSizeAdverseSelectionSpec {
                information_event_probability: T::from_f64(0.35) + T::from_f64(0.02) * x0,
                informed_trader_fraction: T::from_f64(0.28) + T::from_f64(0.01) * x1,
                uninformed_large_trade_fraction: T::from_f64(0.22) + T::from_f64(0.01) * x2,
                fundamental_value_range_bps: T::from_f64(120.0) + T::from_f64(4.0) * x3,
                block_to_small_size_ratio: T::from_f64(5.0),
            },
        );

    let bns = ql_dml::evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(
        &ql_dml::BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: T::from_f64(0.032) + T::from_f64(0.001) * x0,
            realized_fourth_power_sum: T::from_f64(0.000045) + T::from_f64(0.000002) * x1,
            intraday_intervals_m: T::from_f64(78.0) + T::from_f64(2.0) * x2,
            prior_integrated_variance_uncertainty: T::from_f64(0.00018) + T::from_f64(0.00001) * x3,
            prior_integrated_variance_mean: T::from_f64(0.026),
        },
    );

    let mank = ql_models::evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
        &ql_models::MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: T::from_f64(0.02) + T::from_f64(0.001) * x0,
            aggregate_recession_drop: T::from_f64(0.035) + T::from_f64(0.002) * x1,
            affected_population_fraction: T::from_f64(0.12) + T::from_f64(0.005) * x2,
            relative_risk_aversion: T::from_f64(3.0) + T::from_f64(0.1) * x3,
            recession_equity_sensitivity: T::from_f64(2.5),
        },
    );

    T::from_f64(0.15) * hs.total_pure_dealer_margin_bps
        + T::from_f64(0.04) * mikk.post_call_convertible_value_pct
        + T::from_f64(0.05) * fm.senior_tranche_spread_bps
        + T::from_f64(15.0) * rub.implied_tree_volatility
        + T::from_f64(0.04) * tit.swap_financing_net_savings_bps
        + T::from_f64(1.20) * dus.total_expected_futures_return_pct
        + T::from_f64(25.0) * dorn.horizon_exchange_rate_response
        + T::from_f64(0.05) * bs.annual_guarantee_rider_bps
        + T::from_f64(4.00) * bsl.strategic_equity_weight
        + T::from_f64(0.06) * eo.large_block_bid_ask_spread_bps
        + T::from_f64(50.0) * bns.filtered_integrated_variance
        + T::from_f64(0.50) * mank.concentrated_shock_equity_premium_pct
}

/// Benchmark runner for Suite 149.
pub fn benchmark_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
    scale: usize,
) -> ComparisonRow {
    let cfg = config(scale);
    let x0 = [0.5_f64, 0.4_f64, 0.3_f64, 0.6_f64];
    let h = 1e-5_f64;

    let baseline = move || {
        let mut z = suite149_workloads(std::hint::black_box(x0));
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            z += (suite149_workloads(std::hint::black_box(xp))
                - suite149_workloads(std::hint::black_box(xm)))
                / (2.0 * h);
        }
        for _ in 0..20 {
            std::hint::black_box(suite149_workloads(std::hint::black_box(x0)));
        }
        z
    };

    let sota = move || {
        let xd: [Dual<4>; 4] = [
            Dual::variable(x0[0], 0),
            Dual::variable(x0[1], 1),
            Dual::variable(x0[2], 2),
            Dual::variable(x0[3], 3),
        ];
        let out = suite149_workloads(xd);
        out.val + out.d.iter().sum::<f64>()
    };

    run_comparison(
        "149_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf",
        "Ho-Saunders-Dealer-Margin / Mikkelson-Forced-Conversion / Frey-McNeil-Latent-Tail-CDO / Rubinstein-Implied-Tree-Smile / Titman-Asymmetric-Swap-Choice / Dusak-Commodity-CAPM-Beta / Dornbusch-FX-Overshooting / Boyle-Schwartz-Equity-Guarantee / BSL-Strategic-Allocation / Easley-OHara-Trade-Size-Spread / BNS-Realized-Vol-Error-CLT / Mankiw-Shock-Concentration-SDF AD",
        cfg,
        1e-5,
        baseline,
        sota,
    )
}
