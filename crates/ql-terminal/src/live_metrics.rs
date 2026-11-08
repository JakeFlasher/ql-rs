use super::*;

pub(super) fn range2(a: &[f64], b: &[f64]) -> (f64, f64) {
    padded_finite_range(a.iter().chain(b).copied())
}

pub(super) fn range3(a: &[f64], b: &[f64], c: &[f64]) -> (f64, f64) {
    padded_finite_range(a.iter().chain(b).chain(c).copied())
}

fn padded_finite_range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut values = values.filter(|x| x.is_finite());
    let Some(first) = values.next() else {
        return (-1.0, 1.0);
    };
    let (lo, hi) = values.fold((first, first), |(lo, hi), value| {
        (lo.min(value), hi.max(value))
    });
    let pad = ((hi - lo).abs() * 0.08).max(1e-6);
    (lo - pad, hi + pad)
}

pub(super) fn monotone_convex_clark_saccr_rvol_cartea_live_metric(
    m: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    let c = FlatForwardCurve::new(m.ref_date, m.ois_quotes[0]);
    let hw = ql_curves::bootstrap_hagan_west_monotone_convex_curve(
        &ql_curves::HaganWestMonotoneConvexBootstrapSpec {
            reference_date: m.ref_date,
            pillar_times: vec![1.0, 2.0, 5.0],
            par_swap_quotes: m.ois_quotes.to_vec(),
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: true,
            query_time: 2.0,
        },
    );
    let sw = ql_rates::price_piterbarg_quasi_gaussian_amortizing_swaption(
        &ql_rates::PiterbargQuasiGaussianAmortizingSwaptionSpec {
            option_expiry: 1.0,
            second_exercise_time: None,
            swap_times: vec![1.0, 2.0, 3.0],
            period_notionals: vec![1.0, 0.9],
            strike: m.ois_quotes[0],
            mean_reversion: 0.05,
            sigma0: 0.01 + m.eq_vol * 0.02,
            local_vol_skew_b: 0.0,
            cms_pay_delay: 0.0,
            is_payer: true,
        },
        &c,
        &c,
    );
    let fx = ql_fx::calibrate_clark_fx_delta_smile(&ql_fx::ClarkFxDeltaConventionSpec {
        spot: 1.10,
        r_dom: m.ois_quotes[0],
        r_for: m.fwd_quotes[0],
        expiry: 1.0,
        atm_vol: 0.12 + m.eq_vol * 0.1,
        rr_25d: 0.0,
        market_strangle_25d: 0.01,
        is_premium_included_delta: false,
        is_forward_delta: false,
        query_strike: 1.10,
    });
    let rv =
        ql_vol::evaluate_gatheral_gyongy_lsv_leverage(&ql_vol::GatheralLsvGyongyLeverageSpec {
            forward: m.eq_spot,
            strike: m.eq_spot,
            expiry: 1.0,
            svi_a: (m.eq_vol * m.eq_vol).max(1e-4),
            svi_b: 0.2,
            svi_rho: -0.3,
            svi_m: 0.0,
            svi_sigma: 0.2,
            dw_dt_atm: 0.04,
            heston_v0: 0.04,
            heston_theta: 0.04,
            heston_kappa: 1.0,
            heston_eta: 0.5,
            heston_rho: -0.7,
        });
    let sac = ql_xva::compute_green_saccr_lifetime_kva_mva(&ql_xva::GreenSaCcrLifetimeKvaMvaSpec {
        time_grid: vec![0.0, 1.0, 2.0],
        trade_notional: 1.0e6,
        trade_maturity: 5.0,
        initial_mtm: 0.0,
        mtm_volatility: 0.1,
        collateral_threshold: 0.0,
        initial_margin_ratio: 0.1,
        counterparty_pd: 0.02 + credit_bump,
        counterparty_lgd: 0.6,
        cva_risk_weight: 0.5,
        capital_ratio_requirement: 0.08,
        hurdle_rate_gamma_k: 0.1,
        funding_spread_sf: 0.01,
        mva_spread_sm: 0.01,
        risk_free_rate: m.ois_quotes[0],
    });
    let greg = ql_xva::allocate_gregory_netting_set_xva(&ql_xva::GregoryNettingSetAllocationSpec {
        trade_weights: vec![1.0, 1.0],
        trade_expected_mtms: vec![1.0, -1.0],
        trade_exposure_vols: vec![0.2, 0.2],
        correlation_matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        collateral_fraction: 0.0,
        horizon: 1.0,
        num_steps: 4,
        risk_free_rate: m.ois_quotes[0],
        cpty_hazard_rate: 0.02 + credit_bump,
        cpty_lgd: 0.6,
        own_hazard_rate: 0.01,
        own_lgd: 0.6,
        funding_spread: 0.01,
        colva_spread: 0.01,
    });
    let rough = ql_models::evaluate_bayer_friz_gatheral_markovian_rough(
        &ql_models::BayerFrizGatheralMarkovianRoughSpec {
            spot: m.eq_spot,
            strike: m.eq_spot,
            expiry: 1.0,
            rate: m.ois_quotes[0],
            div_yield: 0.0,
            xi0: (m.eq_vol * m.eq_vol).max(1e-4),
            eta: 1.0,
            rho: -0.7,
            hurst: 0.1,
            num_markov_factors: 4,
            is_call: true,
        },
    );
    let cli = ql_exotics::price_bouzoubaa_reverse_and_global_cliquet(
        &ql_exotics::BouzoubaaReverseAndGlobalCliquetSpec {
            notional: 1.0,
            rate: m.ois_quotes[0],
            div_yield: 0.0,
            reset_times: vec![0.5, 1.0],
            forward_vols: vec![m.eq_vol, m.eq_vol],
            forward_skews: vec![0.0, 0.0],
            initial_coupon_cmax: 0.0,
            local_floor: -0.1,
            local_cap: 0.1,
            global_floor: -0.2,
            global_cap: 0.2,
            is_reverse_cliquet: false,
        },
    );
    let plant = ql_commodities::price_burger_multifuel_tolling_power_plant(
        &ql_commodities::BurgerMultiFuelTollingPlantSpec {
            power_forwards: vec![80.0, 80.0],
            gas_forwards: vec![20.0, 20.0],
            coal_forwards: vec![15.0, 15.0],
            carbon_forwards: vec![50.0, 50.0],
            dispatch_times: vec![0.25, 0.75],
            capacity_mw: 100.0,
            period_hours: 1.0,
            gas_heat_rate: 2.0,
            gas_emission_factor: 0.4,
            gas_vom_cost: 2.0,
            coal_heat_rate: 2.5,
            coal_emission_factor: 0.8,
            coal_vom_cost: 1.0,
            vol_power: 0.2,
            vol_gas: 0.2,
            vol_coal: 0.2,
            vol_carbon: 0.2,
            rho_power_gas: 0.2,
            rho_power_coal: 0.2,
            rho_power_carbon: 0.2,
            rho_gas_coal: 0.2,
            start_up_cost: 100.0,
            min_load_fraction: 0.5,
            part_load_heat_rate_penalty: 0.1,
            risk_free_rate: m.ois_quotes[0],
        },
    );
    let exec = ql_portfolio::solve_cartea_jaimungal_alpha_execution(
        &ql_portfolio::CarteaJaimungalAlphaExecutionSpec {
            initial_inventory: 1.0,
            horizon: 1.0,
            num_steps: 8,
            temporary_impact_k: 1.0,
            permanent_impact_b: 0.1,
            inventory_penalty_phi: 0.2,
            terminal_penalty_a: 0.0,
            initial_alpha_signal: 0.1,
            alpha_mean_reversion_kappa: 1.0,
            alpha_volatility: 0.2,
        },
    );
    let paleo = ql_portfolio::solve_paleologo_factor_neutral_portfolio(
        &ql_portfolio::PaleologoFactorNeutralAlphaSpec {
            raw_alphas: vec![1.0, 2.0],
            factor_loadings_b: vec![vec![1.0], vec![1.0]],
            factor_covariance_omega: vec![vec![1.0]],
            sample_idio_variances: vec![0.1, 0.2],
            idio_shrinkage_xi: 0.5,
            idio_risk_aversion: 1.0,
            factor_risk_aversion: 1.0,
            factor_crowding_scores: vec![0.0, 0.0],
            crowding_penalty_lambda: 0.0,
        },
    );
    let aad = ql_dml::evaluate_glasserman_malliavin_checkpointed_aad(
        &ql_dml::GlassermanMalliavinCheckpointedMcSpec {
            spot: m.eq_spot,
            strike: m.eq_spot,
            rate: m.ois_quotes[0],
            div_yield: 0.0,
            base_vol: m.eq_vol,
            local_vol_skew: 0.0,
            expiry: 1.0,
            num_steps: 8,
            num_checkpoints: 2,
        },
    );
    hw.query_discount_factor.val()
        + sw.european_amortizing_npv.val()
        + fx.query_call_price.val()
        + rv.implied_vol.val()
        + sac.lifetime_kva.val()
        + greg.netted_total_xva.val()
        + rough.option_price.val()
        + cli.npv.val()
        + plant.tolling_plant_npv.val()
        + exec.expected_execution_cost_net_of_alpha.val()
        + paleo.expected_active_return.val()
        + aad.call_price.val()
}

pub(super) fn ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_live_metric(
    market: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    let x = |v: f64, b: f64| v + b * credit_bump;
    let ang = ql_curves::evaluate_ang_piazzesi_macro_affine_yield(
        &ql_curves::AngPiazzesiMacroAffineYieldSpec {
            short_rate: x(0.035, 0.001),
            inflation: x(0.021, 0.001),
            output_gap: 0.008 + market.eq_vol * 0.01,
            risk_aversion: 2.0,
            maturity: 5.0,
            liquidity_premium: x(0.004, 0.001),
        },
    );
    let berg = ql_vol::evaluate_bergomi_forward_variance(&ql_vol::BergomiForwardVarianceSpec {
        spot_variance: market.heston_params.v0,
        long_run_variance: market.heston_params.theta,
        mean_reversion: market.heston_params.kappa,
        vol_of_vol: market.heston_params.sigma_v,
        correlation: market.heston_params.rho,
        expiry: 2.0,
    });
    let gordy = ql_credit::evaluate_gordy_asrf_granularity(&ql_credit::GordyAsrfGranularitySpec {
        default_probability: 0.025 + credit_bump,
        loss_given_default: 0.6,
        asset_correlation: 0.18,
        confidence_level: 0.999,
        granularity_adjustment: 0.025,
        recovery_volatility: 0.12,
    });
    let pyk = ql_xva::evaluate_pykhtin_mpor_exposure(&ql_xva::PykhtinMporExposureSpec {
        mark_to_market: 12.0,
        exposure_volatility: 4.5,
        mpor_years: 0.04,
        hazard_rate: 0.025 + credit_bump,
        loss_given_default: 0.6,
        collateral_fraction: 0.65,
    });
    let kun = ql_exotics::evaluate_kunitomo_ikeda_curved_barrier(
        &ql_exotics::KunitomoIkedaCurvedBarrierRebateSpec {
            spot: market.eq_spot + 10.0,
            strike: 100.0,
            barrier: 118.0,
            volatility: market.eq_vol,
            expiry: 1.5,
            rebate: 1.2,
        },
    );
    let gib = ql_commodities::evaluate_gibson_schwartz_convenience_yield(
        &ql_commodities::GibsonSchwartzConvenienceYieldSpec {
            spot_price: 78.0,
            convenience_yield: 0.035,
            mean_reversion: 0.9,
            spot_volatility: 0.28,
            yield_volatility: 0.18,
            correlation: -0.25,
        },
    );
    let bauer = ql_fixed_income::evaluate_bauer_rudebusch_qe_signaling(
        &ql_fixed_income::BauerRudebuschQeSignalingSpec {
            yield_level: market.ois_quotes[0],
            duration: 6.2,
            qe_shock: -0.01,
            liquidity_premium: 0.006,
            convexity: 42.0,
            maturity: 7.0,
        },
    );
    let fx = ql_fx::evaluate_bekaert_hodrick_fx_predictability(
        &ql_fx::BekaertHodrickFxPredictabilitySpec {
            spot_fx: 1.1,
            domestic_rate: market.ois_quotes[0],
            foreign_rate: 0.025,
            carry: 0.012,
            risk_premium: 0.008 + credit_bump,
            horizon: 1.5,
        },
    );
    let alloc = ql_portfolio::evaluate_kalkbrener_axiomatic_allocation(
        &ql_portfolio::KalkbrenerAxiomaticAllocationSpec {
            expected_return: 0.075,
            volatility: market.eq_vol,
            correlation: 0.35,
            risk_aversion: 3.0,
            capital: 100.0,
            concentration_limit: 0.25,
        },
    );
    let impact = ql_portfolio::evaluate_obizhaeva_wang_transient_impact(
        &ql_portfolio::ObizhaevaWangTransientImpactSpec {
            order_size: 1000.0,
            volatility: market.eq_vol,
            liquidity: 0.015,
            resilience: 2.2,
            horizon: 0.5,
            permanent_impact: 0.00008,
        },
    );
    let bns = ql_dml::evaluate_bns_quarticity(&ql_dml::BnsQuarticitySpec {
        realized_variance: 0.032,
        realized_quarticity: 0.00012,
        intervals: 78.0,
        noise_variance: 0.000004,
        kernel_bandwidth: 3.5,
        drift: 0.001,
    });
    let merton = ql_models::evaluate_merton_consumption_capm_equity_premium(
        &ql_models::MertonConsumptionCapmSpec {
            consumption_growth: 0.02,
            consumption_volatility: market.eq_vol * 0.09,
            covariance_with_market: 0.006,
            relative_risk_aversion: 3.0,
            risk_free_rate: market.ois_quotes[0],
            horizon: 1.5,
        },
    );
    0.08 * ang.yield_rate
        + 0.10 * berg.forward_variance
        + 0.12 * gordy.unexpected_capital
        + 0.07 * pyk.cva
        + 0.06 * kun.curved_barrier_pv
        + 0.08 * gib.futures_price
        + 0.06 * bauer.yield_response
        + 0.08 * fx.predicted_forward
        + 0.10 * alloc.optimal_allocation
        + 0.06 * impact.execution_cost
        + 0.10 * bns.bias_corrected_variance
        + 0.09 * merton.equity_premium
}
