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

fn finite_clamp(value: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback
    }
}

pub(super) fn multicurve_hessian_markov1f_ah_treasury_dk_live_metric(
    m: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    use ql_curves::{
        DiscountedIrsMultiHelper, FixingPolicy, FlatForwardCurve, GlobalBootstrapOptions,
        IndexFixings, IrsSwapInstrument, MultiCurveHelper, MultiCurveSystem, OisSwapInstrument,
        RateIndex, SingleCurveMultiAdapter,
    };
    use ql_fixed_income::{
        BondOptionStrikeType, BondOptionVolQuote, DatedBondOption, DatedFixedBondSpec,
    };
    use ql_inflation::{DkNominalParam, DodgsonKainthModel, DodgsonKainthParams};
    use ql_instruments::{
        DatedFixedBond, DatedOvernightFuture, DatedOvernightFutureRateHelper, DatedPrincipal,
        DatedTreasuryFuture, FixedRateBondSpec, IborCouponForecast, OvernightAveraging,
        OvernightFutureConvexity, TreasuryDeliverable,
    };
    use ql_math::GaussianEnvelopeOptions;
    use ql_models::{AndreasenHugeCalibration, AndreasenHugeConfig, AndreasenHugeQuote};
    use ql_rates::{
        DatedGsrModel, DatedMarkovFunctional, DatedSwapIndex, DatedSwapIndexTerms, MfModelSettings,
        MfPayoffExtrapolation, MfSmilePretreatment, MfSmileSource, PreparedTreasuryQuality,
        TreasuryQualityMeasure,
    };
    use ql_time::{BitsetCalendar, BusinessDayConvention, DayCounter, Frequency, Period};
    use std::sync::Arc;

    let as_of = m.ref_date;
    let dc = DayCounter::Act365Fixed;
    let r0 = finite_clamp(m.ois_quotes[0], 0.002, 0.20, 0.02);
    let r1 = finite_clamp(m.ois_quotes[1], 0.002, 0.20, 0.021);
    let f0 = finite_clamp(m.fwd_quotes[0], 0.002, 0.20, 0.025);
    let f1 = finite_clamp(m.fwd_quotes[1], 0.002, 0.20, 0.026);
    let spot = finite_clamp(m.eq_spot, 15.0, 10_000.0, 100.0);
    let eq_vol = finite_clamp(m.eq_vol, 0.05, 0.80, 0.20);
    let bump_abs = finite_clamp(credit_bump.abs(), 0.0, 0.25, 0.0);
    let flat_ois = FlatForwardCurve::new(as_of, r0);

    // 1. MultiCurveSystem + DatedOvernightFutureRateHelper + exact Dual2 quote Hessian
    let sofr = Arc::new(RateIndex::sofr());
    let fixings = Arc::new(IndexFixings::empty(&sofr));
    let fut = DatedOvernightFuture::try_new(
        Arc::clone(&sofr),
        as_of.add_period(Period::Months(1), false),
        as_of.add_period(Period::Months(4), false),
        OvernightAveraging::Compounded,
    )
    .expect("valid overnight future");
    let fut_helper = DatedOvernightFutureRateHelper::try_with_policy(
        fut,
        as_of,
        fixings,
        FixingPolicy::default(),
        dc.clone(),
        100.0 * (1.0 - r0),
        OvernightFutureConvexity::HullWhite {
            mean_reversion: 0.05,
            sigma: 0.008,
        },
    )
    .expect("valid overnight future rate helper");
    let helpers: Vec<Arc<dyn MultiCurveHelper>> = vec![
        Arc::new(fut_helper),
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            OisSwapInstrument {
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_rate: r0,
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )),
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            OisSwapInstrument {
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_rate: r1,
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )),
        Arc::new(
            DiscountedIrsMultiHelper::new(
                1,
                0,
                IrsSwapInstrument {
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    fixed_rate: f0,
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
            )
            .with_pillar_curve(1)
            .with_float_leg(Frequency::Quarterly, dc.clone())
            .with_curve_day_counter(dc.clone()),
        ),
        Arc::new(
            DiscountedIrsMultiHelper::new(
                1,
                0,
                IrsSwapInstrument {
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    fixed_rate: f1,
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
            )
            .with_pillar_curve(1)
            .with_float_leg(Frequency::Quarterly, dc.clone())
            .with_curve_day_counter(dc.clone()),
        ),
    ];
    let mc_sys = MultiCurveSystem::from_helpers_with_options(
        as_of,
        2,
        &helpers,
        &GlobalBootstrapOptions {
            accuracy: 1e-12,
            ..GlobalBootstrapOptions::default()
        },
    )
    .expect("multi-curve system bootstrap");
    let (mc_val, _, mc_gamma) = mc_sys
        .try_value_par_dv01_and_gamma(|nodes| nodes[1] * nodes[4])
        .expect("multi-curve global Hessian");
    let mc_gamma_trace: f64 = (0..mc_gamma.nrows()).map(|i| mc_gamma[(i, i)]).sum();

    // 2. 1-Factor Markov Functional (Hunt-Kennedy-Pelsser) smile calibration
    let null_cal = Arc::new(BitsetCalendar::null_calendar());
    let ibor_6m = Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::clone(&null_cal),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            dc.clone(),
        )
        .expect("valid IBOR index"),
    );
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap1Y".into(),
            tenor: Period::Years(2),
            fixing_days: 0,
            fixing_calendar: Arc::clone(&null_cal),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: dc.clone(),
            ibor_index: ibor_6m,
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .expect("valid swap index");
    let mf_exp1 = as_of.add_period(Period::Years(1), false);
    let mf_exp2 = as_of.add_period(Period::Years(2), false);
    let mf_smile = MfSmileSource::flat_black((0.18 + 0.25 * eq_vol).clamp(0.05, 0.60));
    let mf = DatedMarkovFunctional::from_swaption_smiles(
        &flat_ois,
        dc.clone(),
        0.02,
        vec![mf_exp1],
        vec![0.010, 0.012],
        &[
            (mf_exp1, Period::Years(2), mf_smile.clone()),
            (mf_exp2, Period::Years(1), mf_smile),
        ],
        &swap_idx,
        MfModelSettings::default()
            .with_y_grid_points(8)
            .with_y_std_devs(6.0)
            .with_gauss_hermite_points(12)
            .with_smile_pretreatment(MfSmilePretreatment::None)
            .with_payoff_extrapolation(MfPayoffExtrapolation::Cubic),
    )
    .expect("MarkovFunctional calibration");
    let mf_zb = mf.zerobond(1.0, 2.0, 0.0).expect("MF zero bond");

    // 3. Andreasen-Huge arbitrage-free forward-PDE local volatility calibration
    let ah_quotes = [
        AndreasenHugeQuote::from_timed_vol(0.5, spot * 0.90, eq_vol + 0.02),
        AndreasenHugeQuote::from_timed_vol(0.5, spot, eq_vol),
        AndreasenHugeQuote::from_timed_vol(0.5, spot * 1.10, eq_vol + 0.01),
        AndreasenHugeQuote::from_timed_vol(1.0, spot * 0.90, eq_vol + 0.015),
        AndreasenHugeQuote::from_timed_vol(1.0, spot, eq_vol + 0.005),
        AndreasenHugeQuote::from_timed_vol(1.0, spot * 1.10, eq_vol + 0.012),
    ];
    let ah_cal = AndreasenHugeCalibration::calibrate(
        &ah_quotes,
        spot,
        Arc::new(FlatForwardCurve::new(as_of, r0)),
        Arc::new(FlatForwardCurve::new(as_of, 0.01)),
        dc.clone(),
        AndreasenHugeConfig {
            n_grid_points: 32,
            max_iterations: 40,
            ..AndreasenHugeConfig::default()
        },
    )
    .expect("Andreasen-Huge calibration");
    let ah_call = ah_cal
        .option_price(0.75, spot, true)
        .expect("Andreasen-Huge option price");

    // 4. Physically deliverable Treasury forward quality option
    let deliv = as_of.add_days(180);
    let bond1 = DatedFixedBond::try_new(
        as_of,
        vec![],
        vec![DatedPrincipal {
            payment_date: as_of.add_days(730),
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .expect("valid deliverable bond 1");
    let bond2 = DatedFixedBond::try_new(
        as_of,
        vec![],
        vec![DatedPrincipal {
            payment_date: as_of.add_days(1825),
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .expect("valid deliverable bond 2");
    let treas_fut = DatedTreasuryFuture::new(
        as_of,
        100_000.0,
        vec![
            TreasuryDeliverable {
                bond_id: 1,
                bond: bond1,
                conversion_factor: 0.95,
                delivery_dates: vec![deliv],
            },
            TreasuryDeliverable {
                bond_id: 2,
                bond: bond2,
                conversion_factor: 0.80,
                delivery_dates: vec![deliv],
            },
        ],
    )
    .expect("valid treasury future");
    let gsr_treas =
        DatedGsrModel::constant(as_of, dc.clone(), 0.08, 0.015, 10.0).expect("valid GSR model");
    let prep_treas = PreparedTreasuryQuality::new(
        &treas_fut,
        &gsr_treas,
        &flat_ois,
        &dc,
        deliv,
        deliv,
        TreasuryQualityMeasure::DeliveryForward,
    )
    .expect("prepared treasury quality");
    let fair_treas = prep_treas
        .fair_physical_forward(GaussianEnvelopeOptions {
            abs_tolerance: 1e-6,
            max_intervals: 256,
        })
        .expect("fair treasury forward")
        .quote_100;

    // 5. Dodgson-Kainth 1F LGM inflation model
    let dk = DodgsonKainthModel::new(DodgsonKainthParams {
        reference_date: as_of,
        clock: dc.clone(),
        nominal: DkNominalParam::hull_white_constant(0.01, 0.05),
        step_dates: vec![],
        alphas_i: vec![0.008 + 0.05 * bump_abs],
        kappa_i: 0.06,
        rho_nominal_inflation: 0.25,
    })
    .expect("valid Dodgson-Kainth model");
    let dk_var = dk.cpi_variance(0.0, 2.0, 2.25).expect("DK CPI variance");
    let dk_lag = dk
        .cpi_payment_lag_log_adjustment(0.0, 2.0, 2.25)
        .expect("DK lag adjustment");

    // 6. Dated fixed-rate bond option
    let bond_spec = DatedFixedBondSpec::from(FixedRateBondSpec::new(
        as_of,
        as_of.add_period(Period::Years(5), false),
        0.045,
        Frequency::Semiannual,
        100.0,
        Arc::new(BitsetCalendar::us_government_bond()),
        BusinessDayConvention::Following,
        DayCounter::ActActIsda,
    ));
    let bond_opt_expiry = as_of.add_period(Period::Months(6), false);
    let bond_opt_settle = bond_opt_expiry.add_days(2);
    let bond_opt_npv = DatedBondOption::try_from_spec(
        &bond_spec,
        bond_opt_expiry,
        bond_opt_settle,
        99.5,
        BondOptionStrikeType::CleanPrice,
        true,
        100.0,
    )
    .expect("valid bond option")
    .price(
        &flat_ois,
        &dc,
        BondOptionVolQuote::ForwardPriceBlack {
            vol: 0.065 + 0.1 * bump_abs,
            shift: 0.0,
        },
        0.0015,
    )
    .expect("bond option price")
    .npv;

    mc_val
        + 1e-3 * mc_gamma_trace
        + mf_zb
        + 0.1 * ah_call
        + 0.01 * fair_treas
        + 100.0 * (dk_var + dk_lag)
        + bond_opt_npv
}

pub(super) fn cross_asset_cam_amc_xva_savine_dsl_dag_live_metric(
    m: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    use ql_curves::{
        FixingPolicy, FlatForwardCurve, GlobalBootstrapOptions, IndexFixings, RateIndex,
        SwapValuationDates,
    };
    use ql_exotics::{AnalyticHolderExtensibleOptionEngine, HolderExtensibleOptionSpec};
    use ql_instruments::SwapType;
    use ql_models::{CrossAssetModel, FxBsComponent, IrLgm1fParametrization};
    use ql_portfolio::{
        MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot,
        MultiCurvePortfolioDag, MultiCurveTrade,
    };
    use ql_rates::{BgsPrepaymentModel, DatedBalanceGuaranteedSwap, DatedGsrModel, LgmBgsEngine};
    use ql_scripting::{
        HistoricalFixings, ScriptDomainEnv, compile_dsl_fuzzy, evaluate_compiled_dsl_path,
        fold_constant_conditions, parse_script_dsl,
    };
    use ql_time::{
        BitsetCalendar, BusinessDayConvention, DateGenerationRule, DayCounter, Frequency, Period,
        ScheduleBuilder,
    };
    use ql_xva::{
        BermudanSettlement, BilateralFundingSpec, CamAmcBasisKind, CamAmcBermudanSwaption,
        CamAmcCubeConfig, CamFxForward, CamMarketData, CamNettingTrade, CamPathGenerator,
        CamVanillaSwap, CrossAssetAmcCubeEngine, XvaCloseOutConvention, compute_cam_numeraire_xva,
    };
    use std::sync::Arc;

    let as_of = m.ref_date;
    let dc = DayCounter::Act365Fixed;
    let r_usd = finite_clamp(m.ois_quotes[0], 0.002, 0.20, 0.02);
    let r_usd_2y = finite_clamp(m.ois_quotes[1], 0.002, 0.20, 0.021);
    let r_eur = (r_usd - 0.010).clamp(0.002, 0.20);
    let r_eur_2y = (r_usd_2y - 0.010).clamp(0.002, 0.20);
    let spot = finite_clamp(m.eq_spot, 15.0, 10_000.0, 100.0);
    let eq_vol = finite_clamp(m.eq_vol, 0.05, 0.80, 0.20);
    let fx_spot = (1.08 + 0.0005 * (spot - 100.0)).clamp(0.5, 2.5);
    let fx_vol = (0.10 + 0.15 * eq_vol).clamp(0.03, 0.60);
    let cpty_hazard = finite_clamp(0.02 + credit_bump, 0.001, 0.50, 0.02);

    // 1. 2-currency CrossAssetModel + CrossAssetAmcCubeEngine (32 paths, 16 train paths)
    let usd_curve = FlatForwardCurve::new(as_of, r_usd);
    let eur_curve = FlatForwardCurve::new(as_of, r_eur);
    let ir_usd = IrLgm1fParametrization::from_lgm_constant(0.03, 0.009).expect("USD LGM");
    let ir_eur = IrLgm1fParametrization::from_lgm_constant(0.025, 0.008).expect("EUR LGM");
    let fx_comp = FxBsComponent::constant(fx_spot, fx_vol).expect("FX BS");
    let corr = vec![
        vec![1.0, 0.30, -0.15],
        vec![0.30, 1.0, 0.20],
        vec![-0.15, 0.20, 1.0],
    ];
    let cam = CrossAssetModel::try_ir_fx(vec![ir_usd, ir_eur], vec![fx_comp], corr)
        .expect("valid 2-ccy CAM");
    let cam_mkt = CamMarketData::from_ir_curves(vec![&usd_curve, &eur_curve]);
    let cam_trades = vec![
        CamNettingTrade::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 100_000.0,
            fixed_rate: r_usd + 0.002,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5],
            accruals: vec![0.5, 0.5, 0.5],
            is_payer: true,
        }),
        CamNettingTrade::FxForward(CamFxForward::from_strike(
            1,
            80_000.0,
            fx_spot * 1.01,
            1.5,
            true,
        )),
        CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 50_000.0,
            fixed_rate: r_usd,
            exercise_times: vec![0.5, 1.0],
            swap_start_times: None,
            payment_times: vec![1.0, 1.5],
            accruals: vec![0.5, 0.5],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        }),
    ];
    let exp_grid = [0.5, 1.0, 1.5];
    let amc_engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(32, 16)
            .with_seeds(150, 151)
            .with_path_generator(CamPathGenerator::PhiloxAntithetic)
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-6),
    );
    let cube_out = amc_engine
        .simulate_single_netting_set(&cam, &cam_mkt, &cam_trades, &exp_grid)
        .expect("CAM AMC simulation");
    let cpty_surv: Vec<f64> = exp_grid.iter().map(|&t| (-cpty_hazard * t).exp()).collect();
    let own_surv: Vec<f64> = exp_grid.iter().map(|&t| (-0.01 * t).exp()).collect();
    let xva_rep = compute_cam_numeraire_xva(
        &cube_out,
        None,
        &cpty_surv,
        &own_surv,
        &BilateralFundingSpec {
            lgd_counterparty: 0.60,
            lgd_own: 0.60,
            funding_borrow_spread: 0.008,
            funding_lend_spread: 0.003,
            collateral_pay_spread: 0.001,
            collateral_rec_spread: 0.001,
            close_out: XvaCloseOutConvention::RiskFree,
        },
    )
    .expect("CAM numeraire XVA");

    // 2. Savine DSL parse + constant-condition domain folding + smooth fuzzy path eval
    let dsl_src = r#"
        var cpn = 0.0;
        event 1.0 {
            if (spot(0) >= 10.0) {
                cpn = 1.0 + 0.02 * max(spot(0) - 95.0, 0.0);
            } else {
                cpn = 0.0;
            }
            pay_ccy(cpn, 0, 1.0);
            pay_ccy(0.5 * smooth_step(spot(0), 100.0, 8.0), 1, 1.0);
        }
    "#;
    let parsed_dsl = parse_script_dsl(dsl_src).expect("valid Savine DSL");
    let env = ScriptDomainEnv::single_asset(30.0, 250.0)
        .expect("valid DSL domain")
        .with_half_width(2.0);
    let folded_dsl = fold_constant_conditions(&parsed_dsl, &env).expect("DSL folding");
    let compiled_dsl = compile_dsl_fuzzy(&folded_dsl.program, 2.0, HistoricalFixings::default())
        .expect("compiled folded DSL");
    let dsl_val =
        evaluate_compiled_dsl_path(&compiled_dsl, &[spot], &[r_usd, r_eur], &[1.0, fx_spot])
            .expect("DSL path evaluation")
            .domestic_total;

    // 3. MultiCurvePortfolioDag compact 2-currency book
    let opts = GlobalBootstrapOptions {
        accuracy: 1e-12,
        ..GlobalBootstrapOptions::default()
    };
    let usd_grp = MultiCurveGroupSpec::new("USD_OIS", 1)
        .with_options(opts.clone())
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            r_usd,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            r_usd_2y,
        );
    let eur_grp = MultiCurveGroupSpec::new("EUR_OIS", 1)
        .with_options(opts)
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            r_eur,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            r_eur_2y,
        );
    let mc_snap = MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd_grp, eur_grp],
        fx_spots: vec![fx_spot],
        ir_lgm_alphas: vec![0.009, 0.008],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![fx_vol],
        correlations: vec![0.30, -0.15, 0.20],
        eq_spots: vec![spot],
        eq_vols: vec![eq_vol],
    };
    let dag_trades = vec![
        MultiCurveTrade::domestic_ois_swap(
            1,
            10_000.0,
            r_usd + 0.001,
            as_of,
            as_of.add_period(Period::Months(18), false),
            Frequency::Semiannual,
            dc.clone(),
            SwapType::Payer,
        ),
        MultiCurveTrade::FxForward {
            id: 2,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 10_000.0,
            strike_rate: fx_spot * 1.005,
            maturity_date: as_of.add_period(Period::Years(1), false),
            curve_dc: dc.clone(),
            long_foreign: true,
        },
    ];
    let mut dag = MultiCurvePortfolioDag::new();
    let dag_summary = dag
        .evaluate_portfolio(&dag_trades, &mc_snap)
        .expect("MultiCurvePortfolioDag evaluation");

    // 4. Dated Balance-Guaranteed Swap (Flexi-BGS) with lightweight 2D LGM Bellman grid
    let null_cal = Arc::new(BitsetCalendar::null_calendar());
    let ibor_6m = Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::clone(&null_cal),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            dc.clone(),
        )
        .expect("valid IBOR index"),
    );
    let bgs_sched = ScheduleBuilder::new(
        as_of,
        as_of.add_period(Period::Years(2), false),
        Period::Months(6),
        Arc::clone(&null_cal),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .try_build()
    .expect("valid BGS schedule");
    let n_per = bgs_sched.dates().len() - 1;
    let fix_6m = IndexFixings::empty(&ibor_6m);
    let idx_mkt = ql_instruments::IndexMarket {
        as_of,
        history: &fix_6m,
        policy: FixingPolicy::default(),
        forward: &usd_curve,
        curve_clock: &dc,
    };
    let bgs_gsr =
        DatedGsrModel::constant(as_of, dc.clone(), 0.03, 0.011, 5.0).expect("valid BGS GSR");
    let bgs = DatedBalanceGuaranteedSwap::from_schedule(
        &bgs_sched,
        SwapType::Receiver,
        ibor_6m,
        r_usd + 0.012,
        &dc,
        1_000.0,
        vec![0.04; n_per],
        &vec![200.0; n_per],
        &vec![1_000.0; n_per],
        BgsPrepaymentModel::new(0.045, 0.04, 0.25, 35.0).expect("valid prepayment model"),
    )
    .expect("valid BGS");
    let bgs_npv = bgs
        .price(
            &LgmBgsEngine {
                state_points: 11,
                std_devs: 5.5,
                gh_order: 8,
                balance_points: 9,
                band_smoothing: 1e-4,
            },
            &bgs_gsr,
            &idx_mkt,
            &usd_curve,
            &dc,
            SwapValuationDates::at(as_of),
        )
        .expect("BGS valuation")
        .npv;

    // 5. Longstaff (1990) Holder-Extensible European Option
    let ext_val =
        AnalyticHolderExtensibleOptionEngine::price_details(&HolderExtensibleOptionSpec {
            spot,
            first_strike: 100.0,
            second_strike: 105.0,
            extension_fee: 1.5,
            first_expiry: 0.5,
            second_expiry: 1.5,
            rate: r_usd,
            div_yield: 0.01,
            vol: eq_vol,
            is_call: true,
        })
        .expect("holder-extensible valuation")
        .npv;

    1e-3 * xva_rep.bilateral.total_xva
        + dsl_val
        + 1e-3 * dag_summary.total_npv
        + 1e-2 * bgs_npv
        + ext_val
}

pub(super) fn orea_simm_crif_cg_xva_pnl_backtest_structured_desk_live_metric(
    m: &MarketSnapshot,
    credit_bump: f64,
) -> f64 {
    use ql_credit::{
        RiskParticipationAgreement, RpaEngineConfig, RpaModel, SurvivalProbabilityCurve,
        try_price_rpa,
    };
    use ql_curves::{FlatForwardCurve, GlobalBootstrapOptions};
    use ql_exotics::{
        DatedPairwiseVarianceSwap, PairwiseForwardVolSource, PairwisePosition,
        PairwiseVarianceSwapMarket,
    };
    use ql_fixed_income::{
        BondRepoMarket, BondRepoRate, DatedBondRepo, DatedFixedBondSpec, RepoPurchaseCash,
    };
    use ql_instruments::{FixedRateBondSpec, SwapType};
    use ql_mc::PhiloxRng;
    use ql_models::{CrossAssetModel, FxBsComponent, IrLgm1fParametrization};
    use ql_portfolio::{
        BacktestBenchmarkKind, MarketRiskBacktester, MultiCurveGroupSpec, MultiCurveInstrument,
        MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurveTrade, ParCurveInstrument,
        ParJacobianRegularization, PnlExplainEngine, ZeroToParConverter,
    };
    use ql_rates::DeliverableSwapFuture;
    use ql_time::{BitsetCalendar, BusinessDayConvention, DayCounter, Frequency, Period};
    use ql_xva::{
        BilateralFundingSpec, CamAmcBasisKind, CamAmcCubeConfig, CamFxForward, CamMarketData,
        CamNettingTrade, CamPathGenerator, CamVanillaSwap, CgXvaConfig, CgXvaEngine,
        CgXvaHazardCurveSpec, CgXvaMarketInputs, CgXvaTradeSpec, CgXvaZeroCurveSpec,
        CollateralAccountConfig, CrifRecord, CrifRiskType, CrossAssetAmcCubeEngine,
        ImScheduleAssetClass, ImScheduleTrade, NpvCube, SimmProductClass, SimmVersion,
        XvaAllocationMethod, XvaCloseOutConvention, compare_simm_and_schedule,
        simulate_collateral_account_from_trade_cubes, try_allocate_netting_set_xva,
        try_evaluate_crif_simm_portfolio, try_evaluate_im_schedule,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let as_of = m.ref_date;
    let dc = DayCounter::Act365Fixed;
    let r_ois_1y = finite_clamp(m.ois_quotes[0], 0.002, 0.20, 0.044);
    let r_ois_2y = finite_clamp(m.ois_quotes[1], 0.002, 0.20, 0.043);
    let r_fwd_1y = finite_clamp(m.fwd_quotes[0], 0.003, 0.22, r_ois_1y + 0.0025);
    let r_fwd_2y = finite_clamp(m.fwd_quotes[1], 0.003, 0.22, r_ois_2y + 0.0025);
    let r_eur = (r_ois_1y - 0.014).clamp(0.002, 0.20);
    let spot = finite_clamp(m.eq_spot, 15.0, 10_000.0, 100.0);
    let eq_vol = finite_clamp(m.eq_vol, 0.05, 0.90, 0.20);
    let fx_spot = (1.085 + 0.0006 * (spot - 100.0)).clamp(0.5, 2.5);
    let fx_vol = (0.10 + 0.12 * eq_vol).clamp(0.03, 0.60);
    let cpty_hazard = finite_clamp(0.02 + credit_bump, 0.001, 0.50, 0.02);
    let own_hazard = finite_clamp(0.012 + 0.5 * credit_bump.max(0.0), 0.001, 0.35, 0.012);

    // 1. MultiCurvePortfolioDag + PnlExplainEngine::explain_clean + ZeroToParConverter
    let opts = GlobalBootstrapOptions {
        accuracy: 1e-12,
        ..GlobalBootstrapOptions::default()
    };
    let build_snap = |o1: f64, o2: f64, f1: f64, f2: f64, fx: f64, eq: f64, vol: f64| {
        let usd_grp = MultiCurveGroupSpec::new("USD_OIS_3M", 2)
            .with_options(opts.clone())
            .with_instrument(
                MultiCurveInstrument::OisSwap {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
                o1,
            )
            .with_instrument(
                MultiCurveInstrument::OisSwap {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
                o2,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    fixed_frequency: Frequency::Annual,
                    fixed_day_counter: dc.clone(),
                    float_frequency: Some(Frequency::Quarterly),
                    float_day_counter: Some(dc.clone()),
                    curve_day_counter: Some(dc.clone()),
                },
                f1,
            )
            .with_instrument(
                MultiCurveInstrument::DiscountedIrs {
                    proj_idx: 1,
                    disc_idx: 0,
                    pillar_curve_idx: 1,
                    start: as_of,
                    end: as_of.add_period(Period::Years(2), false),
                    fixed_frequency: Frequency::Annual,
                    fixed_day_counter: dc.clone(),
                    float_frequency: Some(Frequency::Quarterly),
                    float_day_counter: Some(dc.clone()),
                    curve_day_counter: Some(dc.clone()),
                },
                f2,
            );
        let eur_grp = MultiCurveGroupSpec::new("EUR_OIS", 1)
            .with_options(opts.clone())
            .with_instrument(
                MultiCurveInstrument::OisSwap {
                    curve_idx: 0,
                    start: as_of,
                    end: as_of.add_period(Period::Years(1), false),
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
                r_eur,
            );
        MultiCurveMarketSnapshot {
            ref_date: as_of,
            curve_groups: vec![usd_grp, eur_grp],
            fx_spots: vec![fx],
            ir_lgm_alphas: vec![0.0085, 0.0075],
            ir_lgm_reversions: vec![0.03, 0.025],
            fx_vols: vec![fx_vol],
            correlations: vec![0.30, -0.15, 0.20],
            eq_spots: vec![eq],
            eq_vols: vec![vol],
        }
    };
    let snap_base = build_snap(
        (r_ois_1y - 0.0002).max(0.001),
        (r_ois_2y - 0.0002).max(0.001),
        (r_fwd_1y - 0.0002).max(0.001),
        (r_fwd_2y - 0.0002).max(0.001),
        fx_spot * 0.998,
        spot * 0.995,
        eq_vol,
    );
    let snap_live = build_snap(
        r_ois_1y, r_ois_2y, r_fwd_1y, r_fwd_2y, fx_spot, spot, eq_vol,
    );
    let dag_trades = vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 100_000.0,
            fixed_rate: 0.0445,
            start: as_of,
            end: as_of.add_period(Period::Months(18), false),
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::FxForward {
            id: 2,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 80_000.0,
            strike_rate: 1.09,
            maturity_date: as_of.add_period(Period::Years(1), false),
            curve_dc: dc.clone(),
            long_foreign: true,
        },
    ];
    let mut dag = MultiCurvePortfolioDag::new();
    let pnl_rep = PnlExplainEngine::new()
        .explain_clean(&mut dag, &dag_trades, &snap_base, &snap_live)
        .ok();
    let par_term = dag
        .cached_curve_group(0)
        .and_then(|grp| {
            let par_insts = [
                ParCurveInstrument::ois(
                    0,
                    as_of,
                    as_of.add_period(Period::Years(1), false),
                    Frequency::Annual,
                    dc.clone(),
                ),
                ParCurveInstrument::ois(
                    0,
                    as_of,
                    as_of.add_period(Period::Years(2), false),
                    Frequency::Annual,
                    dc.clone(),
                ),
                ParCurveInstrument::dual_curve_irs(
                    1,
                    0,
                    as_of,
                    as_of.add_period(Period::Years(1), false),
                    Frequency::Annual,
                    dc.clone(),
                    Frequency::Quarterly,
                    dc.clone(),
                    dc.clone(),
                ),
                ParCurveInstrument::dual_curve_irs(
                    1,
                    0,
                    as_of,
                    as_of.add_period(Period::Years(2), false),
                    Frequency::Annual,
                    dc.clone(),
                    Frequency::Quarterly,
                    dc.clone(),
                    dc.clone(),
                ),
            ];
            let conv = ZeroToParConverter::from_multicurve_system(
                &grp.system,
                &par_insts,
                ParJacobianRegularization::default(),
            )
            .ok()?;
            let par_sens = conv.convert_zero_to_par(&[12.0, 24.0, -8.0, -18.0]).ok()?;
            Some(par_sens.iter().sum::<f64>())
        })
        .unwrap_or(0.0);

    // 2. ISDA CRIF SIMM v2.8 vs BCBS-IOSCO IM Schedule
    let crif = vec![
        CrifRecord::new(
            "L1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "2y",
            "OIS",
            "USD",
            180.0 + 1_500.0 * (r_ois_2y - 0.04),
        ),
        CrifRecord::new(
            "L2",
            SimmProductClass::RatesFx,
            CrifRiskType::FX,
            "EUR",
            "",
            "",
            "",
            "USD",
            800.0 * fx_spot,
        ),
        CrifRecord::new(
            "L3",
            SimmProductClass::Credit,
            CrifRiskType::CreditQ,
            "CORP_IG",
            "2",
            "2y",
            "",
            "USD",
            120.0 + 3_000.0 * cpty_hazard,
        ),
        CrifRecord::new(
            "L4",
            SimmProductClass::Equity,
            CrifRiskType::EquityVol,
            "SPX_EQ",
            "11",
            "1y",
            "",
            "USD",
            400.0 * eq_vol,
        ),
    ];
    let fx_map = BTreeMap::from([("USD".to_string(), 1.0), ("EUR".to_string(), fx_spot)]);
    let simm_term = try_evaluate_crif_simm_portfolio(&crif, SimmVersion::V2_8, "USD", &fx_map)
        .ok()
        .and_then(|simm| {
            let sched = try_evaluate_im_schedule(&[
                ImScheduleTrade {
                    trade_id: "L1".to_string(),
                    asset_class: ImScheduleAssetClass::Rates,
                    notional: 100_000.0,
                    present_value: 250.0,
                    maturity_years: 2.0,
                },
                ImScheduleTrade {
                    trade_id: "L2".to_string(),
                    asset_class: ImScheduleAssetClass::Fx,
                    notional: 80_000.0 * fx_spot,
                    present_value: -150.0,
                    maturity_years: 1.0,
                },
            ])
            .ok()?;
            let cmp = compare_simm_and_schedule(&simm, &sched);
            Some(1e-3 * (cmp.call_simm_im + 0.25 * cmp.call_schedule_im))
        })
        .unwrap_or(0.0);

    // 3. CSA Collateral + Pykhtin-Rosen Euler XVA Allocation + CG-XVA AAD Greeks
    let usd_curve = FlatForwardCurve::new(as_of, r_ois_1y);
    let usd_proj = FlatForwardCurve::new(as_of, r_fwd_1y);
    let eur_curve = FlatForwardCurve::new(as_of, r_eur);
    let ir_usd = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0085).ok();
    let ir_eur = IrLgm1fParametrization::from_lgm_constant(0.025, 0.0075).ok();
    let fx_comp = FxBsComponent::constant(fx_spot, fx_vol).ok();
    let exp_grid = [0.5, 1.0, 1.5];
    let swap_spec = CamVanillaSwap {
        ccy_idx: 0,
        notional: 100_000.0,
        fixed_rate: 0.044,
        start_time: 0.0,
        payment_times: vec![0.5, 1.0, 1.5],
        accruals: vec![0.5, 0.5, 0.5],
        is_payer: true,
    };
    let fx_spec = CamFxForward::from_strike(1, 80_000.0, 1.09, 1.5, true);
    let corr = vec![
        vec![1.0, 0.30, -0.15],
        vec![0.30, 1.0, 0.20],
        vec![-0.15, 0.20, 1.0],
    ];
    let xva_alloc_term = match (&ir_usd, &ir_eur, &fx_comp) {
        (Some(u), Some(e), Some(fx)) => {
            CrossAssetModel::try_ir_fx(vec![u.clone(), e.clone()], vec![fx.clone()], corr.clone())
                .ok()
                .and_then(|cam| {
                    let cam_mkt = CamMarketData::from_ir_curves(vec![&usd_curve, &eur_curve]);
                    let sets = vec![
                        vec![CamNettingTrade::VanillaSwap(swap_spec.clone())],
                        vec![CamNettingTrade::FxForward(fx_spec.clone())],
                    ];
                    let out = CrossAssetAmcCubeEngine::new(
                        CamAmcCubeConfig::default()
                            .with_paths(16, 8)
                            .with_seeds(1510, 1511)
                            .with_path_generator(CamPathGenerator::PhiloxAntithetic)
                            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-6),
                    )
                    .simulate_cube(&cam, &cam_mkt, &sets, &exp_grid)
                    .ok()?;
                    let sl = exp_grid.len() * out.cube.n_paths;
                    let cubes = vec![
                        NpvCube {
                            n_netting_sets: 1,
                            times: out.cube.times.clone(),
                            n_paths: out.cube.n_paths,
                            data: out.cube.data[0..sl].to_vec(),
                        },
                        NpvCube {
                            n_netting_sets: 1,
                            times: out.cube.times.clone(),
                            n_paths: out.cube.n_paths,
                            data: out.cube.data[sl..2 * sl].to_vec(),
                        },
                    ];
                    let col = simulate_collateral_account_from_trade_cubes(
                        &cubes,
                        &CollateralAccountConfig::zero_threshold(10.0 / 252.0)
                            .with_thresholds(10_000.0, 10_000.0),
                    )
                    .ok()?;
                    let dfs: Vec<f64> = exp_grid.iter().map(|&t| (-r_ois_1y * t).exp()).collect();
                    let sc: Vec<f64> = exp_grid.iter().map(|&t| (-cpty_hazard * t).exp()).collect();
                    let sb: Vec<f64> = exp_grid.iter().map(|&t| (-own_hazard * t).exp()).collect();
                    let fspec = BilateralFundingSpec {
                        lgd_counterparty: 0.60,
                        lgd_own: 0.60,
                        funding_borrow_spread: 0.008 + 0.5 * credit_bump.max(0.0),
                        funding_lend_spread: 0.003,
                        collateral_pay_spread: 0.001,
                        collateral_rec_spread: 0.001,
                        close_out: XvaCloseOutConvention::RiskFree,
                    };
                    let rep = try_allocate_netting_set_xva(
                        &cubes,
                        Some(&col.collateral_cube),
                        &dfs,
                        &sc,
                        &sb,
                        0.40,
                        0.40,
                        &fspec,
                        XvaAllocationMethod::MarginalPykhtinRosen,
                    )
                    .ok()?;
                    Some(1e-2 * rep.netting_set_xva.total_xva)
                })
                .unwrap_or(0.0)
        }
        _ => 0.0,
    };

    let cg_mkt = CgXvaMarketInputs {
        reference_date: as_of,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".to_string(),
                pillar_times: vec![1.0, 2.0],
                zero_rates: vec![r_ois_1y, r_ois_2y],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".to_string(),
                pillar_times: vec![1.0, 2.0],
                zero_rates: vec![r_eur, r_eur],
            },
        ],
        ir_reversions: vec![0.03, 0.025],
        ir_vols: vec![0.0085, 0.0075],
        fx_spots: vec![fx_spot],
        fx_vols: vec![fx_vol],
        correlation: corr,
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![cpty_hazard, cpty_hazard],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0],
            hazard_rates: vec![own_hazard, own_hazard],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.008 + 0.5 * credit_bump.max(0.0),
        funding_lend_spread: 0.003,
        im_funding_spread: 0.004,
        csa_threshold: Some(10_000.0),
    };
    let cg_term = CgXvaEngine::new(CgXvaConfig::default().with_paths(16).with_seed(1512))
        .try_compute_cg_xva_aad_greeks(
            &cg_mkt,
            &[
                CgXvaTradeSpec::VanillaSwap(swap_spec),
                CgXvaTradeSpec::FxForward(fx_spec),
            ],
            &exp_grid,
        )
        .ok()
        .map_or(0.0, |r| {
            1e-2 * r.valuation.total_xva
                + 1e-2 * r.total_xva_gradients.cpty_cs01_1bp().iter().sum::<f64>()
        });

    // 4. MarketRiskBacktester (Basel traffic-light + Kupiec + Christoffersen + Acerbi-Szekely Z2)
    let rng = PhiloxRng::new(151_250);
    let sigma = (1.0 + 3.0 * eq_vol + 4.0 * credit_bump.abs()) * 100.0;
    let pnls: Vec<f64> = (0..16)
        .flat_map(|b| rng.normal4(b as u64, 0).map(|z| sigma * z))
        .collect();
    let bt_term = MarketRiskBacktester::new(0.99, 0.0)
        .ok()
        .and_then(|bt| {
            let (var, es) = bt
                .benchmark_var_and_es(&pnls, BacktestBenchmarkKind::ParametricNormal)
                .ok()?;
            let rep = bt
                .backtest_var_and_es_scalar(&pnls, var, es, BacktestBenchmarkKind::ParametricNormal)
                .ok()?;
            Some(rep.basel.capital_multiplier + rep.acerbi_szekely.map_or(0.0, |a| a.z2))
        })
        .unwrap_or(0.0);

    // 5. Live Structured Quotes: DSF, RPA, DatedBondRepo, DatedPairwiseVarianceSwap
    let null_cal = BitsetCalendar::null_calendar();
    let dsf_deliv = as_of.add_period(Period::Months(3), false);
    let dsf_term = DeliverableSwapFuture::from_vanilla_terms(
        dsf_deliv,
        dsf_deliv.add_period(Period::Years(2), false),
        None,
        100_000.0,
        100_000.0,
        0.045,
        Period::Months(6),
        Period::Months(3),
        &dc,
        &dc,
        &null_cal,
        BusinessDayConvention::Unadjusted,
        0.0,
        true,
    )
    .ok()
    .and_then(|dsf| {
        let res = match &ir_usd {
            Some(lgm) => dsf.price_with_lgm(as_of, &usd_curve, &usd_proj, &dc, lgm),
            None => dsf.price_discounting(as_of, &usd_curve, &usd_proj, &dc),
        }
        .ok()?;
        Some(0.01 * res.quoted_price)
    })
    .unwrap_or(0.0);

    let rpa_fixed: Vec<_> = (0..=4)
        .map(|k| as_of.add_period(Period::Months(6 * k), false))
        .collect();
    let rpa_float: Vec<_> = (0..=8)
        .map(|k| as_of.add_period(Period::Months(3 * k), false))
        .collect();
    let rpa_term = RiskParticipationAgreement::vanilla_swap(
        &rpa_fixed,
        &rpa_float,
        &rpa_float,
        100_000.0,
        0.045,
        0.0,
        true,
        0.0025,
        true,
        0.50,
        0.40,
        as_of,
        as_of.add_period(Period::Years(2), false),
        true,
        dc.clone(),
    )
    .ok()
    .and_then(|rpa| {
        let cred =
            SurvivalProbabilityCurve::try_new(as_of, vec![1.0, 2.0], vec![cpty_hazard; 2]).ok()?;
        let v = try_price_rpa(
            &rpa,
            &usd_curve,
            &usd_proj,
            &cred,
            &RpaModel::HullWhite1F {
                mean_reversion: 0.03,
                volatility: 0.0085,
            },
            &RpaEngineConfig::default(),
        )
        .ok()?;
        Some(1e-2 * v.npv)
    })
    .unwrap_or(0.0);

    let bond_spec = DatedFixedBondSpec::from(FixedRateBondSpec::new(
        as_of,
        as_of.add_period(Period::Years(5), false),
        0.045,
        Frequency::Semiannual,
        100.0,
        Arc::new(null_cal),
        BusinessDayConvention::Unadjusted,
        dc.clone(),
    ));
    let repo_rate = (r_ois_1y - 0.0015).max(0.001);
    let repo_curve = FlatForwardCurve::new(as_of, repo_rate);
    let empty_fixings = BTreeMap::new();
    let repo_term = DatedBondRepo::try_from_spec(
        &bond_spec,
        as_of,
        as_of.add_period(Period::Months(3), false),
        1_000.0,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: 0.0,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(repo_rate),
        dc.clone(),
        true,
    )
    .ok()
    .and_then(|repo| {
        let v = repo
            .price_discounting(&BondRepoMarket {
                bond_discount_curve: &usd_curve,
                bond_curve_dc: &dc,
                repo_discount_curve: &repo_curve,
                repo_curve_dc: &dc,
                ois_discount_curve: Some((&usd_curve, &dc)),
                floating_projection_curve: None,
                historical_rate_fixings: &empty_fixings,
            })
            .ok()?;
        Some(10.0 * v.implied_repo_rate.unwrap_or(0.0))
    })
    .unwrap_or(0.0);

    let val_sched: Vec<_> = (0..4)
        .map(|k| as_of.add_period(Period::Months(k), false))
        .collect();
    let lag_sched: Vec<_> = (1..=4)
        .map(|k| as_of.add_period(Period::Months(k), false))
        .collect();
    let pvar_term = DatedPairwiseVarianceSwap::new(
        PairwisePosition::Long,
        0.20,
        0.22,
        0.185,
        5_000.0,
        5_000.0,
        10_000.0,
        val_sched,
        lag_sched.clone(),
        lag_sched[3],
    )
    .ok()
    .and_then(|sw| {
        let v = sw
            .price_details(
                as_of,
                &usd_curve,
                &dc,
                &PairwiseVarianceSwapMarket {
                    forward_vol_1: PairwiseForwardVolSource::ConstantVol(eq_vol),
                    forward_vol_2: PairwiseForwardVolSource::ConstantVol(
                        (eq_vol * 1.10).clamp(0.05, 1.5),
                    ),
                    basket_forward_vol: None,
                    correlation: 0.50,
                    fixings_1: &[],
                    fixings_2: &[],
                    spot_1: Some(spot),
                    spot_2: Some(spot * 1.02),
                },
            )
            .ok()?;
        Some(1e-2 * v.npv + 10.0 * v.fair_basket_strike)
    })
    .unwrap_or(0.0);

    let pnl_term = pnl_rep.map_or(0.0, |r| 1e-2 * r.portfolio.full_reval_clean_pnl);

    simm_term
        + xva_alloc_term
        + cg_term
        + pnl_term
        + 1e-2 * par_term
        + bt_term
        + dsf_term
        + rpa_term
        + repo_term
        + pvar_term
}
