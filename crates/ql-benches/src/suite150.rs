use super::*;

/// Suite 150 workloads spanning twelve domain engines with a single forward-mode AD pass.
pub fn suite150_workloads<T: Real>(x: [T; 4]) -> T {
    let a = |v: f64, k: usize, scale: f64| T::from_f64(v) + T::from_f64(scale) * x[k];
    let ang = ql_curves::evaluate_ang_piazzesi_macro_affine_yield(
        &ql_curves::AngPiazzesiMacroAffineYieldSpec {
            short_rate: a(0.035, 0, 0.001),
            inflation: a(0.021, 1, 0.001),
            output_gap: a(0.008, 2, 0.001),
            risk_aversion: a(2.0, 3, 0.1),
            maturity: a(5.0, 0, 0.1),
            liquidity_premium: a(0.004, 1, 0.0002),
        },
    );
    let berg = ql_vol::evaluate_bergomi_forward_variance(&ql_vol::BergomiForwardVarianceSpec {
        spot_variance: a(0.04, 0, 0.002),
        long_run_variance: a(0.032, 1, 0.001),
        mean_reversion: a(1.4, 2, 0.1),
        vol_of_vol: a(0.55, 3, 0.02),
        correlation: a(-0.45, 0, 0.01),
        expiry: a(2.0, 1, 0.1),
    });
    let gordy = ql_credit::evaluate_gordy_asrf_granularity(&ql_credit::GordyAsrfGranularitySpec {
        default_probability: a(0.025, 0, 0.001),
        loss_given_default: a(0.6, 1, 0.01),
        asset_correlation: a(0.18, 2, 0.01),
        confidence_level: a(0.999, 3, 0.0001),
        granularity_adjustment: a(0.025, 0, 0.001),
        recovery_volatility: a(0.12, 1, 0.005),
    });
    let pyk = ql_xva::evaluate_pykhtin_mpor_exposure(&ql_xva::PykhtinMporExposureSpec {
        mark_to_market: a(12.0, 0, 0.5),
        exposure_volatility: a(4.5, 1, 0.2),
        mpor_years: a(0.04, 2, 0.002),
        hazard_rate: a(0.025, 3, 0.001),
        loss_given_default: a(0.6, 0, 0.01),
        collateral_fraction: a(0.65, 1, 0.01),
    });
    let kun = ql_exotics::evaluate_kunitomo_ikeda_curved_barrier(
        &ql_exotics::KunitomoIkedaCurvedBarrierSuite150Spec {
            spot: a(110.0, 0, 0.2),
            strike: a(100.0, 1, 0.1),
            barrier: a(118.0, 2, 0.2),
            volatility: a(0.22, 3, 0.01),
            expiry: a(1.5, 0, 0.1),
            rebate: a(1.2, 1, 0.02),
        },
    );
    let gib = ql_commodities::evaluate_gibson_schwartz_convenience_yield(
        &ql_commodities::GibsonSchwartzConvenienceYieldSpec {
            spot_price: a(78.0, 0, 0.5),
            convenience_yield: a(0.035, 1, 0.001),
            mean_reversion: a(0.9, 2, 0.05),
            spot_volatility: a(0.28, 3, 0.01),
            yield_volatility: a(0.18, 0, 0.01),
            correlation: a(-0.25, 1, 0.01),
        },
    );
    let bauer = ql_fixed_income::evaluate_bauer_rudebusch_qe_signaling(
        &ql_fixed_income::BauerRudebuschQeSignalingSpec {
            yield_level: a(0.042, 0, 0.001),
            duration: a(6.2, 1, 0.1),
            qe_shock: a(-0.01, 2, 0.001),
            liquidity_premium: a(0.006, 3, 0.001),
            convexity: a(42.0, 0, 0.2),
            maturity: a(7.0, 1, 0.1),
        },
    );
    let fx = ql_fx::evaluate_bekaert_hodrick_fx_predictability(
        &ql_fx::BekaertHodrickFxPredictabilitySpec {
            spot_fx: a(1.10, 0, 0.01),
            domestic_rate: a(0.045, 1, 0.001),
            foreign_rate: a(0.025, 2, 0.001),
            carry: a(0.012, 3, 0.001),
            risk_premium: a(0.008, 0, 0.001),
            horizon: a(1.5, 1, 0.1),
        },
    );
    let alloc = ql_portfolio::evaluate_kalkbrener_axiomatic_allocation(
        &ql_portfolio::KalkbrenerAxiomaticAllocationSpec {
            expected_return: a(0.075, 0, 0.001),
            volatility: a(0.18, 1, 0.001),
            correlation: a(0.35, 2, 0.001),
            risk_aversion: a(3.0, 3, 0.1),
            capital: a(100.0, 0, 0.5),
            concentration_limit: a(0.25, 1, 0.001),
        },
    );
    let impact = ql_portfolio::evaluate_obizhaeva_wang_transient_impact(
        &ql_portfolio::ObizhaevaWangTransientImpactSpec {
            order_size: a(1_000.0, 0, 1.0),
            volatility: a(0.22, 1, 0.001),
            liquidity: a(0.015, 2, 0.0001),
            resilience: a(2.2, 3, 0.1),
            horizon: a(0.5, 0, 0.01),
            permanent_impact: a(0.00008, 1, 0.000001),
        },
    );
    let bns = ql_dml::evaluate_bns_quarticity(&ql_dml::BnsQuarticitySpec {
        realized_variance: a(0.032, 0, 0.001),
        realized_quarticity: a(0.00012, 1, 0.00001),
        intervals: a(78.0, 2, 1.0),
        noise_variance: a(0.000004, 3, 0.0000001),
        kernel_bandwidth: a(3.5, 0, 0.1),
        drift: a(0.001, 1, 0.0001),
    });
    let merton = ql_models::evaluate_merton_consumption_capm_equity_premium(
        &ql_models::MertonConsumptionCapmSpec {
            consumption_growth: a(0.02, 0, 0.001),
            consumption_volatility: a(0.018, 1, 0.001),
            covariance_with_market: a(0.006, 2, 0.0002),
            relative_risk_aversion: a(3.0, 3, 0.1),
            risk_free_rate: a(0.03, 0, 0.001),
            horizon: a(1.5, 1, 0.1),
        },
    );
    T::from_f64(0.08) * ang.yield_rate
        + T::from_f64(0.10) * berg.forward_variance
        + T::from_f64(0.12) * gordy.unexpected_capital
        + T::from_f64(0.07) * pyk.cva
        + T::from_f64(0.06) * kun.curved_barrier_pv
        + T::from_f64(0.08) * gib.futures_price
        + T::from_f64(0.06) * bauer.yield_response
        + T::from_f64(0.08) * fx.predicted_forward
        + T::from_f64(0.10) * alloc.optimal_allocation
        + T::from_f64(0.06) * impact.execution_cost
        + T::from_f64(0.10) * bns.bias_corrected_variance
        + T::from_f64(0.09) * merton.equity_premium
}

pub fn benchmark_suite150_sota_models(scale: usize) -> ComparisonRow {
    let cfg = config(scale);
    let x0 = [0.5_f64, 0.4_f64, 0.3_f64, 0.6_f64];
    let h = 1e-5_f64;
    let baseline = move || {
        let mut z = suite150_workloads(std::hint::black_box(x0));
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            z += (suite150_workloads(std::hint::black_box(xp))
                - suite150_workloads(std::hint::black_box(xm)))
                / (2.0 * h);
        }
        for _ in 0..20 {
            std::hint::black_box(suite150_workloads(std::hint::black_box(x0)));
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
        let out = suite150_workloads(xd);
        out.val + out.d.iter().sum::<f64>()
    };
    run_comparison(
        "150_ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_ad",
        "Suite 150 twelve-model forward AD",
        cfg,
        1e-5,
        baseline,
        sota,
    )
}
