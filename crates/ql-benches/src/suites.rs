use crate::harness::{
    BenchConfig, ComparisonRow, configured_counts, run_comparison, with_config_override,
};
use ql_ad::{Dual, Dual2, Real, TapeVar};
use ql_commodities as _;
use ql_credit::asb_recursive_expected_tranche_loss;
use ql_credit::{
    BaseCorrelationTrancheQuote, CalibratedCreditCurve, CdsQuote, CreditDefaultSwap, IsdaCdsEngine,
    OKaneBespokeBaseCorrelationSpec, ProtectionSide, SurvivalProbabilityCurve,
    bootstrap_base_correlation_curve, price_mezzanine_tranche_base_correlation,
    price_okane_bespoke_tranche_and_student_t_basket,
};
use ql_curves::{
    CalibratedCurveSystem, DiscountCurve, FlatForwardCurve, MonotoneConvexZeroCurve,
    SingleCurveHelper, YieldTermStructure,
};
use ql_dml::{cholesky_lower, price_correlated_basket_call_aad};
use ql_exotics::{
    BarrierOptionSpec, BarrierType, ExcursionClockKind, MonitoringFrequency,
    ParisianBarrierOptionSpec, price_barrier_option, price_parisian_option_mc_ad,
};
use ql_fixed_income::{
    CmoTrancheSpec, CmoWaterfallSpec, NelsonSiegelSvensson, SpecifiedPoolMbsSpec,
    TbaDollarRollSpec, TuckmanKeyRateDurationSpec, analyze_tba_dollar_roll,
    analyze_tuckman_key_rate_durations_and_pca_hedge, price_cmo_waterfall,
    price_specified_pool_mbs,
};
use ql_fx::{CalibratedXccsCurve, ConstNotionalXccs, XccsQuote};
use ql_fx::{
    FxSmileQuote, FxVannaVolgaSmile, WystupFxStructuredProductSpec,
    evaluate_wystup_fx_accumulator_and_dcd,
};
use ql_inflation::{
    BrigoMercurioInflationMarketModelSpec, JarrowYildirimParams, YoYInflationCapFloor,
    YoYInflationCapFloorType, ZeroInflationCurve, price_brigo_mercurio_yoy_and_lpi_market_model,
    price_yoy_capfloor_jarrow_yildirim,
};
use ql_instruments::{FixedRateLeg, OptionType, ResolvedCouponLeg};
use ql_levy::{VarianceGamma, cos_levy_price_strip};
use ql_mc::{GbmSoaSimulator, PhiloxRng, price_asian_arithmetic_rqmc};
use ql_models::HullWhite1F;
use ql_models::{
    Bergomi2FParams, HestonParams, QuadraticRoughHestonParams, bergomi_2f_implied_vol_bg,
    heston_cos_price, qrh_implied_vol_expansion,
};
use ql_portfolio::{
    BoxConstrainedMarkowitzSpec, MarketSnapshot, NestedClusteredOptimizationSpec, PortfolioDag,
    PortfolioTrade, box_constrained_markowitz_weights, conditional_drawdown_at_risk,
    entropic_value_at_risk, factor_risk_attribution, gerber_covariance_matrix,
    nested_clustered_optimization_weights, risk_budgeting_weights,
};
use ql_rates as _;
use ql_rates::{
    CheyetteSwaptionSpec, RfrCapletSpec, RfrRateType, price_cheyette_swaption_markov_projection,
    willems_backward_sabr_caplet_price, willems_backward_sabr_caplet_strip,
};
use ql_scripting::{BytecodeProgram, ScriptMcEngine, ScriptedProduct};
use ql_time::{BitsetCalendar, Date, DayCounter, Frequency};
use ql_vol::{
    AdSabrSmile, CalibratedSabrSmile, SmileStrikeQuote, black76_undiscounted, implied_black_vol,
    implied_black_vol_dual2,
};
use ql_xva::{NettingSetSwap, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva};
use std::sync::Arc;

fn config(scale: usize) -> BenchConfig {
    let (warmup_iters, samples) = configured_counts(1, 3);
    BenchConfig {
        warmup_iters,
        samples,
        // Repeat each fixed workload enough times to amortize timer and
        // scheduler jitter when the workspace's integration binaries run in
        // parallel.  `scale` changes only this repetition count; the domain
        // workload itself remains invariant across test and bench modes.
        // The short parity configuration intentionally uses one iteration so
        // the complete 39-suite test remains a fast (<2s on CI) invariant
        // check rather than a second timing benchmark.
        iters_per_sample: if samples <= 3 {
            scale.max(1)
        } else {
            scale.max(1) * 8
        },
    }
}

#[path = "suite149.rs"]
mod suite149;
pub use suite149::{
    benchmark_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf,
    suite149_workloads,
};
#[path = "suite150.rs"]
mod suite150;
pub use suite150::{benchmark_suite150_sota_models, suite150_workloads};
#[path = "suites_generated.rs"]
mod generated;
pub use generated::*;
