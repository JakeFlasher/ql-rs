//! Offline quantitative-finance benchmarks and numerical parity workloads.
#![doc(hidden)]

mod catalog;
pub mod harness;
pub use catalog::*;
pub use harness::{
    BenchConfig, ComparisonRow, format_benchmark_report, format_markdown_table, publish_benchmarks,
    run_comparison, write_benchmark_report,
};

mod suites;
pub use suites::ccb_suite::{
    benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt,
    benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt_ordered,
    benchmark_ccb_multiequity_curvature_and_exact_compression,
    benchmark_ccb_multiequity_curvature_and_exact_compression_ordered,
};

pub use suites::basel_endgame_pillar1_bnb::*;
pub use suites::cam_implied_simm_mtm_parity::*;
pub use suites::capital_margin_bnb::*;
pub use suites::ccb_curve_quote_upfront_bnb::*;
pub use suites::ccb_port_dml_mc_endgame::*;
pub use suites::ccb_quote_pullback_bnb::*;
pub use suites::comm_models_vol_rates_fi::*;
pub use suites::curves_vol_models_rates::*;
pub use suites::exotics_levy_credit_fi_ccb::*;
pub use suites::frtb_drc_clearing_bnb::*;
pub use suites::frtb_sec_ctp_ima_dag_bnb::*;
pub use suites::jy_cirpp_dim_and_tarf_parity::*;
pub use suites::math_pde_script_fx_infl::*;
pub use suites::next_stage_regulatory::*;
pub use suites::portfolio_dml_mc::*;
pub use suites::qccp_clearing_frtb_bnb::*;
pub use suites::regulatory_ecl::*;
pub use suites::sa_cva_collateral_bnb::*;
pub use suites::wave_r8_r10_parity::*;
pub use suites::wave_r11_orea_and_structured_parity::*;
