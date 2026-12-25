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
pub use suites::sprint3_sprint4_parity::*;
pub use suites::sprint5_parity::*;
pub use suites::wave_r8_r10_parity::*;
pub use suites::wave_r11_orea_and_structured_parity::*;
pub use suites::wave_r14_simd_sota_parity::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkCli {
    pub scale: usize,
    pub write_report: bool,
    pub extended: bool,
}

pub fn parse_benchmark_cli_args(
    args: impl IntoIterator<Item = String>,
) -> Result<Option<BenchmarkCli>, String> {
    let mut scale = 5;
    let mut write_report = false;
    let mut extended = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--write-report" => write_report = true,
            "--extended" => extended = true,
            "--scale" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--scale requires a positive integer".to_owned())?;
                scale = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --scale value: {value}"))?;
                if scale == 0 {
                    return Err("--scale must be greater than zero".to_owned());
                }
                if suites::capital_margin_bnb::decision_count(scale).is_none() {
                    return Err("--scale exceeds the capital grid capacity".to_owned());
                }
            }
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(BenchmarkCli {
        scale,
        write_report,
        extended,
    }))
}

/// Shared entry point for the binary and the Cargo benchmark.
pub fn run_benchmark_cli(args: impl IntoIterator<Item = String>) -> std::process::ExitCode {
    use std::process::ExitCode;
    const USAGE: &str = "Usage: ql-benches [--scale N] [--extended] [--write-report]";
    let cli = match parse_benchmark_cli_args(args) {
        Ok(Some(cli)) => cli,
        Ok(None) => {
            println!("{USAGE}");
            println!("  --scale N       set repetitions or fixture size by suite (default 5)");
            println!("  --extended      run the 36 extended SOTA parity suites");
            println!("  --write-report  write the canonical BENCHMARK_RESULTS.md");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("error: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if cli.extended && cli.write_report {
        eprintln!(
            "error: --extended cannot be combined with --write-report (BENCHMARK_RESULTS.md tracks the canonical 210-suite catalog)\n{USAGE}"
        );
        return ExitCode::from(2);
    }
    let rows = if cli.extended {
        run_extended_parity_suites(cli.scale)
    } else {
        run_all_benchmarks(cli.scale)
    };
    if let Err(error) = publish_benchmarks(&rows, cli.write_report) {
        eprintln!("error: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
