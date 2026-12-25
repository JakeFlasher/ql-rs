//! Terminal dashboard, standalone `--desk` / `--scenario` CLI renderers, and umbrella SDK,
//! including opt-in, proposal-only convertible stress snapshots.

pub mod prelude;

mod tabs;
pub use tabs::TabId;
mod canvas;
pub use canvas::*;
mod scenario;
pub use scenario::*;
mod live_metrics;
mod workstation;
mod workstation_metrics;
pub use workstation::*;
pub mod curve_quote;
#[doc(hidden)]
pub use curve_quote as curve_quote_v14;
pub use curve_quote::*;
pub mod basel_endgame_quote;
pub mod capital_quote;
pub use basel_endgame_quote::*;
#[doc(hidden)]
pub use capital_quote as capital_quote_v15;
pub use capital_quote::*;

/// Usage text for the terminal executable.  Keeping this as data makes the
/// public parser pure and lets callers decide where (or whether) to display it.
pub const TERMINAL_CLI_USAGE: &str = concat!(
    "Usage: ql-terminal [--plain] [--dump-frame] [--snapshot] [--frames N] [--desk NAME] [--scenario NAME]\n",
    "  --plain           disable ANSI colors and alternate-screen control codes\n",
    "  --dump-frame      render one snapshot for machine capture\n",
    "  --snapshot        render all built-in scenarios once\n",
    "  --frames N        render N interactive frames\n",
    "  --desk NAME       render a standalone desk (orea|dim-tarf|cam-simm|sota-cross-asset|sprint5-frontier|xva-quote|frtb-qccp|frtb-drc|frtb-ctp-ima|sa-cva)\n",
    "  --scenario NAME   select scenario (normal|rates-plus-50bp|vol-spike|curve-inversion|credit-blowout|stagflation)",
);

/// Parsed command-line options for the `ql-terminal` executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalCli {
    pub plain: bool,
    pub snapshot: bool,
    pub dump_frame: bool,
    pub frames: Option<usize>,
    pub desk: Option<DeskKind>,
    pub scenario: Option<ScenarioKind>,
}

/// Backwards-compatible alias for [`TerminalCli`].
pub type TerminalCliArgs = TerminalCli;

/// Parse command-line arguments for the terminal executable.
///
/// The parser is public so the executable has no private unit-test target;
/// integration tests exercise the same parsing logic as the binary.
pub fn parse_terminal_cli_args<I>(args: I) -> Result<Option<TerminalCli>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut plain = false;
    let mut snapshot = false;
    let mut dump_frame = false;
    let mut frames = None;
    let mut desk = None;
    let mut scenario = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--plain" => plain = true,
            "--dump-frame" => dump_frame = true,
            "--snapshot" => snapshot = true,
            "--frames" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--frames requires a non-negative integer".to_owned())?;
                frames = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --frames value: {value}"))?,
                );
            }
            "--desk" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--desk requires a desk name".to_owned())?;
                desk = Some(DeskKind::parse(&value)?);
            }
            "--scenario" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--scenario requires a scenario name".to_owned())?;
                scenario = Some(parse_scenario_cli_arg(&value)?);
            }
            "--help" | "-h" => {
                return Ok(None);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(TerminalCli {
        plain,
        snapshot,
        dump_frame,
        frames,
        desk,
        scenario,
    }))
}

// The implementation modules intentionally share one import surface.  The
// prelude is the single source of truth for the umbrella SDK, so terminal
// internals do not need a second 300-line re-export ledger.
use prelude::*;

const BRAILLE_DOTS: [[u32; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

#[inline]
pub(crate) fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

pub mod sa_cva_quote;
#[doc(hidden)]
pub use sa_cva_quote as sa_cva_quote_v16;
pub use sa_cva_quote::*;
pub mod frtb_qccp_quote;
pub(crate) mod frtb_quote_common;
#[doc(hidden)]
pub use frtb_qccp_quote as frtb_qccp_quote_v17;
pub use frtb_qccp_quote::*;
pub mod frtb_ctp_ima_quote;
pub use frtb_ctp_ima_quote::*;
pub mod frtb_drc_quote;
pub use frtb_drc_quote::*;
pub mod cross_asset_xva_quote;
pub use cross_asset_xva_quote::*;
pub(crate) mod desk_frame;
pub mod institutional_orea_desk;
pub use institutional_orea_desk::*;
pub mod cross_asset_dim_tarf_desk;
pub use cross_asset_dim_tarf_desk::*;
pub mod cam_implied_simm_mtm_desk;
pub use cam_implied_simm_mtm_desk::*;
pub mod sota_cross_asset_desk;
pub use sota_cross_asset_desk::*;
pub mod sprint5_frontier_desk;
pub use sprint5_frontier_desk::*;
pub mod desk_cli;
pub use desk_cli::*;
