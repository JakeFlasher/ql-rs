use crate::events::EventLedgerVersion;
use serde::{Deserialize, Serialize};

/// Pure pre-flight capability classification for a concrete contract, market,
/// and engine configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ComputedEngineCapability {
    /// The selected backend can value the supplied inputs without an explicit
    /// approximation at the configured resolution.
    SupportedExact,
    /// The backend is available, but one or more documented approximations are
    /// active.  The optional bound is expressed in price units.
    SupportedWithApproximation {
        reason: String,
        error_bound: Option<f64>,
    },
    /// The contract or requested resource exceeds the backend's supported
    /// clause/resource envelope.
    Unsupported { reason: String },
    /// Inputs fail validation before any numerical work is attempted.
    InvalidInput { error: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapabilityStatus {
    Supported,
    Approximation,
    UnsupportedClause,
    UnsupportedInstrumentClass,
    MissingMarketInput,
    ResourceLimit,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityReport {
    pub status: CapabilityStatus,
    pub mode: String,
    pub details: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvergenceReport {
    pub grid_sizes: Vec<usize>,
    pub time_steps: Vec<usize>,
    pub values: Vec<f64>,
    pub absolute_errors: Vec<f64>,
    pub stable: bool,
    pub tolerance: f64,
    pub complementarity_residual: f64,
    pub fallback_used: bool,
}

impl Default for ConvergenceReport {
    fn default() -> Self {
        Self {
            grid_sizes: Vec::new(),
            time_steps: Vec::new(),
            values: Vec::new(),
            absolute_errors: Vec::new(),
            stable: true,
            tolerance: 1e-6,
            complementarity_residual: 0.0,
            fallback_used: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbabilityDiagnostics {
    pub conversion: f64,
    pub issuer_call: f64,
    pub holder_put: f64,
    pub default: f64,
}

/// Shared cross-backend action-trace payload. It is intentionally a bounded
/// summary: the canonical ordered event details remain in the conformance
/// trace, while every model report carries the same event-version/probability
/// shape for replay and attribution consumers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionTraceSummary {
    pub event_state_version: EventLedgerVersion,
    pub event_count: usize,
    pub probabilities: ProbabilityDiagnostics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryDiagnostics {
    pub policy: String,
    pub lower_value: f64,
    pub upper_value: f64,
    pub lower_finite: bool,
    pub upper_finite: bool,
    pub recovery_conservation_error: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticsRequest {
    pub include_event_ledger: bool,
    pub include_convergence: bool,
    pub include_probabilities: bool,
    #[serde(default = "default_include_lattice_summary")]
    pub include_lattice_summary: bool,
    pub convergence_tolerance: f64,
}

fn default_include_lattice_summary() -> bool {
    true
}

impl Default for DiagnosticsRequest {
    fn default() -> Self {
        Self {
            include_event_ledger: true,
            include_convergence: true,
            include_probabilities: true,
            include_lattice_summary: true,
            convergence_tolerance: 1e-4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDiagnostics {
    pub capability: CapabilityReport,
    pub convergence: ConvergenceReport,
    pub probabilities: ProbabilityDiagnostics,
    pub event_state_version: EventLedgerVersion,
    pub action_trace: ActionTraceSummary,
    pub boundaries: BoundaryDiagnostics,
    pub warnings: Vec<String>,
}

impl ModelDiagnostics {
    /// Rolled, fully settled claims retain the exercise ledger for replay.
    pub(crate) fn settled(contract: &crate::resolve::ResolvedConvertibleBond) -> Self {
        let mut report = Self::for_contract(contract);
        report.capability.mode = "settled".into();
        report.boundaries.policy = "no remaining claim".into();
        report
    }

    pub(crate) fn for_contract(contract: &crate::resolve::ResolvedConvertibleBond) -> Self {
        // The public event rows and priority policy may have changed since
        // resolution. Stamp the ledger used for this valuation.
        let mut report = Self::baseline(contract.current_event_version());
        report.action_trace.event_count = contract.event_book.events.len();
        report
    }

    pub(crate) fn matches_ledger(&self, version: &EventLedgerVersion, count: usize) -> bool {
        self.event_state_version == *version
            && self.action_trace.event_state_version == *version
            && self.action_trace.event_count == count
    }

    pub fn baseline(event_state_version: EventLedgerVersion) -> Self {
        Self {
            capability: CapabilityReport {
                status: CapabilityStatus::Supported,
                mode: "baseline".into(),
                details: Vec::new(),
            },
            convergence: ConvergenceReport::default(),
            probabilities: ProbabilityDiagnostics::default(),
            event_state_version: event_state_version.clone(),
            action_trace: ActionTraceSummary {
                event_state_version,
                event_count: 0,
                probabilities: ProbabilityDiagnostics::default(),
            },
            boundaries: BoundaryDiagnostics {
                policy: "unspecified".into(),
                lower_value: 0.0,
                upper_value: 0.0,
                lower_finite: true,
                upper_finite: true,
                recovery_conservation_error: 0.0,
            },
            warnings: Vec::new(),
        }
    }
}
