pub(crate) mod ift;

mod coupled_clause;
mod heston;
mod numerics_ctmc;
mod pde_core;
mod two_factor;

use crate::contract::{
    CorporateAction, DefaultResolutionPolicy, DilutionTerms, InstrumentClass,
    MandatoryConversionTerms, TriggerRule,
};
use crate::diagnostics::{
    BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport, DiagnosticsRequest,
    ModelDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::lsmc::{CbPriceReport, ExerciseSummary};
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ExerciseNode, ResolvedConvertibleBond, adjusted_equity_terms, conversion_terms_at,
    corporate_action_spot, default_settlement, diluted_conversion_ratio,
    effective_put_floor_with_notice, put_cash_component, trigger_event_probability_for_event,
};
use crate::state::{FutureTriggerMode, TriggerStateSpace};
use ql_ad::Real;
use ql_time::Date;
use serde::{Deserialize, Serialize};

pub use coupled_clause::*;
pub use heston::*;
pub use ift::{
    AfvPdeIftGreeksReport, price_afv_pde_with_ift_diagnostics, price_afv_pde_with_ift_greeks,
};
pub use numerics_ctmc::*;
pub use pde_core::*;
pub use two_factor::*;

pub(crate) use coupled_clause::validate_coupled_clause_inputs;
pub(crate) use heston::{
    add_heston_mixed_derivative, price_heston_cb_only, validate_heston_config,
};
pub(crate) use ift::{
    price_afv_pde_with_ift_from_origin, price_afv_pde_with_ift_greeks_and_bond_vega,
};
pub(crate) use numerics_ctmc::{
    IntervalPrincipal, PdeSubstep, afv_working_cells, apply_corporate_action_jump,
    apply_corporate_action_jumps, apply_ex_dividend_jump, continuation_action,
    conversion_eligibility_date, conversion_grid_times, dupire_variance_at, exact_event_date,
    numerical_date, pde_substeps, pde_time_grid, recovery_annuity, spot_axis, uniform_pde_times,
};
pub(crate) use pde_core::{price_afv_pde_with_solve_count, price_afv_with_jumps};
pub(crate) use two_factor::{price_two_factor_cb_only, validate_two_factor_config};

pub(super) use numerics_ctmc::w17_peclet_gap;

use numerics_ctmc::{
    CtmcRows, affine_boundary, boundary_row, interpolate_grid, interpolation_indices,
    resample_log_grid, smooth_max, smooth_min, solve_tridiagonal_factor, solve_tridiagonal_rhs,
    uniform_log_operator,
};
use pde_core::{
    AfvSolveStats, IftOutput, afv_max_trigger_states, price_afv_pde_core,
    price_afv_pde_with_log_grid,
};
use two_factor::{apply_two_factor_event_projection, implicit_slice_solve};

fn afv_market_inputs(
    market: &ConvertibleMarketSnapshot,
    local_variance: Option<&LocalVarianceGrid>,
) -> Result<(f64, f64, f64), CbPricingError> {
    let base_sigma = match (&market.equity_surface, local_variance) {
        (None, Some(grid)) => grid.variance_at_validated(0.0, market.spot).sqrt(),
        _ => {
            market
                .equity_vol_view(crate::market::CurveExtrapolation::FlatForward)?
                .flat_volatility
        }
    };
    let spot = market.effective_spot();
    let sigma = market.effective_volatility(base_sigma);
    if !spot.is_finite() || spot <= 0.0 || !sigma.is_finite() || sigma < 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "effective spot and equity volatility must be finite and in domain".into(),
            ),
        ));
    }
    Ok((spot, base_sigma, sigma))
}

// Validate the domain and resolution even when settlement skips the grid.
pub(crate) fn validate_spot_domain(
    root: f64,
    width: f64,
    count: usize,
) -> Result<(), CbPricingError> {
    let dx = 2.0 * width / (count - 1) as f64;
    if root * (-width).exp() <= 0.0
        || !(root * width.exp()).is_finite()
        || root * (-dx).exp() >= root
        || root * dx.exp() <= root
    {
        return Err(CbPricingError::InvalidRequest(
            "spot grid must be finite and strictly increasing".into(),
        ));
    }
    Ok(())
}

// A fixed FX conversion removes the domestic short rate from stock drift,
// including each stochastic rate slice. Local volatility sets the covariance.
fn node_borrow(market: &ConvertibleMarketSnapshot, borrow: f64, rate: f64, sigma: f64) -> f64 {
    market.cross_currency.map_or(borrow, |fx| {
        borrow + fx.effective_carry_adjustment(rate, sigma)
    })
}

// Each spot slice starts ex common cash. The event projection restores the
// coupon and any amortization exactly once, after the optional obstacles.
struct TerminalPayoff {
    date: Option<Date>,
    actions: Vec<CorporateAction>,
    available: bool,
    base_ratio: f64,
    extra: f64,
    accrued: f64,
    common: f64,
    redemption: f64,
}

impl TerminalPayoff {
    fn new(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        mandatory: bool,
    ) -> Result<Self, CbPricingError> {
        let date = contract.event_grid.dates.last().copied();
        let events = date.map_or(&[][..], |d| contract.live_events_on(d));
        let (extra, accrued) = date
            .map(|d| contract.conversion_adjustments(d, 0.))
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            date,
            actions: date.map_or_else(Vec::new, |d| {
                crate::resolve::passive_actions_on(contract, market, d)
            }),
            available: !mandatory && date.is_some_and(|d| contract.elective_conversion_on(d, None)),
            base_ratio: conversion_terms_at(contract, date, true).1,
            extra,
            accrued,
            common: crate::resolve::common_due_cash(contract, events),
            redemption: crate::resolve::terminal_redemption(contract, date),
        })
    }

    fn ex_spot<T: Real>(&self, spot: T) -> T {
        self.actions.iter().fold(spot, corporate_action_spot)
    }

    fn residuals(
        &self,
        contract: &ResolvedConvertibleBond,
        spots: &[f64],
        dilution: Option<&DilutionTerms>,
        mandatory: Option<&MandatoryConversionTerms>,
    ) -> (Vec<f64>, Vec<f64>) {
        let ratio = diluted_conversion_ratio(self.base_ratio + self.extra, dilution);
        spots
            .iter()
            .map(|&s| {
                let spot = self.ex_spot(s);
                if mandatory.is_some() {
                    let value = contract.mandatory_conversion_value(
                        self.date,
                        self.base_ratio,
                        spot,
                        mandatory,
                        dilution,
                    );
                    return (value, 0.);
                }
                let parity = ratio * spot + self.accrued;
                if self.available && parity > self.redemption {
                    (parity, self.accrued)
                } else {
                    (self.redemption, self.redemption)
                }
            })
            .unzip()
    }
}
