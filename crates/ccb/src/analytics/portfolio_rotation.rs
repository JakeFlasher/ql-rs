//! Lifecycle quadrant rotation, index attribution, multifactor alpha, core-satellite/barbell/CPPI, and institutional mandate allocation analytics.
//! Panel identifiers must be unique and nonempty after trimming. Reports
//! and score tie-breaks retain the original spelling.
//!
//! Where a context constructor seeds an issue or position size from
//! per-unit outstanding principal, it illustrates one million units before
//! applying scenario bounds. A balance of 100 RMB per unit gives 100 million
//! RMB of par (1 yi). Supply the scenario fields directly for actual holdings,
//! aggregate issuance, float and capital assumptions.

use crate::analytics::{
    CbAnalyticsContext, CbUnifiedContractBridgeReport, common::validated_bridge,
};
use crate::errors::CcbError;

mod crowding_and_fund_constraints;
mod factor_alpha_and_allocation;
mod index_and_esg_flows;
mod institutional_capital_and_mandates;
mod lifecycle_and_regime_rotation;

pub use crowding_and_fund_constraints::*;
pub use factor_alpha_and_allocation::*;
pub use index_and_esg_flows::*;
pub use institutional_capital_and_mandates::*;
pub use lifecycle_and_regime_rotation::*;

fn distinct_bonds<'a>(mut names: impl ExactSizeIterator<Item = &'a str>) -> bool {
    let mut ids = std::collections::HashSet::with_capacity(names.len());
    names.all(|name| {
        let id = name.trim();
        !id.is_empty() && ids.insert(id)
    })
}

fn portfolio_bridge(
    ctx: &CbAnalyticsContext<'_>,
) -> Result<CbUnifiedContractBridgeReport, CcbError> {
    let principal = ctx.contract.state.outstanding_principal;
    if !principal.is_finite() || principal <= 0. {
        return Err(CcbError::InvalidMarketData(
            "portfolio scenarios require finite, positive outstanding principal".into(),
        ));
    }
    validated_bridge(ctx)
}
