//! Owned workstation binding for multi-pillar quote risk.

use crate::scenario::ConvertibleCrossFactorStressDeskSnapshot;
use ql_portfolio::{
    ConvertibleCurveQuotePullbackV14, ConvertibleCurveQuoteRiskV14,
    ConvertibleCurveQuoteUpfrontReportV14, ConvertibleQuoteJet,
    PreparedConvertibleCurveQuoteUpfrontGridV14,
};

#[derive(Clone, Debug, PartialEq)]
struct OwnedCurveQuoteBinding {
    spec: ql_portfolio::ConvertibleCurveQuoteSpecV14,
    quote_ids: Vec<String>,
    quote_values: Vec<f64>,
    quote_units: Vec<f64>,
    pillar_values: Vec<f64>,
    horizon_times: Vec<f64>,
    exposure: Vec<f64>,
    initial_margin: Vec<f64>,
    channels: [ConvertibleQuoteJet; 10],
}

/// A proposal-only, `'static` workstation object.  The generic AD width is
/// intentionally erased after validation; the immutable quote/curve binding
/// remains owned so an installed snapshot cannot outlive its preparation grid.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMultiPillarQuoteDeskSnapshot {
    base: ConvertibleCrossFactorStressDeskSnapshot,
    binding: OwnedCurveQuoteBinding,
    proposal: Option<ConvertibleCurveQuoteUpfrontReportV14>,
}

impl ConvertibleMultiPillarQuoteDeskSnapshot {
    pub fn try_new<const Q: usize>(
        base: ConvertibleCrossFactorStressDeskSnapshot,
        market: &ConvertibleCurveQuotePullbackV14<Q>,
        risk: ConvertibleCurveQuoteRiskV14<Q>,
        proposal: Option<ConvertibleCurveQuoteUpfrontReportV14>,
        grid: &PreparedConvertibleCurveQuoteUpfrontGridV14<'_, Q>,
    ) -> Result<Self, &'static str> {
        base.validate()?;
        if market.spec.as_of != base.snapshot.as_of
            || market.spec.currency != base.snapshot.currency
            || market.quote_values.len() != market.spec.quote_ids.len()
            || market.spec.quote_units.len() != market.spec.quote_ids.len()
        {
            return Err("curve quote binding date/currency/registry mismatch");
        }
        if risk.non_differentiable
            || risk.horizon_times.len() != risk.exposure.len()
            || risk.horizon_times.len() != risk.initial_margin.len()
            || risk.horizon_times.windows(2).any(|w| w[1] <= w[0])
            || risk.exposure.iter().any(|x| !finite_dual(x))
            || risk.initial_margin.iter().any(|x| !finite_dual(x))
            || risk.channels.iter().any(|x| !finite_dual(x))
        {
            return Err("invalid curve quote risk binding");
        }
        if let Some(report) = &proposal {
            report
                .validate_against(grid)
                .map_err(|_| "upfront proposal does not match its typed grid")?;
            if report.winner.is_none() {
                return Err("selected multi-pillar proposal is missing a winner");
            }
        }
        let mut pillar_values = Vec::new();
        for curve in &market.curves.discount_and_projection {
            pillar_values.extend(curve.discounts.iter().map(|x| x.val));
        }
        for curve in &market.curves.credit {
            pillar_values.extend(curve.hazard_rates.iter().map(|x| x.val));
        }
        let channels = risk.channels.map(|x| ConvertibleQuoteJet {
            value: x.val,
            gradient: x.d1.to_vec(),
            hessian: x.d2.iter().map(|r| r.to_vec()).collect(),
        });
        Ok(Self {
            base,
            binding: OwnedCurveQuoteBinding {
                spec: market.spec.clone(),
                quote_ids: market.spec.quote_ids.clone(),
                quote_values: market.quote_values.to_vec(),
                quote_units: market.spec.quote_units.clone(),
                pillar_values,
                horizon_times: risk.horizon_times,
                exposure: risk.exposure.into_iter().map(|x| x.val).collect(),
                initial_margin: risk.initial_margin.into_iter().map(|x| x.val).collect(),
                channels,
            },
            proposal,
        })
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        self.base.validate()?;
        let n = self.binding.quote_ids.len();
        if n == 0
            || self.binding.spec.quote_ids != self.binding.quote_ids
            || self.binding.spec.quote_units != self.binding.quote_units
            || self.binding.quote_values.len() != n
            || self.binding.quote_units.len() != n
            || self.binding.quote_ids.iter().enumerate().any(|(i, id)| {
                id.trim().is_empty() || self.binding.quote_ids[..i].iter().any(|x| x == id)
            })
            || self
                .binding
                .quote_units
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || self.binding.quote_values.iter().any(|x| !x.is_finite())
            || self.binding.horizon_times.len() != self.binding.exposure.len()
            || self.binding.horizon_times.len() != self.binding.initial_margin.len()
            || self.binding.horizon_times.windows(2).any(|w| w[1] <= w[0])
            || self.binding.channels.iter().any(|j| {
                !j.value.is_finite()
                    || j.gradient.len() != n
                    || j.hessian.len() != n
                    || j.gradient.iter().any(|x| !x.is_finite())
                    || j.hessian
                        .iter()
                        .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
            })
        {
            return Err("invalid owned multi-pillar quote binding");
        }
        if self.proposal.as_ref().is_some_and(|p| p.winner.is_none()) {
            return Err("multi-pillar proposal has no selected winner");
        }
        Ok(())
    }

    pub fn proposal(&self) -> Option<&ConvertibleCurveQuoteUpfrontReportV14> {
        self.proposal.as_ref()
    }

    pub fn base(&self) -> &ConvertibleCrossFactorStressDeskSnapshot {
        &self.base
    }

    pub fn quote_ids(&self) -> &[String] {
        &self.binding.quote_ids
    }

    pub fn quote_values(&self) -> &[f64] {
        &self.binding.quote_values
    }
}

fn finite_dual<const Q: usize>(x: &ql_ad::Dual2<Q>) -> bool {
    x.val.is_finite()
        && x.d1.iter().all(|v| v.is_finite())
        && x.d2.iter().flatten().all(|v| v.is_finite())
}
