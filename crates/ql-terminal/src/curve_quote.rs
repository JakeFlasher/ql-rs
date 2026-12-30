//! Owned workstation binding for multi-pillar quote risk.

use crate::scenario::ConvertibleCrossFactorStressDeskSnapshot;
use ql_portfolio::{
    ConvertibleCurveQuotePullback, ConvertibleCurveQuoteRiskV14, ConvertibleCurveQuoteSpec,
    ConvertibleCurveQuoteUpfrontReportV14, ConvertibleQuoteJet,
    PreparedConvertibleCurveQuoteUpfrontGrid, evaluate_convertible_curve_quote_risk,
};

pub type CurveQuoteSnapshotError = &'static str;

#[derive(Clone, Debug, PartialEq)]
struct OwnedCurveQuoteBinding {
    spec: ConvertibleCurveQuoteSpec,
    quote_values: Vec<f64>,
    pillar_values: Vec<f64>,
    normalized_quote_jacobian: Vec<Vec<f64>>,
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
    /// The grid fixes the quote coordinates and calibrated market lanes.
    /// Risk channels and horizon exposures may come from an independent
    /// valuation on those coordinates, even without an upfront proposal.
    pub fn try_new<const Q: usize>(
        base: ConvertibleCrossFactorStressDeskSnapshot,
        market: &ConvertibleCurveQuotePullback<Q>,
        risk: ConvertibleCurveQuoteRiskV14<Q>,
        proposal: Option<ConvertibleCurveQuoteUpfrontReportV14>,
        grid: &PreparedConvertibleCurveQuoteUpfrontGrid<'_, Q>,
    ) -> Result<Self, CurveQuoteSnapshotError> {
        base.validate()?;
        if market.spec.as_of != base.snapshot.as_of
            || market.spec.currency != base.snapshot.currency
        {
            return Err("curve quote binding date/currency/registry mismatch");
        }
        let risk = evaluate_convertible_curve_quote_risk(market, |_| Ok(risk))
            .map_err(|_| "invalid curve quote risk binding")?;
        if risk.horizon_times.is_empty() || risk.initial_margin.iter().any(|x| x.val < 0.0) {
            return Err("invalid curve quote risk binding");
        }
        let normalized_quote_jacobian = grid
            .bound_quote_jacobian(market)
            .map_err(|_| "invalid normalized curve quote Jacobian")?;
        if let Some(report) = &proposal {
            report
                .validate_against(grid)
                .map_err(|_| "upfront proposal does not match its typed grid")?;
            if report.winner.is_none() {
                return Err("selected multi-pillar proposal is missing a winner");
            }
        }
        let pillar_values = market.pillar_jets.iter().map(|x| x.val).collect();
        let channels = risk.channels.map(|x| ConvertibleQuoteJet {
            value: x.val,
            gradient: x.d1.to_vec(),
            hessian: x.d2.iter().map(|r| r.to_vec()).collect(),
        });
        Ok(Self {
            base,
            binding: OwnedCurveQuoteBinding {
                spec: market.spec.clone(),
                quote_values: market.quote_values.to_vec(),
                pillar_values,
                normalized_quote_jacobian,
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
        let b = &self.binding;
        let n = b.spec.quote_ids.len();
        let expected_pillars = b
            .spec
            .curves
            .iter()
            .map(|curve| curve.pillar_dates.len())
            .sum::<usize>();
        if b.spec.as_of != self.base.snapshot.as_of
            || b.spec.currency != self.base.snapshot.currency
            || n == 0
            || b.quote_values.len() != n
            || b.spec.quote_units.len() != n
            || b.spec.quote_ids.iter().enumerate().any(|(i, id)| {
                id.trim().is_empty() || b.spec.quote_ids[..i].iter().any(|x| x == id)
            })
            || b.spec
                .quote_units
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || b.quote_values.iter().any(|x| !x.is_finite())
            || b.pillar_values.is_empty()
            || b.pillar_values.len() != expected_pillars
            || b.pillar_values.iter().any(|x| !x.is_finite())
            || b.normalized_quote_jacobian.len() != expected_pillars
            || b.normalized_quote_jacobian
                .iter()
                .any(|row| row.len() != n || row.iter().any(|x| !x.is_finite()))
            || b.quote_values
                .iter()
                .zip(&b.spec.quote_units)
                .any(|(q, unit)| !(q / unit).is_finite())
            || b.horizon_times.len() != b.exposure.len()
            || b.horizon_times.len() != b.initial_margin.len()
            || b.horizon_times.is_empty()
            || b.horizon_times.iter().any(|x| !x.is_finite() || *x < 0.0)
            || b.horizon_times.windows(2).any(|w| w[1] <= w[0])
            || b.exposure.iter().any(|x| !x.is_finite())
            || b.initial_margin.iter().any(|x| !x.is_finite() || *x < 0.0)
            || b.channels.iter().any(|j| {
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
        &self.binding.spec.quote_ids
    }

    pub fn normalized_quote_jacobian(&self) -> &[Vec<f64>] {
        &self.binding.normalized_quote_jacobian
    }

    pub fn quote_values(&self) -> &[f64] {
        &self.binding.quote_values
    }
}
