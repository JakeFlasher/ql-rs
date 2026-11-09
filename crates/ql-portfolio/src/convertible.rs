//! Small adapter for valuing an already-resolved CCB book.
//!
//! The adapter deliberately does not resolve contracts, flatten clauses, or
//! introduce another cache.  Resolution and model dispatch remain owned by
//! `ccb`; this boundary only applies signed face scaling and aggregates the
//! cash-unit reports in deterministic input order.

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ConvertibleBookError {
    #[error("convertible book is empty")]
    EmptyBook,
    #[error("invalid convertible position {index}: {message}")]
    InvalidPosition { index: usize, message: String },
    #[error("convertible book currencies must match")]
    MixedCurrencies,
    #[error("convertible book valuation dates must match")]
    MixedValuationDates,
    #[error("convertible pricing failed at position {index}: {source}")]
    Pricing {
        index: usize,
        #[source]
        source: ccb::CbPricingError,
    },
    #[error("convertible book numerical overflow: {0}")]
    Numerical(&'static str),
}

/// A borrowed, resolved position.  The contract and market must already be
/// resolved on the same valuation date; no contract mutation occurs here.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedConvertiblePosition<'a> {
    pub contract: &'a ccb::ResolvedConvertibleBond,
    pub market: &'a ccb::ConvertibleMarketSnapshot,
    pub pricing_request: ccb::CbPricingRequest,
    pub signed_face_notional: f64,
}

impl<'a> ResolvedConvertiblePosition<'a> {
    pub fn new(
        contract: &'a ccb::ResolvedConvertibleBond,
        market: &'a ccb::ConvertibleMarketSnapshot,
        pricing_request: ccb::CbPricingRequest,
        signed_face_notional: f64,
    ) -> Self {
        Self {
            contract,
            market,
            pricing_request,
            signed_face_notional,
        }
    }

    /// Compatibility constructor using the shorter request spelling.
    pub fn with_request(
        contract: &'a ccb::ResolvedConvertibleBond,
        market: &'a ccb::ConvertibleMarketSnapshot,
        request: ccb::CbPricingRequest,
        signed_face_notional: f64,
    ) -> Self {
        Self::new(contract, market, request, signed_face_notional)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConvertiblePositionValuation {
    pub report: ccb::ConvertibleBondReport,
    pub face_per_unit: f64,
    pub signed_face_notional: f64,
    pub cash_pv: f64,
    pub cash_delta: f64,
    pub gamma_pnl_1pct: f64,
    pub vega_1vol_point: f64,
    pub parallel_rate_01: f64,
    pub parallel_hazard_01: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConvertibleBookValuation {
    pub currency: ccb::Currency,
    pub valuation_date: ql_time::Date,
    pub signed_face_notional: f64,
    pub face_per_unit: f64,
    pub positions: Vec<ResolvedConvertiblePositionValuation>,
    pub total_cash_pv: f64,
    pub total_cash_delta: f64,
    pub total_gamma_pnl_1pct: f64,
    pub total_vega_1vol_point: f64,
    pub total_parallel_rate_01: f64,
    pub total_parallel_hazard_01: f64,
    pub cash_pv: f64,
    pub cash_delta: f64,
    pub gamma_pnl_1pct: f64,
    pub vega_1vol_point: f64,
    pub parallel_rate_01: f64,
    pub parallel_hazard_01: f64,
}

impl ResolvedConvertibleBookValuation {
    /// Explicit aliases make the aggregate unit labels hard to lose when a
    /// caller passes the report to a desk or risk serializer.
    pub fn cash_pv(&self) -> f64 {
        self.total_cash_pv
    }
    pub fn cash_delta(&self) -> f64 {
        self.total_cash_delta
    }
    pub fn parallel_hazard_01(&self) -> f64 {
        self.total_parallel_hazard_01
    }
}

fn finite_product(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a * b).is_finite()
}

fn add_checked(total: &mut f64, value: f64) -> Result<(), ConvertibleBookError> {
    let next = *total + value;
    if !value.is_finite() || !next.is_finite() {
        return Err(ConvertibleBookError::Numerical(
            "aggregate component overflow",
        ));
    }
    *total = next;
    Ok(())
}

/// Value an ordered set of resolved positions with CCB Greeks enabled.
pub fn evaluate_resolved_convertible_book(
    positions: &[ResolvedConvertiblePosition<'_>],
) -> Result<ResolvedConvertibleBookValuation, ConvertibleBookError> {
    let first = positions.first().ok_or(ConvertibleBookError::EmptyBook)?;
    let currency = first.contract.spec.spec.currency.clone();
    let valuation_date = first.contract.valuation_date;
    let mut reports = Vec::with_capacity(positions.len());
    let mut total_cash_pv = 0.0;
    let mut total_cash_delta = 0.0;
    let mut total_gamma_pnl_1pct = 0.0;
    let mut total_vega_1vol_point = 0.0;
    let mut total_parallel_rate_01 = 0.0;
    let mut total_parallel_hazard_01 = 0.0;
    let mut signed_face_notional = 0.0;

    for (index, position) in positions.iter().enumerate() {
        if position.contract.valuation_date != valuation_date
            || position.market.valuation_date != valuation_date
        {
            return Err(ConvertibleBookError::MixedValuationDates);
        }
        if position.contract.spec.spec.currency != currency || position.market.currency != currency
        {
            return Err(ConvertibleBookError::MixedCurrencies);
        }
        let face = position.contract.spec.spec.face_per_unit;
        if !face.is_finite() || face <= 0.0 {
            return Err(ConvertibleBookError::InvalidPosition {
                index,
                message: "face_per_unit must be finite and positive".into(),
            });
        }
        if !position.signed_face_notional.is_finite() {
            return Err(ConvertibleBookError::InvalidPosition {
                index,
                message: "signed_face_notional must be finite".into(),
            });
        }
        let mut request = position.pricing_request;
        request.risk.include_greeks = true;
        let report = ccb::try_price_cb(position.contract, position.market, &request)
            .map_err(|source| ConvertibleBookError::Pricing { index, source })?;
        let scale = position.signed_face_notional / face;
        let spot = position.market.spot;
        if !scale.is_finite() || !spot.is_finite() || !finite_product(scale, report.model_price) {
            return Err(ConvertibleBookError::Numerical(
                "position cash scaling overflow",
            ));
        }
        let cash_pv = report.model_price * scale;
        let cash_delta = report.greeks.delta * scale;
        let gamma_pnl_1pct = 0.5 * report.greeks.gamma * (spot * 0.01).powi(2) * scale;
        let vega_1vol_point = report.greeks.vega * 0.01 * scale;
        // `rho` is the parallel rate derivative per unit rate; convert once
        // to a one-basis-point parallel move.  Key-rate buckets remain
        // available on the underlying CCB report and are not re-summed here.
        let parallel_rate_01 = report.greeks.rho * 1e-4 * scale;
        // `Greeks::cs01` is per unit hazard.  Convert exactly once to a 1bp
        // hazard shift before applying the signed face scale.
        let parallel_hazard_01 = report.greeks.cs01_per_bp() * scale;
        if [
            cash_pv,
            cash_delta,
            gamma_pnl_1pct,
            vega_1vol_point,
            parallel_rate_01,
            parallel_hazard_01,
        ]
        .iter()
        .any(|value| !value.is_finite())
        {
            return Err(ConvertibleBookError::Numerical("position risk overflow"));
        }
        add_checked(&mut total_cash_pv, cash_pv)?;
        add_checked(&mut total_cash_delta, cash_delta)?;
        add_checked(&mut total_gamma_pnl_1pct, gamma_pnl_1pct)?;
        add_checked(&mut total_vega_1vol_point, vega_1vol_point)?;
        add_checked(&mut total_parallel_rate_01, parallel_rate_01)?;
        add_checked(&mut total_parallel_hazard_01, parallel_hazard_01)?;
        add_checked(&mut signed_face_notional, position.signed_face_notional)?;
        reports.push(ResolvedConvertiblePositionValuation {
            report,
            face_per_unit: face,
            signed_face_notional: position.signed_face_notional,
            cash_pv,
            cash_delta,
            gamma_pnl_1pct,
            vega_1vol_point,
            parallel_rate_01,
            parallel_hazard_01,
        });
    }

    Ok(ResolvedConvertibleBookValuation {
        currency,
        valuation_date,
        signed_face_notional,
        face_per_unit: first.contract.spec.spec.face_per_unit,
        positions: reports,
        total_cash_pv,
        total_cash_delta,
        total_gamma_pnl_1pct,
        total_vega_1vol_point,
        total_parallel_rate_01,
        total_parallel_hazard_01,
        cash_pv: total_cash_pv,
        cash_delta: total_cash_delta,
        gamma_pnl_1pct: total_gamma_pnl_1pct,
        vega_1vol_point: total_vega_1vol_point,
        parallel_rate_01: total_parallel_rate_01,
        parallel_hazard_01: total_parallel_hazard_01,
    })
}

pub type ResolvedConvertibleBookReport = ResolvedConvertibleBookValuation;
pub type ResolvedConvertiblePositionReport = ResolvedConvertiblePositionValuation;
pub type ResolvedConvertibleBookError = ConvertibleBookError;
