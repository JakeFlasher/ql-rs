//! Small adapter for valuing an already-resolved CCB book.
//!
//! The adapter deliberately does not resolve contracts, flatten clauses, or
//! introduce another cache.  Resolution and model dispatch remain owned by
//! `ccb`; this boundary only applies signed face scaling and aggregates the
//! cash-unit reports in deterministic input order.

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ConvertibleBookError {
    #[error("convertible netting-set XVA: {0}")]
    Xva(#[from] crate::AscotXvaError),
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
    #[error("invalid convertible frontier request: {0}")]
    InvalidFrontier(&'static str),
    #[error("convertible panel calibration failed: {0}")]
    Calibration(#[source] ccb::CbPricingError),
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

    fn greeks_request(&self) -> ccb::CbPricingRequest {
        let mut request = self.pricing_request;
        request.risk.include_greeks = true;
        request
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
    /// Compatibility alias for net_face_notional.
    pub signed_face_notional: f64,
    pub net_face_notional: f64,
    pub gross_face_notional: f64,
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
    /// Signed per-100 book statistic; a zero-net book uses gross face instead.
    pub fn per_100(&self, cash: f64) -> f64 {
        let denominator = if self.net_face_notional == 0.0 {
            self.gross_face_notional
        } else {
            self.net_face_notional
        };
        if denominator == 0.0 {
            0.0
        } else {
            ql_math::scaled_math::mul_ratio(100., cash, denominator)
        }
    }

    /// Explicit aliases make the aggregate unit labels hard to lose when a
    /// caller passes the report to a desk or risk serializer.
    #[allow(clippy::misnamed_getters)]
    pub fn cash_pv(&self) -> f64 {
        self.total_cash_pv
    }
    #[allow(clippy::misnamed_getters)]
    pub fn cash_delta(&self) -> f64 {
        self.total_cash_delta
    }
    #[allow(clippy::misnamed_getters)]
    pub fn parallel_hazard_01(&self) -> f64 {
        self.total_parallel_hazard_01
    }
}

fn cash_values(report: &ccb::ConvertibleBondReport, spot: f64, face: f64, signed: f64) -> [f64; 6] {
    if signed == 0. {
        return [0.; 6];
    }
    let g = &report.greeks;
    let scale = signed / face;
    // Gamma P&L uses a 1% spot move. Vega uses a volatility point,
    // rho and the hazard derivative each use one basis point.
    let amount = [
        report.model_price,
        g.delta,
        0.5 * g.gamma * (spot * 0.01).powi(2),
        g.vega * 0.01,
        g.rho * 1e-4,
        g.cs01_per_bp(),
    ];
    if scale.is_normal()
        && amount[2..]
            .iter()
            .zip([g.gamma, g.vega, g.rho, g.cs01])
            .all(|(value, input)| value.is_normal() || (*value == 0. && input == 0.))
    {
        return amount.map(|x| x * scale);
    }
    // A unit count or a standalone bump cashflow may be out of range
    // even when the final signed exposure fits.
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    let scale = wide(signed) / face;
    let shock = wide(spot) * 0.01;
    [
        scale * report.model_price,
        scale * g.delta,
        scale * g.gamma * 0.5 * shock * shock,
        scale * g.vega * 0.01,
        scale * g.rho * 1e-4,
        scale * g.cs01 * 1e-4,
    ]
    .map(|x| x.to_f64())
}

pub(crate) fn exact_cash_sum(amounts: impl Iterator<Item = f64>) -> f64 {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let terms = amounts.map(|x| (one, [x])).collect::<Vec<_>>();
    ql_ad::sum_products(&terms)
}

// Financial identity is independent of how a pricer groups like claims.
pub(crate) fn face_totals(faces: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let mut net = 0.;
    let mut gross = 0.;
    let mut long = false;
    let mut short = false;
    for face in faces.clone() {
        net += face;
        gross += face.abs();
        long |= face > 0.;
        short |= face < 0.;
    }
    if long && short && gross.is_finite() {
        net = exact_cash_sum(faces.clone());
        // A rounded gross sum must still dominate the corrected net face.
        if net.abs() > gross {
            gross = exact_cash_sum(faces.map(f64::abs));
        }
    }
    (net, gross)
}

// Aggregate opposite lots of the same claim before applying the cash
// scaling. The first occurrence retains the net and its caller-order slot.
fn net_opposing_faces(positions: &[ResolvedConvertiblePosition<'_>]) -> Option<Vec<f64>> {
    if !positions.iter().any(|p| p.signed_face_notional < 0.)
        || !positions.iter().any(|p| p.signed_face_notional > 0.)
    {
        return None;
    }
    let mut groups = std::collections::BTreeMap::new();
    for (i, p) in positions
        .iter()
        .enumerate()
        .filter(|(_, p)| p.signed_face_notional != 0.)
    {
        let peers = groups
            .entry(&p.contract.spec.spec.id)
            .or_insert_with(Vec::<Vec<usize>>::new);
        if let Some(group) = peers.iter_mut().find(|group| {
            let other = &positions[group[0]];
            p.contract == other.contract
                && p.market == other.market
                && p.greeks_request() == other.greeks_request()
        }) {
            group.push(i);
        } else {
            peers.push(vec![i]);
        }
    }
    let face = |i: usize| positions[i].signed_face_notional;
    let mut net = None;
    for group in groups.into_values().flatten() {
        let first = group[0];
        if group
            .iter()
            .all(|&i| face(i).signum() == face(first).signum())
        {
            continue;
        }
        let amounts = net.get_or_insert_with(|| (0..positions.len()).map(face).collect::<Vec<_>>());
        amounts[first] = exact_cash_sum(group.iter().copied().map(face));
        for &idx in &group[1..] {
            amounts[idx] = 0.;
        }
    }
    net
}

impl ResolvedConvertiblePositionValuation {
    fn book_amounts(&self) -> [f64; 6] {
        [
            self.cash_pv,
            self.cash_delta,
            self.gamma_pnl_1pct,
            self.vega_1vol_point,
            self.parallel_rate_01,
            self.parallel_hazard_01,
        ]
    }
}

/// Value every row with CCB Greeks enabled. For totals, opposite lots of
/// identical contracts, markets and effective requests are combined at
/// their first occurrence before scaling by face. Gross face uses all lots.
pub fn evaluate_resolved_convertible_book(
    positions: &[ResolvedConvertiblePosition<'_>],
) -> Result<ResolvedConvertibleBookValuation, ConvertibleBookError> {
    price_book(positions, net_opposing_faces(positions).as_deref())
}

fn price_book(
    positions: &[ResolvedConvertiblePosition<'_>],
    net: Option<&[f64]>,
) -> Result<ResolvedConvertibleBookValuation, ConvertibleBookError> {
    let first = positions.first().ok_or(ConvertibleBookError::EmptyBook)?;
    let currency = first.contract.spec.spec.currency.clone();
    let valuation_date = first.contract.valuation_date;
    let mut reports = Vec::with_capacity(positions.len());
    let mut totals = [0.; 6];
    let mut peaks = [0_f64; 6];
    let mut raw = [0.; 6];
    let aggregate_amounts = |index: usize, row: &ResolvedConvertiblePositionValuation| {
        if let Some(net) = net
            && net[index] != row.signed_face_notional
        {
            cash_values(
                &row.report,
                positions[index].market.spot,
                row.face_per_unit,
                net[index],
            )
        } else {
            row.book_amounts()
        }
    };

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
        let request = position.greeks_request();
        let report = ccb::try_price_cb(position.contract, position.market, &request)
            .map_err(|source| ConvertibleBookError::Pricing { index, source })?;
        let spot = position.market.spot;
        let [
            cash_pv,
            cash_delta,
            gamma_pnl_1pct,
            vega_1vol_point,
            parallel_rate_01,
            parallel_hazard_01,
        ] = cash_values(&report, spot, face, position.signed_face_notional);
        if !spot.is_finite() || !cash_pv.is_finite() {
            return Err(ConvertibleBookError::Numerical(
                "position cash scaling overflow",
            ));
        }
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
        let row = ResolvedConvertiblePositionValuation {
            report,
            face_per_unit: face,
            signed_face_notional: position.signed_face_notional,
            cash_pv,
            cash_delta,
            gamma_pnl_1pct,
            vega_1vol_point,
            parallel_rate_01,
            parallel_hazard_01,
        };
        // Validate the actual caller-order subtotals before consolidation.
        // An artificial group can be larger than any original subtotal.
        let amounts = aggregate_amounts(index, &row);
        for (i, cash) in row.book_amounts().into_iter().enumerate() {
            raw[i] += cash;
            if !raw[i].is_finite() {
                return Err(ConvertibleBookError::Numerical(
                    "aggregate component overflow",
                ));
            }
            totals[i] = if net.is_some() {
                totals[i] + amounts[i]
            } else {
                raw[i]
            };
            peaks[i] = peaks[i].max(amounts[i].abs());
        }
        reports.push(row);
    }

    for (i, value) in totals.iter_mut().enumerate() {
        if !value.is_finite() {
            *value = exact_cash_sum(reports.iter().map(|r| r.book_amounts()[i]));
        } else if peaks[i] > 0. && value.abs() <= 1e-8 * peaks[i] {
            *value = exact_cash_sum(
                reports
                    .iter()
                    .enumerate()
                    .map(|(index, r)| aggregate_amounts(index, r)[i]),
            );
        }
    }
    let (signed_face_notional, gross_face_notional) =
        face_totals(positions.iter().map(|p| p.signed_face_notional));
    if !signed_face_notional.is_finite()
        || !gross_face_notional.is_finite()
        || totals.iter().any(|v| !v.is_finite())
    {
        return Err(ConvertibleBookError::Numerical(
            "aggregate component overflow",
        ));
    }
    let [
        total_cash_pv,
        total_cash_delta,
        total_gamma_pnl_1pct,
        total_vega_1vol_point,
        total_parallel_rate_01,
        total_parallel_hazard_01,
    ] = totals;

    Ok(ResolvedConvertibleBookValuation {
        currency,
        valuation_date,
        signed_face_notional,
        net_face_notional: signed_face_notional,
        gross_face_notional,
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

/// One side-by-side frontier analysis per position; never an additive price overlay.
#[derive(Clone, Copy, Debug)]
pub enum ConvertiblePositionFrontierSpec<'a> {
    DilutionSmallBalance(&'a ccb::DilutionSmallBalanceConfig),
    DailyPriceLimits(&'a ccb::PriceLimitCbConfig),
    BpsResetTrap(&'a ccb::BpsResetTrapConfig),
    GovernanceGame(&'a ccb::CbGovernanceGameConfig),
    ExchangeablePledge(&'a ccb::EbPledgeLockupConfig),
    RedemptionNoticeWindow(&'a ccb::RedemptionNoticeWindowConfig),
    EndogenousBpsReset(&'a ccb::EndogenousBpsResetConfig),
}

#[derive(Clone, Copy, Debug)]
pub struct ConvertiblePanelCalibrationSpec<'a> {
    pub rows: &'a [ccb::CbPanelObservationRow<'a>],
    pub config: &'a ccb::CbPanelCalibrationConfig,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleFrontierReport {
    ExchangeablePledge(ccb::EbPledgeLockupReport),
    RedemptionNoticeWindow(ccb::RedemptionNoticeWindowReport),
    EndogenousBpsReset(ccb::EndogenousBpsResetReport),
    DilutionSmallBalance {
        config: ccb::DilutionSmallBalanceConfig,
        result: ccb::DilutionSmallBalanceResult,
    },
    DailyPriceLimits {
        config: ccb::PriceLimitCbConfig,
        result: ccb::PriceLimitCbResult,
    },
    BpsResetTrap {
        config: ccb::BpsResetTrapConfig,
        result: ccb::BpsResetTrapResult,
    },
    GovernanceGame {
        config: ccb::CbGovernanceGameConfig,
        result: ccb::CbGovernanceGameReport,
        reference: Result<ccb::JointClauseReferenceResult, ccb::CbPricingError>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleFrontierStateMode {
    ExactTriggerState,
    ExchangeableCountClosure,
    ExactGovernanceState,
    ExactPledgeState,
    ExactNoticeState,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleFrontierComparison {
    pub baseline: &'static str,
    pub feature_unit_cash: f64,
    pub baseline_unit_cash: f64,
    pub canonical_unit_cash: f64,
    pub signed_cash_basis: f64,
    /// Baseline minus canonical: model/credit basis, not the feature's effect.
    pub baseline_vs_canonical_cash_basis: f64,
}

impl ConvertibleFrontierComparison {
    pub fn feature_price(&self) -> f64 {
        self.feature_unit_cash
    }

    pub fn matched_baseline_price(&self) -> f64 {
        self.baseline_unit_cash
    }

    pub fn feature_uplift_per_unit(&self) -> f64 {
        self.feature_unit_cash - self.baseline_unit_cash
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePositionFrontierValuation {
    pub engine: &'static str,
    pub state_mode: ConvertibleFrontierStateMode,
    /// Unsupported contracts/configurations remain explicitly unavailable.
    pub report: Result<ConvertibleFrontierReport, ccb::CbPricingError>,
    pub comparison: Option<ConvertibleFrontierComparison>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePanelCalibrationValuation {
    pub report: ccb::CbPanelCalibrationReport,
    /// Row identity and native quote units retain the caller's panel order.
    pub row_ids: Vec<ccb::InstrumentId>,
    pub quote_conventions: Vec<ccb::QuoteConvention>,
    /// Cash derivative per native quote unit. Two-sided risk requires an
    /// interior calibration and interior shifts for all live net positions.
    pub native_quote_cash_sensitivities: Option<Vec<f64>>,
    pub quote_risk_status: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleBookFrontierValuation {
    /// Canonical prices and same-model bump risks, repriced after any panel fit.
    pub book: ResolvedConvertibleBookValuation,
    pub frontier: Vec<Option<ConvertiblePositionFrontierValuation>>,
    pub calibration: Option<ConvertiblePanelCalibrationValuation>,
}

fn frontier_state_mode(contract: &ccb::ResolvedConvertibleBond) -> ConvertibleFrontierStateMode {
    let spec = &contract.spec.spec;
    let count_closure = spec
        .issuer_calls
        .iter()
        .filter_map(|c| c.trigger)
        .chain(spec.holder_puts.iter().filter_map(|p| p.trigger))
        .chain(spec.resets.iter().filter_map(|r| r.trigger))
        .any(|r| r.window_days > 6 && r.required_days != r.window_days);
    if count_closure {
        ConvertibleFrontierStateMode::ExchangeableCountClosure
    } else {
        ConvertibleFrontierStateMode::ExactTriggerState
    }
}

fn evaluate_frontier(
    position: &ResolvedConvertiblePosition<'_>,
    canonical_unit_cash: f64,
    spec: ConvertiblePositionFrontierSpec<'_>,
) -> Result<ConvertiblePositionFrontierValuation, ConvertibleBookError> {
    use ConvertibleFrontierReport as R;
    use ConvertiblePositionFrontierSpec as S;
    let contract = position.contract;
    let market = position.market;
    let mut state_mode = frontier_state_mode(contract);
    let (engine, report) = match spec {
        S::ExchangeablePledge(config) => {
            state_mode = ConvertibleFrontierStateMode::ExactPledgeState;
            (
                "ExchangeablePledge",
                ccb::price_eb_with_pledge_and_lockup(contract, market, config)
                    .map(R::ExchangeablePledge),
            )
        }
        S::RedemptionNoticeWindow(config) => {
            state_mode = ConvertibleFrontierStateMode::ExactNoticeState;
            (
                "RedemptionNoticeWindow",
                ccb::evaluate_cb_redemption_notice_window(contract, market, config)
                    .map(R::RedemptionNoticeWindow),
            )
        }
        S::EndogenousBpsReset(config) => {
            state_mode = ConvertibleFrontierStateMode::ExactGovernanceState;
            (
                "EndogenousBpsReset",
                ccb::evaluate_endogenous_bps_reset_equilibrium(contract, market, config)
                    .map(R::EndogenousBpsReset),
            )
        }
        S::DilutionSmallBalance(config) => (
            "DilutionSmallBalance",
            ccb::price_cb_with_dilution_and_small_balance_call(contract, market, config).map(
                |result| R::DilutionSmallBalance {
                    config: config.clone(),
                    result,
                },
            ),
        ),
        S::DailyPriceLimits(config) => (
            "DailyPriceLimits",
            ccb::price_cb_with_daily_price_limits(contract, market, config).map(|result| {
                R::DailyPriceLimits {
                    config: config.clone(),
                    result,
                }
            }),
        ),
        S::BpsResetTrap(config) => (
            "BpsResetTrap",
            ccb::evaluate_cb_bps_reset_trap(contract, market, config).map(|result| {
                R::BpsResetTrap {
                    config: config.clone(),
                    result,
                }
            }),
        ),
        S::GovernanceGame(config) => {
            state_mode = ConvertibleFrontierStateMode::ExactGovernanceState;
            let result = ccb::solve_cb_governance_game(contract, market, config);
            (
                "GovernanceGame",
                result.map(|result| R::GovernanceGame {
                    config: config.clone(),
                    result,
                    reference: ccb::price_joint_clause_reference(
                        contract,
                        market,
                        &config.reference,
                    ),
                }),
            )
        }
    };
    let prices = match &report {
        Ok(R::ExchangeablePledge(result)) => Some((
            "unsecured EB; matched pledge/default tree",
            result.pledge_protected_price,
            result.unsecured_eb_price,
        )),
        Ok(R::RedemptionNoticeWindow(result)) => Some((
            "immediate delivery, no supply impact; matched notice tree",
            result.irrevocable_notice_price,
            result.irrevocable_notice_price - result.t1_delivery_execution_value
                + result.supply_impact_haircut,
        )),
        Ok(R::EndogenousBpsReset(result)) => Some((
            "no discretionary reset; matched governance game",
            result.equilibrium_cb_price,
            result.no_reset_cb_price,
        )),
        Ok(R::DilutionSmallBalance { result, .. }) => Some((
            "undiluted, no small-balance call; matched TF grid",
            result.diluted_cb_price,
            result.undiluted_cb_price,
        )),
        Ok(R::DailyPriceLimits { result, .. }) => Some((
            "unbounded; matched TF grid",
            result.clamped_cb_price,
            result.unbounded_cb_price,
        )),
        Ok(R::BpsResetTrap { result, .. }) => Some((
            "unconstrained reset; matched TF grid",
            result.bps_constrained_price,
            result.unconstrained_reset_price,
        )),
        Ok(R::GovernanceGame {
            result,
            reference: Ok(reference),
            ..
        }) => Some((
            "contractual joint-clause reference; matched TF chain",
            result.holder_cb_value,
            reference.total_price,
        )),
        _ => None,
    };
    let comparison = prices.map(|(baseline, feature_unit_cash, baseline_unit_cash)| {
        let cash = |basis| {
            ql_math::scaled_math::mul_ratio(
                basis,
                position.signed_face_notional,
                contract.spec.spec.face_per_unit,
            )
        };
        ConvertibleFrontierComparison {
            baseline,
            feature_unit_cash,
            baseline_unit_cash,
            canonical_unit_cash,
            signed_cash_basis: cash(feature_unit_cash - baseline_unit_cash),
            baseline_vs_canonical_cash_basis: cash(baseline_unit_cash - canonical_unit_cash),
        }
    });
    if comparison.as_ref().is_some_and(|c| {
        [c.signed_cash_basis, c.baseline_vs_canonical_cash_basis]
            .iter()
            .any(|x| !x.is_finite())
    }) {
        return Err(ConvertibleBookError::Numerical(
            "frontier cash scaling overflow",
        ));
    }
    Ok(ConvertiblePositionFrontierValuation {
        engine,
        state_mode,
        report,
        comparison,
    })
}

// Use the same two parameter bounds as the CCB joint fit. Non-flat
// smiles continue to follow the engine's own parallel-shift convention.
fn shifted_levels(
    m: &ccb::ConvertibleMarketSnapshot,
    fit: &ccb::CbPanelCalibrationReport,
) -> (f64, f64) {
    let hazard = m.credit_curve.as_ref().map_or(0., |c| {
        c.hazard_rates.iter().copied().fold(f64::INFINITY, f64::min)
    });
    let vol = m.equity_surface.as_ref().map_or(0., |s| s.flat_volatility);
    (hazard + fit.oas_shift, vol + fit.volatility_shift)
}

fn native_quote_cash(
    book: &ResolvedConvertibleBookValuation,
    net: Option<&[f64]>,
    h: f64,
    v: f64,
) -> f64 {
    let hazard = book.total_parallel_hazard_01;
    let vol = book.total_vega_1vol_point;
    let risk = hazard / 1e-4 * h + vol / 0.01 * v;
    if risk.is_finite() && (h == 0. || hazard.is_normal()) && (v == 0. || vol.is_normal()) {
        return risk;
    }
    // A unit-rate exposure may overflow or a one-bp amount round away.
    // Apply the native quote derivatives before reducing to book cash.
    let terms = book
        .positions
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            let face = net.map_or(row.signed_face_notional, |faces| faces[i]);
            let units = ql_ad::ScaledJetCoeff::from_f64(face) / row.face_per_unit;
            let g = &row.report.greeks;
            [(units, [g.cs01, h]), (units, [g.vega, v])]
        })
        .collect::<Vec<_>>();
    ql_ad::sum_products(&terms)
}

/// Fit once, reprice the canonical book, then evaluate independent matched-baseline
/// comparisons. Empty frontier_specs means no overlays; otherwise it is position-aligned.
/// Every invocation fits the supplied panel anew. A live net position may
/// reach a zero hazard or volatility level but may not cross below it.
/// Closed claims and zero net lots retain individual reports on the CCB
/// floor-clipped market. They contribute no book price or quote risk.
pub fn evaluate_resolved_convertible_book_with_frontier(
    positions: &[ResolvedConvertiblePosition<'_>],
    frontier_specs: &[Option<ConvertiblePositionFrontierSpec<'_>>],
    panel: Option<ConvertiblePanelCalibrationSpec<'_>>,
) -> Result<ConvertibleBookFrontierValuation, ConvertibleBookError> {
    let first = positions.first().ok_or(ConvertibleBookError::EmptyBook)?;
    if !frontier_specs.is_empty() && frontier_specs.len() != positions.len() {
        return Err(ConvertibleBookError::InvalidFrontier(
            "frontier specs must match position order/length",
        ));
    }
    let fit = panel
        .map(|panel| {
            if panel.rows.iter().any(|r| {
                r.market.valuation_date != first.market.valuation_date
                    || r.contract.valuation_date != first.contract.valuation_date
            }) {
                return Err(ConvertibleBookError::MixedValuationDates);
            }
            if panel.rows.iter().any(|r| {
                r.market.currency != first.market.currency
                    || r.contract.spec.spec.currency != first.contract.spec.spec.currency
            }) {
                return Err(ConvertibleBookError::MixedCurrencies);
            }
            ccb::calibrate_cb_panel_joint(panel.rows, panel.config)
                .map_err(ConvertibleBookError::Calibration)
        })
        .transpose()?;
    let net = net_opposing_faces(positions);
    let mut book_at_bound = false;
    let shifted = fit
        .as_ref()
        .map(|fit| {
            positions
                .iter()
                .enumerate()
                .map(|(index, p)| {
                    // Validate before shifting, since a hazard floor could hide
                    // a bad original node even on a zero-weight row.
                    p.market
                        .validate()
                        .map_err(|e| ConvertibleBookError::Pricing {
                            index,
                            source: e.into(),
                        })?;
                    let signed = net
                        .as_ref()
                        .map_or(p.signed_face_notional, |faces| faces[index]);
                    if signed != 0. && !p.contract.closed_lifecycle() {
                        let (hazard, vol) = shifted_levels(p.market, fit);
                        if hazard < 0. || vol < 0. {
                            return Err(ConvertibleBookError::InvalidPosition {
                                index,
                                message: if hazard < 0. {
                                    "panel shift would clip this position's hazard curve"
                                } else {
                                    "panel shift would clip this position's volatility"
                                }
                                .into(),
                            });
                        }
                        book_at_bound |= hazard == 0. || vol == 0.;
                    }
                    ccb::apply_oas_shift(p.market, fit.oas_shift, ccb::OasShiftMode::CreditOnly)
                        .with_parallel_vol_shift(fit.volatility_shift)
                        .map_err(|e| ConvertibleBookError::Pricing {
                            index,
                            source: e.into(),
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let repricing_positions: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, p)| ResolvedConvertiblePosition {
            market: shifted.as_ref().map_or(p.market, |m| &m[i]),
            ..*p
        })
        .collect();
    let book = price_book(&repricing_positions, net.as_deref())?;
    let frontier = repricing_positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            frontier_specs
                .get(i)
                .copied()
                .flatten()
                .map(|s| evaluate_frontier(p, book.positions[i].report.model_price, s))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let calibration = fit.zip(panel).map(|(report, panel)| {
        let at_bound = book_at_bound
            || panel.rows.iter().any(|r| {
                let (hazard, vol) = shifted_levels(r.market, &report);
                hazard <= 0. || vol <= 0.
            });
        let quote_risk_status = if !report.converged {
            "unconverged"
        } else if report.data_jacobian_rank < 2 && panel.config.prior_weight == 0.0 {
            "rank deficient"
        } else if at_bound {
            "constrained branch; two-sided risk unavailable"
        } else {
            "stationary interior branch; native quote units"
        };
        let native_quote_cash_sensitivities = (report.converged
            && !at_bound
            && (report.data_jacobian_rank == 2 || panel.config.prior_weight > 0.0))
            .then(|| {
                report
                    .quote_sensitivities_doas_dy
                    .iter()
                    .zip(&report.quote_sensitivities_dvol_dy)
                    .map(|(&h, &v)| native_quote_cash(&book, net.as_deref(), h, v))
                    .collect::<Vec<_>>()
            });
        ConvertiblePanelCalibrationValuation {
            report,
            row_ids: panel
                .rows
                .iter()
                .map(|r| r.contract.spec.spec.id.clone())
                .collect(),
            quote_conventions: panel.rows.iter().map(|r| r.quote.convention).collect(),
            native_quote_cash_sensitivities,
            quote_risk_status,
        }
    });
    if calibration
        .as_ref()
        .and_then(|c| c.native_quote_cash_sensitivities.as_ref())
        .is_some_and(|xs| xs.iter().any(|x| !x.is_finite()))
    {
        return Err(ConvertibleBookError::Numerical(
            "calibrated quote risk overflow",
        ));
    }
    Ok(ConvertibleBookFrontierValuation {
        book,
        frontier,
        calibration,
    })
}

/// Validate one-to-one book units and delegate without re-resolving or repricing the book.
pub fn evaluate_convertible_book_netting_set_xva(
    positions: &[ResolvedConvertiblePosition<'_>],
    trades: &[crate::ConvertibleNettingSetTradeSpec<'_>],
    config: &crate::ConvertibleNettingSetXvaConfig<'_>,
) -> Result<crate::ConvertibleNettingSetXvaReport, ConvertibleBookError> {
    validate_netting_book(positions, trades)?;
    Ok(crate::evaluate_convertible_netting_set_xva(trades, config)?)
}

pub fn evaluate_convertible_book_netting_set_xva_risk(
    positions: &[ResolvedConvertiblePosition<'_>],
    trades: &[crate::ConvertibleNettingSetTradeSpec<'_>],
    config: &crate::ConvertibleNettingSetXvaConfig<'_>,
    risk: &crate::NettingXvaRiskConfig,
) -> Result<crate::ConvertibleNettingSetXvaRiskReport, ConvertibleBookError> {
    validate_netting_book(positions, trades)?;
    Ok(crate::prepare_convertible_netting_set_xva(trades, config)?
        .evaluate_risk(config.mark_mode, risk)?)
}

fn validate_netting_book(
    positions: &[ResolvedConvertiblePosition<'_>],
    trades: &[crate::ConvertibleNettingSetTradeSpec<'_>],
) -> Result<(), ConvertibleBookError> {
    if positions.is_empty() {
        return Err(ConvertibleBookError::EmptyBook);
    }
    if positions.len() != trades.len() {
        return Err(ConvertibleBookError::InvalidPosition {
            index: positions.len().min(trades.len()),
            message: "book/netting trade counts differ".into(),
        });
    }
    for (index, (p, t)) in positions.iter().zip(trades).enumerate() {
        if p.contract != t.prepared.contract()
            || p.market != t.prepared.market()
            || !p.signed_face_notional.is_finite()
            || p.signed_face_notional != t.signed_face_notional
        {
            return Err(ConvertibleBookError::InvalidPosition {
                index,
                message: "book/netting contract, market or signed face mismatch".into(),
            });
        }
    }
    Ok(())
}

/// Pre-deal proposals use the same checked cash-unit ledger as the resolved book.
/// No position, execution venue or collateral account is mutated.
pub fn evaluate_convertible_book_predeal(
    cache: &crate::PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    legs: &[(&crate::PreparedIncrementalConvertibleTrade<'_>, f64)],
    limits: &[crate::ConvertiblePreDealLimit],
) -> Result<crate::ConvertibleCombinedPreDealReport, ConvertibleBookError> {
    Ok(crate::evaluate_combined_incremental_convertible_xva(
        cache, legs, limits,
    )?)
}
