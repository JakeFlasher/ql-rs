//! Lattice and prepared three-factor surface ASCOT exposure/XVA engines.
//!
//! In the legacy lattice the equity follows GBM; issuer default terminates the CB at recovery of par
//! and the ASCOT at zero. Cashflows snap to the nearest grid date; exercise
//! windows are observed on grid dates. Notice periods, rolling triggers, resets,
//! discrete dividends and settlement lags must not be flattened into these views.

use ccb::{
    HybridCbChebyshevSurface, HybridCbConditionalState, HybridCbEventSide, HybridCbPathPoint,
    PreparedHybridCbModel,
};
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_math::{PhiloxRng, brent_solve, norm_cdf};

pub mod basel_endgame_pillar1_bnb;
pub mod capital_margin_bnb;
pub mod frtb_ctp_ima_bnb;
pub mod frtb_drc_clearing_bnb;
pub mod qccp_clearing_frtb_bnb;
pub mod sa_cva_collateral_bnb;
pub mod xcy_curve_quote;
pub use basel_endgame_pillar1_bnb::*;
#[doc(hidden)]
pub use capital_margin_bnb as capital_margin_bnb_v15;
pub use capital_margin_bnb::*;
pub use frtb_ctp_ima_bnb::*;
pub use frtb_drc_clearing_bnb::*;
#[doc(hidden)]
pub use qccp_clearing_frtb_bnb as qccp_clearing_frtb_bnb_v17;
pub use qccp_clearing_frtb_bnb::*;
#[doc(hidden)]
pub use sa_cva_collateral_bnb as sa_cva_collateral_bnb_v16;
pub use sa_cva_collateral_bnb::*;
#[doc(hidden)]
pub use xcy_curve_quote as xcy_curve_quote_v15;
pub use xcy_curve_quote::*;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AscotXvaError {
    #[error("invalid ASCOT input: {0}")]
    InvalidInput(&'static str),
    #[error("ASCOT numerical failure: {0}")]
    Numerical(&'static str),
    #[error("hybrid ASCOT: {0}")]
    Hybrid(#[from] ccb::CbPricingError),
}

/// Immediate exercise at a dirty cash price, in currency per bond.
/// Overlapping windows use the cheapest call/highest put; holder put wins a conflict.
#[derive(Debug, Clone, Copy)]
pub struct AscotExerciseWindow {
    pub start: f64,
    pub end: f64,
    pub dirty_price: f64,
    /// Calls activate above this spot; puts below it. No rolling observation rule.
    pub trigger_spot: Option<f64>,
}

/// Borrowed, already-resolved cashflows and exercise terms (times in years).
/// Coupon amounts and redemption are cash per bond, not prices per 100.
/// The redemption amount excludes coupons listed in `coupon_amounts`.
#[derive(Debug, Clone, Copy)]
pub struct ConvertibleAscotXvaSpec<'a> {
    pub face_value: f64,
    pub redemption_amount: f64,
    pub conversion_ratio: f64,
    pub maturity: f64,
    pub conversion_start: f64,
    pub conversion_end: f64,
    pub coupon_times: &'a [f64],
    pub coupon_amounts: &'a [f64],
    pub calls: &'a [AscotExerciseWindow],
    pub puts: &'a [AscotExerciseWindow],
}

/// Zero-copy market view; hazard pillars use piecewise-constant, flat-tail rates.
/// Empty hazard slices mean no issuer default. Curves share the valuation origin.
#[derive(Debug, Clone, Copy)]
pub struct AscotMarketSnapshot<'a> {
    pub spot: f64,
    pub volatility: f64,
    pub dividend_yield: f64,
    pub discount_curve: &'a DiscountCurve<f64>,
    pub issuer_hazard_times: &'a [f64],
    pub issuer_hazard_rates: &'a [f64],
    pub issuer_recovery: f64,
    /// h(S) = h_base * (spot / S)^p; positive p increases distress intensity.
    pub issuer_wwr_elasticity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AscotXvaConfig {
    /// Non-negative face notional. All report values except carry are currency amounts.
    pub notional: f64,
    /// Additional discount spread on the surviving asset-swap floor cashflows.
    pub asset_swap_spread_bps: f64,
    /// Flat recall fee in basis points of face, including recall at expiry.
    pub recall_penalty_bps: f64,
    pub repo_funding_spread_bps: f64,
    pub crmw_protection_fee_bps: f64,
    pub counterparty_base_hazard: f64,
    pub counterparty_wwr_elasticity: f64,
    pub counterparty_recovery: f64,
    pub own_base_hazard: f64,
    pub own_recovery: f64,
    /// Collateral deducted from positive MTM: max(notional / face * A - H, 0).
    pub collateral_threshold: f64,
    pub lattice_steps: usize,
}

impl Default for AscotXvaConfig {
    fn default() -> Self {
        Self {
            notional: 100.0,
            asset_swap_spread_bps: 0.0,
            recall_penalty_bps: 0.0,
            repo_funding_spread_bps: 0.0,
            crmw_protection_fee_bps: 0.0,
            counterparty_base_hazard: 0.0,
            counterparty_wwr_elasticity: 0.0,
            counterparty_recovery: 0.4,
            own_base_hazard: 0.0,
            own_recovery: 0.4,
            collateral_threshold: 0.0,
            lattice_steps: 128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AscotXvaReport {
    pub cb_dirty_value: f64,
    pub asset_swap_floor_value: f64,
    pub ascot_option_value: f64,
    pub decomposition_basis: f64,
    pub cva: f64,
    /// Zero for this prepaid long option: there is no negative close-out exposure.
    pub dva: f64,
    pub fva: f64,
    pub crmw_hedged_net_carry_bps: f64,
    pub bilateral_xva_adjusted_ascot_value: f64,
    /// Maximum undiscounted EPE, including issuer survival and exercise termination.
    pub peak_epe: f64,
}

/// ASCOT exercise strike, independent of the issuer call redemption price.
/// The modeled floor plus fee retains the legacy arithmetic convention.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum AscotStrikeConvention {
    #[default]
    ModeledFloorPlusFee,
    ParAccruedFunding {
        accrued_cash_by_step: Vec<f64>,
        recall_spread_bps: f64,
    },
    DirtyStrikeSchedule(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum AscotCounterpartyWwrModel {
    #[default]
    CoxElasticity,
    GaussianCopulaLogOu {
        latent_correlation: f64,
        mean_reversion: f64,
        log_volatility: f64,
        calibration_pairs: usize,
        evaluation_pairs: usize,
        seed: u64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct AscotXvaOptions {
    pub strike_convention: AscotStrikeConvention,
    pub counterparty_wwr_model: AscotCounterpartyWwrModel,
    pub issuer_default_stock_jump_fraction: f64,
}

impl Default for AscotXvaOptions {
    fn default() -> Self {
        Self {
            strike_convention: AscotStrikeConvention::ModeledFloorPlusFee,
            counterparty_wwr_model: AscotCounterpartyWwrModel::CoxElasticity,
            issuer_default_stock_jump_fraction: 0.0,
        }
    }
}

/// Backward-compatible descriptive name for the legacy report.
pub type ConvertibleAscotXvaReport = AscotXvaReport;

#[derive(Debug, Clone, PartialEq)]
pub struct AscotXvaEstimate {
    pub report: ConvertibleAscotXvaReport,
    pub cva_standard_error: Option<f64>,
    pub fva_standard_error: Option<f64>,
    pub combined_cost_standard_error: Option<f64>,
}

impl std::ops::Deref for AscotXvaEstimate {
    type Target = ConvertibleAscotXvaReport;

    fn deref(&self) -> &Self::Target {
        &self.report
    }
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn ordered_positive(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite() && *x > 0.0) && xs.windows(2).all(|w| w[1] > w[0])
}

fn validate(
    bond: &ConvertibleAscotXvaSpec<'_>,
    market: &AscotMarketSnapshot<'_>,
    config: &AscotXvaConfig,
) -> Result<(), AscotXvaError> {
    use AscotXvaError::InvalidInput;
    if ![
        bond.face_value,
        bond.conversion_ratio,
        bond.maturity,
        market.spot,
    ]
    .into_iter()
    .all(|x| x.is_finite() && x > 0.0)
        || ![
            bond.redemption_amount,
            market.volatility,
            config.notional,
            config.recall_penalty_bps,
            config.crmw_protection_fee_bps,
            config.counterparty_base_hazard,
            config.own_base_hazard,
            config.collateral_threshold,
        ]
        .into_iter()
        .all(nonnegative)
        || ![
            market.dividend_yield,
            market.issuer_wwr_elasticity,
            config.asset_swap_spread_bps,
            config.repo_funding_spread_bps,
            config.counterparty_wwr_elasticity,
        ]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err(InvalidInput("non-finite or out-of-domain financial inputs"));
    }
    if ![
        market.issuer_recovery,
        config.counterparty_recovery,
        config.own_recovery,
    ]
    .into_iter()
    .all(|x| (0.0..=1.0).contains(&x))
    {
        return Err(InvalidInput("recovery must be in [0, 1]"));
    }
    // The stored triangular exposure grid is quadratic in the step count.
    if !(1..=4096).contains(&config.lattice_steps) {
        return Err(InvalidInput("lattice_steps must be in 1..=4096"));
    }
    let dt = bond.maturity / config.lattice_steps as f64;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(InvalidInput(
            "maturity/lattice_steps must be finite and positive",
        ));
    }
    if !nonnegative(bond.conversion_start)
        || !bond.conversion_end.is_finite()
        || bond.conversion_end < bond.conversion_start
        || bond.conversion_end > bond.maturity
        || bond.coupon_times.len() != bond.coupon_amounts.len()
        || !ordered_positive(bond.coupon_times)
        || bond.coupon_times.last().is_some_and(|t| *t > bond.maturity)
        || !bond.coupon_amounts.iter().copied().all(nonnegative)
    {
        return Err(InvalidInput(
            "invalid conversion window or resolved cashflows",
        ));
    }
    // A non-empty conversion window must be represented by at least one
    // exercise date on the actual lattice.  Without this guard a narrow
    // window silently turns a convertible into pure cash.
    if bond.conversion_end > bond.conversion_start + 1e-12
        && ((bond.conversion_start - 1e-12) / dt).ceil()
            > ((bond.conversion_end + 1e-12) / dt).floor()
    {
        return Err(InvalidInput(
            "conversion window has no grid date; align/refine the lattice",
        ));
    }
    for window in bond.calls.iter().chain(bond.puts) {
        if !nonnegative(window.start)
            || !window.end.is_finite()
            || window.end < window.start
            || window.end > bond.maturity
            || !nonnegative(window.dirty_price)
            || window
                .trigger_spot
                .is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(InvalidInput("invalid immediate exercise window"));
        }
        if ((window.start - 1e-12) / dt).ceil() > ((window.end + 1e-12) / dt).floor() {
            return Err(InvalidInput(
                "exercise window has no grid date; align/refine the lattice",
            ));
        }
    }
    let curve = market.discount_curve;
    if curve.times.is_empty()
        || !ordered_positive(&curve.times)
        || curve.times.len() != curve.discounts.len()
        || curve.discounts.iter().any(|d| !d.is_finite() || *d <= 0.0)
        || market.issuer_hazard_times.len() != market.issuer_hazard_rates.len()
        || !ordered_positive(market.issuer_hazard_times)
        || !market.issuer_hazard_rates.iter().copied().all(nonnegative)
    {
        return Err(InvalidInput("invalid discount or issuer hazard curve"));
    }
    Ok(())
}

fn intensity(base: f64, elasticity: f64, log_ratio: f64) -> Result<f64, AscotXvaError> {
    let value = if base == 0.0 {
        0.0
    } else {
        (base.ln() + elasticity * log_ratio).exp()
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AscotXvaError::Numerical("power-law intensity overflow"))
    }
}

/// Integral of exp(-rate * t) over one interval, including a zero-rate limit.
fn annuity(rate: f64, dt: f64) -> f64 {
    if rate == 0.0 {
        dt
    } else {
        -(-rate * dt).exp_m1() / rate
    }
}

#[derive(Clone, Copy, Default)]
struct ExposureNode {
    option: f64,
    terminated: bool,
}

/// Price the long ASCOT and its bilateral first-to-default funding/credit costs.
///
/// The floor receives coupons/recovery and cash call/put settlements. Its dirty
/// MTM already includes accrual, so recall adds only the unwind fee. The ASCOT
/// holds the residual conversion upside. Ties continue rather than recalling
/// immediately. Counterparty and own survival are propagated along each path,
/// not approximated by exp(-h(current spot) * elapsed time).
///
/// Negative counterparty elasticity aligns default with equity rallies. CVA
/// ordering is scenario-dependent once marginal default rates/survival change.
pub fn evaluate_convertible_ascot_xva(
    bond: &ConvertibleAscotXvaSpec<'_>,
    market: &AscotMarketSnapshot<'_>,
    config: &AscotXvaConfig,
) -> Result<AscotXvaReport, AscotXvaError> {
    validate(bond, market, config)?;
    Ok(deterministic_with_options(bond, market, config, &AscotXvaOptions::default())?.report)
}

fn validate_options(
    bond: &ConvertibleAscotXvaSpec<'_>,
    config: &AscotXvaConfig,
    options: &AscotXvaOptions,
) -> Result<(), AscotXvaError> {
    use AscotXvaError::InvalidInput;
    if !options.issuer_default_stock_jump_fraction.is_finite()
        || !(0.0..=1.0).contains(&options.issuer_default_stock_jump_fraction)
    {
        return Err(InvalidInput(
            "issuer_default_stock_jump_fraction must be in [0, 1]",
        ));
    }
    let n = config.lattice_steps;
    match &options.strike_convention {
        AscotStrikeConvention::ModeledFloorPlusFee => {}
        AscotStrikeConvention::ParAccruedFunding {
            accrued_cash_by_step,
            recall_spread_bps,
        } => {
            if config.recall_penalty_bps != 0.0 {
                return Err(InvalidInput(
                    "recall_penalty_bps must be zero for contractual strike conventions",
                ));
            }
            if accrued_cash_by_step.len() != n + 1
                || !accrued_cash_by_step.iter().all(|x| x.is_finite())
                || !recall_spread_bps.is_finite()
            {
                return Err(InvalidInput(
                    "contractual accrual/funding schedule must have n+1 finite entries",
                ));
            }
            for (i, accrued) in accrued_cash_by_step.iter().enumerate() {
                let strike = bond.face_value
                    + *accrued
                    + bond.face_value
                        * *recall_spread_bps
                        * 1e-4
                        * (bond.maturity * (n - i) as f64 / n as f64);
                if !strike.is_finite() || strike < 0.0 {
                    return Err(InvalidInput(
                        "contractual recall strike is negative or non-finite",
                    ));
                }
            }
        }
        AscotStrikeConvention::DirtyStrikeSchedule(schedule) => {
            if config.recall_penalty_bps != 0.0 || schedule.len() != n + 1 {
                return Err(InvalidInput(
                    "dirty strike schedule must have n+1 entries and no legacy recall fee",
                ));
            }
            if schedule.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(InvalidInput("dirty strike schedule has an invalid entry"));
            }
        }
    }
    if let AscotCounterpartyWwrModel::GaussianCopulaLogOu {
        latent_correlation,
        mean_reversion,
        log_volatility,
        calibration_pairs,
        evaluation_pairs,
        ..
    } = &options.counterparty_wwr_model
    {
        if !latent_correlation.is_finite() || latent_correlation.abs() > 1.0 {
            return Err(InvalidInput(
                "latent_correlation must be finite and in [-1, 1]",
            ));
        }
        if !mean_reversion.is_finite()
            || *mean_reversion < 0.0
            || !log_volatility.is_finite()
            || *log_volatility < 0.0
        {
            return Err(InvalidInput(
                "OU parameters must be finite and non-negative",
            ));
        }
        if *calibration_pairs == 0 || *evaluation_pairs == 0 {
            return Err(InvalidInput(
                "calibration/evaluation pairs must be positive",
            ));
        }
        let calibration_paths = calibration_pairs
            .checked_mul(2)
            .ok_or(InvalidInput("stochastic WWR path count overflows"))?;
        let evaluation_paths = evaluation_pairs
            .checked_mul(2)
            .ok_or(InvalidInput("stochastic WWR path count overflows"))?;
        let work = n
            .checked_mul(calibration_paths)
            .and_then(|x| x.checked_add(n.checked_mul(evaluation_paths)?));
        if work.is_none_or(|x| x > 20_000_000) {
            return Err(InvalidInput("stochastic WWR work size is too large"));
        }
        if config.counterparty_wwr_elasticity != 0.0 {
            return Err(InvalidInput(
                "counterparty_wwr_elasticity must be zero for Gaussian OU WWR",
            ));
        }
    }
    Ok(())
}

fn contractual_strike(
    convention: &AscotStrikeConvention,
    step: usize,
    n: usize,
    maturity: f64,
    face: f64,
) -> Option<f64> {
    match convention {
        AscotStrikeConvention::ModeledFloorPlusFee => None,
        AscotStrikeConvention::ParAccruedFunding {
            accrued_cash_by_step,
            recall_spread_bps,
        } => Some(
            face + accrued_cash_by_step[step]
                + face * *recall_spread_bps * 1e-4 * (maturity * (n - step) as f64 / n as f64),
        ),
        AscotStrikeConvention::DirtyStrikeSchedule(schedule) => Some(schedule[step]),
    }
}

fn integrated_hazard(market: &AscotMarketSnapshot<'_>, left: f64, right: f64, dt: f64) -> f64 {
    let mut left = left;
    let mut hazard_dt = 0.0;
    while left < right && !market.issuer_hazard_rates.is_empty() {
        let j = market
            .issuer_hazard_times
            .partition_point(|t| *t <= left)
            .min(market.issuer_hazard_rates.len() - 1);
        let end = if j + 1 == market.issuer_hazard_rates.len() {
            right
        } else {
            right.min(market.issuer_hazard_times[j])
        };
        hazard_dt += market.issuer_hazard_rates[j] * (end - left);
        left = end;
    }
    hazard_dt / dt
}

#[derive(Clone)]
struct LatticeRows<T> {
    offsets: Vec<usize>,
    data: Vec<T>,
}
impl<T: Clone> LatticeRows<T> {
    fn new(lengths: impl IntoIterator<Item = usize>, value: T) -> Result<Self, AscotXvaError> {
        let mut offsets = vec![0usize];
        for len in lengths {
            offsets.push(offsets.last().copied().unwrap().checked_add(len).ok_or(
                AscotXvaError::InvalidInput("lattice workspace size overflow"),
            )?);
        }
        let data = vec![value; *offsets.last().unwrap()];
        Ok(Self { offsets, data })
    }
}
impl<T> std::ops::Index<usize> for LatticeRows<T> {
    type Output = [T];
    fn index(&self, i: usize) -> &[T] {
        &self.data[self.offsets[i]..self.offsets[i + 1]]
    }
}
impl<T> std::ops::IndexMut<usize> for LatticeRows<T> {
    fn index_mut(&mut self, i: usize) -> &mut [T] {
        &mut self.data[self.offsets[i]..self.offsets[i + 1]]
    }
}
#[derive(Clone)]
struct AscotLatticeState {
    report: AscotXvaReport,
    exposure: LatticeRows<ExposureNode>,
    probabilities: LatticeRows<f64>,
    hazards: Vec<f64>,
    rates: Vec<f64>,
    discounts: Vec<f64>,
    deterministic_log_spots: Vec<f64>,
    log_initial_spot: f64,
    dx: f64,
    dt: f64,
}

impl AscotLatticeState {
    fn log_spot(&self, i: usize, j: usize) -> f64 {
        lattice_log_spot(
            self.log_initial_spot,
            self.dx,
            &self.deterministic_log_spots,
            i,
            j,
        )
    }
}

fn lattice_log_spot(initial: f64, dx: f64, deterministic: &[f64], i: usize, j: usize) -> f64 {
    if dx == 0.0 {
        deterministic[i]
    } else {
        initial + (2.0 * j as f64 - i as f64) * dx
    }
}

fn branch_probability(probabilities: &LatticeRows<f64>, i: usize, j: usize) -> f64 {
    let row = &probabilities[i];
    row[if row.len() == 1 { 0 } else { j }]
}

fn deterministic_with_options(
    bond: &ConvertibleAscotXvaSpec<'_>,
    market: &AscotMarketSnapshot<'_>,
    config: &AscotXvaConfig,
    options: &AscotXvaOptions,
) -> Result<AscotLatticeState, AscotXvaError> {
    let n = config.lattice_steps;
    let dt = bond.maturity / n as f64;
    let dx = market.volatility * dt.sqrt();
    let scale = config.notional / bond.face_value;
    let penalty = bond.face_value * config.recall_penalty_bps * 1e-4;
    let spread_discount = (-config.asset_swap_spread_bps * 1e-4 * dt).exp();
    let recovery = bond.face_value * market.issuer_recovery;
    let discounts: Vec<_> = (0..=n)
        .map(|i| market.discount_curve.discount_factor(i as f64 * dt))
        .collect();
    if discounts.iter().any(|d| !d.is_finite() || *d <= 0.0)
        || !scale.is_finite()
        || !penalty.is_finite()
        || !spread_discount.is_finite()
    {
        return Err(AscotXvaError::Numerical(
            "non-finite discounting or notional scale",
        ));
    }
    let mut rates = Vec::with_capacity(n);
    let mut hazards = Vec::with_capacity(n);
    for i in 0..n {
        let rate = -(discounts[i + 1] / discounts[i]).ln() / dt;
        if !rate.is_finite() {
            return Err(AscotXvaError::Numerical("non-finite short rate"));
        }
        rates.push(rate);
        hazards.push(integrated_hazard(
            market,
            i as f64 * dt,
            (i + 1) as f64 * dt,
            dt,
        ));
    }
    let mut deterministic_log_spots = if dx == 0.0 { vec![0.0; n + 1] } else { vec![] };
    if dx == 0.0 && options.issuer_default_stock_jump_fraction == 0.0 {
        for i in 0..=n {
            deterministic_log_spots[i] =
                market.spot.ln() + (-discounts[i].ln() - market.dividend_yield * i as f64 * dt);
        }
    } else if dx == 0.0 {
        deterministic_log_spots[0] = market.spot.ln();
        for i in 0..n {
            let spot = deterministic_log_spots[i].exp();
            let h = intensity(
                hazards[i],
                market.issuer_wwr_elasticity,
                market.spot.ln() - spot.ln(),
            )?;
            let q = (-h * dt).exp();
            let denominator = q + (1.0 - q) * (1.0 - options.issuer_default_stock_jump_fraction);
            let growth = ((rates[i] - market.dividend_yield) * dt).exp() / denominator;
            let next = spot * growth;
            if !next.is_finite() || next <= 0.0 {
                return Err(AscotXvaError::Numerical(
                    "non-finite deterministic spot trajectory",
                ));
            }
            deterministic_log_spots[i + 1] = next.ln();
        }
    }
    let log_initial_spot = market.spot.ln();
    let log_spot = |i, j| lattice_log_spot(log_initial_spot, dx, &deterministic_log_spots, i, j);
    let mut coupons = vec![0.0; n + 1];
    for (&time, &amount) in bond.coupon_times.iter().zip(bond.coupon_amounts) {
        coupons[((time / dt).round() as usize).clamp(1, n)] += amount;
    }
    let mut values = vec![0.0; n + 1];
    let mut floors = vec![0.0; n + 1];
    let mut options_value = vec![0.0; n + 1];
    let mut exposure = LatticeRows::new((0..=n).map(|i| i + 1), ExposureNode::default())?;
    let eta = options.issuer_default_stock_jump_fraction;
    let mut probabilities = LatticeRows::new(
        (0..n).map(|i| if eta == 0.0 || dx == 0.0 { 1 } else { i + 1 }),
        0.0,
    )?;
    for (i, &rate) in rates.iter().enumerate() {
        let p = if dx == 0.0 {
            0.5
        } else {
            (((rate - market.dividend_yield) * dt).exp() - (-dx).exp()) / (dx.exp() - (-dx).exp())
        };
        if eta == 0.0 && !(0.0..=1.0).contains(&p) {
            return Err(AscotXvaError::Numerical(
                "CRR arbitrage; increase lattice_steps",
            ));
        }
        probabilities[i].fill(p);
    }
    for i in (0..=n).rev() {
        let time = i as f64 * dt;
        let strike = contractual_strike(
            &options.strike_convention,
            i,
            n,
            bond.maturity,
            bond.face_value,
        );
        let conversion_available =
            time + 1e-12 >= bond.conversion_start && time <= bond.conversion_end + 1e-12;
        for j in 0..=i {
            let stock = log_spot(i, j).exp();
            let conversion = if conversion_available {
                bond.conversion_ratio * stock
            } else {
                0.0
            };
            let (mut value, mut floor, continuation) = if i == n {
                let cash = bond.redemption_amount + coupons[i];
                (cash.max(conversion), cash, 0.0)
            } else {
                let h = intensity(
                    hazards[i],
                    market.issuer_wwr_elasticity,
                    market.spot.ln() - log_spot(i, j),
                )?;
                let q = (-h * dt).exp();
                let p = if eta == 0.0 || dx == 0.0 {
                    probabilities[i][0]
                } else {
                    let denominator = q + (1.0 - q) * (1.0 - eta);
                    let growth = ((rates[i] - market.dividend_yield) * dt).exp() / denominator;
                    let p = (growth - (-dx).exp()) / (dx.exp() - (-dx).exp());
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        return Err(AscotXvaError::Numerical(
                            "CRR arbitrage under issuer default jump; increase lattice_steps",
                        ));
                    }
                    probabilities[i][j] = p;
                    p
                };
                let expected = |xs: &[f64]| (1.0 - p) * xs[j] + p * xs[j + 1];
                let default_cash = -(-h * dt).exp_m1() * recovery;
                let discount = discounts[i + 1] / discounts[i];
                (
                    discount * (q * expected(&values) + default_cash) + coupons[i],
                    discount * (q * spread_discount * expected(&floors) + default_cash)
                        + coupons[i],
                    discount * q * expected(&options_value),
                )
            };
            let call_price = bond
                .calls
                .iter()
                .filter(|call| {
                    time + 1e-12 >= call.start
                        && time <= call.end + 1e-12
                        && call.trigger_spot.is_none_or(|trigger| stock >= trigger)
                })
                .map(|call| call.dirty_price)
                .reduce(f64::min);
            let mut forced = i == n;
            if let Some(call_price) = call_price {
                let ceiling = call_price.max(conversion);
                if value > ceiling {
                    value = ceiling;
                    floor = call_price;
                    forced = true;
                }
            }
            for put in bond.puts {
                if time + 1e-12 >= put.start
                    && time <= put.end + 1e-12
                    && put.trigger_spot.is_none_or(|trigger| stock <= trigger)
                    && put.dirty_price > value.max(conversion)
                {
                    value = put.dirty_price;
                    floor = put.dirty_price;
                    forced = true;
                }
            }
            // Modeled-floor legacy reports retain their historical approximation.
            if options.strike_convention != AscotStrikeConvention::ModeledFloorPlusFee {
                forced |= conversion > value + 64.0 * f64::EPSILON * value.abs().max(1.0);
            }
            value = value.max(conversion);
            let intrinsic = match strike {
                Some(strike) => (value - strike).max(0.0),
                None => (value - floor - penalty).max(0.0),
            };
            let option = if forced {
                intrinsic
            } else {
                continuation.max(intrinsic)
            };
            let exercise = intrinsic > continuation + 32.0 * f64::EPSILON * value.abs().max(1.0);
            if stock <= 0.0 || [stock, value, floor, option].iter().any(|x| !x.is_finite()) {
                return Err(AscotXvaError::Numerical("non-finite lattice value"));
            }
            values[j] = value;
            floors[j] = floor;
            options_value[j] = option;
            exposure[i][j] = ExposureNode {
                option,
                terminated: forced || exercise,
            };
        }
    }
    let (mut alive, mut joint_alive) = (vec![0.0; n + 2], vec![0.0; n + 2]);
    alive[0] = 1.0;
    joint_alive[0] = 1.0;
    let (mut next, mut joint_next) = (vec![0.0; n + 2], vec![0.0; n + 2]);
    let (mut cva, mut fva, mut peak_epe): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for i in 0..=n {
        next[..i + 2].fill(0.0);
        joint_next[..i + 2].fill(0.0);
        let mut epe = 0.0;
        for j in 0..=i {
            let node = exposure[i][j];
            let unsecured = (scale * node.option - config.collateral_threshold).max(0.0);
            if !unsecured.is_finite() {
                return Err(AscotXvaError::Numerical("scaled exposure overflow"));
            }
            epe += alive[j] * unsecured;
            if i == n || node.terminated {
                continue;
            }
            let log_ratio = market.spot.ln() - log_spot(i, j);
            let issuer = intensity(hazards[i], market.issuer_wwr_elasticity, log_ratio)?;
            let counterparty = intensity(
                config.counterparty_base_hazard,
                config.counterparty_wwr_elasticity,
                log_ratio,
            )?;
            let total = issuer + counterparty + config.own_base_hazard;
            if !total.is_finite() || !(rates[i] + total).is_finite() {
                return Err(AscotXvaError::Numerical("combined intensity overflow"));
            }
            let weighted_exposure =
                discounts[i] * joint_alive[j] * unsecured * annuity(rates[i] + total, dt);
            cva += weighted_exposure * counterparty * (1.0 - config.counterparty_recovery);
            fva += weighted_exposure * config.repo_funding_spread_bps * 1e-4;
            let surviving = alive[j] * (-issuer * dt).exp();
            let joint_surviving = joint_alive[j] * (-total * dt).exp();
            if i < n {
                let p = branch_probability(&probabilities, i, j);
                for (offset, probability) in [(0, 1.0 - p), (1, p)] {
                    next[j + offset] += surviving * probability;
                    joint_next[j + offset] += joint_surviving * probability;
                }
            }
        }
        peak_epe = peak_epe.max(epe);
        std::mem::swap(&mut alive, &mut next);
        std::mem::swap(&mut joint_alive, &mut joint_next);
    }
    let cb_dirty_value = scale * values[0];
    let asset_swap_floor_value = scale * floors[0];
    let ascot_option_value = scale * options_value[0];
    let basis = cb_dirty_value - (asset_swap_floor_value + ascot_option_value);
    let decomposition_basis = if basis.abs() <= 64.0 * f64::EPSILON * cb_dirty_value.abs().max(1.0)
    {
        0.0
    } else {
        basis
    };
    let crmw_hedged_net_carry_bps = config.asset_swap_spread_bps
        - config.repo_funding_spread_bps
        - config.crmw_protection_fee_bps;
    let bilateral_xva_adjusted_ascot_value = ascot_option_value - cva - fva;
    if [
        cb_dirty_value,
        asset_swap_floor_value,
        ascot_option_value,
        decomposition_basis,
        cva,
        fva,
        peak_epe,
        crmw_hedged_net_carry_bps,
        bilateral_xva_adjusted_ascot_value,
    ]
    .iter()
    .any(|x| !x.is_finite())
    {
        return Err(AscotXvaError::Numerical(
            "report or scaled exposure overflow",
        ));
    }
    Ok(AscotLatticeState {
        report: AscotXvaReport {
            cb_dirty_value,
            asset_swap_floor_value,
            ascot_option_value,
            decomposition_basis,
            cva,
            dva: 0.0,
            fva,
            crmw_hedged_net_carry_bps,
            bilateral_xva_adjusted_ascot_value,
            peak_epe,
        },
        exposure,
        probabilities,
        hazards,
        rates,
        discounts,
        deterministic_log_spots,
        log_initial_spot,
        dx,
        dt,
    })
}

fn ou_variance(mean_reversion: f64, dt: f64) -> f64 {
    if mean_reversion == 0.0 {
        dt
    } else {
        -(-2.0 * mean_reversion * dt).exp_m1() / (2.0 * mean_reversion)
    }
}

fn calibration_shifts(
    config: &AscotXvaConfig,
    n: usize,
    dt: f64,
    mean_reversion: f64,
    log_volatility: f64,
    calibration_pairs: usize,
    seed: u64,
) -> Result<Vec<f64>, AscotXvaError> {
    let target_hazard = config.counterparty_base_hazard;
    if target_hazard == 0.0 || log_volatility == 0.0 {
        return Ok(vec![target_hazard; n]);
    }
    let rng = PhiloxRng::new(seed);
    let path_count = calibration_pairs
        .checked_mul(2)
        .ok_or(AscotXvaError::InvalidInput(
            "stochastic WWR path count overflows",
        ))?;
    let mut y = vec![0.0; path_count];
    let mut cumulative = vec![1.0; path_count];
    let mut shifts = Vec::with_capacity(n);
    let mut y_step = vec![0.0; path_count];
    let decay = (-mean_reversion * dt).exp();
    let shock_scale = log_volatility * ou_variance(mean_reversion, dt).sqrt();
    for step in 0..n {
        for pair in 0..calibration_pairs {
            let z = rng.normal4(pair as u64, step as u32)[0];
            y_step[2 * pair] = decay * y[2 * pair] + shock_scale * z;
            y_step[2 * pair + 1] = decay * y[2 * pair + 1] - shock_scale * z;
        }
        let target = (-target_hazard * (step + 1) as f64 * dt).exp();
        let f = |a: f64| {
            let mean = cumulative
                .iter()
                .zip(&y)
                .map(|(c, y_i)| c * (-a * y_i.exp() * dt).exp())
                .sum::<f64>()
                / cumulative.len() as f64;
            mean - target
        };
        let upper = (target_hazard * 8.0 + 8.0 / dt).max(1.0);
        let a = brent_solve(f, 0.0, upper, 1e-12, 100)
            .map_err(|_| AscotXvaError::Numerical("counterparty hazard calibration failed"))?;
        if !a.is_finite() || a < 0.0 {
            return Err(AscotXvaError::Numerical(
                "counterparty hazard calibration non-finite",
            ));
        }
        shifts.push(a);
        for path in 0..y.len() {
            cumulative[path] *= (-a * y[path].exp() * dt).exp();
        }
        std::mem::swap(&mut y, &mut y_step);
    }
    Ok(shifts)
}

#[derive(Clone, Copy, Default)]
struct PairMoments {
    count: usize,
    mean: f64,
    m2: f64,
}

impl PairMoments {
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn mean_se(self) -> (f64, f64) {
        let se = if self.count <= 1 {
            0.0
        } else {
            (self.m2.max(0.0) / (self.count - 1) as f64 / self.count as f64).sqrt()
        };
        (self.mean, se)
    }
}

fn gaussian_xva_overlay(
    state: &AscotLatticeState,
    bond: &ConvertibleAscotXvaSpec<'_>,
    market: &AscotMarketSnapshot<'_>,
    config: &AscotXvaConfig,
    context: GaussianOverlayRun,
) -> Result<(f64, f64, f64, f64, f64, f64), AscotXvaError> {
    let GaussianOverlayRun {
        latent_correlation,
        mean_reversion,
        log_volatility,
        calibration_pairs,
        evaluation_pairs,
        seed,
    } = context;
    let shifts = calibration_shifts(
        config,
        config.lattice_steps,
        state.dt,
        mean_reversion,
        log_volatility,
        calibration_pairs,
        seed,
    )?;
    if log_volatility == 0.0 || config.counterparty_base_hazard == 0.0 {
        return Ok((state.report.cva, state.report.fva, 0.0, 0.0, 0.0, 0.0));
    }
    let rng = PhiloxRng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let independent_scale = (1.0 - latent_correlation * latent_correlation).sqrt();
    let mut cva_samples = PairMoments::default();
    let mut fva_samples = PairMoments::default();
    let mut combined_samples = PairMoments::default();
    let decay = (-mean_reversion * state.dt).exp();
    let shock_scale = log_volatility * ou_variance(mean_reversion, state.dt).sqrt();
    for pair in 0..evaluation_pairs {
        let mut outcomes = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)];
        for (antithetic, outcome) in outcomes.iter_mut().enumerate() {
            let path = pair as u64;
            let sign = if antithetic == 0 { 1.0 } else { -1.0 };
            let mut y: f64 = 0.0;
            let mut issuer_survival = 1.0;
            let mut counterparty_survival = 1.0;
            let mut own_survival = 1.0;
            let mut j = 0usize;
            let mut cva = 0.0;
            let mut fva = 0.0;
            for (i, shift) in shifts.iter().enumerate().take(config.lattice_steps) {
                let node = state.exposure[i][j];
                if node.terminated {
                    break;
                }
                let normal = rng.normal4(path, i as u32);
                let z_h = sign * normal[0];
                let z_ind = sign * normal[1];
                let log_ratio = market.spot.ln() - state.log_spot(i, j);
                let issuer = intensity(state.hazards[i], market.issuer_wwr_elasticity, log_ratio)?;
                let cp = shift * y.exp();
                let total = issuer + cp + config.own_base_hazard;
                let unsecured = (config.notional / bond.face_value * node.option
                    - config.collateral_threshold)
                    .max(0.0);
                let weighted = state.discounts[i]
                    * issuer_survival
                    * counterparty_survival
                    * own_survival
                    * unsecured
                    * annuity(state.rates[i] + total, state.dt);
                cva += weighted * cp * (1.0 - config.counterparty_recovery);
                fva += weighted * config.repo_funding_spread_bps * 1e-4;
                issuer_survival *= (-issuer * state.dt).exp();
                counterparty_survival *= (-cp * state.dt).exp();
                own_survival *= (-config.own_base_hazard * state.dt).exp();
                let p = branch_probability(&state.probabilities, i, j);
                let z_s = latent_correlation * z_h + independent_scale * z_ind;
                if norm_cdf(z_s) > 1.0 - p {
                    j += 1;
                }
                y = decay * y + shock_scale * z_h;
            }
            *outcome = (cva, fva, cva + fva);
        }
        cva_samples.push(0.5 * (outcomes[0].0 + outcomes[1].0));
        fva_samples.push(0.5 * (outcomes[0].1 + outcomes[1].1));
        combined_samples.push(0.5 * (outcomes[0].2 + outcomes[1].2));
    }
    let (cva, cva_se) = cva_samples.mean_se();
    let (fva, fva_se) = fva_samples.mean_se();
    let (combined, combined_se) = combined_samples.mean_se();
    if [cva, fva, combined, cva_se, fva_se, combined_se]
        .iter()
        .any(|x| !x.is_finite())
    {
        return Err(AscotXvaError::Numerical(
            "stochastic WWR estimate is non-finite",
        ));
    }
    Ok((cva, fva, combined, cva_se, fva_se, combined_se))
}

/// Evaluate ASCOT XVA with selectable contractual strike, issuer default
/// stock jump, and optional counterparty Gaussian-copula/log-OU WWR.
pub fn evaluate_convertible_ascot_xva_with_options(
    bond: &ConvertibleAscotXvaSpec<'_>,
    market: &AscotMarketSnapshot<'_>,
    config: &AscotXvaConfig,
    options: &AscotXvaOptions,
) -> Result<AscotXvaEstimate, AscotXvaError> {
    validate(bond, market, config)?;
    validate_options(bond, config, options)?;
    let mut state = deterministic_with_options(bond, market, config, options)?;
    let mut cva_se = None;
    let mut fva_se = None;
    let mut combined_se = None;
    if let AscotCounterpartyWwrModel::GaussianCopulaLogOu {
        latent_correlation,
        mean_reversion,
        log_volatility,
        calibration_pairs,
        evaluation_pairs,
        seed,
    } = &options.counterparty_wwr_model
    {
        let (cva, fva, _combined, cva_err, fva_err, combined_err) = gaussian_xva_overlay(
            &state,
            bond,
            market,
            config,
            GaussianOverlayRun {
                latent_correlation: *latent_correlation,
                mean_reversion: *mean_reversion,
                log_volatility: *log_volatility,
                calibration_pairs: *calibration_pairs,
                evaluation_pairs: *evaluation_pairs,
                seed: *seed,
            },
        )?;
        state.report.cva = cva;
        state.report.fva = fva;
        state.report.bilateral_xva_adjusted_ascot_value =
            state.report.ascot_option_value - cva - fva;
        if *evaluation_pairs >= 2 {
            cva_se = Some(cva_err);
            fva_se = Some(fva_err);
            combined_se = Some(combined_err);
        }
    }
    Ok(AscotXvaEstimate {
        report: state.report,
        cva_standard_error: cva_se,
        fva_standard_error: fva_se,
        combined_cost_standard_error: combined_se,
    })
}

/// Strict by default. Clamping is an explicit approximation, counted per query;
/// it never invokes a pricing engine or extrapolates a tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HybridAscotDomainPolicy {
    #[default]
    Reject,
    Clamp,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HybridSurfaceAscotXvaConfig {
    /// `lattice_steps` is unused. The floor uses the surface's cash/recovery
    /// convention; nonzero asset-swap spreads are not supported.
    pub xva: AscotXvaConfig,
    /// Schedules are indexed by surface horizon, including zero and maturity.
    pub strike_convention: AscotStrikeConvention,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub seed: u64,
    pub domain_policy: HybridAscotDomainPolicy,
}

impl Default for HybridSurfaceAscotXvaConfig {
    fn default() -> Self {
        Self {
            xva: AscotXvaConfig::default(),
            strike_convention: AscotStrikeConvention::default(),
            training_paths: 1024,
            evaluation_paths: 1024,
            seed: 0x4153_434f_5435,
            domain_policy: HybridAscotDomainPolicy::Reject,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleHybridSurfaceAscotXvaReport {
    pub horizon_times: Vec<f64>,
    /// Post-settlement exposure, with issuer default represented by absorbing
    /// zero mass. Counterparty/own survival is reserved for the XVA integrals.
    pub expected_exposure_profile: Vec<f64>,
    /// A prepaid long ASCOT has no negative close-out exposure.
    pub expected_negative_exposure_profile: Vec<f64>,
    pub pfe_95_profile: Vec<f64>,
    pub ascot_option_value: f64,
    pub peak_epe: f64,
    /// Left-horizon exposures, integrating issuer survival within each interval.
    pub time_weighted_epe: f64,
    pub cva: f64,
    pub dva: f64,
    pub fva: f64,
    /// Combined V/F queries across training and independent evaluation paths.
    pub surface_queries: usize,
    pub out_of_domain_count: usize,
}

/// Default one-face-unit prepaid long ASCOT. Use the configured entry point for
/// contractual recall schedules, counterparty credit, funding and path counts.
pub fn evaluate_convertible_ascot_xva_with_hybrid_surface(
    spec: &ConvertibleAscotXvaSpec<'_>,
    prepared: &PreparedHybridCbModel,
    surface: &HybridCbChebyshevSurface,
) -> Result<ConvertibleHybridSurfaceAscotXvaReport, AscotXvaError> {
    evaluate_convertible_ascot_xva_with_hybrid_surface_config(
        spec,
        prepared,
        surface,
        &HybridSurfaceAscotXvaConfig {
            xva: AscotXvaConfig {
                notional: spec.face_value,
                ..Default::default()
            },
            ..Default::default()
        },
    )
}

fn surface_strike(
    spec: &ConvertibleAscotXvaSpec<'_>,
    config: &HybridSurfaceAscotXvaConfig,
    index: usize,
    time: f64,
    floor: f64,
) -> f64 {
    match &config.strike_convention {
        AscotStrikeConvention::ModeledFloorPlusFee => {
            floor + spec.face_value * config.xva.recall_penalty_bps * 1e-4
        }
        AscotStrikeConvention::DirtyStrikeSchedule(values) => values[index],
        AscotStrikeConvention::ParAccruedFunding {
            accrued_cash_by_step,
            recall_spread_bps,
        } => {
            spec.face_value
                + accrued_cash_by_step[index]
                + spec.face_value * recall_spread_bps * 1e-4 * (spec.maturity - time)
        }
    }
}

fn validate_surface_ascot(
    spec: &ConvertibleAscotXvaSpec<'_>,
    prepared: &PreparedHybridCbModel,
    surface: &HybridCbChebyshevSurface,
    config: &HybridSurfaceAscotXvaConfig,
) -> Result<Vec<usize>, AscotXvaError> {
    use AscotXvaError::InvalidInput;
    surface
        .validate_prepared_model(prepared)
        .map_err(|_| InvalidInput("surface financial provenance mismatch"))?;
    if config.strike_convention == AscotStrikeConvention::ModeledFloorPlusFee
        && (!spec.calls.is_empty() || !spec.puts.is_empty())
    {
        return Err(InvalidInput(
            "straight surface floor cannot model call/put overlays",
        ));
    }
    let xva = &config.xva;
    let slices = surface.slices();
    if slices.len() < 2
        || slices[0].value.horizon_time() != 0.0
        || slices.last().unwrap().value.horizon_time() != spec.maturity
        || prepared.times().last().copied() != Some(spec.maturity)
        || !spec.maturity.is_finite()
        || spec.maturity <= 0.0
    {
        return Err(InvalidInput(
            "surface must include zero and the prepared maturity",
        ));
    }
    if config.training_paths < 32
        || config.evaluation_paths < 2
        || config.training_paths % 2 != 0
        || config.evaluation_paths % 2 != 0
        || config
            .training_paths
            .checked_add(config.evaluation_paths)
            .and_then(|n| n.checked_mul(slices.len()))
            .is_none_or(|n| n > 2_000_000)
    {
        return Err(InvalidInput(
            "invalid hybrid path counts or path/horizon storage bound",
        ));
    }
    if ![spec.face_value, spec.conversion_ratio]
        .into_iter()
        .all(|x| x.is_finite() && x > 0.0)
        || ![
            spec.redemption_amount,
            spec.conversion_start,
            spec.conversion_end,
            xva.notional,
            xva.recall_penalty_bps,
            xva.counterparty_base_hazard,
            xva.own_base_hazard,
            xva.collateral_threshold,
        ]
        .into_iter()
        .all(nonnegative)
        || ![xva.repo_funding_spread_bps, xva.counterparty_wwr_elasticity]
            .into_iter()
            .all(f64::is_finite)
        || ![xva.counterparty_recovery, xva.own_recovery]
            .into_iter()
            .all(|x| (0.0..=1.0).contains(&x))
        || xva.asset_swap_spread_bps != 0.0
        || xva.crmw_protection_fee_bps != 0.0
        || spec.conversion_end < spec.conversion_start
        || spec.conversion_end > spec.maturity
        || spec.coupon_times.len() != spec.coupon_amounts.len()
        || !ordered_positive(spec.coupon_times)
        || spec.coupon_times.last().is_some_and(|t| *t > spec.maturity)
        || !spec.coupon_amounts.iter().copied().all(nonnegative)
    {
        return Err(InvalidInput(
            "invalid hybrid ASCOT financial inputs or unsupported floor/carry spread",
        ));
    }
    let contract = prepared.contract();
    let terms = &contract.spec.spec;
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.0);
    let time = |date: ccb::Date| (date - contract.valuation_date) as f64 / 365.0;
    let coupons: Vec<_> = contract
        .event_book
        .events
        .iter()
        .filter(|e| matches!(e.kind, ccb::EventKind::Coupon) && e.date > contract.valuation_date)
        .map(|e| (time(e.date), e.cash_amount))
        .collect();
    let redemption: f64 = contract
        .event_book
        .events
        .iter()
        .filter(|e| matches!(e.kind, ccb::EventKind::Redemption))
        .map(|e| e.cash_amount)
        .sum();
    if !near(spec.face_value, terms.face_per_unit)
        || !near(spec.conversion_ratio, contract.state.conversion_ratio)
        || !near(
            spec.conversion_start,
            time(terms.conversion.window_start).max(0.0),
        )
        || !near(spec.conversion_end, time(terms.conversion.window_end))
        || !near(spec.redemption_amount, redemption)
        || coupons.len() != spec.coupon_times.len()
        || coupons
            .iter()
            .zip(spec.coupon_times.iter().zip(spec.coupon_amounts))
            .any(|(&(t, a), (&st, &sa))| !near(t, st) || !near(a, sa))
    {
        return Err(InvalidInput(
            "ASCOT cashflows/conversion terms do not match the prepared contract",
        ));
    }
    for window in spec.calls.iter().chain(spec.puts) {
        if !nonnegative(window.start)
            || !nonnegative(window.end)
            || window.start > window.end
            || window.end > spec.maturity
            || !nonnegative(window.dirty_price)
            || window
                .trigger_spot
                .is_some_and(|s| !s.is_finite() || s <= 0.0)
            || !slices.iter().any(|s| {
                let t = s.value.horizon_time();
                t >= window.start && t <= window.end
            })
        {
            return Err(InvalidInput("invalid or unobserved hybrid exercise window"));
        }
    }
    match &config.strike_convention {
        AscotStrikeConvention::ModeledFloorPlusFee => {}
        AscotStrikeConvention::DirtyStrikeSchedule(v) => {
            if xva.recall_penalty_bps != 0.0
                || v.len() != slices.len()
                || !v.iter().copied().all(nonnegative)
            {
                return Err(InvalidInput(
                    "invalid horizon-indexed dirty strike schedule",
                ));
            }
        }
        AscotStrikeConvention::ParAccruedFunding {
            accrued_cash_by_step,
            recall_spread_bps,
        } => {
            if xva.recall_penalty_bps != 0.0
                || accrued_cash_by_step.len() != slices.len()
                || !accrued_cash_by_step.iter().copied().all(f64::is_finite)
                || !recall_spread_bps.is_finite()
            {
                return Err(InvalidInput(
                    "invalid horizon-indexed accrual/funding schedule",
                ));
            }
        }
    }
    let mut indices = Vec::with_capacity(slices.len());
    for (i, slice) in slices.iter().enumerate() {
        let t = slice.value.horizon_time();
        if !nonnegative(surface_strike(spec, config, i, t, 0.0)) {
            return Err(InvalidInput("negative or non-finite contractual strike"));
        }
        let index = prepared
            .times()
            .binary_search_by(|x| x.total_cmp(&t))
            .map_err(|_| InvalidInput("surface horizon is not on the prepared path grid"))?;
        let rolled = ccb::resolve_contract(
            contract.spec.clone(),
            &contract.calendar,
            contract
                .valuation_date
                .add_days((t * 365.0 + 1e-10).floor() as i32),
            None,
        )?;
        let key = rolled.event_state_key(&rolled.calendar);
        if slice.event_side != HybridCbEventSide::PostEvent
            || slice.value.event_state_key() != &key
            || slice.floor.event_state_key() != &key
        {
            return Err(InvalidInput(
                "surface legal state does not match the prepared contract",
            ));
        }
        indices.push(index);
    }
    Ok(indices)
}

type AscotBasis = nalgebra::SVector<f64, 10>;

fn hybrid_continuation(
    coefficients: &AscotBasis,
    basis: &AscotBasis,
) -> Result<f64, AscotXvaError> {
    let value = coefficients.dot(basis);
    if !value.is_finite() {
        return Err(AscotXvaError::Numerical("hybrid continuation overflow"));
    }
    Ok(value.max(0.0))
}

#[derive(Clone)]
struct HybridAscotNode {
    cumulative_hazard: f64,
    point: HybridCbPathPoint,
    basis: AscotBasis,
    intrinsic: f64,
    forced: bool,
}

fn hybrid_ascot_path(
    spec: &ConvertibleAscotXvaSpec<'_>,
    prepared: &PreparedHybridCbModel,
    surface: &HybridCbChebyshevSurface,
    config: &HybridSurfaceAscotXvaConfig,
    indices: &[usize],
    context: HybridPathRun<'_>,
) -> Result<Vec<HybridAscotNode>, AscotXvaError> {
    let HybridPathRun {
        seed,
        path,
        queries,
        outside,
        policy,
    } = context;
    let trajectory = prepared.sample_path_trajectory(
        HybridCbConditionalState {
            horizon_time: 0.0,
            log_spot: prepared.market().spot.ln(),
            rate_z: 0.0,
            hazard_y: 0.0,
        },
        seed,
        path,
    )?;
    let mut hazards = vec![0.0];
    for (k, pair) in trajectory.windows(2).enumerate() {
        let dt = pair[1].state.horizon_time - pair[0].state.horizon_time;
        let mass = 0.5
            * dt
            * prepared.survival_scales()[k]
            * (pair[0].state.hazard_y.exp() + pair[1].state.hazard_y.exp());
        hazards.push(hazards[k] + mass);
    }
    let mut nodes = Vec::with_capacity(indices.len());
    let mut settled = false;
    for (i, (&index, slice)) in indices.iter().zip(surface.slices()).enumerate() {
        let point = trajectory[index];
        if !point.discount.is_finite()
            || point.discount <= 0.0
            || !point.survival.is_finite()
            || point.survival < 0.0
        {
            return Err(AscotXvaError::Numerical(
                "hybrid discount/survival underflow",
            ));
        }
        if settled || point.survival == 0.0 {
            settled = true;
            nodes.push(HybridAscotNode {
                cumulative_hazard: hazards[index],
                point,
                basis: AscotBasis::zeros(),
                intrinsic: 0.0,
                forced: true,
            });
            continue;
        }
        let mut state = point.state;
        let mut coords = [state.log_spot, state.rate_z, state.hazard_y];
        let bounds = slice.value.tensor().bounds();
        if !slice
            .value
            .tensor()
            .contains(coords[0], coords[1], coords[2])
        {
            *outside += 1;
            if config.domain_policy == HybridAscotDomainPolicy::Reject {
                return Err(AscotXvaError::InvalidInput(
                    "hybrid exposure path left the surface domain",
                ));
            }
            for d in 0..3 {
                coords[d] = coords[d].clamp(bounds[d].0, bounds[d].1);
            }
            [state.log_spot, state.rate_z, state.hazard_y] = coords;
        }
        *queries += 1;
        if slice.event_side != HybridCbEventSide::PostEvent {
            return Err(netting_input("surface only supports post-event queries"));
        }
        let (cb_value, cb_floor) = (
            slice
                .value
                .eval_value(state, slice.value.event_state_key())?,
            slice
                .floor
                .eval_value(state, slice.value.event_state_key())?,
        );
        let t = point.state.horizon_time;
        let spot = point.state.log_spot.exp();
        let date = prepared
            .contract()
            .valuation_date
            .add_days((t * 365.0 + 1e-10).floor() as i32);
        let conversion = if prepared.contract().conversion_is_available(date) {
            spec.conversion_ratio * spot
        } else {
            0.0
        };
        let terminal = i + 1 == indices.len();
        let mut floor = cb_floor.max(0.0);
        let mut value = cb_value.max(conversion).max(0.0);
        if terminal {
            // Surface maturity is post-settlement zero. Roll back the actual
            // cum-redemption payoff, not that zero, then report zero exposure.
            floor = spec.redemption_amount
                + spec
                    .coupon_times
                    .iter()
                    .zip(spec.coupon_amounts)
                    .filter(|(time, _)| (**time - t).abs() < 1e-12)
                    .map(|(_, cash)| cash)
                    .sum::<f64>();
            value = floor.max(conversion);
        }
        let tolerance = 64.0 * f64::EPSILON * value.abs().max(1.0);
        let mut forced = terminal || (conversion > 0.0 && value <= conversion + tolerance);
        if let Some(call) = spec
            .calls
            .iter()
            .filter(|w| t >= w.start && t <= w.end && w.trigger_spot.is_none_or(|s| spot >= s))
            .map(|w| w.dirty_price)
            .reduce(f64::min)
            && value > call.max(conversion)
        {
            value = call.max(conversion);
            forced = true;
        }
        if let Some(put) = spec
            .puts
            .iter()
            .filter(|w| t >= w.start && t <= w.end && w.trigger_spot.is_none_or(|s| spot <= s))
            .map(|w| w.dirty_price)
            .reduce(f64::max)
            && put > value
        {
            value = put;
            forced = true;
        }
        // The recall contract is independent of a CB call/put cash quote.
        let strike = surface_strike(spec, config, i, t, floor);
        let intrinsic = (value - strike).max(0.0);
        // Regress on actual factors, not clamped factors. Axis normalization
        // keeps the tiny rate factor comparable to log spot and log hazard.
        let raw = [
            point.state.log_spot,
            point.state.rate_z,
            point.state.hazard_y,
        ];
        let [x, z, y] = std::array::from_fn(|d| {
            let (a, b) = bounds[d];
            if a == b {
                0.0
            } else {
                2.0 * (raw[d] - a) / (b - a) - 1.0
            }
        });
        let basis =
            AscotBasis::from_row_slice(&[1.0, x, z, y, x * x, z * z, y * y, x * z, x * y, z * y]);
        if !strike.is_finite() || !intrinsic.is_finite() || basis.iter().any(|x| !x.is_finite()) {
            return Err(AscotXvaError::Numerical(
                "hybrid strike/value/basis overflow",
            ));
        }
        settled = forced
            || policy.is_some_and(|p| {
                intrinsic > p[i].dot(&basis).max(0.0) + 64.0 * f64::EPSILON * intrinsic.max(1.0)
            });
        nodes.push(HybridAscotNode {
            cumulative_hazard: hazards[index],
            point,
            basis,
            intrinsic,
            forced,
        });
    }
    Ok(nodes)
}

/// Bermudan recall on the supplied horizons. One flat outer training simulation
/// fits quadratic continuation in (log S,z,y); independent paths evaluate that
/// frozen policy. V/F queries never invoke conditional AMC. Immediate call/put
/// overlays and conversion settle before horizon exposure; no notice/lag replay.
/// Call/put overlays project the supplied marks, not a refitted callable CB surface.
///
/// Issuer default is Rao–Blackwellized: surviving exposures carry the trajectory
/// survival weight, and its complement is absorbing zero exposure (also in PFE).
/// The sampled default flag is NOT multiplied in again. Within an interval the
/// path's integrated short rate/issuer hazard and left-state Cox counterparty
/// hazard give a competing-risk CVA/FVA annuity. DVA/ENE are zero for this long.
/// The caller must supply a surface trained from this same prepared model.
pub fn evaluate_convertible_ascot_xva_with_hybrid_surface_config(
    spec: &ConvertibleAscotXvaSpec<'_>,
    prepared: &PreparedHybridCbModel,
    surface: &HybridCbChebyshevSurface,
    config: &HybridSurfaceAscotXvaConfig,
) -> Result<ConvertibleHybridSurfaceAscotXvaReport, AscotXvaError> {
    let indices = validate_surface_ascot(spec, prepared, surface, config)?;
    let n = indices.len();
    let mut queries = 0;
    let mut outside = 0;
    let mut training = Vec::with_capacity(config.training_paths);
    for path in 0..config.training_paths {
        training.push(hybrid_ascot_path(
            spec,
            prepared,
            surface,
            config,
            &indices,
            HybridPathRun {
                seed: config.seed,
                path,
                queries: &mut queries,
                outside: &mut outside,
                policy: None,
            },
        )?);
    }
    let mut policy = vec![AscotBasis::zeros(); n];
    let mut cash: Vec<_> = training.iter().map(|p| p[n - 1].intrinsic).collect();
    for i in (0..n - 1).rev() {
        let mut gram = nalgebra::SMatrix::<f64, 10, 10>::zeros();
        let mut rhs = AscotBasis::zeros();
        for (p, target) in training.iter().zip(&mut cash) {
            let a = &p[i];
            let b = &p[i + 1];
            if a.point.survival == 0.0 || a.forced {
                *target = a.intrinsic;
                continue;
            }
            *target *= b.point.discount / a.point.discount * b.point.survival / a.point.survival;
            let weight = a.point.survival;
            gram += weight * a.basis * a.basis.transpose();
            rhs += weight * a.basis * *target;
        }
        if gram[(0, 0)] == 0.0 {
            for (p, target) in training.iter().zip(&mut cash) {
                *target = p[i].intrinsic;
            }
            continue;
        }
        // Tiny slope-only ridge also admits collapsed/deterministic axes.
        for d in 1..10 {
            gram[(d, d)] += 1e-10 * gram[(0, 0)];
        }
        policy[i] = gram
            .cholesky()
            .ok_or(AscotXvaError::Numerical(
                "hybrid continuation regression failed",
            ))?
            .solve(&rhs);
        if policy[i].iter().any(|v| !v.is_finite()) {
            return Err(AscotXvaError::Numerical(
                "non-finite hybrid continuation fit",
            ));
        }
        for (p, target) in training.iter().zip(&mut cash) {
            let node = &p[i];
            let continuation = hybrid_continuation(&policy[i], &node.basis)?;
            if node.forced
                || node.intrinsic > continuation + 64.0 * f64::EPSILON * node.intrinsic.max(1.0)
            {
                *target = node.intrinsic;
            }
        }
    }
    drop(training);
    let mut report = ConvertibleHybridSurfaceAscotXvaReport {
        horizon_times: surface
            .slices()
            .iter()
            .map(|s| s.value.horizon_time())
            .collect(),
        expected_exposure_profile: vec![0.0; n],
        expected_negative_exposure_profile: vec![0.0; n],
        pfe_95_profile: vec![0.0; n],
        ascot_option_value: 0.0,
        peak_epe: 0.0,
        time_weighted_epe: 0.0,
        cva: 0.0,
        dva: 0.0,
        fva: 0.0,
        surface_queries: 0,
        out_of_domain_count: 0,
    };
    let mut distribution = vec![Vec::with_capacity(config.evaluation_paths); n];
    let scale = config.xva.notional / spec.face_value;
    let paths = config.evaluation_paths as f64;
    for path in 0..config.evaluation_paths {
        let nodes = hybrid_ascot_path(
            spec,
            prepared,
            surface,
            config,
            &indices,
            HybridPathRun {
                seed: config.seed ^ 0x9e37_79b9_7f4a_7c15,
                path,
                queries: &mut queries,
                outside: &mut outside,
                policy: Some(&policy),
            },
        )?;
        let mut cp_own_survival = 1.0;
        for i in 0..n {
            let node = &nodes[i];
            let continuation = hybrid_continuation(&policy[i], &node.basis)?;
            let value = if node.forced {
                node.intrinsic
            } else {
                node.intrinsic.max(continuation)
            };
            if i == 0 {
                report.ascot_option_value += scale * value / paths;
            }
            if node.forced
                || node.intrinsic > continuation + 64.0 * f64::EPSILON * node.intrinsic.max(1.0)
            {
                break;
            }
            let exposure = (scale * value - config.xva.collateral_threshold).max(0.0);
            let survival = node.point.survival;
            report.expected_exposure_profile[i] += survival * exposure / paths;
            distribution[i].push((exposure, survival));
            let next = &nodes[i + 1]; // Maturity is always forced/settled above.
            let dt = next.point.state.horizon_time - node.point.state.horizon_time;
            let rate = -(next.point.discount.ln() - node.point.discount.ln()) / dt;
            let issuer = if next.point.survival == 0.0 {
                (next.cumulative_hazard - node.cumulative_hazard) / dt
            } else {
                (-(next.point.survival.ln() - survival.ln()) / dt).max(0.0)
            };
            let cp = intensity(
                config.xva.counterparty_base_hazard,
                config.xva.counterparty_wwr_elasticity,
                prepared.market().spot.ln() - node.point.state.log_spot,
            )?;
            let total = issuer + cp + config.xva.own_base_hazard;
            let integral = node.point.discount
                * survival
                * cp_own_survival
                * exposure
                * annuity(rate + total, dt)
                / paths;
            report.cva += integral * cp * (1.0 - config.xva.counterparty_recovery);
            report.fva += integral * config.xva.repo_funding_spread_bps * 1e-4;
            report.time_weighted_epe +=
                survival * exposure * annuity(issuer, dt) / (paths * spec.maturity);
            cp_own_survival *= (-(cp + config.xva.own_base_hazard) * dt).exp();
            if !(rate + total).is_finite()
                || !total.is_finite()
                || !integral.is_finite()
                || !exposure.is_finite()
            {
                return Err(AscotXvaError::Numerical(
                    "hybrid competing-risk exposure overflow",
                ));
            }
        }
    }
    for (i, samples) in distribution.iter_mut().enumerate() {
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = paths - samples.iter().map(|x| x.1).sum::<f64>();
        if cumulative < 0.95 * paths {
            for &(value, weight) in samples.iter() {
                cumulative += weight;
                if cumulative >= 0.95 * paths {
                    report.pfe_95_profile[i] = value;
                    break;
                }
            }
        }
        report.peak_epe = report.peak_epe.max(report.expected_exposure_profile[i]);
    }
    report.surface_queries = queries;
    report.out_of_domain_count = outside;
    if [
        report.ascot_option_value,
        report.peak_epe,
        report.time_weighted_epe,
        report.cva,
        report.fva,
    ]
    .into_iter()
    .chain(report.expected_exposure_profile.iter().copied())
    .chain(report.pfe_95_profile.iter().copied())
    .any(|v| !v.is_finite())
    {
        return Err(AscotXvaError::Numerical("hybrid report overflow"));
    }
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleExposurePayoff {
    CbLinkedClaim,
    Ascot {
        strike_convention: AscotStrikeConvention,
        recall_penalty_bps: f64,
    },
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetTradeSpec<'a> {
    pub trade_id: &'a str,
    pub issuer_id: &'a str,
    pub equity_id: &'a str,
    pub signed_face_notional: f64,
    pub prepared: &'a PreparedHybridCbModel,
    pub surface: &'a HybridCbChebyshevSurface,
    pub payoff: ConvertibleExposurePayoff,
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetCsaConfig<'a> {
    pub netting_set_id: &'a str,
    pub counterparty_id: &'a str,
    pub own_entity_id: &'a str,
    pub currency: &'a ccb::Currency,
    pub vm_enabled: bool,
    pub threshold_receive: f64,
    pub threshold_post: f64,
    pub mta_receive: f64,
    pub mta_post: f64,
    pub coverage_receive: f64,
    pub coverage_post: f64,
    pub margin_period_of_risk_steps: usize,
    /// Signed cash: positive received, negative posted; remunerated at domestic overnight.
    /// With VM disabled this balance is retained through the configured close-out horizon.
    pub opening_vm_received: f64,
    pub initial_margin_received: f64,
    pub initial_margin_posted: f64,
    pub received_vm_reusable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingFactorConfig {
    pub rate_loadings: Vec<f64>,
    pub equity_loadings: std::collections::BTreeMap<String, Vec<f64>>,
    pub issuer_loadings: std::collections::BTreeMap<String, Vec<f64>>,
    pub counterparty_loadings: Vec<f64>,
    pub counterparty_base_hazard: f64,
    pub counterparty_mean_reversion: f64,
    pub counterparty_log_volatility: f64,
    pub counterparty_recovery: f64,
    pub own_hazard_rate: f64,
    pub own_recovery: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleNettingMarkMode {
    SurfaceOnly,
    DirectConditionalAmc,
    SurfaceWithConditionalFallback,
}

#[derive(Clone, Debug)]
pub struct ConvertibleNettingSetXvaConfig<'a> {
    pub csa: ConvertibleNettingSetCsaConfig<'a>,
    pub factors: &'a ConvertibleNettingFactorConfig,
    /// Includes zero and all reporting/forward-MPOR dates. ASCOT schedules use these indices.
    pub horizon_times: &'a [f64],
    pub exposure_horizon_count: usize,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub seed: u64,
    pub mark_mode: ConvertibleNettingMarkMode,
    pub conditional_lsmc: ccb::LsmcConfig,
    pub domain_policy: HybridAscotDomainPolicy,
    pub funding_borrow_spread: f64,
    pub funding_lend_spread: f64,
    pub im_funding_spread: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NettingTradeCvaContribution {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub euler_cva: Option<f64>,
    pub marginal_cva_per_face: f64,
    pub removal_cva: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetXvaReport {
    pub as_of: ccb::Date,
    pub currency: ccb::Currency,
    pub netting_set_id: String,
    pub counterparty_id: String,
    pub own_entity_id: String,
    pub net_face_notional: f64,
    pub gross_face_notional: f64,
    pub horizon_times: Vec<f64>,
    pub expected_exposure: Vec<f64>,
    pub expected_negative_exposure: Vec<f64>,
    pub pfe_95: Vec<f64>,
    pub cva: f64,
    pub dva: f64,
    pub fca: f64,
    pub fba: f64,
    pub im_funding_cost: f64,
    /// FCA - FBA + posted-IM funding. Received segregated IM is never reusable.
    pub fva: f64,
    pub standalone_cva: f64,
    pub uncollateralized_netting_cva: f64,
    pub cva_netting_benefit_ratio: Option<f64>,
    pub uncollateralized_netting_ratio: Option<f64>,
    pub trade_cva_contributions: Vec<NettingTradeCvaContribution>,
    /// Evaluation work only; preparation/training is outside these counters.
    pub surface_queries: usize,
    pub conditional_amc_calls: usize,
    pub out_of_domain_count: usize,
    pub cva_standard_error: Option<f64>,
}

/// Cash-component derivative per unit of the labelled risk factor (or signed face).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleTradeXvaGreeks {
    pub cva: f64,
    pub dva: f64,
    pub fca: f64,
    pub fba: f64,
    pub im_funding_cost: f64,
    pub fva: f64,
}
pub type NettingXvaComponents = ConvertibleTradeXvaGreeks;
impl ConvertibleTradeXvaGreeks {
    pub fn components(self) -> [f64; 6] {
        [
            self.cva,
            self.dva,
            self.fca,
            self.fba,
            self.im_funding_cost,
            self.fva,
        ]
    }
    fn from_components(x: [f64; 6]) -> Self {
        Self {
            cva: x[0],
            dva: x[1],
            fca: x[2],
            fba: x[3],
            im_funding_cost: x[4],
            fva: x[5],
        }
    }
    fn combine(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        let a = self.components();
        let b = rhs.components();
        Self::from_components(std::array::from_fn(|i| f(a[i], b[i])))
    }
    pub fn scaled(self, scale: f64) -> Self {
        Self::from_components(self.components().map(|x| x * scale))
    }
    fn finite(self) -> bool {
        self.components().iter().all(|x| x.is_finite())
    }
    fn valid_identity(self) -> bool {
        self.finite() && netting_identity(self.fva, &[self.fca, -self.fba, self.im_funding_cost])
    }
    fn finish(&mut self) {
        self.fva = self.fca - self.fba + self.im_funding_cost;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NettingXvaRiskFactor {
    LogSpot { equity_id: String },
    EquityFlatVolatility { equity_id: String },
    DomesticParallelZeroRate,
    IssuerParallelHazard { issuer_id: String },
    CounterpartyBaseHazard,
    OwnHazardRate,
    BorrowFundingSpread,
    LendFundingSpread,
    ImFundingSpread,
    CapitalCostRate,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaRiskScope {
    ConditionalUnitClaims,
    FrozenSurfacePathLaw,
    RecalibratedModel,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaDerivativeStatus {
    Smooth,
    BranchLocalMta,
    AtKink,
    OneSided,
    Unavailable,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NettingXvaExerciseSemantics {
    FrozenActions,
}
#[derive(Clone, Debug)]
pub struct NettingXvaRiskConfig {
    pub factors: Vec<NettingXvaRiskFactor>,
    pub scope: NettingXvaRiskScope,
    pub include_trade_marginals: bool,
    pub include_removals: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct NettingXvaSensitivity {
    pub factor: NettingXvaRiskFactor,
    pub derivative: Option<NettingXvaComponents>,
    /// Conditional on the prepared fit; whole-component antithetic-cluster SEs.
    pub standard_error: Option<NettingXvaComponents>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleTradeXvaAllocation {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub marginal_per_face: ConvertibleTradeXvaGreeks,
    pub euler: Option<NettingXvaComponents>,
    pub removal: Option<NettingXvaComponents>,
    pub status: NettingXvaDerivativeStatus,
}
pub type NettingTradeXvaAllocation = ConvertibleTradeXvaAllocation;
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NettingXvaRiskWork {
    pub value_gradient_queries: usize,
    pub direct_fallback_calls: usize,
    pub ledger_sweeps: usize,
    pub bumped_full_evaluations: usize,
    pub out_of_domain_queries: usize,
}
/// Typed financial binding, independent of display labels and aggregate notionals.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingTradeBinding {
    pub trade_id: String,
    pub issuer_id: String,
    pub equity_id: String,
    pub signed_face_notional: f64,
    pub contract: ccb::ResolvedConvertibleBond,
    pub market: ccb::ConvertibleMarketSnapshot,
    pub model: ccb::HwHazardCbModel,
    pub payoff: ConvertibleExposurePayoff,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetXvaRiskReport {
    pub base: ConvertibleNettingSetXvaReport,
    pub scope: NettingXvaRiskScope,
    pub exercise_semantics: NettingXvaExerciseSemantics,
    pub sensitivities: Vec<NettingXvaSensitivity>,
    pub allocations: Vec<ConvertibleTradeXvaAllocation>,
    pub euler_residual: Option<NettingXvaComponents>,
    pub clean_value: f64,
    pub bilateral_xva: f64,
    pub total_xva: f64,
    pub all_in_value: f64,
    pub work: NettingXvaRiskWork,
    pub trade_bindings: Vec<ConvertibleNettingTradeBinding>,
}

impl ConvertibleNettingSetXvaReport {
    pub fn components(&self) -> NettingXvaComponents {
        NettingXvaComponents {
            cva: self.cva,
            dva: self.dva,
            fca: self.fca,
            fba: self.fba,
            im_funding_cost: self.im_funding_cost,
            fva: self.fva,
        }
    }
    pub fn total_xva(&self) -> f64 {
        self.cva - self.dva + self.fva
    }
    /// Checked at producer and desk boundaries, including derived totals and aligned profiles.
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let n = self.horizon_times.len();
        if n == 0
            || self.horizon_times[0] != 0.0
            || self
                .horizon_times
                .iter()
                .any(|t| !t.is_finite() || *t < 0.0)
            || self.horizon_times.windows(2).any(|w| w[0] >= w[1])
            || [
                &self.expected_exposure,
                &self.expected_negative_exposure,
                &self.pfe_95,
            ]
            .iter()
            .any(|xs| xs.len() != n || xs.iter().any(|x| !nonnegative(*x)))
            || [
                &self.netting_set_id,
                &self.counterparty_id,
                &self.own_entity_id,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
            || self.counterparty_id == self.own_entity_id
            || !self.components().finite()
            || !self.total_xva().is_finite()
            || !(self.cva - self.dva).is_finite()
            || !self.components().valid_identity()
            || !self.net_face_notional.is_finite()
            || !nonnegative(self.gross_face_notional)
            || self.gross_face_notional < self.net_face_notional.abs()
            || [
                self.cva,
                self.dva,
                self.fca,
                self.fba,
                self.im_funding_cost,
                self.standalone_cva,
                self.uncollateralized_netting_cva,
            ]
            .iter()
            .any(|x| !nonnegative(*x))
            || [
                self.cva_netting_benefit_ratio,
                self.uncollateralized_netting_ratio,
                self.cva_standard_error,
            ]
            .into_iter()
            .flatten()
            .any(|x| !x.is_finite())
            || self.cva_standard_error.is_some_and(|x| x < 0.0)
        {
            return Err(AscotXvaError::Numerical(
                "invalid netting report totals/profiles",
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        for t in &self.trade_cva_contributions {
            if t.trade_id.trim().is_empty()
                || !ids.insert(&t.trade_id)
                || [
                    t.signed_face_notional,
                    t.marginal_cva_per_face,
                    t.removal_cva,
                ]
                .iter()
                .any(|x| !x.is_finite())
                || t.euler_cva.is_some_and(|x| !x.is_finite())
            {
                return Err(AscotXvaError::Numerical("invalid trade XVA contribution"));
            }
        }
        if !self.trade_cva_contributions.is_empty() {
            let net: f64 = self
                .trade_cva_contributions
                .iter()
                .map(|t| t.signed_face_notional)
                .sum();
            let gross: f64 = self
                .trade_cva_contributions
                .iter()
                .map(|t| t.signed_face_notional.abs())
                .sum();
            if !netting_near(net, self.net_face_notional)
                || !netting_near(gross, self.gross_face_notional)
            {
                return Err(netting_input("contribution/book notional mismatch"));
            }
        }
        Ok(())
    }
}

impl ConvertibleNettingSetXvaRiskReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        self.base.validate()?;
        if [
            self.clean_value,
            self.bilateral_xva,
            self.total_xva,
            self.all_in_value,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || !netting_near(self.bilateral_xva, self.base.cva - self.base.dva)
            || !netting_near(self.total_xva, self.base.total_xva())
            || !netting_near(self.all_in_value, self.clean_value - self.total_xva)
            || self.euler_residual.is_some_and(|x| !x.finite())
        {
            return Err(AscotXvaError::Numerical("invalid derived XVA risk totals"));
        }
        if self.trade_bindings.is_empty()
            || (!self.base.trade_cva_contributions.is_empty()
                && self.trade_bindings.len() != self.base.trade_cva_contributions.len())
            || (!self.allocations.is_empty() && self.allocations.len() != self.trade_bindings.len())
        {
            return Err(netting_input("risk trade identity lengths differ"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for (i, t) in self.trade_bindings.iter().enumerate() {
            if t.trade_id.trim().is_empty()
                || !ids.insert(&t.trade_id)
                || !t.signed_face_notional.is_finite()
                || self.base.trade_cva_contributions.get(i).is_some_and(|c| {
                    t.trade_id != c.trade_id || t.signed_face_notional != c.signed_face_notional
                })
                || t.contract.valuation_date != self.base.as_of
                || t.market.valuation_date != self.base.as_of
                || t.market.currency != self.base.currency
                || t.contract.spec.spec.currency != self.base.currency
            {
                return Err(netting_input("risk trade financial binding mismatch"));
            }
            if let Some(a) = self.allocations.get(i) {
                if a.trade_id != t.trade_id
                    || a.signed_face_notional != t.signed_face_notional
                    || !a.marginal_per_face.valid_identity()
                    || a.status == NettingXvaDerivativeStatus::Unavailable
                    || a.euler.is_some_and(|x| !x.valid_identity())
                    || a.removal.is_some_and(|x| !x.valid_identity())
                {
                    return Err(netting_input("invalid risk allocation"));
                }
                if let Some(euler) = a.euler
                    && !euler
                        .components()
                        .into_iter()
                        .zip(
                            a.marginal_per_face
                                .scaled(a.signed_face_notional)
                                .components(),
                        )
                        .all(|(a, b)| netting_identity(a, &[b]))
                {
                    return Err(netting_input(
                        "Euler differs from signed face times marginal",
                    ));
                }
                if let Some(c) = self.base.trade_cva_contributions.get(i)
                    && (match (c.euler_cva, a.euler) {
                        (Some(x), Some(y)) => !netting_identity(x, &[y.cva]),
                        (None, None) => false,
                        _ => true,
                    } || !netting_identity(c.marginal_cva_per_face, &[a.marginal_per_face.cva])
                        || a.removal
                            .is_none_or(|x| !netting_identity(c.removal_cva, &[x.cva])))
                {
                    return Err(netting_input("duplicated CVA contributions differ"));
                }
            }
        }
        let euler_available =
            !self.allocations.is_empty() && self.allocations.iter().all(|a| a.euler.is_some());
        if self.allocations.iter().any(|a| a.removal.is_some())
            != (!self.allocations.is_empty()
                && self.allocations.iter().all(|a| a.removal.is_some()))
            || self.euler_residual.is_some() != euler_available
            || self.allocations.iter().any(|a| a.euler.is_some()) != euler_available
            || (!self.base.trade_cva_contributions.is_empty() && self.allocations.is_empty())
        {
            return Err(netting_input("inconsistent optional allocation channels"));
        }
        if let Some(residual) = self.euler_residual {
            for (j, value) in residual.components().into_iter().enumerate() {
                let mut terms: Vec<_> = self
                    .allocations
                    .iter()
                    .map(|a| a.euler.unwrap().components()[j])
                    .collect();
                terms.push(-self.base.components().components()[j]);
                if !netting_identity(value, &terms) {
                    return Err(netting_input(
                        "Euler residual differs from contributions minus base",
                    ));
                }
            }
        }
        let net: f64 = self
            .trade_bindings
            .iter()
            .map(|t| t.signed_face_notional)
            .sum();
        let gross: f64 = self
            .trade_bindings
            .iter()
            .map(|t| t.signed_face_notional.abs())
            .sum();
        if !netting_near(net, self.base.net_face_notional)
            || !netting_near(gross, self.base.gross_face_notional)
        {
            return Err(netting_input("risk binding/book notionals differ"));
        }
        for (i, s) in self.sensitivities.iter().enumerate() {
            if self.sensitivities[..i].iter().any(|x| x.factor == s.factor)
                || (self.scope == NettingXvaRiskScope::RecalibratedModel && s.derivative.is_some())
                || (self.scope == NettingXvaRiskScope::ConditionalUnitClaims
                    && s.derivative.is_some()
                    && matches!(
                        s.factor,
                        NettingXvaRiskFactor::LogSpot { .. }
                            | NettingXvaRiskFactor::DomesticParallelZeroRate
                            | NettingXvaRiskFactor::IssuerParallelHazard { .. }
                    ))
                || s.derivative.is_some_and(|x| !x.valid_identity())
                || s.standard_error
                    .is_some_and(|x| !x.finite() || x.components().iter().any(|v| *v < 0.0))
                || (s.status == NettingXvaDerivativeStatus::Unavailable) != s.derivative.is_none()
                || (s.derivative.is_none() && s.standard_error.is_some())
            {
                return Err(netting_input("invalid risk sensitivity/status"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NettingAction {
    Live,
    Conversion,
    Recall,
    Settled,
}

#[derive(Clone, Debug)]
struct NettingUnitNode {
    discount: f64,
    value: f64,
    paid_pv: f64,
    intrinsic: f64,
    basis: AscotBasis,
    action: NettingAction,
    payments: Vec<NettingPayment>,
}

#[derive(Clone, Debug)]
struct NettingPayment {
    sim: usize,
    amount: f64,
    exercise: bool,
    terminal: bool,
}

struct NettingTradeView<'p, 'a> {
    trade: &'p ConvertibleNettingSetTradeSpec<'a>,
    contexts: &'p [Option<ccb::ResolvedConvertibleBond>],
    equity: usize,
    issuer: usize,
    seed_index: usize,
    policy_identified: Option<&'p [[bool; 3]]>,
    risk_patch_id: &'p str,
}

#[derive(Clone, Debug, Default)]
struct NettingQueries {
    surface: usize,
    conditional: usize,
    outside: usize,
}

/// Shared outer states/defaults and frozen exercise policy. Re-evaluation changes only
/// the conditional mark evaluator; pure-notional risks replay the CSA on cached unit claims.
/// Captured surfaces restrict support to deterministic legal state and immediate settlement.
#[derive(Clone, Debug)]
pub struct PreparedConvertibleNettingSetXva<'a> {
    trades: Vec<ConvertibleNettingSetTradeSpec<'a>>,
    config: ConvertibleNettingSetXvaConfig<'a>,
    times: Vec<f64>,
    mark_indices: Vec<usize>,
    report_indices: Vec<usize>,
    equity_indices: Vec<usize>,
    issuer_indices: Vec<usize>,
    trade_seed_indices: Vec<usize>,
    contexts: Vec<Vec<Option<ccb::ResolvedConvertibleBond>>>,
    paths: Vec<Vec<ccb::hybrid_amc::HybridCbJointPoint>>,
    sampler: ccb::hybrid_amc::HybridCbJointSampler<'a>,
    training_outer: Vec<Vec<ccb::hybrid_amc::HybridCbJointPoint>>,
    cp_path_tangents: Vec<Vec<f64>>,
    policy: Vec<Vec<AscotBasis>>,
    policy_identified: Vec<Vec<[bool; 3]>>,
    actions: Vec<Vec<Vec<NettingAction>>>,
    credit_history: Option<CreditThresholdHistory>,
}

fn netting_identity(value: f64, terms: &[f64]) -> bool {
    let sum: f64 = terms.iter().sum();
    let gross: f64 = terms.iter().map(|x| x.abs()).sum();
    value.is_finite()
        && sum.is_finite()
        && gross.is_finite()
        && (value - sum).abs() <= 1e-12 * gross.max(value.abs()).max(1.0)
}

fn netting_near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

fn netting_input(message: &'static str) -> AscotXvaError {
    AscotXvaError::InvalidInput(message)
}

fn netting_strike(
    trade: &ConvertibleNettingSetTradeSpec<'_>,
    config: &ConvertibleNettingSetXvaConfig<'_>,
    time: f64,
    floor: f64,
) -> Result<f64, AscotXvaError> {
    let ConvertibleExposurePayoff::Ascot {
        strike_convention,
        recall_penalty_bps,
    } = &trade.payoff
    else {
        return Ok(0.0);
    };
    let face = trade.prepared.contract().spec.spec.face_per_unit;
    let maturity = *trade.prepared.times().last().unwrap();
    let index = || {
        config
            .horizon_times
            .binary_search_by(|t| t.total_cmp(&time))
            .map_err(|_| {
                netting_input("contractual ASCOT schedule must include every exercise/cash horizon")
            })
    };
    let strike = match strike_convention {
        AscotStrikeConvention::ModeledFloorPlusFee => floor + face * recall_penalty_bps * 1e-4,
        AscotStrikeConvention::DirtyStrikeSchedule(s) => s[index()?],
        AscotStrikeConvention::ParAccruedFunding {
            accrued_cash_by_step,
            recall_spread_bps,
        } => {
            face + accrued_cash_by_step[index()?]
                + face * recall_spread_bps * 1e-4 * (maturity - time).max(0.0)
        }
    };
    if !nonnegative(strike) {
        return Err(netting_input("invalid netting ASCOT strike"));
    }
    Ok(strike)
}

/// Prepare once for surface/direct comparisons. Entity IDs define RNG ordering; same
/// issuer means one Cox threshold. Issuer/CP/own overlaps are explicitly unsupported.
pub fn prepare_convertible_netting_set_xva<'a>(
    trades: &[ConvertibleNettingSetTradeSpec<'a>],
    config: &ConvertibleNettingSetXvaConfig<'a>,
) -> Result<PreparedConvertibleNettingSetXva<'a>, AscotXvaError> {
    use ccb::hybrid_amc::{
        HybridCbJointCounterparty, HybridCbJointEquity, HybridCbJointIssuer, HybridCbJointSampler,
    };
    use std::collections::{BTreeMap, BTreeSet};
    let first = trades.first().ok_or(netting_input("empty netting set"))?;
    let csa = &config.csa;
    let f = config.factors;
    if [csa.netting_set_id, csa.counterparty_id, csa.own_entity_id]
        .iter()
        .any(|s| s.trim().is_empty())
        || csa.counterparty_id == csa.own_entity_id
    {
        return Err(netting_input("invalid/overlapping netting entity IDs"));
    }
    if ![
        csa.threshold_receive,
        csa.threshold_post,
        csa.mta_receive,
        csa.mta_post,
        csa.initial_margin_received,
        csa.initial_margin_posted,
        f.counterparty_base_hazard,
        f.counterparty_mean_reversion,
        f.counterparty_log_volatility,
        f.own_hazard_rate,
        config.funding_borrow_spread,
        config.funding_lend_spread,
        config.im_funding_spread,
    ]
    .into_iter()
    .all(nonnegative)
        || !csa.opening_vm_received.is_finite()
        || [
            csa.coverage_receive,
            csa.coverage_post,
            f.counterparty_recovery,
            f.own_recovery,
        ]
        .iter()
        .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err(netting_input("invalid CSA/funding/hazard inputs"));
    }
    let n = config.horizon_times.len();
    if n < 2
        || config.horizon_times[0] != 0.0
        || !ordered_positive(&config.horizon_times[1..])
        || config.exposure_horizon_count == 0
        || config.exposure_horizon_count > n
        || config
            .exposure_horizon_count
            .checked_add(csa.margin_period_of_risk_steps)
            .is_none_or(|x| x > n)
        || config.training_paths < 32
        || config.evaluation_paths < 2
        || config.training_paths % 2 != 0
        || config.evaluation_paths % 2 != 0
        || config.conditional_lsmc.num_paths == 0
        || trades.len() > 64
    {
        return Err(netting_input(
            "invalid netting horizons, MPOR extension or path counts",
        ));
    }
    if !trades
        .iter()
        .map(|t| t.signed_face_notional)
        .sum::<f64>()
        .is_finite()
        || !trades
            .iter()
            .map(|t| t.signed_face_notional.abs())
            .sum::<f64>()
            .is_finite()
    {
        return Err(netting_input("net/gross face notional overflow"));
    }
    let last = config.horizon_times[n - 1];
    let base = first.prepared;
    let mut trade_ids = BTreeSet::new();
    let mut issuers: BTreeMap<&str, usize> = BTreeMap::new();
    let mut equities: BTreeMap<&str, usize> = BTreeMap::new();
    let mut times = config.horizon_times.to_vec();
    let mut marks = config.horizon_times.to_vec();
    for (i, t) in trades.iter().enumerate() {
        let p = t.prepared;
        let m = p.market();
        let terms = &p.contract().spec.spec;
        if [t.trade_id, t.issuer_id, t.equity_id]
            .iter()
            .any(|s| s.trim().is_empty())
            || !trade_ids.insert(t.trade_id)
            || t.issuer_id == csa.counterparty_id
            || t.issuer_id == csa.own_entity_id
        {
            return Err(netting_input(
                "duplicate/empty trade IDs or unsupported issuer/counterparty/own overlap",
            ));
        }
        if !t.signed_face_notional.is_finite()
            || !terms.face_per_unit.is_finite()
            || terms.face_per_unit <= 0.0
            || !(t.signed_face_notional / terms.face_per_unit).is_finite()
            || &m.currency != csa.currency
            || m.currency != base.market().currency
            || m.valuation_date != base.market().valuation_date
            || p.contract().valuation_date != base.contract().valuation_date
            || m.discount_curve != base.market().discount_curve
            || m.discount_curve.reference_date != m.valuation_date
            || m.credit_curve
                .as_ref()
                .is_some_and(|c| c.reference_date != m.valuation_date)
            || !netting_near(
                p.model().rate_mean_reversion,
                base.model().rate_mean_reversion,
            )
            || !netting_near(p.model().rate_volatility, base.model().rate_volatility)
        {
            return Err(netting_input(
                "incompatible notional/currency/as-of/domestic calibration",
            ));
        }
        if trades[..i].iter().any(|u| {
            u.prepared.contract().spec.spec.id == terms.id
                && (u.issuer_id != t.issuer_id || u.equity_id != t.equity_id)
        }) {
            return Err(netting_input(
                "one instrument cannot be relabelled as independent entities",
            ));
        }
        let conditional = &config.conditional_lsmc;
        if conditional.steps_per_year != p.steps_per_year()
            || conditional.basis_degree > 12
            || conditional.sampling_method != ccb::LsmcSamplingMethod::PhiloxAntithetic
            || conditional.enable_auto_downward_reset
            || conditional.endogenous_reset.is_some()
            || conditional.face_value_delisting.is_some()
            || conditional.daily_suspension_probability.is_some()
            || conditional.dilution.is_some()
            || conditional.mandatory_terms.is_some()
            || conditional.jdcev.is_some()
            || conditional.daily_stock_price_limit_pct.is_some()
        {
            return Err(netting_input(
                "conditional mark config changes the supported surface dynamics/legal law",
            ));
        }
        t.surface
            .validate_prepared_model(p)
            .map_err(|_| netting_input("surface financial provenance mismatch"))?;
        if let Some(&other) = issuers.get(t.issuer_id) {
            let q: &PreparedHybridCbModel = trades[other].prepared;
            p.validate_issuer_compatibility(q).map_err(|_| {
                netting_input("conflicting same-issuer intensity law/calibration/recovery")
            })?;
            if p.times().last() > q.times().last() {
                issuers.insert(t.issuer_id, i);
            }
        } else {
            issuers.insert(t.issuer_id, i);
        }
        if let Some(&other) = equities.get(t.equity_id) {
            let u: &ConvertibleNettingSetTradeSpec<'_> = &trades[other];
            let q = u.prepared.market();
            if t.issuer_id != u.issuer_id
                || m.spot != q.spot
                || m.equity_surface != q.equity_surface
                || m.dividends != q.dividends
                || m.borrow_curve != q.borrow_curve
                || p.model().default_stock_jump_fraction
                    != u.prepared.model().default_stock_jump_fraction
            {
                return Err(netting_input(
                    "conflicting same-equity law or issuer-specific default jump",
                ));
            }
            if p.times().last() > u.prepared.times().last() {
                equities.insert(t.equity_id, i);
            }
        } else {
            equities.insert(t.equity_id, i);
        }
        let eq = f
            .equity_loadings
            .get(t.equity_id)
            .ok_or(netting_input("missing equity loadings"))?;
        let issuer = f
            .issuer_loadings
            .get(t.issuer_id)
            .ok_or(netting_input("missing issuer loadings"))?;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        if !netting_near(dot(eq, &f.rate_loadings), p.model().equity_rate_correlation)
            || !netting_near(
                dot(issuer, &f.rate_loadings),
                p.model().rate_hazard_correlation,
            )
            || !netting_near(dot(eq, issuer), p.model().equity_hazard_correlation)
        {
            return Err(netting_input(
                "factor loadings do not reproduce a trade's hybrid correlations",
            ));
        }
        times.extend(p.times().iter().copied().filter(|x| *x <= last));
        for &time in p.times().iter().filter(|x| **x <= last) {
            let date = p
                .contract()
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let cash = p.contract().event_book.events.iter().any(|e| {
                e.cash_amount != 0.0
                    && (e.date - p.contract().valuation_date) as f64 / 365.0 == time
            });
            if cash || p.contract().conversion_is_available(date) {
                marks.push(time);
            }
        }
        if let ConvertibleExposurePayoff::Ascot {
            strike_convention,
            recall_penalty_bps,
        } = &t.payoff
        {
            if !nonnegative(*recall_penalty_bps) || last < *p.times().last().unwrap() {
                return Err(netting_input(
                    "ASCOT requires nonnegative fee and a complete exercise horizon",
                ));
            }
            match strike_convention {
                AscotStrikeConvention::ModeledFloorPlusFee => {}
                AscotStrikeConvention::DirtyStrikeSchedule(s) => {
                    if *recall_penalty_bps != 0.0
                        || s.len() != n
                        || !s.iter().copied().all(nonnegative)
                    {
                        return Err(netting_input("invalid netting dirty strike schedule"));
                    }
                }
                AscotStrikeConvention::ParAccruedFunding {
                    accrued_cash_by_step,
                    recall_spread_bps,
                } => {
                    if *recall_penalty_bps != 0.0
                        || accrued_cash_by_step.len() != n
                        || !accrued_cash_by_step.iter().copied().all(f64::is_finite)
                        || !recall_spread_bps.is_finite()
                    {
                        return Err(netting_input("invalid netting accrual schedule"));
                    }
                }
            }
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    marks.sort_by(f64::total_cmp);
    marks.dedup();
    if config
        .training_paths
        .checked_add(config.evaluation_paths)
        .and_then(|count| count.checked_mul(times.len()))
        .and_then(|x| x.checked_mul(trades.len()))
        .is_none_or(|x| x > 4_000_000)
    {
        return Err(netting_input("netting path storage bound exceeded"));
    }
    if f.issuer_loadings.len() != issuers.len() || f.equity_loadings.len() != equities.len() {
        return Err(netting_input(
            "factor IDs must exactly cover the netting entities",
        ));
    }
    let issuer_names: Vec<_> = issuers.keys().copied().collect();
    let equity_names: Vec<_> = equities.keys().copied().collect();
    let issuer_indices: Vec<_> = trades
        .iter()
        .map(|t| issuer_names.binary_search(&t.issuer_id).unwrap())
        .collect();
    let equity_indices: Vec<_> = trades
        .iter()
        .map(|t| equity_names.binary_search(&t.equity_id).unwrap())
        .collect();
    let issuer_inputs = issuers
        .iter()
        .map(|(id, &i)| {
            Ok(HybridCbJointIssuer {
                prepared: trades[i].prepared,
                loadings: f
                    .issuer_loadings
                    .get(*id)
                    .ok_or(netting_input("missing issuer loading"))?
                    .clone(),
            })
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    let equity_inputs = equities
        .iter()
        .map(|(id, &i)| {
            Ok(HybridCbJointEquity {
                prepared: trades[i].prepared,
                issuer_index: issuer_indices[i],
                loadings: f
                    .equity_loadings
                    .get(*id)
                    .ok_or(netting_input("missing equity loading"))?
                    .clone(),
            })
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    let sampler = HybridCbJointSampler::new(
        &times,
        &f.rate_loadings,
        issuer_inputs,
        equity_inputs,
        HybridCbJointCounterparty {
            base_hazard: f.counterparty_base_hazard,
            mean_reversion: f.counterparty_mean_reversion,
            log_volatility: f.counterparty_log_volatility,
            loadings: f.counterparty_loadings.clone(),
        },
        config.seed,
    )
    .map_err(|_| netting_input("incompatible joint factors or prepared time grids"))?;
    let mark_indices: Vec<_> = marks
        .iter()
        .map(|t| times.binary_search_by(|x| x.total_cmp(t)).unwrap())
        .collect();
    let report_indices: Vec<_> = config
        .horizon_times
        .iter()
        .map(|t| marks.binary_search_by(|x| x.total_cmp(t)).unwrap())
        .collect();
    let contexts = trades
        .iter()
        .map(|t| {
            marks
                .iter()
                .map(|&time| {
                    if time >= *t.prepared.times().last().unwrap() {
                        return Ok(None);
                    }
                    let c = t.prepared.contract();
                    let rolled = ccb::resolve_contract(
                        c.spec.clone(),
                        &c.calendar,
                        c.valuation_date
                            .add_days((time * 365.0 + 1e-10).floor() as i32),
                        None,
                    )?;
                    let key = rolled.event_state_key(&rolled.calendar);
                    if let Some(slice) = t
                        .surface
                        .slices()
                        .iter()
                        .find(|s| s.value.horizon_time() == time)
                        && (slice.value.event_state_key() != &key
                            || slice.floor.event_state_key() != &key)
                    {
                        return Err(netting_input("surface live legal-state mismatch"));
                    }
                    netting_strike(t, config, time, 0.0)?;
                    Ok(Some(rolled))
                })
                .collect::<Result<Vec<_>, AscotXvaError>>()
        })
        .collect::<Result<Vec<_>, AscotXvaError>>()?;
    // Identical legal claims share inner CRNs as well as outer states, so an
    // offsetting pair cancels even with finite conditional-MC budgets.
    let trade_seed_indices = trades
        .iter()
        .map(|t| {
            let id = trades
                .iter()
                .filter(|u| {
                    u.issuer_id == t.issuer_id
                        && u.equity_id == t.equity_id
                        && u.prepared.contract() == t.prepared.contract()
                        && u.prepared.market() == t.prepared.market()
                        && u.prepared.model() == t.prepared.model()
                        && u.payoff == t.payoff
                })
                .map(|u| u.trade_id)
                .min()
                .unwrap();
            trade_ids
                .iter()
                .position(|candidate| *candidate == id)
                .unwrap()
        })
        .collect();
    let mut prepared = PreparedConvertibleNettingSetXva {
        trades: trades.to_vec(),
        config: config.clone(),
        times,
        mark_indices,
        report_indices,
        equity_indices,
        issuer_indices,
        trade_seed_indices,
        contexts,
        paths: Vec::new(),
        sampler: sampler.clone(),
        training_outer: (0..config.training_paths)
            .map(|p| sampler.sample_path(config.seed ^ 0x5452_4149_4e49_4e47, p))
            .collect::<Result<Vec<_>, _>>()?,
        cp_path_tangents: Vec::new(),
        policy: vec![vec![AscotBasis::zeros(); marks.len()]; trades.len()],
        policy_identified: vec![vec![[false; 3]; marks.len()]; trades.len()],
        actions: Vec::new(),
        credit_history: None,
    };
    let mut training = Vec::with_capacity(config.training_paths);
    let has_ascot = trades
        .iter()
        .any(|t| matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }));
    if has_ascot {
        for p in 0..config.training_paths {
            let outer = &prepared.training_outer[p];
            let rows = (0..trades.len())
                .map(|i| {
                    prepared.trade_path(
                        outer,
                        i,
                        p,
                        config.mark_mode,
                        NettingPolicySelection {
                            policy: None,
                            frozen: None,
                        },
                        &mut NettingQueries::default(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            training.push(rows);
        }
        for (i, t) in trades.iter().enumerate() {
            if !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
                continue;
            }
            let rows: Vec<_> = training.iter().map(|p| p[i].as_slice()).collect();
            (prepared.policy[i], prepared.policy_identified[i]) = fit_netting_policy(&rows)?;
        }
    }
    let evaluation_seed = config.seed ^ 0x4556_414c_5541_5445;
    for p in 0..config.evaluation_paths {
        let sampled = sampler.sample_path_with_tangents(
            evaluation_seed,
            p,
            &[ccb::HybridCbRiskDirection::CounterpartyBaseHazard],
        )?;
        prepared.cp_path_tangents.push(
            sampled
                .tangents
                .iter()
                .map(|node| node[0].counterparty_hazard_integral)
                .collect(),
        );
        let outer = sampled.points;
        let mut actions = Vec::new();
        for i in 0..trades.len() {
            let nodes = prepared.trade_path(
                &outer,
                i,
                p,
                config.mark_mode,
                NettingPolicySelection {
                    policy: Some(&prepared.policy[i]),
                    frozen: None,
                },
                &mut NettingQueries::default(),
            )?;
            actions.push(nodes.iter().map(|n| n.action).collect());
        }
        prepared.paths.push(outer);
        prepared.actions.push(actions);
    }
    Ok(prepared)
}

impl PreparedConvertibleNettingSetXva<'_> {
    fn mark(
        &self,
        view: &NettingTradeView<'_, '_>,
        k: usize,
        path: usize,
        mut state: HybridCbConditionalState,
        mode: ConvertibleNettingMarkMode,
        counts: &mut NettingQueries,
    ) -> Result<(f64, f64), AscotXvaError> {
        let t = view.trade;
        let contract = view.contexts[k]
            .as_ref()
            .ok_or(netting_input("query after settlement"))?;
        let key = contract.event_state_key(&contract.calendar);
        let slice = t
            .surface
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == state.horizon_time);
        let outside = slice.is_some_and(|s| {
            !s.value
                .tensor()
                .contains(state.log_spot, state.rate_z, state.hazard_y)
        });
        if outside {
            counts.outside += 1;
        }
        let direct = mode == ConvertibleNettingMarkMode::DirectConditionalAmc
            || (mode == ConvertibleNettingMarkMode::SurfaceWithConditionalFallback
                && (outside || slice.is_none()));
        if direct {
            let mut lsmc = self.config.conditional_lsmc;
            lsmc.seed = self.config.seed
                ^ 0x494e_4e45_525f_4352
                ^ (view.seed_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (path as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ (self.mark_indices[k] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
            counts.conditional += 1;
            let r = ccb::price_hybrid_amc_cb_conditioned(contract, t.prepared, state, None, &lsmc)?;
            return Ok((r.total_price, r.bond_floor));
        }
        let slice = slice.ok_or(netting_input("missing live surface horizon"))?;
        if outside {
            if self.config.domain_policy == HybridAscotDomainPolicy::Reject {
                return Err(netting_input("netting path left surface domain"));
            }
            let bounds = slice.value.tensor().bounds();
            state.log_spot = state.log_spot.clamp(bounds[0].0, bounds[0].1);
            state.rate_z = state.rate_z.clamp(bounds[1].0, bounds[1].1);
            state.hazard_y = state.hazard_y.clamp(bounds[2].0, bounds[2].1);
        }
        counts.surface += 1;
        if slice.event_side != HybridCbEventSide::PostEvent {
            return Err(netting_input("surface only supports post-event queries"));
        }
        Ok((
            slice.value.eval_value(state, &key)?,
            slice.floor.eval_value(state, &key)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn trade_path_for(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        view: &NettingTradeView<'_, '_>,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        policy: Option<&[AscotBasis]>,
        frozen: Option<&[NettingAction]>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        self.trade_path_for_with(
            outer,
            view,
            path,
            mode,
            NettingPolicySelection { policy, frozen },
            counts,
        )
    }

    fn trade_path_for_with(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        view: &NettingTradeView<'_, '_>,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        context: NettingPolicySelection<'_>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        let NettingPolicySelection { policy, frozen } = context;
        let t = view.trade;
        let c = t.prepared.contract();
        let maturity = *t.prepared.times().last().unwrap();
        let ascot = matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. });
        let issuer = view.issuer;
        let equity = view.equity;
        let mut alive = true;
        let mut paid_pv = 0.0;
        let mut payments = Vec::new();
        let mut nodes = Vec::with_capacity(self.mark_indices.len());
        let empty_cash = std::iter::empty::<f64>().sum::<f64>();
        let mut event_cash = std::collections::BTreeMap::<u64, f64>::new();
        for event in &c.event_book.events {
            if event.date > c.valuation_date {
                let time = (event.date - c.valuation_date) as f64 / 365.0;
                *event_cash.entry(time.to_bits()).or_insert(empty_cash) += event.cash_amount;
            }
        }
        let mut k = 0;
        for (j, point) in outer.iter().enumerate() {
            let time = self.times[j];
            let state = point.equity_states[equity];
            let mut settlement = 0.0;
            let mut forced = false;
            if alive && point.issuer_defaulted[issuer] {
                if !ascot {
                    let principal = c.outstanding_principal_after_events_at(if j == 0 {
                        0.0
                    } else {
                        self.times[j - 1]
                    });
                    let recovery = t
                        .prepared
                        .market()
                        .credit_recovery
                        .unwrap_or(c.spec.spec.default_terms.recovery_rate);
                    paid_pv += point.discount * principal * recovery;
                    payments.push(NettingPayment {
                        sim: j,
                        amount: principal * recovery,
                        exercise: false,
                        terminal: false,
                    });
                }
                alive = false;
            }
            let cash = if alive {
                event_cash
                    .get(&time.to_bits())
                    .copied()
                    .unwrap_or(empty_cash)
            } else {
                0.0
            };
            let date = c
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let conversion = if alive && c.conversion_is_available(date) {
                c.outstanding_principal_after_events_at(time) / c.current_conversion_price_on(date)
                    * state.log_spot.exp()
            } else {
                0.0
            };
            if alive && time >= maturity {
                let payoff = cash.max(conversion);
                settlement = if ascot {
                    (payoff - netting_strike(t, &self.config, time, cash)?).max(0.0)
                } else {
                    payoff
                };
                paid_pv += point.discount * settlement;
                payments.push(NettingPayment {
                    sim: j,
                    amount: settlement,
                    exercise: conversion > cash,
                    terminal: true,
                });
                alive = false;
                forced = true;
            } else if alive && !ascot {
                paid_pv += point.discount * cash;
                if cash != 0.0 {
                    payments.push(NettingPayment {
                        sim: j,
                        amount: cash,
                        exercise: false,
                        terminal: false,
                    });
                }
            }
            if k >= self.mark_indices.len() || j != self.mark_indices[k] {
                continue;
            }
            let [x, z, y] = [
                state.log_spot - t.prepared.market().spot.ln(),
                state.rate_z * 10.0,
                state.hazard_y,
            ];
            let basis = AscotBasis::from_row_slice(&[
                1.0,
                x,
                z,
                y,
                x * x,
                z * z,
                y * y,
                x * z,
                x * y,
                z * y,
            ]);
            let mut value = 0.0;
            let mut intrinsic = settlement;
            let mut action = NettingAction::Settled;
            if alive {
                let preset = frozen.map(|f| f[k]);
                let (cb, floor) = if preset == Some(NettingAction::Conversion) {
                    // The matched comparison freezes the underlying exercise decision too.
                    if ascot {
                        self.mark(view, k, path, state, mode, counts)?
                    } else {
                        (conversion, 0.0)
                    }
                } else {
                    self.mark(view, k, path, state, mode, counts)?
                };
                let cb = cb.max(conversion);
                intrinsic = if ascot {
                    (cb - netting_strike(t, &self.config, time, floor)?).max(0.0)
                } else {
                    0.0
                };
                let convert =
                    conversion > 0.0 && cb <= conversion + 64.0 * f64::EPSILON * cb.abs().max(1.0);
                action = preset.unwrap_or(if convert {
                    NettingAction::Conversion
                } else {
                    NettingAction::Live
                });
                if ascot && action == NettingAction::Live {
                    let continuation = if let Some(p) = policy {
                        hybrid_continuation(&p[k], &basis)?
                    } else {
                        intrinsic
                    };
                    if preset.is_none()
                        && policy.is_some()
                        && intrinsic > continuation + 64.0 * f64::EPSILON * intrinsic.max(1.0)
                    {
                        action = NettingAction::Recall;
                    }
                    value = continuation;
                } else if !ascot {
                    value = cb;
                }
                if action != NettingAction::Live {
                    settlement = if ascot { intrinsic } else { conversion };
                    paid_pv += point.discount * settlement;
                    payments.push(NettingPayment {
                        sim: j,
                        amount: settlement,
                        exercise: true,
                        terminal: false,
                    });
                    intrinsic = settlement;
                    value = 0.0;
                    alive = false;
                    forced = true;
                }
            }
            if !alive && !forced {
                intrinsic = 0.0;
            }
            if [value, paid_pv, intrinsic]
                .iter()
                .chain(basis.iter())
                .any(|v| !v.is_finite())
            {
                return Err(AscotXvaError::Numerical("netting unit claim overflow"));
            }
            nodes.push(NettingUnitNode {
                discount: point.discount,
                value,
                paid_pv,
                intrinsic,
                basis,
                action,
                payments: std::mem::take(&mut payments),
            });
            k += 1;
        }
        Ok(nodes)
    }

    fn trade_view(&self, i: usize) -> NettingTradeView<'_, '_> {
        NettingTradeView {
            trade: &self.trades[i],
            contexts: &self.contexts[i],
            equity: self.equity_indices[i],
            issuer: self.issuer_indices[i],
            seed_index: self.trade_seed_indices[i],
            policy_identified: Some(&self.policy_identified[i]),
            risk_patch_id: self.trades[i].trade_id,
        }
    }

    fn trade_path(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        trade: usize,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        context: NettingPolicySelection<'_>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        let NettingPolicySelection { policy, frozen } = context;
        self.trade_path_for(
            outer,
            &self.trade_view(trade),
            path,
            mode,
            policy,
            frozen,
            counts,
        )
    }

    /// Reuses the same unit paths and frozen actions for every ledger scenario.
    pub fn prepare_unit_claims(
        &self,
        mode: ConvertibleNettingMarkMode,
    ) -> Result<PreparedConvertibleXvaLedger<'_, '_>, AscotXvaError> {
        let mut counts = NettingQueries::default();
        let units = self
            .paths
            .iter()
            .enumerate()
            .map(|(p, outer)| {
                (0..self.trades.len())
                    .map(|i| {
                        self.trade_path(
                            outer,
                            i,
                            p,
                            mode,
                            NettingPolicySelection {
                                policy: Some(&self.policy[i]),
                                frozen: Some(&self.actions[p][i]),
                            },
                            &mut counts,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PreparedConvertibleXvaLedger {
            prepared: self,
            units,
            counts,
        })
    }

    pub fn evaluate(
        &self,
        mode: ConvertibleNettingMarkMode,
    ) -> Result<ConvertibleNettingSetXvaReport, AscotXvaError> {
        Ok(self
            .evaluate_risk(
                mode,
                &NettingXvaRiskConfig {
                    factors: Vec::new(),
                    scope: NettingXvaRiskScope::ConditionalUnitClaims,
                    include_trade_marginals: true,
                    include_removals: true,
                },
            )?
            .base)
    }

    pub fn evaluate_risk(
        &self,
        mode: ConvertibleNettingMarkMode,
        risk: &NettingXvaRiskConfig,
    ) -> Result<ConvertibleNettingSetXvaRiskReport, AscotXvaError> {
        self.prepare_unit_claims(mode)?.evaluate_risk(risk)
    }
}

/// Ephemeral unit-claim workspace. Notional bumps replay only the CSA, not pricing/training.
pub struct PreparedConvertibleXvaLedger<'p, 'a> {
    prepared: &'p PreparedConvertibleNettingSetXva<'a>,
    units: Vec<Vec<Vec<NettingUnitNode>>>,
    counts: NettingQueries,
}
#[derive(Clone, Copy, Default)]
struct NetCash {
    value: f64,
    paid_pv: f64,
}
#[derive(Clone)]
enum LedgerDirection {
    Face(usize),
    Factor(NettingXvaRiskFactor),
}
#[derive(Default)]
struct NettingLedgerResult {
    epe: Vec<f64>,
    ene: Vec<f64>,
    pfe: Vec<f64>,
    path_components: Vec<NettingXvaComponents>,
    components: NettingXvaComponents,
    derivatives: Vec<NettingXvaComponents>,
    derivative_se: Vec<Option<NettingXvaComponents>>,
    kink: Vec<bool>,
    standalone: f64,
    unsecured: f64,
    net_epe_time: f64,
    gross_epe_time: f64,
}

fn annuity_derivative(rate: f64, dt: f64) -> f64 {
    let x = rate * dt;
    if x > 700.0 {
        -1.0 / rate / rate
    } else if x.abs() < 1e-3 {
        dt * dt * (-0.5 + x / 3.0 - x * x / 8.0 + x.powi(3) / 30.0 - x.powi(4) / 144.0)
    } else {
        ((1.0 + x) * (-x).exp() - 1.0) / rate / rate
    }
}
fn component_se(paths: &[NettingXvaComponents]) -> Option<NettingXvaComponents> {
    if paths.len() < 4 || paths.len() % 2 != 0 {
        return None;
    }
    let mut moments = [PairMoments::default(); 6];
    for pair in paths.as_chunks::<2>().0 {
        for (m, value) in moments.iter_mut().zip(
            pair[0]
                .scaled(0.5)
                .combine(pair[1].scaled(0.5), |a, b| a + b)
                .components(),
        ) {
            m.push(value);
        }
    }
    Some(NettingXvaComponents::from_components(
        moments.map(|m| m.mean_se().1),
    ))
}

impl PreparedConvertibleXvaLedger<'_, '_> {
    fn notionals(&self) -> Vec<f64> {
        self.prepared
            .trades
            .iter()
            .map(|t| t.signed_face_notional)
            .collect()
    }
    fn net_cash(&self, notionals: &[f64]) -> Result<Vec<Vec<NetCash>>, AscotXvaError> {
        if notionals.len() != self.prepared.trades.len() || notionals.iter().any(|x| !x.is_finite())
        {
            return Err(netting_input("invalid ledger signed-face vector"));
        }
        let weights: Vec<_> = notionals
            .iter()
            .zip(&self.prepared.trades)
            .map(|(n, t)| n / t.prepared.contract().spec.spec.face_per_unit)
            .collect();
        self.units
            .iter()
            .map(|path| {
                (0..path[0].len())
                    .map(|k| {
                        let node = NetCash {
                            value: path.iter().zip(&weights).map(|(t, w)| w * t[k].value).sum(),
                            paid_pv: path
                                .iter()
                                .zip(&weights)
                                .map(|(t, w)| w * t[k].paid_pv)
                                .sum(),
                        };
                        if !node.value.is_finite() || !node.paid_pv.is_finite() {
                            return Err(AscotXvaError::Numerical("netted unit claim overflow"));
                        }
                        Ok(node)
                    })
                    .collect()
            })
            .collect()
    }

    /// Strong cached-unit finite-difference baseline, with the complete collateral replay.
    pub fn evaluate_components_with_notionals(
        &self,
        notionals: &[f64],
    ) -> Result<NettingXvaComponents, AscotXvaError> {
        Ok(self
            .ledger(&self.net_cash(notionals)?, notionals, None, &[], false)?
            .components)
    }

    pub fn evaluate_risk(
        &self,
        risk: &NettingXvaRiskConfig,
    ) -> Result<ConvertibleNettingSetXvaRiskReport, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        let p = self.prepared;
        if risk.factors.len() > 256 {
            return Err(netting_input("too many netting risk directions"));
        }
        for f in &risk.factors {
            if match f {
                F::LogSpot { equity_id } => !p.trades.iter().any(|t| t.equity_id == equity_id),
                F::EquityFlatVolatility { equity_id } => {
                    !p.trades.iter().any(|t| t.equity_id == equity_id)
                }
                F::IssuerParallelHazard { issuer_id } => {
                    !p.trades.iter().any(|t| t.issuer_id == issuer_id)
                }
                _ => false,
            } {
                return Err(netting_input("unknown risk entity ID"));
            }
        }
        let supported = |f: &F| {
            risk.scope != NettingXvaRiskScope::RecalibratedModel
                && matches!(
                    f,
                    F::CounterpartyBaseHazard
                        | F::OwnHazardRate
                        | F::BorrowFundingSpread
                        | F::LendFundingSpread
                        | F::ImFundingSpread
                )
        };
        // Spatial-only derivatives cannot identify root/fit/policy market risk; keep those unavailable.
        let include_allocations = risk.include_trade_marginals || risk.include_removals;
        let mut directions: Vec<_> = if include_allocations {
            (0..p.trades.len()).map(LedgerDirection::Face).collect()
        } else {
            Vec::new()
        };
        let offset = directions.len();
        directions.extend(
            risk.factors
                .iter()
                .filter(|f| supported(f))
                .cloned()
                .map(LedgerDirection::Factor),
        );
        if self
            .units
            .len()
            .checked_mul(directions.len())
            .is_none_or(|n| n > 2_000_000)
        {
            return Err(netting_input(
                "netting tangent workspace exceeds resource bound",
            ));
        }
        let notionals = self.notionals();
        let cash = self.net_cash(&notionals)?;
        let result = self.ledger(&cash, &notionals, None, &directions, true)?;
        let c = &p.config.csa;
        let homogeneous = [
            c.threshold_receive,
            c.threshold_post,
            c.mta_receive,
            c.mta_post,
            c.opening_vm_received,
            c.initial_margin_received,
            c.initial_margin_posted,
        ]
        .iter()
        .all(|x| *x == 0.0);
        let status = |kink: bool| {
            if kink {
                NettingXvaDerivativeStatus::AtKink
            } else if c.mta_receive > 0.0 || c.mta_post > 0.0 {
                NettingXvaDerivativeStatus::BranchLocalMta
            } else {
                NettingXvaDerivativeStatus::Smooth
            }
        };
        let mut allocations = Vec::new();
        let mut contributions = Vec::new();
        let mut sum_euler = NettingXvaComponents::default();
        for (i, t) in p.trades.iter().enumerate() {
            let derivative = if include_allocations {
                result.derivatives[i]
            } else {
                NettingXvaComponents::default()
            };
            let euler =
                (include_allocations && homogeneous).then(|| derivative.scaled(notionals[i]));
            let removal = if risk.include_removals {
                Some(
                    result.components.combine(
                        self.ledger(&cash, &notionals, Some(i), &[], false)?
                            .components,
                        |a, b| a - b,
                    ),
                )
            } else {
                None
            };
            if let Some(x) = euler {
                sum_euler = sum_euler.combine(x, |a, b| a + b);
            }
            if include_allocations {
                allocations.push(ConvertibleTradeXvaAllocation {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: notionals[i],
                    marginal_per_face: derivative,
                    euler,
                    removal,
                    status: status(result.kink[i]),
                });
            }
            // The legacy contribution has no optional removal field: only populate complete rows.
            if risk.include_removals {
                contributions.push(NettingTradeCvaContribution {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: notionals[i],
                    euler_cva: euler.map(|x| x.cva),
                    marginal_cva_per_face: derivative.cva,
                    removal_cva: removal.unwrap().cva,
                });
            }
        }
        let mut sensitivities = Vec::new();
        let mut d = offset;
        for f in &risk.factors {
            let (derivative, standard_error, mut derivative_status) = if supported(f) {
                let out = (
                    Some(result.derivatives[d]),
                    result.derivative_se[d],
                    status(result.kink[d]),
                );
                d += 1;
                out
            } else {
                (None, None, NettingXvaDerivativeStatus::Unavailable)
            };
            if derivative_status == NettingXvaDerivativeStatus::Smooth
                && match f {
                    F::CounterpartyBaseHazard => p.config.factors.counterparty_base_hazard == 0.0,
                    F::OwnHazardRate => p.config.factors.own_hazard_rate == 0.0,
                    F::BorrowFundingSpread => p.config.funding_borrow_spread == 0.0,
                    F::LendFundingSpread => p.config.funding_lend_spread == 0.0,
                    F::ImFundingSpread => p.config.im_funding_spread == 0.0,
                    _ => false,
                }
            {
                derivative_status = NettingXvaDerivativeStatus::OneSided;
            }
            sensitivities.push(NettingXvaSensitivity {
                factor: f.clone(),
                derivative,
                standard_error,
                status: derivative_status,
            });
        }
        let clean_value = cash
            .iter()
            .map(|path| (path[0].value + path[0].paid_pv) / cash.len() as f64)
            .sum();
        let x = result.components;
        let base = ConvertibleNettingSetXvaReport {
            as_of: p.trades[0].prepared.contract().valuation_date,
            currency: c.currency.clone(),
            netting_set_id: c.netting_set_id.into(),
            counterparty_id: c.counterparty_id.into(),
            own_entity_id: c.own_entity_id.into(),
            net_face_notional: notionals.iter().sum(),
            gross_face_notional: notionals.iter().map(|x| x.abs()).sum(),
            horizon_times: p.config.horizon_times[..p.config.exposure_horizon_count].to_vec(),
            expected_exposure: result.epe,
            expected_negative_exposure: result.ene,
            pfe_95: result.pfe,
            cva: x.cva,
            dva: x.dva,
            fca: x.fca,
            fba: x.fba,
            im_funding_cost: x.im_funding_cost,
            fva: x.fva,
            standalone_cva: result.standalone,
            uncollateralized_netting_cva: result.unsecured,
            cva_netting_benefit_ratio: (result.standalone > 0.0)
                .then(|| 1.0 - result.unsecured / result.standalone),
            uncollateralized_netting_ratio: (result.gross_epe_time > 0.0)
                .then(|| result.net_epe_time / result.gross_epe_time),
            trade_cva_contributions: contributions,
            surface_queries: self.counts.surface,
            conditional_amc_calls: self.counts.conditional,
            out_of_domain_count: self.counts.outside,
            cva_standard_error: component_se(&result.path_components).map(|x| x.cva),
        };
        let report = ConvertibleNettingSetXvaRiskReport {
            bilateral_xva: x.cva - x.dva,
            total_xva: base.total_xva(),
            all_in_value: clean_value - base.total_xva(),
            clean_value,
            base,
            scope: risk.scope,
            exercise_semantics: NettingXvaExerciseSemantics::FrozenActions,
            sensitivities,
            allocations,
            euler_residual: (homogeneous && include_allocations)
                .then(|| sum_euler.combine(x, |a, b| a - b)),
            work: NettingXvaRiskWork {
                ledger_sweeps: 1 + if risk.include_removals {
                    p.trades.len()
                } else {
                    0
                },
                direct_fallback_calls: self.counts.conditional,
                out_of_domain_queries: self.counts.outside,
                ..Default::default()
            },
            trade_bindings: p
                .trades
                .iter()
                .map(|t| ConvertibleNettingTradeBinding {
                    trade_id: t.trade_id.into(),
                    issuer_id: t.issuer_id.into(),
                    equity_id: t.equity_id.into(),
                    signed_face_notional: t.signed_face_notional,
                    contract: t.prepared.contract().clone(),
                    market: t.prepared.market().clone(),
                    model: *t.prepared.model(),
                    payoff: t.payoff.clone(),
                })
                .collect(),
        };
        report.validate()?;
        Ok(report)
    }

    // One primal VM history; every tangent follows precisely the same chosen branches.
    fn ledger(
        &self,
        cash: &[Vec<NetCash>],
        notionals: &[f64],
        removed: Option<usize>,
        directions: &[LedgerDirection],
        diagnostics: bool,
    ) -> Result<NettingLedgerResult, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        let p = self.prepared;
        let c = &p.config.csa;
        let f = p.config.factors;
        let n = p.config.exposure_horizon_count;
        let np = self.units.len() as f64;
        let mut r = NettingLedgerResult {
            epe: vec![0.0; n],
            ene: vec![0.0; n],
            pfe: vec![0.0; n],
            derivatives: vec![NettingXvaComponents::default(); directions.len()],
            kink: vec![false; directions.len()],
            ..Default::default()
        };
        let mut distributions = vec![Vec::new(); n];
        let mut derivative_paths = vec![Vec::with_capacity(self.units.len()); directions.len()];
        for (path_index, trades) in self.units.iter().enumerate() {
            let outer = &p.paths[path_index];
            let at = |i: usize| {
                let mut node = cash[path_index][i];
                if let Some(t) = removed {
                    let weight =
                        notionals[t] / p.trades[t].prepared.contract().spec.spec.face_per_unit;
                    node.value -= weight * trades[t][i].value;
                    node.paid_pv -= weight * trades[t][i].paid_pv;
                }
                node
            };
            let mut collateral = c.opening_vm_received;
            let mut dcollateral = vec![0.0; directions.len()];
            let mut hazard_tangent = vec![0.0; directions.len()];
            let mut previous_discount = 1.0;
            let mut alive = 1.0;
            let mut path = NettingXvaComponents::default();
            let mut tangents = vec![NettingXvaComponents::default(); directions.len()];
            let mut dv = vec![0.0; directions.len()];
            for k in 0..n {
                let i = p.report_indices[k];
                let sim = p.mark_indices[i];
                let df = outer[sim].discount;
                let value = at(i).value;
                collateral *= previous_discount / df;
                for d in &mut dcollateral {
                    *d *= previous_discount / df;
                }
                previous_discount = df;
                let target = c.coverage_receive * (value - c.threshold_receive).max(0.0)
                    - c.coverage_post * (-value - c.threshold_post).max(0.0);
                let transfer = target - collateral;
                let transfer_active = c.vm_enabled
                    && ((transfer > 0.0 && transfer >= c.mta_receive)
                        || (transfer < 0.0 && -transfer >= c.mta_post));
                // With zero directional MTAs the equality map is continuous: differentiate its target.
                let continuous_tie =
                    c.vm_enabled && transfer == 0.0 && c.mta_receive == 0.0 && c.mta_post == 0.0;
                if transfer_active {
                    collateral = target;
                }
                if diagnostics {
                    let positive = (value - collateral - c.initial_margin_received).max(0.0);
                    let negative = (-value + collateral - c.initial_margin_posted).max(0.0);
                    r.epe[k] += positive / np;
                    r.ene[k] += negative / np;
                    distributions[k].push(positive);
                }
                for (d, direction) in directions.iter().enumerate() {
                    dv[d] = match direction {
                        LedgerDirection::Face(t) => {
                            trades[*t][i].value
                                / p.trades[*t].prepared.contract().spec.spec.face_per_unit
                        }
                        _ => 0.0,
                    };
                }
                for (d, derivative) in dv.iter().enumerate() {
                    let dtar = (if value > c.threshold_receive {
                        c.coverage_receive
                    } else {
                        0.0
                    } + if value < -c.threshold_post {
                        c.coverage_post
                    } else {
                        0.0
                    }) * derivative;
                    if c.vm_enabled
                        && ((value == c.threshold_receive || value == -c.threshold_post)
                            && *derivative != 0.0
                            || ((transfer == c.mta_receive && c.mta_receive > 0.0)
                                || (-transfer == c.mta_post && c.mta_post > 0.0))
                                && dtar != dcollateral[d])
                    {
                        r.kink[d] = true;
                    }
                    if transfer_active || continuous_tie {
                        dcollateral[d] = dtar;
                    }
                }
                if k + 1 >= p.config.horizon_times.len() {
                    continue;
                }
                let end = p.mark_indices[p.report_indices[k + 1]];
                let dt = p.config.horizon_times[k + 1] - p.config.horizon_times[k];
                let rate = -(outer[end].discount / df).ln() / dt;
                let cp = outer[sim + 1..=end]
                    .iter()
                    .map(|p| p.counterparty_hazard_integral)
                    .sum::<f64>()
                    / dt;
                let cp_tangent = p.cp_path_tangents[path_index][sim + 1..=end]
                    .iter()
                    .sum::<f64>()
                    / dt;
                let gamma = cp + f.own_hazard_rate;
                let funding_annuity = annuity(rate + gamma, dt);
                let credit_rate = if c.margin_period_of_risk_steps > 0 {
                    gamma
                } else {
                    rate + gamma
                };
                let credit_annuity = annuity(credit_rate, dt);
                let j = p.report_indices[k + c.margin_period_of_risk_steps];
                let close_df = outer[p.mark_indices[j]].discount;
                // Discounted closeout conserves coupons/default/redemption paid inside MPoR.
                let close = close_df * at(j).value + (at(j).paid_pv - at(i).paid_pv);
                let bplus = close - collateral * df - close_df * c.initial_margin_received;
                let bminus = -close + collateral * df - close_df * c.initial_margin_posted;
                let eplus = bplus.max(0.0);
                let eminus = bminus.max(0.0);
                let credit_weight = alive * credit_annuity;
                let cp_weight = credit_weight * cp * (1.0 - f.counterparty_recovery);
                let own_weight = credit_weight * f.own_hazard_rate * (1.0 - f.own_recovery);
                path.cva += cp_weight * eplus;
                path.dva += own_weight * eminus;
                let reusable = collateral < 0.0 || c.received_vm_reusable;
                let funding = value - if reusable { collateral } else { 0.0 };
                let funding_weight = df * alive * funding_annuity;
                path.fca += funding_weight * funding.max(0.0) * p.config.funding_borrow_spread;
                path.fba += funding_weight * (-funding).max(0.0) * p.config.funding_lend_spread;
                path.im_funding_cost +=
                    funding_weight * c.initial_margin_posted * p.config.im_funding_spread;
                if diagnostics {
                    r.unsecured += cp_weight * close.max(0.0) / np;
                    for (t, notional) in trades.iter().zip(notionals).enumerate() {
                        let (nodes, face) = notional;
                        let w = face / p.trades[t].prepared.contract().spec.spec.face_per_unit;
                        r.standalone += cp_weight
                            * (w * (close_df * nodes[j].value + nodes[j].paid_pv
                                - nodes[i].paid_pv))
                                .max(0.0)
                            / np;
                        r.gross_epe_time += dt * (w * nodes[i].value).max(0.0) / np;
                    }
                    r.net_epe_time += dt * value.max(0.0) / np;
                }
                for (d, direction) in directions.iter().enumerate() {
                    let is = |f: F| matches!(direction, LedgerDirection::Factor(x) if *x == f);
                    let dcp = if is(F::CounterpartyBaseHazard) {
                        cp_tangent
                    } else {
                        0.0
                    };
                    let down = if is(F::OwnHazardRate) { 1.0 } else { 0.0 };
                    let dgamma = dcp + down;
                    let dweight = alive
                        * (annuity_derivative(credit_rate, dt) * dgamma
                            - credit_annuity * hazard_tangent[d]);
                    let dcp_weight =
                        (1.0 - f.counterparty_recovery) * (cp * dweight + credit_weight * dcp);
                    let down_weight = (1.0 - f.own_recovery)
                        * (f.own_hazard_rate * dweight + credit_weight * down);
                    let dclose = match direction {
                        LedgerDirection::Face(t) => {
                            (close_df * trades[*t][j].value
                                + (trades[*t][j].paid_pv - trades[*t][i].paid_pv))
                                / p.trades[*t].prepared.contract().spec.spec.face_per_unit
                        }
                        _ => 0.0,
                    };
                    let db = dclose - df * dcollateral[d];
                    let dfunding = dv[d] - if reusable { dcollateral[d] } else { 0.0 };
                    r.kink[d] |= ((bplus == 0.0 || bminus == 0.0) && db != 0.0)
                        || (funding == 0.0 && dfunding != 0.0)
                        || (!c.received_vm_reusable && collateral == 0.0 && dcollateral[d] != 0.0);
                    let dw = df
                        * alive
                        * (annuity_derivative(rate + gamma, dt) * dgamma
                            - funding_annuity * hazard_tangent[d]);
                    let x = &mut tangents[d];
                    x.cva += dcp_weight * eplus + cp_weight * if bplus > 0.0 { db } else { 0.0 };
                    x.dva +=
                        down_weight * eminus + own_weight * if bminus > 0.0 { -db } else { 0.0 };
                    x.fca += p.config.funding_borrow_spread
                        * (dw * funding.max(0.0)
                            + funding_weight * if funding > 0.0 { dfunding } else { 0.0 })
                        + if is(F::BorrowFundingSpread) {
                            funding_weight * funding.max(0.0)
                        } else {
                            0.0
                        };
                    x.fba += p.config.funding_lend_spread
                        * (dw * (-funding).max(0.0)
                            + funding_weight * if funding < 0.0 { -dfunding } else { 0.0 })
                        + if is(F::LendFundingSpread) {
                            funding_weight * (-funding).max(0.0)
                        } else {
                            0.0
                        };
                    x.im_funding_cost += c.initial_margin_posted
                        * (dw * p.config.im_funding_spread
                            + if is(F::ImFundingSpread) {
                                funding_weight
                            } else {
                                0.0
                            });
                    hazard_tangent[d] += dgamma * dt;
                }
                alive *= (-gamma * dt).exp();
                if [
                    collateral,
                    value,
                    cp,
                    rate,
                    credit_weight,
                    funding_weight,
                    eplus,
                    eminus,
                ]
                .iter()
                .any(|v| !v.is_finite())
                {
                    return Err(AscotXvaError::Numerical("netting ledger overflow"));
                }
            }
            path.finish();
            if !path.finite() {
                return Err(AscotXvaError::Numerical("netting path total overflow"));
            }
            r.components = r.components.combine(path.scaled(1.0 / np), |a, b| a + b);
            r.path_components.push(path);
            for (d, mut tangent) in tangents.into_iter().enumerate() {
                tangent.finish();
                if !tangent.finite() {
                    return Err(AscotXvaError::Numerical("netting derivative overflow"));
                }
                r.derivatives[d] = r.derivatives[d].combine(tangent.scaled(1.0 / np), |a, b| a + b);
                derivative_paths[d].push(tangent);
            }
        }
        // Derive totals after averaging, while retaining whole-path combinations for SEs.
        r.components.finish();
        for x in &mut r.derivatives {
            x.finish();
        }
        r.derivative_se = derivative_paths
            .iter()
            .map(|paths| component_se(paths))
            .collect();
        if diagnostics {
            for (k, samples) in distributions.iter_mut().enumerate() {
                samples.sort_by(f64::total_cmp);
                r.pfe[k] = samples[((0.95 * np).ceil() as usize)
                    .saturating_sub(1)
                    .min(samples.len() - 1)];
            }
        }
        if !r.components.finite()
            || !(r.components.cva - r.components.dva + r.components.fva).is_finite()
            || r.derivatives.iter().any(|x| !x.finite())
            || r.derivative_se.iter().flatten().any(|x| !x.finite())
            || [r.standalone, r.unsecured, r.net_epe_time, r.gross_epe_time]
                .iter()
                .chain(&r.epe)
                .chain(&r.ene)
                .chain(&r.pfe)
                .any(|v| !v.is_finite())
        {
            return Err(AscotXvaError::Numerical("netting report overflow"));
        }
        Ok(r)
    }
}

pub fn evaluate_convertible_netting_set_xva(
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    config: &ConvertibleNettingSetXvaConfig<'_>,
) -> Result<ConvertibleNettingSetXvaReport, AscotXvaError> {
    prepare_convertible_netting_set_xva(trades, config)?.evaluate(config.mark_mode)
}

// Dynamic margin uses the same frozen actions, legal cash and aggregate CSA for
// base and candidate. Static close-out buffers above retain their legacy meaning.
const MARGIN_LANES: usize = 80;
type MarginDual<const N: usize> = ql_ad::Dual<N>;
use ccb::SensitivityImScalar;

/// Local-state proxy units, not tenor/quote/regulatory SIMM risk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleImFactor {
    EquityLogSpot(String),
    DomesticRateState,
    IssuerLogHazard(String),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleImFundingConvention {
    LeftFrozenNominal,
    AccruingOisAccount,
}
#[derive(Clone, Debug)]
pub struct ConvertibleImAccountTerms<'a> {
    pub opening_balance: f64,
    pub multiplier: f64,
    pub threshold: f64,
    pub addon: f64,
    pub minimum_transfer: f64,
    pub call_times: &'a [f64],
    /// OIS remuneration until this explicit return node, including after maturity.
    pub release_time: f64,
}
#[derive(Clone, Debug)]
pub enum ConvertibleCapitalRule<'a> {
    /// Exogenous economic capital, not SA-CCR or a retained-earnings BSDE.
    ExposureProxy {
        exposure_multiplier: f64,
        posted_im_multiplier: f64,
        floor: f64,
    },
    Profile(&'a [f64]),
}
#[derive(Clone, Debug)]
pub struct ConvertibleAscotRiskPatch<'a> {
    pub trade_id: &'a str,
    /// Actual ASCOT continuation, not max(CB-floor,0). Must match its scalar mark.
    pub slice: &'a ccb::HybridCbChebyshevSlice3D,
}
#[derive(Clone, Debug)]
pub struct ConvertibleMarginCapitalConfig<'a> {
    pub im_model: &'a ccb::CheckedSensitivityImModel,
    /// Same order as im_model.factors(); shocks/MPoR are already in its weights.
    pub factor_mapping: &'a [ConvertibleImFactor],
    pub posted: ConvertibleImAccountTerms<'a>,
    pub received: ConvertibleImAccountTerms<'a>,
    pub funding_convention: ConvertibleImFundingConvention,
    /// Net of OIS account remuneration. Stops at first CP/own default.
    pub im_funding_spread: f64,
    pub capital: ConvertibleCapitalRule<'a>,
    pub capital_cost_rate: f64,
    pub ascot_risk_patches: &'a [ConvertibleAscotRiskPatch<'a>],
}
#[derive(Clone, Debug)]
struct OwnedImTerms {
    opening: f64,
    multiplier: f64,
    threshold: f64,
    addon: f64,
    mta: f64,
    calls: Vec<bool>,
    release: usize,
}
#[derive(Clone, Debug)]
struct OwnedMarginConfig {
    model: ccb::CheckedSensitivityImModel,
    mapping: Vec<ConvertibleImFactor>,
    posted: OwnedImTerms,
    received: OwnedImTerms,
    funding: ConvertibleImFundingConvention,
    im_spread: f64,
    capital_cost: f64,
    capital_proxy: Option<[f64; 3]>,
    capital_profile: Vec<f64>,
    patches: Vec<(String, ccb::HybridCbChebyshevSlice3D)>,
    state_fd_steps: Option<[f64; 3]>,
    state_fd_hessian: bool,
    responses: Vec<OwnedParameterResponse>,
    order3: bool,
    settlement_cash: Vec<OwnedSettlementCash>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleMarginRiskValues {
    pub xva: NettingXvaComponents,
    pub kva: f64,
    pub clean_value: f64,
}
impl ConvertibleMarginRiskValues {
    pub fn total_cost(self) -> f64 {
        self.xva.cva - self.xva.dva + self.xva.fva + self.kva
    }
    pub fn all_in_value(self) -> f64 {
        self.clean_value - self.total_cost()
    }
    /// [CVA,DVA,FCA,FBA,MVA,FVA,KVA,clean,total cost,all-in].
    pub fn components(self) -> [f64; 10] {
        let c = self.xva.components();
        [
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            self.kva,
            self.clean_value,
            self.total_cost(),
            self.all_in_value(),
        ]
    }
    fn from_array(x: [f64; 10]) -> Self {
        Self {
            xva: NettingXvaComponents::from_components([x[0], x[1], x[2], x[3], x[4], x[5]]),
            kva: x[6],
            clean_value: x[7],
        }
    }
    fn scaled(self, x: f64) -> Self {
        Self::from_array(self.components().map(|v| v * x))
    }
    fn divided(self, x: f64) -> Self {
        Self::from_array(self.components().map(|v| v / x))
    }
    fn difference(self, b: Self) -> Self {
        let a = self.components();
        let b = b.components();
        Self::from_array(std::array::from_fn(|i| a[i] - b[i]))
    }
    fn valid(self) -> bool {
        self.xva.valid_identity() && self.components().iter().all(|x| x.is_finite())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarginSensitivity {
    pub factor: NettingXvaRiskFactor,
    pub derivative: Option<ConvertibleMarginRiskValues>,
    /// Paired SE of each complete component, in `components()` order; not signed identities.
    pub standard_error: Option<[f64; 10]>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarginAllocation {
    pub trade_id: String,
    pub signed_face_notional: f64,
    pub marginal_per_face: ConvertibleMarginRiskValues,
    pub euler: Option<ConvertibleMarginRiskValues>,
    pub removal: Option<ConvertibleMarginRiskValues>,
    pub status: NettingXvaDerivativeStatus,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConvertibleMarginWork {
    pub value_gradient_hessian_queries: usize,
    pub scalar_queries: usize,
    pub new_outer_paths: usize,
    pub incumbent_queries: usize,
    pub ledger_sweeps: usize,
    pub bumped_full_evaluations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNettingSetMarginRiskReport {
    pub xva_risk: ConvertibleNettingSetXvaRiskReport,
    pub mva: f64,
    pub kva: f64,
    pub total_cost: f64,
    pub all_in_value: f64,
    pub expected_posted_im: Vec<f64>,
    pub expected_received_im: Vec<f64>,
    pub expected_capital: Vec<f64>,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub allocations: Vec<ConvertibleMarginAllocation>,
    pub standard_error: Option<[f64; 10]>,
    pub work: ConvertibleMarginWork,
}
impl ConvertibleNettingSetMarginRiskReport {
    pub fn values(&self) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues {
            xva: self.xva_risk.base.components(),
            kva: self.kva,
            clean_value: self.xva_risk.clean_value,
        }
    }
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        self.xva_risk.validate()?;
        let n = self.xva_risk.base.horizon_times.len();
        if !self.values().valid()
            || !nonnegative(self.kva)
            || !netting_identity(self.mva, &[self.xva_risk.base.im_funding_cost])
            || !netting_identity(self.total_cost, &[self.xva_risk.total_xva, self.kva])
            || !netting_identity(
                self.all_in_value,
                &[self.xva_risk.clean_value, -self.total_cost],
            )
            || [
                &self.expected_posted_im,
                &self.expected_received_im,
                &self.expected_capital,
            ]
            .iter()
            .any(|x| x.len() != n || x.iter().any(|v| !nonnegative(*v)))
            || self.sensitivities.len() != self.xva_risk.sensitivities.len()
            || self.allocations.len() != self.xva_risk.allocations.len()
            || self
                .standard_error
                .is_some_and(|s| s.iter().any(|v| !nonnegative(*v)))
        {
            return Err(netting_input("invalid dynamic margin/capital report"));
        }
        for (a, b) in self.sensitivities.iter().zip(&self.xva_risk.sensitivities) {
            if a.factor != b.factor
                || a.status != b.status
                || a.derivative.map(|d| d.xva) != b.derivative
                || a.standard_error.map(|e| {
                    NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                }) != b.standard_error
                || a.derivative.is_some_and(|v| !v.valid())
                || a.standard_error
                    .is_some_and(|v| v.iter().any(|x| !nonnegative(*x)))
                || (a.derivative.is_none() && a.standard_error.is_some())
            {
                return Err(netting_input("inconsistent margin sensitivity channel"));
            }
        }
        for (a, b) in self.allocations.iter().zip(&self.xva_risk.allocations) {
            if a.trade_id != b.trade_id
                || a.signed_face_notional != b.signed_face_notional
                || a.status != b.status
                || a.marginal_per_face.xva != b.marginal_per_face
                || a.euler.map(|v| v.xva) != b.euler
                || a.removal.map(|v| v.xva) != b.removal
                || !a.marginal_per_face.valid()
                || a.euler.is_some_and(|v| !v.valid())
                || a.removal.is_some_and(|v| !v.valid())
            {
                return Err(netting_input("inconsistent margin allocation channel"));
            }
            if let Some(e) = a.euler
                && !e
                    .components()
                    .into_iter()
                    .zip(
                        a.marginal_per_face
                            .scaled(a.signed_face_notional)
                            .components(),
                    )
                    .all(|(x, y)| netting_identity(x, &[y]))
            {
                return Err(netting_input("invalid margin Euler identity"));
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct LedgerNode<T: SensitivityImScalar> {
    value: T,
    paid: T,
    factors: Vec<T>,
    cash_second: Vec<[f64; 2]>,
    factor_second: Vec<Vec<f64>>,
    kink: bool,
}
type MarginNode<const N: usize> = LedgerNode<MarginDual<N>>;
impl<T: SensitivityImScalar> LedgerNode<T> {
    fn zero(n: usize) -> Self {
        Self {
            value: T::zero(),
            paid: T::zero(),
            factors: vec![T::zero(); n],
            cash_second: Vec::new(),
            factor_second: Vec::new(),
            kink: false,
        }
    }
    fn add_scaled(&mut self, other: &Self, weight: T) {
        self.kink |=
            other.kink && (weight.val() != 0.0 || (0..T::LANES).any(|i| weight.first(i) != 0.0));
        if self.cash_second.len() < other.cash_second.len() {
            self.cash_second.resize(other.cash_second.len(), [0.0; 2]);
        }
        for (a, b) in self.cash_second.iter_mut().zip(&other.cash_second) {
            for i in 0..2 {
                a[i] += b[i] * weight.val();
            }
        }
        if self.factor_second.len() < other.factor_second.len() {
            self.factor_second
                .resize(other.factor_second.len(), vec![0.0; self.factors.len()]);
        }
        for (a, b) in self.factor_second.iter_mut().zip(&other.factor_second) {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b * weight.val();
            }
        }
        self.value += other.value * weight;
        self.paid += other.paid * weight;
        for (a, b) in self.factors.iter_mut().zip(&other.factors) {
            *a += *b * weight;
        }
    }
}
#[derive(Clone)]
struct MarginPathLaw {
    tangents: Vec<Vec<ccb::HybridCbPathTangents>>,
}
#[derive(Clone)]
struct LedgerRun<T: SensitivityImScalar> {
    paths: Vec<[T; 10]>,
    profiles: [Vec<f64>; 5], // posted, received, capital, positive, negative
    pfe: Vec<f64>,
    vm: Vec<f64>,
    vm_transfer: Vec<f64>,
    kink: bool,
}
type MarginRun<const N: usize> = LedgerRun<MarginDual<N>>;
impl<T: SensitivityImScalar> LedgerRun<T> {
    fn mean(&self) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
            self.paths
                .iter()
                .map(|p| p[i].val() / self.paths.len() as f64)
                .sum()
        }))
    }
    fn derivative(&self, lane: usize) -> ConvertibleMarginRiskValues {
        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
            self.paths
                .iter()
                .map(|p| p[i].first(lane) / self.paths.len() as f64)
                .sum()
        }))
    }
    fn se(&self, lane: Option<usize>) -> Option<[f64; 10]> {
        paired_margin_se(
            &self
                .paths
                .iter()
                .map(|p| p.map(|x| lane.map_or(x.val(), |d| x.first(d))))
                .collect::<Vec<_>>(),
        )
    }
}
fn paired_margin_se(paths: &[[f64; 10]]) -> Option<[f64; 10]> {
    if paths.len() < 4 || paths.len() % 2 != 0 {
        return None;
    }
    let mut moments = [PairMoments::default(); 10];
    for pair in paths.as_chunks::<2>().0 {
        for i in 0..10 {
            moments[i].push(0.5 * pair[0][i] + 0.5 * pair[1][i]);
        }
    }
    Some(moments.map(|m| m.mean_se().1))
}
fn margin_annuity<T: SensitivityImScalar>(x: T, dt: f64) -> T {
    let v = x.val();
    if T::ORDER == 0 {
        return T::from_f64(annuity(v, dt));
    }
    let slope = annuity_derivative(v, dt);
    let curvature = if (v * dt).abs() < 0.05 {
        let mut term = dt * dt * dt;
        let mut sum = term / 3.0;
        for k in 1..18 {
            term *= -v * dt / k as f64;
            sum += term / (k + 3) as f64;
        }
        sum
    } else {
        ((2.0 * annuity(v, dt) - 2.0 * dt * (-v * dt).exp()) / v - dt * dt * (-v * dt).exp()) / v
    };
    T::jet(
        annuity(v, dt),
        |i| slope * x.first(i),
        |i, j| slope * x.second(i, j) + curvature * x.first(i) * x.first(j),
    )
}
fn margin_active<T: SensitivityImScalar>(x: T) -> bool {
    (0..T::LANES).any(|i| {
        x.first(i) != 0.0 || (T::ORDER == 2 && (0..T::LANES).any(|j| x.second(i, j) != 0.0))
    })
}
fn margin_positive<T: SensitivityImScalar>(x: T, kink: &mut bool) -> T {
    if x.val() == 0.0 && margin_active(x) {
        *kink = true;
    }
    if x.val() > 0.0 { x } else { T::zero() }
}
fn with_score<T: SensitivityImScalar>(
    value: T,
    law: &MarginPathLaw,
    node: usize,
    slots: &[Option<usize>],
) -> T {
    let score = |i: usize| {
        slots
            .get(i)
            .copied()
            .flatten()
            .map_or(0.0, |s| law.tangents[node][s].issuer_default_score)
    };
    T::jet(
        value.val(),
        |i| value.first(i) + value.val() * score(i),
        |i, j| value.second(i, j) + value.first(i) * score(j) + value.first(j) * score(i),
    )
}

impl OwnedMarginConfig {
    fn new(
        p: &PreparedConvertibleNettingSetXva<'_>,
        c: &ConvertibleMarginCapitalConfig<'_>,
    ) -> Result<Self, AscotXvaError> {
        let times = p.config.horizon_times;
        if c.factor_mapping.len() != c.im_model.factors().len()
            || c.factor_mapping
                .iter()
                .enumerate()
                .any(|(i, f)| c.factor_mapping[..i].contains(f))
            || !nonnegative(c.im_funding_spread)
            || !nonnegative(c.capital_cost_rate)
            || p.config.mark_mode != ConvertibleNettingMarkMode::SurfaceOnly
            || p.config.domain_policy != HybridAscotDomainPolicy::Reject
        {
            return Err(netting_input(
                "dynamic IM requires unique mapped factors and unclamped surface marks",
            ));
        }
        for f in c.factor_mapping {
            if match f {
                ConvertibleImFactor::EquityLogSpot(id) => {
                    !p.trades.iter().any(|t| t.equity_id == id)
                }
                ConvertibleImFactor::IssuerLogHazard(id) => {
                    !p.trades.iter().any(|t| t.issuer_id == id)
                }
                ConvertibleImFactor::DomesticRateState => false,
            } {
                return Err(netting_input("unknown IM risk-factor entity"));
            }
        }
        let terms = |t: &ConvertibleImAccountTerms<'_>| -> Result<OwnedImTerms, AscotXvaError> {
            if [
                t.opening_balance,
                t.multiplier,
                t.threshold,
                t.addon,
                t.minimum_transfer,
            ]
            .iter()
            .any(|x| !nonnegative(*x))
                || t.call_times.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(netting_input("invalid IM account terms"));
            }
            let release = times
                .iter()
                .position(|x| *x == t.release_time)
                .ok_or(netting_input(
                    "IM release requires a prepared reporting node",
                ))?;
            if release > p.config.exposure_horizon_count.min(times.len() - 1) {
                return Err(netting_input("IM release lies beyond the funded horizon"));
            }
            let mut calls = vec![false; times.len()];
            for time in t.call_times {
                let k = times
                    .iter()
                    .position(|x| x == time)
                    .ok_or(netting_input("IM call requires a prepared reporting node"))?;
                if k >= release {
                    return Err(netting_input("IM calls must precede release"));
                }
                calls[k] = true;
            }
            Ok(OwnedImTerms {
                opening: t.opening_balance,
                multiplier: t.multiplier,
                threshold: t.threshold,
                addon: t.addon,
                mta: t.minimum_transfer,
                calls,
                release,
            })
        };
        let (capital_proxy, capital_profile) = match &c.capital {
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier,
                posted_im_multiplier,
                floor,
            } => {
                let a = [*exposure_multiplier, *posted_im_multiplier, *floor];
                if a.iter().any(|x| !nonnegative(*x)) {
                    return Err(netting_input("invalid exogenous capital proxy"));
                }
                (Some(a), Vec::new())
            }
            ConvertibleCapitalRule::Profile(v) => {
                if v.len() != times.len() || v.iter().any(|x| !nonnegative(*x)) {
                    return Err(netting_input("invalid capital profile"));
                }
                (None, v.to_vec())
            }
        };
        let mut keys = std::collections::BTreeSet::new();
        for patch in c.ascot_risk_patches {
            if !p.trades.iter().any(|t| t.trade_id == patch.trade_id)
                || !keys.insert((patch.trade_id, patch.slice.horizon_time().to_bits()))
                || patch.slice.tensor().degrees().contains(&0)
            {
                return Err(netting_input("invalid ASCOT continuation risk patch"));
            }
        }
        Ok(Self {
            model: c.im_model.clone(),
            mapping: c.factor_mapping.to_vec(),
            posted: terms(&c.posted)?,
            received: terms(&c.received)?,
            funding: c.funding_convention,
            im_spread: c.im_funding_spread,
            capital_cost: c.capital_cost_rate,
            capital_proxy,
            capital_profile,
            state_fd_steps: None,
            state_fd_hessian: false,
            responses: Vec::new(),
            order3: false,
            settlement_cash: Vec::new(),
            patches: c
                .ascot_risk_patches
                .iter()
                .map(|p| (p.trade_id.to_owned(), p.slice.clone()))
                .collect(),
        })
    }
    fn homogeneous(&self, c: &ConvertibleNettingSetCsaConfig<'_>) -> bool {
        self.model.is_homogeneous()
            && [&self.posted, &self.received].iter().all(|t| {
                [t.opening, t.threshold, t.addon, t.mta]
                    .iter()
                    .all(|x| *x == 0.0)
            })
            && self.capital_proxy.is_some_and(|x| x[2] == 0.0)
            && [
                c.threshold_receive,
                c.threshold_post,
                c.mta_receive,
                c.mta_post,
                c.opening_vm_received,
            ]
            .iter()
            .all(|x| *x == 0.0)
    }
}
fn margin_parameter<T: SensitivityImScalar>(
    value: f64,
    risk: &NettingXvaRiskConfig,
    factor: NettingXvaRiskFactor,
) -> T {
    T::jet(
        value,
        |i| {
            if risk.scope != NettingXvaRiskScope::RecalibratedModel
                && risk.factors.get(i) == Some(&factor)
            {
                1.0
            } else {
                0.0
            }
        },
        |_, _| 0.0,
    )
}
fn margin_account<T: SensitivityImScalar>(
    account: &mut T,
    terms: &OwnedImTerms,
    raw: T,
    k: usize,
    kink: &mut bool,
) {
    if k >= terms.release {
        *account = T::zero();
    } else if terms.calls[k] {
        let target = margin_positive(raw * terms.multiplier - terms.threshold, kink) + terms.addon;
        let transfer = target - *account;
        if transfer.val().abs() == terms.mta && terms.mta > 0.0 && margin_active(transfer) {
            *kink = true;
        }
        if transfer.val().abs() >= terms.mta {
            *account = target;
        }
    }
}
impl PreparedConvertibleNettingSetXva<'_> {
    fn run_margin<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        diagnostics: bool,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        self.run_margin_impl_with(
            tape,
            cfg,
            risk,
            laws,
            slots,
            MarginRunOptions {
                diagnostics,
                path_offset: 0,
                cross: None,
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn run_margin_impl<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        diagnostics: bool,
        path_offset: usize,
        cross: Option<&cross_factor::CrossFactorLedgerPath<T>>,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        self.run_margin_impl_with(
            tape,
            cfg,
            risk,
            laws,
            slots,
            MarginRunOptions {
                diagnostics,
                path_offset,
                cross,
            },
        )
    }

    fn run_margin_impl_with<T: SensitivityImScalar>(
        &self,
        tape: &[Vec<LedgerNode<T>>],
        cfg: &OwnedMarginConfig,
        risk: &NettingXvaRiskConfig,
        laws: &[MarginPathLaw],
        slots: &[Option<usize>],
        context: MarginRunOptions<'_, T>,
    ) -> Result<LedgerRun<T>, AscotXvaError> {
        let MarginRunOptions {
            diagnostics,
            path_offset,
            cross,
        } = context;
        use NettingXvaRiskFactor as F;
        let c = &self.config.csa;
        let f = self.config.factors;
        let n = self.config.exposure_horizon_count;
        let np = tape.len() as f64;
        let mut out = LedgerRun {
            paths: Vec::with_capacity(tape.len()),
            profiles: std::array::from_fn(|_| vec![0.0; n]),
            pfe: vec![0.0; n],
            vm: vec![0.0; n],
            vm_transfer: vec![0.0; n],
            kink: false,
        };
        let mut distributions = vec![Vec::new(); n];
        let own: T = margin_parameter(f.own_hazard_rate, risk, F::OwnHazardRate);
        let borrow: T = margin_parameter(
            self.config.funding_borrow_spread,
            risk,
            F::BorrowFundingSpread,
        );
        let lend: T = margin_parameter(self.config.funding_lend_spread, risk, F::LendFundingSpread);
        let im_spread: T = margin_parameter(cfg.im_spread, risk, F::ImFundingSpread);
        let capital_cost: T = margin_parameter(cfg.capital_cost, risk, F::CapitalCostRate);
        for (p, tape) in tape.iter().enumerate() {
            out.kink |= tape.iter().any(|node| node.kink);
            let p = p + path_offset;
            let empty_law = MarginPathLaw {
                tangents: Vec::new(),
            };
            let law = laws.get(p).unwrap_or(&empty_law);
            let outer = &self.paths[p];
            let scored = |value: T, horizon: usize| {
                cross.map_or_else(
                    || with_score(value, law, horizon, slots),
                    |c| value * c.likelihood[horizon],
                )
            };
            let discount = |node: usize| {
                if let Some(c) = cross {
                    return c.discounts[node];
                }
                let slope = |i: usize| {
                    slots
                        .get(i)
                        .copied()
                        .flatten()
                        .map_or(0.0, |s| law.tangents[node][s].log_discount)
                };
                let v = outer[node].discount;
                T::jet(v, |i| v * slope(i), |i, j| v * slope(i) * slope(j))
            };
            let mut collateral = T::from_f64(c.opening_vm_received);
            let mut posted = T::from_f64(cfg.posted.opening);
            let mut received = T::from_f64(cfg.received.opening);
            let mut previous_discount = T::from_f64(1.0);
            let mut survival = T::from_f64(1.0);
            let mut totals = [T::zero(); 10];
            totals[7] = tape[0].value + tape[0].paid;
            for k in 0..n {
                let i = self.report_indices[k];
                let sim = self.mark_indices[i];
                let df = discount(sim);
                let growth = previous_discount / df;
                collateral *= growth;
                posted *= growth;
                received *= growth;
                previous_discount = df;
                let node = &tape[i];
                let thresholds = self
                    .credit_history
                    .as_ref()
                    .map_or([c.threshold_receive, c.threshold_post], |h| {
                        h.thresholds[p][k]
                    });
                out.kink |= self.credit_history.as_ref().is_some_and(|h| h.kink[p]);
                let target = margin_positive(node.value - thresholds[0], &mut out.kink)
                    * c.coverage_receive
                    - margin_positive(-node.value - thresholds[1], &mut out.kink) * c.coverage_post;
                let transfer = target - collateral;
                let before_call = collateral;
                if c.vm_enabled {
                    if ((transfer.val() == c.mta_receive && c.mta_receive > 0.0)
                        || (-transfer.val() == c.mta_post && c.mta_post > 0.0))
                        && margin_active(transfer)
                    {
                        out.kink = true;
                    }
                    if (transfer.val() > 0.0 && transfer.val() >= c.mta_receive)
                        || (transfer.val() < 0.0 && -transfer.val() >= c.mta_post)
                        || (transfer.val() == 0.0 && c.mta_receive == 0.0 && c.mta_post == 0.0)
                    {
                        collateral = target;
                    }
                }
                out.vm[k] += collateral.val() / np;
                out.vm_transfer[k] += (collateral.val() - before_call.val()) / np;
                let raw = cfg
                    .model
                    .evaluate_netted(&node.factors)
                    .map_err(netting_input)?;
                if raw.status == ccb::SensitivityImStatus::AtKink
                    && node.factors.iter().any(|x| margin_active(*x))
                {
                    out.kink = true;
                }
                margin_account(&mut posted, &cfg.posted, raw.margin, k, &mut out.kink);
                margin_account(&mut received, &cfg.received, raw.margin, k, &mut out.kink);
                let positive = margin_positive(node.value - collateral - received, &mut out.kink);
                let negative = margin_positive(-node.value + collateral - posted, &mut out.kink);
                let capital = if let Some(a) = cfg.capital_proxy {
                    positive * a[0] + posted * a[1] + a[2]
                } else {
                    T::from_f64(cfg.capital_profile[k])
                };
                for (j, x) in [posted, received, capital, positive, negative]
                    .into_iter()
                    .enumerate()
                {
                    out.profiles[j][k] += x.val() / np;
                }
                if diagnostics {
                    distributions[k].push(positive.val());
                }
                if k + 1 >= self.config.horizon_times.len() {
                    continue;
                }
                let end = self.mark_indices[self.report_indices[k + 1]];
                let dt = self.config.horizon_times[k + 1] - self.config.horizon_times[k];
                let rate = -(discount(end) / df).ln() / dt;
                let cp = T::jet(
                    outer[sim + 1..=end]
                        .iter()
                        .map(|x| x.counterparty_hazard_integral)
                        .sum::<f64>()
                        / dt,
                    |d| {
                        slots.get(d).copied().flatten().map_or(0.0, |slot| {
                            law.tangents[sim + 1..=end]
                                .iter()
                                .map(|x| x[slot].counterparty_hazard_integral)
                                .sum::<f64>()
                                / dt
                        })
                    },
                    |_, _| 0.0,
                );
                let gamma = cp + own;
                let j = self.report_indices[k + c.margin_period_of_risk_steps];
                let close_sim = self.mark_indices[j];
                let close = discount(close_sim) * tape[j].value + tape[j].paid - node.paid;
                // IM is frozen at default, OIS-remunerated to fixed close-out: D_j I_j = D_k I_k.
                let eplus = margin_positive(close - df * (collateral + received), &mut out.kink);
                let eminus = margin_positive(-close + df * (collateral - posted), &mut out.kink);
                let credit_rate = if c.margin_period_of_risk_steps > 0 {
                    gamma
                } else {
                    rate + gamma
                };
                let credit_weight = survival * margin_annuity(credit_rate, dt);
                let horizon = close_sim.max(end);
                totals[0] += scored(
                    credit_weight * cp * (1.0 - f.counterparty_recovery) * eplus,
                    horizon,
                );
                totals[1] += scored(
                    credit_weight * own * (1.0 - f.own_recovery) * eminus,
                    horizon,
                );
                let reusable = if collateral.val() < 0.0 || c.received_vm_reusable {
                    collateral
                } else {
                    T::zero()
                };
                let funding = node.value - reusable;
                let weight = df * survival * margin_annuity(rate + gamma, dt);
                totals[2] += scored(
                    weight * borrow * margin_positive(funding, &mut out.kink),
                    end,
                );
                totals[3] += scored(
                    weight * lend * margin_positive(-funding, &mut out.kink),
                    end,
                );
                let im_weight = if cfg.funding == ConvertibleImFundingConvention::AccruingOisAccount
                {
                    df * survival * margin_annuity(gamma, dt)
                } else {
                    weight
                };
                totals[4] += scored(im_weight * im_spread * posted, end);
                totals[6] += scored(weight * capital_cost * capital, end);
                survival *= (-gamma * dt).exp();
            }
            totals[5] = totals[2] - totals[3] + totals[4];
            totals[8] = totals[0] - totals[1] + totals[5] + totals[6];
            totals[9] = totals[7] - totals[8];
            if totals.iter().any(|x| !x.finite()) {
                return Err(AscotXvaError::Numerical("dynamic margin ledger overflow"));
            }
            out.paths.push(totals);
        }
        if diagnostics {
            for (k, x) in distributions.iter_mut().enumerate() {
                x.sort_by(f64::total_cmp);
                out.pfe[k] = x[((0.95 * np).ceil() as usize)
                    .saturating_sub(1)
                    .min(x.len() - 1)];
            }
        }
        if out.profiles.iter().flatten().any(|x| !nonnegative(*x)) {
            return Err(AscotXvaError::Numerical("dynamic margin profile overflow"));
        }
        Ok(out)
    }
}

fn polynomial_ascot_jet(coeff: &AscotBasis, basis: &AscotBasis) -> ccb::ChebyshevJet3D {
    let v = coeff.dot(basis);
    if v < 0.0 {
        return ccb::ChebyshevJet3D::default();
    }
    let [x, z, y] = [basis[1], basis[2], basis[3]];
    ccb::ChebyshevJet3D {
        value: v,
        gradient: [
            coeff[1] + 2.0 * coeff[4] * x + coeff[7] * z + coeff[8] * y,
            10.0 * (coeff[2] + 2.0 * coeff[5] * z + coeff[7] * x + coeff[9] * y),
            coeff[3] + 2.0 * coeff[6] * y + coeff[8] * x + coeff[9] * z,
        ],
        hessian_upper: [
            2.0 * coeff[4],
            10.0 * coeff[7],
            coeff[8],
            200.0 * coeff[5],
            10.0 * coeff[9],
            2.0 * coeff[6],
        ],
    }
}
fn checked_margin_jet(
    j: ccb::HybridCb3DValueGradientHessian,
    kink: &mut bool,
) -> Result<ccb::ChebyshevJet3D, AscotXvaError> {
    *kink |= j.branch == ccb::HybridCbGradientBranch::Tie;
    if j.identified_axes.contains(&false) {
        return Err(netting_input(
            "unidentified sensitivity axis: prepare a local conditioned/backend risk patch",
        ));
    }
    Ok(ccb::ChebyshevJet3D {
        value: j.value,
        gradient: j.gradient,
        hessian_upper: j.hessian_upper,
    })
}
impl PreparedConvertibleNettingSetXva<'_> {
    fn margin_jet(
        &self,
        view: &NettingTradeView<'_, '_>,
        context: MarginQuery<'_>,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<ccb::ChebyshevJet3D, AscotXvaError> {
        let MarginQuery { k, state, node } = context;
        if node.action != NettingAction::Live {
            return Ok(ccb::ChebyshevJet3D::default());
        }
        let key = view.contexts[k]
            .as_ref()
            .ok_or(netting_input("missing margin legal context"))?
            .event_state_key(&view.trade.prepared.contract().calendar);
        let ascot = matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. });
        let has_patch = cfg
            .patches
            .iter()
            .any(|(id, s)| id == view.risk_patch_id && s.horizon_time() == state.horizon_time);
        if ascot
            && !has_patch
            && view
                .policy_identified
                .is_none_or(|axes| axes[k].contains(&false))
        {
            return Err(netting_input(
                "ASCOT continuation regression has unidentified axes; supply a checked backend patch",
            ));
        }
        if let Some(steps) = cfg.state_fd_steps {
            let mut evaluate = |q: [f64; 3]| -> Result<f64, AscotXvaError> {
                let state = HybridCbConditionalState {
                    log_spot: q[0],
                    rate_z: q[1],
                    hazard_y: q[2],
                    ..state
                };
                work.scalar_queries += 1;
                if matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
                    if let Some((_, patch)) = cfg.patches.iter().find(|(id, s)| {
                        id == view.risk_patch_id && s.horizon_time() == state.horizon_time
                    }) {
                        return Ok(patch.eval_value(state, &key)?);
                    }
                    if state.horizon_time == 0.0 {
                        return Err(netting_input(
                            "ASCOT scalar FD requires a root pricing patch",
                        ));
                    }
                    let x = q[0] - view.trade.prepared.market().spot.ln();
                    let z = 10.0 * q[1];
                    let y = q[2];
                    return hybrid_continuation(
                        &policy[k],
                        &AscotBasis::from_row_slice(&[
                            1.0,
                            x,
                            z,
                            y,
                            x * x,
                            z * z,
                            y * y,
                            x * z,
                            x * y,
                            z * y,
                        ]),
                    );
                }
                let slice = view
                    .trade
                    .surface
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == state.horizon_time)
                    .ok_or(netting_input("missing scalar FD horizon"))?;
                if slice.value.tensor().degrees().contains(&0) {
                    return Err(netting_input("scalar FD cannot identify collapsed axes"));
                }
                Ok(slice.value.eval_value(state, &key)?)
            };
            let q = [state.log_spot, state.rate_z, state.hazard_y];
            let value = evaluate(q)?;
            if has_patch && !netting_near(value, node.value) {
                return Err(netting_input(
                    "ASCOT risk patch differs from actual continuation mark",
                ));
            }
            let mut jet = ccb::ChebyshevJet3D {
                value,
                ..Default::default()
            };
            for a in 0..3 {
                let mut up = q;
                let mut dn = q;
                up[a] += steps[a];
                dn[a] -= steps[a];
                let u = evaluate(up)?;
                let d = evaluate(dn)?;
                jet.gradient[a] = (u - d) / (2.0 * steps[a]);
                jet.hessian_upper[[0, 3, 5][a]] = (u - 2.0 * value + d) / (steps[a] * steps[a]);
            }
            // Valuation/notional IM needs six shifted scalar queries, not the
            // twelve extra mixed-Hessian queries required by path-law Greeks.
            if cfg.state_fd_hessian {
                for (index, a, b) in [(1, 0, 1), (2, 0, 2), (4, 1, 2)] {
                    let mut sum = 0.0;
                    for sa in [-1.0, 1.0] {
                        for sb in [-1.0, 1.0] {
                            let mut p = q;
                            p[a] += sa * steps[a];
                            p[b] += sb * steps[b];
                            sum += sa * sb * evaluate(p)?;
                        }
                    }
                    jet.hessian_upper[index] = sum / (4.0 * steps[a] * steps[b]);
                }
            }
            return Ok(jet);
        }
        if matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
            if let Some((_, patch)) = cfg
                .patches
                .iter()
                .find(|(id, s)| id == view.risk_patch_id && s.horizon_time() == state.horizon_time)
            {
                work.value_gradient_hessian_queries += 1;
                let jet =
                    checked_margin_jet(patch.eval_value_gradient_hessian(state, &key)?, kink)?;
                if !netting_near(jet.value, node.value) {
                    return Err(netting_input(
                        "ASCOT risk patch differs from actual continuation mark",
                    ));
                }
                return Ok(jet);
            }
            work.value_gradient_hessian_queries += 1;
            *kink |= policy[k].dot(&node.basis) == 0.0;
            return Ok(polynomial_ascot_jet(&policy[k], &node.basis));
        }
        let slice = view
            .trade
            .surface
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == state.horizon_time)
            .ok_or(netting_input("missing margin surface horizon"))?;
        work.value_gradient_hessian_queries += 1;
        checked_margin_jet(slice.value.eval_value_gradient_hessian(state, &key)?, kink)
    }

    #[allow(clippy::too_many_arguments)]
    fn margin_spatial_jet(
        &self,
        view: &NettingTradeView<'_, '_>,
        k: usize,
        state: HybridCbConditionalState,
        node: &NettingUnitNode,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<(ccb::ChebyshevJet3D, [f64; 10]), AscotXvaError> {
        self.margin_spatial_jet_with(
            view,
            MarginQuery { k, state, node },
            policy,
            cfg,
            work,
            kink,
        )
    }

    fn margin_spatial_jet_with(
        &self,
        view: &NettingTradeView<'_, '_>,
        context: MarginQuery<'_>,
        policy: &[AscotBasis],
        cfg: &OwnedMarginConfig,
        work: &mut ConvertibleMarginWork,
        kink: &mut bool,
    ) -> Result<(ccb::ChebyshevJet3D, [f64; 10]), AscotXvaError> {
        let MarginQuery { k, state, node } = context;
        if cfg.order3 && node.action == NettingAction::Live {
            let ascot = matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. });
            let patch = if ascot {
                cfg.patches
                    .iter()
                    .find(|(id, s)| {
                        id == view.risk_patch_id && s.horizon_time() == state.horizon_time
                    })
                    .map(|(_, s)| s)
            } else {
                view.trade
                    .surface
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == state.horizon_time)
                    .map(|s| &s.value)
            };
            if let Some(patch) = patch {
                let key = view.contexts[k]
                    .as_ref()
                    .ok_or(netting_input("missing margin legal context"))?
                    .event_state_key(&view.trade.prepared.contract().calendar);
                let j = patch.eval_jet3_clenshaw(state, &key)?;
                work.value_gradient_hessian_queries += 1;
                let jet = checked_margin_jet(
                    ccb::HybridCb3DValueGradientHessian {
                        value: j.jet.value,
                        gradient: j.jet.gradient,
                        hessian_upper: j.jet.hessian_upper,
                        branch: j.branch,
                        identified_axes: j.identified_axes,
                    },
                    kink,
                )?;
                if ascot && !netting_near(jet.value, node.value) {
                    return Err(netting_input(
                        "ASCOT risk patch differs from actual continuation mark",
                    ));
                }
                return Ok((jet, j.jet.third_upper));
            }
        }
        Ok((
            self.margin_jet(
                view,
                MarginQuery { k, state, node },
                policy,
                cfg,
                work,
                kink,
            )?,
            [0.0; 10],
        ))
    }

    fn margin_unit_path<const N: usize>(
        &self,
        view: &NettingTradeView<'_, '_>,
        p: usize,
        policy: &[AscotBasis],
        frozen: Option<&[NettingAction]>,
        cfg: &OwnedMarginConfig,
        context: MarginPathRisk<'_>,
    ) -> Result<Vec<MarginNode<N>>, AscotXvaError> {
        let MarginPathRisk { law, slots, work } = context;
        let mut queries = NettingQueries::default();
        let nodes = self.trade_path_for(
            &self.paths[p],
            view,
            p,
            ConvertibleNettingMarkMode::SurfaceOnly,
            Some(policy),
            frozen,
            &mut queries,
        )?;
        work.scalar_queries += queries.surface;
        if queries.outside != 0 || queries.conditional != 0 {
            return Err(netting_input(
                "dynamic margin does not admit clamped/direct risk fallbacks",
            ));
        }
        let mut result = Vec::with_capacity(nodes.len());
        let mut paid = MarginDual::<N>::default();
        let mut paid_second = vec![0.0; slots.len()];
        let supplied = cfg
            .settlement_cash
            .iter()
            .find(|t| t.binding.trade_id == view.trade.trade_id);
        let rows = supplied.map(|t| t.paths[p].as_slice()).unwrap_or(&[]);
        let mut payment_ordinal = 0;
        let mut consumed = 0;
        for (k, node) in nodes.iter().enumerate() {
            let sim = self.mark_indices[k];
            let state = self.paths[p][sim].equity_states[view.equity];
            let mut kink = slots
                .iter()
                .flatten()
                .any(|slot| law.tangents[sim][*slot].at_dividend_kink);
            let (jet, third) = self.margin_spatial_jet_with(
                view,
                MarginQuery { k, state, node },
                policy,
                cfg,
                work,
                &mut kink,
            )?;
            let mut gradient_second = vec![[0.0; 3]; slots.len()];
            let mut value = MarginDual::<N>::from_value(node.value);
            let mut cash_second = vec![[0.0; 2]; slots.len()];
            let mut grad = jet.gradient.map(MarginDual::<N>::from_value);
            let h = jet.hessian_upper;
            let matrix = [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]];
            for (d, slot) in slots.iter().enumerate() {
                if let Some(slot) = slot {
                    let q = law.tangents[sim][*slot].equity_coordinates[view.equity];
                    value.d[d] = (0..3).map(|a| jet.gradient[a] * q[a]).sum();
                    cash_second[d][0] = (0..3)
                        .map(|a| (0..3).map(|b| matrix[a][b] * q[a] * q[b]).sum::<f64>())
                        .sum::<f64>()
                        + jet.gradient[0]
                            * law.tangents[sim][*slot].equity_log_spot_second[view.equity];
                    for a in 0..3 {
                        grad[a].d[d] = (0..3).map(|b| matrix[a][b] * q[b]).sum();
                        if cfg.order3 {
                            gradient_second[d][a] = (0..3)
                                .map(|b| {
                                    (0..3)
                                        .map(|c| third_entry(third, a, b, c) * q[b] * q[c])
                                        .sum::<f64>()
                                })
                                .sum::<f64>()
                                + matrix[a][0]
                                    * law.tangents[sim][*slot].equity_log_spot_second[view.equity];
                        }
                    }
                }
            }
            for response in cfg.responses.iter().filter(|r| {
                r.trade_id == view.trade.trade_id && r.patch.horizon_time() == state.horizon_time
            }) {
                if node.action != NettingAction::Live {
                    continue;
                }
                let key = view.contexts[k]
                    .as_ref()
                    .ok_or(netting_input("response has no live legal context"))?
                    .event_state_key(&view.trade.prepared.contract().calendar);
                work.value_gradient_hessian_queries += 1;
                let r = response.patch.evaluate(state, &key)?;
                value.d[response.lane] += r.value;
                for a in 0..3 {
                    grad[a].d[response.lane] += r.gradient[a];
                }
            }
            for payment in &node.payments {
                kink |= payment.exercise && payment.amount == 0.0;
                let point = &self.paths[p][payment.sim];
                let state = point.equity_states[view.equity];
                let supplied_cash = rows.iter().find(|r| r.payment_ordinal == payment_ordinal);
                if let Some(row) = supplied_cash {
                    validate_cash_payment(view, payment, node.action, payment_ordinal, row)?;
                    consumed += 1;
                }
                payment_ordinal += 1;
                if payment.exercise
                    && !payment.terminal
                    && supplied_cash.is_none()
                    && cfg
                        .responses
                        .iter()
                        .any(|r| r.trade_id == view.trade.trade_id)
                {
                    return Err(netting_input(
                        "parameter-responsive early settlement requires checked cash responses",
                    ));
                }
                let mut gradient = [0.0; 3];
                let mut cash_hessian = [0.0; 6];
                if payment.exercise && payment.amount > 0.0 && supplied_cash.is_none() {
                    let c = view.trade.prepared.contract();
                    let date = c
                        .valuation_date
                        .add_days((state.horizon_time * 365.0 + 1e-10).floor() as i32);
                    let parity = c.outstanding_principal_after_events_at(state.horizon_time)
                        / c.current_conversion_price_on(date)
                        * state.log_spot.exp();
                    gradient[0] = parity;
                    cash_hessian[0] = parity;
                    if !payment.terminal
                        && matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. })
                    {
                        let slice = view
                            .trade
                            .surface
                            .slices()
                            .iter()
                            .find(|s| s.value.horizon_time() == state.horizon_time)
                            .ok_or(netting_input("missing ASCOT settlement risk horizon"))?;
                        let key = view.contexts[k]
                            .as_ref()
                            .ok_or(netting_input("missing settlement context"))?
                            .event_state_key(&c.calendar);
                        work.value_gradient_hessian_queries += 1;
                        let cb = checked_margin_jet(
                            slice.value.eval_value_gradient_hessian(state, &key)?,
                            &mut kink,
                        )?;
                        if parity <= cb.value {
                            cash_hessian = cb.hessian_upper;
                        }
                        gradient = if parity > cb.value {
                            [parity, 0.0, 0.0]
                        } else {
                            cb.gradient
                        };
                        if let ConvertibleExposurePayoff::Ascot {
                            strike_convention: AscotStrikeConvention::ModeledFloorPlusFee,
                            ..
                        } = view.trade.payoff
                        {
                            work.value_gradient_hessian_queries += 1;
                            let floor = checked_margin_jet(
                                slice.floor.eval_value_gradient_hessian(state, &key)?,
                                &mut kink,
                            )?;
                            for a in 0..3 {
                                gradient[a] -= floor.gradient[a];
                            }
                            for a in 0..6 {
                                cash_hessian[a] -= floor.hessian_upper[a];
                            }
                        }
                    }
                }
                if let Some(row) = supplied_cash {
                    gradient = row.spatial_gradient;
                    cash_hessian = row.spatial_hessian_upper;
                    kink |= row.status != RiskChannelStatus::Smooth;
                }
                let mut cash = MarginDual::<N>::from_value(point.discount * payment.amount);
                for (d, slot) in slots.iter().enumerate() {
                    if let Some(slot) = slot {
                        let t = &law.tangents[payment.sim][*slot];
                        let q = t.equity_coordinates[view.equity];
                        let h = cash_hessian;
                        let h = [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]];
                        paid_second[d] += point.discount
                            * ((0..3)
                                .map(|a| (0..3).map(|b| h[a][b] * q[a] * q[b]).sum::<f64>())
                                .sum::<f64>()
                                + gradient[0] * t.equity_log_spot_second[view.equity]
                                + 2.0
                                    * t.log_discount
                                    * (0..3).map(|a| gradient[a] * q[a]).sum::<f64>()
                                + payment.amount * t.log_discount * t.log_discount);
                        cash.d[d] = point.discount
                            * ((0..3)
                                .map(|a| gradient[a] * t.equity_coordinates[view.equity][a])
                                .sum::<f64>()
                                + payment.amount * t.log_discount);
                    }
                }
                if let Some(row) = supplied_cash {
                    for t in &row.parameter_tangents {
                        let lane = cfg
                            .responses
                            .iter()
                            .find(|r| r.trade_id == view.trade.trade_id && r.factor == t.factor)
                            .map(|r| r.lane)
                            .ok_or(netting_input("cash factor has no requested response"))?;
                        cash.d[lane] += point.discount * t.fixed_state_partial;
                    }
                }
                paid += cash;
            }
            if !netting_near(paid.val, node.paid_pv) {
                return Err(AscotXvaError::Numerical(
                    "margin cash tape differs from legal settlement",
                ));
            }
            let factors = cfg
                .mapping
                .iter()
                .map(|f| match f {
                    ConvertibleImFactor::EquityLogSpot(id) if id == view.trade.equity_id => grad[0],
                    ConvertibleImFactor::DomesticRateState => grad[1],
                    ConvertibleImFactor::IssuerLogHazard(id) if id == view.trade.issuer_id => {
                        grad[2]
                    }
                    _ => MarginDual::<N>::default(),
                })
                .collect();
            let factor_second = if cfg.order3 {
                gradient_second
                    .iter()
                    .map(|g| {
                        cfg.mapping
                            .iter()
                            .map(|f| match f {
                                ConvertibleImFactor::EquityLogSpot(id)
                                    if id == view.trade.equity_id =>
                                {
                                    g[0]
                                }
                                ConvertibleImFactor::DomesticRateState => g[1],
                                ConvertibleImFactor::IssuerLogHazard(id)
                                    if id == view.trade.issuer_id =>
                                {
                                    g[2]
                                }
                                _ => 0.0,
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (d, v) in paid_second.iter().enumerate() {
                cash_second[d][1] = *v;
            }
            result.push(MarginNode {
                value,
                paid,
                factors,
                cash_second,
                factor_second,
                kink,
            });
        }
        if consumed != rows.len() {
            return Err(netting_input("extra settlement cash rows"));
        }
        Ok(result)
    }
}

/// Immutable owner-bound cache. No incumbent unit tapes or collateral histories
/// are consulted by warm quotes: only aggregate cash/risk and original accounts.
pub struct PreparedConvertibleNettingSetMarginCache<'p, 'a> {
    owner: &'p PreparedConvertibleNettingSetXva<'a>,
    data: MarginCacheData,
}

// Value-only quotes retain the same ledger without eighty unused tangent lanes.
enum MarginCacheData {
    ValueOnly(MarginCache<0>),
    Risk(MarginCache<MARGIN_LANES>),
}
struct MarginCache<const N: usize> {
    config: OwnedMarginConfig,
    risk: NettingXvaRiskConfig,
    laws: Vec<MarginPathLaw>,
    slots: Vec<Option<usize>>,
    supported: Vec<bool>,
    tape: Vec<Vec<MarginNode<N>>>,
    path_results: Vec<[MarginDual<N>; 10]>,
    report: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
}
impl PreparedConvertibleNettingSetMarginCache<'_, '_> {
    pub fn report(&self) -> &std::sync::Arc<ConvertibleNettingSetMarginRiskReport> {
        match &self.data {
            MarginCacheData::ValueOnly(cache) => &cache.report,
            MarginCacheData::Risk(cache) => &cache.report,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaReport {
    pub base: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    pub candidate_trade_id: String,
    /// This is an additive signed face, including existing-trade face changes/removals.
    pub candidate_signed_face: f64,
    pub augmented: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub expected_posted_im_change: Vec<f64>,
    pub expected_received_im_change: Vec<f64>,
    pub expected_capital_change: Vec<f64>,
    pub expected_exposure_change: Vec<f64>,
    pub expected_negative_exposure_change: Vec<f64>,
    pub standard_error: Option<[f64; 10]>,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub work: ConvertibleMarginWork,
}

impl<'a> PreparedConvertibleNettingSetXva<'a> {
    pub fn prepare_margin_cache<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        self.prepare_margin_cache_impl(margin_capital, risk, None)
    }

    /// Strong numerical oracle: same cached scenarios/policy, all live risk marks
    /// rebuilt from scalar state differences. Not a production market bump Greek.
    pub fn prepare_margin_cache_with_state_fd<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        steps: [f64; 3],
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        if steps.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(netting_input("invalid state FD steps"));
        }
        self.prepare_margin_cache_impl(margin_capital, risk, Some(steps))
    }

    fn prepare_margin_cache_impl<'p>(
        &'p self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        state_fd_steps: Option<[f64; 3]>,
    ) -> Result<PreparedConvertibleNettingSetMarginCache<'p, 'a>, AscotXvaError> {
        let data =
            if risk.factors.is_empty() && !risk.include_trade_marginals && !risk.include_removals {
                MarginCacheData::ValueOnly(self.prepare_margin_cache_lanes(
                    margin_capital,
                    risk,
                    state_fd_steps,
                )?)
            } else {
                MarginCacheData::Risk(self.prepare_margin_cache_lanes(
                    margin_capital,
                    risk,
                    state_fd_steps,
                )?)
            };
        Ok(PreparedConvertibleNettingSetMarginCache { owner: self, data })
    }

    fn prepare_margin_cache_lanes<const N: usize>(
        &self,
        margin_capital: &ConvertibleMarginCapitalConfig<'_>,
        risk: &NettingXvaRiskConfig,
        state_fd_steps: Option<[f64; 3]>,
    ) -> Result<MarginCache<N>, AscotXvaError> {
        use NettingXvaRiskFactor as F;
        use ccb::HybridCbRiskDirection as D;
        let mut cfg = OwnedMarginConfig::new(self, margin_capital)?;
        cfg.state_fd_steps = state_fd_steps;
        cfg.state_fd_hessian = risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw
            && risk.factors.iter().any(|f| {
                matches!(
                    f,
                    F::LogSpot { .. }
                        | F::EquityFlatVolatility { .. }
                        | F::DomesticParallelZeroRate
                        | F::IssuerParallelHazard { .. }
                )
            });
        let allocations = risk.include_trade_marginals || risk.include_removals;
        let nlanes = risk.factors.len() + if allocations { self.trades.len() } else { 0 };
        let storage = self
            .paths
            .len()
            .checked_mul(self.mark_indices.len())
            .and_then(|x| x.checked_mul(cfg.mapping.len() + 2))
            .and_then(|x| x.checked_mul(N + 1));
        let total_storage = storage.and_then(|n| {
            n.checked_mul(if risk.include_removals {
                self.trades.len() + 2
            } else {
                3
            })
        });
        if nlanes > N
            || total_storage.is_none_or(|x| x > 32_000_000)
            || risk
                .factors
                .iter()
                .enumerate()
                .any(|(i, f)| risk.factors[..i].contains(f))
        {
            return Err(netting_input(
                "margin risk workspace/unique direction limit exceeded",
            ));
        }
        let mut directions = Vec::new();
        let mut slots = Vec::new();
        let mut supported = Vec::new();
        for factor in &risk.factors {
            let mut available = risk.scope != NettingXvaRiskScope::RecalibratedModel;
            let direction = match factor {
                F::LogSpot { equity_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.equity_id == equity_id)
                        .ok_or(netting_input("unknown equity risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::InitialLogSpot {
                        equity_index: self.equity_indices[i],
                    })
                }
                F::EquityFlatVolatility { equity_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.equity_id == equity_id)
                        .ok_or(netting_input("unknown equity volatility risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::EquityFlatVolatility {
                        equity_index: self.equity_indices[i],
                    })
                }
                F::IssuerParallelHazard { issuer_id } => {
                    let i = self
                        .trades
                        .iter()
                        .position(|t| t.issuer_id == issuer_id)
                        .ok_or(netting_input("unknown issuer risk ID"))?;
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw
                        && !self.trades[i].prepared.survival_scales().contains(&0.0);
                    Some(D::IssuerParallelHazard {
                        issuer_index: self.issuer_indices[i],
                    })
                }
                F::DomesticParallelZeroRate => {
                    available &= risk.scope == NettingXvaRiskScope::FrozenSurfacePathLaw;
                    Some(D::DomesticParallelZeroRate)
                }
                F::CounterpartyBaseHazard => Some(D::CounterpartyBaseHazard),
                _ => None,
            };
            supported.push(available);
            slots.push(if available {
                direction.map(|d| {
                    let index = directions.len();
                    directions.push(d);
                    index
                })
            } else {
                None
            });
        }
        if self
            .paths
            .len()
            .checked_mul(self.times.len())
            .and_then(|x| x.checked_mul(directions.len()))
            .and_then(|x| x.checked_mul(self.config.factors.equity_loadings.len() * 3 + 5))
            .is_none_or(|x| x > 32_000_000)
        {
            return Err(netting_input(
                "margin path-law tangent workspace exceeds resource limit",
            ));
        }
        let mut work = ConvertibleMarginWork::default();
        let laws = if directions.is_empty() {
            (0..self.paths.len())
                .map(|_| MarginPathLaw {
                    tangents: Vec::new(),
                })
                .collect()
        } else {
            work.new_outer_paths = self.paths.len();
            (0..self.paths.len())
                .map(|p| {
                    self.sampler
                        .sample_path_with_tangents(
                            self.config.seed ^ 0x4556_414c_5541_5445,
                            p,
                            &directions,
                        )
                        .map(|s| MarginPathLaw {
                            tangents: s.tangents,
                        })
                        .map_err(AscotXvaError::from)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut tape = vec![
            vec![MarginNode::<N>::zero(cfg.mapping.len()); self.mark_indices.len()];
            self.paths.len()
        ];
        let mut retained = Vec::new();
        let mut standalone = 0.0;
        for (i, t) in self.trades.iter().enumerate() {
            let mut weight = MarginDual::<N>::from_value(
                t.signed_face_notional / t.prepared.contract().spec.spec.face_per_unit,
            );
            if allocations {
                weight.d[risk.factors.len() + i] =
                    1.0 / t.prepared.contract().spec.spec.face_per_unit;
            }
            let units = (0..self.paths.len())
                .map(|p| {
                    self.margin_unit_path(
                        &self.trade_view(i),
                        p,
                        &self.policy[i],
                        Some(&self.actions[p][i]),
                        &cfg,
                        MarginPathRisk {
                            law: &laws[p],
                            slots: &slots,
                            work: &mut work,
                        },
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            standalone += self.unsecured_margin_cost(&units, weight.val);
            for (path, unit) in tape.iter_mut().zip(&units) {
                for (node, u) in path.iter_mut().zip(unit) {
                    node.add_scaled(u, weight);
                }
            }
            if risk.include_removals {
                retained.push(units);
            }
        }
        work.incumbent_queries = work.value_gradient_hessian_queries + work.scalar_queries;
        let run = self.run_margin(&tape, &cfg, risk, &laws, &slots, true)?;
        work.ledger_sweeps += 1;
        let mean = run.mean();
        let status = if run.kink {
            NettingXvaDerivativeStatus::AtKink
        } else if self.config.csa.mta_receive > 0.0
            || self.config.csa.mta_post > 0.0
            || cfg.posted.mta > 0.0
            || cfg.received.mta > 0.0
        {
            NettingXvaDerivativeStatus::BranchLocalMta
        } else {
            NettingXvaDerivativeStatus::Smooth
        };
        let homogeneous = cfg.homogeneous(&self.config.csa);
        let mut rows = Vec::new();
        let mut contributions = Vec::new();
        for (i, t) in self.trades.iter().enumerate() {
            if !allocations {
                break;
            }
            let marginal = run.derivative(risk.factors.len() + i);
            let removal = if risk.include_removals {
                let mut removed = tape.clone();
                let weight = MarginDual::<N>::from_value(
                    -t.signed_face_notional / t.prepared.contract().spec.spec.face_per_unit,
                );
                for (path, unit) in removed.iter_mut().zip(&retained[i]) {
                    for (node, u) in path.iter_mut().zip(unit) {
                        node.add_scaled(u, weight);
                    }
                }
                let r = self.run_margin(&removed, &cfg, risk, &laws, &slots, false)?;
                work.ledger_sweeps += 1;
                Some(mean.difference(r.mean()))
            } else {
                None
            };
            let euler = homogeneous.then(|| marginal.scaled(t.signed_face_notional));
            rows.push(ConvertibleMarginAllocation {
                trade_id: t.trade_id.into(),
                signed_face_notional: t.signed_face_notional,
                marginal_per_face: marginal,
                euler,
                removal,
                status,
            });
            if let Some(removal) = removal {
                contributions.push(NettingTradeCvaContribution {
                    trade_id: t.trade_id.into(),
                    signed_face_notional: t.signed_face_notional,
                    marginal_cva_per_face: marginal.xva.cva,
                    euler_cva: euler.map(|x| x.xva.cva),
                    removal_cva: removal.xva.cva,
                });
            }
        }
        let sensitivities = risk
            .factors
            .iter()
            .enumerate()
            .map(|(d, f)| {
                let mut status = if supported[d] {
                    status
                } else {
                    NettingXvaDerivativeStatus::Unavailable
                };
                if status == NettingXvaDerivativeStatus::Smooth
                    && match f {
                        F::CounterpartyBaseHazard => {
                            self.config.factors.counterparty_base_hazard == 0.0
                        }
                        F::EquityFlatVolatility { equity_id } => self
                            .trades
                            .iter()
                            .find(|t| t.equity_id == equity_id)
                            .is_some_and(|t| {
                                t.prepared
                                    .market()
                                    .equity_surface
                                    .as_ref()
                                    .is_none_or(|s| s.flat_volatility == 0.0)
                            }),
                        F::OwnHazardRate => self.config.factors.own_hazard_rate == 0.0,
                        F::BorrowFundingSpread => self.config.funding_borrow_spread == 0.0,
                        F::LendFundingSpread => self.config.funding_lend_spread == 0.0,
                        F::ImFundingSpread => cfg.im_spread == 0.0,
                        F::CapitalCostRate => cfg.capital_cost == 0.0,
                        _ => false,
                    }
                {
                    status = NettingXvaDerivativeStatus::OneSided;
                }
                ConvertibleMarginSensitivity {
                    factor: f.clone(),
                    derivative: supported[d].then(|| run.derivative(d)),
                    standard_error: if supported[d] { run.se(Some(d)) } else { None },
                    status,
                }
            })
            .collect::<Vec<_>>();
        let x = mean.xva;
        let unsecured = self.unsecured_margin_cost(&tape, 1.0);
        let base = ConvertibleNettingSetXvaReport {
            as_of: self.trades[0].prepared.contract().valuation_date,
            currency: self.config.csa.currency.clone(),
            netting_set_id: self.config.csa.netting_set_id.into(),
            counterparty_id: self.config.csa.counterparty_id.into(),
            own_entity_id: self.config.csa.own_entity_id.into(),
            net_face_notional: self.trades.iter().map(|t| t.signed_face_notional).sum(),
            gross_face_notional: self
                .trades
                .iter()
                .map(|t| t.signed_face_notional.abs())
                .sum(),
            horizon_times: self.config.horizon_times[..self.config.exposure_horizon_count].to_vec(),
            expected_exposure: run.profiles[3].clone(),
            expected_negative_exposure: run.profiles[4].clone(),
            pfe_95: run.pfe.clone(),
            cva: x.cva,
            dva: x.dva,
            fca: x.fca,
            fba: x.fba,
            im_funding_cost: x.im_funding_cost,
            fva: x.fva,
            standalone_cva: standalone,
            uncollateralized_netting_cva: unsecured,
            cva_netting_benefit_ratio: (standalone > 0.0).then(|| 1.0 - unsecured / standalone),
            uncollateralized_netting_ratio: None,
            trade_cva_contributions: contributions,
            surface_queries: work.scalar_queries,
            conditional_amc_calls: 0,
            out_of_domain_count: 0,
            cva_standard_error: run.se(None).map(|x| x[0]),
        };
        let euler_residual = (allocations && homogeneous).then(|| {
            rows.iter()
                .fold(NettingXvaComponents::default(), |a, b| {
                    a.combine(b.euler.unwrap().xva, |x, y| x + y)
                })
                .combine(x, |a, b| a - b)
        });
        let xva_risk = ConvertibleNettingSetXvaRiskReport {
            base,
            scope: risk.scope,
            exercise_semantics: NettingXvaExerciseSemantics::FrozenActions,
            sensitivities: sensitivities
                .iter()
                .map(|s| NettingXvaSensitivity {
                    factor: s.factor.clone(),
                    derivative: s.derivative.map(|d| d.xva),
                    standard_error: s.standard_error.map(|e| {
                        NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                    }),
                    status: s.status,
                })
                .collect(),
            allocations: rows
                .iter()
                .map(|a| ConvertibleTradeXvaAllocation {
                    trade_id: a.trade_id.clone(),
                    signed_face_notional: a.signed_face_notional,
                    marginal_per_face: a.marginal_per_face.xva,
                    euler: a.euler.map(|e| e.xva),
                    removal: a.removal.map(|r| r.xva),
                    status: a.status,
                })
                .collect(),
            euler_residual,
            clean_value: mean.clean_value,
            bilateral_xva: x.cva - x.dva,
            total_xva: x.cva - x.dva + x.fva,
            all_in_value: mean.clean_value - (x.cva - x.dva + x.fva),
            work: NettingXvaRiskWork {
                value_gradient_queries: work.value_gradient_hessian_queries,
                ledger_sweeps: work.ledger_sweeps,
                ..Default::default()
            },
            trade_bindings: self
                .trades
                .iter()
                .map(|t| ConvertibleNettingTradeBinding {
                    trade_id: t.trade_id.into(),
                    issuer_id: t.issuer_id.into(),
                    equity_id: t.equity_id.into(),
                    signed_face_notional: t.signed_face_notional,
                    contract: t.prepared.contract().clone(),
                    market: t.prepared.market().clone(),
                    model: *t.prepared.model(),
                    payoff: t.payoff.clone(),
                })
                .collect(),
        };
        let report = ConvertibleNettingSetMarginRiskReport {
            xva_risk,
            mva: x.im_funding_cost,
            kva: mean.kva,
            total_cost: mean.total_cost(),
            all_in_value: mean.all_in_value(),
            expected_posted_im: run.profiles[0].clone(),
            expected_received_im: run.profiles[1].clone(),
            expected_capital: run.profiles[2].clone(),
            sensitivities,
            allocations: rows,
            standard_error: run.se(None),
            work,
        };
        report.validate()?;
        Ok(MarginCache {
            config: cfg,
            risk: risk.clone(),
            laws,
            slots,
            supported,
            tape,
            path_results: run.paths,
            report: std::sync::Arc::new(report),
        })
    }

    fn unsecured_margin_cost<const N: usize>(
        &self,
        tape: &[Vec<MarginNode<N>>],
        weight: f64,
    ) -> f64 {
        let mut total = 0.0;
        for (p, tape) in tape.iter().enumerate() {
            let mut alive = 1.0;
            for k in 0..self
                .config
                .exposure_horizon_count
                .min(self.config.horizon_times.len() - 1)
            {
                let i = self.report_indices[k];
                let sim = self.mark_indices[i];
                let end = self.mark_indices[self.report_indices[k + 1]];
                let dt = self.config.horizon_times[k + 1] - self.config.horizon_times[k];
                let outer = &self.paths[p];
                let cp = outer[sim + 1..=end]
                    .iter()
                    .map(|p| p.counterparty_hazard_integral)
                    .sum::<f64>()
                    / dt;
                let gamma = cp + self.config.factors.own_hazard_rate;
                let r = if self.config.csa.margin_period_of_risk_steps > 0 {
                    0.0
                } else {
                    -(outer[end].discount / outer[sim].discount).ln() / dt
                };
                let j = self.report_indices[k + self.config.csa.margin_period_of_risk_steps];
                let close = outer[self.mark_indices[j]].discount * tape[j].value.val
                    + tape[j].paid.val
                    - tape[i].paid.val;
                total += alive
                    * annuity(r + gamma, dt)
                    * cp
                    * (1.0 - self.config.factors.counterparty_recovery)
                    * (weight * close).max(0.0)
                    / self.paths.len() as f64;
                alive *= (-gamma * dt).exp();
            }
        }
        total
    }
}

pub fn evaluate_convertible_netting_set_xva_with_mva_kva(
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    xva: &ConvertibleNettingSetXvaConfig<'_>,
    margin_capital: &ConvertibleMarginCapitalConfig<'_>,
    risk: &NettingXvaRiskConfig,
) -> Result<ConvertibleNettingSetMarginRiskReport, AscotXvaError> {
    let p = prepare_convertible_netting_set_xva(trades, xva)?;
    let cache = p.prepare_margin_cache(margin_capital, risk)?;
    Ok(cache.report().as_ref().clone())
}

fn fit_netting_policy<T: AsRef<[NettingUnitNode]>>(
    training: &[T],
) -> Result<(Vec<AscotBasis>, Vec<[bool; 3]>), AscotXvaError> {
    let training: Vec<_> = training.iter().map(AsRef::as_ref).collect();
    let n = training[0].len();
    let mut policy = vec![AscotBasis::zeros(); n];
    let mut identified = vec![[false; 3]; n];
    let mut targets: Vec<_> = training
        .iter()
        .map(|p| p.last().unwrap().intrinsic)
        .collect();
    for k in (0..n - 1).rev() {
        let mut gram = nalgebra::SMatrix::<f64, 10, 10>::zeros();
        let mut rhs = AscotBasis::zeros();
        for (p, target) in training.iter().zip(&mut targets) {
            let node = &p[k];
            if node.action != NettingAction::Live {
                *target = node.intrinsic;
                continue;
            }
            *target *= p[k + 1].discount / node.discount;
            gram += node.basis * node.basis.transpose();
            rhs += node.basis * *target;
        }
        if gram[(0, 0)] > 0.0 {
            // Ridge regularization must not turn a missing state direction into
            // identified risk. Check the unregularized, column-scaled basis rank.
            let scales: [f64; 10] = std::array::from_fn(|i| gram[(i, i)].sqrt());
            if scales.iter().all(|x| *x > 0.0 && x.is_finite()) {
                let correlation = nalgebra::SMatrix::<f64, 10, 10>::from_fn(|i, j| {
                    gram[(i, j)] / scales[i] / scales[j]
                });
                let eigen = correlation.symmetric_eigen().eigenvalues;
                if eigen.iter().copied().fold(f64::INFINITY, f64::min) > 1e-10 {
                    identified[k] = [true; 3];
                }
            }
            for d in 1..10 {
                gram[(d, d)] += 1e-10 * gram[(0, 0)];
            }
            policy[k] = gram
                .cholesky()
                .ok_or(AscotXvaError::Numerical(
                    "candidate ASCOT regression failed",
                ))?
                .solve(&rhs);
        }
        for (p, target) in training.iter().zip(&mut targets) {
            let node = &p[k];
            let continuation = hybrid_continuation(&policy[k], &node.basis)?;
            if node.action != NettingAction::Live
                || node.intrinsic > continuation + 64.0 * f64::EPSILON * node.intrinsic.max(1.0)
            {
                *target = node.intrinsic;
            }
        }
    }
    Ok((policy, identified))
}
impl<'a> PreparedConvertibleNettingSetXva<'a> {
    pub fn evaluate_incremental_trade(
        &self,
        cache: &PreparedConvertibleNettingSetMarginCache<'_, 'a>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        self.evaluate_incremental_trade_with_patches(cache, candidate, &[])
    }

    /// Candidate-local continuation maps never alter the incumbent patch registry.
    pub fn evaluate_incremental_trade_with_patches(
        &self,
        cache: &PreparedConvertibleNettingSetMarginCache<'_, 'a>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        if !std::ptr::eq(self, cache.owner) {
            return Err(netting_input(
                "margin cache belongs to a different prepared netting set",
            ));
        }
        match &cache.data {
            MarginCacheData::ValueOnly(cache) => {
                self.evaluate_incremental_trade_lanes(cache, candidate, patches)
            }
            MarginCacheData::Risk(cache) => {
                self.evaluate_incremental_trade_lanes(cache, candidate, patches)
            }
        }
    }

    fn evaluate_incremental_trade_lanes<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        let (unit, mut work) =
            self.prepare_incremental_tape(cache, candidate, patches, &cache.config)?;
        let mut tape = cache.tape.clone();
        let weight = MarginDual::<N>::from_value(
            candidate.signed_face_notional / candidate.prepared.contract().spec.spec.face_per_unit,
        );
        for (aggregate, unit) in tape.iter_mut().zip(&unit) {
            for (node, unit) in aggregate.iter_mut().zip(unit) {
                node.add_scaled(unit, weight);
            }
        }
        let run = self.run_margin(
            &tape,
            &cache.config,
            &cache.risk,
            &cache.laws,
            &cache.slots,
            false,
        )?;
        work.ledger_sweeps = 1;
        self.incremental_margin_report(
            cache,
            &run,
            candidate.trade_id,
            candidate.signed_face_notional,
            work,
        )
    }

    fn prepare_incremental_tape<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        candidate: &ConvertibleNettingSetTradeSpec<'_>,
        patches: &[ConvertibleAscotRiskPatch<'_>],
        config: &OwnedMarginConfig,
    ) -> Result<(Vec<Vec<MarginNode<N>>>, ConvertibleMarginWork), AscotXvaError> {
        let p = candidate.prepared;
        let eq = self
            .trades
            .iter()
            .enumerate()
            .filter(|(_, t)| t.equity_id == candidate.equity_id)
            .max_by(|(_, a), (_, b)| {
                a.prepared
                    .times()
                    .last()
                    .unwrap()
                    .total_cmp(b.prepared.times().last().unwrap())
            })
            .ok_or(netting_input("new equity requires explicit reprepare"))?;
        let issuer = self
            .trades
            .iter()
            .enumerate()
            .filter(|(_, t)| t.issuer_id == candidate.issuer_id)
            .max_by(|(_, a), (_, b)| {
                a.prepared
                    .times()
                    .last()
                    .unwrap()
                    .total_cmp(b.prepared.times().last().unwrap())
            })
            .ok_or(netting_input("new issuer requires explicit reprepare"))?;
        p.validate_issuer_compatibility(issuer.1.prepared)?;
        candidate.surface.validate_prepared_model(p)?;
        let m = p.market();
        let base = eq.1.prepared.market();
        let face = p.contract().spec.spec.face_per_unit;
        if candidate.trade_id.trim().is_empty()
            || !candidate.signed_face_notional.is_finite()
            || !face.is_finite()
            || face <= 0.0
            || !(candidate.signed_face_notional / face).is_finite()
            || eq.1.issuer_id != candidate.issuer_id
            || m.currency != base.currency
            || m.valuation_date != base.valuation_date
            || m.discount_curve != base.discount_curve
            || m.spot != base.spot
            || m.equity_surface != base.equity_surface
            || m.dividends != base.dividends
            || m.borrow_curve != base.borrow_curve
            || p.model() != eq.1.prepared.model()
            || p.steps_per_year() != eq.1.prepared.steps_per_year()
            || p.times().last() > eq.1.prepared.times().last()
            || p.times().last() > issuer.1.prepared.times().last()
            || p.times()
                .iter()
                .any(|t| self.times.binary_search_by(|x| x.total_cmp(t)).is_err())
            || self.trades.iter().any(|t| {
                (t.trade_id == candidate.trade_id
                    || t.prepared.contract().spec.spec.id == p.contract().spec.spec.id)
                    && (t.prepared.contract() != p.contract()
                        || t.prepared.market() != m
                        || t.payoff != candidate.payoff
                        || t.issuer_id != candidate.issuer_id
                        || t.equity_id != candidate.equity_id)
            })
        {
            return Err(netting_input(
                "candidate changes a prepared law, identity, date or factor lifetime; reprepare required",
            ));
        }
        if let ConvertibleExposurePayoff::Ascot {
            recall_penalty_bps, ..
        } = &candidate.payoff
            && !nonnegative(*recall_penalty_bps)
        {
            return Err(netting_input("invalid candidate recall fee"));
        }
        for &time in p.times() {
            let date = p
                .contract()
                .valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32);
            let needs_mark = p.contract().conversion_is_available(date)
                || p.contract().event_book.events.iter().any(|e| {
                    e.cash_amount != 0.0
                        && (e.date - p.contract().valuation_date) as f64 / 365.0 == time
                });
            if needs_mark
                && self
                    .times
                    .binary_search_by(|x| x.total_cmp(&time))
                    .ok()
                    .is_none_or(|i| self.mark_indices.binary_search(&i).is_err())
            {
                return Err(netting_input(
                    "candidate adds a cash/exercise date; reprepare required",
                ));
            }
        }
        let contexts = self
            .mark_indices
            .iter()
            .map(|&sim| {
                let time = self.times[sim];
                if time >= *p.times().last().unwrap() {
                    return Ok(None);
                }
                let c = p.contract();
                let rolled = ccb::resolve_contract(
                    c.spec.clone(),
                    &c.calendar,
                    c.valuation_date
                        .add_days((time * 365.0 + 1e-10).floor() as i32),
                    None,
                )?;
                let slice = candidate
                    .surface
                    .slices()
                    .iter()
                    .find(|s| s.value.horizon_time() == time)
                    .ok_or(netting_input(
                        "candidate lacks a required live pricing/risk date",
                    ))?;
                if slice.value.event_state_key() != &rolled.event_state_key(&rolled.calendar) {
                    return Err(netting_input("candidate legal state mismatch"));
                }
                netting_strike(candidate, &self.config, time, 0.0)?;
                Ok(Some(rolled))
            })
            .collect::<Result<Vec<_>, AscotXvaError>>()?;
        let mut candidate_cfg = config.clone();
        if !patches.is_empty() {
            if self.trades.iter().any(|t| t.trade_id == candidate.trade_id)
                || !matches!(candidate.payoff, ConvertibleExposurePayoff::Ascot { .. })
            {
                return Err(netting_input(
                    "candidate patches cannot replace incumbent patches",
                ));
            }
            let mut keys = std::collections::BTreeSet::new();
            for patch in patches {
                let k = self
                    .mark_indices
                    .iter()
                    .position(|&i| self.times[i] == patch.slice.horizon_time())
                    .ok_or(netting_input("candidate patch horizon is not prepared"))?;
                let context = contexts[k]
                    .as_ref()
                    .ok_or(netting_input("candidate patch is not live"))?;
                if patch.trade_id != candidate.trade_id
                    || !keys.insert(patch.slice.horizon_time().to_bits())
                    || patch.slice.tensor().degrees().contains(&0)
                    || patch.slice.event_state_key() != &context.event_state_key(&context.calendar)
                {
                    return Err(netting_input(
                        "invalid candidate ASCOT continuation risk patch",
                    ));
                }
                candidate_cfg
                    .patches
                    .push((candidate.trade_id.to_owned(), patch.slice.clone()));
            }
        }
        let view = NettingTradeView {
            trade: candidate,
            contexts: &contexts,
            equity: self.equity_indices[eq.0],
            issuer: self.issuer_indices[issuer.0],
            seed_index: 0,
            policy_identified: None,
            risk_patch_id: candidate.trade_id,
        };
        let mut work = ConvertibleMarginWork::default();
        let same = self.trades.iter().position(|t| {
            t.issuer_id == candidate.issuer_id
                && t.equity_id == candidate.equity_id
                && t.prepared.contract() == p.contract()
                && t.payoff == candidate.payoff
                && std::ptr::eq(t.surface, candidate.surface)
        });
        let (policy, identified) = if let Some(i) = same {
            (self.policy[i].clone(), self.policy_identified[i].clone())
        } else if matches!(candidate.payoff, ConvertibleExposurePayoff::Ascot { .. }) {
            let mut queries = NettingQueries::default();
            let training = self
                .training_outer
                .iter()
                .enumerate()
                .map(|(i, outer)| {
                    self.trade_path_for_with(
                        outer,
                        &view,
                        i,
                        ConvertibleNettingMarkMode::SurfaceOnly,
                        NettingPolicySelection {
                            policy: None,
                            frozen: None,
                        },
                        &mut queries,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            work.scalar_queries += queries.surface;
            if queries.outside != 0 {
                return Err(netting_input(
                    "candidate training leaves the surface domain",
                ));
            }
            fit_netting_policy(&training)?
        } else {
            (
                vec![AscotBasis::zeros(); self.mark_indices.len()],
                vec![[false; 3]; self.mark_indices.len()],
            )
        };
        let view = NettingTradeView {
            policy_identified: Some(&identified),
            risk_patch_id: if patches.is_empty() {
                same.map_or(candidate.trade_id, |i| self.trades[i].trade_id)
            } else {
                candidate.trade_id
            },
            ..view
        };
        let tape = (0..self.paths.len())
            .map(|path| {
                self.margin_unit_path(
                    &view,
                    path,
                    &policy,
                    same.map(|i| self.actions[path][i].as_slice()),
                    &candidate_cfg,
                    MarginPathRisk {
                        law: &cache.laws[path],
                        slots: &cache.slots,
                        work: &mut work,
                    },
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((tape, work))
    }

    fn incremental_margin_report<const N: usize>(
        &self,
        cache: &MarginCache<N>,
        run: &MarginRun<N>,
        candidate_trade_id: &str,
        candidate_signed_face: f64,
        work: ConvertibleMarginWork,
    ) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
        let base = &cache.report;
        let augmented = run.mean();
        let incremental = augmented.difference(base.values());
        let paired: Vec<_> = run
            .paths
            .iter()
            .zip(&cache.path_results)
            .map(|(a, b)| std::array::from_fn(|i| a[i].val - b[i].val))
            .collect();
        let profiles = [
            &base.expected_posted_im,
            &base.expected_received_im,
            &base.expected_capital,
            &base.xva_risk.base.expected_exposure,
            &base.xva_risk.base.expected_negative_exposure,
        ];
        let changes: [Vec<f64>; 5] = std::array::from_fn(|i| {
            run.profiles[i]
                .iter()
                .zip(profiles[i])
                .map(|(a, b)| a - b)
                .collect()
        });
        let status = if run.kink {
            NettingXvaDerivativeStatus::AtKink
        } else if self.config.csa.mta_receive > 0.0
            || self.config.csa.mta_post > 0.0
            || cache.config.posted.mta > 0.0
            || cache.config.received.mta > 0.0
        {
            NettingXvaDerivativeStatus::BranchLocalMta
        } else {
            NettingXvaDerivativeStatus::Smooth
        };
        let sensitivities: Vec<ConvertibleMarginSensitivity> = cache
            .risk
            .factors
            .iter()
            .enumerate()
            .map(|(d, f)| {
                let dp: Vec<_> = run
                    .paths
                    .iter()
                    .zip(&cache.path_results)
                    .map(|(a, b)| std::array::from_fn(|i| a[i].d[d] - b[i].d[d]))
                    .collect();
                ConvertibleMarginSensitivity {
                    factor: f.clone(),
                    derivative: cache.supported[d].then(|| {
                        run.derivative(d)
                            .difference(base.sensitivities[d].derivative.unwrap())
                    }),
                    standard_error: if cache.supported[d] {
                        paired_margin_se(&dp)
                    } else {
                        None
                    },
                    status: if !cache.supported[d] {
                        NettingXvaDerivativeStatus::Unavailable
                    } else if status == NettingXvaDerivativeStatus::AtKink
                        || base.sensitivities[d].status == NettingXvaDerivativeStatus::AtKink
                    {
                        NettingXvaDerivativeStatus::AtKink
                    } else if status == NettingXvaDerivativeStatus::Smooth {
                        base.sensitivities[d].status
                    } else {
                        status
                    },
                }
            })
            .collect();
        let standard_error = paired_margin_se(&paired);
        if !incremental.valid()
            || !augmented.valid()
            || paired.iter().flatten().any(|x| !x.is_finite())
            || standard_error.is_some_and(|e| e.iter().any(|x| !nonnegative(*x)))
            || sensitivities.iter().any(|s| {
                s.derivative.is_some_and(|d| !d.valid())
                    || s.standard_error
                        .is_some_and(|e| e.iter().any(|x| !nonnegative(*x)))
            })
        {
            return Err(AscotXvaError::Numerical(
                "incremental margin values overflow",
            ));
        }
        let [posted, received, capital, positive, negative] = changes;
        Ok(IncrementalConvertibleTradeXvaReport {
            base: base.clone(),
            candidate_trade_id: candidate_trade_id.into(),
            candidate_signed_face,
            augmented,
            incremental,
            expected_posted_im_change: posted,
            expected_received_im_change: received,
            expected_capital_change: capital,
            expected_exposure_change: positive,
            expected_negative_exposure_change: negative,
            standard_error,
            sensitivities,
            work,
        })
    }
}
pub fn evaluate_incremental_convertible_trade_xva(
    prepared: &PreparedConvertibleNettingSetXva<'_>,
    cache: &PreparedConvertibleNettingSetMarginCache<'_, '_>,
    candidate: &ConvertibleNettingSetTradeSpec<'_>,
) -> Result<IncrementalConvertibleTradeXvaReport, AscotXvaError> {
    prepared.evaluate_incremental_trade(cache, candidate)
}

#[cfg(test)]
mod margin_jet_tests {
    use super::*;
    #[test]
    fn ascot_regression_uses_the_actual_rate_basis_and_all_mixed_entries() {
        let coefficients =
            AscotBasis::from_row_slice(&[10.0, 2.0, 3.0, 4.0, 0.5, 0.7, 0.9, 1.1, 1.3, 1.7]);
        let basis = |q: [f64; 3]| {
            let [x, z, y] = [q[0], 10.0 * q[1], q[2]];
            AscotBasis::from_row_slice(&[1.0, x, z, y, x * x, z * z, y * y, x * z, x * y, z * y])
        };
        let q = [0.2, 0.03, -0.1];
        let jet = polynomial_ascot_jet(&coefficients, &basis(q));
        for (a, b) in jet
            .hessian_upper
            .into_iter()
            .zip([1.0, 11.0, 1.3, 140.0, 17.0, 1.8])
        {
            assert!((a - b).abs() < 1e-13);
        }
        for i in 0..3 {
            for h in [1e-4, 5e-5, 2e-4] {
                let mut up = q;
                let mut dn = q;
                up[i] += h;
                dn[i] -= h;
                let fd = (hybrid_continuation(&coefficients, &basis(up)).unwrap()
                    - hybrid_continuation(&coefficients, &basis(dn)).unwrap())
                    / (2.0 * h);
                assert!((fd - jet.gradient[i]).abs() < 1e-9);
            }
        }
        assert_eq!(
            polynomial_ascot_jet(&(-coefficients), &basis(q)),
            ccb::ChebyshevJet3D::default()
        );
    }
}

// Warm pre-deal work retains unit tapes; neither sizing nor routing invokes a pricer.
pub use ccb::ParameterResponseSource;
pub type RiskChannelStatus = NettingXvaDerivativeStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleGreekScope {
    FrozenSurrogatePathLaw,
    ParameterResponsiveFrozenActions,
}
#[derive(Clone, Debug)]
pub struct ConvertibleParameterResponsePatch<'a> {
    pub trade_id: &'a str,
    pub factor: NettingXvaRiskFactor,
    pub patch: &'a ccb::HybridCbCoefficientResponsePatch,
}
#[derive(Clone, Debug)]
struct OwnedParameterResponse {
    trade_id: String,
    factor: NettingXvaRiskFactor,
    lane: usize,
    patch: ccb::HybridCbCoefficientResponsePatch,
}
pub struct ConvertibleGreekPreparation<'a> {
    pub equity_id: &'a str,
    pub issuer_id: &'a str,
    pub scope: ConvertibleGreekScope,
    pub responses: &'a [ConvertibleParameterResponsePatch<'a>],
}
pub struct IncrementalConvertibleCandidateSpec<'a> {
    pub trade: ConvertibleNettingSetTradeSpec<'a>,
    pub ascot_risk_patches: &'a [ConvertibleAscotRiskPatch<'a>],
    pub parameter_responses: &'a [ConvertibleParameterResponsePatch<'a>],
}
pub struct PreparedConvertibleXvaGreekCache<'c, 'p, 'a> {
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    data: MarginCache<MARGIN_LANES>,
    scope: ConvertibleGreekScope,
    pub preparation_work: ConvertibleMarginWork,
    equity_id: String,
    issuer_id: String,
    spot: f64,
}
pub struct PreparedIncrementalConvertibleTrade<'g> {
    owner: &'g PreparedConvertibleNettingSetXva<'g>,
    cache_identity: *const (),
    trade_id: String,
    unit_face: f64,
    tape: std::sync::Arc<Vec<Vec<MarginNode<MARGIN_LANES>>>>,
    binding: Option<ConvertibleNettingTradeBinding>,
    pub preparation_work: ConvertibleMarginWork,
    response_sources: Vec<ParameterResponseSource>,
    spot_second_supported: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRiskChannel {
    pub derivative: Option<ConvertibleMarginRiskValues>,
    pub status: RiskChannelStatus,
}
impl ConvertibleRiskChannel {
    fn unavailable() -> Self {
        Self {
            derivative: None,
            status: RiskChannelStatus::Unavailable,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaGreekReport {
    pub quote: IncrementalConvertibleTradeXvaReport,
    pub parameter_response_sources: Vec<ParameterResponseSource>,
    pub scope: ConvertibleGreekScope,
    pub equity_id: String,
    pub issuer_id: String,
    /// Cash per one initial spot unit / one absolute volatility unit.
    pub delta_s0: ConvertibleRiskChannel,
    pub vega_sigma0: ConvertibleRiskChannel,
    /// Cash per basis point of domestic rate / issuer hazard (not CDS spread).
    pub dv01_r0: ConvertibleRiskChannel,
    pub cs01_h0: ConvertibleRiskChannel,
    pub gamma_s0: ConvertibleRiskChannel,
    pub d_incremental_xva_dq: ConvertibleRiskChannel,
    pub d2_incremental_xva_dq2: ConvertibleRiskChannel,
    pub d2_incremental_xva_dq_ds0: ConvertibleRiskChannel,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
}
fn copy_margin_cache<const N: usize>(c: &MarginCache<N>) -> MarginCache<MARGIN_LANES> {
    let copy = |x: MarginDual<N>| {
        MarginDual::<MARGIN_LANES>::jet(x.val, |i| x.d.get(i).copied().unwrap_or(0.0), |_, _| 0.0)
    };
    MarginCache {
        config: c.config.clone(),
        risk: c.risk.clone(),
        laws: c.laws.clone(),
        slots: c.slots.clone(),
        supported: c.supported.clone(),
        tape: c
            .tape
            .iter()
            .map(|p| {
                p.iter()
                    .map(|n| MarginNode {
                        value: copy(n.value),
                        paid: copy(n.paid),
                        factors: n.factors.iter().map(|x| copy(*x)).collect(),
                        cash_second: n.cash_second.clone(),
                        factor_second: n.factor_second.clone(),
                        kink: n.kink,
                    })
                    .collect()
            })
            .collect(),
        path_results: c.path_results.iter().map(|p| p.map(copy)).collect(),
        report: c.report.clone(),
    }
}
fn install_responses(
    cfg: &mut OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
    responses: &[ConvertibleParameterResponsePatch<'_>],
    allowed: &[&str],
) -> Result<(), AscotXvaError> {
    for r in responses {
        if r.patch.source == ParameterResponseSource::FrozenSurfaceMap {
            return Err(netting_input(
                "frozen maps cannot supply parameter responses",
            ));
        }
        let lane = risk
            .factors
            .iter()
            .position(|f| f == &r.factor)
            .ok_or(netting_input("response factor is not requested"))?;
        if !allowed.contains(&r.trade_id)
            || cfg.responses.iter().any(|p| {
                p.trade_id == r.trade_id
                    && p.lane == lane
                    && p.patch.horizon_time() == r.patch.horizon_time()
            })
        {
            return Err(netting_input("duplicate or unbound parameter response"));
        }
        cfg.responses.push(OwnedParameterResponse {
            trade_id: r.trade_id.into(),
            factor: r.factor.clone(),
            lane,
            patch: r.patch.clone(),
        });
    }
    Ok(())
}
fn validate_response_coverage(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    trade: &ConvertibleNettingSetTradeSpec<'_>,
    cfg: &OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
) -> Result<(), AscotXvaError> {
    for response in cfg
        .responses
        .iter()
        .filter(|r| r.trade_id == trade.trade_id)
    {
        let time = response.patch.horizon_time();
        if time >= *trade.prepared.times().last().unwrap()
            || !owner.mark_indices.iter().any(|&i| owner.times[i] == time)
        {
            return Err(netting_input("response is outside the live mark grid"));
        }
        let c = trade.prepared.contract();
        let rolled = ccb::resolve_contract(
            c.spec.clone(),
            &c.calendar,
            c.valuation_date
                .add_days((time * 365.0 + 1e-10).floor() as i32),
            None,
        )?;
        if response.patch.event_state_key() != &rolled.event_state_key(&rolled.calendar) {
            return Err(netting_input("response legal-state identity mismatch"));
        }
    }
    for (lane, factor) in risk.factors.iter().enumerate() {
        let required = match factor {
            NettingXvaRiskFactor::EquityFlatVolatility { equity_id } => {
                equity_id == trade.equity_id
            }
            NettingXvaRiskFactor::IssuerParallelHazard { issuer_id } => {
                issuer_id == trade.issuer_id
            }
            NettingXvaRiskFactor::DomesticParallelZeroRate => true,
            _ => false,
        };
        if required {
            for &sim in &owner.mark_indices {
                let t = owner.times[sim];
                if t < *trade.prepared.times().last().unwrap()
                    && !cfg.responses.iter().any(|r| {
                        r.trade_id == trade.trade_id
                            && r.lane == lane
                            && r.patch.horizon_time() == t
                    })
                {
                    return Err(netting_input(
                        "parameter-responsive risk requires every live fixed-state response, including explicit zeros",
                    ));
                }
            }
        }
    }
    Ok(())
}
pub fn prepare_convertible_xva_greek_cache<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparation<'_>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    prepare_greek_cache_impl(base, request, None)
}
fn prepare_greek_cache_impl<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparation<'_>,
    cash: Option<&[ConvertibleSettlementCashTape<'_>]>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    let owner = base.owner;
    let mut preparation_work = ConvertibleMarginWork::default();
    let equity = owner
        .trades
        .iter()
        .find(|t| t.equity_id == request.equity_id && t.issuer_id == request.issuer_id)
        .ok_or(netting_input(
            "unknown or inconsistent pre-deal equity/issuer",
        ))?;
    let mut data = match &base.data {
        MarginCacheData::Risk(c) => copy_margin_cache(c),
        MarginCacheData::ValueOnly(c) => copy_margin_cache(c),
    };
    if data.risk.scope != NettingXvaRiskScope::FrozenSurfacePathLaw
        || data.risk.include_removals
        || data.risk.include_trade_marginals
    {
        return Err(netting_input(
            "Greek cache requires frozen path-law risk without incumbent allocation lanes",
        ));
    }
    if request.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        && !request.responses.is_empty()
    {
        return Err(netting_input(
            "frozen-map scope cannot consume pricing responses",
        ));
    }
    install_responses(
        &mut data.config,
        &data.risk,
        request.responses,
        &owner.trades.iter().map(|t| t.trade_id).collect::<Vec<_>>(),
    )?;
    if cash.is_some() && data.config.state_fd_steps.is_some() {
        return Err(netting_input(
            "order-three preparation requires consistent analytic spatial jets",
        ));
    }
    data.config.order3 = cash.is_some();
    if let Some(cash) = cash {
        install_cash_tapes(owner, &owner.trades, &mut data.config, cash)?;
    }
    if request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions {
        for t in &owner.trades {
            validate_response_coverage(owner, t, &data.config, &data.risk)?;
        }
    }
    if request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions || cash.is_some() {
        data.tape = vec![
            vec![MarginNode::zero(data.config.mapping.len()); owner.mark_indices.len()];
            owner.paths.len()
        ];

        for (i, t) in owner.trades.iter().enumerate() {
            for (p, aggregate) in data.tape.iter_mut().enumerate() {
                let unit = owner.margin_unit_path(
                    &owner.trade_view(i),
                    p,
                    &owner.policy[i],
                    Some(&owner.actions[p][i]),
                    &data.config,
                    MarginPathRisk {
                        law: &data.laws[p],
                        slots: &data.slots,
                        work: &mut preparation_work,
                    },
                )?;
                for (a, u) in aggregate.iter_mut().zip(unit) {
                    a.add_scaled(
                        &u,
                        MarginDual::from_value(
                            t.signed_face_notional / t.prepared.contract().spec.spec.face_per_unit,
                        ),
                    );
                }
            }
        }
        let run = owner.run_margin(
            &data.tape,
            &data.config,
            &data.risk,
            &data.laws,
            &data.slots,
            false,
        )?;
        let mut report = (*data.report).clone();
        for (d, sensitivity) in report.sensitivities.iter_mut().enumerate() {
            if data.supported[d] {
                if run.kink {
                    sensitivity.status = RiskChannelStatus::AtKink;
                    report.xva_risk.sensitivities[d].status = RiskChannelStatus::AtKink;
                }
                sensitivity.derivative = Some(run.derivative(d));
                sensitivity.standard_error = run.se(Some(d));
                report.xva_risk.sensitivities[d].derivative = Some(run.derivative(d).xva);
                report.xva_risk.sensitivities[d].standard_error = run.se(Some(d)).map(|e| {
                    NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                });
            }
        }
        report.validate()?;
        data.report = std::sync::Arc::new(report);
        data.path_results = run.paths;
    }
    preparation_work.incumbent_queries =
        preparation_work.scalar_queries + preparation_work.value_gradient_hessian_queries;
    preparation_work.ledger_sweeps = usize::from(
        request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions || cash.is_some(),
    );
    Ok(PreparedConvertibleXvaGreekCache {
        base,
        data,
        preparation_work,
        scope: request.scope,
        equity_id: request.equity_id.into(),
        issuer_id: request.issuer_id.into(),
        spot: equity.prepared.market().spot,
    })
}
impl PreparedConvertibleXvaGreekCache<'_, '_, '_> {
    pub fn scope(&self) -> ConvertibleGreekScope {
        self.scope
    }
    pub fn report(&self) -> &std::sync::Arc<ConvertibleNettingSetMarginRiskReport> {
        &self.data.report
    }
}
impl PreparedIncrementalConvertibleTrade<'_> {
    pub fn parameter_response_sources(&self) -> &[ParameterResponseSource] {
        &self.response_sources
    }
}
pub fn prepare_incremental_convertible_trade<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    spec: &IncrementalConvertibleCandidateSpec<'_>,
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    prepare_candidate_impl(cache, spec, None)
}
fn prepare_candidate_impl<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    spec: &IncrementalConvertibleCandidateSpec<'_>,
    cash: Option<&[ConvertibleSettlementCashTape<'_>]>,
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    let mut local = cache.data.config.clone();
    if cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        && !spec.parameter_responses.is_empty()
    {
        return Err(netting_input(
            "frozen-map candidate cannot consume pricing responses",
        ));
    }
    // An identical incumbent candidate may reuse the incumbent responses, but never overwrite them.
    install_responses(
        &mut local,
        &cache.data.risk,
        spec.parameter_responses,
        &[spec.trade.trade_id],
    )?;
    if cache.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions {
        validate_response_coverage(cache.base.owner, &spec.trade, &local, &cache.data.risk)?;
    }
    if let Some(cash) = cash {
        if !local.order3 {
            return Err(netting_input(
                "order-three candidate requires order-three cache",
            ));
        }
        install_cash_tapes(
            cache.base.owner,
            std::slice::from_ref(&spec.trade),
            &mut local,
            cash,
        )?;
    }
    let (tape, work) = cache.base.owner.prepare_incremental_tape(
        &cache.data,
        &spec.trade,
        spec.ascot_risk_patches,
        &local,
    )?;
    let t = &spec.trade;
    Ok(PreparedIncrementalConvertibleTrade {
        owner: cache.base.owner,
        cache_identity: cache as *const _ as *const (),
        trade_id: t.trade_id.into(),
        unit_face: t.prepared.contract().spec.spec.face_per_unit,
        tape: std::sync::Arc::new(tape),
        binding: Some(ConvertibleNettingTradeBinding {
            trade_id: t.trade_id.into(),
            issuer_id: t.issuer_id.into(),
            equity_id: t.equity_id.into(),
            signed_face_notional: 0.0,
            contract: t.prepared.contract().clone(),
            market: t.prepared.market().clone(),
            model: *t.prepared.model(),
            payoff: t.payoff.clone(),
        }),
        preparation_work: work,
        spot_second_supported: !local
            .responses
            .iter()
            .any(|r| matches!(r.factor, NettingXvaRiskFactor::LogSpot { .. })),
        response_sources: local
            .responses
            .iter()
            .filter(|r| r.trade_id == t.trade_id)
            .map(|r| r.patch.source)
            .chain(
                local
                    .settlement_cash
                    .iter()
                    .filter(|c| c.binding.trade_id == t.trade_id)
                    .flat_map(|c| c.paths.iter().flatten())
                    .flat_map(|r| &r.parameter_tangents)
                    .map(|t| t.source),
            )
            .collect(),
    })
}
fn check_prepared_candidate(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    face: f64,
) -> Result<(), AscotXvaError> {
    if !std::ptr::eq(cache.base.owner, candidate.owner)
        || candidate.cache_identity != cache as *const _ as *const ()
        || !face.is_finite()
        || !(face / candidate.unit_face).is_finite()
    {
        return Err(netting_input("candidate cache owner or face mismatch"));
    }
    Ok(())
}
fn run_combined_predeal(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
) -> Result<MarginRun<MARGIN_LANES>, AscotXvaError> {
    let mut tape = cache.data.tape.clone();
    for &(candidate, face) in legs {
        check_prepared_candidate(cache, candidate, face)?;
        for (p, unit) in tape.iter_mut().zip(candidate.tape.iter()) {
            for (a, u) in p.iter_mut().zip(unit) {
                a.add_scaled(u, MarginDual::from_value(face / candidate.unit_face));
            }
        }
    }
    cache.base.owner.run_margin(
        &tape,
        &cache.data.config,
        &cache.data.risk,
        &cache.data.laws,
        &cache.data.slots,
        false,
    )
}
fn canonical_channel(
    quote: &IncrementalConvertibleTradeXvaReport,
    factor: NettingXvaRiskFactor,
    scale: f64,
) -> ConvertibleRiskChannel {
    quote
        .sensitivities
        .iter()
        .find(|s| s.factor == factor)
        .map_or_else(ConvertibleRiskChannel::unavailable, |s| {
            ConvertibleRiskChannel {
                derivative: s.derivative.map(|v| v.scaled(scale)),
                status: s.status,
            }
        })
}
pub fn evaluate_incremental_convertible_trade_xva_with_greeks(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<IncrementalConvertibleTradeXvaGreekReport, AscotXvaError> {
    Ok(evaluate_greeks_impl(cache, candidate, signed_face, limits)?.0)
}
fn evaluate_greeks_impl(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<(IncrementalConvertibleTradeXvaGreekReport, Option<[f64; 10]>), AscotXvaError> {
    let run = run_combined_predeal(cache, &[(candidate, signed_face)])?;
    let quote = cache.base.owner.incremental_margin_report(
        &cache.data,
        &run,
        &candidate.trade_id,
        signed_face,
        ConvertibleMarginWork {
            ledger_sweeps: 1,
            ..Default::default()
        },
    )?;
    let spot_factor = NettingXvaRiskFactor::LogSpot {
        equity_id: cache.equity_id.clone(),
    };
    let spot_lane = cache
        .data
        .risk
        .factors
        .iter()
        .position(|f| f == &spot_factor);
    // Lane 0 is market and lane 1 is face. Full IM gamma needs the order-three tape.
    let lift = |x: MarginDual<MARGIN_LANES>| {
        ql_ad::Dual2::<2>::jet(
            x.val,
            |i| {
                if i == 0 {
                    spot_lane.map_or(0.0, |d| x.d[d])
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        )
    };
    let mut second: Vec<Vec<LedgerNode<ql_ad::Dual2<2>>>> = cache
        .data
        .tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| LedgerNode {
                    value: {
                        let mut v = lift(n.value);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| n.cash_second.get(d))
                            .map_or(0.0, |x| x[0]);
                        v
                    },
                    paid: {
                        let mut v = lift(n.paid);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| n.cash_second.get(d))
                            .map_or(0.0, |x| x[1]);
                        v
                    },
                    factors: n
                        .factors
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let mut v = lift(*x);
                            v.d2[0][0] = spot_lane
                                .and_then(|d| n.factor_second.get(d))
                                .map_or(0.0, |f| f[i]);
                            v
                        })
                        .collect(),
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: n.kink,
                })
                .collect()
        })
        .collect();
    let second_risk = NettingXvaRiskConfig {
        factors: vec![spot_factor.clone()],
        scope: cache.data.risk.scope,
        include_trade_marginals: false,
        include_removals: false,
    };
    let second_slots = vec![spot_lane.and_then(|d| cache.data.slots[d]), None];
    let gamma_available = (cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        || (cache.data.config.order3
            && !cache
                .data
                .config
                .responses
                .iter()
                .any(|r| Some(r.lane) == spot_lane)))
        && spot_lane.is_some_and(|d| cache.data.supported[d])
        && (cache.data.config.order3
            || cache
                .data
                .config
                .model
                .factors()
                .iter()
                .all(|f| f.risk_weight == 0.0)
            || (cache.data.config.posted.multiplier == 0.0
                && cache.data.config.received.multiplier == 0.0))
        && candidate.binding.is_some()
        && candidate.spot_second_supported;
    let gamma_base = if gamma_available {
        Some(cache.base.owner.run_margin(
            &second,
            &cache.data.config,
            &second_risk,
            &cache.data.laws,
            &second_slots,
            false,
        )?)
    } else {
        None
    };
    let weight = ql_ad::Dual2::<2>::variable(signed_face, 1) / candidate.unit_face;
    for (p, unit) in second.iter_mut().zip(candidate.tape.iter()) {
        for (a, u) in p.iter_mut().zip(unit) {
            a.add_scaled(
                &LedgerNode {
                    value: {
                        let mut v = lift(u.value);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| u.cash_second.get(d))
                            .map_or(0.0, |x| x[0]);
                        v
                    },
                    paid: {
                        let mut v = lift(u.paid);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| u.cash_second.get(d))
                            .map_or(0.0, |x| x[1]);
                        v
                    },
                    factors: u
                        .factors
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let mut v = lift(*x);
                            v.d2[0][0] = spot_lane
                                .and_then(|d| u.factor_second.get(d))
                                .map_or(0.0, |f| f[i]);
                            v
                        })
                        .collect(),
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: u.kink,
                },
                weight,
            );
        }
    }
    let second_run = cache.base.owner.run_margin(
        &second,
        &cache.data.config,
        &second_risk,
        &cache.data.laws,
        &second_slots,
        false,
    )?;
    let status = if second_run.kink {
        RiskChannelStatus::AtKink
    } else if cache.base.owner.config.csa.mta_receive > 0.0
        || cache.base.owner.config.csa.mta_post > 0.0
        || cache.data.config.posted.mta > 0.0
        || cache.data.config.received.mta > 0.0
    {
        RiskChannelStatus::BranchLocalMta
    } else {
        RiskChannelStatus::Smooth
    };
    let curvature = |i: usize, j: usize, denominator: f64| ConvertibleRiskChannel {
        derivative: Some(ConvertibleMarginRiskValues::from_array(
            std::array::from_fn(|k| {
                second_run
                    .paths
                    .iter()
                    .map(|p| p[k].d2[i][j] / denominator / second_run.paths.len() as f64)
                    .sum()
            }),
        )),
        status,
    };
    let mut result = IncrementalConvertibleTradeXvaGreekReport {
        delta_s0: canonical_channel(&quote, spot_factor, 1.0),
        vega_sigma0: canonical_channel(
            &quote,
            NettingXvaRiskFactor::EquityFlatVolatility {
                equity_id: cache.equity_id.clone(),
            },
            1.0,
        ),
        dv01_r0: canonical_channel(&quote, NettingXvaRiskFactor::DomesticParallelZeroRate, 1e-4),
        cs01_h0: canonical_channel(
            &quote,
            NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: cache.issuer_id.clone(),
            },
            1e-4,
        ),
        gamma_s0: if let Some(base) = &gamma_base {
            ConvertibleRiskChannel {
                derivative: Some(ConvertibleMarginRiskValues::from_array(
                    std::array::from_fn(|i| {
                        second_run
                            .paths
                            .iter()
                            .zip(&base.paths)
                            .map(|(a, b)| {
                                (a[i].d2[0][0] - b[i].d2[0][0] - a[i].d1[0] + b[i].d1[0])
                                    / cache.spot
                                    / cache.spot
                                    / second_run.paths.len() as f64
                            })
                            .sum()
                    }),
                )),
                status: if base.kink {
                    RiskChannelStatus::AtKink
                } else {
                    status
                },
            }
        } else {
            ConvertibleRiskChannel::unavailable()
        },
        d_incremental_xva_dq: ConvertibleRiskChannel {
            derivative: Some(second_run.derivative(1)),
            status,
        },
        d2_incremental_xva_dq2: curvature(1, 1, 1.0),
        d2_incremental_xva_dq_ds0: if spot_lane.is_some_and(|d| cache.data.supported[d]) {
            curvature(0, 1, cache.spot)
        } else {
            ConvertibleRiskChannel::unavailable()
        },
        parameter_response_sources: if cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        {
            vec![ParameterResponseSource::FrozenSurfaceMap]
        } else {
            cache
                .data
                .config
                .responses
                .iter()
                .map(|r| r.patch.source)
                .chain(
                    cache
                        .data
                        .config
                        .settlement_cash
                        .iter()
                        .flat_map(|c| c.paths.iter().flatten())
                        .flat_map(|r| &r.parameter_tangents)
                        .map(|t| t.source),
                )
                .chain(candidate.response_sources.iter().copied())
                .fold(Vec::new(), |mut v, s| {
                    if !v.contains(&s) {
                        v.push(s);
                    }
                    v
                })
        },
        scope: cache.scope,
        equity_id: cache.equity_id.clone(),
        issuer_id: cache.issuer_id.clone(),
        quote,
        limits: Vec::new(),
    };
    result.delta_s0.derivative = result.delta_s0.derivative.map(|d| d.divided(cache.spot));
    if [
        &result.delta_s0,
        &result.vega_sigma0,
        &result.dv01_r0,
        &result.cs01_h0,
        &result.gamma_s0,
        &result.d_incremental_xva_dq,
        &result.d2_incremental_xva_dq2,
        &result.d2_incremental_xva_dq_ds0,
    ]
    .iter()
    .any(|c| c.derivative.is_some_and(|d| !d.valid()))
    {
        return Err(AscotXvaError::Numerical(
            "pre-deal Greek unit conversion overflow",
        ));
    }
    result.quote.work.ledger_sweeps += 1 + usize::from(gamma_available);
    result.limits = evaluate_predeal_limits(cache, &result.quote, limits)?;
    let gamma_se = gamma_base.as_ref().and_then(|base| {
        paired_margin_se(
            &second_run
                .paths
                .iter()
                .zip(&base.paths)
                .map(|(a, b)| {
                    std::array::from_fn(|i| {
                        (a[i].d2[0][0] - b[i].d2[0][0] - a[i].d1[0] + b[i].d1[0])
                            / cache.spot
                            / cache.spot
                    })
                })
                .collect::<Vec<_>>(),
        )
    });
    Ok((result, gamma_se))
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertiblePreDealMetric {
    TotalXvaCost,
    MarketRisk {
        factor: NettingXvaRiskFactor,
        scale: f64,
    },
    PostedIm {
        native_node: usize,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertiblePreDealView {
    Augmented,
    Incremental,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealLimit {
    pub id: String,
    pub metric: ConvertiblePreDealMetric,
    pub view: ConvertiblePreDealView,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertiblePreDealLimitStatus {
    Satisfied,
    Breached,
    Unavailable,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealLimitResult {
    pub id: String,
    pub baseline: Option<f64>,
    pub augmented: Option<f64>,
    pub incremental: Option<f64>,
    pub lower_slack: Option<f64>,
    pub upper_slack: Option<f64>,
    pub status: ConvertiblePreDealLimitStatus,
}
impl ConvertiblePreDealLimitResult {
    fn valid(&self) -> bool {
        if self.id.trim().is_empty()
            || [
                self.baseline,
                self.augmented,
                self.incremental,
                self.lower_slack,
                self.upper_slack,
            ]
            .into_iter()
            .flatten()
            .any(|x| !x.is_finite())
            || self
                .baseline
                .zip(self.incremental)
                .zip(self.augmented)
                .is_some_and(|((b, d), a)| !netting_identity(a, &[b, d]))
        {
            return false;
        }
        let has_value = self.augmented.is_some() && self.incremental.is_some();
        let has_bound = self.lower_slack.is_some() || self.upper_slack.is_some();
        let breach = self
            .lower_slack
            .into_iter()
            .chain(self.upper_slack)
            .any(|s| s < 0.0);
        match self.status {
            ConvertiblePreDealLimitStatus::Unavailable => !has_value && !has_bound,
            ConvertiblePreDealLimitStatus::Satisfied => has_value && has_bound && !breach,
            ConvertiblePreDealLimitStatus::Breached => has_value && has_bound && breach,
        }
    }
}
fn validate_predeal_limit_inputs(limits: &[ConvertiblePreDealLimit]) -> Result<(), AscotXvaError> {
    let mut ids = std::collections::BTreeSet::new();
    for l in limits {
        if l.id.trim().is_empty()
            || !ids.insert(&l.id)
            || l.lower.into_iter().chain(l.upper).any(|x| !x.is_finite())
            || (l.lower.is_none() && l.upper.is_none())
            || l.lower.zip(l.upper).is_some_and(|(a, b)| a > b)
            || matches!(l.metric, ConvertiblePreDealMetric::MarketRisk {scale,..} if !scale.is_finite())
        {
            return Err(netting_input("invalid pre-deal limit"));
        }
    }
    Ok(())
}
fn evaluate_predeal_limits(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    quote: &IncrementalConvertibleTradeXvaReport,
    limits: &[ConvertiblePreDealLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    validate_predeal_limit_inputs(limits)?;
    limits
        .iter()
        .map(|l| {
            let (base, increment) = match &l.metric {
                ConvertiblePreDealMetric::TotalXvaCost => (
                    Some(quote.base.total_cost),
                    Some(quote.incremental.total_cost()),
                ),
                ConvertiblePreDealMetric::PostedIm { native_node: i } => (
                    quote.base.expected_posted_im.get(*i).copied(),
                    quote.expected_posted_im_change.get(*i).copied(),
                ),
                ConvertiblePreDealMetric::MarketRisk { factor, scale } => {
                    let d = cache.data.risk.factors.iter().position(|f| f == factor);
                    let ordinary = |s: &ConvertibleMarginSensitivity| {
                        (s.status != RiskChannelStatus::AtKink)
                            .then_some(s.derivative)
                            .flatten()
                    };
                    (
                        d.and_then(|d| ordinary(&quote.base.sensitivities[d]))
                            .map(|v| v.total_cost() * scale),
                        d.and_then(|d| ordinary(&quote.sensitivities[d]))
                            .map(|v| v.total_cost() * scale),
                    )
                }
            };
            let augmented = base.zip(increment).map(|(a, b)| a + b);
            let value = if l.view == ConvertiblePreDealView::Augmented {
                augmented
            } else {
                increment
            };
            if value.is_some_and(|x| !x.is_finite()) {
                return Err(netting_input("limit value overflow"));
            }
            let lower_slack = value.zip(l.lower).map(|(v, b)| v - b);
            let upper_slack = value.zip(l.upper).map(|(v, b)| b - v);
            if lower_slack
                .into_iter()
                .chain(upper_slack)
                .any(|s| !s.is_finite())
            {
                return Err(netting_input("limit slack overflow"));
            }
            Ok(ConvertiblePreDealLimitResult {
                id: l.id.clone(),
                baseline: base,
                augmented,
                incremental: increment,
                lower_slack,
                upper_slack,
                status: if value.is_none() {
                    ConvertiblePreDealLimitStatus::Unavailable
                } else if lower_slack.into_iter().chain(upper_slack).any(|s| s < 0.0) {
                    ConvertiblePreDealLimitStatus::Breached
                } else {
                    ConvertiblePreDealLimitStatus::Satisfied
                },
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleXvaHedgeInstrument {
    UnderlyingEquityForward,
    InterestRateSwap,
    CreditDefaultSwap,
}
/// Actual unit claims on the cache's path/mark grid, not a vector of constant Greeks.
#[derive(Clone, Debug)]
pub struct ConvertibleHedgeExposureNode {
    pub value: f64,
    pub discounted_paid_cash: f64,
    pub factor_sensitivities: Vec<f64>,
    pub value_derivatives: Vec<f64>,
    pub paid_cash_derivatives: Vec<f64>,
    /// Factor-major, then the cache's requested market direction order.
    pub sensitivity_derivatives: Vec<Vec<f64>>,
}
impl PreparedConvertibleXvaGreekCache<'_, '_, '_> {
    pub fn simulation_times(&self) -> &[f64] {
        &self.base.owner.times
    }
    pub fn mark_indices(&self) -> &[usize] {
        &self.base.owner.mark_indices
    }
    pub fn scenario_paths(&self) -> &[Vec<ccb::HybridCbJointPoint>] {
        &self.base.owner.paths
    }
    pub fn risk_factors(&self) -> &[NettingXvaRiskFactor] {
        &self.data.risk.factors
    }
}
pub fn prepare_incremental_convertible_xva_hedge<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    id: &str,
    instrument: ConvertibleXvaHedgeInstrument,
    unit_face: f64,
    nodes: &[Vec<ConvertibleHedgeExposureNode>],
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    if id.trim().is_empty()
        || !unit_face.is_finite()
        || unit_face <= 0.0
        || nodes.len() != cache.data.tape.len()
    {
        return Err(netting_input("invalid hedge unit claim"));
    }
    let nf = cache.data.config.mapping.len();
    let nd = cache.data.risk.factors.len();
    let dual = |v: f64, d: &[f64]| {
        MarginDual::<MARGIN_LANES>::jet(v, |i| d.get(i).copied().unwrap_or(0.0), |_, _| 0.0)
    };
    let tape = nodes
        .iter()
        .map(|p| {
            if p.len() != cache.base.owner.mark_indices.len() {
                return Err(netting_input("hedge mark grid mismatch"));
            }
            p.iter()
                .map(|n| {
                    if n.factor_sensitivities.len() != nf
                        || n.sensitivity_derivatives.len() != nf
                        || n.value_derivatives.len() != nd
                        || n.paid_cash_derivatives.len() != nd
                        || n.sensitivity_derivatives.iter().any(|v| v.len() != nd)
                        || [n.value, n.discounted_paid_cash]
                            .iter()
                            .chain(&n.factor_sensitivities)
                            .chain(&n.value_derivatives)
                            .chain(&n.paid_cash_derivatives)
                            .chain(n.sensitivity_derivatives.iter().flatten())
                            .any(|x| !x.is_finite())
                    {
                        return Err(netting_input("invalid hedge exposure/risk tape"));
                    }
                    Ok(MarginNode {
                        value: dual(n.value, &n.value_derivatives),
                        paid: dual(n.discounted_paid_cash, &n.paid_cash_derivatives),
                        factors: n
                            .factor_sensitivities
                            .iter()
                            .zip(&n.sensitivity_derivatives)
                            .map(|(&v, d)| dual(v, d))
                            .collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: false,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedIncrementalConvertibleTrade {
        owner: cache.base.owner,
        cache_identity: cache as *const _ as *const (),
        trade_id: format!("{instrument:?}:{id}"),
        unit_face,
        tape: std::sync::Arc::new(tape),
        binding: None,
        preparation_work: Default::default(),
        response_sources: Vec::new(),
        spot_second_supported: false,
    })
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IncrementalXvaHedgeGridConfig {
    pub min_lots: i64,
    pub max_lots: i64,
    pub face_per_lot: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleHedgeExecutionCost {
    pub fixed: f64,
    /// Signed cash per face, net of the theoretical clean PV.
    pub net_clean_cash_per_face: f64,
    pub half_spread: f64,
    pub impact: f64,
}
impl ConvertibleHedgeExecutionCost {
    fn validate(self) -> bool {
        [self.fixed, self.half_spread, self.impact]
            .into_iter()
            .all(nonnegative)
            && self.net_clean_cash_per_face.is_finite()
    }
    fn at(self, face: f64) -> f64 {
        if face == 0.0 {
            0.0
        } else {
            self.fixed
                + self.net_clean_cash_per_face * face
                + self.half_spread * face.abs()
                + 0.5 * self.impact * face * face
        }
    }
}
pub struct ConvertibleHedgeGridLeg<'a, 'g> {
    pub hedge: &'a PreparedIncrementalConvertibleTrade<'g>,
    pub grid: IncrementalXvaHedgeGridConfig,
    pub execution: ConvertibleHedgeExecutionCost,
}
pub struct ConvertibleHedgeSizingRequest<'a, 'g> {
    pub fixed_trades: &'a [(&'a PreparedIncrementalConvertibleTrade<'g>, f64)],
    pub hedges: &'a [ConvertibleHedgeGridLeg<'a, 'g>],
    pub limits: &'a [ConvertiblePreDealLimit],
    pub max_evaluations: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HedgeSearchStatus {
    GlobalGridOptimum,
    BudgetLimitedBestFound,
    InfeasibleGrid,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCombinedPreDealReport {
    pub base: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    pub signed_movements: Vec<(String, f64)>,
    pub augmented: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub expected_posted_im_change: Vec<f64>,
    pub expected_received_im_change: Vec<f64>,
    pub expected_capital_change: Vec<f64>,
    pub expected_exposure_change: Vec<f64>,
    pub expected_negative_exposure_change: Vec<f64>,
    pub standard_error: Option<[f64; 10]>,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
}
fn combined_report(
    q: IncrementalConvertibleTradeXvaReport,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
    limits: Vec<ConvertiblePreDealLimitResult>,
) -> ConvertibleCombinedPreDealReport {
    ConvertibleCombinedPreDealReport {
        base: q.base,
        signed_movements: legs.iter().map(|(c, f)| (c.trade_id.clone(), *f)).collect(),
        augmented: q.augmented,
        incremental: q.incremental,
        sensitivities: q.sensitivities,
        expected_posted_im_change: q.expected_posted_im_change,
        expected_received_im_change: q.expected_received_im_change,
        expected_capital_change: q.expected_capital_change,
        expected_exposure_change: q.expected_exposure_change,
        expected_negative_exposure_change: q.expected_negative_exposure_change,
        standard_error: q.standard_error,
        limits,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleHedgeSizingReport {
    pub status: HedgeSearchStatus,
    pub selected_lots: Option<Vec<i64>>,
    pub combined: Option<ConvertibleCombinedPreDealReport>,
    pub execution_cost: Option<f64>,
    pub objective: Option<f64>,
    pub evaluated_points: usize,
    pub feasible_points: usize,
    pub work: ConvertibleMarginWork,
}
pub fn solve_incremental_convertible_xva_hedge_sizing(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    request: &ConvertibleHedgeSizingRequest<'_, '_>,
) -> Result<ConvertibleHedgeSizingReport, AscotXvaError> {
    if request.hedges.is_empty() || request.hedges.len() > 8 || request.max_evaluations == 0 {
        return Err(netting_input("invalid bounded hedge search"));
    }
    validate_predeal_limit_inputs(request.limits)?;
    let mut counts = Vec::new();
    let mut total = 1usize;
    let mut ids = std::collections::BTreeSet::new();
    for h in request.hedges {
        let count = h
            .grid
            .max_lots
            .checked_sub(h.grid.min_lots)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or(netting_input("invalid/overflowed lot range"))?;
        if !h.grid.face_per_lot.is_finite()
            || h.grid.face_per_lot <= 0.0
            || !h.execution.validate()
            || !ids.insert(&h.hedge.trade_id)
            || h.grid
                .min_lots
                .unsigned_abs()
                .max(h.grid.max_lots.unsigned_abs())
                > (1u64 << 53)
        {
            return Err(netting_input(
                "invalid hedge grid, identity or execution costs",
            ));
        }
        for lot in [h.grid.min_lots, h.grid.max_lots] {
            let face = lot as f64 * h.grid.face_per_lot;
            check_prepared_candidate(cache, h.hedge, face)?;
            if !h.execution.at(face).is_finite() {
                return Err(netting_input("hedge execution cost overflow"));
            }
        }
        counts.push(count);
        total = total
            .checked_mul(count)
            .ok_or(netting_input("hedge grid size overflow"))?;
    }
    let mut result = ConvertibleHedgeSizingReport {
        status: HedgeSearchStatus::BudgetLimitedBestFound,
        selected_lots: None,
        combined: None,
        execution_cost: None,
        objective: None,
        evaluated_points: 0,
        feasible_points: 0,
        work: Default::default(),
    };
    let mut best_size = f64::INFINITY;
    for index in 0..total.min(request.max_evaluations) {
        let mut index = index;
        let lots: Vec<_> = request
            .hedges
            .iter()
            .zip(&counts)
            .map(|(h, &n)| {
                let lot = h.grid.min_lots + (index % n) as i64;
                index /= n;
                lot
            })
            .collect();
        let mut legs = request.fixed_trades.to_vec();
        let mut fee = 0.0;
        let mut size = 0.0;
        for (h, &lot) in request.hedges.iter().zip(&lots) {
            let face = lot as f64 * h.grid.face_per_lot;
            legs.push((h.hedge, face));
            fee += h.execution.at(face);
            size += face.abs();
        }
        let run = run_combined_predeal(cache, &legs)?;
        let quote = cache.base.owner.incremental_margin_report(
            &cache.data,
            &run,
            "combined",
            0.0,
            Default::default(),
        )?;
        let limits = evaluate_predeal_limits(cache, &quote, request.limits)?;
        result.evaluated_points += 1;
        if limits
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            continue;
        }
        result.feasible_points += 1;
        let objective = quote.incremental.total_cost() + fee;
        if !objective.is_finite() || !size.is_finite() {
            return Err(netting_input("hedge objective overflow"));
        }
        let better = result.objective.is_none_or(|b| {
            objective
                .total_cmp(&b)
                .then(size.total_cmp(&best_size))
                .then(lots.cmp(result.selected_lots.as_ref().unwrap()))
                .is_lt()
        });
        if better {
            best_size = size;
            result.objective = Some(objective);
            result.execution_cost = Some(fee);
            result.selected_lots = Some(lots);
            result.combined = Some(combined_report(quote, &legs, limits));
        }
    }
    result.work.ledger_sweeps = result.evaluated_points;
    if result.evaluated_points == total {
        result.status = if result.combined.is_some() {
            HedgeSearchStatus::GlobalGridOptimum
        } else {
            HedgeSearchStatus::InfeasibleGrid
        };
    }
    Ok(result)
}

// Exact sorting first, then anchored (not transitively chained) ulp clusters.
// Native call representatives win; aliases retain every original observation.
fn cluster_times(
    mut times: Vec<f64>,
    native: &[f64],
) -> (Vec<f64>, std::collections::BTreeMap<u64, usize>) {
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let mut canonical = Vec::new();
    let mut aliases = std::collections::BTreeMap::new();
    let mut start = 0;
    while start < times.len() {
        let anchor = times[start];
        let mut end = start + 1;
        while end < times.len() && same_timestamp(anchor, times[end]) {
            end += 1;
        }
        let representative = times[start..end]
            .iter()
            .copied()
            .find(|t| native.iter().any(|n| n.to_bits() == t.to_bits()))
            .unwrap_or(anchor);
        for t in &times[start..end] {
            aliases.insert(t.to_bits(), canonical.len());
        }
        canonical.push(representative);
        start = end;
    }
    (canonical, aliases)
}
fn same_timestamp(a: f64, b: f64) -> bool {
    (a - b).abs() <= 4.0 * f64::EPSILON * (1.0 + a.abs().max(b.abs()))
}

/// Owns prepared legal books on one market/issuer realization. Reporting indices
/// remain native: another set's dates never cause a VM or IM call.
pub struct PreparedConvertibleXvaRoutingUniverse<'a> {
    sets: Vec<PreparedConvertibleNettingSetXva<'a>>,
    pub generated_paths: usize,
    time_aliases: std::collections::BTreeMap<u64, usize>,
}
impl<'a> PreparedConvertibleXvaRoutingUniverse<'a> {
    pub fn new(sets: Vec<PreparedConvertibleNettingSetXva<'a>>) -> Result<Self, AscotXvaError> {
        Self::with_observations(sets, &[])
    }
    fn with_observations(
        mut sets: Vec<PreparedConvertibleNettingSetXva<'a>>,
        observations: &[f64],
    ) -> Result<Self, AscotXvaError> {
        use std::collections::{BTreeMap, BTreeSet};
        let first = sets
            .first()
            .ok_or(netting_input("empty routing universe"))?;
        let seed = first.config.seed;
        let training_paths = first.config.training_paths;
        let evaluation_paths = first.config.evaluation_paths;
        let own = first.config.csa.own_entity_id;
        let own_hazard = first.config.factors.own_hazard_rate;
        let currency = first.config.csa.currency;
        let rate_loadings = first.config.factors.rate_loadings.clone();
        let mut ids = BTreeSet::new();
        let mut issuers: BTreeMap<&str, (&PreparedHybridCbModel, Vec<f64>)> = BTreeMap::new();
        let mut equities: BTreeMap<&str, (&PreparedHybridCbModel, &str, Vec<f64>)> =
            BTreeMap::new();
        let mut cps = BTreeMap::new();
        let mut times = Vec::new();
        let mut marks = Vec::new();
        for set in &sets {
            let f = set.config.factors;
            if !ids.insert(set.config.csa.netting_set_id)
                || set.config.seed != seed
                || set.config.training_paths != training_paths
                || set.config.evaluation_paths != evaluation_paths
                || set.config.csa.currency != currency
                || set.config.csa.own_entity_id != own
                || f.own_hazard_rate != own_hazard
                || f.rate_loadings != rate_loadings
            {
                return Err(netting_input(
                    "incompatible routing identities, scenario budget or domestic factors",
                ));
            }
            let cp = ccb::HybridCbJointCounterparty {
                base_hazard: f.counterparty_base_hazard,
                mean_reversion: f.counterparty_mean_reversion,
                log_volatility: f.counterparty_log_volatility,
                loadings: f.counterparty_loadings.clone(),
            };
            if let Some(old) = cps.insert(set.config.csa.counterparty_id, cp.clone())
                && (old.base_hazard != cp.base_hazard
                    || old.mean_reversion != cp.mean_reversion
                    || old.log_volatility != cp.log_volatility
                    || old.loadings != cp.loadings)
            {
                return Err(netting_input("contradictory named counterparty laws"));
            }
            times.extend_from_slice(&set.times);
            marks.extend(set.mark_indices.iter().map(|&i| set.times[i]));
            for t in &set.trades {
                let p = t.prepared;
                let il = f.issuer_loadings[t.issuer_id].clone();
                if let Some((old, loading)) = issuers.get(t.issuer_id) {
                    p.validate_issuer_compatibility(old)?;
                    if *loading != il {
                        return Err(netting_input("contradictory shared issuer loadings"));
                    }
                }
                if issuers.get(t.issuer_id).is_none_or(
                    |(old, _): &(&PreparedHybridCbModel, Vec<f64>)| {
                        old.times().last() < p.times().last()
                    },
                ) {
                    issuers.insert(t.issuer_id, (p, il));
                }
                let el = f.equity_loadings[t.equity_id].clone();
                if let Some((old, issuer, loading)) = equities.get(t.equity_id) {
                    let old: &&PreparedHybridCbModel = old;
                    if *issuer != t.issuer_id
                        || *loading != el
                        || old.market() != p.market()
                        || old.model() != p.model()
                        || old.steps_per_year() != p.steps_per_year()
                    {
                        return Err(netting_input("contradictory shared equity/issuer law"));
                    }
                }
                if equities.get(t.equity_id).is_none_or(
                    |(old, _, _): &(&PreparedHybridCbModel, &str, Vec<f64>)| {
                        old.times().last() < p.times().last()
                    },
                ) {
                    equities.insert(t.equity_id, (p, t.issuer_id, el));
                }
            }
        }
        if issuers.keys().any(|id| cps.contains_key(id) || *id == own) {
            return Err(netting_input("issuer/CP/own overlap is not admitted"));
        }
        times.extend_from_slice(observations);
        let native: Vec<_> = sets
            .iter()
            .flat_map(|s| s.config.horizon_times.iter().copied())
            .collect();
        let (times, time_aliases) = cluster_times(times, &native);
        marks.sort_by(f64::total_cmp);
        marks.dedup();
        if (training_paths + evaluation_paths)
            .checked_mul(times.len())
            .and_then(|n| n.checked_mul(sets.len()))
            .is_none_or(|n| n > 4_000_000)
        {
            return Err(netting_input("routing scenario workspace bound exceeded"));
        }
        let issuer_ids: Vec<_> = issuers.keys().copied().collect();
        let equity_ids: Vec<_> = equities.keys().copied().collect();
        let cp_ids: Vec<_> = cps.keys().copied().collect();
        let sampler = ccb::HybridCbJointSampler::new_routing(
            &times,
            &rate_loadings,
            issuers
                .values()
                .map(|(p, l)| ccb::HybridCbJointIssuer {
                    prepared: p,
                    loadings: l.clone(),
                })
                .collect(),
            equities
                .values()
                .map(|(p, i, l)| ccb::HybridCbJointEquity {
                    prepared: p,
                    issuer_index: issuer_ids.binary_search(i).unwrap(),
                    loadings: l.clone(),
                })
                .collect(),
            cps.values().cloned().collect(),
            seed,
        )?;
        let training = (0..training_paths)
            .map(|p| sampler.sample_path(seed ^ 0x5452_4149_4e49_4e47, p))
            .collect::<Result<Vec<_>, _>>()?;
        let evaluation = (0..evaluation_paths)
            .map(|p| {
                sampler.sample_path_with_tangents(
                    seed ^ 0x4556_414c_5541_5445,
                    p,
                    &[ccb::HybridCbRiskDirection::CounterpartyBaseHazard],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for set in &mut sets {
            // Scheduled ASCOT exercise geometry cannot be silently enlarged by routing.
            if set
                .trades
                .iter()
                .any(|t| matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }))
                && marks
                    .iter()
                    .any(|t| !set.mark_indices.iter().any(|&i| set.times[i] == *t))
            {
                return Err(netting_input(
                    "routing live ASCOT requires a common explicit exercise/strike grid",
                ));
            }
            let cp = cp_ids
                .binary_search(&set.config.csa.counterparty_id)
                .unwrap();
            set.sampler = sampler.for_counterparty(cp)?;
            set.times = times.clone();
            set.mark_indices = marks.iter().map(|t| time_aliases[&t.to_bits()]).collect();
            set.report_indices = set
                .config
                .horizon_times
                .iter()
                .map(|t| marks.binary_search_by(|x| x.total_cmp(t)).unwrap())
                .collect();
            set.equity_indices = set
                .trades
                .iter()
                .map(|t| equity_ids.binary_search(&t.equity_id).unwrap())
                .collect();
            set.issuer_indices = set
                .trades
                .iter()
                .map(|t| issuer_ids.binary_search(&t.issuer_id).unwrap())
                .collect();
            set.contexts = set
                .trades
                .iter()
                .map(|t| {
                    marks
                        .iter()
                        .map(|&time| {
                            if time >= *t.prepared.times().last().unwrap() {
                                return Ok(None);
                            }
                            let c = t.prepared.contract();
                            let rolled = ccb::resolve_contract(
                                c.spec.clone(),
                                &c.calendar,
                                c.valuation_date
                                    .add_days((time * 365.0 + 1e-10).floor() as i32),
                                None,
                            )?;
                            let slice = t
                                .surface
                                .slices()
                                .iter()
                                .find(|s| s.value.horizon_time() == time)
                                .ok_or(netting_input("routing union lacks a live pricing slice"))?;
                            if slice.value.event_state_key()
                                != &rolled.event_state_key(&rolled.calendar)
                            {
                                return Err(netting_input("routing legal-state mismatch"));
                            }
                            Ok(Some(rolled))
                        })
                        .collect::<Result<Vec<_>, AscotXvaError>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let select = |path: &[ccb::HybridCbJointPoint]| {
                path.iter()
                    .map(|p| {
                        let mut p = p.clone();
                        p.counterparty_hazard_integral = p.counterparty_hazard_integrals[cp];
                        p
                    })
                    .collect()
            };
            set.training_outer = training.iter().map(|p| select(p)).collect();
            set.paths = evaluation.iter().map(|p| select(&p.points)).collect();
            set.cp_path_tangents = evaluation
                .iter()
                .map(|p| {
                    p.tangents
                        .iter()
                        .map(|n| n[0].counterparty_hazard_integrals[cp])
                        .collect()
                })
                .collect();
            set.policy = vec![vec![AscotBasis::zeros(); marks.len()]; set.trades.len()];
            set.policy_identified = vec![vec![[false; 3]; marks.len()]; set.trades.len()];
            for i in 0..set.trades.len() {
                if matches!(
                    set.trades[i].payoff,
                    ConvertibleExposurePayoff::Ascot { .. }
                ) {
                    let rows = set
                        .training_outer
                        .iter()
                        .enumerate()
                        .map(|(p, outer)| {
                            set.trade_path(
                                outer,
                                i,
                                p,
                                set.config.mark_mode,
                                NettingPolicySelection {
                                    policy: None,
                                    frozen: None,
                                },
                                &mut NettingQueries::default(),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    (set.policy[i], set.policy_identified[i]) = fit_netting_policy(&rows)?;
                }
            }
            set.actions = set
                .paths
                .iter()
                .enumerate()
                .map(|(p, outer)| {
                    (0..set.trades.len())
                        .map(|i| {
                            Ok(set
                                .trade_path(
                                    outer,
                                    i,
                                    p,
                                    set.config.mark_mode,
                                    NettingPolicySelection {
                                        policy: Some(&set.policy[i]),
                                        frozen: None,
                                    },
                                    &mut NettingQueries::default(),
                                )?
                                .iter()
                                .map(|n| n.action)
                                .collect())
                        })
                        .collect::<Result<Vec<_>, AscotXvaError>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
        }
        Ok(Self {
            sets,
            generated_paths: training_paths + evaluation_paths,
            time_aliases,
        })
    }
    pub fn sets(&self) -> &[PreparedConvertibleNettingSetXva<'a>] {
        &self.sets
    }
}

pub struct PreparedConvertibleXvaRoutingCache<'u, 'c, 'p, 'a> {
    universe: &'u PreparedConvertibleXvaRoutingUniverse<'a>,
    nodes: &'u [PreparedConvertibleXvaGreekCache<'c, 'p, 'a>],
}
impl<'u, 'c, 'p, 'a> PreparedConvertibleXvaRoutingCache<'u, 'c, 'p, 'a> {
    pub fn new(
        universe: &'u PreparedConvertibleXvaRoutingUniverse<'a>,
        nodes: &'u [PreparedConvertibleXvaGreekCache<'c, 'p, 'a>],
    ) -> Result<Self, AscotXvaError> {
        if nodes.len() != universe.sets.len() || nodes.is_empty() {
            return Err(netting_input("routing cache count mismatch"));
        }
        for (node, owner) in nodes.iter().zip(&universe.sets) {
            if !std::ptr::eq(node.base.owner, owner)
                || node.scope != nodes[0].scope
                || node.data.risk.factors != nodes[0].data.risk.factors
                || node.data.config.mapping != nodes[0].data.config.mapping
            {
                return Err(netting_input(
                    "routing caches require shared ordered factor/Greek scope and universe ownership",
                ));
            }
        }
        Ok(Self { universe, nodes })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealRoute {
    pub route_id: String,
    pub destination: usize,
    /// Source set and incumbent trade ID. None is a new deal.
    pub source: Option<(usize, String)>,
    pub signed_face: f64,
    pub execution_fee: f64,
}
pub struct ConvertibleAuctionCandidate<'a> {
    pub candidate_id: &'a str,
    pub rfq_group: &'a str,
    pub spec: IncrementalConvertibleCandidateSpec<'a>,
    pub routes: &'a [ConvertiblePreDealRoute],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleAuctionMode {
    IndependentQuotes,
    BestSingle,
    BestBundle,
}
pub struct ConvertibleAuctionRequest<'a> {
    pub mode: ConvertibleAuctionMode,
    pub required_groups: &'a [String],
    pub max_selected: usize,
    pub max_evaluations: usize,
    /// One native-node limit list per set; global profile index-zipping is not admitted.
    pub limits: &'a [Vec<ConvertiblePreDealLimit>],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleRoutingSearchStatus {
    IndependentQuotes,
    GlobalGridOptimum,
    BudgetLimitedBestFound,
    InfeasibleGrid,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealRouteQuote {
    pub trade_binding: ConvertibleNettingTradeBinding,
    pub candidate_id: String,
    pub rfq_group: String,
    pub route: ConvertiblePreDealRoute,
    pub report: Option<ConvertibleRoutingBundleReport>,
    pub rejection: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleRoutingRiskFactor {
    SharedMarket(NettingXvaRiskFactor),
    CounterpartyHazard(String),
    OwnHazard(String),
    NettingSet {
        netting_set_id: String,
        factor: NettingXvaRiskFactor,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRoutingSensitivity {
    pub factor: ConvertibleRoutingRiskFactor,
    pub derivative: Option<ConvertibleMarginRiskValues>,
    pub standard_error: Option<[f64; 10]>,
    pub status: RiskChannelStatus,
}
fn routing_risk_factor(
    f: &NettingXvaRiskFactor,
    base: &ConvertibleNettingSetMarginRiskReport,
) -> ConvertibleRoutingRiskFactor {
    use NettingXvaRiskFactor as F;
    match f {
        F::CounterpartyBaseHazard => ConvertibleRoutingRiskFactor::CounterpartyHazard(
            base.xva_risk.base.counterparty_id.clone(),
        ),
        F::OwnHazardRate => {
            ConvertibleRoutingRiskFactor::OwnHazard(base.xva_risk.base.own_entity_id.clone())
        }
        F::BorrowFundingSpread | F::LendFundingSpread | F::ImFundingSpread | F::CapitalCostRate => {
            ConvertibleRoutingRiskFactor::NettingSet {
                netting_set_id: base.xva_risk.base.netting_set_id.clone(),
                factor: f.clone(),
            }
        }
        _ => ConvertibleRoutingRiskFactor::SharedMarket(f.clone()),
    }
}
fn merge_risk_status(a: RiskChannelStatus, b: RiskChannelStatus) -> RiskChannelStatus {
    let rank = |s| match s {
        RiskChannelStatus::Smooth => 0,
        RiskChannelStatus::OneSided => 1,
        RiskChannelStatus::BranchLocalMta => 2,
        RiskChannelStatus::AtKink => 3,
        RiskChannelStatus::Unavailable => 4,
    };
    if rank(a) >= rank(b) { a } else { b }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRoutingBundleReport {
    pub selected_route_ids: Vec<String>,
    pub sets: Vec<ConvertibleCombinedPreDealReport>,
    pub sensitivities: Vec<ConvertibleRoutingSensitivity>,
    pub incremental: ConvertibleMarginRiskValues,
    pub execution_fee: f64,
    pub objective: f64,
    pub all_in_value: f64,
    pub standard_error: Option<[f64; 10]>,
    pub ledger_sweeps: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleBatchPreDealXvaReport {
    pub bases: Vec<std::sync::Arc<ConvertibleNettingSetMarginRiskReport>>,
    pub scope: ConvertibleGreekScope,
    pub rows: Vec<ConvertiblePreDealRouteQuote>,
    pub selected: Option<ConvertibleRoutingBundleReport>,
    pub status: ConvertibleRoutingSearchStatus,
    pub evaluated_bundles: usize,
    pub total_bundles: Option<usize>,
    pub work: ConvertibleMarginWork,
}
impl ConvertibleRoutingBundleReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let mut ids = std::collections::BTreeSet::new();
        if self.sets.is_empty()
            || !self.incremental.valid()
            || !nonnegative(self.execution_fee)
            || !netting_identity(
                self.objective,
                &[self.incremental.total_cost(), self.execution_fee],
            )
            || !netting_identity(
                self.all_in_value,
                &[self.incremental.clean_value, -self.objective],
            )
            || self
                .standard_error
                .is_some_and(|s| s.iter().any(|x| !nonnegative(*x)))
            || self
                .selected_route_ids
                .iter()
                .any(|id| id.trim().is_empty() || !ids.insert(id))
        {
            return Err(netting_input("invalid routing bundle accounting"));
        }
        ids.clear();
        for set in &self.sets {
            set.base.validate()?;
            let mut limit_ids = std::collections::BTreeSet::new();
            if set
                .limits
                .iter()
                .any(|l| !l.valid() || !limit_ids.insert(&l.id))
            {
                return Err(netting_input("invalid pre-deal limit results"));
            }
            let profiles = [
                (&set.expected_posted_im_change, &set.base.expected_posted_im),
                (
                    &set.expected_received_im_change,
                    &set.base.expected_received_im,
                ),
                (&set.expected_capital_change, &set.base.expected_capital),
                (
                    &set.expected_exposure_change,
                    &set.base.xva_risk.base.expected_exposure,
                ),
                (
                    &set.expected_negative_exposure_change,
                    &set.base.xva_risk.base.expected_negative_exposure,
                ),
            ];
            if profiles.iter().any(|(d, b)| {
                d.len() != b.len()
                    || d.iter()
                        .zip(*b)
                        .any(|(d, b)| !d.is_finite() || !(*d + *b).is_finite() || *d + *b < -1e-10)
            }) || set
                .standard_error
                .is_some_and(|e| e.iter().any(|x| !nonnegative(*x)))
                || set.sensitivities.len() != set.base.sensitivities.len()
                || set
                    .sensitivities
                    .iter()
                    .zip(&set.base.sensitivities)
                    .any(|(a, b)| {
                        a.factor != b.factor
                            || a.standard_error
                                .is_some_and(|e| e.iter().any(|x| !nonnegative(*x)))
                            || (a.derivative.is_none() && a.standard_error.is_some())
                    })
            {
                return Err(netting_input("invalid routing profile or risk vector"));
            }
            if !ids.insert(&set.base.xva_risk.base.netting_set_id)
                || !set.augmented.valid()
                || !set.incremental.valid()
                || set
                    .signed_movements
                    .iter()
                    .any(|(id, f)| id.trim().is_empty() || !f.is_finite())
                || set
                    .augmented
                    .components()
                    .into_iter()
                    .zip(set.base.values().components())
                    .zip(set.incremental.components())
                    .any(|((a, b), d)| !netting_identity(a, &[b, d]))
                || set.sensitivities.iter().any(|s| {
                    s.derivative.is_some_and(|d| !d.valid())
                        || (s.derivative.is_none() != (s.status == RiskChannelStatus::Unavailable))
                })
            {
                return Err(netting_input("invalid set routing reconciliation"));
            }
        }
        let mut expected: Vec<(
            ConvertibleRoutingRiskFactor,
            Option<ConvertibleMarginRiskValues>,
            RiskChannelStatus,
        )> = Vec::new();
        for set in &self.sets {
            for channel in &set.sensitivities {
                let factor = routing_risk_factor(&channel.factor, &set.base);
                if let Some((_, value, status)) = expected.iter_mut().find(|(f, _, _)| *f == factor)
                {
                    *value = value.zip(channel.derivative).map(|(a, b)| {
                        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
                            a.components()[i] + b.components()[i]
                        }))
                    });
                    *status = merge_risk_status(*status, channel.status);
                } else {
                    expected.push((factor, channel.derivative, channel.status));
                }
            }
        }
        if expected.len() != self.sensitivities.len()
            || self
                .sensitivities
                .iter()
                .zip(expected)
                .any(|(s, (f, d, status))| {
                    s.factor != f
                        || s.status != status
                        || s.derivative != d
                        || s.derivative.is_some_and(|x| !x.valid())
                        || s.standard_error
                            .is_some_and(|e| e.iter().any(|x| !nonnegative(*x)))
                        || (s.derivative.is_none() && s.standard_error.is_some())
                })
        {
            return Err(netting_input("portfolio/set risk reconciliation failed"));
        }
        for i in 0..10 {
            if !netting_identity(
                self.incremental.components()[i],
                &self
                    .sets
                    .iter()
                    .map(|s| s.incremental.components()[i])
                    .collect::<Vec<_>>(),
            ) {
                return Err(netting_input("portfolio/set routing reconciliation failed"));
            }
        }
        Ok(())
    }
}
impl ConvertibleBatchPreDealXvaReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.bases.is_empty() {
            return Err(netting_input("missing routing base bindings"));
        }
        for base in &self.bases {
            base.validate()?;
        }
        let first = &self.bases[0].xva_risk;
        let mut base_ids = std::collections::BTreeSet::new();
        for base in &self.bases {
            let report = &base.xva_risk;
            if !base_ids.insert(&report.base.netting_set_id)
                || report.base.as_of != first.base.as_of
                || report.base.currency != first.base.currency
                || report.base.own_entity_id != first.base.own_entity_id
                || report.trade_bindings.iter().any(|t| {
                    t.market.discount_curve != first.trade_bindings[0].market.discount_curve
                        || t.model.rate_mean_reversion
                            != first.trade_bindings[0].model.rate_mean_reversion
                        || t.model.rate_volatility != first.trade_bindings[0].model.rate_volatility
                })
            {
                return Err(netting_input("incompatible pre-deal base financial scope"));
            }
        }
        match (self.status, self.total_bundles) {
            (ConvertibleRoutingSearchStatus::IndependentQuotes, None)
                if self.evaluated_bundles == 0 => {}
            (
                ConvertibleRoutingSearchStatus::GlobalGridOptimum
                | ConvertibleRoutingSearchStatus::InfeasibleGrid,
                Some(total),
            ) if self.evaluated_bundles == total => {}
            (ConvertibleRoutingSearchStatus::BudgetLimitedBestFound, Some(total))
                if self.evaluated_bundles < total => {}
            _ => return Err(netting_input("routing search completion count mismatch")),
        }
        let mut ids = std::collections::BTreeSet::new();
        for row in &self.rows {
            if row.candidate_id.trim().is_empty()
                || row.rfq_group.trim().is_empty()
                || !ids.insert(&row.route.route_id)
                || row.report.is_some() == row.rejection.is_some()
                || !row.route.signed_face.is_finite()
                || !nonnegative(row.route.execution_fee)
            {
                return Err(netting_input("invalid pre-deal route row"));
            }
            if row.route.destination >= self.bases.len()
                || row
                    .route
                    .source
                    .as_ref()
                    .is_some_and(|(i, _)| *i >= self.bases.len())
            {
                return Err(netting_input("route set index mismatch"));
            }
            if let Some(report) = &row.report {
                report.validate()?;
                validate_routing_movements(report, &[row])?;
                if report.sets.len() != self.bases.len()
                    || report
                        .sets
                        .iter()
                        .zip(&self.bases)
                        .any(|(s, b)| s.base != *b)
                {
                    return Err(netting_input("route base financial binding mismatch"));
                }
                if report.selected_route_ids != [row.route.route_id.clone()]
                    || report.execution_fee != row.route.execution_fee
                {
                    return Err(netting_input("route quote identity mismatch"));
                }
            }
        }
        if let Some(selected) = &self.selected {
            selected.validate()?;
            if selected.sets.len() != self.bases.len()
                || selected
                    .sets
                    .iter()
                    .zip(&self.bases)
                    .any(|(s, b)| s.base != *b)
            {
                return Err(netting_input("selected base financial binding mismatch"));
            }
            let rows: Vec<_> = selected
                .selected_route_ids
                .iter()
                .map(|id| {
                    self.rows
                        .iter()
                        .find(|r| r.route.route_id == *id)
                        .ok_or(netting_input("unknown/rejected selected route"))
                })
                .collect::<Result<_, _>>()?;
            validate_routing_movements(selected, &rows)?;
            let mut groups = std::collections::BTreeSet::new();
            if rows.iter().any(|r| !groups.insert(&r.rfq_group))
                || !netting_identity(
                    selected.execution_fee,
                    &rows
                        .iter()
                        .map(|r| r.route.execution_fee)
                        .collect::<Vec<_>>(),
                )
            {
                return Err(netting_input("selected RFQ or fee inconsistency"));
            }
        }
        if (self.status == ConvertibleRoutingSearchStatus::GlobalGridOptimum
            && self.selected.is_none())
            || (matches!(
                self.status,
                ConvertibleRoutingSearchStatus::IndependentQuotes
                    | ConvertibleRoutingSearchStatus::InfeasibleGrid
            ) && self.selected.is_some())
        {
            return Err(netting_input("inconsistent routing completion status"));
        }
        Ok(())
    }
}
struct CachedRoutingReplay {
    quote: IncrementalConvertibleTradeXvaReport,
    path_values: Vec<[f64; 10]>,
    path_derivatives: Vec<Vec<[f64; 10]>>,
}
type RoutingReplayRows =
    std::collections::BTreeMap<Vec<(usize, u64)>, std::sync::Arc<CachedRoutingReplay>>;
struct RoutingReplayCache {
    sets: Vec<RoutingReplayRows>,
    remaining_values: usize,
}
fn evaluate_routing_bundle(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    prepared: &[Option<Vec<PreparedIncrementalConvertibleTrade<'_>>>],
    choices: &[(usize, &ConvertiblePreDealRoute)],
    limits: &[Vec<ConvertiblePreDealLimit>],
    memo: &mut Option<RoutingReplayCache>,
    total_sweeps: &mut usize,
) -> Result<ConvertibleRoutingBundleReport, AscotXvaError> {
    let mut legs: Vec<Vec<(&PreparedIncrementalConvertibleTrade<'_>, f64)>> =
        vec![Vec::new(); cache.nodes.len()];
    let mut consumption = std::collections::BTreeMap::<(usize, &str), f64>::new();
    let mut fee = 0.0;
    for &(candidate, route) in choices {
        let tapes = prepared[candidate].as_ref().ok_or(netting_input(
            "candidate pricing/risk preparation unavailable",
        ))?;
        fee += route.execution_fee;
        if let Some((source, id)) = &route.source {
            let incumbent = cache.universe.sets[*source]
                .trades
                .iter()
                .find(|t| t.trade_id == id)
                .ok_or(netting_input("novation source does not own trade"))?;
            let binding = tapes[*source]
                .binding
                .as_ref()
                .ok_or(netting_input("novation requires a typed claim binding"))?;
            if incumbent.prepared.contract() != &binding.contract
                || incumbent.prepared.market() != &binding.market
                || incumbent.prepared.model() != &binding.model
                || incumbent.payoff != binding.payoff
                || incumbent.issuer_id != binding.issuer_id
                || incumbent.equity_id != binding.equity_id
            {
                return Err(netting_input(
                    "novation source claim/unit-face identity differs",
                ));
            }
            if route.signed_face != 0.0
                && route.signed_face.signum() != incumbent.signed_face_notional.signum()
            {
                return Err(netting_input("novation quantity has the wrong source sign"));
            }
            if *source != route.destination {
                let used = consumption.entry((*source, id.as_str())).or_default();
                *used += route.signed_face;
                if !used.is_finite() || used.abs() > incumbent.signed_face_notional.abs() {
                    return Err(netting_input("novation exceeds original source capacity"));
                }
                legs[*source].push((&tapes[*source], -route.signed_face));
                legs[route.destination].push((&tapes[route.destination], route.signed_face));
            } else if route.signed_face.abs() > incumbent.signed_face_notional.abs() {
                return Err(netting_input("same-set novation exceeds source capacity"));
            }
        } else {
            legs[route.destination].push((&tapes[route.destination], route.signed_face));
        }
    }
    if !fee.is_finite() {
        return Err(netting_input("routing fees overflow"));
    }
    let mut sets = Vec::new();
    let mut path_differences = vec![[0.0; 10]; cache.nodes[0].data.path_results.len()];
    let mut sensitivities: Vec<ConvertibleRoutingSensitivity> = Vec::new();
    let mut risk_paths: Vec<Vec<[f64; 10]>> = Vec::new();
    let mut sweeps = 0;
    for (k, node) in cache.nodes.iter().enumerate() {
        // Include the entire ordered signed unit-tape list. No standalone cost
        // additivity or nonnegative-cost pruning is assumed.
        let key: Vec<_> = legs[k]
            .iter()
            .map(|(c, f)| (std::sync::Arc::as_ptr(&c.tape) as usize, f.to_bits()))
            .collect();
        let hit = memo.as_ref().and_then(|m| m.sets[k].get(&key)).cloned();
        let replay = if let Some(hit) = hit {
            hit
        } else {
            let run = if legs[k].is_empty() {
                let r = &node.data.report;
                LedgerRun {
                    paths: node.data.path_results.clone(),
                    profiles: [
                        r.expected_posted_im.clone(),
                        r.expected_received_im.clone(),
                        r.expected_capital.clone(),
                        r.xva_risk.base.expected_exposure.clone(),
                        r.xva_risk.base.expected_negative_exposure.clone(),
                    ],
                    pfe: vec![],
                    vm: vec![],
                    vm_transfer: vec![],
                    kink: false,
                }
            } else {
                sweeps += 1;
                *total_sweeps += 1;
                run_combined_predeal(node, &legs[k])?
            };
            let quote = node.base.owner.incremental_margin_report(
                &node.data,
                &run,
                "combined",
                0.0,
                Default::default(),
            )?;
            let replay = std::sync::Arc::new(CachedRoutingReplay {
                quote,
                path_values: run.paths.iter().map(|p| p.map(|x| x.val)).collect(),
                path_derivatives: (0..node.data.risk.factors.len())
                    .map(|d| run.paths.iter().map(|p| p.map(|x| x.d[d])).collect())
                    .collect(),
            });
            if let Some(m) = memo.as_mut() {
                let values = replay.path_values.len() * 10 * (1 + replay.path_derivatives.len());
                if m.remaining_values >= values {
                    m.remaining_values -= values;
                    m.sets[k].insert(key, replay.clone());
                }
            }
            replay
        };
        for ((out, a), b) in path_differences
            .iter_mut()
            .zip(&replay.path_values)
            .zip(&node.data.path_results)
        {
            for i in 0..10 {
                out[i] += a[i] - b[i].val;
            }
        }
        for (d, channel) in replay.quote.sensitivities.iter().enumerate() {
            let factor = routing_risk_factor(&channel.factor, &replay.quote.base);
            let index = if let Some(i) = sensitivities.iter().position(|s| s.factor == factor) {
                i
            } else {
                sensitivities.push(ConvertibleRoutingSensitivity {
                    factor,
                    derivative: Some(ConvertibleMarginRiskValues::default()),
                    standard_error: None,
                    status: RiskChannelStatus::Smooth,
                });
                risk_paths.push(vec![[0.0; 10]; path_differences.len()]);
                sensitivities.len() - 1
            };
            let current = &mut sensitivities[index];
            current.status = merge_risk_status(current.status, channel.status);
            current.derivative = current.derivative.zip(channel.derivative).map(|(a, b)| {
                ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
                    a.components()[i] + b.components()[i]
                }))
            });
            for ((out, a), b) in risk_paths[index]
                .iter_mut()
                .zip(&replay.path_derivatives[d])
                .zip(&node.data.path_results)
            {
                for i in 0..10 {
                    out[i] += a[i] - b[i].d[d];
                }
            }
        }
        let checked = evaluate_predeal_limits(node, &replay.quote, &limits[k])?;
        if checked
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            return Err(netting_input("routing limit breached or unavailable"));
        }
        sets.push(combined_report(replay.quote.clone(), &legs[k], checked));
    }
    for (channel, paths) in sensitivities.iter_mut().zip(&risk_paths) {
        channel.standard_error = channel.derivative.and_then(|_| paired_margin_se(paths));
    }
    let incremental = ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
        sets.iter().map(|s| s.incremental.components()[i]).sum()
    }));
    let mut selected_route_ids: Vec<_> = choices.iter().map(|(_, r)| r.route_id.clone()).collect();
    selected_route_ids.sort();
    let report = ConvertibleRoutingBundleReport {
        selected_route_ids,
        sets,
        sensitivities,
        incremental,
        execution_fee: fee,
        objective: incremental.total_cost() + fee,
        all_in_value: incremental.all_in_value() - fee,
        standard_error: paired_margin_se(&path_differences),
        ledger_sweeps: sweeps,
    };
    report.validate()?;
    Ok(report)
}
pub fn evaluate_batch_predeal_convertible_xva_and_novation(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    evaluate_batch_predeal_impl(cache, candidates, request, true)
}

/// Matched warm reference: prepares each candidate separately for each legal set.
pub fn evaluate_batch_predeal_convertible_xva_and_novation_sequential(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    evaluate_batch_predeal_impl(cache, candidates, request, false)
}
fn evaluate_batch_predeal_impl(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
    reuse: bool,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    if candidates.is_empty()
        || candidates.len() > 64
        || request.max_evaluations == 0
        || request.limits.len() != cache.nodes.len()
        || candidates
            .iter()
            .try_fold(0usize, |n, c| n.checked_add(c.routes.len()))
            .is_none_or(|n| n > 4096)
    {
        return Err(netting_input("invalid batch request dimensions/budget"));
    }
    for limits in request.limits {
        validate_predeal_limit_inputs(limits)?;
    }
    let mut candidate_ids = std::collections::BTreeSet::new();
    let mut route_ids = std::collections::BTreeSet::new();
    let mut groups: Vec<&str> = Vec::new();
    let mut choices: Vec<Vec<(usize, &ConvertiblePreDealRoute)>> = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        if c.candidate_id.trim().is_empty()
            || c.rfq_group.trim().is_empty()
            || !candidate_ids.insert(c.candidate_id)
            || c.routes.is_empty()
        {
            return Err(netting_input("invalid/duplicate candidate or RFQ"));
        }
        if !c.spec.trade.signed_face_notional.is_finite() {
            return Err(netting_input("nonfinite candidate notional"));
        }
        for set in &cache.universe.sets {
            for trade in &set.trades {
                if (trade.trade_id == c.spec.trade.trade_id
                    || trade.prepared.contract().spec.spec.id
                        == c.spec.trade.prepared.contract().spec.spec.id)
                    && (trade.prepared.contract() != c.spec.trade.prepared.contract()
                        || trade.prepared.market() != c.spec.trade.prepared.market()
                        || trade.payoff != c.spec.trade.payoff
                        || trade.issuer_id != c.spec.trade.issuer_id
                        || trade.equity_id != c.spec.trade.equity_id)
                {
                    return Err(netting_input(
                        "candidate contradicts a routing book identity",
                    ));
                }
            }
        }
        let group = if let Some(g) = groups.iter().position(|g| *g == c.rfq_group) {
            g
        } else {
            groups.push(c.rfq_group);
            choices.push(Vec::new());
            groups.len() - 1
        };
        for r in c.routes {
            if r.route_id.trim().is_empty()
                || !route_ids.insert(&r.route_id)
                || r.destination >= cache.nodes.len()
                || r.source
                    .as_ref()
                    .is_some_and(|(s, _)| *s >= cache.nodes.len())
                || !r.signed_face.is_finite()
                || !nonnegative(r.execution_fee)
            {
                return Err(netting_input("invalid/duplicate route or monetary input"));
            }
            choices[group].push((i, r));
        }
    }
    let mut required = std::collections::BTreeSet::new();
    if request
        .required_groups
        .iter()
        .any(|g| !groups.contains(&g.as_str()) || !required.insert(g.as_str()))
    {
        return Err(netting_input("invalid/duplicate required RFQ group"));
    }
    let mut work = ConvertibleMarginWork::default();
    let mut prepared = Vec::new();
    let mut preparation_errors = Vec::new();
    for c in candidates {
        let source = cache
            .nodes
            .iter()
            .position(|n| {
                n.base.owner.trades.iter().any(|t| {
                    t.equity_id == c.spec.trade.equity_id && t.issuer_id == c.spec.trade.issuer_id
                })
            })
            .ok_or(netting_input(
                "candidate entity requires routing-universe reprepare",
            ))?;
        match prepare_incremental_convertible_trade(&cache.nodes[source], &c.spec) {
            Ok(p) => {
                work.value_gradient_hessian_queries +=
                    p.preparation_work.value_gradient_hessian_queries;
                work.scalar_queries += p.preparation_work.scalar_queries;
                let mut tapes = Vec::new();
                for (index, n) in cache.nodes.iter().enumerate() {
                    if reuse || index == source {
                        tapes.push(PreparedIncrementalConvertibleTrade {
                            owner: n.base.owner,
                            cache_identity: n as *const _ as *const (),
                            trade_id: p.trade_id.clone(),
                            unit_face: p.unit_face,
                            tape: p.tape.clone(),
                            binding: p.binding.clone(),
                            preparation_work: Default::default(),
                            response_sources: p.response_sources.clone(),
                            spot_second_supported: p.spot_second_supported,
                        });
                    } else {
                        let separate = prepare_incremental_convertible_trade(n, &c.spec)?;
                        work.value_gradient_hessian_queries +=
                            separate.preparation_work.value_gradient_hessian_queries;
                        work.scalar_queries += separate.preparation_work.scalar_queries;
                        tapes.push(separate);
                    }
                }
                prepared.push(Some(tapes));
                preparation_errors.push(None);
            }
            Err(e) => {
                prepared.push(None);
                preparation_errors.push(Some(e.to_string()));
            }
        }
    }
    let mut total_sweeps = 0;
    let mut memo = reuse.then(|| RoutingReplayCache {
        sets: (0..cache.nodes.len())
            .map(|_| std::collections::BTreeMap::new())
            .collect(),
        remaining_values: 8_000_000,
    });
    let mut rows = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        for route in c.routes {
            let evaluated = if let Some(e) = &preparation_errors[i] {
                Err(e.clone())
            } else {
                evaluate_routing_bundle(
                    cache,
                    &prepared,
                    &[(i, route)],
                    request.limits,
                    &mut memo,
                    &mut total_sweeps,
                )
                .map_err(|e| e.to_string())
            };
            let (report, rejection) = match evaluated {
                Ok(r) => {
                    work.ledger_sweeps += r.ledger_sweeps;
                    (Some(r), None)
                }
                Err(e) => (None, Some(e)),
            };
            rows.push(ConvertiblePreDealRouteQuote {
                trade_binding: ConvertibleNettingTradeBinding {
                    trade_id: c.spec.trade.trade_id.into(),
                    issuer_id: c.spec.trade.issuer_id.into(),
                    equity_id: c.spec.trade.equity_id.into(),
                    signed_face_notional: 0.0,
                    contract: c.spec.trade.prepared.contract().clone(),
                    market: c.spec.trade.prepared.market().clone(),
                    model: *c.spec.trade.prepared.model(),
                    payoff: c.spec.trade.payoff.clone(),
                },
                candidate_id: c.candidate_id.into(),
                rfq_group: c.rfq_group.into(),
                route: route.clone(),
                report,
                rejection,
            });
        }
    }
    let mut report = ConvertibleBatchPreDealXvaReport {
        bases: cache.nodes.iter().map(|n| n.data.report.clone()).collect(),
        scope: cache.nodes[0].scope,
        rows,
        selected: None,
        status: ConvertibleRoutingSearchStatus::IndependentQuotes,
        evaluated_bundles: 0,
        total_bundles: None,
        work,
    };
    if request.mode == ConvertibleAuctionMode::IndependentQuotes {
        report.work.ledger_sweeps = total_sweeps;
        report.validate()?;
        return Ok(report);
    }
    let choices: Vec<Vec<Option<(usize, &ConvertiblePreDealRoute)>>> = groups
        .iter()
        .zip(choices)
        .map(|(g, rows)| {
            let mut choices: Vec<_> = rows.into_iter().map(Some).collect();
            if !required.contains(g) {
                choices.insert(0, None);
            }
            choices
        })
        .collect();
    let total = choices
        .iter()
        .try_fold(1usize, |n, c| n.checked_mul(c.len()))
        .ok_or(netting_input("routing finite search size overflow"))?;
    report.total_bundles = Some(total);
    for mut index in 0..total.min(request.max_evaluations) {
        let mut selected = Vec::new();
        for c in &choices {
            if let Some(row) = c[index % c.len()] {
                selected.push(row);
            }
            index /= c.len();
        }
        report.evaluated_bundles += 1;
        if selected.len() > request.max_selected
            || (request.mode == ConvertibleAuctionMode::BestSingle && selected.len() > 1)
        {
            continue;
        }
        if let Ok(bundle) = evaluate_routing_bundle(
            cache,
            &prepared,
            &selected,
            request.limits,
            &mut memo,
            &mut total_sweeps,
        ) {
            report.work.ledger_sweeps += bundle.ledger_sweeps;
            if report.selected.as_ref().is_none_or(|best| {
                bundle
                    .objective
                    .total_cmp(&best.objective)
                    .then(bundle.selected_route_ids.cmp(&best.selected_route_ids))
                    .is_lt()
            }) {
                report.selected = Some(bundle);
            }
        }
    }
    report.status = if report.evaluated_bundles < total {
        ConvertibleRoutingSearchStatus::BudgetLimitedBestFound
    } else if report.selected.is_some() {
        ConvertibleRoutingSearchStatus::GlobalGridOptimum
    } else {
        ConvertibleRoutingSearchStatus::InfeasibleGrid
    };
    report.work.ledger_sweeps = total_sweeps;
    report.validate()?;
    Ok(report)
}

pub fn evaluate_combined_incremental_convertible_xva(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
    limits: &[ConvertiblePreDealLimit],
) -> Result<ConvertibleCombinedPreDealReport, AscotXvaError> {
    let run = run_combined_predeal(cache, legs)?;
    let quote = cache.base.owner.incremental_margin_report(
        &cache.data,
        &run,
        "combined",
        0.0,
        Default::default(),
    )?;
    let limits = evaluate_predeal_limits(cache, &quote, limits)?;
    Ok(combined_report(quote, legs, limits))
}

fn validate_routing_movements(
    report: &ConvertibleRoutingBundleReport,
    rows: &[&ConvertiblePreDealRouteQuote],
) -> Result<(), AscotXvaError> {
    let mut expected = vec![std::collections::BTreeMap::<&str, f64>::new(); report.sets.len()];
    let mut consumed = std::collections::BTreeMap::<(usize, &str), f64>::new();
    for row in rows {
        let r = &row.route;
        let binding = &row.trade_binding;
        if let Some((source, id)) = &r.source {
            let source_book = report
                .sets
                .get(*source)
                .ok_or(netting_input("novation source set missing"))?;
            let old = source_book
                .base
                .xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == *id)
                .ok_or(netting_input("novation source identity missing"))?;
            if old.contract != binding.contract
                || old.market != binding.market
                || old.model != binding.model
                || old.payoff != binding.payoff
                || old.issuer_id != binding.issuer_id
                || old.equity_id != binding.equity_id
                || (r.signed_face != 0.0
                    && r.signed_face.signum() != old.signed_face_notional.signum())
                || r.signed_face.abs() > old.signed_face_notional.abs()
            {
                return Err(netting_input(
                    "novation source binding or capacity mismatch",
                ));
            }
            if *source == r.destination {
                continue;
            }
            let used = consumed.entry((*source, id)).or_default();
            *used += r.signed_face;
            if !used.is_finite() || used.abs() > old.signed_face_notional.abs() {
                return Err(netting_input("selected novations double-consume source"));
            }
            *expected[*source].entry(&binding.trade_id).or_default() -= r.signed_face;
        }
        let destination = expected
            .get_mut(r.destination)
            .ok_or(netting_input("routing destination missing"))?;
        *destination.entry(&binding.trade_id).or_default() += r.signed_face;
    }
    for (set, expected) in report.sets.iter().zip(&mut expected) {
        let mut actual = std::collections::BTreeMap::<&str, f64>::new();
        for (id, face) in &set.signed_movements {
            *actual.entry(id).or_default() += face;
        }
        actual.retain(|_, f| *f != 0.0);
        expected.retain(|_, f| *f != 0.0);
        if actual != *expected {
            return Err(netting_input(
                "route quantities differ from combined movements",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleSettlementCashKind {
    EarlyAscotExercise,
    ForcedAscotSettlement,
    TerminalSettlement,
}
#[derive(Clone, Debug)]
pub struct ConvertibleCashParameterTangent {
    pub factor: NettingXvaRiskFactor,
    pub fixed_state_partial: f64,
    pub fixed_state_partial_gradient: [f64; 3],
    pub source: ParameterResponseSource,
}
#[derive(Clone, Debug)]
pub struct ConvertibleSettlementCashJet {
    pub simulation_node: usize,
    pub payment_ordinal: usize,
    pub event_state_key: ccb::EventStateKey,
    pub kind: ConvertibleSettlementCashKind,
    pub undiscounted_cash: f64,
    pub spatial_gradient: [f64; 3],
    pub spatial_hessian_upper: [f64; 6],
    pub parameter_tangents: Vec<ConvertibleCashParameterTangent>,
    pub status: RiskChannelStatus,
}
pub struct ConvertibleSettlementCashTape<'a> {
    pub binding: &'a ConvertibleNettingTradeBinding,
    pub paths: &'a [Vec<ConvertibleSettlementCashJet>],
}
#[derive(Clone, Debug)]
struct OwnedSettlementCash {
    binding: ConvertibleNettingTradeBinding,
    paths: Vec<Vec<ConvertibleSettlementCashJet>>,
}
pub struct ConvertibleGreekPreparationOrder3<'a> {
    pub first_order: ConvertibleGreekPreparation<'a>,
    pub settlement_cash: &'a [ConvertibleSettlementCashTape<'a>],
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaOrder3Report {
    pub greeks: IncrementalConvertibleTradeXvaGreekReport,
    pub gamma_standard_error: Option<[f64; 10]>,
}
impl IncrementalConvertibleTradeXvaOrder3Report {
    pub fn d2_mva_ds02(&self) -> Option<f64> {
        self.greeks
            .gamma_s0
            .derivative
            .map(|v| v.xva.im_funding_cost)
    }
    pub fn d2_total_xva_ds02(&self) -> Option<f64> {
        self.greeks.gamma_s0.derivative.map(|v| v.total_cost())
    }
    pub fn gamma_status(&self) -> RiskChannelStatus {
        self.greeks.gamma_s0.status
    }
}
pub fn prepare_convertible_xva_greek_cache_order3<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparationOrder3<'_>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    prepare_greek_cache_impl(base, &request.first_order, Some(request.settlement_cash))
}
pub fn prepare_incremental_convertible_trade_order3<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &IncrementalConvertibleCandidateSpec<'_>,
    settlement_cash: &[ConvertibleSettlementCashTape<'_>],
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    prepare_candidate_impl(cache, candidate, Some(settlement_cash))
}
pub fn evaluate_incremental_convertible_trade_xva_order3(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<IncrementalConvertibleTradeXvaOrder3Report, AscotXvaError> {
    if !cache.data.config.order3 {
        return Err(netting_input(
            "order-three evaluation requires order-three preparation",
        ));
    }
    let (greeks, gamma_standard_error) =
        evaluate_greeks_impl(cache, candidate, signed_face, limits)?;
    Ok(IncrementalConvertibleTradeXvaOrder3Report {
        greeks,
        gamma_standard_error,
    })
}
fn third_entry(t: [f64; 10], a: usize, b: usize, c: usize) -> f64 {
    let mut indices = [a, b, c];
    indices.sort_unstable();
    t[match indices {
        [0, 0, 0] => 0,
        [0, 0, 1] => 1,
        [0, 0, 2] => 2,
        [0, 1, 1] => 3,
        [0, 1, 2] => 4,
        [0, 2, 2] => 5,
        [1, 1, 1] => 6,
        [1, 1, 2] => 7,
        [1, 2, 2] => 8,
        _ => 9,
    }]
}
fn install_cash_tapes(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    cfg: &mut OwnedMarginConfig,
    tapes: &[ConvertibleSettlementCashTape<'_>],
) -> Result<(), AscotXvaError> {
    for tape in tapes {
        let b = tape.binding;
        let t = trades
            .iter()
            .find(|t| t.trade_id == b.trade_id)
            .ok_or(netting_input("unbound settlement tape"))?;
        if b.issuer_id != t.issuer_id
            || b.equity_id != t.equity_id
            || &b.contract != t.prepared.contract()
            || &b.market != t.prepared.market()
            || b.model != *t.prepared.model()
            || b.payoff != t.payoff
            || !b.signed_face_notional.is_finite()
            || tape.paths.len() != owner.paths.len()
            || cfg
                .settlement_cash
                .iter()
                .any(|x| x.binding.trade_id == b.trade_id)
        {
            return Err(netting_input("settlement tape owner/binding/path mismatch"));
        }
        for path in tape.paths {
            if path.len() > owner.times.len().saturating_mul(2) {
                return Err(netting_input("settlement tape exceeds legal payment bound"));
            }
            if path.windows(2).any(|w| {
                w[0].payment_ordinal >= w[1].payment_ordinal
                    || w[0].simulation_node > w[1].simulation_node
            }) {
                return Err(netting_input("unordered/duplicate settlement rows"));
            }
            for row in path {
                if row.simulation_node >= owner.times.len()
                    || !row.undiscounted_cash.is_finite()
                    || row
                        .spatial_gradient
                        .iter()
                        .chain(&row.spatial_hessian_upper)
                        .any(|v| !v.is_finite())
                    || row.status == RiskChannelStatus::Unavailable
                {
                    return Err(netting_input("invalid settlement cash jet"));
                }
                for (i, t) in row.parameter_tangents.iter().enumerate() {
                    if !t.fixed_state_partial.is_finite()
                        || t.fixed_state_partial_gradient
                            .iter()
                            .any(|v| !v.is_finite())
                        || t.source == ParameterResponseSource::FrozenSurfaceMap
                        || row.parameter_tangents[..i]
                            .iter()
                            .any(|u| u.factor == t.factor)
                        || !cfg
                            .responses
                            .iter()
                            .any(|r| r.trade_id == b.trade_id && r.factor == t.factor)
                    {
                        return Err(netting_input(
                            "invalid/duplicate settlement parameter tangent",
                        ));
                    }
                }
                for r in cfg.responses.iter().filter(|r| r.trade_id == b.trade_id) {
                    if !row.parameter_tangents.iter().any(|t| t.factor == r.factor) {
                        return Err(netting_input(
                            "incomplete settlement parameter tangent coverage",
                        ));
                    }
                }
                let c = t.prepared.contract();
                let rolled =
                    ccb::resolve_contract(
                        c.spec.clone(),
                        &c.calendar,
                        c.valuation_date.add_days(
                            (owner.times[row.simulation_node] * 365.0 + 1e-10).floor() as i32,
                        ),
                        None,
                    )?;
                if row.event_state_key != rolled.event_state_key(&rolled.calendar) {
                    return Err(netting_input("settlement event-state mismatch"));
                }
            }
        }
        cfg.settlement_cash.push(OwnedSettlementCash {
            binding: b.clone(),
            paths: tape.paths.to_vec(),
        });
    }
    Ok(())
}
fn validate_cash_payment(
    view: &NettingTradeView<'_, '_>,
    payment: &NettingPayment,
    action: NettingAction,
    ordinal: usize,
    row: &ConvertibleSettlementCashJet,
) -> Result<(), AscotXvaError> {
    let kind = if payment.terminal {
        ConvertibleSettlementCashKind::TerminalSettlement
    } else if action == NettingAction::Recall {
        ConvertibleSettlementCashKind::EarlyAscotExercise
    } else {
        ConvertibleSettlementCashKind::ForcedAscotSettlement
    };
    if payment.sim != row.simulation_node
        || ordinal != row.payment_ordinal
        || kind != row.kind
        || !netting_near(payment.amount, row.undiscounted_cash)
        || (!payment.terminal
            && !matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }))
    {
        return Err(netting_input(
            "settlement row does not match actual legal payment",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleCreditParty {
    Own,
    Counterparty(String),
}
#[derive(Clone, Debug)]
pub enum ConvertibleCreditGradeLaw<'a> {
    Constant(u8),
    // Explicit observation grid, path-major; grades are not interpolated.
    External { grades_by_path: &'a [Vec<u8>] },
    // Proxy grade is count of cutoffs <= current observed intensity.
    IntensityBands { cutoffs: &'a [f64] },
}
#[derive(Clone, Debug)]
pub struct ConvertibleCreditDriver<'a> {
    pub party: ConvertibleCreditParty,
    pub grade_law: ConvertibleCreditGradeLaw<'a>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConvertibleCsaCreditTrigger {
    RatingAtOrWorse(u8),
    IntensityAtOrAbove(f64),
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaThresholdStage {
    pub trigger: ConvertibleCsaCreditTrigger,
    pub threshold: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaThresholdSchedule {
    pub party: ConvertibleCreditParty,
    pub notice_lag_years: f64,
    pub stages: Vec<ConvertibleCsaThresholdStage>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCsaStepDown {
    pub netting_set_id: String,
    pub receive: Option<ConvertibleCsaThresholdSchedule>,
    pub post: Option<ConvertibleCsaThresholdSchedule>,
}
pub struct ConvertibleCreditStressScenario<'a> {
    /// Observations refine simulation only, never calls or exercise rights.
    pub observation_times: &'a [f64],
    pub scenario_id: &'a str,
    pub toggle_mask: u8,
    // Matching explicit set order; includes factors, funding and native CSA grid.
    pub netting_configs: &'a [ConvertibleNettingSetXvaConfig<'a>],
    pub margin_terms: &'a [ConvertibleMarginCapitalConfig<'a>],
    pub credit_drivers: &'a [ConvertibleCreditDriver<'a>],
    pub step_downs: &'a [ConvertibleCsaStepDown],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditSetProfile {
    pub netting_set_id: String,
    pub times: Vec<f64>,
    pub expected_receive_threshold: Vec<f64>,
    pub expected_post_threshold: Vec<f64>,
    /// Signed VM (negative means posted).
    pub expected_vm_received: Vec<f64>,
    pub expected_vm_transfer: Vec<f64>,
    pub expected_negative_exposure: Vec<f64>,
    pub expected_posted_im: Vec<f64>,
    pub expected_received_im: Vec<f64>,
    pub expected_capital: Vec<f64>,
    pub expected_positive_exposure: Vec<f64>,
    // Stage-major, then native node; events are latched probabilities.
    pub receive_stage_probability: Vec<Vec<f64>>,
    pub post_stage_probability: Vec<Vec<f64>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleCreditGradeSource {
    Constant,
    External,
    IntensityProxy,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditScenarioReport {
    pub scenario_id: String,
    pub toggle_mask: u8,
    pub grade_sources: Vec<(ConvertibleCreditParty, ConvertibleCreditGradeSource)>,
    pub step_downs: Vec<ConvertibleCsaStepDown>,
    pub baseline: ConvertibleMarginRiskValues,
    pub proposed: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub baseline_profiles: Vec<ConvertibleCreditSetProfile>,
    pub proposed_profiles: Vec<ConvertibleCreditSetProfile>,
    pub incremental_standard_error: Option<[f64; 10]>,
    // Each channel is incremental spot gamma, cash / spot-unit^2.
    pub incremental_spot_gammas: Vec<(String, ConvertibleRiskChannel)>,
    pub gamma_standard_errors: Vec<(String, Option<[f64; 10]>)>,
    pub selected_equities: Vec<(String, String)>,
    pub proposed_set_values: Vec<(String, ConvertibleMarginRiskValues)>,
    pub proposed_spot_gammas: Vec<(String, ConvertibleRiskChannel)>,
    pub proposed_sensitivities: Vec<(String, Vec<ConvertibleMarginSensitivity>)>,
    pub parameter_response_sources: Vec<(String, Vec<ParameterResponseSource>)>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleStressSwitch {
    WrongWayRisk,
    CsaStepDown,
    InitialMargin,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStressAttribution {
    pub switch: ConvertibleStressSwitch,
    pub baseline: ConvertibleMarginRiskValues,
    pub proposed: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub incremental_standard_error: Option<[f64; 10]>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditStressReport {
    // Mask-zero legal books for atomic desk and original-capacity validation.
    pub bases: Vec<std::sync::Arc<ConvertibleNettingSetMarginRiskReport>>,
    pub scenarios: Vec<ConvertibleCreditScenarioReport>,
    pub attributions: Vec<ConvertibleStressAttribution>,
    pub baseline_stress_change: ConvertibleMarginRiskValues,
    pub proposed_stress_change: ConvertibleMarginRiskValues,
    pub incremental_stress_change: ConvertibleMarginRiskValues,
    pub work: ConvertibleMarginWork,
    pub unwinds: Vec<ConvertibleUnwindInstruction>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleUnwindInstruction {
    pub netting_set_id: String,
    pub trade_id: String,
    // Same sign as original held face; resulting movement is its negative.
    pub signed_face_removed: f64,
    // Signed immediate cash received; positive means received by the desk.
    pub settlement_cash: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleStressLimitMetric {
    TotalXvaCost,
    PostedIm { time: f64 },
    SpotGammaTotalXva { equity_id: String },
    GrossFace,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleStressLimit {
    pub id: String,
    pub scenario_id: String,
    // None means portfolio; profile times must be explicitly available.
    pub netting_set_id: Option<String>,
    pub metric: ConvertibleStressLimitMetric,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionLeg {
    pub netting_set_id: String,
    pub trade_id: String,
    pub face_per_lot: f64,
    pub max_removed_lots: u64,
    // Cash per positive face; multiply by signed removed face for settlement.
    pub cash_price_per_face: f64,
    pub execution: ConvertibleHedgeExecutionCost,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionGroup {
    pub id: String,
    pub leg_indices: Vec<usize>,
    // Enforce exactly matched signed net removals for equivalent claims.
    pub preserve_net_claim: bool,
}
pub struct ConvertibleCompressionRequest<'a> {
    pub legs: &'a [ConvertibleCompressionLeg],
    pub groups: &'a [ConvertibleCompressionGroup],
    pub limits: &'a [ConvertibleStressLimit],
    pub scenario_weights: &'a [(String, f64)],
    pub max_evaluations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCompressionReport {
    pub legs: Vec<ConvertibleCompressionLeg>,
    pub groups: Vec<ConvertibleCompressionGroup>,
    pub requested_limits: Vec<ConvertibleStressLimit>,
    pub scenario_weights: Vec<(String, f64)>,
    pub max_evaluations: usize,
    pub status: HedgeSearchStatus,
    pub selected_removed_lots: Option<Vec<u64>>,
    pub selected_unwinds: Vec<ConvertibleUnwindInstruction>,
    pub selected_stress: Option<ConvertibleCreditStressReport>,
    pub execution_cost: Option<f64>,
    pub settlement_cash: Option<f64>,
    pub objective: Option<f64>,
    pub capacity_slack_by_leg: Vec<f64>,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
    pub evaluated_points: usize,
    pub feasible_points: usize,
    pub total_points: usize,
    pub work: ConvertibleMarginWork,
}

#[derive(Clone, Debug)]
struct CreditThresholdHistory {
    thresholds: Vec<Vec<[f64; 2]>>,
    stages: Vec<Vec<[usize; 2]>>,
    kink: Vec<bool>,
}
struct CreditScene<'a> {
    id: String,
    mask: u8,
    request_index: usize,
    universe: PreparedConvertibleXvaRoutingUniverse<'a>,
    margins: Vec<ConvertibleMarginCapitalConfig<'a>>,
    sources: Vec<(ConvertibleCreditParty, ConvertibleCreditGradeSource)>,
    step_downs: Vec<ConvertibleCsaStepDown>,
}
pub struct PreparedConvertibleCreditStressUniverse<'a> {
    scenes: Vec<CreditScene<'a>>,
}
impl<'a> PreparedConvertibleCreditStressUniverse<'a> {
    pub fn simulation_times(&self) -> &[f64] {
        &self.scenes[0].universe.sets[0].times
    }
    pub fn netting_set(
        &self,
        toggle_mask: u8,
        netting_set_id: &str,
    ) -> Option<&PreparedConvertibleNettingSetXva<'a>> {
        self.scenes
            .iter()
            .find(|s| s.mask == toggle_mask)?
            .universe
            .sets
            .iter()
            .find(|s| s.config.csa.netting_set_id == netting_set_id)
    }
}
fn credit_schedule_valid(s: &ConvertibleCsaThresholdSchedule, initial: f64) -> bool {
    let mut threshold = initial;
    nonnegative(s.notice_lag_years)
        && s.stages
            .windows(2)
            .all(|w| match (w[0].trigger, w[1].trigger) {
                (
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(a),
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(b),
                ) => a < b,
                (
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(a),
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(b),
                ) => a < b,
                _ => false,
            })
        && s.stages.iter().all(|x| {
            let valid = nonnegative(x.threshold)
                && x.threshold <= threshold
                && match x.trigger {
                    ConvertibleCsaCreditTrigger::RatingAtOrWorse(_) => true,
                    ConvertibleCsaCreditTrigger::IntensityAtOrAbove(v) => nonnegative(v),
                };
            threshold = x.threshold;
            valid
        })
}
fn same_csa(
    a: &ConvertibleNettingSetCsaConfig<'_>,
    b: &ConvertibleNettingSetCsaConfig<'_>,
) -> bool {
    a.netting_set_id == b.netting_set_id
        && a.counterparty_id == b.counterparty_id
        && a.own_entity_id == b.own_entity_id
        && a.currency == b.currency
        && a.vm_enabled == b.vm_enabled
        && a.received_vm_reusable == b.received_vm_reusable
        && a.margin_period_of_risk_steps == b.margin_period_of_risk_steps
        && [
            a.threshold_receive,
            a.threshold_post,
            a.mta_receive,
            a.mta_post,
            a.coverage_receive,
            a.coverage_post,
            a.opening_vm_received,
            a.initial_margin_received,
            a.initial_margin_posted,
        ] == [
            b.threshold_receive,
            b.threshold_post,
            b.mta_receive,
            b.mta_post,
            b.coverage_receive,
            b.coverage_post,
            b.opening_vm_received,
            b.initial_margin_received,
            b.initial_margin_posted,
        ]
}
fn same_im_terms(a: &ConvertibleImAccountTerms<'_>, b: &ConvertibleImAccountTerms<'_>) -> bool {
    [
        a.opening_balance,
        a.multiplier,
        a.threshold,
        a.addon,
        a.minimum_transfer,
        a.release_time,
    ] == [
        b.opening_balance,
        b.multiplier,
        b.threshold,
        b.addon,
        b.minimum_transfer,
        b.release_time,
    ] && a.call_times == b.call_times
}
fn same_credit_drivers(
    a: &[ConvertibleCreditDriver<'_>],
    b: &[ConvertibleCreditDriver<'_>],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.party == b.party
                && match (&a.grade_law, &b.grade_law) {
                    (
                        ConvertibleCreditGradeLaw::Constant(a),
                        ConvertibleCreditGradeLaw::Constant(b),
                    ) => a == b,
                    (
                        ConvertibleCreditGradeLaw::External { grades_by_path: a },
                        ConvertibleCreditGradeLaw::External { grades_by_path: b },
                    ) => a == b,
                    (
                        ConvertibleCreditGradeLaw::IntensityBands { cutoffs: a },
                        ConvertibleCreditGradeLaw::IntensityBands { cutoffs: b },
                    ) => a == b,
                    _ => false,
                }
        })
}
fn same_margin(
    a: &ConvertibleMarginCapitalConfig<'_>,
    b: &ConvertibleMarginCapitalConfig<'_>,
    allow_im: bool,
) -> bool {
    let capital = match (&a.capital, &b.capital) {
        (
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier: x,
                posted_im_multiplier: y,
                floor: z,
            },
            ConvertibleCapitalRule::ExposureProxy {
                exposure_multiplier: u,
                posted_im_multiplier: v,
                floor: w,
            },
        ) => [x, y, z] == [u, v, w],
        (ConvertibleCapitalRule::Profile(x), ConvertibleCapitalRule::Profile(y)) => x == y,
        _ => false,
    };
    capital
        && a.capital_cost_rate == b.capital_cost_rate
        && a.im_funding_spread == b.im_funding_spread
        && a.factor_mapping == b.factor_mapping
        && a.ascot_risk_patches.len() == b.ascot_risk_patches.len()
        && a.ascot_risk_patches
            .iter()
            .zip(b.ascot_risk_patches)
            .all(|(x, y)| x.trade_id == y.trade_id && std::ptr::eq(x.slice, y.slice))
        && (allow_im
            || (a.im_model == b.im_model
                && same_im_terms(&a.posted, &b.posted)
                && same_im_terms(&a.received, &b.received)
                && a.funding_convention == b.funding_convention))
}
pub fn prepare_convertible_credit_stress_universe<'a>(
    books: &[Vec<ConvertibleNettingSetTradeSpec<'a>>],
    scenarios: &[ConvertibleCreditStressScenario<'a>],
) -> Result<PreparedConvertibleCreditStressUniverse<'a>, AscotXvaError> {
    use std::collections::BTreeSet;
    if books.is_empty() || books.len() > 32 || scenarios.len() != 8 {
        return Err(netting_input(
            "stress requires nonempty legal books and eight masks",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut masks = BTreeSet::new();
    for s in scenarios {
        if s.scenario_id.trim().is_empty()
            || !ids.insert(s.scenario_id)
            || s.toggle_mask > 7
            || !masks.insert(s.toggle_mask)
            || s.netting_configs.len() != books.len()
            || s.margin_terms.len() != books.len()
            || s.observation_times.iter().any(|x| !nonnegative(*x))
            || s.observation_times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(netting_input(
                "invalid stress identities/masks/grid/dimensions",
            ));
        }
    }
    let mut ordered: Vec<_> = scenarios.iter().collect();
    ordered.sort_by_key(|s| s.toggle_mask);
    let base = ordered[0];
    for s in &ordered {
        if !same_credit_drivers(s.credit_drivers, base.credit_drivers)
            || s.observation_times != base.observation_times
            || (s.toggle_mask & 2 == 0 && !s.step_downs.is_empty())
            || (s.toggle_mask & 2 != 0 && s.step_downs != ordered[2].step_downs)
        {
            return Err(netting_input(
                "inconsistent CSA switch or observation clock",
            ));
        }
        for (j, c) in s.netting_configs.iter().enumerate() {
            if s.toggle_mask & 1 == 0
                && c.factors
                    .equity_loadings
                    .values()
                    .chain(std::iter::once(&c.factors.rate_loadings))
                    .chain(c.factors.issuer_loadings.values())
                    .any(|l| {
                        l.iter()
                            .zip(&c.factors.counterparty_loadings)
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            .abs()
                            > 1e-12
                    })
            {
                return Err(netting_input(
                    "mask-zero W law requires zero market/credit cross dependence",
                ));
            }
            let b = &base.netting_configs[j];
            let mut f = c.factors.clone();
            f.counterparty_loadings = b.factors.counterparty_loadings.clone();
            if !same_csa(&c.csa, &b.csa)
                || f != *b.factors
                || c.horizon_times != b.horizon_times
                || c.exposure_horizon_count != b.exposure_horizon_count
                || c.seed != b.seed
                || c.evaluation_paths != b.evaluation_paths
                || c.training_paths != b.training_paths
                || c.mark_mode != b.mark_mode
                || c.domain_policy != b.domain_policy
                || [
                    c.funding_borrow_spread,
                    c.funding_lend_spread,
                    c.im_funding_spread,
                ] != [
                    b.funding_borrow_spread,
                    b.funding_lend_spread,
                    b.im_funding_spread,
                ]
                || c.factors.counterparty_loadings
                    != ordered[(s.toggle_mask & 1) as usize].netting_configs[j]
                        .factors
                        .counterparty_loadings
                || !same_margin(
                    &s.margin_terms[j],
                    &ordered[(s.toggle_mask & 4) as usize].margin_terms[j],
                    false,
                )
                || !same_margin(&s.margin_terms[j], &base.margin_terms[j], true)
            {
                return Err(netting_input(
                    "non-toggled economics or marginal credit laws differ",
                ));
            }
        }
    }
    let mut common_observations = base.observation_times.to_vec();
    let last = base
        .netting_configs
        .iter()
        .flat_map(|c| c.horizon_times)
        .copied()
        .fold(0.0, f64::max);
    for scene in &ordered {
        for step in scene.step_downs {
            for schedule in [&step.receive, &step.post].into_iter().flatten() {
                common_observations.extend(
                    base.observation_times
                        .iter()
                        .map(|t| t + schedule.notice_lag_years)
                        .filter(|t| *t <= last || same_timestamp(*t, last)),
                );
            }
        }
    }
    let mut scenes = Vec::new();
    for s in ordered {
        let mut extra = common_observations.clone();
        let last = s
            .netting_configs
            .iter()
            .flat_map(|c| c.horizon_times)
            .copied()
            .fold(0.0, f64::max);
        if extra.iter().any(|t| *t > last && !same_timestamp(*t, last)) {
            return Err(netting_input("credit observation beyond prepared horizon"));
        }
        let mut set_ids = BTreeSet::new();
        for step in s.step_downs {
            let j = s
                .netting_configs
                .iter()
                .position(|c| c.csa.netting_set_id == step.netting_set_id)
                .ok_or(netting_input("unknown step-down set"))?;
            if !set_ids.insert(&step.netting_set_id) {
                return Err(netting_input("duplicate step-down set"));
            }
            let c = &s.netting_configs[j].csa;
            for (schedule, initial) in [
                (&step.receive, c.threshold_receive),
                (&step.post, c.threshold_post),
            ] {
                if let Some(schedule) = schedule {
                    if !credit_schedule_valid(schedule, initial) {
                        return Err(netting_input("invalid downgrade stages"));
                    }
                    extra.extend(
                        s.observation_times
                            .iter()
                            .map(|t| t + schedule.notice_lag_years)
                            .filter(|t| *t <= last || same_timestamp(*t, last)),
                    );
                }
            }
        }
        let sets = books
            .iter()
            .zip(s.netting_configs)
            .map(|(t, c)| prepare_convertible_netting_set_xva(t, c))
            .collect::<Result<Vec<_>, _>>()?;
        let mut universe = PreparedConvertibleXvaRoutingUniverse::with_observations(sets, &extra)?;
        let mut cp_ids: Vec<_> = universe
            .sets
            .iter()
            .map(|x| x.config.csa.counterparty_id)
            .collect();
        cp_ids.sort_unstable();
        cp_ids.dedup();
        let np = universe.sets[0].paths.len();
        let mut sources = Vec::new();
        for driver in s.credit_drivers {
            if sources.iter().any(|(p, _)| p == &driver.party)
                || matches!(&driver.party,ConvertibleCreditParty::Counterparty(id) if !cp_ids.contains(&id.as_str()))
            {
                return Err(netting_input("duplicate/unknown credit driver"));
            }
            let source = match &driver.grade_law {
                ConvertibleCreditGradeLaw::Constant(_) => ConvertibleCreditGradeSource::Constant,
                ConvertibleCreditGradeLaw::External { grades_by_path } => {
                    if grades_by_path.len() != np
                        || grades_by_path
                            .iter()
                            .any(|p| p.len() != s.observation_times.len())
                    {
                        return Err(netting_input(
                            "external grades require path-major explicit observation grid",
                        ));
                    }
                    ConvertibleCreditGradeSource::External
                }
                ConvertibleCreditGradeLaw::IntensityBands { cutoffs } => {
                    if cutoffs.len() > 255
                        || cutoffs.iter().any(|x| !nonnegative(*x))
                        || cutoffs.windows(2).any(|w| w[0] >= w[1])
                    {
                        return Err(netting_input("invalid intensity grade bands"));
                    }
                    ConvertibleCreditGradeSource::IntensityProxy
                }
            };
            sources.push((driver.party.clone(), source));
        }
        let credit = (0..np)
            .map(|p| {
                universe.sets[0]
                    .sampler
                    .sample_path_with_credit_states(
                        universe.sets[0].config.seed ^ 0x4556_414c_5541_5445,
                        p,
                        &[],
                    )
                    .map(|p| p.credit)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for set in &mut universe.sets {
            let n = set.config.exposure_horizon_count;
            let c = &set.config.csa;
            let step = s
                .step_downs
                .iter()
                .find(|x| x.netting_set_id == c.netting_set_id);
            let mut history = CreditThresholdHistory {
                thresholds: vec![vec![[c.threshold_receive, c.threshold_post]; n]; np],
                stages: vec![vec![[0; 2]; n]; np],
                kink: vec![false; np],
            };
            for (side, schedule) in [
                step.and_then(|s| s.receive.as_ref()),
                step.and_then(|s| s.post.as_ref()),
            ]
            .into_iter()
            .enumerate()
            {
                let Some(schedule) = schedule else { continue };
                let driver = s
                    .credit_drivers
                    .iter()
                    .find(|d| d.party == schedule.party)
                    .ok_or(netting_input("schedule requires explicit credit driver"))?;
                for p in 0..np {
                    let mut eligibility = vec![usize::MAX; schedule.stages.len()];
                    for (o, &time) in s.observation_times.iter().enumerate() {
                        let sim = universe.time_aliases[&time.to_bits()];
                        let intensity = match &schedule.party {
                            ConvertibleCreditParty::Own => set.config.factors.own_hazard_rate,
                            ConvertibleCreditParty::Counterparty(id) => {
                                credit[p][sim].counterparty_intensities[cp_ids
                                    .binary_search(&id.as_str())
                                    .map_err(|_| netting_input("unknown credit party"))?]
                            }
                        };
                        let grade = match &driver.grade_law {
                            ConvertibleCreditGradeLaw::Constant(g) => *g,
                            ConvertibleCreditGradeLaw::External { grades_by_path } => {
                                grades_by_path[p][o]
                            }
                            ConvertibleCreditGradeLaw::IntensityBands { cutoffs } => {
                                cutoffs.partition_point(|x| *x <= intensity) as u8
                            }
                        };
                        for (j, stage) in schedule.stages.iter().enumerate() {
                            let triggered = match stage.trigger {
                                ConvertibleCsaCreditTrigger::RatingAtOrWorse(g) => grade >= g,
                                ConvertibleCsaCreditTrigger::IntensityAtOrAbove(h) => {
                                    history.kink[p] |= intensity == h;
                                    intensity >= h
                                }
                            };
                            if triggered {
                                let expiry = time + schedule.notice_lag_years;
                                let index = universe
                                    .time_aliases
                                    .get(&expiry.to_bits())
                                    .copied()
                                    .unwrap_or(usize::MAX);
                                eligibility[j] = eligibility[j].min(index);
                            }
                        }
                    }
                    for k in 0..n {
                        let stage = eligibility
                            .iter()
                            .enumerate()
                            .filter(|(_, t)| {
                                **t <= universe.time_aliases[&set.config.horizon_times[k].to_bits()]
                            })
                            .map(|(j, _)| j + 1)
                            .max()
                            .unwrap_or(0);
                        history.stages[p][k][side] = stage;
                        if stage > 0 {
                            history.thresholds[p][k][side] = schedule.stages[stage - 1].threshold;
                        }
                    }
                }
            }
            set.credit_history = Some(history);
        }
        scenes.push(CreditScene {
            id: s.scenario_id.into(),
            mask: s.toggle_mask,
            request_index: scenarios
                .iter()
                .position(|x| x.toggle_mask == s.toggle_mask)
                .unwrap(),
            universe,
            margins: s.margin_terms.to_vec(),
            sources,
            step_downs: s.step_downs.to_vec(),
        });
    }
    Ok(PreparedConvertibleCreditStressUniverse { scenes })
}

type StressDual = ql_ad::Dual2<4>;
// Four first lanes and the selected spot second lane; no unused mixed Hessians.
type StressTape = Vec<Vec<LedgerNode<MarginDual<5>>>>;
struct StressSetCache {
    config: OwnedMarginConfig,
    risk: NettingXvaRiskConfig,
    laws: Vec<MarginPathLaw>,
    slots: Vec<Option<usize>>,
    tape: StressTape,
    units: Vec<std::sync::Arc<StressTape>>,
    baseline: std::sync::Arc<LedgerRun<StressDual>>,
    report: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    equity: String,
    spot: f64,
    supported: Vec<bool>,
    sources: Vec<ParameterResponseSource>,
}
pub struct PreparedConvertibleCreditStressCache<'u, 'a> {
    universe: &'u PreparedConvertibleCreditStressUniverse<'a>,
    sets: Vec<Vec<StressSetCache>>,
}
fn same_unit_responses(cfg: &OwnedMarginConfig, a: &str, b: &str) -> bool {
    !cfg.settlement_cash
        .iter()
        .any(|c| c.binding.trade_id == a || c.binding.trade_id == b)
        && cfg.responses.iter().filter(|r| r.trade_id == a).count()
            == cfg.responses.iter().filter(|r| r.trade_id == b).count()
        && cfg.responses.iter().filter(|r| r.trade_id == a).all(|r| {
            cfg.responses.iter().any(|s| {
                s.trade_id == b && r.factor == s.factor && r.lane == s.lane && r.patch == s.patch
            })
        })
}
fn compact_stress(tape: &[Vec<MarginNode<MARGIN_LANES>>]) -> StressTape {
    tape.iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift = |x: MarginDual<MARGIN_LANES>, second: f64| {
                        MarginDual::<5>::jet(
                            x.val,
                            |d| if d == 4 { second } else { x.d[d] },
                            |_, _| 0.0,
                        )
                    };
                    LedgerNode {
                        value: lift(n.value, n.cash_second.first().map_or(0.0, |s| s[0])),
                        paid: lift(n.paid, n.cash_second.first().map_or(0.0, |s| s[1])),
                        factors: n
                            .factors
                            .iter()
                            .enumerate()
                            .map(|(i, x)| lift(*x, n.factor_second.first().map_or(0.0, |s| s[i])))
                            .collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect()
}
// Separate first-order replay from the one admitted market curvature. This
// avoids calculating fifteen unused mixed Hessians at every norm/account node.
fn run_stress(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    tape: &StressTape,
    cfg: &OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
    laws: &[MarginPathLaw],
    slots: &[Option<usize>],
) -> Result<LedgerRun<StressDual>, AscotXvaError> {
    let first_tape: Vec<Vec<LedgerNode<MarginDual<4>>>> = tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: MarginDual<5>| MarginDual::<4>::jet(x.val, |d| x.d[d], |_, _| 0.0);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect();
    let first = owner.run_margin(&first_tape, cfg, risk, laws, slots, true)?;
    let gamma_tape: Vec<Vec<LedgerNode<ql_ad::Dual2<1>>>> = tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: MarginDual<5>| ql_ad::Dual2::<1>::jet(x.val, |_| x.d[0], |_, _| x.d[4]);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect();
    let gamma_risk = NettingXvaRiskConfig {
        factors: vec![risk.factors[0].clone()],
        scope: risk.scope,
        include_trade_marginals: false,
        include_removals: false,
    };
    let gamma = owner.run_margin(&gamma_tape, cfg, &gamma_risk, laws, &slots[..1], false)?;
    let mut paths = Vec::with_capacity(first.paths.len());
    for (a, b) in first.paths.iter().zip(&gamma.paths) {
        if a.iter().zip(b).any(|(a, b)| !netting_near(a.val, b.val)) {
            return Err(AscotXvaError::Numerical(
                "stress first/second primal replay mismatch",
            ));
        }
        paths.push(std::array::from_fn(|i| {
            StressDual::jet(
                a[i].val,
                |d| a[i].d[d],
                |j, k| if j == 0 && k == 0 { b[i].d2[0][0] } else { 0.0 },
            )
        }));
    }
    Ok(LedgerRun {
        paths,
        profiles: first.profiles,
        pfe: first.pfe,
        vm: first.vm,
        vm_transfer: first.vm_transfer,
        kink: first.kink || gamma.kink,
    })
}
pub fn prepare_convertible_credit_stress_cache<'u, 'a>(
    universe: &'u PreparedConvertibleCreditStressUniverse<'a>,
    greek_requests: &[Vec<ConvertibleGreekPreparationOrder3<'_>>],
) -> Result<PreparedConvertibleCreditStressCache<'u, 'a>, AscotXvaError> {
    if greek_requests.len() != 8 {
        return Err(netting_input(
            "stress Greek requests follow the input scenario order",
        ));
    }
    let mut scenes = Vec::new();
    let mut storage = 0usize;
    for scene in &universe.scenes {
        let requests = &greek_requests[scene.request_index];
        if requests.len() != scene.universe.sets.len() {
            return Err(netting_input("stress Greek set dimension mismatch"));
        }
        let mut sets = Vec::new();
        for (j, owner) in scene.universe.sets.iter().enumerate() {
            let r = &requests[j];
            let g = &r.first_order;
            if g.scope != ConvertibleGreekScope::FrozenSurrogatePathLaw
                && g.responses
                    .iter()
                    .any(|r| matches!(r.factor, NettingXvaRiskFactor::LogSpot { .. }))
            {
                return Err(netting_input("stress requires frozen initial-spot map"));
            }
            let risk = NettingXvaRiskConfig {
                factors: vec![
                    NettingXvaRiskFactor::LogSpot {
                        equity_id: g.equity_id.into(),
                    },
                    NettingXvaRiskFactor::EquityFlatVolatility {
                        equity_id: g.equity_id.into(),
                    },
                    NettingXvaRiskFactor::DomesticParallelZeroRate,
                    NettingXvaRiskFactor::IssuerParallelHazard {
                        issuer_id: g.issuer_id.into(),
                    },
                ],
                scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
                include_trade_marginals: false,
                include_removals: false,
            };
            let base = owner.prepare_margin_cache(&scene.margins[j], &risk)?;
            let greek = prepare_convertible_xva_greek_cache_order3(&base, r)?;
            let data = greek.data;
            let tape = compact_stress(&data.tape);
            let baseline = run_stress(owner, &tape, &data.config, &risk, &data.laws, &data.slots)?;
            let mut units: Vec<std::sync::Arc<StressTape>> = Vec::new();
            for (i, t) in owner.trades.iter().enumerate() {
                if let Some(old) = owner.trades[..i].iter().position(|u| {
                    u.issuer_id == t.issuer_id
                        && u.equity_id == t.equity_id
                        && u.prepared.contract() == t.prepared.contract()
                        && u.payoff == t.payoff
                        && std::ptr::eq(u.surface, t.surface)
                        && same_unit_responses(&data.config, t.trade_id, u.trade_id)
                        && !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. })
                }) {
                    units.push(units[old].clone());
                    continue;
                }
                storage = storage
                    .checked_add(
                        owner.paths.len()
                            * owner.mark_indices.len()
                            * (data.config.mapping.len() + 2)
                            * 6,
                    )
                    .ok_or(netting_input("stress unit workspace overflow"))?;
                if storage > 32_000_000 {
                    return Err(netting_input("stress unit workspace exceeds bound"));
                }
                let unit = (0..owner.paths.len())
                    .map(|p| {
                        owner.margin_unit_path(
                            &owner.trade_view(i),
                            p,
                            &owner.policy[i],
                            Some(&owner.actions[p][i]),
                            &data.config,
                            MarginPathRisk {
                                law: &data.laws[p],
                                slots: &data.slots,
                                work: &mut ConvertibleMarginWork::default(),
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                units.push(std::sync::Arc::new(compact_stress(&unit)));
            }
            let sources = if g.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw {
                vec![ParameterResponseSource::FrozenSurfaceMap]
            } else {
                data.config
                    .responses
                    .iter()
                    .map(|r| r.patch.source)
                    .chain(
                        data.config
                            .settlement_cash
                            .iter()
                            .flat_map(|c| c.paths.iter().flatten())
                            .flat_map(|r| &r.parameter_tangents)
                            .map(|t| t.source),
                    )
                    .fold(Vec::new(), |mut v, x| {
                        if !v.contains(&x) {
                            v.push(x)
                        }
                        v
                    })
            };
            sets.push(StressSetCache {
                config: data.config,
                risk,
                laws: data.laws,
                slots: data.slots,
                tape,
                units,
                baseline: std::sync::Arc::new(baseline),
                report: data.report,
                equity: g.equity_id.into(),
                spot: greek.spot,
                supported: data.supported,
                sources,
            });
        }
        scenes.push(sets);
    }
    Ok(PreparedConvertibleCreditStressCache {
        universe,
        sets: scenes,
    })
}
fn credit_profile(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    scene: &CreditScene<'_>,
    run: &LedgerRun<StressDual>,
) -> ConvertibleCreditSetProfile {
    let c = &owner.config.csa;
    let n = owner.config.exposure_horizon_count;
    let h = owner.credit_history.as_ref().unwrap();
    let np = h.thresholds.len() as f64;
    let step = scene
        .step_downs
        .iter()
        .find(|s| s.netting_set_id == c.netting_set_id);
    let probabilities = |side: usize, count: usize| {
        (0..count)
            .map(|j| {
                (0..n)
                    .map(|k| h.stages.iter().filter(|p| p[k][side] > j).count() as f64 / np)
                    .collect()
            })
            .collect()
    };
    ConvertibleCreditSetProfile {
        netting_set_id: c.netting_set_id.into(),
        times: owner.config.horizon_times[..n].to_vec(),
        expected_receive_threshold: (0..n)
            .map(|k| h.thresholds.iter().map(|p| p[k][0] / np).sum())
            .collect(),
        expected_post_threshold: (0..n)
            .map(|k| h.thresholds.iter().map(|p| p[k][1] / np).sum())
            .collect(),
        expected_vm_received: run.vm.clone(),
        expected_vm_transfer: run.vm_transfer.clone(),
        expected_posted_im: run.profiles[0].clone(),
        expected_received_im: run.profiles[1].clone(),
        expected_capital: run.profiles[2].clone(),
        expected_positive_exposure: run.profiles[3].clone(),
        expected_negative_exposure: run.profiles[4].clone(),
        receive_stage_probability: probabilities(
            0,
            step.and_then(|s| s.receive.as_ref())
                .map_or(0, |s| s.stages.len()),
        ),
        post_stage_probability: probabilities(
            1,
            step.and_then(|s| s.post.as_ref())
                .map_or(0, |s| s.stages.len()),
        ),
    }
}
fn stress_status(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    c: &OwnedMarginConfig,
    kink: bool,
) -> RiskChannelStatus {
    if kink {
        RiskChannelStatus::AtKink
    } else if owner.config.csa.mta_receive > 0.0
        || owner.config.csa.mta_post > 0.0
        || c.posted.mta > 0.0
        || c.received.mta > 0.0
    {
        RiskChannelStatus::BranchLocalMta
    } else {
        RiskChannelStatus::Smooth
    }
}
fn mean_rows(rows: &[[f64; 10]]) -> ConvertibleMarginRiskValues {
    ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
        rows.iter().map(|p| p[i] / rows.len() as f64).sum()
    }))
}
fn sum_values(
    values: impl IntoIterator<Item = ConvertibleMarginRiskValues>,
) -> ConvertibleMarginRiskValues {
    let mut out = [0.0; 10];
    for v in values {
        for (a, b) in out.iter_mut().zip(v.components()) {
            *a += b;
        }
    }
    ConvertibleMarginRiskValues::from_array(out)
}
fn stress_usage(
    bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<Vec<Vec<f64>>, AscotXvaError> {
    let mut usage: Vec<Vec<f64>> = bases
        .iter()
        .map(|b| vec![0.0; b.xva_risk.trade_bindings.len()])
        .collect();
    for u in unwinds {
        let j = bases
            .iter()
            .position(|b| b.xva_risk.base.netting_set_id == u.netting_set_id)
            .ok_or(netting_input("unknown unwind set"))?;
        let i = bases[j]
            .xva_risk
            .trade_bindings
            .iter()
            .position(|t| t.trade_id == u.trade_id)
            .ok_or(netting_input("unknown unwind source"))?;
        let original = bases[j].xva_risk.trade_bindings[i].signed_face_notional;
        if !u.signed_face_removed.is_finite()
            || !u.settlement_cash.is_finite()
            || (u.signed_face_removed != 0.0 && u.signed_face_removed.signum() != original.signum())
            || (u.signed_face_removed == 0.0 && u.settlement_cash != 0.0)
        {
            return Err(netting_input("invalid signed unwind cash/face"));
        }
        usage[j][i] += u.signed_face_removed;
        if !usage[j][i].is_finite() || usage[j][i].abs() > original.abs() {
            return Err(netting_input("original source capacity exceeded"));
        }
    }
    Ok(usage)
}
type StressMemo =
    std::collections::BTreeMap<(usize, usize, Vec<u64>), std::sync::Arc<LedgerRun<StressDual>>>;
fn stress_run(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    s: usize,
    j: usize,
    usage: &[f64],
    mut memo: Option<&mut StressMemo>,
    work: &mut ConvertibleMarginWork,
) -> Result<std::sync::Arc<LedgerRun<StressDual>>, AscotXvaError> {
    let node = &cache.sets[s][j];
    let owner = &cache.universe.scenes[s].universe.sets[j];
    let np = node.tape.len();
    let key = (s, j, usage.iter().map(|f| f.to_bits()).collect());
    let cached = memo.as_ref().and_then(|m| m.get(&key)).cloned();
    let run = if let Some(hit) = cached {
        hit
    } else if usage.iter().all(|f| *f == 0.0) {
        node.baseline.clone()
    } else {
        let mut tape = node.tape.clone();
        for (i, &face) in usage.iter().enumerate().filter(|(_, f)| **f != 0.0) {
            let w = MarginDual::<5>::from_value(
                -face / owner.trades[i].prepared.contract().spec.spec.face_per_unit,
            );
            for (p, u) in tape.iter_mut().zip(node.units[i].iter()) {
                for (a, u) in p.iter_mut().zip(u) {
                    a.add_scaled(u, w);
                }
            }
        }
        work.ledger_sweeps += 2;
        let run = std::sync::Arc::new(run_stress(
            owner,
            &tape,
            &node.config,
            &node.risk,
            &node.laws,
            &node.slots,
        )?);
        if let Some(m) = memo.as_mut()
            && (m.len() + 1).saturating_mul(np).saturating_mul(210) < 32_000_000
        {
            m.insert(key, run.clone());
        }
        run
    };
    Ok(run)
}
pub fn evaluate_convertible_credit_stress_attribution(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<ConvertibleCreditStressReport, AscotXvaError> {
    evaluate_stress(cache, unwinds, None)
}
fn evaluate_stress(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    unwinds: &[ConvertibleUnwindInstruction],
    mut memo: Option<&mut StressMemo>,
) -> Result<ConvertibleCreditStressReport, AscotXvaError> {
    let bases: Vec<_> = cache.sets[0].iter().map(|s| s.report.clone()).collect();
    let usage = stress_usage(&bases, unwinds)?;
    let np = cache.sets[0][0].tape.len();
    let mut scenarios = Vec::new();
    let mut path_cells = Vec::new();
    let mut work = ConvertibleMarginWork::default();
    for (s, scene) in cache.universe.scenes.iter().enumerate() {
        let mut baseline_profiles = Vec::new();
        let mut proposed_profiles = Vec::new();
        let mut gammas = Vec::new();
        let mut gamma_se = Vec::new();
        let mut proposed_gammas = Vec::new();
        let mut values = Vec::new();
        let mut risks = Vec::new();
        let mut sources = Vec::new();
        let mut equities = Vec::new();
        let mut paths = vec![[[0.0; 10]; 2]; np];
        for (j, node) in cache.sets[s].iter().enumerate() {
            let owner = &scene.universe.sets[j];
            let id = owner.config.csa.netting_set_id.to_owned();
            let run = stress_run(cache, s, j, &usage[j], memo.as_deref_mut(), &mut work)?;
            for ((out, a), b) in paths.iter_mut().zip(&node.baseline.paths).zip(&run.paths) {
                for k in 0..10 {
                    out[0][k] += a[k].val;
                    out[1][k] += b[k].val;
                }
            }
            let gamma_rows = |run: &LedgerRun<StressDual>| {
                run.paths
                    .iter()
                    .map(|p| p.map(|x| (x.d2[0][0] - x.d1[0]) / node.spot / node.spot))
                    .collect::<Vec<_>>()
            };
            let a = gamma_rows(&node.baseline);
            let b = gamma_rows(&run);
            let delta: Vec<_> = a
                .iter()
                .zip(&b)
                .map(|(a, b)| std::array::from_fn(|i| b[i] - a[i]))
                .collect();
            let status = stress_status(owner, &node.config, run.kink || node.baseline.kink);
            gammas.push((
                id.clone(),
                ConvertibleRiskChannel {
                    derivative: node.supported[0].then(|| mean_rows(&delta)),
                    status: if node.supported[0] {
                        status
                    } else {
                        RiskChannelStatus::Unavailable
                    },
                },
            ));
            proposed_gammas.push((
                id.clone(),
                ConvertibleRiskChannel {
                    derivative: node.supported[0].then(|| mean_rows(&b)),
                    status: if node.supported[0] {
                        stress_status(owner, &node.config, run.kink)
                    } else {
                        RiskChannelStatus::Unavailable
                    },
                },
            ));
            gamma_se.push((
                id.clone(),
                if node.supported[0] {
                    paired_margin_se(&delta)
                } else {
                    None
                },
            ));
            risks.push((
                id.clone(),
                node.risk
                    .factors
                    .iter()
                    .enumerate()
                    .map(|(d, f)| ConvertibleMarginSensitivity {
                        factor: f.clone(),
                        derivative: node.supported[d].then(|| run.derivative(d)),
                        standard_error: if node.supported[d] {
                            run.se(Some(d))
                        } else {
                            None
                        },
                        status: if node.supported[d] {
                            stress_status(owner, &node.config, run.kink)
                        } else {
                            RiskChannelStatus::Unavailable
                        },
                    })
                    .collect(),
            ));
            values.push((id.clone(), run.mean()));
            equities.push((id.clone(), node.equity.clone()));
            sources.push((id, node.sources.clone()));
            baseline_profiles.push(credit_profile(owner, scene, &node.baseline));
            proposed_profiles.push(credit_profile(owner, scene, &run));
        }
        let base_rows: Vec<_> = paths.iter().map(|p| p[0]).collect();
        let prop_rows: Vec<_> = paths.iter().map(|p| p[1]).collect();
        let diff: Vec<_> = paths
            .iter()
            .map(|p| std::array::from_fn(|i| p[1][i] - p[0][i]))
            .collect();
        scenarios.push(ConvertibleCreditScenarioReport {
            scenario_id: scene.id.clone(),
            toggle_mask: scene.mask,
            grade_sources: scene.sources.clone(),
            step_downs: scene.step_downs.clone(),
            baseline: mean_rows(&base_rows),
            proposed: mean_rows(&prop_rows),
            incremental: mean_rows(&diff),
            baseline_profiles,
            proposed_profiles,
            incremental_standard_error: paired_margin_se(&diff),
            incremental_spot_gammas: gammas,
            gamma_standard_errors: gamma_se,
            selected_equities: equities,
            proposed_set_values: values,
            proposed_spot_gammas: proposed_gammas,
            proposed_sensitivities: risks,
            parameter_response_sources: sources,
        });
        path_cells.push(paths);
    }
    let mut attributions = Vec::new();
    for (bit, switch) in [
        ConvertibleStressSwitch::WrongWayRisk,
        ConvertibleStressSwitch::CsaStepDown,
        ConvertibleStressSwitch::InitialMargin,
    ]
    .into_iter()
    .enumerate()
    {
        let mut rows = vec![[[0.0; 10]; 2]; np];
        for mask in 0..8usize {
            if mask & (1 << bit) != 0 {
                continue;
            }
            let w = if mask.count_ones() == 1 {
                1.0 / 6.0
            } else {
                1.0 / 3.0
            };
            for (p, row) in rows.iter_mut().enumerate() {
                for side in 0..2 {
                    for k in 0..10 {
                        row[side][k] += w
                            * (path_cells[mask | (1 << bit)][p][side][k]
                                - path_cells[mask][p][side][k]);
                    }
                }
            }
        }
        let base = mean_rows(&rows.iter().map(|p| p[0]).collect::<Vec<_>>());
        let proposed = mean_rows(&rows.iter().map(|p| p[1]).collect::<Vec<_>>());
        let delta: Vec<_> = rows
            .iter()
            .map(|p| std::array::from_fn(|i| p[1][i] - p[0][i]))
            .collect();
        attributions.push(ConvertibleStressAttribution {
            switch,
            baseline: base,
            proposed,
            incremental: mean_rows(&delta),
            incremental_standard_error: paired_margin_se(&delta),
        });
    }
    let report = ConvertibleCreditStressReport {
        bases,
        baseline_stress_change: scenarios[7].baseline.difference(scenarios[0].baseline),
        proposed_stress_change: scenarios[7].proposed.difference(scenarios[0].proposed),
        incremental_stress_change: scenarios[7]
            .incremental
            .difference(scenarios[0].incremental),
        scenarios,
        attributions,
        work,
        unwinds: unwinds.to_vec(),
    };
    report.validate()?;
    Ok(report)
}

fn same_values(a: ConvertibleMarginRiskValues, b: ConvertibleMarginRiskValues) -> bool {
    a.components()
        .into_iter()
        .zip(b.components())
        .all(|(x, y)| netting_identity(x, &[y]))
}
fn valid_se(s: Option<[f64; 10]>) -> bool {
    s.is_none_or(|s| s.into_iter().all(nonnegative))
}
fn validate_credit_profile(
    profile: &ConvertibleCreditSetProfile,
    original: &ConvertibleCreditSetProfile,
    b: &ConvertibleNettingSetMarginRiskReport,
    step: Option<&ConvertibleCsaStepDown>,
) -> Result<(), AscotXvaError> {
    let id = &b.xva_risk.base.netting_set_id;
    let len = b.xva_risk.base.horizon_times.len();
    for (side, stages, thresholds) in [
        (
            0,
            &profile.receive_stage_probability,
            &profile.expected_receive_threshold,
        ),
        (
            1,
            &profile.post_stage_probability,
            &profile.expected_post_threshold,
        ),
    ] {
        let schedule = if side == 0 {
            step.and_then(|s| s.receive.as_ref())
        } else {
            step.and_then(|s| s.post.as_ref())
        };
        let initial = if side == 0 {
            original.expected_receive_threshold.first()
        } else {
            original.expected_post_threshold.first()
        }
        .copied()
        .ok_or(netting_input("empty credit threshold grid"))?;
        if stages.len() != schedule.map_or(0, |s| s.stages.len())
            || schedule.is_some_and(|s| !credit_schedule_valid(s, initial))
            || stages.iter().any(|p| p.len() != len)
            || thresholds.len() != len
        {
            return Err(netting_input("invalid credit stage dimensions/contract"));
        }
        if let Some(schedule) = schedule {
            for k in 0..len {
                let mut threshold = initial;
                let mut previous = initial;
                for (stage, probability) in schedule.stages.iter().zip(stages) {
                    threshold += (stage.threshold - previous) * probability[k];
                    previous = stage.threshold;
                }
                if !netting_near(threshold, thresholds[k]) {
                    return Err(netting_input(
                        "effective thresholds disagree with latched stages",
                    ));
                }
            }
        }
    }
    if &profile.netting_set_id != id
        || profile.times != b.xva_risk.base.horizon_times
        || [
            &profile.expected_receive_threshold,
            &profile.expected_post_threshold,
            &profile.expected_vm_received,
            &profile.expected_vm_transfer,
            &profile.expected_posted_im,
            &profile.expected_received_im,
            &profile.expected_capital,
            &profile.expected_positive_exposure,
            &profile.expected_negative_exposure,
        ]
        .iter()
        .any(|p| p.len() != len || p.iter().any(|v| !v.is_finite()))
        || [
            &profile.expected_receive_threshold,
            &profile.expected_post_threshold,
            &profile.expected_posted_im,
            &profile.expected_received_im,
            &profile.expected_capital,
            &profile.expected_positive_exposure,
            &profile.expected_negative_exposure,
        ]
        .iter()
        .any(|p| p.iter().any(|v| *v < 0.0))
        || profile
            .receive_stage_probability
            .iter()
            .chain(&profile.post_stage_probability)
            .any(|p| {
                p.len() != len
                    || p.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                    || p.windows(2).any(|w| w[0] > w[1])
            })
    {
        return Err(netting_input("invalid credit account profile"));
    }
    Ok(())
}
impl ConvertibleCreditStressReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.bases.is_empty()
            || self.scenarios.len() != 8
            || self.attributions.len() != 3
            || !self.baseline_stress_change.valid()
            || !self.proposed_stress_change.valid()
            || !self.incremental_stress_change.valid()
        {
            return Err(netting_input("invalid credit stress dimensions/totals"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for b in &self.bases {
            b.validate()?;
            if !ids.insert(&b.xva_risk.base.netting_set_id) {
                return Err(netting_input("duplicate baseline legal set"));
            }
        }
        stress_usage(&self.bases, &self.unwinds)?;
        let mut scenario_ids = std::collections::BTreeSet::new();
        for (mask, s) in self.scenarios.iter().enumerate() {
            let n = self.bases.len();
            if s.toggle_mask as usize != mask
                || s.scenario_id.trim().is_empty()
                || !scenario_ids.insert(&s.scenario_id)
                || !s.baseline.valid()
                || !s.proposed.valid()
                || !s.incremental.valid()
                || !same_values(s.proposed.difference(s.baseline), s.incremental)
                || !valid_se(s.incremental_standard_error)
                || [
                    s.baseline_profiles.len(),
                    s.proposed_profiles.len(),
                    s.incremental_spot_gammas.len(),
                    s.proposed_spot_gammas.len(),
                    s.gamma_standard_errors.len(),
                    s.proposed_set_values.len(),
                    s.proposed_sensitivities.len(),
                    s.parameter_response_sources.len(),
                    s.selected_equities.len(),
                ]
                .iter()
                .any(|x| *x != n)
                || !same_values(
                    sum_values(s.proposed_set_values.iter().map(|x| x.1)),
                    s.proposed,
                )
            {
                return Err(netting_input(
                    "invalid stress cell/profile dimensions or financial identities",
                ));
            }
            for (j, b) in self.bases.iter().enumerate() {
                let id = &b.xva_risk.base.netting_set_id;
                for profile in [&s.baseline_profiles[j], &s.proposed_profiles[j]] {
                    validate_credit_profile(
                        profile,
                        &self.scenarios[0].baseline_profiles[j],
                        b,
                        s.step_downs.iter().find(|step| &step.netting_set_id == id),
                    )?;
                }
                for (key, g) in [&s.incremental_spot_gammas[j], &s.proposed_spot_gammas[j]] {
                    if key != id
                        || g.derivative.is_some_and(|v| !v.valid())
                        || (g.derivative.is_none()) != (g.status == RiskChannelStatus::Unavailable)
                    {
                        return Err(netting_input("invalid stress gamma"));
                    }
                }
                if &s.gamma_standard_errors[j].0 != id
                    || !valid_se(s.gamma_standard_errors[j].1)
                    || &s.proposed_set_values[j].0 != id
                    || !s.proposed_set_values[j].1.valid()
                    || &s.proposed_sensitivities[j].0 != id
                    || &s.parameter_response_sources[j].0 != id
                    || s.parameter_response_sources[j].1.is_empty()
                    || &s.selected_equities[j].0 != id
                    || !b
                        .xva_risk
                        .trade_bindings
                        .iter()
                        .any(|t| t.equity_id == s.selected_equities[j].1)
                {
                    return Err(netting_input("invalid stress set risk binding"));
                }
                if s.proposed_sensitivities[j].1.len() != 4
                    || s.proposed_sensitivities[j]
                        .1
                        .iter()
                        .enumerate()
                        .any(|(i, r)| {
                            s.proposed_sensitivities[j].1[..i]
                                .iter()
                                .any(|a| a.factor == r.factor)
                        })
                {
                    return Err(netting_input("incomplete/duplicate proposed risk factors"));
                }
                for r in &s.proposed_sensitivities[j].1 {
                    if r.derivative.is_some_and(|v| !v.valid())
                        || !valid_se(r.standard_error)
                        || (r.derivative.is_none()) != (r.status == RiskChannelStatus::Unavailable)
                    {
                        return Err(netting_input("invalid proposed first risk"));
                    }
                }
            }
        }
        if !same_values(
            sum_values(self.bases.iter().map(|b| b.values())),
            self.scenarios[0].baseline,
        ) {
            return Err(netting_input("mask-zero baseline binding mismatch"));
        }
        for (bit, a) in self.attributions.iter().enumerate() {
            if a.switch
                != [
                    ConvertibleStressSwitch::WrongWayRisk,
                    ConvertibleStressSwitch::CsaStepDown,
                    ConvertibleStressSwitch::InitialMargin,
                ][bit]
                || !a.baseline.valid()
                || !a.proposed.valid()
                || !a.incremental.valid()
                || !valid_se(a.incremental_standard_error)
            {
                return Err(netting_input("invalid Shapley channels"));
            }
            for side in 0..3 {
                let value = |s: &ConvertibleCreditScenarioReport| {
                    [s.baseline, s.proposed, s.incremental][side]
                };
                let expected = sum_values((0..8usize).filter(|m| m & (1 << bit) == 0).map(|m| {
                    value(&self.scenarios[m | (1 << bit)])
                        .difference(value(&self.scenarios[m]))
                        .scaled(if m.count_ones() == 1 {
                            1.0 / 6.0
                        } else {
                            1.0 / 3.0
                        })
                }));
                if !same_values(expected, [a.baseline, a.proposed, a.incremental][side]) {
                    return Err(netting_input("Shapley attribution mismatch"));
                }
            }
        }
        for side in 0..3 {
            let get =
                |s: &ConvertibleCreditScenarioReport| [s.baseline, s.proposed, s.incremental][side];
            let change = [
                self.baseline_stress_change,
                self.proposed_stress_change,
                self.incremental_stress_change,
            ][side];
            if !same_values(
                change,
                get(&self.scenarios[7]).difference(get(&self.scenarios[0])),
            ) || !same_values(
                change,
                sum_values(
                    self.attributions
                        .iter()
                        .map(|a| [a.baseline, a.proposed, a.incremental][side]),
                ),
            ) {
                return Err(netting_input("stress efficiency identity failed"));
            }
        }
        Ok(())
    }
}
struct CompressionSetView<'a> {
    value: ConvertibleMarginRiskValues,
    posted: &'a [f64],
    equity: &'a str,
    gamma: ConvertibleRiskChannel,
}
struct CompressionSceneView<'a> {
    scenario_id: &'a str,
    sets: Vec<CompressionSetView<'a>>,
}
fn compression_limits(
    report: &ConvertibleCreditStressReport,
    limits: &[ConvertibleStressLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    let usage = stress_usage(&report.bases, &report.unwinds)?;
    let scenes: Vec<_> = report
        .scenarios
        .iter()
        .map(|s| CompressionSceneView {
            scenario_id: &s.scenario_id,
            sets: (0..report.bases.len())
                .map(|j| CompressionSetView {
                    value: s.proposed_set_values[j].1,
                    posted: &s.proposed_profiles[j].expected_posted_im,
                    equity: &s.selected_equities[j].1,
                    gamma: s.proposed_spot_gammas[j].1.clone(),
                })
                .collect(),
        })
        .collect();
    compression_limits_view(&report.bases, &usage, &scenes, limits)
}
fn compression_limits_view(
    bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
    usage: &[Vec<f64>],
    scenes: &[CompressionSceneView<'_>],
    limits: &[ConvertibleStressLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    limits
        .iter()
        .map(|l| {
            let s = scenes
                .iter()
                .find(|s| s.scenario_id == l.scenario_id)
                .ok_or(netting_input("unknown stress limit scenario"))?;
            let sets: Vec<_> = bases
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    l.netting_set_id
                        .as_ref()
                        .is_none_or(|id| id == &b.xva_risk.base.netting_set_id)
                })
                .map(|(j, _)| j)
                .collect();
            if sets.is_empty() {
                return Err(netting_input("unknown stress limit set"));
            }
            let value = match &l.metric {
                ConvertibleStressLimitMetric::TotalXvaCost => {
                    Some(sets.iter().map(|&j| s.sets[j].value.total_cost()).sum())
                }
                ConvertibleStressLimitMetric::PostedIm { time } => {
                    let mut v = 0.0;
                    for &j in &sets {
                        let p = &s.sets[j];
                        let k = bases[j]
                            .xva_risk
                            .base
                            .horizon_times
                            .iter()
                            .position(|t| t == time)
                            .ok_or(netting_input(
                                "IM limit requires matching explicit native calendar observations",
                            ))?;
                        v += p.posted[k];
                    }
                    Some(v)
                }
                ConvertibleStressLimitMetric::GrossFace => Some(
                    sets.iter()
                        .map(|&j| {
                            bases[j]
                                .xva_risk
                                .trade_bindings
                                .iter()
                                .enumerate()
                                .map(|(i, t)| (t.signed_face_notional - usage[j][i]).abs())
                                .sum::<f64>()
                        })
                        .sum(),
                ),
                ConvertibleStressLimitMetric::SpotGammaTotalXva { equity_id } => {
                    if !bases
                        .iter()
                        .flat_map(|b| &b.xva_risk.trade_bindings)
                        .any(|t| &t.equity_id == equity_id)
                    {
                        return Err(netting_input("unknown gamma-limit equity"));
                    }
                    let mut v = Some(0.0);
                    for &j in &sets {
                        // Other equities do not acquire a fabricated zero gamma.
                        if bases[j]
                            .xva_risk
                            .trade_bindings
                            .iter()
                            .any(|t| &t.equity_id == equity_id)
                        {
                            if s.sets[j].equity != equity_id {
                                return Err(netting_input(
                                    "gamma limit selects an unprepared equity",
                                ));
                            }
                            let g = &s.sets[j].gamma;
                            v = v
                                .zip(
                                    g.derivative
                                        .filter(|_| g.status == RiskChannelStatus::Smooth),
                                )
                                .map(|(v, g)| v + g.total_cost());
                        }
                    }
                    v
                }
            };
            let lower_slack = value.zip(l.lower).map(|(v, l)| v - l);
            let upper_slack = value.zip(l.upper).map(|(v, u)| u - v);
            let status = if value.is_none() {
                ConvertiblePreDealLimitStatus::Unavailable
            } else if lower_slack.into_iter().chain(upper_slack).any(|s| s < 0.0) {
                ConvertiblePreDealLimitStatus::Breached
            } else {
                ConvertiblePreDealLimitStatus::Satisfied
            };
            Ok(ConvertiblePreDealLimitResult {
                id: l.id.clone(),
                baseline: None,
                augmented: value,
                incremental: value,
                lower_slack,
                upper_slack,
                status,
            })
        })
        .collect()
}
fn compression_inputs(
    legs: &[ConvertibleCompressionLeg],
    groups: &[ConvertibleCompressionGroup],
    limits: &[ConvertibleStressLimit],
    weights: &[(String, f64)],
    budget: usize,
    scene_ids: &[String],
) -> Result<usize, AscotXvaError> {
    if legs.len() > 32 || budget == 0 || budget > 1_000_000 || weights.is_empty() {
        return Err(netting_input("invalid compression dimensions/budget"));
    }
    let mut total = 1usize;
    for l in legs {
        if l.netting_set_id.trim().is_empty()
            || l.trade_id.trim().is_empty()
            || !l.face_per_lot.is_finite()
            || l.face_per_lot <= 0.0
            || l.max_removed_lots > (1u64 << 53)
            || !l.cash_price_per_face.is_finite()
            || !l.execution.validate()
        {
            return Err(netting_input("invalid compression lot/fee"));
        }
        total = total
            .checked_mul(
                usize::try_from(l.max_removed_lots)
                    .ok()
                    .and_then(|n| n.checked_add(1))
                    .ok_or(netting_input("lot cardinality overflow"))?,
            )
            .ok_or(netting_input("lot cardinality overflow"))?;
    }
    let mut ids = std::collections::BTreeSet::new();
    for g in groups {
        if g.id.trim().is_empty()
            || !ids.insert(&g.id)
            || g.leg_indices.is_empty()
            || g.leg_indices
                .iter()
                .enumerate()
                .any(|(i, j)| *j >= legs.len() || g.leg_indices[..i].contains(j))
        {
            return Err(netting_input("invalid compression group"));
        }
    }
    ids.clear();
    for l in limits {
        if l.id.trim().is_empty()
            || !ids.insert(&l.id)
            || !scene_ids.contains(&l.scenario_id)
            || (l.lower.is_none() && l.upper.is_none())
            || l.lower.into_iter().chain(l.upper).any(|x| !x.is_finite())
            || l.lower.zip(l.upper).is_some_and(|(a, b)| a > b)
        {
            return Err(netting_input("invalid stress limit"));
        }
    }
    ids.clear();
    for (id, w) in weights {
        if !scene_ids.contains(id) || !ids.insert(id) || !nonnegative(*w) {
            return Err(netting_input("invalid objective scenario weights"));
        }
    }
    if !netting_identity(weights.iter().map(|x| x.1).sum(), &[1.0]) {
        return Err(netting_input("objective weights must sum to one"));
    }
    Ok(total)
}
// Exact zero test in common face units, before any unit-face division.
fn preserves_claim(
    group: &ConvertibleCompressionGroup,
    unwinds: &[ConvertibleUnwindInstruction],
) -> bool {
    if !group.preserve_net_claim {
        return true;
    }
    let mut bins = [0i128; 34];
    for &i in &group.leg_indices {
        let x = unwinds[i].signed_face_removed;
        if !x.is_finite() {
            return false;
        }
        let bits = x.to_bits();
        let e = ((bits >> 52) & 2047) as usize;
        let mantissa = (bits & ((1u64 << 52) - 1)) | if e == 0 { 0 } else { 1u64 << 52 };
        let shift = e.saturating_sub(1);
        let value = i128::from(mantissa) << (shift % 64);
        bins[shift / 64] += if x.is_sign_negative() { -value } else { value };
    }
    for i in 0..33 {
        bins[i + 1] += bins[i] >> 64;
        if bins[i] & ((1i128 << 64) - 1) != 0 {
            return false;
        }
    }
    bins[33] == 0
}

fn compression_objective(
    r: &ConvertibleCreditStressReport,
    weights: &[(String, f64)],
    cash: f64,
    fees: f64,
) -> f64 {
    weights
        .iter()
        .map(|(id, w)| {
            let v = r
                .scenarios
                .iter()
                .find(|s| &s.scenario_id == id)
                .unwrap()
                .incremental;
            w * (v.total_cost() - v.clean_value)
        })
        .sum::<f64>()
        - cash
        + fees
}
pub struct PreparedConvertibleCompressionGrid<'c, 'u, 'a> {
    cache: &'c PreparedConvertibleCreditStressCache<'u, 'a>,
    legs: Vec<ConvertibleCompressionLeg>,
    groups: Vec<ConvertibleCompressionGroup>,
    limits: Vec<ConvertibleStressLimit>,
    scenario_weights: Vec<(String, f64)>,
    max_evaluations: usize,
    total_points: usize,
}
pub fn prepare_convertible_compression_grid<'c, 'u, 'a>(
    cache: &'c PreparedConvertibleCreditStressCache<'u, 'a>,
    request: &ConvertibleCompressionRequest<'_>,
) -> Result<PreparedConvertibleCompressionGrid<'c, 'u, 'a>, AscotXvaError> {
    let bases: Vec<_> = cache.sets[0].iter().map(|n| n.report.clone()).collect();
    let scene_ids: Vec<_> = cache.universe.scenes.iter().map(|s| s.id.clone()).collect();
    let total = compression_inputs(
        request.legs,
        request.groups,
        request.limits,
        request.scenario_weights,
        request.max_evaluations,
        &scene_ids,
    )?;
    let bindings = request
        .legs
        .iter()
        .map(|l| {
            let b = bases
                .iter()
                .find(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .ok_or(netting_input("unknown compression set"))?;
            b.xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == l.trade_id)
                .ok_or(netting_input("unknown compression source"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for g in request.groups.iter().filter(|g| g.preserve_net_claim) {
        let a = bindings[g.leg_indices[0]];
        if g.leg_indices.iter().any(|&i| {
            let b = bindings[i];
            a.contract != b.contract
                || a.market != b.market
                || a.model != b.model
                || a.payoff != b.payoff
                || a.issuer_id != b.issuer_id
                || a.equity_id != b.equity_id
        }) {
            return Err(netting_input(
                "compression group requires equivalent typed claims",
            ));
        }
    }
    Ok(PreparedConvertibleCompressionGrid {
        cache,
        legs: request.legs.to_vec(),
        groups: request.groups.to_vec(),
        limits: request.limits.to_vec(),
        scenario_weights: request.scenario_weights.to_vec(),
        max_evaluations: request.max_evaluations,
        total_points: total,
    })
}
pub fn solve_convertible_portfolio_compression_and_unwind(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    request: &ConvertibleCompressionRequest<'_>,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    solve_compression(
        &prepare_convertible_compression_grid(cache, request)?,
        false,
    )
}
pub fn solve_convertible_compression_grid_exact(
    grid: &PreparedConvertibleCompressionGrid<'_, '_, '_>,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    solve_compression(grid, true)
}
fn solve_compression(
    grid: &PreparedConvertibleCompressionGrid<'_, '_, '_>,
    score_first: bool,
) -> Result<ConvertibleCompressionReport, AscotXvaError> {
    let cache = grid.cache;
    let request = ConvertibleCompressionRequest {
        legs: &grid.legs,
        groups: &grid.groups,
        limits: &grid.limits,
        scenario_weights: &grid.scenario_weights,
        max_evaluations: grid.max_evaluations,
    };
    let total = grid.total_points;
    let bases: Vec<_> = cache.sets[0].iter().map(|n| n.report.clone()).collect();
    let bindings: Vec<_> = request
        .legs
        .iter()
        .map(|l| {
            bases
                .iter()
                .find(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .unwrap()
                .xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == l.trade_id)
                .unwrap()
        })
        .collect();
    let mut out = ConvertibleCompressionReport {
        legs: request.legs.to_vec(),
        groups: request.groups.to_vec(),
        requested_limits: request.limits.to_vec(),
        scenario_weights: request.scenario_weights.to_vec(),
        max_evaluations: request.max_evaluations,
        status: HedgeSearchStatus::InfeasibleGrid,
        selected_removed_lots: None,
        selected_unwinds: Vec::new(),
        selected_stress: None,
        execution_cost: None,
        settlement_cash: None,
        objective: None,
        capacity_slack_by_leg: Vec::new(),
        limits: Vec::new(),
        evaluated_points: 0,
        feasible_points: 0,
        total_points: total,
        work: Default::default(),
    };
    let mut memo = StressMemo::new();
    let mut best_gross = 0.0;
    let mut scores = score_first.then(|| CompressionScores::new(cache));
    for index in 0..total.min(request.max_evaluations) {
        out.evaluated_points += 1;
        let mut index = index;
        let mut lots = vec![0u64; request.legs.len()];
        for j in (0..lots.len()).rev() {
            let n = request.legs[j].max_removed_lots + 1;
            lots[j] = index as u64 % n;
            index /= n as usize;
        }
        let mut cash = 0.0;
        let mut fees = 0.0;
        let mut gross = 0.0;
        let unwinds: Vec<_> = lots
            .iter()
            .zip(request.legs)
            .zip(&bindings)
            .map(|((&n, l), b)| {
                let face = n as f64 * l.face_per_lot * b.signed_face_notional.signum();
                let proceeds = face * l.cash_price_per_face;
                cash += proceeds;
                fees += l.execution.at(-face);
                gross += face.abs();
                ConvertibleUnwindInstruction {
                    netting_set_id: l.netting_set_id.clone(),
                    trade_id: l.trade_id.clone(),
                    signed_face_removed: face,
                    settlement_cash: proceeds,
                }
            })
            .collect();
        if [cash, fees, gross].iter().any(|v| !v.is_finite()) {
            return Err(netting_input("compression quantity/cash overflow"));
        }
        let Ok(usage) = stress_usage(&bases, &unwinds) else {
            continue;
        };
        if request.groups.iter().any(|g| !preserves_claim(g, &unwinds)) {
            continue;
        }
        let (stress, limits, incremental) = if score_first {
            let (limits, incremental) = scores.as_mut().unwrap().evaluate(
                cache,
                &bases,
                &usage,
                request.limits,
                &mut memo,
                &mut out.work,
            )?;
            (None, limits, incremental)
        } else {
            let stress = evaluate_stress(cache, &unwinds, Some(&mut memo))?;
            out.work.ledger_sweeps += stress.work.ledger_sweeps;
            let limits = compression_limits(&stress, request.limits)?;
            let incremental = std::array::from_fn(|i| stress.scenarios[i].incremental);
            (Some(stress), limits, incremental)
        };
        if limits
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            continue;
        }
        out.feasible_points += 1;
        let objective = request
            .scenario_weights
            .iter()
            .map(|(id, w)| {
                let i = cache
                    .universe
                    .scenes
                    .iter()
                    .position(|s| &s.id == id)
                    .unwrap();
                let v = incremental[i];
                w * (v.total_cost() - v.clean_value)
            })
            .sum::<f64>()
            - cash
            + fees;
        if !objective.is_finite() {
            return Err(netting_input("compression objective overflow"));
        }
        let better = out.objective.is_none_or(|v| {
            objective < v
                || (objective == v
                    && (gross > best_gross
                        || (gross == best_gross
                            && lots < *out.selected_removed_lots.as_ref().unwrap())))
        });
        if better {
            let slacks = request
                .legs
                .iter()
                .map(|l| {
                    let j = bases
                        .iter()
                        .position(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                        .unwrap();
                    let i = bases[j]
                        .xva_risk
                        .trade_bindings
                        .iter()
                        .position(|t| t.trade_id == l.trade_id)
                        .unwrap();
                    bases[j].xva_risk.trade_bindings[i]
                        .signed_face_notional
                        .abs()
                        - usage[j][i].abs()
                })
                .collect();
            out.selected_removed_lots = Some(lots);
            out.selected_unwinds = unwinds;
            out.selected_stress = stress;
            out.execution_cost = Some(fees);
            out.settlement_cash = Some(cash);
            out.objective = Some(objective);
            out.capacity_slack_by_leg = slacks;
            out.limits = limits;
            best_gross = gross;
        }
    }
    out.status = if out.evaluated_points < total {
        HedgeSearchStatus::BudgetLimitedBestFound
    } else if out.selected_removed_lots.is_some() {
        HedgeSearchStatus::GlobalGridOptimum
    } else {
        HedgeSearchStatus::InfeasibleGrid
    };
    if score_first && out.selected_removed_lots.is_some() {
        let stress = evaluate_stress(cache, &out.selected_unwinds, Some(&mut memo))?;
        out.work.ledger_sweeps += stress.work.ledger_sweeps;
        let objective = compression_objective(
            &stress,
            request.scenario_weights,
            out.settlement_cash.unwrap(),
            out.execution_cost.unwrap(),
        );
        if objective.to_bits() != out.objective.unwrap().to_bits()
            || compression_limits(&stress, request.limits)? != out.limits
        {
            return Err(AscotXvaError::Numerical(
                "compression score/materialization mismatch",
            ));
        }
        out.selected_stress = Some(stress);
    }
    out.validate()?;
    Ok(out)
}
impl ConvertibleCompressionReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.evaluated_points > self.total_points
            || self.evaluated_points > self.max_evaluations
            || self.feasible_points > self.evaluated_points
            || self.total_points == 0
            || self.evaluated_points == 0
            || (self.status == HedgeSearchStatus::BudgetLimitedBestFound)
                != (self.evaluated_points < self.total_points)
        {
            return Err(netting_input("invalid compression completeness"));
        }
        let scene_ids: Vec<_> = self.selected_stress.as_ref().map_or_else(
            || {
                self.scenario_weights
                    .iter()
                    .map(|x| x.0.clone())
                    .chain(self.requested_limits.iter().map(|x| x.scenario_id.clone()))
                    .collect()
            },
            |r| r.scenarios.iter().map(|s| s.scenario_id.clone()).collect(),
        );
        if compression_inputs(
            &self.legs,
            &self.groups,
            &self.requested_limits,
            &self.scenario_weights,
            self.max_evaluations,
            &scene_ids,
        )? != self.total_points
        {
            return Err(netting_input("compression input cardinality mismatch"));
        }
        let Some(lots) = &self.selected_removed_lots else {
            if self.feasible_points != 0
                || self.status == HedgeSearchStatus::GlobalGridOptimum
                || !self.selected_unwinds.is_empty()
                || self.selected_stress.is_some()
                || self.execution_cost.is_some()
                || self.settlement_cash.is_some()
                || self.objective.is_some()
                || !self.capacity_slack_by_leg.is_empty()
                || !self.limits.is_empty()
            {
                return Err(netting_input(
                    "no-winner compression contains selected data",
                ));
            }
            return Ok(());
        };
        let r = self
            .selected_stress
            .as_ref()
            .ok_or(netting_input("compression lacks selected stress"))?;
        r.validate()?;
        if self.feasible_points == 0
            || self.status == HedgeSearchStatus::InfeasibleGrid
            || lots.len() != self.legs.len()
            || self.selected_unwinds.len() != lots.len()
            || self.capacity_slack_by_leg.len() != lots.len()
            || self.selected_unwinds != r.unwinds
        {
            return Err(netting_input("invalid selected compression dimensions"));
        }
        let usage = stress_usage(&r.bases, &r.unwinds)?;
        let mut cash = 0.0;
        let mut fees = 0.0;
        for (i, (l, u)) in self.legs.iter().zip(&self.selected_unwinds).enumerate() {
            let j = r
                .bases
                .iter()
                .position(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                .ok_or(netting_input("selected set mismatch"))?;
            let k = r.bases[j]
                .xva_risk
                .trade_bindings
                .iter()
                .position(|b| b.trade_id == l.trade_id)
                .ok_or(netting_input("selected source mismatch"))?;
            let original = r.bases[j].xva_risk.trade_bindings[k].signed_face_notional;
            if lots[i] > l.max_removed_lots
                || u.netting_set_id != l.netting_set_id
                || u.trade_id != l.trade_id
                || u.signed_face_removed != lots[i] as f64 * l.face_per_lot * original.signum()
                || !netting_identity(
                    u.settlement_cash,
                    &[u.signed_face_removed * l.cash_price_per_face],
                )
                || !netting_identity(
                    self.capacity_slack_by_leg[i],
                    &[original.abs() - usage[j][k].abs()],
                )
            {
                return Err(netting_input("selected lot/cash/capacity mismatch"));
            }
            cash += u.settlement_cash;
            fees += l.execution.at(-u.signed_face_removed);
        }
        for group in self.groups.iter().filter(|g| g.preserve_net_claim) {
            let binding = |i: usize| {
                let l = &self.legs[i];
                r.bases
                    .iter()
                    .find(|b| b.xva_risk.base.netting_set_id == l.netting_set_id)
                    .unwrap()
                    .xva_risk
                    .trade_bindings
                    .iter()
                    .find(|t| t.trade_id == l.trade_id)
                    .unwrap()
            };
            let first = binding(group.leg_indices[0]);
            if group.leg_indices.iter().any(|&i| {
                let b = binding(i);
                b.contract != first.contract
                    || b.market != first.market
                    || b.model != first.model
                    || b.payoff != first.payoff
                    || b.issuer_id != first.issuer_id
                    || b.equity_id != first.equity_id
            }) || !preserves_claim(group, &self.selected_unwinds)
            {
                return Err(netting_input(
                    "selected compression violates claim preservation",
                ));
            }
        }
        let limits = compression_limits(r, &self.requested_limits)?;
        if limits != self.limits
            || limits
                .iter()
                .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
            || self
                .settlement_cash
                .is_none_or(|x| !netting_identity(x, &[cash]))
            || self
                .execution_cost
                .is_none_or(|x| !netting_identity(x, &[fees]))
            || self.objective.is_none_or(|x| {
                !netting_identity(
                    x,
                    &[compression_objective(r, &self.scenario_weights, cash, fees)],
                )
            })
        {
            return Err(netting_input("compression economic/limit inconsistency"));
        }
        Ok(())
    }
}

/// Frozen-map initial-spot directions within one legal collateral account.
pub struct ConvertibleSpotBlockPreparation<'a, const E: usize> {
    pub equity_ids: [&'a str; E],
    pub settlement_cash: &'a [ConvertibleSettlementCashTape<'a>],
}
type SpotBlockTape<const E: usize> = Vec<Vec<LedgerNode<ql_ad::Dual2<E>>>>;
pub struct PreparedConvertibleSpotBlockCache<'c, 'p, 'a, const E: usize> {
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    equity_ids: [String; E],
    spots: [f64; E],
    config: OwnedMarginConfig,
    risk: NettingXvaRiskConfig,
    laws: Vec<MarginPathLaw>,
    slots: [Option<usize>; E],
    aggregate: SpotBlockTape<E>,
    units: Vec<std::sync::Arc<SpotBlockTape<E>>>,
    baseline: LedgerRun<ql_ad::Dual2<E>>,
    baseline_first: Option<MarginRun<1>>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleSpotBlockRisk<const E: usize> {
    pub values: ConvertibleMarginRiskValues,
    pub deltas: [ConvertibleRiskChannel; E],
    pub gammas: [[ConvertibleRiskChannel; E]; E],
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleSpotBlockReport<const E: usize> {
    pub netting_set_id: String,
    pub equity_ids: [String; E],
    pub initial_spots: [f64; E],
    pub baseline: ConvertibleSpotBlockRisk<E>,
    pub proposed: ConvertibleSpotBlockRisk<E>,
    pub incremental: ConvertibleSpotBlockRisk<E>,
    pub delta_standard_errors: [Option<[f64; 10]>; E],
    pub gamma_standard_errors: [[Option<[f64; 10]>; E]; E],
    pub unwinds: Vec<ConvertibleUnwindInstruction>,
    pub scope: ConvertibleGreekScope,
    pub work: ConvertibleMarginWork,
}

// First-order division and difference-of-means follow a distinct floating-point
// rounding order from Dual2 gamma replay. Preserve both in the E=1 reduction.
fn spot_first_tape<const E: usize>(tape: &SpotBlockTape<E>) -> Vec<Vec<MarginNode<1>>> {
    tape.iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: ql_ad::Dual2<E>| MarginDual::<1>::jet(x.val, |_| x.d1[0], |_, _| 0.0);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect()
}

pub fn prepare_convertible_spot_block_cache<'c, 'p, 'a, const E: usize>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleSpotBlockPreparation<'_, E>,
) -> Result<PreparedConvertibleSpotBlockCache<'c, 'p, 'a, E>, AscotXvaError> {
    if !(1..=8).contains(&E) {
        return Err(netting_input("spot block requires one to eight equities"));
    }
    let MarginCacheData::Risk(data) = &base.data else {
        return Err(netting_input(
            "spot block requires prepared spot directions",
        ));
    };
    let owner = base.owner;
    if data.risk.scope != NettingXvaRiskScope::FrozenSurfacePathLaw
        || data.risk.include_removals
        || data.risk.include_trade_marginals
        || data.risk.factors.len() != E
        || data.config.state_fd_steps.is_some()
        || !data.config.responses.is_empty()
        || request.equity_ids.iter().enumerate().any(|(i, id)| {
            request.equity_ids[..i].contains(id)
                || data.risk.factors[i]
                    != (NettingXvaRiskFactor::LogSpot {
                        equity_id: (*id).into(),
                    })
                || !data.supported[i]
        })
        || request
            .settlement_cash
            .iter()
            .flat_map(|t| t.paths.iter().flatten())
            .any(|r| !r.parameter_tangents.is_empty())
    {
        return Err(netting_input(
            "spot block requires unique ordered frozen LogSpot directions and spatial-only cash",
        ));
    }
    let mut spots = [0.0; E];
    for (i, id) in request.equity_ids.iter().enumerate() {
        spots[i] = owner
            .trades
            .iter()
            .find(|t| t.equity_id == *id)
            .ok_or(netting_input("unknown spot-block equity"))?
            .prepared
            .market()
            .spot;
        if !spots[i].is_finite() || spots[i] <= 0.0 {
            return Err(netting_input("invalid spot-block initial spot"));
        }
    }
    // Bound retained units, overlays, contraction buffers, copied path laws/cash,
    // and output rows in f64-sized words before allocating any of them.
    let law_storage = data
        .laws
        .iter()
        .flat_map(|p| p.tangents.iter().flatten())
        .try_fold(0usize, |n, t| {
            n.checked_add(
                std::mem::size_of::<ccb::HybridCbPathTangents>().div_ceil(8)
                    + 3 * t.equity_coordinates.len()
                    + t.equity_log_spot_second.len()
                    + t.counterparty_hazard_integrals.len(),
            )
        });
    let cash_storage = request
        .settlement_cash
        .iter()
        .flat_map(|t| t.paths.iter().flatten())
        .try_fold(0usize, |n, r| {
            let k = &r.event_state_key;
            let bytes = std::mem::size_of_val(r)
                .checked_add(k.event_version.0.len())?
                .checked_add(k.calendar_version.len())?
                .checked_add(k.venue_code.len())?
                .checked_add(
                    k.trigger_counters
                        .len()
                        .checked_mul(std::mem::size_of::<ccb::TriggerCounterKey>())?,
                )?;
            n.checked_add(bytes.div_ceil(8))
        });
    let storage = owner
        .paths
        .len()
        .checked_mul(owner.mark_indices.len())
        .and_then(|n| n.checked_mul((data.config.mapping.len() + 2) * (1 + E + E * E) + 16))
        .and_then(|n| n.checked_mul(owner.trades.len() + 4))
        .and_then(|n| n.checked_add(law_storage?))
        .and_then(|n| n.checked_add(cash_storage?))
        .and_then(|n| {
            owner
                .paths
                .len()
                .checked_mul(40 * (1 + E + E * E))
                .and_then(|m| n.checked_add(m))
        });
    if storage.is_none_or(|n| n > 32_000_000) {
        return Err(netting_input("spot block workspace exceeds bound"));
    }
    let mut config = data.config.clone();
    config.order3 = true;
    install_cash_tapes(owner, &owner.trades, &mut config, request.settlement_cash)?;
    let slots = std::array::from_fn(|i| data.slots[i]);
    let mut aggregate = vec![
        vec![LedgerNode::zero(config.mapping.len()); owner.mark_indices.len()];
        owner.paths.len()
    ];
    let mut units: Vec<std::sync::Arc<SpotBlockTape<E>>> = Vec::new();
    for (i, t) in owner.trades.iter().enumerate() {
        let reused = owner.trades[..i].iter().position(|u| {
            u.equity_id == t.equity_id
                && u.issuer_id == t.issuer_id
                && u.prepared.contract() == t.prepared.contract()
                && u.payoff == t.payoff
                && std::ptr::eq(u.surface, t.surface)
                && same_unit_responses(&config, t.trade_id, u.trade_id)
                && !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. })
        });
        let unit = if let Some(j) = reused {
            units[j].clone()
        } else {
            let mut tape = Vec::with_capacity(owner.paths.len());
            for p in 0..owner.paths.len() {
                let path = owner.margin_unit_path::<E>(
                    &owner.trade_view(i),
                    p,
                    &owner.policy[i],
                    Some(&owner.actions[p][i]),
                    &config,
                    MarginPathRisk {
                        law: &data.laws[p],
                        slots: &slots,
                        work: &mut ConvertibleMarginWork::default(),
                    },
                )?;
                tape.push(
                    path.into_iter()
                        .map(|n| {
                            // Each admitted spot direction moves only its own equity. Thus
                            // direct cross entries vanish; cross IM/account risk is replayed,
                            // not discarded. Diagonals retain the full J/H/T/K contraction.
                            let lift = |x: MarginDual<E>, second: &dyn Fn(usize) -> f64| {
                                ql_ad::Dual2::<E>::jet(
                                    x.val,
                                    |d| x.d[d],
                                    |a, b| if a == b { second(a) } else { 0.0 },
                                )
                            };
                            LedgerNode {
                                value: lift(n.value, &|d| n.cash_second[d][0]),
                                paid: lift(n.paid, &|d| n.cash_second[d][1]),
                                factors: n
                                    .factors
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &x)| lift(x, &|d| n.factor_second[d][i]))
                                    .collect(),
                                cash_second: Vec::new(),
                                factor_second: Vec::new(),
                                kink: n.kink,
                            }
                        })
                        .collect(),
                );
            }
            std::sync::Arc::new(tape)
        };
        let weight = ql_ad::Dual2::from_value(
            t.signed_face_notional / t.prepared.contract().spec.spec.face_per_unit,
        );
        for (p, u) in aggregate.iter_mut().zip(unit.iter()) {
            for (a, u) in p.iter_mut().zip(u) {
                a.add_scaled(u, weight);
            }
        }
        units.push(unit);
    }
    let baseline = owner.run_margin(&aggregate, &config, &data.risk, &data.laws, &slots, false)?;
    let baseline_first = if E == 1 {
        Some(owner.run_margin(
            &spot_first_tape(&aggregate),
            &config,
            &data.risk,
            &data.laws,
            &slots,
            false,
        )?)
    } else {
        None
    };
    Ok(PreparedConvertibleSpotBlockCache {
        base,
        equity_ids: request.equity_ids.map(str::to_owned),
        spots,
        config,
        risk: data.risk.clone(),
        laws: data.laws.clone(),
        slots,
        aggregate,
        units,
        baseline,
        baseline_first,
    })
}

pub fn evaluate_convertible_spot_block<const E: usize>(
    cache: &PreparedConvertibleSpotBlockCache<'_, '_, '_, E>,
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<ConvertibleSpotBlockReport<E>, AscotXvaError> {
    let owner = cache.base.owner;
    let usage = stress_usage(&[cache.base.report().clone()], unwinds)?;
    let mut tape = cache.aggregate.clone();
    let mut first_tape = (E == 1).then(|| spot_first_tape(&cache.aggregate));
    for (i, &face) in usage[0].iter().enumerate().filter(|(_, f)| **f != 0.0) {
        let unit_face = owner.trades[i].prepared.contract().spec.spec.face_per_unit;
        let weight = ql_ad::Dual2::from_value(if E == 1 {
            -face * (1.0 / unit_face)
        } else {
            -face / unit_face
        });
        if let Some(first) = &mut first_tape {
            for (p, u) in first.iter_mut().zip(spot_first_tape(&cache.units[i])) {
                for (a, u) in p.iter_mut().zip(u) {
                    a.add_scaled(&u, MarginDual::from_value(-face / unit_face));
                }
            }
        }
        for (p, u) in tape.iter_mut().zip(cache.units[i].iter()) {
            for (a, u) in p.iter_mut().zip(u) {
                a.add_scaled(u, weight);
            }
        }
    }
    let proposed = owner.run_margin(
        &tape,
        &cache.config,
        &cache.risk,
        &cache.laws,
        &cache.slots,
        false,
    )?;
    let proposed_first = first_tape
        .as_ref()
        .map(|t| {
            owner.run_margin(
                t,
                &cache.config,
                &cache.risk,
                &cache.laws,
                &cache.slots,
                false,
            )
        })
        .transpose()?;
    let baseline = &cache.baseline;
    let mut delta_se = [None; E];
    let mut gamma_se = [[None; E]; E];
    let mut risks = Vec::with_capacity(3);
    for side in 0..3 {
        let run = if side == 0 { baseline } else { &proposed };
        let status = stress_status(
            owner,
            &cache.config,
            run.kink || (side == 2 && baseline.kink),
        );
        let first = if side == 0 {
            cache.baseline_first.as_ref()
        } else {
            proposed_first.as_ref()
        };
        let rows: Vec<_> = run
            .paths
            .iter()
            .zip(&baseline.paths)
            .map(|(a, b)| {
                std::array::from_fn(|k| {
                    if side == 2 {
                        a[k].val - b[k].val
                    } else {
                        a[k].val
                    }
                })
            })
            .collect();
        let mut risk = ConvertibleSpotBlockRisk {
            values: first.map_or_else(
                || mean_rows(&rows),
                |f| {
                    if side == 2 {
                        f.mean()
                            .difference(cache.baseline_first.as_ref().unwrap().mean())
                    } else {
                        f.mean()
                    }
                },
            ),
            deltas: std::array::from_fn(|_| ConvertibleRiskChannel::unavailable()),
            gammas: std::array::from_fn(|_| {
                std::array::from_fn(|_| ConvertibleRiskChannel::unavailable())
            }),
        };
        for i in 0..E {
            let rows: Vec<_> = run
                .paths
                .iter()
                .zip(&baseline.paths)
                .map(|(a, b)| {
                    std::array::from_fn(|k| {
                        if side == 2 {
                            a[k].d1[i] - b[k].d1[i]
                        } else {
                            a[k].d1[i]
                        }
                    })
                })
                .collect();
            let derivative = first
                .map_or_else(
                    || mean_rows(&rows),
                    |f| {
                        if side == 2 {
                            f.derivative(0)
                                .difference(cache.baseline_first.as_ref().unwrap().derivative(0))
                        } else {
                            f.derivative(0)
                        }
                    },
                )
                .divided(cache.spots[i]);
            risk.deltas[i] = ConvertibleRiskChannel {
                derivative: Some(derivative),
                status,
            };
            if side == 2 {
                let se = if let Some(f) = first {
                    row_statistics(f.paths.len(), |p| {
                        std::array::from_fn(|k| {
                            f.paths[p][k].d[0]
                                - cache.baseline_first.as_ref().unwrap().paths[p][k].d[0]
                        })
                    })
                    .1
                } else {
                    paired_margin_se(&rows)
                };
                delta_se[i] = se.map(|r| r.map(|v| v / cache.spots[i]));
            }
            for j in i..E {
                let rows: Vec<_> = run
                    .paths
                    .iter()
                    .zip(&baseline.paths)
                    .map(|(a, b)| {
                        std::array::from_fn(|k| {
                            let v = if side == 2 {
                                if i == j {
                                    a[k].d2[i][j] - b[k].d2[i][j] - a[k].d1[i] + b[k].d1[i]
                                } else {
                                    a[k].d2[i][j] - b[k].d2[i][j]
                                }
                            } else if i == j {
                                a[k].d2[i][j] - a[k].d1[i]
                            } else {
                                a[k].d2[i][j]
                            };
                            v / cache.spots[i] / cache.spots[j]
                        })
                    })
                    .collect();
                risk.gammas[i][j] = ConvertibleRiskChannel {
                    derivative: Some(mean_rows(&rows)),
                    status,
                };
                risk.gammas[j][i] = risk.gammas[i][j].clone();
                if side == 2 {
                    gamma_se[i][j] = paired_margin_se(&rows);
                    gamma_se[j][i] = gamma_se[i][j];
                }
            }
        }
        if !risk.values.valid()
            || risk
                .deltas
                .iter()
                .chain(risk.gammas.iter().flatten())
                .any(|c| c.derivative.is_some_and(|v| !v.valid()))
        {
            return Err(AscotXvaError::Numerical(
                "spot block market-unit conversion overflow",
            ));
        }
        risks.push(risk);
    }
    if delta_se
        .iter()
        .chain(gamma_se.iter().flatten())
        .any(|s| !valid_se(*s))
    {
        return Err(AscotXvaError::Numerical(
            "spot block standard error overflow",
        ));
    }
    let mut risks = risks.into_iter();
    Ok(ConvertibleSpotBlockReport {
        netting_set_id: owner.config.csa.netting_set_id.into(),
        equity_ids: cache.equity_ids.clone(),
        initial_spots: cache.spots,
        baseline: risks.next().unwrap(),
        proposed: risks.next().unwrap(),
        incremental: risks.next().unwrap(),
        delta_standard_errors: delta_se,
        gamma_standard_errors: gamma_se,
        unwinds: unwinds.to_vec(),
        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
        work: ConvertibleMarginWork {
            ledger_sweeps: 1 + usize::from(E == 1),
            ..Default::default()
        },
    })
}

// Numerical report checks without strings/profile copies. Reductions retain the
// reference's per-path divide-then-sum order and antithetic pair SE arithmetic.
fn row_statistics(
    n: usize,
    mut row: impl FnMut(usize) -> [f64; 10],
) -> (ConvertibleMarginRiskValues, Option<[f64; 10]>) {
    let mut mean = [-0.0; 10];
    let mut moments = [PairMoments::default(); 10];
    let mut previous = [0.0; 10];
    for p in 0..n {
        let r = row(p);
        for k in 0..10 {
            mean[k] += r[k] / n as f64;
            if p % 2 == 1 {
                moments[k].push(0.5 * previous[k] + 0.5 * r[k]);
            }
        }
        previous = r;
    }
    (
        ConvertibleMarginRiskValues::from_array(mean),
        (n >= 4 && n % 2 == 0).then(|| moments.map(|m| m.mean_se().1)),
    )
}
struct CompressionSetScore {
    run: std::sync::Arc<LedgerRun<StressDual>>,
    value: ConvertibleMarginRiskValues,
    gamma: ConvertibleRiskChannel,
    error: Option<AscotXvaError>,
}
fn compression_set_score(
    cache: &PreparedConvertibleCreditStressCache<'_, '_>,
    s: usize,
    j: usize,
    run: std::sync::Arc<LedgerRun<StressDual>>,
) -> CompressionSetScore {
    let node = &cache.sets[s][j];
    let owner = &cache.universe.scenes[s].universe.sets[j];
    let np = run.paths.len();
    let gamma_row =
        |p: &[StressDual; 10]| p.map(|x| (x.d2[0][0] - x.d1[0]) / node.spot / node.spot);
    let (gamma, _) = row_statistics(np, |p| gamma_row(&run.paths[p]));
    let (incremental, se) = row_statistics(np, |p| {
        let a = gamma_row(&node.baseline.paths[p]);
        let b = gamma_row(&run.paths[p]);
        std::array::from_fn(|k| b[k] - a[k])
    });
    let value = run.mean();
    let error = (|| {
        if run.profiles.iter().flatten().any(|x| !nonnegative(*x))
            || run
                .vm
                .iter()
                .chain(&run.vm_transfer)
                .any(|x| !x.is_finite())
        {
            return Err(netting_input("invalid credit account profile"));
        }
        if node.supported[0] && (!gamma.valid() || !incremental.valid()) {
            return Err(netting_input("invalid stress gamma"));
        }
        if (node.supported[0] && !valid_se(se)) || !value.valid() || node.sources.is_empty() {
            return Err(netting_input("invalid stress set risk binding"));
        }
        for d in 0..4 {
            if node.supported[d] {
                let (v, se) = row_statistics(np, |p| run.paths[p].map(|x| x.d1[d]));
                if !v.valid() || !valid_se(se) {
                    return Err(netting_input("invalid proposed first risk"));
                }
            }
        }
        Ok(())
    })()
    .err();
    CompressionSetScore {
        gamma: ConvertibleRiskChannel {
            derivative: node.supported[0].then_some(gamma),
            status: if node.supported[0] {
                stress_status(owner, &node.config, run.kink)
            } else {
                RiskChannelStatus::Unavailable
            },
        },
        run,
        value,
        error,
    }
}
struct CompressionScores {
    sets: std::collections::BTreeMap<(usize, usize, Vec<u64>), std::sync::Arc<CompressionSetScore>>,
    paths: Vec<Vec<[[f64; 10]; 2]>>,
    baseline_error: Option<AscotXvaError>,
    profile_errors: Vec<Vec<Option<AscotXvaError>>>,
}
impl CompressionScores {
    fn new(cache: &PreparedConvertibleCreditStressCache<'_, '_>) -> Self {
        let baseline_error = cache.sets[0].iter().find_map(|s| s.report.validate().err());
        let originals: Vec<_> = cache.sets[0]
            .iter()
            .enumerate()
            .map(|(j, n)| {
                credit_profile(
                    &cache.universe.scenes[0].universe.sets[j],
                    &cache.universe.scenes[0],
                    &n.baseline,
                )
            })
            .collect();
        let profile_errors = cache
            .universe
            .scenes
            .iter()
            .enumerate()
            .map(|(s, scene)| {
                cache.sets[s]
                    .iter()
                    .enumerate()
                    .map(|(j, n)| {
                        let b = &cache.sets[0][j].report;
                        let p = credit_profile(&scene.universe.sets[j], scene, &n.baseline);
                        validate_credit_profile(
                            &p,
                            &originals[j],
                            b,
                            scene
                                .step_downs
                                .iter()
                                .find(|step| step.netting_set_id == b.xva_risk.base.netting_set_id),
                        )
                        .err()
                    })
                    .collect()
            })
            .collect();
        Self {
            sets: Default::default(),
            paths: vec![vec![[[0.0; 10]; 2]; cache.sets[0][0].tape.len()]; 8],
            baseline_error,
            profile_errors,
        }
    }
    fn evaluate(
        &mut self,
        cache: &PreparedConvertibleCreditStressCache<'_, '_>,
        bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
        usage: &[Vec<f64>],
        limits: &[ConvertibleStressLimit],
        memo: &mut StressMemo,
        work: &mut ConvertibleMarginWork,
    ) -> Result<
        (
            Vec<ConvertiblePreDealLimitResult>,
            [ConvertibleMarginRiskValues; 8],
        ),
        AscotXvaError,
    > {
        let np = self.paths[0].len();
        let mut cells = Vec::with_capacity(8);
        let mut values = [[ConvertibleMarginRiskValues::default(); 3]; 8];
        let mut errors = [None; 8];
        for (s, path) in self.paths.iter_mut().enumerate() {
            path.fill([[0.0; 10]; 2]);
            let mut sets = Vec::new();
            for (j, node) in cache.sets[s].iter().enumerate() {
                let key = (s, j, usage[j].iter().map(|x| x.to_bits()).collect());
                let score = if let Some(hit) = self.sets.get(&key) {
                    hit.clone()
                } else {
                    let run = stress_run(cache, s, j, &usage[j], Some(memo), work)?;
                    let score = std::sync::Arc::new(compression_set_score(cache, s, j, run));
                    if (self.sets.len() + 1).saturating_mul(np).saturating_mul(210) < 32_000_000 {
                        self.sets.insert(key, score.clone());
                    }
                    score
                };
                for ((out, a), b) in path
                    .iter_mut()
                    .zip(&node.baseline.paths)
                    .zip(&score.run.paths)
                {
                    for k in 0..10 {
                        out[0][k] += a[k].val;
                        out[1][k] += b[k].val;
                    }
                }
                sets.push(score);
            }
            values[s][0] = row_statistics(np, |p| path[p][0]).0;
            values[s][1] = row_statistics(np, |p| path[p][1]).0;
            let (incremental, se) = row_statistics(np, |p| {
                std::array::from_fn(|k| path[p][1][k] - path[p][0][k])
            });
            values[s][2] = incremental;
            // Cache metadata is immutable and was constructed with checked bindings.
            if values[s].iter().any(|v| !v.valid())
                || !same_values(values[s][1].difference(values[s][0]), incremental)
                || !valid_se(se)
                || !same_values(sum_values(sets.iter().map(|s| s.value)), values[s][1])
            {
                errors[s] = Some("invalid stress cell/profile dimensions or financial identities");
            }
            cells.push(sets);
        }
        let changes: [_; 3] = std::array::from_fn(|i| values[7][i].difference(values[0][i]));
        if changes.iter().any(|v| !v.valid()) {
            return Err(netting_input("invalid credit stress dimensions/totals"));
        }
        if let Some(e) = &self.baseline_error {
            return Err(e.clone());
        }
        for s in 0..8 {
            if let Some(e) = errors[s] {
                return Err(netting_input(e));
            }
            for j in 0..cells[s].len() {
                if let Some(e) = &self.profile_errors[s][j] {
                    return Err(e.clone());
                }
                if let Some(e) = &cells[s][j].error {
                    return Err(e.clone());
                }
            }
        }
        if !same_values(sum_values(bases.iter().map(|b| b.values())), values[0][0]) {
            return Err(netting_input("mask-zero baseline binding mismatch"));
        }
        let mut attributions = [[ConvertibleMarginRiskValues::default(); 3]; 3];
        for (bit, result) in attributions.iter_mut().enumerate() {
            let row = |p: usize| {
                let mut r = [[0.0; 10]; 2];
                for mask in 0..8usize {
                    if mask & (1 << bit) != 0 {
                        continue;
                    }
                    let w = if mask.count_ones() == 1 {
                        1.0 / 6.0
                    } else {
                        1.0 / 3.0
                    };
                    for (side, r) in r.iter_mut().enumerate() {
                        for (k, r) in r.iter_mut().enumerate() {
                            *r += w
                                * (self.paths[mask | (1 << bit)][p][side][k]
                                    - self.paths[mask][p][side][k]);
                        }
                    }
                }
                r
            };
            // One pass per path, no candidate Shapley report or profile allocation.
            let mut means = [[-0.0; 10]; 3];
            let mut moments = [PairMoments::default(); 10];
            let mut previous = [0.0; 10];
            for p in 0..np {
                let r = row(p);
                let d: [_; 10] = std::array::from_fn(|k| r[1][k] - r[0][k]);
                for (i, r) in [r[0], r[1], d].iter().enumerate() {
                    for k in 0..10 {
                        means[i][k] += r[k] / np as f64;
                    }
                }
                if p % 2 == 1 {
                    for k in 0..10 {
                        moments[k].push(0.5 * previous[k] + 0.5 * d[k]);
                    }
                }
                previous = d;
            }
            *result = means.map(ConvertibleMarginRiskValues::from_array);
            let se = (np >= 4 && np % 2 == 0).then(|| moments.map(|m| m.mean_se().1));
            if result.iter().any(|v| !v.valid()) || !valid_se(se) {
                return Err(netting_input("invalid Shapley channels"));
            }
            for side in 0..3 {
                let expected = sum_values((0..8usize).filter(|m| m & (1 << bit) == 0).map(|m| {
                    values[m | (1 << bit)][side]
                        .difference(values[m][side])
                        .scaled(if m.count_ones() == 1 {
                            1.0 / 6.0
                        } else {
                            1.0 / 3.0
                        })
                }));
                if !same_values(expected, result[side]) {
                    return Err(netting_input("Shapley attribution mismatch"));
                }
            }
        }
        for side in 0..3 {
            if !same_values(
                changes[side],
                sum_values(attributions.iter().map(|a| a[side])),
            ) {
                return Err(netting_input("stress efficiency identity failed"));
            }
        }
        let views: Vec<_> = cells
            .iter()
            .enumerate()
            .map(|(s, cells)| CompressionSceneView {
                scenario_id: &cache.universe.scenes[s].id,
                sets: cells
                    .iter()
                    .enumerate()
                    .map(|(j, c)| CompressionSetView {
                        value: c.value,
                        posted: &c.run.profiles[0],
                        equity: &cache.sets[s][j].equity,
                        gamma: c.gamma.clone(),
                    })
                    .collect(),
            })
            .collect();
        Ok((
            compression_limits_view(bases, usage, &views, limits)?,
            values.map(|v| v[2]),
        ))
    }
}

#[cfg(test)]
mod canonical_clock_tests {
    use super::cluster_times;

    #[test]
    fn clusters_use_native_representatives_and_keep_nontransitive_aliases() {
        let call = 219.0 / 365.0;
        let expiry = 73.0 / 365.0 + 146.0 / 365.0;
        let future = expiry + 1e-9;
        for order in [[call, expiry, future], [future, expiry, call]] {
            let (times, aliases) = cluster_times(order.to_vec(), &[call]);
            assert_eq!(times, [call, future]);
            assert_eq!(aliases[&expiry.to_bits()], aliases[&call.to_bits()]);
            assert_ne!(aliases[&future.to_bits()], aliases[&call.to_bits()]);
        }
        let a = 0.6;
        let b = a + 4.0 * f64::EPSILON;
        let c = a + 8.0 * f64::EPSILON;
        let (times, aliases) = cluster_times(vec![c, b, a], &[b]);
        assert_eq!(times, [b, c]);
        assert_eq!(aliases[&a.to_bits()], 0);
        assert_eq!(aliases[&c.to_bits()], 1);
        let (times, aliases) = cluster_times(vec![-0.0, 0.0], &[0.0]);
        assert_eq!(times[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(aliases[&(-0.0_f64).to_bits()], aliases[&0.0_f64.to_bits()]);
    }
}

mod cross_factor;
pub use cross_factor::*;

pub mod curve_quote;
#[doc(hidden)]
pub use curve_quote as curve_quote_v14;
pub use curve_quote::*;

mod quote_novation;
pub use quote_novation::*;

pub mod upfront_novation;
#[doc(hidden)]
pub use upfront_novation as upfront_novation_v14;
pub use upfront_novation::*;

struct GaussianOverlayRun {
    latent_correlation: f64,
    mean_reversion: f64,
    log_volatility: f64,
    calibration_pairs: usize,
    evaluation_pairs: usize,
    seed: u64,
}
struct HybridPathRun<'a> {
    seed: u64,
    path: usize,
    queries: &'a mut usize,
    outside: &'a mut usize,
    policy: Option<&'a [AscotBasis]>,
}
struct NettingPolicySelection<'a> {
    policy: Option<&'a [AscotBasis]>,
    frozen: Option<&'a [NettingAction]>,
}
struct MarginRunOptions<'a, T: SensitivityImScalar> {
    diagnostics: bool,
    path_offset: usize,
    cross: Option<&'a cross_factor::CrossFactorLedgerPath<T>>,
}
struct MarginQuery<'a> {
    k: usize,
    state: HybridCbConditionalState,
    node: &'a NettingUnitNode,
}
struct MarginPathRisk<'a> {
    law: &'a MarginPathLaw,
    slots: &'a [Option<usize>],
    work: &'a mut ConvertibleMarginWork,
}
