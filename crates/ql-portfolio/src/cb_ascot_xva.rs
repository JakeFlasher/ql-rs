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
#[derive(Debug, Clone, PartialEq)]
pub enum AscotStrikeConvention {
    ModeledFloorPlusFee,
    ParAccruedFunding {
        accrued_cash_by_step: Vec<f64>,
        recall_spread_bps: f64,
    },
    DirtyStrikeSchedule(Vec<f64>),
}

impl Default for AscotStrikeConvention {
    fn default() -> Self {
        Self::ModeledFloorPlusFee
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AscotCounterpartyWwrModel {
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

impl Default for AscotCounterpartyWwrModel {
    fn default() -> Self {
        Self::CoxElasticity
    }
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
struct AscotLatticeState {
    report: AscotXvaReport,
    exposure: Vec<Vec<ExposureNode>>,
    probabilities: Vec<Vec<f64>>,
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

fn branch_probability(probabilities: &[Vec<f64>], i: usize, j: usize) -> f64 {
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
    let mut exposure: Vec<Vec<ExposureNode>> = (0..=n)
        .map(|i| vec![ExposureNode::default(); i + 1])
        .collect();
    let eta = options.issuer_default_stock_jump_fraction;
    let mut probabilities: Vec<Vec<f64>> = Vec::with_capacity(n);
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
        probabilities.push(vec![p; if eta == 0.0 || dx == 0.0 { 1 } else { i + 1 }]);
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
    let (mut alive, mut joint_alive) = (vec![1.0], vec![1.0]);
    let (mut cva, mut fva, mut peak_epe): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for i in 0..=n {
        let (mut next, mut joint_next) = (vec![0.0; i + 2], vec![0.0; i + 2]);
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
        alive = next;
        joint_alive = joint_next;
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
    latent_correlation: f64,
    mean_reversion: f64,
    log_volatility: f64,
    calibration_pairs: usize,
    evaluation_pairs: usize,
    seed: u64,
) -> Result<(f64, f64, f64, f64, f64, f64), AscotXvaError> {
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
        for antithetic in 0..2 {
            let path = pair as u64;
            let sign = if antithetic == 0 { 1.0 } else { -1.0 };
            let mut y: f64 = 0.0;
            let mut issuer_survival = 1.0;
            let mut counterparty_survival = 1.0;
            let mut own_survival = 1.0;
            let mut j = 0usize;
            let mut cva = 0.0;
            let mut fva = 0.0;
            for i in 0..config.lattice_steps {
                let node = state.exposure[i][j];
                if node.terminated {
                    break;
                }
                let normal = rng.normal4(path, i as u32);
                let z_h = sign * normal[0];
                let z_ind = sign * normal[1];
                let log_ratio = market.spot.ln() - state.log_spot(i, j);
                let issuer = intensity(state.hazards[i], market.issuer_wwr_elasticity, log_ratio)?;
                let cp = shifts[i] * y.exp();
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
            outcomes[antithetic] = (cva, fva, cva + fva);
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
            *latent_correlation,
            *mean_reversion,
            *log_volatility,
            *calibration_pairs,
            *evaluation_pairs,
            *seed,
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
    seed: u64,
    path: usize,
    queries: &mut usize,
    outside: &mut usize,
    policy: Option<&[AscotBasis]>,
) -> Result<Vec<HybridAscotNode>, AscotXvaError> {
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
        let (cb_value, cb_floor) = surface.eval_values_at_horizon(
            state,
            slice.value.event_state_key(),
            HybridCbEventSide::PostEvent,
        )?;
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
            config.seed,
            path,
            &mut queries,
            &mut outside,
            None,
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
            config.seed ^ 0x9e37_79b9_7f4a_7c15,
            path,
            &mut queries,
            &mut outside,
            Some(&policy),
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
    fn finish(&mut self) {
        self.fva = self.fca - self.fba + self.im_funding_cost;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NettingXvaRiskFactor {
    LogSpot { equity_id: String },
    DomesticParallelZeroRate,
    IssuerParallelHazard { issuer_id: String },
    CounterpartyBaseHazard,
    OwnHazardRate,
    BorrowFundingSpread,
    LendFundingSpread,
    ImFundingSpread,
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
            || !netting_near(self.fva, self.fca - self.fba + self.im_funding_cost)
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
                    || !a.marginal_per_face.finite()
                    || a.euler.is_some_and(|x| !x.finite())
                    || a.removal.is_some_and(|x| !x.finite())
                {
                    return Err(netting_input("invalid risk allocation"));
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
        for s in &self.sensitivities {
            if s.derivative.is_some_and(|x| !x.finite())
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
    cp_path_tangents: Vec<Vec<f64>>,
    policy: Vec<Vec<AscotBasis>>,
    actions: Vec<Vec<Vec<NettingAction>>>,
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
                    {
                        if slice.value.event_state_key() != &key
                            || slice.floor.event_state_key() != &key
                        {
                            return Err(netting_input("surface live legal-state mismatch"));
                        }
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
        cp_path_tangents: Vec::new(),
        policy: vec![vec![AscotBasis::zeros(); marks.len()]; trades.len()],
        actions: Vec::new(),
    };
    let mut training = Vec::with_capacity(config.training_paths);
    let has_ascot = trades
        .iter()
        .any(|t| matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }));
    if has_ascot {
        for p in 0..config.training_paths {
            let outer = sampler.sample_path(config.seed ^ 0x5452_4149_4e49_4e47, p)?;
            let rows = (0..trades.len())
                .map(|i| {
                    prepared.trade_path(
                        &outer,
                        i,
                        p,
                        config.mark_mode,
                        None,
                        None,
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
            let mut targets: Vec<_> = training
                .iter()
                .map(|p| p[i].last().unwrap().intrinsic)
                .collect();
            for k in (0..marks.len() - 1).rev() {
                let mut gram = nalgebra::SMatrix::<f64, 10, 10>::zeros();
                let mut rhs = AscotBasis::zeros();
                for (p, target) in training.iter().zip(&mut targets) {
                    let node = &p[i][k];
                    if node.action != NettingAction::Live {
                        *target = node.intrinsic;
                        continue;
                    }
                    *target *= p[i][k + 1].discount / node.discount;
                    gram += node.basis * node.basis.transpose();
                    rhs += node.basis * *target;
                }
                if gram[(0, 0)] > 0.0 {
                    for d in 1..10 {
                        gram[(d, d)] += 1e-10 * gram[(0, 0)];
                    }
                    prepared.policy[i][k] = gram
                        .cholesky()
                        .ok_or(AscotXvaError::Numerical("netting recall regression failed"))?
                        .solve(&rhs);
                }
                for (p, target) in training.iter().zip(&mut targets) {
                    let node = &p[i][k];
                    let continuation = hybrid_continuation(&prepared.policy[i][k], &node.basis)?;
                    if node.action != NettingAction::Live
                        || node.intrinsic
                            > continuation + 64.0 * f64::EPSILON * node.intrinsic.max(1.0)
                    {
                        *target = node.intrinsic;
                    }
                }
            }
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
                Some(&prepared.policy[i]),
                None,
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
        trade: usize,
        k: usize,
        path: usize,
        mut state: HybridCbConditionalState,
        mode: ConvertibleNettingMarkMode,
        counts: &mut NettingQueries,
    ) -> Result<(f64, f64), AscotXvaError> {
        let t = &self.trades[trade];
        let contract = self.contexts[trade][k]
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
                ^ (self.trade_seed_indices[trade] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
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
        Ok(t.surface
            .eval_values_at_horizon(state, &key, HybridCbEventSide::PostEvent)?)
    }

    fn trade_path(
        &self,
        outer: &[ccb::hybrid_amc::HybridCbJointPoint],
        trade: usize,
        path: usize,
        mode: ConvertibleNettingMarkMode,
        policy: Option<&[AscotBasis]>,
        frozen: Option<&[NettingAction]>,
        counts: &mut NettingQueries,
    ) -> Result<Vec<NettingUnitNode>, AscotXvaError> {
        let t = &self.trades[trade];
        let c = t.prepared.contract();
        let maturity = *t.prepared.times().last().unwrap();
        let ascot = matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. });
        let issuer = self.issuer_indices[trade];
        let equity = self.equity_indices[trade];
        let mut alive = true;
        let mut paid_pv = 0.0;
        let mut nodes = Vec::with_capacity(self.mark_indices.len());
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
                }
                alive = false;
            }
            let cash = if alive {
                c.event_book
                    .events
                    .iter()
                    .filter(|e| {
                        e.date > c.valuation_date
                            && (e.date - c.valuation_date) as f64 / 365.0 == time
                    })
                    .map(|e| e.cash_amount)
                    .sum::<f64>()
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
                alive = false;
                forced = true;
            } else if alive && !ascot {
                paid_pv += point.discount * cash;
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
                        self.mark(trade, k, path, state, mode, counts)?
                    } else {
                        (conversion, 0.0)
                    }
                } else {
                    self.mark(trade, k, path, state, mode, counts)?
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
            });
            k += 1;
        }
        Ok(nodes)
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
                            Some(&self.policy[i]),
                            Some(&self.actions[p][i]),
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
    for pair in paths.chunks_exact(2) {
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
            .map(|path| path[0].value / cash.len() as f64)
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
