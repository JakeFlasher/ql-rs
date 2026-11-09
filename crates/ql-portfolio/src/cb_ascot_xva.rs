//! Deterministic ASCOT pricing with equity-linked Cox default intensities.
//!
//! The equity follows GBM; issuer default terminates the CB at recovery of par
//! and the ASCOT at zero. Cashflows snap to the nearest grid date; exercise
//! windows are observed on grid dates. Notice periods, rolling triggers, resets,
//! discrete dividends and settlement lags must not be flattened into these views.

use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_math::{PhiloxRng, brent_solve, norm_cdf};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AscotXvaError {
    #[error("invalid ASCOT input: {0}")]
    InvalidInput(&'static str),
    #[error("ASCOT numerical failure: {0}")]
    Numerical(&'static str),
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

#[derive(Debug, Clone, Copy)]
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

/// Cash strike convention used for contractual recall settlement.  The
/// legacy modeled floor remains the default and is intentionally unchanged.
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
    let mut probabilities = Vec::with_capacity(n);
    let mut rates = Vec::with_capacity(n);
    let mut hazards = Vec::with_capacity(n);
    for i in 0..n {
        let rate = -(discounts[i + 1] / discounts[i]).ln() / dt;
        let probability = if dx == 0.0 {
            0.5
        } else {
            (((rate - market.dividend_yield) * dt).exp() - (-dx).exp()) / (dx.exp() - (-dx).exp())
        };
        if !rate.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(AscotXvaError::Numerical(
                "CRR arbitrage; increase lattice_steps",
            ));
        }
        rates.push(rate);
        probabilities.push(probability);
        // Integrate piecewise-constant base hazard exactly across pillar boundaries.
        let (mut left, right) = (i as f64 * dt, (i + 1) as f64 * dt);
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
        hazards.push(hazard_dt / dt);
    }
    let log_spot = |i: usize, j: usize| {
        market.spot.ln()
            + if dx == 0.0 {
                -discounts[i].ln() - market.dividend_yield * i as f64 * dt
            } else {
                (2.0 * j as f64 - i as f64) * dx
            }
    };
    let mut coupons = vec![0.0; n + 1];
    for (&time, &amount) in bond.coupon_times.iter().zip(bond.coupon_amounts) {
        coupons[((time / dt).round() as usize).clamp(1, n)] += amount;
    }
    let mut values = vec![0.0; n + 1];
    let mut floors = vec![0.0; n + 1];
    let mut options = vec![0.0; n + 1];
    let mut exposure: Vec<Vec<ExposureNode>> = (0..=n)
        .map(|i| vec![ExposureNode::default(); i + 1])
        .collect();
    for i in (0..=n).rev() {
        let time = i as f64 * dt;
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
                let p = probabilities[i];
                let expected = |xs: &[f64]| (1.0 - p) * xs[j] + p * xs[j + 1];
                let h = intensity(
                    hazards[i],
                    market.issuer_wwr_elasticity,
                    market.spot.ln() - log_spot(i, j),
                )?;
                let survival = (-h * dt).exp();
                let default_cash = -(-h * dt).exp_m1() * recovery;
                let discount = discounts[i + 1] / discounts[i];
                (
                    discount * (survival * expected(&values) + default_cash) + coupons[i],
                    discount * (survival * spread_discount * expected(&floors) + default_cash)
                        + coupons[i],
                    discount * survival * expected(&options),
                )
            };
            let mut forced = i == n;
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
            value = value.max(conversion);
            let intrinsic = (value - floor - penalty).max(0.0);
            let option = if forced {
                intrinsic
            } else {
                continuation.max(intrinsic)
            };
            // Exercise only on a strict economic gain, not floating-point tie noise.
            let exercise = intrinsic > continuation + 32.0 * f64::EPSILON * value.abs().max(1.0);
            if !stock.is_finite()
                || stock <= 0.0
                || [value, floor, option].iter().any(|x| !x.is_finite())
            {
                return Err(AscotXvaError::Numerical("non-finite lattice value"));
            }
            values[j] = value;
            floors[j] = floor;
            options[j] = option;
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
            // Maturity has no continuation/default interval. The terminal
            // nodes are marked terminated during rollback, but keeping the
            // guard here makes the exposure walk robust to future payoff
            // extensions that add a terminal claim.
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
            for (offset, probability) in [(0, 1.0 - probabilities[i]), (1, probabilities[i])] {
                next[j + offset] += surviving * probability;
                joint_next[j + offset] += joint_surviving * probability;
            }
        }
        peak_epe = peak_epe.max(epe);
        alive = next;
        joint_alive = joint_next;
    }
    let cb_dirty_value = scale * values[0];
    let asset_swap_floor_value = scale * floors[0];
    let ascot_option_value = scale * options[0];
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
    Ok(AscotXvaReport {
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
    })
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

fn integrated_hazard(market: &AscotMarketSnapshot<'_>, left: f64, right: f64) -> f64 {
    let interval = right - left;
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
    hazard_dt / interval.max(1e-300)
}

#[derive(Clone)]
struct AscotLatticeState {
    report: AscotXvaReport,
    exposure: Vec<Vec<ExposureNode>>,
    probabilities: Vec<Vec<f64>>,
    hazards: Vec<f64>,
    rates: Vec<f64>,
    discounts: Vec<f64>,
    log_spots: Vec<Vec<f64>>,
    dt: f64,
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
    let spread_discount = (-config.asset_swap_spread_bps * 1e-4 * dt).exp();
    let recovery = bond.face_value * market.issuer_recovery;
    let discounts: Vec<_> = (0..=n)
        .map(|i| market.discount_curve.discount_factor(i as f64 * dt))
        .collect();
    if discounts.iter().any(|d| !d.is_finite() || *d <= 0.0)
        || !scale.is_finite()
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
        ));
    }
    let mut log_spots: Vec<Vec<f64>> = (0..=n).map(|i| vec![0.0; i + 1]).collect();
    if dx == 0.0 {
        log_spots[0][0] = market.spot.ln();
        for i in 0..n {
            let spot = log_spots[i][0].exp();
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
            for j in 0..=i + 1 {
                log_spots[i + 1][j] = next.ln();
            }
        }
    } else {
        for i in 0..=n {
            for j in 0..=i {
                log_spots[i][j] = market.spot.ln() + (2.0 * j as f64 - i as f64) * dx;
            }
        }
    }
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
    let mut probabilities: Vec<Vec<f64>> = (0..n).map(|i| vec![0.5; i + 1]).collect();
    let eta = options.issuer_default_stock_jump_fraction;
    let penalty = if matches!(
        options.strike_convention,
        AscotStrikeConvention::ModeledFloorPlusFee
    ) {
        bond.face_value * config.recall_penalty_bps * 1e-4
    } else {
        0.0
    };
    for i in (0..=n).rev() {
        let time = i as f64 * dt;
        let conversion_available =
            time + 1e-12 >= bond.conversion_start && time <= bond.conversion_end + 1e-12;
        for j in 0..=i {
            let stock = log_spots[i][j].exp();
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
                    market.spot.ln() - log_spots[i][j],
                )?;
                let q = (-h * dt).exp();
                let denominator = q + (1.0 - q) * (1.0 - eta);
                let growth = ((rates[i] - market.dividend_yield) * dt).exp() / denominator;
                let p = if dx == 0.0 {
                    0.5
                } else {
                    (growth - (-dx).exp()) / (dx.exp() - (-dx).exp())
                };
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(AscotXvaError::Numerical(
                        "CRR arbitrage under issuer default jump; increase lattice_steps",
                    ));
                }
                probabilities[i][j] = p;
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
                .map(|call| {
                    contractual_strike(
                        &options.strike_convention,
                        i,
                        n,
                        bond.maturity,
                        bond.face_value,
                    )
                    .unwrap_or(call.dirty_price)
                })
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
            value = value.max(conversion);
            let intrinsic = (value - floor - penalty).max(0.0);
            let option = if forced {
                intrinsic
            } else {
                continuation.max(intrinsic)
            };
            let exercise = intrinsic > continuation + 32.0 * f64::EPSILON * value.abs().max(1.0);
            if [stock, value, floor, option].iter().any(|x| !x.is_finite()) {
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
            let log_ratio = market.spot.ln() - log_spots[i][j];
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
                for (offset, probability) in
                    [(0, 1.0 - probabilities[i][j]), (1, probabilities[i][j])]
                {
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
        log_spots,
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
    for step in 0..n {
        let mut y_step = vec![0.0; path_count];
        for pair in 0..calibration_pairs {
            let z = rng.normal4(pair as u64, step as u32)[0];
            let variance = ou_variance(mean_reversion, dt);
            let decay = (-mean_reversion * dt).exp();
            y_step[2 * pair] = decay * y[2 * pair] + log_volatility * variance.sqrt() * z;
            y_step[2 * pair + 1] = decay * y[2 * pair + 1] - log_volatility * variance.sqrt() * z;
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
        y = y_step;
    }
    Ok(shifts)
}

fn sample_mean_se(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() <= 1 {
        return (mean, 0.0);
    }
    let variance =
        values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    (mean, (variance / values.len() as f64).sqrt())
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
    let mut cva_samples = Vec::with_capacity(evaluation_pairs);
    let mut fva_samples = Vec::with_capacity(evaluation_pairs);
    let mut combined_samples = Vec::with_capacity(evaluation_pairs);
    for pair in 0..evaluation_pairs {
        let mut outcomes = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)];
        for antithetic in 0..2 {
            let path = (2 * pair + antithetic) as u64;
            let sign = if antithetic == 0 { 1.0 } else { -1.0 };
            let mut y: f64 = 0.0;
            let mut issuer_survival = 1.0;
            let mut counterparty_survival = 1.0;
            let mut own_survival = 1.0;
            let mut j = 0usize;
            let mut cva = 0.0;
            let mut fva = 0.0;
            for i in 0..config.lattice_steps {
                let normal = rng.normal4(path, i as u32);
                let z_h = sign * normal[0];
                let z_ind = sign * normal[1];
                let node = state.exposure[i][j];
                if !node.terminated {
                    let log_ratio = market.spot.ln() - state.log_spots[i][j];
                    let issuer =
                        intensity(state.hazards[i], market.issuer_wwr_elasticity, log_ratio)?;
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
                    let p = state.probabilities[i][j];
                    let z_s = latent_correlation * z_h + independent_scale * z_ind;
                    if norm_cdf(z_s) > 1.0 - p {
                        j += 1;
                    }
                }
                let variance = ou_variance(mean_reversion, state.dt);
                y = (-mean_reversion * state.dt).exp() * y + log_volatility * variance.sqrt() * z_h;
                if j > i + 1 {
                    j = i + 1;
                }
            }
            outcomes[antithetic] = (cva, fva, cva + fva);
        }
        cva_samples.push(0.5 * (outcomes[0].0 + outcomes[1].0));
        fva_samples.push(0.5 * (outcomes[0].1 + outcomes[1].1));
        combined_samples.push(0.5 * (outcomes[0].2 + outcomes[1].2));
    }
    let (cva, cva_se) = sample_mean_se(&cva_samples);
    let (fva, fva_se) = sample_mean_se(&fva_samples);
    let (combined, combined_se) = sample_mean_se(&combined_samples);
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
    if options == &AscotXvaOptions::default() {
        return Ok(AscotXvaEstimate {
            report: evaluate_convertible_ascot_xva(bond, market, config)?,
            cva_standard_error: None,
            fva_standard_error: None,
            combined_cost_standard_error: None,
        });
    }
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
        cva_se = Some(cva_err);
        fva_se = Some(fva_err);
        combined_se = Some(combined_err);
    }
    Ok(AscotXvaEstimate {
        report: state.report,
        cva_standard_error: cva_se,
        fva_standard_error: fva_se,
        combined_cost_standard_error: combined_se,
    })
}
