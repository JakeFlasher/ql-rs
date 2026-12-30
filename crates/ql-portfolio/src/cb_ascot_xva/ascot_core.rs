use super::*;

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
    /// Calls activate at or above this spot, puts at or below it.
    pub trigger_spot: Option<f64>,
}

/// Borrowed, already-resolved cashflows and exercise terms (times in years).
/// Coupon amounts and redemption are cash per bond, not prices per 100.
/// The redemption amount excludes coupons listed in `coupon_amounts`.
/// The lattice places coupons on the nearest positive grid date. Choose
/// aligned steps for exact timing. Each exercise window, including a
/// single conversion date, must contain a grid date.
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

pub(super) fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

pub(super) fn ordered_positive(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite() && *x > 0.0) && xs.windows(2).all(|w| w[1] > w[0])
}

pub(super) fn validate(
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
    let misses_grid =
        |start: f64, end: f64| ((start - 1e-12) / dt).ceil() > ((end + 1e-12) / dt).floor();
    if misses_grid(bond.conversion_start, bond.conversion_end) {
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
        if misses_grid(window.start, window.end) {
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

pub(super) fn intensity(base: f64, elasticity: f64, log_ratio: f64) -> Result<f64, AscotXvaError> {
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
pub(super) fn annuity(rate: f64, dt: f64) -> f64 {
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

pub(super) fn validate_options(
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
            for i in 0..=n {
                let strike = contractual_strike(
                    &options.strike_convention,
                    i,
                    n,
                    bond.maturity,
                    bond.face_value,
                )
                .unwrap();
                if !nonnegative(strike) {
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
            if schedule.iter().any(|x| !nonnegative(*x)) {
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

impl AscotStrikeConvention {
    pub(super) fn contractual_strike_at(
        &self,
        index: usize,
        remaining_time: f64,
        face: f64,
    ) -> Option<f64> {
        match self {
            Self::ModeledFloorPlusFee => None,
            Self::ParAccruedFunding {
                accrued_cash_by_step,
                recall_spread_bps,
            } => Some(
                face + accrued_cash_by_step[index]
                    + face * *recall_spread_bps * 1e-4 * remaining_time,
            ),
            Self::DirtyStrikeSchedule(schedule) => Some(schedule[index]),
        }
    }

    pub(super) fn validate_horizon_schedule(
        &self,
        expected_len: usize,
        recall_penalty_bps: f64,
        dirty_err: &'static str,
        accrual_err: &'static str,
    ) -> Result<(), AscotXvaError> {
        match self {
            Self::ModeledFloorPlusFee => Ok(()),
            Self::DirtyStrikeSchedule(v)
                if recall_penalty_bps == 0.0
                    && v.len() == expected_len
                    && v.iter().copied().all(nonnegative) =>
            {
                Ok(())
            }
            Self::DirtyStrikeSchedule(_) => Err(AscotXvaError::InvalidInput(dirty_err)),
            Self::ParAccruedFunding {
                accrued_cash_by_step,
                recall_spread_bps,
            } if recall_penalty_bps == 0.0
                && accrued_cash_by_step.len() == expected_len
                && accrued_cash_by_step.iter().copied().all(f64::is_finite)
                && recall_spread_bps.is_finite() =>
            {
                Ok(())
            }
            Self::ParAccruedFunding { .. } => Err(AscotXvaError::InvalidInput(accrual_err)),
        }
    }
}

pub(super) fn contractual_strike(
    convention: &AscotStrikeConvention,
    step: usize,
    n: usize,
    maturity: f64,
    face: f64,
) -> Option<f64> {
    convention.contractual_strike_at(step, maturity * (n - step) as f64 / n as f64, face)
}

pub(super) fn integrated_hazard(
    market: &AscotMarketSnapshot<'_>,
    left: f64,
    right: f64,
    dt: f64,
) -> f64 {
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
    pub(super) fn new(
        lengths: impl IntoIterator<Item = usize>,
        value: T,
    ) -> Result<Self, AscotXvaError> {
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
    pub(super) fn log_spot(&self, i: usize, j: usize) -> f64 {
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
    // Preserve the legacy calculation at ordinary widths. For narrow
    // steps both the jump adjustment and the CRR spread can round away.
    let narrow = dx > 0.0 && dx < f64::EPSILON.sqrt();
    let probability = |rate: f64, log_survival: f64| {
        let carry = (rate - market.dividend_yield) * dt;
        if narrow {
            let log_weight = if eta == 1.0 {
                log_survival
            } else {
                (eta * log_survival.exp_m1()).ln_1p()
            };
            ql_math::scaled_math::crr_probability(carry - log_weight, dx)
        } else {
            let q = log_survival.exp();
            let growth = carry.exp() / (q + (1.0 - q) * (1.0 - eta));
            (growth - (-dx).exp()) / (dx.exp() - (-dx).exp())
        }
    };
    for (i, &rate) in rates.iter().enumerate() {
        let p = if dx == 0.0 || eta != 0.0 {
            0.5
        } else {
            probability(rate, 0.0)
        };
        if !(0.0..=1.0).contains(&p) {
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
            let node_log_spot = log_spot(i, j);
            let stock = if node_log_spot == log_initial_spot {
                market.spot
            } else {
                node_log_spot.exp()
            };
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
                    log_initial_spot - node_log_spot,
                )?;
                let q = (-h * dt).exp();
                let p = if eta == 0.0 || dx == 0.0 {
                    probabilities[i][0]
                } else {
                    let p = probability(rates[i], -h * dt);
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
            let intrinsic = if narrow && i == n && conversion_available {
                // At expiry the convertible is max(cash, conversion). Form
                // each excess directly even when the stock move is sub-ulp.
                let base = bond.conversion_ratio * market.spot;
                let move_log = (2.0 * j as f64 - i as f64) * dx;
                let (strike, fee) = strike.map_or((floor, penalty), |s| (s, 0.0));
                ((base - strike + base * move_log.exp_m1()).max(floor - strike) - fee).max(0.0)
            } else {
                match strike {
                    Some(strike) => (value - strike).max(0.0),
                    None => (value - floor - penalty).max(0.0),
                }
            };
            let exercise = intrinsic > continuation + 32.0 * f64::EPSILON * value.abs().max(1.0);
            let option = if forced {
                intrinsic
            } else if narrow && !exercise && continuation > 0.0 {
                // In a tie, preserve the small option continuation instead of
                // subtracting two rounded full-size bond values.
                continuation
            } else {
                continuation.max(intrinsic)
            };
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
pub(super) struct PairMoments {
    pub(super) count: usize,
    pub(super) mean: f64,
    pub(super) m2: f64,
}

impl PairMoments {
    pub(super) fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    pub(super) fn mean_se(self) -> (f64, f64) {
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

pub(super) fn surface_strike(
    spec: &ConvertibleAscotXvaSpec<'_>,
    config: &HybridSurfaceAscotXvaConfig,
    index: usize,
    time: f64,
    floor: f64,
) -> f64 {
    config
        .strike_convention
        .contractual_strike_at(index, spec.maturity - time, spec.face_value)
        .unwrap_or(floor + spec.face_value * config.xva.recall_penalty_bps * 1e-4)
}

pub(super) fn validate_surface_ascot(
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
    config.strike_convention.validate_horizon_schedule(
        slices.len(),
        xva.recall_penalty_bps,
        "invalid horizon-indexed dirty strike schedule",
        "invalid horizon-indexed accrual/funding schedule",
    )?;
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
        let rolled = resolve_rolled_contract(contract, t)?;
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

pub(super) type AscotBasis = nalgebra::SVector<f64, 10>;

pub(super) fn hybrid_continuation(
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
