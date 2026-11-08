use ql_ad::Real;
use ql_math::brent_solve;
use ql_vol::{bachelier_price, black76_price};
use serde::{Deserialize, Serialize};

/// Option-implied carry and forward quantities recovered from put/call parity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImpliedCarryParityReport<T: Real> {
    pub prepaid_forward: T,
    pub implied_forward: T,
    pub implied_carry_drain: T,
    pub implied_borrow_rate: T,
}

/// American put/call-carry inequality diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AmericanPutCallBoundsReport {
    pub spread: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub lower_violation: f64,
    pub upper_violation: f64,
    pub within_bounds: bool,
}

/// One-expiry implied-volatility smile slice for static arbitrage checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmileArbitrageSliceSpec {
    pub spot: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub expiry: f64,
    pub strikes: Vec<f64>,
    pub implied_vols: Vec<f64>,
}

/// Convex/monotone call-price repair report for an implied-volatility slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmileArbitrageRepairReport {
    pub input_call_prices: Vec<f64>,
    pub repaired_call_prices: Vec<f64>,
    pub repaired_implied_vols: Vec<f64>,
    pub discrete_risk_neutral_probabilities: Vec<f64>,
    pub vertical_spread_violations: usize,
    pub butterfly_convexity_violations: usize,
    pub max_call_price_adjustment: f64,
    pub max_vol_adjustment: f64,
    pub is_input_arbitrage_free: bool,
}

/// Audit a smile slice against vertical-spread and butterfly constraints, then
/// project it onto the static no-arbitrage call-price region.
pub fn audit_and_repair_smile_arbitrage(
    spec: &SmileArbitrageSliceSpec,
) -> Result<SmileArbitrageRepairReport, String> {
    if !spec.spot.is_finite()
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
        || !spec.expiry.is_finite()
        || spec.spot <= 0.0
        || spec.expiry <= 0.0
        || spec.strikes.len() < 3
        || spec.strikes.len() != spec.implied_vols.len()
        || spec
            .strikes
            .iter()
            .zip(spec.strikes.iter().skip(1))
            .any(|(left, right)| !left.is_finite() || !right.is_finite() || *right <= *left)
        || spec.strikes.iter().any(|strike| *strike <= 0.0)
        || spec
            .implied_vols
            .iter()
            .any(|vol| !vol.is_finite() || *vol <= 0.0)
    {
        return Err("smile slice inputs must be finite, positive, and strictly ordered".into());
    }
    let input_call_prices = spec
        .strikes
        .iter()
        .zip(spec.implied_vols.iter())
        .map(|(strike, vol)| {
            ql_vol::black_scholes_price(
                spec.spot,
                *strike,
                *vol,
                spec.expiry,
                spec.risk_free_rate,
                spec.dividend_yield,
                true,
            )
        })
        .collect::<Vec<_>>();
    if input_call_prices.iter().any(|price| !price.is_finite()) {
        return Err("Black--Scholes call prices are non-finite".into());
    }
    let df_r = (-spec.risk_free_rate * spec.expiry).exp();
    let df_q = (-spec.dividend_yield * spec.expiry).exp();
    let upper = spec.spot * df_q;
    let lower = spec
        .strikes
        .iter()
        .map(|strike| (upper - strike * df_r).max(0.0))
        .collect::<Vec<_>>();

    let slopes = |prices: &[f64]| {
        prices
            .windows(2)
            .zip(spec.strikes.windows(2))
            .map(|(prices, strikes)| (prices[1] - prices[0]) / (strikes[1] - strikes[0]))
            .collect::<Vec<_>>()
    };
    let input_slopes = slopes(&input_call_prices);
    let vertical_spread_violations = input_slopes
        .iter()
        .filter(|slope| **slope < -df_r - 1e-10 || **slope > 1e-10)
        .count();
    let butterfly_convexity_violations = input_slopes
        .windows(2)
        .filter(|window| window[1] - window[0] < -1e-10)
        .count();
    let is_input_arbitrage_free =
        vertical_spread_violations == 0 && butterfly_convexity_violations == 0;

    let mut repaired = input_call_prices
        .iter()
        .enumerate()
        .map(|(index, price)| price.clamp(lower[index], upper))
        .collect::<Vec<_>>();
    for _ in 0..400 {
        let before = repaired.clone();
        // Project each adjacent slope onto [-df_r, 0], preserving the local
        // average price.  The following convexity pass resolves any coupling
        // introduced by a neighbouring projection.
        for index in 0..repaired.len() - 1 {
            let width = spec.strikes[index + 1] - spec.strikes[index];
            let slope = (repaired[index + 1] - repaired[index]) / width;
            if slope > 0.0 || slope < -df_r {
                let target_slope = slope.clamp(-df_r, 0.0);
                let midpoint = 0.5 * (repaired[index] + repaired[index + 1]);
                let half_difference = 0.5 * target_slope * width;
                repaired[index] = midpoint - half_difference;
                repaired[index + 1] = midpoint + half_difference;
            }
        }
        // A call-price butterfly is convex iff successive secant slopes are
        // non-decreasing.  At a violation, put the centre quote on the
        // supporting secant through its neighbours.
        for index in 1..repaired.len() - 1 {
            let left_width = spec.strikes[index] - spec.strikes[index - 1];
            let right_width = spec.strikes[index + 1] - spec.strikes[index];
            let left_slope = (repaired[index] - repaired[index - 1]) / left_width;
            let right_slope = (repaired[index + 1] - repaired[index]) / right_width;
            if left_slope - right_slope > 1e-13 {
                repaired[index] = (right_width * repaired[index - 1]
                    + left_width * repaired[index + 1])
                    / (left_width + right_width);
            }
        }
        for index in 0..repaired.len() {
            repaired[index] = repaired[index].clamp(lower[index], upper);
        }
        let max_change = repaired
            .iter()
            .zip(before.iter())
            .map(|(current, previous)| (current - previous).abs())
            .fold(0.0_f64, f64::max);
        if max_change < 1e-13 {
            break;
        }
    }

    // A final slope/convexity sweep makes the reported repair satisfy the
    // exact (rather than tolerance-offset) inequalities used by callers.
    for _ in 0..64 {
        for index in 0..repaired.len() - 1 {
            let width = spec.strikes[index + 1] - spec.strikes[index];
            let target = ((repaired[index + 1] - repaired[index]) / width).clamp(-df_r, 0.0);
            let midpoint = 0.5 * (repaired[index] + repaired[index + 1]);
            repaired[index] = midpoint - 0.5 * target * width;
            repaired[index + 1] = midpoint + 0.5 * target * width;
        }
        for index in 1..repaired.len() - 1 {
            let left_width = spec.strikes[index] - spec.strikes[index - 1];
            let right_width = spec.strikes[index + 1] - spec.strikes[index];
            let left_slope = (repaired[index] - repaired[index - 1]) / left_width;
            let right_slope = (repaired[index + 1] - repaired[index]) / right_width;
            if left_slope > right_slope {
                repaired[index] = (right_width * repaired[index - 1]
                    + left_width * repaired[index + 1])
                    / (left_width + right_width);
            }
        }
        for index in 0..repaired.len() {
            repaired[index] = repaired[index].clamp(lower[index], upper);
        }
    }

    if is_input_arbitrage_free {
        // Black--Scholes prices already satisfy the intrinsic bounds; retain
        // the exact input slice so a clean audit reports zero adjustment.
        repaired.clone_from(&input_call_prices);
    }
    let repaired_slopes = slopes(&repaired);
    let discrete_risk_neutral_probabilities = repaired_slopes
        .windows(2)
        .enumerate()
        .map(|(index, window)| {
            (spec.risk_free_rate * spec.expiry).exp()
                * (window[1] - window[0])
                * (spec.strikes[index + 2] - spec.strikes[index])
                / 2.0
        })
        .map(|probability| probability.max(0.0))
        .collect::<Vec<_>>();
    let mut repaired_implied_vols = Vec::with_capacity(repaired.len());
    for (index, price) in repaired.iter().copied().enumerate() {
        if is_input_arbitrage_free {
            repaired_implied_vols.push(spec.implied_vols[index]);
            continue;
        }
        if price <= lower[index] + 1e-12 || price >= upper - 1e-12 {
            repaired_implied_vols.push(spec.implied_vols[index]);
            continue;
        }
        let root = brent_solve(
            |vol| {
                ql_vol::black_scholes_price(
                    spec.spot,
                    spec.strikes[index],
                    vol,
                    spec.expiry,
                    spec.risk_free_rate,
                    spec.dividend_yield,
                    true,
                ) - price
            },
            1e-4,
            5.0,
            1e-12,
            200,
        )
        .unwrap_or(spec.implied_vols[index]);
        repaired_implied_vols.push(root);
    }
    let max_call_price_adjustment = input_call_prices
        .iter()
        .zip(repaired.iter())
        .map(|(input, output)| (output - input).abs())
        .fold(0.0_f64, f64::max);
    let max_vol_adjustment = spec
        .implied_vols
        .iter()
        .zip(repaired_implied_vols.iter())
        .map(|(input, output)| (output - input).abs())
        .fold(0.0_f64, f64::max);
    Ok(SmileArbitrageRepairReport {
        input_call_prices,
        repaired_call_prices: repaired,
        repaired_implied_vols,
        discrete_risk_neutral_probabilities,
        vertical_spread_violations,
        butterfly_convexity_violations,
        max_call_price_adjustment,
        max_vol_adjustment,
        is_input_arbitrage_free,
    })
}

/// Extract an implied forward and carry drain from European put/call prices.
pub fn extract_implied_forward_and_carry<T: Real>(
    spot: T,
    strike: T,
    expiry: f64,
    risk_free_rate: T,
    known_dividend_yield: T,
    call_price: T,
    put_price: T,
) -> ImpliedCarryParityReport<T> {
    let t = expiry.max(1e-12);
    let prepaid_forward = call_price - put_price + strike * (-risk_free_rate * t).exp();
    let implied_forward = prepaid_forward * (risk_free_rate * t).exp();
    let floor = T::from_f64(1e-12);
    let implied_carry_drain = -(prepaid_forward.max_val(floor) / spot.max_val(floor)).ln() / t;
    let implied_borrow_rate = implied_carry_drain - known_dividend_yield;
    ImpliedCarryParityReport {
        prepaid_forward,
        implied_forward,
        implied_carry_drain,
        implied_borrow_rate,
    }
}

/// Check the American put/call/carry arbitrage bounds with a configurable
/// numerical tolerance.
#[allow(clippy::too_many_arguments)]
pub fn check_american_put_call_bounds(
    spot: f64,
    strike: f64,
    expiry: f64,
    risk_free_rate: f64,
    carry_drain: f64,
    american_call_price: f64,
    american_put_price: f64,
    tolerance: f64,
) -> AmericanPutCallBoundsReport {
    let t = expiry.max(0.0);
    let tol = tolerance.max(0.0);
    let spread = american_call_price - american_put_price;
    let lower_bound = spot * (-carry_drain * t).exp() - strike;
    let upper_bound = spot - strike * (-risk_free_rate * t).exp();
    let lower_violation = (lower_bound - spread).max(0.0);
    let upper_violation = (spread - upper_bound).max(0.0);
    let within_bounds = lower_violation <= tol && upper_violation <= tol;
    AmericanPutCallBoundsReport {
        spread,
        lower_bound,
        upper_bound,
        lower_violation,
        upper_violation,
        within_bounds,
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptionType {
    Call,
    Put,
}
impl OptionType {
    pub fn is_call(self) -> bool {
        matches!(self, Self::Call)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EuropeanOption {
    pub forward: f64,
    pub strike: f64,
    pub expiry: f64,
    pub volatility: f64,
    pub discount: f64,
    pub option_type: OptionType,
}
impl EuropeanOption {
    pub fn new(
        forward: f64,
        strike: f64,
        expiry: f64,
        volatility: f64,
        discount: f64,
        option_type: OptionType,
    ) -> Self {
        Self {
            forward,
            strike,
            expiry,
            volatility,
            discount,
            option_type,
        }
    }

    pub fn price<T: Real>(&self) -> T {
        black76_price(
            T::from_f64(self.forward),
            T::from_f64(self.strike),
            T::from_f64(self.volatility),
            T::from_f64(self.expiry),
            T::from_f64(self.discount),
            self.option_type.is_call(),
        )
    }
    pub fn black76_price<T: Real>(&self) -> T {
        self.price()
    }
    pub fn bachelier_price<T: Real>(&self) -> T {
        bachelier_price(
            T::from_f64(self.forward),
            T::from_f64(self.strike),
            T::from_f64(self.volatility),
            T::from_f64(self.expiry),
            T::from_f64(self.discount),
            self.option_type.is_call(),
        )
    }

    pub fn greeks<T: Real>(&self) -> (T, T, T, T, T, T, T, T) {
        ql_vol::black76_greeks(
            T::from_f64(self.forward),
            T::from_f64(self.strike),
            T::from_f64(self.volatility),
            T::from_f64(self.expiry),
            T::from_f64(self.discount),
            self.option_type.is_call(),
        )
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BarrierType {
    UpAndOut,
    UpAndIn,
    DownAndOut,
    DownAndIn,
}
// Historical ql-exotics names are retained as associated aliases while the
// workspace uses this single canonical barrier type.
impl BarrierType {
    #[allow(non_upper_case_globals)]
    pub const UpOut: Self = Self::UpAndOut;
    #[allow(non_upper_case_globals)]
    pub const UpIn: Self = Self::UpAndIn;
    #[allow(non_upper_case_globals)]
    pub const DownOut: Self = Self::DownAndOut;
    #[allow(non_upper_case_globals)]
    pub const DownIn: Self = Self::DownAndIn;
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BarrierOption {
    pub underlying: f64,
    pub strike: f64,
    pub barrier: f64,
    pub expiry: f64,
    pub volatility: f64,
    pub rate: f64,
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub rebate: f64,
}
impl BarrierOption {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        underlying: f64,
        strike: f64,
        barrier: f64,
        expiry: f64,
        volatility: f64,
        rate: f64,
        option_type: OptionType,
        barrier_type: BarrierType,
    ) -> Self {
        Self {
            underlying,
            strike,
            barrier,
            expiry,
            volatility,
            rate,
            option_type,
            barrier_type,
            rebate: 0.0,
        }
    }

    pub fn price<T: Real>(&self) -> T {
        crate::pde1d::Fd1dBlackScholesEngine::default().price_barrier_option(self)
    }

    pub fn price_with_dividend<T: Real>(&self, dividend_yield: f64) -> T {
        crate::pde1d::Fd1dBlackScholesEngine::default()
            .price_barrier_option_with_dividend(self, T::from_f64(dividend_yield))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AmericanOption {
    pub spot: f64,
    pub strike: f64,
    pub expiry: f64,
    pub volatility: f64,
    pub rate: f64,
    pub option_type: OptionType,
}
impl AmericanOption {
    pub fn price<T: Real>(&self) -> T {
        crate::pde1d::Fd1dBlackScholesEngine::default().price_american(self)
    }

    pub fn price_with_dividend<T: Real>(&self, dividend_yield: f64) -> T {
        crate::pde1d::Fd1dBlackScholesEngine::default()
            .price_american_with_dividend(self, T::from_f64(dividend_yield))
    }
    pub fn new(
        spot: f64,
        strike: f64,
        expiry: f64,
        volatility: f64,
        rate: f64,
        option_type: OptionType,
    ) -> Self {
        Self {
            spot,
            strike,
            expiry,
            volatility,
            rate,
            option_type,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BermudanOption {
    pub spot: f64,
    pub strike: f64,
    pub expiry: f64,
    pub volatility: f64,
    pub rate: f64,
    pub dividend_yield: f64,
    pub exercise_times: Vec<f64>,
    pub option_type: OptionType,
}

impl BermudanOption {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spot: f64,
        strike: f64,
        expiry: f64,
        volatility: f64,
        rate: f64,
        dividend_yield: f64,
        exercise_times: impl AsRef<[f64]>,
        option_type: OptionType,
    ) -> Self {
        Self {
            spot,
            strike,
            expiry,
            volatility,
            rate,
            dividend_yield,
            exercise_times: exercise_times.as_ref().to_vec(),
            option_type,
        }
    }

    pub fn price<T: Real>(&self) -> T {
        crate::pde1d::Fd1dBlackScholesEngine::default().price_bermudan(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriggerDirection {
    AtOrAbove,
    AtOrBelow,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RollingWindowTrigger {
    pub window_days: usize,
    pub required_days: usize,
    pub threshold_ratio: f64,
    pub direction: TriggerDirection,
}

impl RollingWindowTrigger {
    pub fn new(
        window_days: usize,
        required_days: usize,
        threshold_ratio: f64,
        direction: TriggerDirection,
    ) -> Self {
        Self {
            window_days,
            required_days,
            threshold_ratio,
            direction,
        }
    }

    pub fn trigger_level<T: Real>(&self, reference_price: T) -> T {
        reference_price * self.threshold_ratio
    }

    pub fn qualifies(&self, spot: f64, reference_price: f64) -> bool {
        let level = reference_price * self.threshold_ratio;
        match self.direction {
            TriggerDirection::AtOrAbove => spot >= level - 1e-12,
            TriggerDirection::AtOrBelow => spot <= level + 1e-12,
        }
    }

    pub fn effective_continuous_barrier<T: Real>(
        &self,
        reference_price: T,
        vol: T,
        daily_dt: f64,
    ) -> T {
        let m_eff = self.required_days.saturating_sub(1) as f64;
        let shift = vol * (0.5826 * (daily_dt.max(0.0) * m_eff).sqrt());
        match self.direction {
            TriggerDirection::AtOrAbove => self.trigger_level(reference_price) * shift.exp(),
            TriggerDirection::AtOrBelow => self.trigger_level(reference_price) * (-shift).exp(),
        }
    }

    pub fn step_qualifying_probability<T: Real>(
        &self,
        spot: T,
        reference_price: T,
        vol: T,
        rate: T,
        div_yield: T,
        horizon_dt: f64,
    ) -> T {
        let dt = horizon_dt.max(0.0);
        let barrier = self
            .trigger_level(reference_price)
            .max_val(T::from_f64(1e-14));
        if dt <= 1e-12 {
            let diff = match self.direction {
                TriggerDirection::AtOrAbove => spot - barrier,
                TriggerDirection::AtOrBelow => barrier - spot,
            };
            return diff.smooth_heaviside(T::zero(), 1e-8);
        }
        if vol.val().abs() <= 1e-12 {
            let terminal = spot * ((rate - div_yield) * dt).exp();
            return if self.qualifies(
                terminal.val(),
                barrier.val() / self.threshold_ratio.max(1e-14),
            ) {
                T::one()
            } else {
                T::zero()
            };
        }
        let d2 = ((spot / barrier).ln() + (rate - div_yield - T::from_f64(0.5) * vol * vol) * dt)
            / (vol * dt.sqrt());
        match self.direction {
            TriggerDirection::AtOrAbove => d2.norm_cdf(),
            TriggerDirection::AtOrBelow => (-d2).norm_cdf(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn markov_active_probability(
        &self,
        spot: f64,
        reference_price: f64,
        vol: f64,
        rate: f64,
        div_yield: f64,
        daily_dt: f64,
        steps: usize,
        initial_mask: u32,
    ) -> f64 {
        let w = self.window_days.clamp(1, 12);
        let states = 1usize << w;
        let required = self.required_days;
        let p = self
            .step_qualifying_probability(spot, reference_price, vol, rate, div_yield, daily_dt)
            .val()
            .clamp(0.0, 1.0);
        let mut dist = vec![0.0; states];
        dist[(initial_mask as usize) & (states - 1)] = 1.0;
        for _ in 0..steps {
            let mut next = vec![0.0; states];
            for (mask, mass) in dist.iter().copied().enumerate() {
                if mass == 0.0 {
                    continue;
                }
                if mask.count_ones() as usize >= required {
                    next[mask] += mass;
                    continue;
                }
                let shifted = (mask << 1) & (states - 1);
                next[shifted | 1] += mass * p;
                next[shifted] += mass * (1.0 - p);
            }
            dist = next;
        }
        let active = dist
            .iter()
            .enumerate()
            .filter(|(mask, _)| mask.count_ones() as usize >= required)
            .map(|(_, mass)| *mass)
            .sum::<f64>();
        active.clamp(0.0, 1.0)
    }
}
