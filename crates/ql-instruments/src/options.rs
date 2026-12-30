use ql_ad::Real;
use ql_vol::{bachelier_price, black_scholes_price, black76_price, implied_black_vol};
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
    /// Undiscounted slope jumps at interior quoted strikes. Tail masses are excluded.
    pub discrete_risk_neutral_probabilities: Vec<f64>,
    pub vertical_spread_violations: usize,
    pub butterfly_convexity_violations: usize,
    pub max_call_price_adjustment: f64,
    pub max_vol_adjustment: f64,
    pub is_input_arbitrage_free: bool,
}

// A lower convex hull of prefix minima is the largest convex nonincreasing
// minorant. Including C(0) fixes the forward and bounds the first slope.
fn convex_call_minorant(strikes: &[f64], prices: &[f64], prepaid: f64, df: f64) -> Vec<f64> {
    let mut hull = Vec::with_capacity(strikes.len() + 1);
    hull.push((0., prepaid));
    for (&k, &p) in strikes.iter().zip(prices) {
        let price = p
            .max((prepaid - k * df).max(0.))
            .min(hull.last().unwrap().1);
        while hull.len() >= 2 {
            let (x0, y0) = hull[hull.len() - 2];
            let (x1, y1) = hull[hull.len() - 1];
            if (y1 - y0) / (x1 - x0) <= (price - y1) / (k - x1) {
                break;
            }
            hull.pop();
        }
        hull.push((k, price));
    }
    let mut right = 1;
    strikes
        .iter()
        .map(|&k| {
            while hull[right].0 < k {
                right += 1;
            }
            let (a, pa) = hull[right - 1];
            let (b, pb) = hull[right];
            (pa - pb).mul_add((b - k) / (b - a), pb)
        })
        .collect()
}

/// Audit vertical spreads and butterflies, including the zero-strike call.
/// Preserve clean slices. Repair violations by lowering prices to the greatest
/// convex nonincreasing minorant over this strike grid.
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
    let call = |strike, vol| {
        black_scholes_price(
            spec.spot,
            strike,
            vol,
            spec.expiry,
            spec.risk_free_rate,
            spec.dividend_yield,
            true,
        )
    };
    let input_call_prices: Vec<_> = spec
        .strikes
        .iter()
        .zip(&spec.implied_vols)
        .map(|(&k, &v)| call(k, v))
        .collect();
    let df = (-spec.risk_free_rate * spec.expiry).exp();
    let prepaid = spec.spot * (-spec.dividend_yield * spec.expiry).exp();
    if !df.is_finite()
        || df <= 0.
        || !prepaid.is_finite()
        || prepaid <= 0.
        || input_call_prices.iter().any(|p| !p.is_finite())
    {
        return Err("unrepresentable smile discount factor or call price".into());
    }
    let audit = |prices: &[f64]| -> Result<_, String> {
        let (mut prev_k, mut prev_p) = (0., prepaid);
        let mut slopes = Vec::with_capacity(prices.len());
        for (&k, &p) in spec.strikes.iter().zip(prices) {
            let slope = (p - prev_p) / (k - prev_k) / df;
            if !slope.is_finite() {
                return Err("unrepresentable call spread".into());
            }
            slopes.push(slope);
            (prev_k, prev_p) = (k, p);
        }
        let vertical = slopes
            .iter()
            .filter(|&&s| !(-1. - 1e-10..=1e-10).contains(&s))
            .count();
        let butterfly = slopes
            .windows(2)
            .filter(|pair| pair[0] - pair[1] > 1e-10)
            .count();
        Ok((slopes, vertical, butterfly))
    };
    let (mut slopes, vertical_spread_violations, butterfly_convexity_violations) =
        audit(&input_call_prices)?;
    let is_input_arbitrage_free =
        vertical_spread_violations == 0 && butterfly_convexity_violations == 0;
    let repaired = if is_input_arbitrage_free {
        input_call_prices.clone()
    } else {
        let prices = convex_call_minorant(&spec.strikes, &input_call_prices, prepaid, df);
        let (repaired_slopes, vertical, butterfly) = audit(&prices)?;
        if vertical != 0 || butterfly != 0 {
            return Err("smile repair could not represent a convex slice".into());
        }
        slopes = repaired_slopes;
        prices
    };
    // Drop the synthetic first interval. Correct roundoff in the cumulative
    // slopes before differencing so tiny negative jumps cannot add extra mass.
    let mut previous = slopes[1].clamp(-1., 0.);
    let discrete_risk_neutral_probabilities = slopes[2..]
        .iter()
        .map(|&s| {
            let next = s.clamp(previous, 0.);
            let mass = next - previous;
            previous = next;
            mass
        })
        .collect();
    let mut repaired_implied_vols = spec.implied_vols.clone();
    for (i, &price) in repaired.iter().enumerate() {
        if price == input_call_prices[i] {
            continue;
        }
        // Invert the prepaid legs to avoid discounting the price a second time.
        let k = spec.strikes[i];
        let strike_pv = k * df;
        let vol = if price <= (prepaid - strike_pv).max(0.) {
            0.
        } else {
            implied_black_vol(prepaid, strike_pv, spec.expiry, price, true)
                .map_err(|e| format!("cannot invert repaired call at strike {k}: {e}"))?
        };
        let check = call(k, vol);
        if !check.is_finite() || (check - price).abs() > 1e-12 * prepaid {
            return Err(format!("repaired volatility fails to reprice strike {k}"));
        }
        repaired_implied_vols[i] = vol;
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

// The discount change can retain sub-ulp carry. Form both the prepaid
// amount and its gap to spot before rounding either side of parity.
pub(crate) fn parity_prepaid<T: Real>(
    spot: T,
    strike: T,
    call: T,
    put: T,
    df: T,
    discount_change: T,
) -> (T, T) {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let (base, delta) = if (df.val() - 1.).abs() < 1e-8 {
        (strike, discount_change)
    } else {
        (T::zero(), df)
    };
    let gap = |subtract| {
        T::sum_products(&[
            (one, [base, T::one()]),
            (one, [strike, delta]),
            (one, [call, T::one()]),
            (-one, [put, T::one()]),
            (-one, [subtract, T::one()]),
        ])
    };
    let prepaid = gap(T::zero());
    let drain = if spot.val() <= 0. || prepaid.val() <= 0. {
        // Retain the unchecked extraction fallback for invalid quotes.
        let floor = T::from_f64(1e-12);
        -(prepaid.max_val(floor) / spot.max_val(floor)).ln()
    } else if (prepaid.val() - spot.val()).abs() <= 0.5 * spot.val() {
        -(gap(spot) / spot).ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(spot, prepaid)
    };
    (prepaid, drain)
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
    let t = if expiry > 0. { expiry } else { 1e-12 };
    let log_df = -risk_free_rate * t;
    let (prepaid_forward, drain) = parity_prepaid(
        spot,
        strike,
        call_price,
        put_price,
        log_df.exp(),
        log_df.exp_m1(),
    );
    let implied_forward = prepaid_forward * (-log_df).exp();
    let implied_carry_drain = drain / t;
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
    // Bound each discounted asset and cash term at either endpoint
    // of the exercise interval, including negative rates and yields.
    let stock = spot * (-carry_drain * t).exp();
    let cash = strike * (-risk_free_rate * t).exp();
    let lower_bound = spot.min(stock) - strike.max(cash);
    let upper_bound = spot.max(stock) - strike.min(cash);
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

fn recent_hits(mask: u32, width: usize) -> usize {
    let history = if width >= 32 {
        mask
    } else {
        mask & ((1u32 << width) - 1)
    };
    history.count_ones() as usize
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
            TriggerDirection::AtOrAbove => spot >= level,
            TriggerDirection::AtOrBelow => spot <= level,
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
        let barrier = self.trigger_level(reference_price);
        let dt = horizon_dt.max(0.);
        if dt == 0. || spot.val() <= 0. || barrier.val() <= 0. {
            return T::from_f64(f64::from(self.qualifies(spot.val(), reference_price.val())));
        }
        let width = vol.abs() * dt.sqrt();
        let log_forward =
            ql_math::scaled_math::forward_log_ratio(spot, barrier, (rate - div_yield) * dt);
        if width.val() == 0. {
            let hit = match self.direction {
                TriggerDirection::AtOrAbove => log_forward.val() >= 0.,
                TriggerDirection::AtOrBelow => log_forward.val() <= 0.,
            };
            return T::from_f64(f64::from(hit));
        }
        let d2 = log_forward / width - width * 0.5;
        match self.direction {
            TriggerDirection::AtOrAbove => d2.norm_cdf(),
            TriggerDirection::AtOrBelow => (-d2).norm_cdf(),
        }
    }

    /// Probability of at least one qualifying window under independent
    /// observations with constant step probability. Bit zero denotes the
    /// newest historical observation. After the exact reductions, returns
    /// NaN if the integer scan needs more than 2²⁰ band coefficients or
    /// an estimated 2²⁸ coefficient operations. Pair and run recurrences
    /// admit up to 2²⁰ window days and 2²⁴ simulated days after reductions.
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
        let w = self.window_days.max(1);
        let required = self.required_days;
        let history = recent_hits(initial_mask, w);
        if history >= required {
            return 1.;
        }
        // A qualifying observation every day maximizes the rolling count.
        if required > w
            || (steps < required && recent_hits(initial_mask, w - steps) < required - steps)
        {
            return 0.;
        }
        let p = self
            .step_qualifying_probability(spot, reference_price, vol, rate, div_yield, daily_dt)
            .clamp(0.0, 1.0);
        if p == 0. || p == 1. || p.is_nan() {
            return p;
        }
        if required == 1 {
            return -((-p).ln_1p() * (steps as f64)).exp_m1();
        }
        if w > 12 || steps > (1 << 28) >> w {
            let tail = |n: usize, k: usize| {
                ql_math::try_incomplete_beta_tails_f64(k as f64, (n - k + 1) as f64, p)
                    .map_or(f64::NAN, |tails| tails.0)
            };
            if required < w && steps <= w && recent_hits(initial_mask, w - steps) == history {
                // No existing success leaves the window before the horizon.
                return tail(steps, required - history);
            }
            // Disjoint blocks bound survival from above. Two-window blocks
            // include overlapping observations within each block.
            let blocks = steps / w;
            let certain = |hit: f64, count: usize| (-hit).ln_1p() * (count as f64) < -40.;
            if required == w {
                if blocks > 0 && certain(p.powf(w as f64), blocks) {
                    return 1.;
                }
                return run_scan(w, steps, initial_mask, p);
            }
            if blocks > 0 && certain(tail(w, required), blocks) {
                return 1.;
            }
            if required == 2 {
                return pair_scan(w, steps, initial_mask, p);
            }
            if blocks >= 8 && certain(scan_probability(w, required, 2 * w, 0, p), blocks / 2) {
                return 1.;
            }
            return scan_probability(w, required, steps, initial_mask, p);
        }
        let states = 1usize << w;
        let mut dist = vec![0.0; states];
        dist[(initial_mask as usize) & (states - 1)] = 1.0;
        let mut next = vec![0.0; states];
        for _ in 0..steps {
            next.fill(0.);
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
            std::mem::swap(&mut dist, &mut next);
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

// If k=w, the first possible run continues the trailing initial successes.
// Any later first run ends with a miss followed by w successes, independently
// of the safe prefix ending w+1 observations earlier.
fn run_scan(w: usize, n: usize, initial: u32, p: f64) -> f64 {
    let first = w - initial.trailing_ones() as usize;
    if n < first {
        return 0.;
    }
    let mut hit = p.powf(first as f64);
    if n <= w {
        return hit;
    }
    let run = (1. - p) * p.powf(w as f64);
    if n - w <= first {
        return (hit + (n - w) as f64 * run).min(1.);
    }
    if n > 1 << 24 || w > 1 << 20 {
        return f64::NAN;
    }
    let mut prior = vec![0.; w + 1];
    prior[first..].fill(hit);
    for t in w + 1..=n {
        let j = t % (w + 1);
        hit += run * (1. - prior[j]);
        prior[j] = hit;
    }
    hit.clamp(0., 1.)
}

// With k=2, all successes trigger until any initial hit has rolled off.
// Then a success at t triggers if the prefix is safe but its last w−1
// observations are not all misses.
fn pair_scan(w: usize, n: usize, initial: u32, p: f64) -> f64 {
    let delay = if recent_hits(initial, w) == 0 {
        0
    } else {
        (w - 1 - initial.trailing_zeros() as usize).min(n)
    };
    let n = n - delay;
    let any = |t: usize| -((-p).ln_1p() * (t as f64)).exp_m1();
    let early = any(delay);
    if n < 2 || early == 1. {
        return early;
    }
    let hit = if n <= w {
        ql_math::try_incomplete_beta_tails_f64(2., (n - 1) as f64, p)
            .map_or(f64::NAN, |tails| tails.0)
    } else {
        if n > 1 << 24 || w > 1 << 20 {
            return f64::NAN;
        }
        let mut prior = vec![0.; w];
        let mut hit = 0.;
        let full = any(w - 1);
        for t in 1..=n {
            let j = t % w;
            let older = prior[j];
            let prob = if t < w { any(t - 1) } else { full };
            hit += p * ((older - hit) + (1. - older) * prob);
            prior[j] = hit;
        }
        hit
    };
    (early + (1. - early) * hit).clamp(0., 1.)
}

// Counts of paths that never reach k hits in any width-w window. Split
// history + trials into m rows of w and subtract k from each successive
// row's prefix heights. A safe scan is exactly a family of disjoint paths.
fn scan_probability(w: usize, k: usize, n: usize, mask: u32, p: f64) -> f64 {
    use num_bigint::BigInt;
    use num_traits::{ToPrimitive, Zero};
    let recent = |len| recent_hits(mask, len);
    let m = n.div_ceil(w);
    let pad = (w - n % w) % w;
    let prefix = recent(pad);
    let last = m.saturating_mul(k) - prefix;
    // Bound the integer band and coefficient products before allocation.
    let cells = last
        .saturating_mul(w.saturating_add(2))
        .saturating_add(1)
        .saturating_mul(m);
    // At most (w-k+2) starting rows and k ending columns per pivot.
    let updates = (w - k + 2)
        .saturating_mul(k)
        .saturating_mul(m.saturating_mul(m - 1) / 2);
    let products = last.saturating_mul(
        w.saturating_mul(w)
            .saturating_add(m.saturating_mul(m))
            .saturating_add(updates),
    );
    if cells > 1 << 20 || products > 1 << 28 {
        return f64::NAN;
    }
    let block = w + 1;
    // Q[i,j] is a polynomial truncated after m terms. A row can move
    // from depth i to j only in the band i−(w−k) .. i+k, except row 0.
    let at = |i: usize, j: usize| {
        if i == 0 {
            j * m
        } else {
            (last + 1 + (i - 1) * block + (j + w - k - i)) * m
        }
    };
    let mut q = vec![BigInt::zero(); (last + 1 + last * block) * m];
    // Integrate each row's allowed paths once. The leading part of
    // row zero is fixed by history and the upper wall advances with it.
    for i in 0..=last {
        let mut v = vec![BigInt::zero(); block];
        v[if i == 0 { prefix } else { 0 }] = BigInt::from(1u8);
        let start = if i == 0 { pad } else { 0 };
        for t in start + 1..=w {
            for j in (1..=t).rev() {
                let (left, right) = v.split_at_mut(j);
                right[0] += &left[j - 1];
            }
            let wall = if t <= pad {
                prefix - recent(pad - t)
            } else {
                k + prefix - recent(w + pad - t)
            };
            if wall + i <= t {
                v[wall + i] = BigInt::zero();
            }
        }
        for (u, count) in v.into_iter().enumerate() {
            if let Some(j) = (i + k).checked_sub(u)
                && j > 0
                && j <= last
            {
                q[at(i, j)] = count;
            }
        }
    }
    let mut safe = vec![BigInt::zero(); n + 1];
    let mut det = vec![BigInt::zero(); m];
    det[0] = BigInt::from(1u8);
    let dot = |a: &[BigInt], b: &[BigInt], len: usize| {
        a[..len]
            .iter()
            .zip(b[..len].iter().rev())
            .filter(|(x, y)| !x.is_zero() && !y.is_zero())
            .map(|(x, y)| x * y)
            .sum::<BigInt>()
    };
    // Lindström–Gessel–Viennot gives a minor with row starts [0,S]
    // and ends [S,b]. Sum over the m−1 intermediate depths S in (0,b)
    // via the coefficient of z^(m−1) in det(I−zQ) times the 0,b entry
    // after eliminating S. Incorporate repeated visits to b first.
    for b in 1..=last {
        if last - b <= n {
            safe[last - b] = dot(&det, &q[at(0, b)..], m);
        }
        for e in (1..m).rev() {
            let term = dot(&det, &q[at(b, b)..], e);
            det[e] -= term;
        }
        for i in (b..=last.min(b + w - k)).chain(std::iter::once(0)) {
            for j in b + 1..=last.min(b + k) {
                for e in 1..m {
                    let term = dot(&q[at(i, b)..], &q[at(b, j)..], e);
                    q[at(i, j) + e] += term;
                }
            }
        }
    }
    // Subtract exact counts before probability weighting, retaining rare hits.
    let mut total = BigInt::from(1u8);
    let mut probability = 0.;
    for (hits, untriggered) in safe.into_iter().enumerate() {
        let offset = total.bits().saturating_sub(1020);
        let triggered = &total - untriggered;
        let fraction =
            (triggered >> offset).to_f64().unwrap() / (&total >> offset).to_f64().unwrap();
        probability += fraction * ql_math::binomial_pmf(hits as u64, n as u64, p);
        total = total * (n - hits) / (hits + 1);
    }
    probability.clamp(0., 1.)
}
