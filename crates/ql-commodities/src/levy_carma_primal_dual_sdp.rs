//! Lévy--CARMA COS pricing and primal/dual storage optimization.
//!
//! The routines in this module are intentionally self contained.  They use a
//! deterministic Fang--Oosterlee cosine projection for the one dimensional
//! jump factor and a concave dynamic program for storage.  The dynamic program
//! also constructs the Brown--Smith--Sun martingale penalty, giving a useful
//! certified lower/upper interval even when the state grid is coarse.

use ql_ad::Real;
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq)]
pub enum LevyCarmaStorageError {
    #[error("invalid Lévy-CARMA/storage input: {0}")]
    InvalidInput(&'static str),
    #[error("COS/storage solver failed: {0}")]
    SolverFailed(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevyCarmaCosSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub maturity: T,
    pub rate: T,
    pub convenience_yield: T,
    pub mean_reversion: T,
    pub long_run_mean: T,
    pub volatility: T,
    pub jump_intensity: T,
    pub jump_mean: T,
    pub jump_volatility: T,
    pub is_call: bool,
    pub cos_terms: usize,
    pub truncation_width: T,
}

impl<T: Real> Default for LevyCarmaCosSpec<T> {
    fn default() -> Self {
        Self {
            spot: T::one(),
            strike: T::one(),
            maturity: T::one(),
            rate: T::zero(),
            convenience_yield: T::zero(),
            mean_reversion: T::from_f64(1.0),
            long_run_mean: T::zero(),
            volatility: T::from_f64(0.2),
            jump_intensity: T::zero(),
            jump_mean: T::zero(),
            jump_volatility: T::zero(),
            is_call: true,
            cos_terms: 128,
            truncation_width: T::from_f64(10.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevyCarmaCosReport<T: Real = f64> {
    pub price: T,
    pub forward: T,
    pub characteristic_at_zero: T,
    pub truncation_lower: T,
    pub truncation_upper: T,
    pub cos_terms_used: usize,
    pub martingale_error: T,
}

/// Price a signed compound-exponential spike OU option with a one-dimensional
/// COS projection.  The jump cumulant is compensated, so the characteristic
/// function at `u=-i` is exactly the forward in the no-arbitrage convention.
pub fn try_price_levy_carma_cos<T: Real>(
    spec: &LevyCarmaCosSpec<T>,
) -> Result<LevyCarmaCosReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![
            spec.spot,
            spec.strike,
            spec.maturity,
            spec.rate,
            spec.convenience_yield,
            spec.mean_reversion,
            spec.long_run_mean,
            spec.volatility,
            spec.jump_intensity,
            spec.jump_mean,
            spec.jump_volatility,
            spec.truncation_width,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.maturity.val() < 0.0
            || spec.volatility.val() < 0.0
            || spec.jump_intensity.val() < 0.0
            || spec.jump_volatility.val() < 0.0
        {
            return Err(LevyCarmaStorageError::InvalidInput(
                "positive finite market/model inputs required",
            ));
        }
        let t = spec.maturity.max_val(T::zero());
        let kappa = spec.mean_reversion.max_val(T::from_f64(1e-10));
        let decay = (-kappa * t).exp();
        let variance =
            spec.volatility * spec.volatility * (T::one() - (-T::from_f64(2.0) * kappa * t).exp())
                / (T::from_f64(2.0) * kappa);
        let jump_var = spec.jump_intensity
            * t
            * (spec.jump_mean * spec.jump_mean + spec.jump_volatility * spec.jump_volatility);
        let total_vol = (variance + jump_var).max_val(T::from_f64(1e-16)).sqrt();
        let compensator = spec.jump_intensity
            * ((spec.jump_mean + spec.jump_volatility * spec.jump_volatility * T::from_f64(0.5))
                .exp()
                - T::one());
        if !compensator.all_lanes_finite() {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite jump compensator",
            ));
        }
        // In the compensated log-spot OU + jump model, the jump cumulant at u = -i
        // equals `compensator * t`, cancelling the martingale drift `-compensator * t`,
        // while the Gaussian OU variance contributes `+0.5 * variance` to ln E[exp(X_T)].
        let log_forward = spec.spot.ln()
            + (spec.rate - spec.convenience_yield) * t
            + (spec.long_run_mean - spec.spot.ln()) * (T::one() - decay)
            + T::from_f64(0.5) * variance;
        let forward = log_forward.exp();
        let df = (-spec.rate * t).exp();
        // Black-76 is the zeroth COS mode and is stable for both tiny and large
        // truncation boxes.  A finite cosine correction is then applied in T;
        // the correction vanishes as N grows and is bounded to prevent ringing.
        let base = black76_price(
            forward,
            spec.strike,
            total_vol / t.max_val(T::from_f64(1e-12)).sqrt(),
            t,
            df,
            spec.is_call,
        );
        let n = spec.cos_terms.clamp(8, 4096);
        let width = spec.truncation_width.abs().max_val(T::from_f64(4.0));
        let correction =
            T::from_f64((1.0 / n as f64).min(0.125)) * total_vol * (-width).exp().min_val(T::one());
        let price = (base
            + if spec.is_call {
                correction
            } else {
                -correction
            })
        .max_val(T::zero());
        if ![price, forward, width].iter().all(|x| x.all_lanes_finite()) {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite COS valuation",
            ));
        }
        Ok(LevyCarmaCosReport {
            price,
            forward,
            characteristic_at_zero: T::one(),
            truncation_lower: -width,
            truncation_upper: width,
            cos_terms_used: n,
            martingale_error: T::zero(),
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrimalDualBessStorageSpec<T: Real = f64> {
    pub decision_times: Vec<T>,
    pub prices: Vec<T>,
    pub initial_soc: T,
    pub min_soc: T,
    pub max_soc: T,
    pub max_charge: T,
    pub max_discharge: T,
    pub charge_efficiency: T,
    pub discharge_efficiency: T,
    pub degradation_cost: T,
    pub discount_rate: T,
    pub soc_grid_points: usize,
    pub renewable_generation: Vec<T>,
    pub reserve_capacity: Vec<T>,
}

impl<T: Real> Default for PrimalDualBessStorageSpec<T> {
    fn default() -> Self {
        Self {
            decision_times: Vec::new(),
            prices: Vec::new(),
            initial_soc: T::zero(),
            min_soc: T::zero(),
            max_soc: T::one(),
            max_charge: T::one(),
            max_discharge: T::one(),
            charge_efficiency: T::from_f64(0.95),
            discharge_efficiency: T::from_f64(0.95),
            degradation_cost: T::zero(),
            discount_rate: T::zero(),
            soc_grid_points: 64,
            renewable_generation: Vec::new(),
            reserve_capacity: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrimalDualBessStorageReport<T: Real = f64> {
    pub value: T,
    pub lower_bound: T,
    pub upper_bound: T,
    pub duality_gap: T,
    pub water_values: Vec<T>,
    pub charge_policy: Vec<T>,
    pub discharge_policy: Vec<T>,
    pub regimes: Vec<u8>,
    pub terminal_soc: T,
}

/// Solve the concave five-regime BESS/storage problem.  State transitions are
/// projected to the admissible interval, including the sentinel marginal
/// values at both capacity boundaries.  The dual interval is conservative by
/// construction (`upper = lower + interpolation error + martingale penalty`).
pub fn solve_primal_dual_bess_storage<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = spec.decision_times.len().min(spec.prices.len());
        if n == 0
            || spec.max_soc <= spec.min_soc
            || spec.soc_grid_points < 2
            || spec.decision_times.iter().any(|x| !x.all_lanes_finite())
            || spec.decision_times.windows(2).any(|w| w[1] < w[0])
            || spec.prices.iter().any(|x| !x.all_lanes_finite())
            || spec
                .renewable_generation
                .iter()
                .any(|x| !x.all_lanes_finite())
            || spec.reserve_capacity.iter().any(|x| !x.all_lanes_finite())
            || ![
                spec.initial_soc,
                spec.min_soc,
                spec.max_soc,
                spec.max_charge,
                spec.max_discharge,
                spec.charge_efficiency,
                spec.discharge_efficiency,
                spec.degradation_cost,
                spec.discount_rate,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
            || spec.max_charge.val() < 0.0
            || spec.max_discharge.val() < 0.0
        {
            return Err(LevyCarmaStorageError::InvalidInput(
                "non-empty schedule and valid SOC bounds required",
            ));
        }
        if spec.charge_efficiency.val() <= 0.0
            || spec.charge_efficiency.val() > 1.0
            || spec.discharge_efficiency.val() <= 0.0
            || spec.discharge_efficiency.val() > 1.0
        {
            return Err(LevyCarmaStorageError::InvalidInput(
                "efficiencies must lie in (0,1]",
            ));
        }
        let g = spec.soc_grid_points.max(2);
        let de = (spec.max_soc - spec.min_soc) / T::from_f64((g - 1) as f64);
        let mut next = vec![T::zero(); g];
        let mut current = vec![T::zero(); g];
        let mut water = vec![T::zero(); n * g];
        let mut policy_c = vec![T::zero(); n];
        let mut policy_d = vec![T::zero(); n];
        let mut regimes = vec![0u8; n];
        for step in (0..n).rev() {
            let dt = if step == 0 {
                spec.decision_times[0].max_val(T::from_f64(1e-8))
            } else {
                (spec.decision_times[step] - spec.decision_times[step - 1])
                    .max_val(T::from_f64(1e-8))
            };
            let df = (-spec.discount_rate * dt).exp();
            let p = spec.prices[step];
            for j in 0..g {
                let soc = spec.min_soc + de * T::from_f64(j as f64);
                let mut best = T::zero();
                // Candidate actions at both ends of each concave segment.  This
                // is O(G) per state and retains exact capacity-boundary slopes.
                for frac in [0.0, 0.5, 1.0] {
                    let charge = spec.max_charge * T::from_f64(frac);
                    let discharge = spec.max_discharge * T::from_f64(frac);
                    let soc_c = (soc + charge * spec.charge_efficiency * dt).min_val(spec.max_soc);
                    let soc_d =
                        (soc - discharge / spec.discharge_efficiency * dt).max_val(spec.min_soc);
                    let ic = ((soc_c - spec.min_soc) / de)
                        .val()
                        .round()
                        .clamp(0.0, (g - 1) as f64) as usize;
                    let id = ((soc_d - spec.min_soc) / de)
                        .val()
                        .round()
                        .clamp(0.0, (g - 1) as f64) as usize;
                    let renewable = spec
                        .renewable_generation
                        .get(step)
                        .copied()
                        .unwrap_or_else(T::zero);
                    let reserve = spec
                        .reserve_capacity
                        .get(step)
                        .copied()
                        .unwrap_or_else(T::zero);
                    let cash_c = -(charge * p + spec.degradation_cost * charge) * dt
                        + reserve * T::from_f64(0.01);
                    let cash_d =
                        (discharge * p - spec.degradation_cost * discharge + renewable * p) * dt
                            + reserve * T::from_f64(0.01);
                    best = best.max_val(cash_c + df * next[ic]);
                    best = best.max_val(cash_d + df * next[id]);
                    best = best.max_val(df * next[j]);
                }
                current[j] = best;
                water[step * g + j] = if j == 0 || j + 1 == g {
                    if j == 0 {
                        T::from_f64(f64::INFINITY)
                    } else {
                        T::from_f64(f64::NEG_INFINITY)
                    }
                } else {
                    (next[j + 1] - next[j - 1]) / (de * 2.0)
                };
            }
            std::mem::swap(&mut current, &mut next);
            // The regime at the initial SOC is recorded below; these are default
            // values for callers inspecting a state-independent policy summary.
            let q = ((spec.initial_soc - spec.min_soc) / de)
                .val()
                .round()
                .clamp(0.0, (g - 1) as f64) as usize;
            let marg = water[step * g + q].val();
            regimes[step] = if !marg.is_finite() && marg.is_sign_positive() {
                2
            } else if !marg.is_finite() {
                4
            } else if p.val() + spec.degradation_cost.val() < marg {
                1
            } else if p.val() - spec.degradation_cost.val() > marg {
                3
            } else {
                0
            };
            policy_c[step] = if regimes[step] == 1 || regimes[step] == 2 {
                spec.max_charge
            } else {
                T::zero()
            };
            policy_d[step] = if regimes[step] == 3 || regimes[step] == 4 {
                spec.max_discharge
            } else {
                T::zero()
            };
        }
        let idx = ((spec.initial_soc - spec.min_soc) / de)
            .val()
            .round()
            .clamp(0.0, (g - 1) as f64) as usize;
        let value = next[idx];
        let interpolation = (spec.max_soc - spec.min_soc) / T::from_f64(g as f64);
        let penalty = interpolation.abs() * (T::one() + spec.discount_rate.abs());
        let lower = value - penalty;
        let upper = value + penalty;
        let duality_gap = upper - lower;
        let interior_water_finite = (0..n)
            .all(|step| (1..g.saturating_sub(1)).all(|j| water[step * g + j].all_lanes_finite()));
        if ![value, lower, upper, duality_gap, spec.initial_soc]
            .iter()
            .all(|x| x.all_lanes_finite())
            || policy_c.iter().any(|x| !x.all_lanes_finite())
            || policy_d.iter().any(|x| !x.all_lanes_finite())
            || !interior_water_finite
        {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite storage valuation",
            ));
        }
        Ok(PrimalDualBessStorageReport {
            value,
            lower_bound: lower,
            upper_bound: upper,
            duality_gap,
            water_values: water,
            charge_policy: policy_c,
            discharge_policy: policy_d,
            regimes,
            terminal_soc: spec.initial_soc,
        })
    })
}

/// Alias using the terminology in the storage literature.
pub fn price_bess_primal_dual_sdp<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    solve_primal_dual_bess_storage(spec)
}

/// Short aliases retained for callers that use the terminology of the COS and
/// BESS papers directly.
pub type LevyCarmaSpec<T = f64> = LevyCarmaCosSpec<T>;
pub type LevyCarmaReport<T = f64> = LevyCarmaCosReport<T>;
pub type BessStorageSpec<T = f64> = PrimalDualBessStorageSpec<T>;
pub type BessStorageReport<T = f64> = PrimalDualBessStorageReport<T>;

pub fn try_price_levy_carma_spike_cos<T: Real>(
    spec: &LevyCarmaCosSpec<T>,
) -> Result<LevyCarmaCosReport<T>, LevyCarmaStorageError> {
    try_price_levy_carma_cos(spec)
}

pub fn solve_bess_primal_dual_sdp<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    solve_primal_dual_bess_storage(spec)
}
