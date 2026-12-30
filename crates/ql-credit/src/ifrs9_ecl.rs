//! Checked scenario-weighted expected credit loss under IFRS 9.
//!
//! The term structure stores **marginal default probabilities** for each
//! period.  Consequently, a period's loss contribution is
//! `PD * LGD * EAD * discount_factor`; no extra hazard-rate conversion is
//! performed here.  Stage 1 uses the first twelve months, while Stages 2 and
//! 3 use the complete contractual term. Each marginal PD belongs to its
//! supplied period end, with a 2e−10 year inclusion tolerance at one year.

use ql_ad::{Real, ScaledJetCoeff as Coeff};
use thiserror::Error;

const EPS: f64 = 2.0e-10;

#[derive(Clone, Debug, PartialEq)]
pub struct Ifrs9EclScenario<T = f64> {
    /// Probability assigned to this forward-looking macroeconomic scenario.
    pub probability: T,
    /// End time (in years) of each period, strictly increasing and positive.
    pub period_times: Vec<T>,
    /// Marginal default probabilities, summing to at most one per scenario.
    pub pd: Vec<T>,
    /// Loss-given-default in each period, in `[0, 1]`.
    pub lgd: Vec<T>,
    /// Exposure at default in each period, non-negative.
    pub ead: Vec<T>,
    /// Optional externally supplied discount factors.  If omitted, continuous
    /// compounding at `effective_interest_rate` is used.
    pub discount_factors: Option<Vec<T>>,
    /// Effective interest rate used when `discount_factors` is `None`.
    pub effective_interest_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ifrs9EclSpec<T = f64> {
    pub scenarios: Vec<Ifrs9EclScenario<T>>,
    /// IFRS 9 stage: 1 (12-month ECL), 2 (lifetime ECL), or 3 (lifetime ECL
    /// with interest income calculated on the net carrying amount).
    pub stage: u8,
    /// Gross carrying amount before the loss allowance.
    pub gross_carrying_amount: T,
    /// Existing loss allowance, used for Stage-3 net-carrying interest.
    pub existing_loss_allowance: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ifrs9EclReport<T = f64> {
    pub stage: u8,
    /// Longest supplied remaining life, capped at one year for Stage 1.
    /// At exactly one year the fixed cap determines the Stage 1 sensitivity.
    pub horizon_years: T,
    pub expected_credit_loss: T,
    pub twelve_month_expected_credit_loss: T,
    pub lifetime_expected_credit_loss: T,
    pub gross_carrying_amount: T,
    pub existing_loss_allowance: T,
    pub net_carrying_amount: T,
    /// Carrying amount used as the interest-income base.  This is net for
    /// Stage 3 and gross for Stages 1 and 2.
    pub interest_income_base: T,
    /// Probability-weighted EIR times `interest_income_base`.
    pub interest_income: T,
    pub interest_income_on_net_carrying_amount: bool,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum Ifrs9EclError {
    #[error("IFRS 9 stage must be 1, 2, or 3")]
    InvalidStage,
    #[error("at least one scenario is required")]
    EmptyScenarios,
    #[error("scenario probabilities must be finite and non-negative")]
    InvalidScenarioProbability,
    #[error("scenario probabilities must sum to one (got {0})")]
    ScenarioProbabilitiesDoNotSumToOne(f64),
    #[error("scenario term structures must be non-empty and have equal lengths")]
    InvalidTermStructureLength,
    #[error("period times must be finite, positive, and strictly increasing")]
    InvalidPeriodTimes,
    #[error("marginal PDs must be finite, lie in [0, 1] and sum to at most one")]
    InvalidPd,
    #[error("LGDs must be finite and lie in [0, 1]")]
    InvalidLgd,
    #[error("EADs must be finite and non-negative")]
    InvalidEad,
    #[error("discount factors must be finite and strictly positive")]
    InvalidDiscountFactor,
    #[error("effective interest rate must be finite and greater than -100%")]
    InvalidEffectiveInterestRate,
    #[error("carrying amounts must be finite and non-negative")]
    InvalidCarryingAmount,
    #[error(
        "credit-risk probabilities must be in [0, 1], and trigger thresholds must be finite and non-negative"
    )]
    InvalidRiskProbability,
    #[error("IFRS 9 ECL result is non-finite")]
    NonFiniteResult,
}

fn finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}

// A discounted term has five factors. This box leaves room for their
// product and a usize-sized sum while preserving ordinary reduction order.
fn extreme(x: f64) -> bool {
    const LIMIT: f64 = f64::from_bits((1023 + 180) << 52);
    x != 0. && !(1. / LIMIT..=LIMIT).contains(&x.abs())
}
fn validate_scenario<T: Real>(s: &Ifrs9EclScenario<T>) -> Result<bool, Ifrs9EclError> {
    let n = s.period_times.len();
    if n == 0 || s.pd.len() != n || s.lgd.len() != n || s.ead.len() != n {
        return Err(Ifrs9EclError::InvalidTermStructureLength);
    }
    if !finite(s.effective_interest_rate) || s.effective_interest_rate.val() <= -1.0 {
        return Err(Ifrs9EclError::InvalidEffectiveInterestRate);
    }
    if let Some(df) = &s.discount_factors
        && df.len() != n
    {
        return Err(Ifrs9EclError::InvalidTermStructureLength);
    }
    let mut wide = extreme(s.probability.val()) || extreme(s.effective_interest_rate.val());
    let mut previous = 0.0;
    let mut cumulative_pd = 0.0;
    for (i, &time) in s.period_times.iter().enumerate() {
        let t = time.val();
        if !finite(time) || t <= previous {
            return Err(Ifrs9EclError::InvalidPeriodTimes);
        }
        previous = t;
        let pd = s.pd[i];
        let lgd = s.lgd[i];
        let ead = s.ead[i];
        cumulative_pd += pd.val();
        if !finite(pd) || !(0.0..=1.0).contains(&pd.val()) || cumulative_pd > 1.0 + EPS {
            return Err(Ifrs9EclError::InvalidPd);
        }
        if !finite(lgd) || !(0.0..=1.0).contains(&lgd.val()) {
            return Err(Ifrs9EclError::InvalidLgd);
        }
        if !finite(ead) || ead.val() < 0.0 {
            return Err(Ifrs9EclError::InvalidEad);
        }
        wide |= extreme(pd.val()) || extreme(lgd.val()) || extreme(ead.val());
        if let Some(df) = &s.discount_factors {
            let d = df[i].val();
            if !finite(df[i]) || d <= 0.0 {
                return Err(Ifrs9EclError::InvalidDiscountFactor);
            }
            wide |= extreme(d);
        } else {
            wide |= extreme(t)
                || (s.effective_interest_rate.val() * t).abs() > 180. * std::f64::consts::LN_2;
        }
    }
    Ok(wide)
}

/// Evaluate a checked scenario-weighted IFRS 9 ECL report.
pub fn try_evaluate_ifrs9_ecl<T: Real>(
    spec: &Ifrs9EclSpec<T>,
) -> Result<Ifrs9EclReport<T>, Ifrs9EclError> {
    ql_ad::TapeScope::rollback_on_err(|| evaluate(spec))
}

fn evaluate<T: Real>(spec: &Ifrs9EclSpec<T>) -> Result<Ifrs9EclReport<T>, Ifrs9EclError> {
    if !matches!(spec.stage, 1..=3) {
        return Err(Ifrs9EclError::InvalidStage);
    }
    if spec.scenarios.is_empty() {
        return Err(Ifrs9EclError::EmptyScenarios);
    }
    let gross = spec.gross_carrying_amount;
    let allowance = spec.existing_loss_allowance;
    if !finite(gross) || gross.val() < 0.0 || !finite(allowance) || allowance.val() < 0.0 {
        return Err(Ifrs9EclError::InvalidCarryingAmount);
    }
    let mut p_sum = 0.0;
    let mut wide = extreme(gross.val());
    for scenario in &spec.scenarios {
        let p = scenario.probability;
        if !finite(p) || p.val() < 0.0 {
            return Err(Ifrs9EclError::InvalidScenarioProbability);
        }
        p_sum += p.val();
        wide |= validate_scenario(scenario)?;
    }
    if !finite(p_sum) || (p_sum - 1.0).abs() > EPS {
        return Err(Ifrs9EclError::ScenarioProbabilitiesDoNotSumToOne(p_sum));
    }

    let lifetime_horizon = spec
        .scenarios
        .iter()
        .filter_map(|s| s.period_times.last())
        .copied()
        .fold(T::zero(), T::max_val);
    let net = if gross.val() >= allowance.val() {
        gross - allowance
    } else {
        T::zero()
    };
    let net_interest = spec.stage == 3;
    let interest_base = if net_interest { net } else { gross };
    let ordinary = if wide {
        None
    } else {
        // Even ordinary cash inputs can carry a large derivative seed.
        // Retry with scaled products if an intermediate lane overflowed.
        ql_ad::TapeScope::rollback_on_err(|| {
            let (a, b, c) = amounts(spec, interest_base);
            (finite(a) && finite(b) && finite(c))
                .then_some((a, b, c))
                .ok_or(Ifrs9EclError::NonFiniteResult)
        })
        .ok()
    };
    let (twelve, lifetime, interest_income) =
        ordinary.unwrap_or_else(|| scaled_amounts(spec, interest_base));
    let ecl = if spec.stage == 1 { twelve } else { lifetime };
    let report = Ifrs9EclReport {
        stage: spec.stage,
        horizon_years: if spec.stage == 1 && lifetime_horizon.val() >= 1. {
            T::one()
        } else {
            lifetime_horizon
        },
        expected_credit_loss: ecl,
        twelve_month_expected_credit_loss: twelve,
        lifetime_expected_credit_loss: lifetime,
        gross_carrying_amount: gross,
        existing_loss_allowance: allowance,
        net_carrying_amount: net,
        interest_income_base: interest_base,
        interest_income,
        interest_income_on_net_carrying_amount: net_interest,
    };
    if [
        report.horizon_years,
        report.expected_credit_loss,
        report.twelve_month_expected_credit_loss,
        report.lifetime_expected_credit_loss,
        report.gross_carrying_amount,
        report.existing_loss_allowance,
        report.net_carrying_amount,
        report.interest_income_base,
        report.interest_income,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(Ifrs9EclError::NonFiniteResult);
    }
    Ok(report)
}

fn discount<T: Real>(rate: T, time: T) -> T {
    if T::needs_second_order()
        && rate.has_nonzero_derivative_lanes()
        && time.has_nonzero_derivative_lanes()
    {
        // Mixed derivatives can change sign at r*t=1 or 2. Contract their
        // coefficients before multiplying by the discount, keeping cash order.
        let [r, t] = [rate.val(), time.val()];
        let value = (-r * t).exp();
        let df = Coeff::from_f64(value);
        if T::derivative_order() > 2 {
            let mut terms = Vec::new();
            discounted_terms(rate, time, df, |w, v| terms.push((w, v)));
            return T::sum_products(&terms);
        }
        return T::lift_jet2_fn(
            &[rate, time],
            value,
            |i| -df * [t, r][i],
            |i, j| match (i, j) {
                (0, 0) => df * t * t,
                (1, 1) => df * r * r,
                _ => df * r.mul_add(t, -1.),
            },
        );
    }
    (-rate * time).exp()
}

fn amounts<T: Real>(spec: &Ifrs9EclSpec<T>, interest_base: T) -> (T, T, T) {
    let mut twelve = T::zero();
    let mut lifetime = T::zero();
    let mut weighted_eir = T::zero();
    for scenario in &spec.scenarios {
        let p = scenario.probability;
        let eir = scenario.effective_interest_rate;
        weighted_eir += p * eir;
        let mut scenario_12m = T::zero();
        let mut scenario_lifetime = T::zero();
        for i in 0..scenario.period_times.len() {
            let t = scenario.period_times[i];
            let df = scenario
                .discount_factors
                .as_ref()
                .map(|v| v[i])
                .unwrap_or_else(|| discount(eir, t));
            let loss = scenario.pd[i] * scenario.lgd[i] * scenario.ead[i] * df;
            scenario_lifetime += loss;
            if t.val() <= 1.0 + EPS {
                scenario_12m += loss;
            }
        }
        twelve += p * scenario_12m;
        lifetime += p * scenario_lifetime;
    }
    (twelve, lifetime, interest_base * weighted_eir)
}

#[cold]
fn scaled_amounts<T: Real>(spec: &Ifrs9EclSpec<T>, interest_base: T) -> (T, T, T) {
    let mut losses = Vec::new();
    let mut first_year = Vec::new();
    let mut interest = Vec::with_capacity(spec.scenarios.len());
    let one = Coeff::from_f64(1.);
    for s in &spec.scenarios {
        let p = s.probability;
        let rate = s.effective_interest_rate;
        interest.push((one, [interest_base, p, rate]));
        for (i, &t) in s.period_times.iter().enumerate() {
            let [pd, lgd, ead] = [s.pd[i], s.lgd[i], s.ead[i]];
            if [p, pd, lgd, ead]
                .iter()
                .any(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes())
            {
                continue;
            }
            let mut add = |weight, [a, b, c, d]: [T; 4]| {
                let term = (weight, [p, pd, lgd, ead, a, b, c, d]);
                losses.push(term);
                if t.val() <= 1. + EPS {
                    first_year.push(term);
                }
            };
            if let Some(values) = &s.discount_factors {
                add(one, [values[i], T::one(), T::one(), T::one()]);
            } else {
                let rt = Coeff::from_f64(rate.val()) * t.val();
                discounted_terms(rate, t, ql_math::scaled_math::scaled_exp(-rt), add);
            }
        }
    }
    let twelve = T::sum_products(&first_year);
    let lifetime = T::sum_products(&losses);
    (twelve, lifetime, T::sum_products(&interest))
}

// Expand exp(−(r+dr)(t+dt)) with wide scalar coefficients. Keeping the
// increments as separate factors lets the cash scale offset large seeds.
fn discounted_terms<T: Real>(rate: T, time: T, df: Coeff, mut add: impl FnMut(Coeff, [T; 4])) {
    let (r, t) = (rate.val(), time.val());
    add(df, [T::one(); 4]);
    let order = T::derivative_order();
    let active_order = |x: T| {
        if x.has_nonzero_derivative_lanes() {
            order
        } else {
            0
        }
    };
    let (nr, nt) = (active_order(rate), active_order(time));
    if nr == 0 && nt == 0 {
        return;
    }
    let (dr, dt) = (rate - r, time - t);
    // c[i,j] is the coefficient of dr^i dt^j after factoring out df.
    // Differentiation in dt gives j c[i,j] = −r c[i,j−1] − c[i−1,j−1].
    let mut row = vec![Coeff::from_f64(1.); nr + 1];
    for i in 1..=nr {
        row[i] = -row[i - 1] * t / i as f64;
    }
    for j in 0..=nt {
        for i in (0..=nr.min(order - j)).rev() {
            if j != 0 {
                let mixed = if i == 0 { Coeff::ZERO } else { row[i - 1] };
                row[i] = -(row[i] * r + mixed) / j as f64;
            }
            if i + j == 0 || row[i].is_zero() {
                continue;
            }
            // Keep each seed separate through order four, then group the
            // additional increments without truncating deeper nested jets.
            let mut factors = [T::one(); 4];
            for k in 0..i + j {
                let delta = if k < i { dr } else { dt };
                if k < factors.len() {
                    factors[k] = delta;
                } else {
                    factors[k % factors.len()] *= delta;
                }
            }
            add(df * row[i], factors);
        }
    }
}

/// Return whether lifetime credit risk has increased significantly.
///
/// A positive increase triggers when it meets either threshold. The relative
/// threshold is a fraction of initial PD and the absolute one is a PD difference.
pub fn try_significant_increase_in_credit_risk(
    initial_lifetime_pd: f64,
    current_lifetime_pd: f64,
    relative_threshold: f64,
    absolute_threshold: f64,
) -> Result<bool, Ifrs9EclError> {
    if !finite(initial_lifetime_pd)
        || !finite(current_lifetime_pd)
        || !(0.0..=1.0).contains(&initial_lifetime_pd)
        || !(0.0..=1.0).contains(&current_lifetime_pd)
        || !finite(relative_threshold)
        || relative_threshold < 0.0
        || !finite(absolute_threshold)
        || !(0.0..=1.0).contains(&absolute_threshold)
    {
        return Err(Ifrs9EclError::InvalidRiskProbability);
    }
    if current_lifetime_pd <= initial_lifetime_pd {
        return Ok(false);
    }
    let absolute = current_lifetime_pd - initial_lifetime_pd;
    let relative = if initial_lifetime_pd == 0.0 {
        f64::INFINITY
    } else {
        absolute / initial_lifetime_pd
    };
    Ok(relative >= relative_threshold || absolute >= absolute_threshold)
}

/// Infallible convenience wrapper for valid probability inputs.
pub fn significant_increase_in_credit_risk(
    initial_lifetime_pd: f64,
    current_lifetime_pd: f64,
    relative_threshold: f64,
    absolute_threshold: f64,
) -> bool {
    try_significant_increase_in_credit_risk(
        initial_lifetime_pd,
        current_lifetime_pd,
        relative_threshold,
        absolute_threshold,
    )
    .unwrap_or(false)
}
