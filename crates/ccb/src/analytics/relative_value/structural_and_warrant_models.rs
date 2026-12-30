//! Mandatory convertibles (PERCS/DECS), accreting LYON trees, Brennan-Schwartz firm-value convertibles, detachable-warrant stripping and comparison, and deep-OTM four-component option decomposition.

use super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use crate::analytics::common::all_finite;
use ql_ad::{Dual, Dual2, Real};
use serde::{Deserialize, Serialize};

/// Payoff convention for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MandatoryConvertiblePayoffKind {
    /// Variable-ratio PERCS payoff with a capped conversion value.
    Percs {
        conversion_ratio: f64,
        cap_price: f64,
    },
    /// Variable-ratio DECS/PRIDES payoff bounded by lower and upper
    /// conversion prices.
    Decs {
        par_amount: f64,
        lower_conversion_price: f64,
        upper_conversion_price: f64,
    },
}

/// Market and contractual inputs for a mandatory convertible valuation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleSpec {
    pub maturity_years: f64,
    pub spot: f64,
    pub volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub coupon_schedule: Vec<(f64, f64)>,
    pub payoff: MandatoryConvertiblePayoffKind,
}

/// Present-value decomposition and sensitivities for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleValuationReport {
    pub fixed_income_coupon_pv: f64,
    pub forward_equity_leg_pv: f64,
    pub embedded_option_leg_pv: f64,
    pub total_price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub upper_conversion_ratio: f64,
    pub lower_conversion_ratio: f64,
}

fn mandatory_conversion_ratios(payoff: &MandatoryConvertiblePayoffKind) -> (f64, f64) {
    match *payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio, ..
        } => (conversion_ratio, conversion_ratio),
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } => (
            par_amount / lower_conversion_price,
            par_amount / upper_conversion_price,
        ),
    }
}

/// Price a variable-ratio mandatory convertible (PERCS or DECS/PRIDES).
pub fn price_mandatory_convertible_decs_percs(
    spec: &MandatoryConvertibleSpec,
) -> Result<MandatoryConvertibleValuationReport, crate::errors::CbPricingError> {
    if !spec.maturity_years.is_finite()
        || spec.maturity_years <= 0.0
        || !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.volatility.is_finite()
        || spec.volatility < 0.0
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
        || !spec.credit_spread.is_finite()
        || spec.credit_spread < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible market inputs are outside their finite domain".into(),
        ));
    }
    if spec.coupon_schedule.iter().any(|(time, amount)| {
        !time.is_finite()
            || *time <= 0.0
            || *time > spec.maturity_years + 1e-12
            || !amount.is_finite()
            || *amount < 0.0
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible coupon schedule is invalid".into(),
        ));
    }
    match spec.payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio,
            cap_price,
        } if !conversion_ratio.is_finite()
            || conversion_ratio <= 0.0
            || !cap_price.is_finite()
            || cap_price <= 0.0 =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "PERCS conversion ratio and cap price must be finite and positive".into(),
            ));
        }
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } if !par_amount.is_finite()
            || par_amount <= 0.0
            || !lower_conversion_price.is_finite()
            || lower_conversion_price <= 0.0
            || !upper_conversion_price.is_finite()
            || upper_conversion_price <= lower_conversion_price =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "DECS par and conversion prices are invalid".into(),
            ));
        }
        _ => {}
    }

    let (upper_conversion_ratio, lower_conversion_ratio) =
        mandatory_conversion_ratios(&spec.payoff);
    let discount_rate = spec.risk_free_rate + spec.credit_spread;
    let fixed_income_coupon_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .filter(|&(_, amount)| amount > 0.0)
        .map(|(time, amount)| amount * (-discount_rate * time).exp())
        .sum::<f64>();
    type D = Dual2<2>;
    let spot = D::variable(spec.spot, 0);
    let vol = D::variable(spec.volatility, 1);
    let t = D::from_f64(spec.maturity_years);
    let rate = D::from_f64(spec.risk_free_rate);
    let dividend = D::from_f64(spec.dividend_yield);
    let forward = spot * (-spec.dividend_yield * spec.maturity_years).exp();
    let cap = D::from_f64(match spec.payoff {
        MandatoryConvertiblePayoffKind::Percs { cap_price, .. } => cap_price,
        MandatoryConvertiblePayoffKind::Decs {
            lower_conversion_price,
            ..
        } => lower_conversion_price,
    });
    let pv_cap = cap * (-spec.risk_free_rate * spec.maturity_years).exp();
    let call = |strike| ql_vol::black_scholes_price(spot, strike, vol, t, rate, dividend, true);
    // min(S_T,K) is prepaid stock less a call, or cash less a put.
    // Subtract only the OTM leg. At very high volatility even the OTM
    // premium can absorb its entire base, so add the two digital legs.
    let (mut capped, short_call) = if forward.val() <= pv_cap.val() {
        let c = call(cap);
        (forward - c, -c.val())
    } else {
        let v = pv_cap - ql_vol::black_scholes_price(spot, cap, vol, t, rate, dividend, false);
        (v, v.val() - forward.val())
    };
    if capped.val() < 0.5 * forward.val().min(pv_cap.val()) {
        capped = -spot * ql_vol::black_scholes_delta(spot, cap, vol, t, rate, dividend, false)
            - cap * ql_vol::black_scholes_delta(cap, spot, vol, t, dividend, rate, false);
    }
    let upside = match spec.payoff {
        MandatoryConvertiblePayoffKind::Percs { .. } => D::zero(),
        MandatoryConvertiblePayoffKind::Decs {
            upper_conversion_price,
            ..
        } => call(D::from_f64(upper_conversion_price)) * lower_conversion_ratio,
    };
    let equity = capped * upper_conversion_ratio + upside;
    let forward_equity_leg_pv = upper_conversion_ratio * forward.val();
    let embedded_option_leg_pv = upper_conversion_ratio * short_call + upside.val();
    let total_price = fixed_income_coupon_pv + equity.val();
    let delta = equity.d1[0];
    let gamma = equity.d2[0][0];
    let vega = equity.d1[1];
    if !all_finite(&[
        total_price,
        fixed_income_coupon_pv,
        forward_equity_leg_pv,
        embedded_option_leg_pv,
        upper_conversion_ratio,
        lower_conversion_ratio,
        delta,
        gamma,
        vega,
    ]) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(MandatoryConvertibleValuationReport {
        fixed_income_coupon_pv,
        forward_equity_leg_pv,
        embedded_option_leg_pv,
        total_price,
        delta,
        gamma,
        vega,
        upper_conversion_ratio,
        lower_conversion_ratio,
    })
}

/// Inputs for an accreting, putable and callable zero-coupon convertible (LYON).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonSpec {
    pub spot: f64,
    pub conversion_ratio: f64,
    pub issue_price: f64,
    pub accreting_yield: f64,
    pub maturity_years: f64,
    pub call_protection_years: f64,
    pub call_premium_over_accreted_pct: f64,
    pub put_dates_years: [f64; 3],
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub steps: usize,
}

/// Valuation decomposition and sensitivities for an accreting LYON.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonReport {
    pub maturity_accreted_par: f64,
    pub straight_accreting_bond_floor: f64,
    pub putable_bond_floor: f64,
    pub total_lyon_price: f64,
    pub embedded_put_value: f64,
    pub conversion_and_call_option_value: f64,
    pub initial_parity: f64,
    pub yield_to_maturity_if_unconverted: f64,
    pub delta: f64,
    pub accreting_yield_dv01: f64,
}

struct CrrGrid {
    dt: f64,
    jump: f64,
    p: f64,
    df: f64,
}

impl CrrGrid {
    fn new(
        steps: usize,
        maturity: f64,
        sigma: f64,
        rate: f64,
        yield_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let dt = maturity / steps as f64;
        let jump = sigma * dt.sqrt();
        let carry = (rate - yield_rate) * dt;
        if steps == 0
            || !dt.is_finite()
            || dt <= 0.0
            || !jump.is_finite()
            || jump <= 0.0
            || !carry.is_finite()
            || carry.abs() > jump
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "inadmissible CRR step for structural convertible".into(),
            ));
        }
        let p = ql_math::scaled_math::crr_probability(carry, jump);
        let df = (-rate * dt).exp();
        if !(0.0..=1.0).contains(&p) || !df.is_finite() {
            return Err(crate::errors::CcbError::NonFiniteResult);
        }
        Ok(Self { dt, jump, p, df })
    }
    fn multiplier(&self, n: usize, j: usize) -> f64 {
        ((2.0 * j as f64 - n as f64) * self.jump).exp()
    }
    fn expected<T: Real>(&self, down: T, up: T) -> T {
        up * self.p + down * (1.0 - self.p)
    }
}

// Generic callers can supply dimensions outside the checked report's range.
fn tree_row<T: Copy>(steps: usize, initial: T) -> Option<Vec<T>> {
    let n = steps.checked_add(1)?;
    let mut row = Vec::new();
    row.try_reserve_exact(n).ok()?;
    row.resize(n, initial);
    Some(row)
}

fn lyon_puts(spec: &AccretingLyonSpec, steps: usize, dt: f64) -> [usize; 3] {
    spec.put_dates_years.map(|t| {
        let k = (t / dt).round() as usize;
        if t > 0.0 && t < spec.maturity_years && k < steps {
            k
        } else {
            0
        }
    })
}

// With no conversion or call the debt path is deterministic. Discount
// each available exercise value to today and prefer continuation on ties.
fn lyon_floor<T: Real>(spec: &AccretingLyonSpec, yield_rate: T, puts: [usize; 3], dt: f64) -> T {
    let pv = |t: f64| {
        T::from_f64(spec.issue_price)
            * ((yield_rate - spec.risk_free_rate - spec.credit_spread) * t).exp()
    };
    let mut best = pv(spec.maturity_years);
    for k in puts {
        if k > 0 {
            let exercise = pv(k as f64 * dt);
            if exercise.val() > best.val() {
                best = exercise;
            }
        }
    }
    best
}

/// Evaluate the generic CRR/TF tree for a LYON. Puts use the nearest
/// interior tree dates. The scalar API returns NaN on an inadmissible grid.
pub fn eval_lyon_tree<T: Real>(
    spot: T,
    accreting_yield: T,
    spec: &AccretingLyonSpec,
    include_equity: bool,
    include_puts: bool,
) -> T {
    let steps = spec.steps.max(8);
    let Ok(grid) = CrrGrid::new(
        steps,
        spec.maturity_years,
        spec.volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
    ) else {
        return T::from_f64(f64::NAN);
    };
    let puts = if include_puts {
        lyon_puts(spec, steps, grid.dt)
    } else {
        [0; 3]
    };
    if !include_equity {
        return lyon_floor(spec, accreting_yield, puts, grid.dt);
    }
    lyon_rollback(spot, accreting_yield, spec, steps, &grid, puts)
}

fn lyon_rollback<T: Real>(
    spot: T,
    accreting_yield: T,
    spec: &AccretingLyonSpec,
    steps: usize,
    grid: &CrrGrid,
    puts: [usize; 3],
) -> T {
    let Some(mut row) = tree_row(steps, (T::zero(), T::zero())) else {
        return T::from_f64(f64::NAN);
    };
    let conversion = |n, j| (spot * grid.multiplier(n, j)) * spec.conversion_ratio;
    let principal = |t: f64| T::from_f64(spec.issue_price) * (accreting_yield * t).exp();
    let maturity = principal(spec.maturity_years);
    for (j, pair) in row.iter_mut().enumerate() {
        let shares = conversion(steps, j);
        *pair = if shares.val() >= maturity.val() {
            (shares, T::zero())
        } else {
            (maturity, maturity)
        };
    }
    let df_credit = (-(spec.risk_free_rate + spec.credit_spread) * grid.dt).exp();
    for n in (0..steps).rev() {
        let time = n as f64 * grid.dt;
        let put = n > 0 && puts.contains(&n);
        let accreted = principal(time);
        let callable = time >= spec.call_protection_years;
        let call = accreted * (1.0 + spec.call_premium_over_accreted_pct);
        for j in 0..=n {
            let expected = grid.expected(row[j].0, row[j + 1].0);
            let expected_cash = grid.expected(row[j].1, row[j + 1].1);
            let mut cash = expected_cash * df_credit;
            let mut value = (expected - expected_cash) * grid.df + cash;
            if put && value.val() < accreted.val() {
                value = accreted;
                cash = accreted;
            }
            // On a cash call there is no remaining equity exposure. The
            // holder can still take shares at or above the called value.
            if callable && value.val() > call.val() {
                value = call;
                cash = call;
            }
            let shares = conversion(n, j);
            row[j] = if shares.val() >= value.val() {
                (shares, T::zero())
            } else {
                (value, cash)
            };
        }
    }
    row[0].0
}

/// Price an accreting putable/callable LYON and report its decomposition.
pub fn price_accreting_lyon_convertible(
    spec: &AccretingLyonSpec,
) -> Result<AccretingLyonReport, crate::errors::CcbError> {
    let finite = [
        spec.spot,
        spec.conversion_ratio,
        spec.issue_price,
        spec.accreting_yield,
        spec.maturity_years,
        spec.call_protection_years,
        spec.call_premium_over_accreted_pct,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && all_finite(&spec.put_dates_years);
    if !finite
        || spec.spot <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.issue_price <= 0.0
        || spec.accreting_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.call_protection_years < 0.0
        || spec.call_protection_years > spec.maturity_years
        || spec.call_premium_over_accreted_pct < 0.0
        || spec.credit_spread < 0.0
        || spec.volatility <= 0.0
        || !(8..=2_000).contains(&spec.steps)
        || spec.put_dates_years.iter().any(|value| *value < 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "accreting LYON inputs are outside their finite domain".into(),
        ));
    }

    let grid = CrrGrid::new(
        spec.steps,
        spec.maturity_years,
        spec.volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
    )?;
    let puts = lyon_puts(spec, spec.steps, grid.dt);
    let maturity_accreted_par =
        spec.issue_price * (spec.accreting_yield * spec.maturity_years).exp();
    let straight_accreting_bond_floor = lyon_floor(spec, spec.accreting_yield, [0; 3], grid.dt);
    let putable_bond_floor = lyon_floor(spec, spec.accreting_yield, puts, grid.dt);
    let value = lyon_rollback(
        Dual::<2>::variable(spec.spot, 0),
        Dual::<2>::variable(spec.accreting_yield, 1),
        spec,
        spec.steps,
        &grid,
        puts,
    );
    let total_lyon_price = value.val();
    let delta = value.d[0];
    let accreting_yield_dv01 = 1e-4 * value.d[1];
    let embedded_put_value = putable_bond_floor - straight_accreting_bond_floor;
    let conversion_and_call_option_value = total_lyon_price - putable_bond_floor;
    let initial_parity = spec.conversion_ratio * spec.spot;
    let yield_to_maturity_if_unconverted =
        ql_math::scaled_math::log_ratio(maturity_accreted_par, total_lyon_price)
            / spec.maturity_years;
    let outputs = [
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(AccretingLyonReport {
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    })
}

/// Structural firm-value convertible-bond inputs following the
/// Brennan--Schwartz capital-structure formulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbSpec {
    pub firm_value: f64,
    pub asset_volatility: f64,
    pub asset_payout_yield: f64,
    pub risk_free_rate: f64,
    pub maturity_years: f64,
    pub initial_shares_outstanding: f64,
    pub cb_bonds_outstanding: f64,
    pub cb_par_per_bond: f64,
    pub cb_annual_coupon_per_bond: f64,
    pub conversion_ratio_per_bond: f64,
    pub call_price_per_bond: Option<f64>,
    pub senior_debt_total_face: f64,
    pub bankruptcy_cost_fraction: f64,
    pub steps: usize,
}

/// Structural firm-value convertible-bond valuation and sensitivities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbReport {
    pub per_bond_cb_price: f64,
    pub total_cb_issue_value: f64,
    pub senior_debt_value: f64,
    pub total_equity_value: f64,
    pub implied_stock_price_per_share: f64,
    pub endogenous_dilution_factor: f64,
    /// Straight junior claim with the same issuer call price.
    pub straight_risky_cb_floor_per_bond: f64,
    pub conversion_option_value_per_bond: f64,
    pub risk_neutral_bankruptcy_probability: f64,
    pub firm_asset_delta_per_bond: f64,
    /// The checked report fails when implied equity has zero local asset delta.
    pub implied_stock_delta_per_bond: f64,
}

/// Evaluate the AD-generic CRR firm-value tree. The false branch excludes
/// conversion and call. The reported default probability concerns insolvency
/// at contractual maturity, before any early exercise. Invalid grids yield NaNs.
pub fn eval_bs_firm_tree<T: Real>(
    firm_value: T,
    spec: &BrennanSchwartzFirmCbSpec,
    allow_conversion_and_call: bool,
) -> (T, T, f64) {
    let result = firm_tree(firm_value, spec, allow_conversion_and_call);
    match result {
        Ok(([cb, straight, senior], p, _)) => (
            if allow_conversion_and_call {
                cb
            } else {
                straight
            },
            senior,
            p,
        ),
        Err(_) => (T::from_f64(f64::NAN), T::from_f64(f64::NAN), f64::NAN),
    }
}

// Roll the convertible, the straight comparator and the senior debt together.
// Both junior claims use the same available assets and the same call schedule.
fn firm_tree<T: Real>(
    firm_value: T,
    spec: &BrennanSchwartzFirmCbSpec,
    allow_call: bool,
) -> Result<([T; 3], f64, f64), crate::errors::CcbError> {
    let steps = spec.steps;
    let grid = CrrGrid::new(
        steps,
        spec.maturity_years,
        spec.asset_volatility,
        spec.risk_free_rate,
        spec.asset_payout_yield,
    )?;
    let issue = spec.cb_bonds_outstanding * spec.cb_par_per_bond;
    let face = spec.senior_debt_total_face;
    let coupon = spec.cb_bonds_outstanding * spec.cb_annual_coupon_per_bond * grid.dt;
    let dilution = share_fraction(
        spec.cb_bonds_outstanding,
        spec.conversion_ratio_per_bond,
        spec.initial_shares_outstanding,
    );
    let call = spec
        .call_price_per_bond
        .filter(|_| allow_call)
        .map(|p| spec.cb_bonds_outstanding * p);
    if !all_finite(&[issue, face + issue, issue + coupon, dilution])
        || call.is_some_and(|x| !x.is_finite())
    {
        return Err(crate::errors::CcbError::NonFiniteResult);
    }
    let mut row = tree_row(steps, [T::zero(); 3])
        .ok_or_else(|| crate::errors::CcbError::ResourceLimit("firm tree allocation".into()))?;
    let mut last_default = None;
    let senior_face = T::from_f64(face);
    let promised = T::from_f64(issue + coupon);
    for (j, node) in row.iter_mut().enumerate() {
        let asset = firm_value * grid.multiplier(steps, j);
        if asset.val() < face + issue {
            last_default = Some(j);
            let liquidation = asset * (1. - spec.bankruptcy_cost_fraction);
            let senior = liquidation.min_val(senior_face);
            let junior = (liquidation - senior_face).max_val(T::zero());
            *node = [junior, junior, senior];
        } else {
            let residual = asset - senior_face;
            let straight = residual.min_val(promised);
            *node = [straight.max_val(residual * dilution), straight, senior_face];
        }
    }
    let probability = last_default.map_or(0.0, |j| {
        ql_math::binomial_cdf(j as u64, steps as u64, grid.p)
    });
    for n in (0..steps).rev() {
        for j in 0..=n {
            let [mut cb, mut straight, senior] =
                std::array::from_fn(|k| grid.expected(row[j][k], row[j + 1][k]) * grid.df);
            let residual = (firm_value * grid.multiplier(n, j) - senior).max_val(T::zero());
            let conversion = residual * dilution;
            if n > 0 {
                cb += T::from_f64(coupon);
                straight += T::from_f64(coupon);
            }
            if let Some(call) = call {
                let cap = T::from_f64(call);
                cb = cb.min_val(cap.max_val(conversion));
                straight = straight.min_val(cap);
            }
            row[j] = [
                cb.max_val(conversion).min_val(residual),
                straight.min_val(residual),
                senior,
            ];
        }
    }
    Ok((row[0], probability, dilution))
}

fn share_fraction(bonds: f64, ratio: f64, existing: f64) -> f64 {
    let issued = ql_ad::ScaledJetCoeff::from_f64(bonds) * ratio;
    (issued / (issued + ql_ad::ScaledJetCoeff::from_f64(existing))).to_f64()
}

/// Price a Brennan--Schwartz structural firm-value convertible bond and
/// expose endogenous dilution, decomposition, and AD deltas.
pub fn price_brennan_schwartz_firm_value_cb(
    spec: &BrennanSchwartzFirmCbSpec,
) -> Result<BrennanSchwartzFirmCbReport, crate::errors::CcbError> {
    let finite = [
        spec.firm_value,
        spec.asset_volatility,
        spec.asset_payout_yield,
        spec.risk_free_rate,
        spec.maturity_years,
        spec.initial_shares_outstanding,
        spec.cb_bonds_outstanding,
        spec.cb_par_per_bond,
        spec.cb_annual_coupon_per_bond,
        spec.conversion_ratio_per_bond,
        spec.senior_debt_total_face,
        spec.bankruptcy_cost_fraction,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.firm_value <= 0.0
        || spec.asset_volatility <= 0.0
        || spec.asset_payout_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.initial_shares_outstanding <= 0.0
        || spec.cb_bonds_outstanding <= 0.0
        || spec.cb_par_per_bond <= 0.0
        || spec.cb_annual_coupon_per_bond < 0.0
        || spec.conversion_ratio_per_bond <= 0.0
        || spec.senior_debt_total_face < 0.0
        || !(0.0..=0.95).contains(&spec.bankruptcy_cost_fraction)
        || !(8..=2_000).contains(&spec.steps)
        || spec
            .call_price_per_bond
            .is_some_and(|call| !call.is_finite() || call <= 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "Brennan-Schwartz firm-value inputs are outside their finite domain".into(),
        ));
    }

    let ([convertible, straight, senior], probability, dilution) =
        firm_tree(Dual::<1>::variable(spec.firm_value, 0), spec, true)?;
    let total_cb_issue_value = convertible.val();
    let senior_debt_value = senior.val();
    let total_equity_value = spec.firm_value - senior_debt_value - total_cb_issue_value;
    let implied_stock_price_per_share = total_equity_value / spec.initial_shares_outstanding;
    let firm_asset_delta_per_bond = convertible.d[0] / spec.cb_bonds_outstanding;
    // dCB/dS = (dCB/dV)/(dS/dV). A locally flat equity claim cannot
    // identify a stock delta. Keep every nonzero slope in its own units.
    let equity_delta = 1. - senior.d[0] - convertible.d[0];
    if equity_delta == 0.0 {
        return Err(crate::errors::CcbError::Solver(
            "implied stock delta is undefined for locally flat equity".into(),
        ));
    }
    let implied_stock_delta_per_bond = (ql_ad::ScaledJetCoeff::from_f64(convertible.d[0])
        * spec.initial_shares_outstanding
        / spec.cb_bonds_outstanding
        / equity_delta)
        .to_f64();
    let straight_risky_cb_floor_per_bond = straight.val() / spec.cb_bonds_outstanding;
    let per_bond_cb_price = total_cb_issue_value / spec.cb_bonds_outstanding;
    let conversion_option_value_per_bond = per_bond_cb_price - straight_risky_cb_floor_per_bond;
    let outputs = [
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        probability,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(BrennanSchwartzFirmCbReport {
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        endogenous_dilution_factor: dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        risk_neutral_bankruptcy_probability: probability,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbSpec {
    pub spot_price: f64,
    pub warrant_exercise_price: f64,
    pub warrants_per_100_par_bond: f64,
    pub shares_per_warrant: f64,
    pub existing_shares_outstanding_million: f64,
    pub total_bond_issue_par_million_cny: f64,
    pub bond_maturity_years: f64,
    pub warrant_expiry_years: f64,
    pub bond_annual_coupon_rate: f64,
    pub straight_bond_ytm: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub secondary_bond_market_price_100: f64,
    pub secondary_single_warrant_market_price: f64,
}

impl DetachableWarrantCbSpec {
    /// Seed a hypothetical detachable package, not an inferred warrant contract.
    /// Use the conversion price as exercise price, one share per warrant and
    /// 100/exercise-price warrants per bond. Assume 1,000 million existing shares
    /// and issue par, a 1% coupon, 4% straight yield, 2.5% risk-free rate and no
    /// dividends. The engine floor and option component proxy stripped quotes;
    /// the single-warrant quote has a 0.01 floor. Expiry is at most three years,
    /// and missing equity volatility defaults to 30%.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let warrant_exercise_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let warrants_per_100_par_bond = 100.0 / warrant_exercise_price;
        let spec = Self {
            spot_price: ctx.market.spot,
            warrant_exercise_price,
            warrants_per_100_par_bond,
            shares_per_warrant: 1.0,
            existing_shares_outstanding_million: 1_000.0,
            total_bond_issue_par_million_cny: 1_000.0,
            bond_maturity_years: bridge.remaining_maturity_years,
            warrant_expiry_years: bridge.remaining_maturity_years.min(3.0),
            bond_annual_coupon_rate: 0.01,
            straight_bond_ytm: 0.04,
            risk_free_rate: 0.025,
            dividend_yield: 0.0,
            equity_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            secondary_bond_market_price_100: bridge.engine_bond_floor_per_100,
            secondary_single_warrant_market_price: (bridge.engine_equity_option_value_per_100
                / warrants_per_100_par_bond)
                .max(0.01),
        };
        evaluate_detachable_warrant_cb_and_stripping_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbReport {
    pub stripped_straight_bond_theoretical_value_100: f64,
    pub total_new_shares_if_exercised_million: f64,
    pub galai_schneller_dilution_factor: f64,
    pub undiluted_single_warrant_bs_value: f64,
    pub dilution_adjusted_single_warrant_value: f64,
    pub detached_warrant_package_theoretical_value_100: f64,
    pub combined_theoretical_package_value_100: f64,
    pub combined_secondary_market_package_price_100: f64,
    pub primary_subscription_stripping_profit_100: f64,
    pub implied_bond_credit_spread_bps: f64,
    pub gross_secondary_financing_cash_inflow_million_cny: f64,
}

pub fn evaluate_detachable_warrant_cb_and_stripping_arbitrage(
    spec: &DetachableWarrantCbSpec,
) -> Result<DetachableWarrantCbReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.warrants_per_100_par_bond,
        spec.shares_per_warrant,
        spec.existing_shares_outstanding_million,
        spec.total_bond_issue_par_million_cny,
        spec.bond_maturity_years,
        spec.warrant_expiry_years,
        spec.bond_annual_coupon_rate,
        spec.straight_bond_ytm,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.secondary_bond_market_price_100,
        spec.secondary_single_warrant_market_price,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.warrant_exercise_price <= 0.0
        || spec.warrants_per_100_par_bond <= 0.0
        || spec.shares_per_warrant <= 0.0
        || spec.existing_shares_outstanding_million <= 0.0
        || spec.total_bond_issue_par_million_cny <= 0.0
        || !(0.0 < spec.bond_maturity_years && spec.bond_maturity_years <= 15.0)
        || !(0.0 < spec.warrant_expiry_years
            && spec.warrant_expiry_years <= spec.bond_maturity_years)
        || !(0.0..=0.20).contains(&spec.bond_annual_coupon_rate)
        || !(0.0 < spec.straight_bond_ytm && spec.straight_bond_ytm <= 0.25)
        || !(-0.02..=0.15).contains(&spec.risk_free_rate)
        || !(0.0..=0.15).contains(&spec.dividend_yield)
        || !(0.0 < spec.equity_volatility && spec.equity_volatility <= 2.5)
        || spec.secondary_bond_market_price_100 <= 0.0
        || spec.secondary_single_warrant_market_price <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs are outside their domains".into(),
        ));
    }

    let n_years = spec.bond_maturity_years.ceil() as usize;
    let mut stripped_straight_bond_theoretical_value_100 = 0.0;
    for k in 1..=n_years {
        let t_k = spec.bond_maturity_years - (n_years - k) as f64;
        if t_k > 0.0 {
            stripped_straight_bond_theoretical_value_100 +=
                100.0 * spec.bond_annual_coupon_rate * (-spec.straight_bond_ytm * t_k).exp();
        }
    }
    stripped_straight_bond_theoretical_value_100 +=
        100.0 * (-spec.straight_bond_ytm * spec.bond_maturity_years).exp();

    let total_new_shares_if_exercised_million =
        (ql_ad::ScaledJetCoeff::from_f64(spec.total_bond_issue_par_million_cny)
            * spec.warrants_per_100_par_bond
            * spec.shares_per_warrant
            / 100.)
            .to_f64();
    let galai_schneller_dilution_factor = share_fraction(
        spec.existing_shares_outstanding_million,
        1.,
        total_new_shares_if_exercised_million,
    );
    let call_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.equity_volatility,
        spec.warrant_expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let undiluted_single_warrant_bs_value = spec.shares_per_warrant * call_per_share;
    let dilution_adjusted_single_warrant_value =
        galai_schneller_dilution_factor * undiluted_single_warrant_bs_value;
    let detached_warrant_package_theoretical_value_100 =
        spec.warrants_per_100_par_bond * dilution_adjusted_single_warrant_value;
    let combined_theoretical_package_value_100 = stripped_straight_bond_theoretical_value_100
        + detached_warrant_package_theoretical_value_100;
    let combined_secondary_market_package_price_100 = spec.secondary_bond_market_price_100
        + spec.warrants_per_100_par_bond * spec.secondary_single_warrant_market_price;
    let primary_subscription_stripping_profit_100 =
        combined_secondary_market_package_price_100 - 100.0;
    let implied_bond_credit_spread_bps = 10_000.0 * (spec.straight_bond_ytm - spec.risk_free_rate);
    let gross_secondary_financing_cash_inflow_million_cny =
        total_new_shares_if_exercised_million * spec.warrant_exercise_price;
    let report = DetachableWarrantCbReport {
        stripped_straight_bond_theoretical_value_100,
        total_new_shares_if_exercised_million,
        galai_schneller_dilution_factor,
        undiluted_single_warrant_bs_value,
        dilution_adjusted_single_warrant_value,
        detached_warrant_package_theoretical_value_100,
        combined_theoretical_package_value_100,
        combined_secondary_market_package_price_100,
        primary_subscription_stripping_profit_100,
        implied_bond_credit_spread_bps,
        gross_secondary_financing_cash_inflow_million_cny,
    };
    if [
        report.stripped_straight_bond_theoretical_value_100,
        report.total_new_shares_if_exercised_million,
        report.galai_schneller_dilution_factor,
        report.undiluted_single_warrant_bs_value,
        report.dilution_adjusted_single_warrant_value,
        report.detached_warrant_package_theoretical_value_100,
        report.combined_theoretical_package_value_100,
        report.combined_secondary_market_package_price_100,
        report.primary_subscription_stripping_profit_100,
        report.implied_bond_credit_spread_bps,
        report.gross_secondary_financing_cash_inflow_million_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionSpec {
    pub cb_market_price_100: f64,
    pub pure_bond_floor_100: f64,
    pub current_conversion_parity_100: f64,
    pub post_reset_target_parity_100: f64,
    pub remaining_maturity_years: f64,
    pub time_to_put_window_years: f64,
    pub put_execution_price_100: f64,
    pub risk_free_rate: f64,
    pub stock_volatility: f64,
    pub board_downward_reset_execution_probability: f64,
    pub put_trigger_touch_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionReport {
    pub unadjusted_deep_otm_call_value_100: f64,
    pub post_reset_atm_call_value_100: f64,
    pub full_reset_option_uplift_100: f64,
    pub expected_downward_reset_option_value_100: f64,
    pub discounted_put_floor_100: f64,
    pub conditional_put_protection_value_100: f64,
    pub four_component_theoretical_cb_value_100: f64,
    pub market_implied_total_embedded_optionality_100: f64,
    pub reset_and_put_share_of_total_optionality_ratio: f64,
    pub theoretical_minus_market_mispricing_100: f64,
}

pub fn evaluate_cb_deep_otm_four_component_option_decomposition(
    spec: &CbDeepOtmFourComponentDecompositionSpec,
) -> Result<CbDeepOtmFourComponentDecompositionReport, crate::errors::CcbError> {
    if !spec.cb_market_price_100.is_finite()
        || !(70.0..=160.0).contains(&spec.cb_market_price_100)
        || !spec.pure_bond_floor_100.is_finite()
        || !(60.0..=spec.cb_market_price_100).contains(&spec.pure_bond_floor_100)
        || !spec.current_conversion_parity_100.is_finite()
        || !(20.0..=95.0).contains(&spec.current_conversion_parity_100)
        || !spec.post_reset_target_parity_100.is_finite()
        || spec.post_reset_target_parity_100 <= spec.current_conversion_parity_100
        || spec.post_reset_target_parity_100 > 110.0
        || !spec.remaining_maturity_years.is_finite()
        || !(0.25..=6.0).contains(&spec.remaining_maturity_years)
        || spec.remaining_maturity_years <= 0.25
        || !spec.time_to_put_window_years.is_finite()
        || !(0.0..=spec.remaining_maturity_years).contains(&spec.time_to_put_window_years)
        || spec.time_to_put_window_years <= 0.0
        || !spec.put_execution_price_100.is_finite()
        || !(95.0..=110.0).contains(&spec.put_execution_price_100)
        || !spec.risk_free_rate.is_finite()
        || !(0.0..=0.15).contains(&spec.risk_free_rate)
        || !spec.stock_volatility.is_finite()
        || !(0.05..=1.50).contains(&spec.stock_volatility)
        || spec.stock_volatility <= 0.05
        || !spec.board_downward_reset_execution_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.board_downward_reset_execution_probability)
        || !spec.put_trigger_touch_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.put_trigger_touch_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition inputs violate their finite domains".into(),
        ));
    }

    let call = |parity| {
        ql_vol::black_scholes_price(
            parity,
            spec.pure_bond_floor_100,
            spec.stock_volatility,
            spec.remaining_maturity_years,
            spec.risk_free_rate,
            0.,
            true,
        )
    };
    let unadjusted_deep_otm_call_value_100 = call(spec.current_conversion_parity_100);
    let post_reset_atm_call_value_100 = call(spec.post_reset_target_parity_100);
    let full_reset_option_uplift_100 =
        (post_reset_atm_call_value_100 - unadjusted_deep_otm_call_value_100).max(0.0);
    let expected_downward_reset_option_value_100 =
        spec.board_downward_reset_execution_probability * full_reset_option_uplift_100;
    let discounted_put_floor_100 =
        spec.put_execution_price_100 * (-spec.risk_free_rate * spec.time_to_put_window_years).exp();
    let conditional_put_protection_value_100 = (1.0
        - spec.board_downward_reset_execution_probability)
        * spec.put_trigger_touch_probability
        * (discounted_put_floor_100 - spec.pure_bond_floor_100).max(0.0);
    let four_component_theoretical_cb_value_100 = spec.pure_bond_floor_100
        + unadjusted_deep_otm_call_value_100
        + expected_downward_reset_option_value_100
        + conditional_put_protection_value_100;
    let market_implied_total_embedded_optionality_100 =
        spec.cb_market_price_100 - spec.pure_bond_floor_100;
    let reset_and_put =
        expected_downward_reset_option_value_100 + conditional_put_protection_value_100;
    let total_modeled_optionality = unadjusted_deep_otm_call_value_100 + reset_and_put;
    let reset_and_put_share_of_total_optionality_ratio = if total_modeled_optionality > 0. {
        reset_and_put / total_modeled_optionality
    } else {
        0.
    };
    let theoretical_minus_market_mispricing_100 =
        total_modeled_optionality - market_implied_total_embedded_optionality_100;

    let report = CbDeepOtmFourComponentDecompositionReport {
        unadjusted_deep_otm_call_value_100,
        post_reset_atm_call_value_100,
        full_reset_option_uplift_100,
        expected_downward_reset_option_value_100,
        discounted_put_floor_100,
        conditional_put_protection_value_100,
        four_component_theoretical_cb_value_100,
        market_implied_total_embedded_optionality_100,
        reset_and_put_share_of_total_optionality_ratio,
        theoretical_minus_market_mispricing_100,
    };
    if [
        report.unadjusted_deep_otm_call_value_100,
        report.post_reset_atm_call_value_100,
        report.full_reset_option_uplift_100,
        report.expected_downward_reset_option_value_100,
        report.discounted_put_floor_100,
        report.conditional_put_protection_value_100,
        report.four_component_theoretical_cb_value_100,
        report.market_implied_total_embedded_optionality_100,
        report.reset_and_put_share_of_total_optionality_ratio,
        report.theoretical_minus_market_mispricing_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Sum-of-parts valuation and cash funding assumptions for detachable warrants
/// versus an integrated convertible whose debt is extinguished on conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonSpec {
    pub issue_par_million_yuan: f64,
    pub integrated_cb_bond_floor_per_100: f64,
    pub integrated_cb_embedded_option_per_100: f64,
    pub detachable_pure_bond_fair_value_per_100: f64,
    pub detached_warrant_fair_value_per_100_bond: f64,
    pub warrant_exercise_cash_cap_ratio_of_par: f64,
    pub warrant_in_the_money_exercise_probability: f64,
    pub integrated_cb_conversion_probability: f64,
    pub separate_listing_liquidity_unlock_bps: f64,
}

impl CbWarrantBondVsIntegratedCbComparisonSpec {
    /// Decompose the quoted integrated package against the engine floor.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_par_million_yuan: f64,
        detachable_pure_bond_fair_value_per_100: f64,
        detached_warrant_fair_value_per_100_bond: f64,
        warrant_exercise_cash_cap_ratio_of_par: f64,
        warrant_in_the_money_exercise_probability: f64,
        integrated_cb_conversion_probability: f64,
        separate_listing_liquidity_unlock_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            issue_par_million_yuan,
            integrated_cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 130.0),
            integrated_cb_embedded_option_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 200.0),
            detachable_pure_bond_fair_value_per_100,
            detached_warrant_fair_value_per_100_bond,
            warrant_exercise_cash_cap_ratio_of_par,
            warrant_in_the_money_exercise_probability,
            integrated_cb_conversion_probability,
            separate_listing_liquidity_unlock_bps,
        };
        let _ = evaluate_cb_warrant_bond_vs_integrated_cb_comparison(&candidate)?;
        Ok(candidate)
    }
}

/// Separate-listing valuation uplift, cumulative funding, and surviving debt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonReport {
    pub integrated_cb_theoretical_dirty_price_per_100: f64,
    pub detachable_package_sum_of_parts_per_100: f64,
    pub decoupling_valuation_uplift_per_100: f64,
    pub expected_integrated_cb_retained_capital_million_yuan: f64,
    pub expected_warrant_secondary_cash_inflow_million_yuan: f64,
    pub expected_detachable_total_cumulative_funding_million_yuan: f64,
    pub expected_unconverted_debt_repayment_gap_million_yuan: f64,
    pub favors_detachable_structure_for_valuation: bool,
}

/// Compare valuation and gross cumulative funding without treating warrant
/// exercise proceeds as repayment or cancellation of the separate pure bond.
pub fn evaluate_cb_warrant_bond_vs_integrated_cb_comparison(
    spec: &CbWarrantBondVsIntegratedCbComparisonSpec,
) -> Result<CbWarrantBondVsIntegratedCbComparisonReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.issue_par_million_yuan,
        spec.integrated_cb_bond_floor_per_100,
        spec.integrated_cb_embedded_option_per_100,
        spec.detachable_pure_bond_fair_value_per_100,
        spec.detached_warrant_fair_value_per_100_bond,
        spec.warrant_exercise_cash_cap_ratio_of_par,
        spec.warrant_in_the_money_exercise_probability,
        spec.integrated_cb_conversion_probability,
        spec.separate_listing_liquidity_unlock_bps,
    ];
    let valid = all_finite(&finite_fields)
        && spec.issue_par_million_yuan > 0.0
        && (50.0..=130.0).contains(&spec.integrated_cb_bond_floor_per_100)
        && (0.0..=200.0).contains(&spec.integrated_cb_embedded_option_per_100)
        && (50.0..=130.0).contains(&spec.detachable_pure_bond_fair_value_per_100)
        && (0.0..=200.0).contains(&spec.detached_warrant_fair_value_per_100_bond)
        && spec.warrant_exercise_cash_cap_ratio_of_par > 0.0
        && spec.warrant_exercise_cash_cap_ratio_of_par <= 1.0
        && (0.0..=1.0).contains(&spec.warrant_in_the_money_exercise_probability)
        && (0.0..=1.0).contains(&spec.integrated_cb_conversion_probability)
        && (0.0..=1_000.0).contains(&spec.separate_listing_liquidity_unlock_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB detachable warrant versus integrated comparison input".into(),
        ));
    }
    let integrated_cb_theoretical_dirty_price_per_100 =
        spec.integrated_cb_bond_floor_per_100 + spec.integrated_cb_embedded_option_per_100;
    let detachable_package_sum_of_parts_per_100 = (spec.detachable_pure_bond_fair_value_per_100
        + spec.detached_warrant_fair_value_per_100_bond)
        * (1.0 + spec.separate_listing_liquidity_unlock_bps * 1.0e-4);
    let decoupling_valuation_uplift_per_100 =
        detachable_package_sum_of_parts_per_100 - integrated_cb_theoretical_dirty_price_per_100;
    let expected_integrated_cb_retained_capital_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let expected_warrant_secondary_cash_inflow_million_yuan = spec.issue_par_million_yuan
        * spec.warrant_exercise_cash_cap_ratio_of_par
        * spec.warrant_in_the_money_exercise_probability;
    let expected_detachable_total_cumulative_funding_million_yuan =
        spec.issue_par_million_yuan + expected_warrant_secondary_cash_inflow_million_yuan;
    let expected_unconverted_debt_repayment_gap_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let report = CbWarrantBondVsIntegratedCbComparisonReport {
        integrated_cb_theoretical_dirty_price_per_100,
        detachable_package_sum_of_parts_per_100,
        decoupling_valuation_uplift_per_100,
        expected_integrated_cb_retained_capital_million_yuan,
        expected_warrant_secondary_cash_inflow_million_yuan,
        expected_detachable_total_cumulative_funding_million_yuan,
        expected_unconverted_debt_repayment_gap_million_yuan,
        favors_detachable_structure_for_valuation: decoupling_valuation_uplift_per_100 > 0.0,
    };
    if [
        report.integrated_cb_theoretical_dirty_price_per_100,
        report.detachable_package_sum_of_parts_per_100,
        report.decoupling_valuation_uplift_per_100,
        report.expected_integrated_cb_retained_capital_million_yuan,
        report.expected_warrant_secondary_cash_inflow_million_yuan,
        report.expected_detachable_total_cumulative_funding_million_yuan,
        report.expected_unconverted_debt_repayment_gap_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB detachable warrant versus integrated comparison result is non-finite".into(),
        ));
    }
    Ok(report)
}
