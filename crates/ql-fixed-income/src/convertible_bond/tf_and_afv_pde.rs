//! Core Tsiveriotis–Fernandes (TF) lattice, Ayache–Forsyth–Vetzal (AFV) PDE,
//! step-up convertible lattice, notice-period convertible tree, and shared CRR/TF helpers.

use ql_ad::{Dual, Real};

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleBondSpec<T: Real> {
    pub spot: T,
    pub conversion_ratio: T,
    pub face_value: T,
    pub coupon_rate: T,
    pub coupon_times: Vec<T>,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub credit_spread: T,
    pub vol: T,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
}

fn check_bond<T: Real>(s: &ConvertibleBondSpec<T>) -> Result<(), ConvertibleBondError> {
    if !s.maturity.all_lanes_finite()
        || s.coupon_times.iter().any(|t| !t.all_lanes_finite())
        || !s.spot.all_lanes_finite()
        || s.spot.val() <= 0.0
        || [s.rate, s.div_yield].iter().any(|x| !x.all_lanes_finite())
        || [
            s.face_value,
            s.conversion_ratio,
            s.coupon_rate,
            s.credit_spread,
            s.vol,
        ]
        .into_iter()
        .chain(s.call_price)
        .chain(s.put_price)
        .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
    {
        return Err(ConvertibleBondError::InvalidInput(
            "invalid financial terms",
        ));
    }
    check_coupon_times(s.coupon_times.iter().map(|t| t.val()), s.maturity.val())
}

pub(super) fn check_live_bond<T: Real>(
    s: &ConvertibleBondSpec<T>,
) -> Result<(), ConvertibleBondError> {
    check_bond(s)?;
    if s.maturity.val() == 0. || s.face_value.val() == 0. || s.conversion_ratio.val() == 0. {
        return Err(ConvertibleBondError::InvalidInput(
            "positive maturity, principal and conversion ratio required",
        ));
    }
    Ok(())
}

/// TF lattice with clean call/put strikes; conversion forfeits the current coupon.
/// Refines inadmissible CRR grids; panics if more than 4096 steps are required.
pub fn price_convertible_bond_tf<T: Real>(s: &ConvertibleBondSpec<T>, steps: usize) -> (T, T) {
    try_price_convertible_bond_tf(s, steps).expect("invalid TF convertible")
}

pub fn try_price_convertible_bond_tf<T: Real>(
    s: &ConvertibleBondSpec<T>,
    steps: usize,
) -> Result<(T, T), ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        check_bond(s)?;
        if s.maturity.val() > 0.0 && !(1..=4096).contains(&steps) {
            return Err(ConvertibleBondError::InvalidInput("TF step count"));
        }
        if s.maturity.val() == 0.0 {
            let [value, cash] = tf_redemption(s.conversion_ratio * s.spot, s.face_value);
            if !value.all_lanes_finite() || !cash.all_lanes_finite() {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            return Ok((value, cash));
        }
        let (n, u, d, weights) =
            try_refined_crr_step(s.rate - s.div_yield, s.vol, s.maturity, steps)?;
        let dt = s.maturity / n as f64;
        let (df_rf, df_credit) = tf_step_discounts(s.rate, s.credit_spread, dt);
        let mut u_pows = vec![T::one(); n + 1];
        let mut d_pows = vec![T::one(); n + 1];
        for m in 1..=n {
            u_pows[m] = u_pows[m - 1] * u;
            d_pows[m] = d_pows[m - 1] * d;
        }
        let mut v = vec![T::zero(); n + 1];
        let mut b = v.clone();
        let step_coupons = coupon_step_table(
            s.coupon_times.iter().map(|&time| (time, s.coupon_rate)),
            s.face_value,
            dt,
            n,
        );
        let mut previous = T::zero();
        let coupon_schedule: Vec<_> = s
            .coupon_times
            .iter()
            .filter_map(|&time| {
                if time.val() <= previous.val() {
                    return None;
                }
                let coupon = s.face_value * s.coupon_rate * (time - previous);
                previous = time;
                let k = ((time.val() / dt.val()).round() as usize).clamp(1, n);
                Some((dt * k as f64, coupon))
            })
            .collect();
        let maturity_coupon = step_coupons[n];
        let cash = s.face_value + maturity_coupon;
        for i in 0..=n {
            let spot = s.spot * u_pows[n - i] * d_pows[i];
            let conv = s.conversion_ratio * spot;
            [v[i], b[i]] = tf_terminal(conv, cash, weights.rounded_jump && i > n - i);
        }
        let conv_spot = s.conversion_ratio * s.spot;
        for k in (0..n).rev() {
            let accrued =
                ex_coupon_accrued_interest(dt * k as f64, coupon_schedule.iter().copied());
            let call_dirty = s.call_price.map(|c| c + accrued);
            let put_dirty = s.put_price.map(|q| q + accrued);
            let coupon = if k > 0 { step_coupons[k] } else { T::zero() };
            for i in 0..=k {
                let conv = conv_spot * (u_pows[k - i] * d_pows[i]);
                let mut bb = weights.discounted(b[i], b[i + 1], df_credit);
                let mut val = match weights.mixed_terminal(k + 1 == n, conv, b[i], b[i + 1], || {
                    (-s.credit_spread * dt).exp()
                }) {
                    Some(mixed) => df_rf * mixed,
                    None => weights.discounted(v[i] - b[i], v[i + 1] - b[i + 1], df_rf) + bb,
                };
                if let Some(c) = call_dirty
                    && val.val() > c.val()
                {
                    val = c;
                    bb = c;
                }
                if let Some(q) = put_dirty
                    && val.val() < q.val()
                {
                    val = q;
                    bb = q;
                }
                if k > 0 {
                    val += coupon;
                    bb += coupon;
                }
                if conv.val() > val.val() {
                    val = conv;
                    bb = T::zero();
                }
                v[i] = val;
                b[i] = bb;
            }
        }
        if !v[0].all_lanes_finite() || !b[0].all_lanes_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok((v[0], b[0]))
    })
}
pub fn convertible_bond_greeks_dual4(
    s: &ConvertibleBondSpec<f64>,
    steps: usize,
) -> (f64, [f64; 4]) {
    let d: ConvertibleBondSpec<Dual<4>> = ConvertibleBondSpec {
        spot: Dual::<4>::variable(s.spot, 0),
        conversion_ratio: Dual::from_value(s.conversion_ratio),
        face_value: Dual::from_value(s.face_value),
        coupon_rate: Dual::from_value(s.coupon_rate),
        coupon_times: s
            .coupon_times
            .iter()
            .map(|&x| Dual::from_value(x))
            .collect(),
        maturity: Dual::from_value(s.maturity),
        rate: Dual::variable(s.rate, 2),
        div_yield: Dual::from_value(s.div_yield),
        credit_spread: Dual::variable(s.credit_spread, 3),
        vol: Dual::variable(s.vol, 1),
        call_price: s.call_price.map(Dual::from_value),
        put_price: s.put_price.map(Dual::from_value),
    };
    let (v, _) = price_convertible_bond_tf(&d, steps);
    (v.val, [v.d[0], v.d[1], v.d[2], v.d[3]])
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct AfvConvertibleBondSpec<T: Real = f64> {
    pub spot: T,
    pub conversion_ratio: T,
    pub face_value: T,
    pub coupon_rate: T,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub base_hazard_rate: T,
    pub hazard_equity_elasticity: T,
    pub equity_loss_on_default_eta: T,
    pub bond_recovery_rate: T,
    pub call_price: Option<T>,
    pub soft_call_trigger_spot: Option<T>,
    pub put_price: Option<T>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AfvConvertibleValuation<T: Real> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub local_hazard_rate_spot: T,
}

/// Parameter-dependent factors stay in T so repeated RHS solves retain AD risk.
pub(crate) struct TridiagonalFactors<T: Real> {
    lower: Vec<T>,
    pivots: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> TridiagonalFactors<T> {
    pub(crate) fn new(lower: Vec<T>, pivots: Vec<T>, upper: Vec<T>) -> Self {
        Self::try_new(lower, pivots, upper).expect("singular tridiagonal sweep")
    }

    pub(crate) fn try_new(
        lower: Vec<T>,
        mut pivots: Vec<T>,
        mut upper: Vec<T>,
    ) -> Result<Self, ConvertibleBondError> {
        for i in 0..pivots.len() {
            if i > 0 {
                pivots[i] -= lower[i] * upper[i - 1];
            }
            if !pivots[i].all_lanes_finite() {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            if pivots[i].val().abs() <= 1e-14 {
                return Err(ConvertibleBondError::InvalidInput(
                    "singular tridiagonal sweep",
                ));
            }
            upper[i] /= pivots[i];
        }
        Ok(Self {
            lower,
            pivots,
            upper,
        })
    }

    pub(crate) fn solve(&self, rhs: &mut [T]) {
        for i in 0..rhs.len() {
            rhs[i] = (rhs[i]
                - if i > 0 {
                    self.lower[i] * rhs[i - 1]
                } else {
                    T::zero()
                })
                / self.pivots[i];
        }
        for i in (0..rhs.len().saturating_sub(1)).rev() {
            rhs[i] -= self.upper[i] * rhs[i + 1];
        }
    }
}

// On a smooth terminal branch the AFV source includes the larger of
// recovered cash and post-default shares (Ayache et al., Eq. 4.6).
fn afv_expiry<T: Real>(s: &AfvConvertibleBondSpec<T>, steps: usize) -> AfvConvertibleValuation<T> {
    let (face, t, h) = (s.face_value, s.maturity, s.base_hazard_rate);
    let parity = s.conversion_ratio * s.spot;
    let mut total_price = parity.max_val(face);
    let mut bond_floor = face;
    if t.has_nonzero_derivative_lanes() {
        let surviving = T::one() - s.equity_loss_on_default_eta;
        let post = parity * surviving;
        let recovery = s.bond_recovery_rate * face;
        let zero = T::zero();
        let roll = |cash: T, stock: T, default_cash: T, default_stock: T| {
            let dc = default_cash - cash;
            let ds = default_stock - stock * surviving;
            let slope = face * s.coupon_rate - cash * s.rate - stock * s.div_yield + h * (dc + ds);
            if stock.val() > 0. && slope.val() <= 0. {
                return stock;
            }
            let mut value = cash + stock + slope * t;
            if T::needs_second_order() {
                // Apply the generator again to the stock powers in the slope.
                // n implicit steps give the quadratic coefficient (1 + 1/n)/2.
                let carry = s.rate - s.div_yield + h * s.equity_loss_on_default_eta;
                let growth = |p: T| p * (carry + (p - T::one()) * s.vol * s.vol * 0.5);
                let b = -s.hazard_equity_elasticity;
                let curvature = -(s.rate + h) * slope - stock * s.div_yield * carry
                    + h * (dc * growth(b) + ds * growth(b + T::one()));
                value += curvature * t * t * (0.5 + 0.5 / steps.max(8) as f64);
            }
            value
        };
        bond_floor = roll(face, zero, recovery, zero);
        let capped = s.call_price.is_some_and(|k| k.val() <= parity.val())
            && s.soft_call_trigger_spot
                .is_none_or(|k| s.spot.val() >= k.val());
        total_price = if parity.val() < face.val() {
            if post.val() > recovery.val() {
                roll(face, zero, zero, post)
            } else {
                bond_floor
            }
        } else if parity.val() == face.val() || capped {
            parity
        } else if post.val() > recovery.val() {
            roll(zero, parity, zero, post)
        } else {
            roll(zero, parity, recovery, zero)
        };
    }
    AfvConvertibleValuation {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        local_hazard_rate_spot: h,
    }
}

/// The live PDE smooths exercise over one millionth of par. At expiry
/// the holder receives the larger of redemption and conversion.
pub fn price_convertible_bond_afv_pde<T: Real>(
    spec: &AfvConvertibleBondSpec<T>,
    n_spot_nodes: usize,
    n_time_steps: usize,
) -> AfvConvertibleValuation<T> {
    if spec.maturity.val() == 0. {
        return afv_expiry(spec, n_time_steps);
    }
    let m = (n_spot_nodes.max(15)) | 1;
    let mid = m / 2;
    let nt = n_time_steps.max(8);
    let dt = spec.maturity.max_val(T::zero()) / nt as f64;
    let x_max = 1.6_f64;
    let dx = 2.0 * x_max / (m - 1) as f64;
    let eps = spec.face_value * 1e-6;
    let gap = |a, b| ql_math::scaled_math::hypot(a - b, eps);
    let smooth_max = |a: T, b: T| (a + b + gap(a, b)) * 0.5;
    let smooth_min = |a: T, b: T| (a + b - gap(a, b)) * 0.5;

    let mut spots = Vec::with_capacity(m);
    let mut lambdas = Vec::with_capacity(m);
    for i in 0..m {
        let x_i = -x_max + i as f64 * dx;
        let s_i = spec.spot * x_i.exp();
        let lam_i = spec.base_hazard_rate * (-spec.hazard_equity_elasticity * x_i).exp();
        spots.push(s_i);
        lambdas.push(lam_i);
    }

    let convs: Vec<T> = spots
        .iter()
        .map(|&spot| spec.conversion_ratio * spot)
        .collect();
    let mut u_cb: Vec<_> = convs
        .iter()
        .map(|&v| smooth_max(spec.face_value, v))
        .collect();
    let mut u_bf = vec![spec.face_value; m];
    let coupon_dt = spec.face_value * spec.coupon_rate * dt;
    let active_call_caps: Vec<Option<T>> = spots
        .iter()
        .zip(&convs)
        .map(|(&spot, &conv)| {
            spec.call_price.and_then(|call_p| {
                let trig_ok = spec
                    .soft_call_trigger_spot
                    .map(|tr| spot.val() >= tr.val())
                    .unwrap_or(true);
                trig_ok.then_some(smooth_max(call_p, conv))
            })
        })
        .collect();

    let sig2 = spec.vol * spec.vol;
    let mut l = vec![T::zero(); m];
    let mut d = vec![T::zero(); m];
    let mut u = vec![T::zero(); m];
    let mut def_rhs_cb = vec![T::zero(); m];
    let mut def_rhs_bf = vec![T::zero(); m];
    for i in 0..m {
        let lam = lambdas[i];
        let s_post_def = spots[i] * (T::one() - spec.equity_loss_on_default_eta);
        let rec_debt = spec.bond_recovery_rate * spec.face_value;
        let def_payoff_cb = smooth_max(rec_debt, spec.conversion_ratio * s_post_def);

        if i == 0 || i + 1 == m {
            d[i] = T::one() + (spec.rate + lam) * dt;
        } else {
            // AFV (2003) Eq. 12: risk-neutral drift includes +\lambda(S) \eta for default jump martingale compensation
            let mu_x =
                spec.rate - spec.div_yield + lam * spec.equity_loss_on_default_eta - sig2 * 0.5;
            let a = diffusion_stencil(sig2, mu_x, T::from_f64(dx));
            l[i] = -a[0] * dt;
            u[i] = -a[2] * dt;
            d[i] = T::one() + (spec.rate + lam - a[1]) * dt;
        }
        // Keep the time-step addition order below identical to the original
        // stencil while hoisting the invariant default terms.
        def_rhs_cb[i] = lam * def_payoff_cb * dt;
        def_rhs_bf[i] = lam * rec_debt * dt;
    }
    let factors = TridiagonalFactors::new(l, d, u);
    for _step in 0..nt {
        for i in 0..m {
            u_cb[i] = u_cb[i] + coupon_dt + def_rhs_cb[i];
            u_bf[i] = u_bf[i] + coupon_dt + def_rhs_bf[i];
        }

        factors.solve(&mut u_cb);
        factors.solve(&mut u_bf);

        for i in 0..m {
            let conv = convs[i];
            let mut val = u_cb[i];
            if let Some(call_cap) = active_call_caps[i] {
                val = smooth_min(val, call_cap);
            }
            if let Some(put_p) = spec.put_price {
                val = smooth_max(val, put_p);
            }
            u_cb[i] = smooth_max(val, conv);
        }
    }

    let total_price = u_cb[mid];
    let bond_floor = u_bf[mid];
    AfvConvertibleValuation {
        total_price,
        bond_floor,
        equity_option_value: (total_price - bond_floor).max_val(T::zero()),
        local_hazard_rate_spot: lambdas[mid],
    }
}

/// Generic Chinese-style step-up convertible-bond terms.  Coupon rates are
/// decimal annual rates and coupon times are measured in years from the
/// valuation date.  The generic scalar keeps the tree usable with both plain
/// `f64` and the forward-mode dual numbers supplied by `ql-ad`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepUpConvertibleBondSpec<T: Real> {
    pub spot: T,
    pub conversion_ratio: T,
    pub face_value: T,
    pub coupon_rates: Vec<T>,
    pub coupon_times: Vec<T>,
    pub maturity_redemption_pct: T,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub credit_spread: T,
    pub recovery_rate: T,
    pub vol: T,
    pub call_price: Option<T>,
    pub soft_call_trigger_spot: Option<T>,
    pub put_price: Option<T>,
    pub put_trigger_spot: Option<T>,
    pub reset_trigger_spot: Option<T>,
    pub reset_floor_conversion_price: Option<T>,
    pub dilution_ratio: T,
    pub use_goldman_sachs_discounting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepUpConvertibleValuation<T: Real> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub parity: T,
    pub conversion_probability: T,
}

fn step_up_coupon_cash<T: Real>(spec: &StepUpConvertibleBondSpec<T>, n: usize, dt: T) -> Vec<T> {
    coupon_step_table(
        spec.coupon_times
            .iter()
            .enumerate()
            .filter(|(_, time)| time.val().is_finite())
            .map(|(index, &time)| {
                (
                    time,
                    spec.coupon_rates
                        .get(index)
                        .copied()
                        .or_else(|| spec.coupon_rates.last().copied())
                        .unwrap_or_else(T::zero),
                )
            }),
        spec.face_value,
        dt,
        n,
    )
}

// A reset to the observed spot makes the conversion payoff locally fixed in cash.
fn step_up_conversion<T: Real>(
    spec: &StepUpConvertibleBondSpec<T>,
    spot: T,
    dilution: T,
) -> (T, bool) {
    let base = spec.conversion_ratio.max_val(T::zero());
    if spec
        .reset_trigger_spot
        .is_some_and(|trigger| spot.val() < trigger.val())
    {
        let floor = spec.reset_floor_conversion_price.unwrap_or_else(T::zero);
        let strike = spot.val().max(floor.val());
        if base.val() < spec.face_value.val() / strike {
            // A reset to the observed spot delivers par independently of
            // the share unit. Avoid forming an unbounded share count.
            if spot.val() >= floor.val() {
                return (spec.face_value / dilution, true);
            }
            return (
                ql_math::scaled_math::mul_ratio(spec.face_value, spot, floor) / dilution,
                false,
            );
        }
    }
    (base * (spot / dilution), false)
}

/// Order of the optional rights at a step-up lattice close. By default
/// conversion forfeits the current coupon and a simultaneous call caps a put.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepUpExercisePolicy {
    /// Pay the current coupon even when the holder converts.
    pub coupon_before_conversion: bool,
    /// Give an eligible holder put priority over a simultaneous issuer call.
    pub put_precedes_call: bool,
}

/// Prices a step-up convertible bond on a recombining CRR lattice.
/// Conversion takes place before any coupon due at the same close.
///
/// The rollback keeps a separate debt component and a conversion-probability
/// state.  The former is the Tsiveriotis--Fernandes decomposition; when the
/// Goldman Sachs switch is enabled, the probability-weighted effective rate is
/// used for the full continuation value instead.
/// A simultaneous active call caps the put proceeds. The holder can
/// still convert at the capped node.
/// Refines inadmissible CRR grids; panics if more than 4096 steps are required.
pub fn price_step_up_convertible_bond<T: Real>(
    spec: &StepUpConvertibleBondSpec<T>,
    steps: usize,
) -> StepUpConvertibleValuation<T> {
    step_up_lattice(spec, steps, StepUpExercisePolicy::default())
        .expect("invalid step-up convertible")
}

fn step_up_lattice<T: Real>(
    spec: &StepUpConvertibleBondSpec<T>,
    steps: usize,
    policy: StepUpExercisePolicy,
) -> Result<StepUpConvertibleValuation<T>, ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (n, u, d, weights) =
            try_refined_crr_step(spec.rate - spec.div_yield, spec.vol, spec.maturity, steps)?;
        let dt = spec.maturity / n as f64;
        let dilution = spec
            .dilution_ratio
            .max_val(T::zero())
            .min_val(T::from_f64(0.95));
        let dilution = T::one() + dilution;
        let (parity, fixed) = step_up_conversion(spec, spec.spot, dilution);
        let redemption = spec.face_value * (spec.maturity_redemption_pct / 100.0);
        let recovery = spec.recovery_rate.max_val(T::zero()).min_val(T::one());
        let credit_spread = spec.credit_spread.max_val(T::zero());
        let hazard = credit_spread * (T::one() - recovery);
        if spec.maturity.val() == 0.0 {
            let [mut total_price, mut bond_floor] = tf_redemption(parity, redemption);
            let t = spec.maturity;
            if t.has_nonzero_derivative_lanes() && parity.val() != redemption.val() {
                use ql_math::ou_moments::decay_ratio;
                let risky = spec.rate + hazard;
                let recovery_flow = if spec.use_goldman_sachs_discounting {
                    T::zero()
                } else {
                    spec.face_value * recovery * hazard
                };
                // Sum interval-end recoveries on the same grid as the live tree.
                let recovered = recovery_flow
                    * annuity(risky, t)
                    * (-spec.rate * dt).exp()
                    * decay_ratio(hazard * dt)
                    / decay_ratio(risky * dt);
                let carry = if fixed { spec.rate } else { spec.div_yield };
                let capped = spec.call_price.is_some_and(|k| k.val() <= parity.val())
                    && spec
                        .soft_call_trigger_spot
                        .is_none_or(|k| spec.spot.val() >= k.val());
                if parity.val() < redemption.val() {
                    bond_floor = redemption * (-risky * t).exp() + recovered;
                    total_price = bond_floor;
                } else if !capped && recovery_flow.val() > parity.val() * carry.val() {
                    bond_floor = recovered;
                    total_price = parity * (-carry * t).exp() + recovered;
                }
            }
            return Ok(StepUpConvertibleValuation {
                total_price,
                bond_floor,
                equity_option_value: total_price - bond_floor,
                parity,
                conversion_probability: if parity.val() >= redemption.val() {
                    T::one()
                } else {
                    T::zero()
                },
            });
        }
        let coupons = step_up_coupon_cash(spec, n, dt);
        // An earned coupon is common to both branches. Keep it outside the
        // exercise comparison and discount it on the preceding interval.
        let earned = policy.coupon_before_conversion;
        let terminal_cash = if earned {
            redemption
        } else {
            redemption + coupons[n]
        };

        let u_pows: Vec<T> = (0..=n).map(|m| u.powf(m as f64)).collect();
        let d_pows: Vec<T> = (0..=n).map(|m| d.powf(m as f64)).collect();
        let mut values = vec![T::zero(); n + 1];
        let mut bonds = vec![T::zero(); n + 1];
        let mut probabilities = vec![T::zero(); n + 1];
        for i in 0..=n {
            let node_spot = spec.spot * u_pows[n - i] * d_pows[i];
            let (conversion, _) = step_up_conversion(spec, node_spot, dilution);
            [values[i], bonds[i]] = tf_terminal(
                conversion,
                terminal_cash,
                weights.rounded_jump && i > n - i && spec.reset_trigger_spot.is_none(),
            );
            probabilities[i] = if bonds[i].val() == 0. {
                T::one()
            } else {
                T::zero()
            };
        }

        let risk_free_discount = (-spec.rate * dt).exp();
        let hazard_dt = hazard * dt;
        let survival = (-hazard_dt).exp();
        let credit_discount = risk_free_discount * survival;
        let default_probability = -(-hazard_dt).exp_m1();
        let recovery_cash = risk_free_discount * default_probability * spec.face_value * recovery;
        for k in (0..n).rev() {
            for i in 0..=k {
                let conversion_probability = (weights.p * probabilities[i]
                    + weights.q * probabilities[i + 1])
                    .max_val(T::zero())
                    .min_val(T::one());
                let node_spot = spec.spot * u_pows[k - i] * d_pows[i];
                let (conversion, _) = step_up_conversion(spec, node_spot, dilution);
                let mixed = weights.mixed_terminal(
                    k + 1 == n && spec.reset_trigger_spot.is_none(),
                    conversion,
                    bonds[i],
                    bonds[i + 1],
                    || {
                        if spec.use_goldman_sachs_discounting {
                            T::one()
                        } else {
                            survival
                        }
                    },
                );
                let mut value;
                let mut bond;
                let coupon_discount;
                if spec.use_goldman_sachs_discounting {
                    let effective_rate = conversion_probability * spec.rate
                        + (T::one() - conversion_probability)
                            * (spec.rate + credit_spread * (T::one() - recovery));
                    let discount = (-effective_rate * dt).exp();
                    coupon_discount = discount;
                    value = match mixed {
                        Some(mixed) => discount * mixed,
                        None => weights.discounted(values[i], values[i + 1], discount),
                    };
                    bond = weights.discounted(bonds[i], bonds[i + 1], discount);
                } else {
                    coupon_discount = credit_discount;
                    bond =
                        weights.discounted(bonds[i], bonds[i + 1], credit_discount) + recovery_cash;
                    value = match mixed {
                        Some(mixed) => risk_free_discount * mixed + recovery_cash,
                        None => {
                            weights.discounted(
                                values[i] - bonds[i],
                                values[i + 1] - bonds[i + 1],
                                risk_free_discount,
                            ) + bond
                        }
                    };
                }

                let coupon = if earned {
                    let paid = coupons[k + 1] * coupon_discount;
                    value += paid;
                    bond += paid;
                    T::zero()
                } else {
                    value += coupons[k];
                    bond += coupons[k];
                    coupons[k]
                };
                let call = spec.call_price.filter(|_| {
                    spec.soft_call_trigger_spot
                        .is_none_or(|k| node_spot.val() >= k.val())
                });
                let put = spec.put_price.filter(|_| {
                    spec.put_trigger_spot
                        .is_none_or(|k| node_spot.val() < k.val())
                });
                let ([total, cash], exercise) = ordered_exercise(
                    [value, bond],
                    conversion,
                    call.map(|p| p + coupon),
                    put.map(|p| p + coupon),
                    policy.put_precedes_call,
                );
                values[i] = total;
                bonds[i] = cash;
                probabilities[i] = match exercise {
                    Exercise::Continue => conversion_probability,
                    Exercise::Convert => T::one(),
                    Exercise::Cash => T::zero(),
                };
            }
        }

        let total_price = values[0];
        let bond_floor = bonds[0].max_val(T::zero());
        Ok(StepUpConvertibleValuation {
            total_price,
            bond_floor,
            equity_option_value: (total_price - bond_floor).max_val(T::zero()),
            parity,
            conversion_probability: probabilities[0].max_val(T::zero()).min_val(T::one()),
        })
    })
}

/// Forward-mode sensitivities for the six primary step-up convertible inputs:
/// spot, volatility, rate, credit spread, conversion ratio, and dilution.
pub fn step_up_convertible_greeks_dual6(
    spec: &StepUpConvertibleBondSpec<f64>,
    steps: usize,
) -> (StepUpConvertibleValuation<f64>, [f64; 6]) {
    split_step_up_greeks(
        step_up_dual6_lattice(spec, steps, StepUpExercisePolicy::default())
            .expect("invalid step-up convertible"),
    )
}

/// Checked version of [`step_up_convertible_greeks_dual6`]. CRR grid selection
/// uses the primal inputs and requires 1–4096 steps for live bonds.
/// Dilution must be in `[0, 0.95]`. Derivatives are conditional on the selected grid.
pub fn try_step_up_convertible_greeks_dual6(
    spec: &StepUpConvertibleBondSpec<f64>,
    steps: usize,
) -> Result<(StepUpConvertibleValuation<f64>, [f64; 6]), ConvertibleBondError> {
    try_step_up_convertible_greeks_dual6_with_policy(spec, steps, StepUpExercisePolicy::default())
}

/// Checked step-up price and sensitivities for a specified exercise order.
/// The six seeds match [`step_up_convertible_greeks_dual6`].
pub fn try_step_up_convertible_greeks_dual6_with_policy(
    spec: &StepUpConvertibleBondSpec<f64>,
    steps: usize,
    policy: StepUpExercisePolicy,
) -> Result<(StepUpConvertibleValuation<f64>, [f64; 6]), ConvertibleBondError> {
    check_coupon_times(spec.coupon_times.iter().copied(), spec.maturity)?;
    if spec.maturity > 0. && steps == 0 {
        return Err(ConvertibleBondError::InvalidInput("step-up step count"));
    }
    if !spec.spot.is_finite()
        || spec.spot <= 0.
        || !(0.0..=1.0).contains(&spec.recovery_rate)
        || !(0.0..=0.95).contains(&spec.dilution_ratio)
        || [
            spec.face_value,
            spec.conversion_ratio,
            spec.maturity_redemption_pct,
            spec.credit_spread,
        ]
        .into_iter()
        .chain(spec.coupon_rates.iter().copied())
        .chain(spec.call_price)
        .chain(spec.put_price)
        .chain(spec.soft_call_trigger_spot)
        .chain(spec.put_trigger_spot)
        .chain(spec.reset_trigger_spot)
        .chain(spec.reset_floor_conversion_price)
        .any(|v| !v.is_finite() || v < 0.)
    {
        return Err(ConvertibleBondError::InvalidInput(
            "invalid financial terms",
        ));
    }
    let value = step_up_dual6_lattice(spec, steps, policy)?;
    if ![
        value.total_price,
        value.bond_floor,
        value.equity_option_value,
        value.parity,
        value.conversion_probability,
    ]
    .iter()
    .all(Real::all_lanes_finite)
    {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    Ok(split_step_up_greeks(value))
}

fn step_up_dual6_lattice(
    spec: &StepUpConvertibleBondSpec<f64>,
    steps: usize,
    policy: StepUpExercisePolicy,
) -> Result<StepUpConvertibleValuation<Dual<6>>, ConvertibleBondError> {
    type D = Dual<6>;
    let dual_spec = StepUpConvertibleBondSpec {
        spot: D::variable(spec.spot, 0),
        conversion_ratio: D::variable(spec.conversion_ratio, 4),
        face_value: D::from_value(spec.face_value),
        coupon_rates: spec
            .coupon_rates
            .iter()
            .copied()
            .map(D::from_value)
            .collect(),
        coupon_times: spec
            .coupon_times
            .iter()
            .copied()
            .map(D::from_value)
            .collect(),
        maturity_redemption_pct: D::from_value(spec.maturity_redemption_pct),
        maturity: D::from_value(spec.maturity),
        rate: D::variable(spec.rate, 2),
        div_yield: D::from_value(spec.div_yield),
        credit_spread: D::variable(spec.credit_spread, 3),
        recovery_rate: D::from_value(spec.recovery_rate),
        vol: D::variable(spec.vol, 1),
        call_price: spec.call_price.map(D::from_value),
        soft_call_trigger_spot: spec.soft_call_trigger_spot.map(D::from_value),
        put_price: spec.put_price.map(D::from_value),
        put_trigger_spot: spec.put_trigger_spot.map(D::from_value),
        reset_trigger_spot: spec.reset_trigger_spot.map(D::from_value),
        reset_floor_conversion_price: spec.reset_floor_conversion_price.map(D::from_value),
        dilution_ratio: D::variable(spec.dilution_ratio, 5),
        use_goldman_sachs_discounting: spec.use_goldman_sachs_discounting,
    };
    step_up_lattice(&dual_spec, steps, policy)
}

fn split_step_up_greeks(
    dual_value: StepUpConvertibleValuation<Dual<6>>,
) -> (StepUpConvertibleValuation<f64>, [f64; 6]) {
    let value = StepUpConvertibleValuation {
        total_price: dual_value.total_price.val,
        bond_floor: dual_value.bond_floor.val,
        equity_option_value: dual_value.equity_option_value.val,
        parity: dual_value.parity.val,
        conversion_probability: dual_value.conversion_probability.val,
    };
    (value, dual_value.total_price.d)
}

#[derive(Clone, Copy)]
pub(super) struct CrrWeights<T> {
    pub(super) p: T,
    pub(super) q: T,
    pub(super) split_up: Option<[T; 2]>,
    narrow_factor: Option<T>,
    rounded_jump: bool,
}

impl<T: Real> CrrWeights<T> {
    fn new(carry: T, vol: T, dt: T, p: T) -> Self {
        let h = vol.val() * dt.val().sqrt();
        let split_up = if !p.val().is_normal() && h > 350. {
            // p = exp(c−h) (1−exp(−c−h))/(1−exp(−2h)). Even when p
            // rounds to zero, both half-exponents and the payoff can be finite.
            let h = vol * dt.sqrt();
            let c = carry * dt;
            let half = ((c - h) * 0.5).exp();
            Some([half, half * (-(c + h)).exp_m1() / (-h * 2.).exp_m1()])
        } else {
            None
        };
        Self {
            p,
            q: T::one() - p,
            split_up,
            narrow_factor: (h > 0. && h < 1e-3).then(|| {
                (T::one() + (carry * dt).exp_m1() * 0.5)
                    * (T::one() + (vol * dt.sqrt() * 0.5).tanh())
            }),
            rounded_jump: h > 0. && h.exp() == 1.,
        }
    }

    pub(super) fn validated(carry: T, vol: T, dt: T) -> (T, T, Self) {
        let (u, d, p) = validated_crr_step(carry, vol, dt);
        (u, d, Self::new(carry, vol, dt, p))
    }

    pub(super) fn tf_discount(self, [up, down]: [[T; 2]; 2], coupon: T, rf: T, risky: T) -> [T; 2] {
        let cash = self.discounted(up[1], down[1], risky) + coupon;
        [
            self.discounted(up[0] - up[1], down[0] - down[1], rf) + cash,
            cash,
        ]
    }

    fn discounted(self, up: T, down: T, df: T) -> T {
        if self.split_up.is_some() {
            return self.discounted_slope(up, down, T::one(), T::one(), df);
        }
        df * (self.p * up + self.q * down)
    }

    fn discounted_slope(self, up: T, down: T, u: T, d: T, df: T) -> T {
        if let Some([a, b]) = self.split_up {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            return ql_ad::sum_products(&[
                (one, [a, b, up, u, df]),
                (one, [self.q, down, d, df, T::one()]),
            ]);
        }
        df * (self.p * up * u + self.q * down * d)
    }

    fn mixed_terminal(
        self,
        terminal: bool,
        parity: T,
        up_cash: T,
        down_cash: T,
        survival: impl FnOnce() -> T,
    ) -> Option<T> {
        // When only the up state converts, p*u + q = (1+exp(c))/(1+d).
        // Isolate this factor before adding the cash difference, so near
        // parity the opposing rate slopes of order 1/h never cancel.
        let factor = self.narrow_factor?;
        (terminal && up_cash.val() == 0. && down_cash.val() > 0.)
            .then(|| parity * factor + (down_cash * survival() - parity) * self.q)
    }
}

fn try_refined_crr_step<T: Real>(
    carry: T,
    vol: T,
    maturity: T,
    steps: usize,
) -> Result<(usize, T, T, CrrWeights<T>), ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !carry.all_lanes_finite()
            || !vol.all_lanes_finite()
            || vol.val() < 0.0
            || !maturity.all_lanes_finite()
            || maturity.val() < 0.0
            || steps > 4096
        {
            return Err(ConvertibleBondError::InvalidInput(
                "CRR inputs or grid exceeds 4096 steps",
            ));
        }
        let mut sigma = vol;
        let mut n = steps.max(1);
        // Grid choice is primal. Only the accepted transition belongs on tape.
        let admissible = |n: usize| {
            let dt = maturity.val() / n as f64;
            if vol.val() == 0. || dt == 0. {
                return true;
            }
            let h = vol.val() * dt.sqrt();
            let c = carry.val() * dt;
            let p = ql_math::scaled_math::crr_probability(c, h);
            c.abs() < h && p < 1. && (p > 0. || (p == 0. && h > 350.))
        };
        if !admissible(n) {
            let bound = maturity.val() * (carry.val() / sigma.val()).powi(2);
            if !bound.is_finite() || bound >= 4096.0 {
                // Preserve the legacy deterministic limit only when the tiny
                // volatility admits no stochastic grid within the work bound.
                if vol.val() >= 1e-14 {
                    return Err(ConvertibleBondError::InvalidInput(
                        "CRR refinement exceeds 4096 steps",
                    ));
                }
                sigma = T::zero();
            } else {
                n = n.max((bound.ceil() as usize + 1).min(4096));
                while !admissible(n) && n < 4096 {
                    n += 1;
                }
                if !admissible(n) {
                    return Err(ConvertibleBondError::InvalidInput(
                        "inadmissible CRR probability",
                    ));
                }
            }
        }
        let dt = maturity / n as f64;
        let (u, d, p) = try_crr_step(carry, sigma, dt)?;
        Ok((n, u, d, CrrWeights::new(carry, sigma, dt, p)))
    })
}

// The fixed-step approximations cannot refine an inadmissible CRR grid.
// Recenter two equally likely log moves about the exact forward so their
// mean is exp(carry * dt) and their log variance is vol² * dt.
pub(super) fn fixed_proxy_step<T: Real>(
    carry: T,
    vol: T,
    dt: T,
) -> (impl Fn(T, usize, usize) -> T, T) {
    let c = carry * dt;
    let h = if dt.val() > 0. {
        vol * dt.sqrt()
    } else {
        T::zero()
    };
    let (center, p) = if h.val() > 0. && c.val().abs() <= h.val() {
        (T::zero(), ql_math::scaled_math::crr_probability(c, h))
    } else {
        // log(cosh(h)) = h + log((1 + exp(-2h)) / 2).
        let log_cosh = h + ((-h * 2.).exp_m1() * 0.5).ln_1p();
        (c - log_cosh, T::from_f64(0.5))
    };
    let node = move |spot: T, level: usize, up: usize| {
        let log = center * level as f64 + h * (2. * up as f64 - level as f64);
        if log.val().abs() < 1e-8 {
            spot.mul_add(log.exp_m1(), spot)
        } else {
            spot * log.exp()
        }
    };
    (node, p)
}

pub(super) fn crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
    if vol.val() == 0.0 || dt.val() == 0.0 {
        let growth = (carry * dt).exp();
        return (growth, growth, T::from_f64(0.5));
    }
    let h = vol * dt.sqrt();
    let up = h.exp();
    let down = T::one() / up;
    (
        up,
        down,
        ql_math::scaled_math::crr_probability(carry * dt, h),
    )
}

pub(crate) fn validated_crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
    try_crr_step(carry, vol, dt).expect("invalid CRR grid")
}

pub(crate) fn try_crr_step<T: Real>(
    carry: T,
    vol: T,
    dt: T,
) -> Result<(T, T, T), ConvertibleBondError> {
    let (up, down, p) = crr_step(carry, vol, dt);
    if ![up, down, p].iter().all(Real::all_lanes_finite) || up.val() <= 0. || down.val() <= 0. {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    if !(0.0..=1.0).contains(&p.val())
        || (vol.val() > 0. && (carry.val() * dt.val()).abs() > vol.val() * dt.val().sqrt())
    {
        return Err(ConvertibleBondError::InvalidInput(
            "CRR probability outside [0, 1], refine the time grid",
        ));
    }
    Ok((up, down, p))
}

pub(crate) fn tf_step_discounts<T: Real>(rate: T, spread: T, dt: T) -> (T, T) {
    ((-rate * dt).exp(), (-(rate + spread) * dt).exp())
}

pub(crate) fn coupon_step_table<T: Real>(
    schedule: impl IntoIterator<Item = (T, T)>,
    face: T,
    dt: T,
    steps: usize,
) -> Vec<T> {
    let mut coupons = vec![T::zero(); steps + 1];
    let mut previous = T::zero();
    for (time, rate) in schedule {
        if time.val() > previous.val() {
            let k = ((time.val() / dt.val()).round() as usize).clamp(1, steps);
            coupons[k] += face * rate * (time - previous);
            previous = time;
        }
    }
    coupons
}

/// Linear accrual between payments; zero at inception and on an ex-coupon date.
/// Sorted (payment time, amount) pairs may share a rounded payment date. A coupon
/// due now is excluded: callers add it explicitly after exercise or to both sides.
pub(crate) fn ex_coupon_accrued_interest<T: Real>(
    time: T,
    schedule: impl IntoIterator<Item = (T, T)>,
) -> T {
    if time.val() <= 0.0 {
        return T::zero();
    }
    let mut previous = T::zero();
    let mut next = None;
    let mut accrued = T::zero();
    for (payment, coupon) in schedule {
        if payment.val() <= time.val() {
            previous = payment;
        } else {
            if next.is_some_and(|end| payment.val() > end) {
                break;
            }
            next = Some(payment.val());
            accrued += coupon * (time - previous) / (payment - previous);
        }
    }
    accrued
}

pub(crate) fn check_coupon_times(
    times: impl IntoIterator<Item = f64>,
    maturity: f64,
) -> Result<(), ConvertibleBondError> {
    if !maturity.is_finite() || maturity < 0.0 {
        return Err(ConvertibleBondError::InvalidInput(
            "nonnegative finite maturity required",
        ));
    }
    let mut previous = 0.0;
    for time in times {
        if !time.is_finite() || time <= previous || time > maturity {
            return Err(ConvertibleBondError::InvalidInput(
                "coupon dates must increase within maturity",
            ));
        }
        previous = time;
    }
    Ok(())
}

pub(crate) fn assert_positive<T: Real>(values: impl IntoIterator<Item = T>, message: &str) {
    assert!(
        values
            .into_iter()
            .all(|v| v.val().is_finite() && v.val() > 0.0),
        "{message}"
    );
}

pub(crate) fn assert_nonnegative<T: Real>(values: impl IntoIterator<Item = T>, message: &str) {
    assert!(
        values
            .into_iter()
            .all(|v| v.val().is_finite() && v.val() >= 0.0),
        "{message}"
    );
}

pub(crate) fn assert_finite<T: Real>(values: impl IntoIterator<Item = T>, message: &str) {
    assert!(values.into_iter().all(|v| v.val().is_finite()), "{message}");
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoticePeriodConvertibleSpec<T: Real = f64> {
    pub bond: ConvertibleBondSpec<T>,
    pub notice_period: T,
    pub soft_call_trigger_spot: T,
    /// One known cash dividend, in years from valuation.
    pub dividend_time: Option<T>,
    pub dividend_amount: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoticePeriodConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub european_notice_price: T,
    pub early_conversion_premium: T,
}

fn check_notice_spec<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
) -> Result<(), ConvertibleBondError> {
    let b = &spec.bond;
    check_live_bond(b)?;
    if !spec.soft_call_trigger_spot.all_lanes_finite()
        || spec.soft_call_trigger_spot.val() <= 0.
        || [spec.notice_period, spec.dividend_amount]
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.)
        || match spec.dividend_time {
            Some(t) => !t.all_lanes_finite() || t.val() <= 0. || t.val() >= b.maturity.val(),
            None => spec.dividend_amount.val() != 0.,
        }
    {
        return Err(ConvertibleBondError::InvalidInput(
            "invalid trigger, notice period or dividend",
        ));
    }
    // A cap or exercise decision can mask overflow in the unexercised claim.
    let cash = b.face_value.val() * (1. + b.coupon_rate.val() * b.maturity.val())
        + b.call_price.unwrap_or_else(T::zero).val()
        + b.put_price.unwrap_or_else(T::zero).val();
    if !(cash * (b.rate.val().abs() * b.maturity.val()).exp()).is_finite()
        || !((b.rate.val().abs() + b.credit_spread.val()) * b.maturity.val()).is_finite()
    {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    Ok(())
}

fn notice_conversion<T: Real>(conversion: T, continuation: (T, T), rounded_up: bool) -> (T, T) {
    if conversion.val() > continuation.0.val()
        || (rounded_up && conversion.val() == continuation.0.val())
    {
        (conversion, T::zero())
    } else {
        continuation
    }
}

struct NoticeStep<T> {
    u: T,
    d: T,
    weights: CrrWeights<T>,
    rf: T,
    credit: T,
    survival: T,
}

impl<T: Real> NoticeStep<T> {
    fn new(b: &ConvertibleBondSpec<T>, dt: T) -> Result<Self, ConvertibleBondError> {
        let carry = b.rate - b.div_yield;
        let (u, d, p) = try_crr_step(carry, b.vol, dt)?;
        let weights = CrrWeights::new(carry, b.vol, dt, p);
        let (rf, credit) = tf_step_discounts(b.rate, b.credit_spread, dt);
        let survival = if weights.narrow_factor.is_some() {
            (-b.credit_spread * dt).exp()
        } else {
            T::one()
        };
        Ok(Self {
            u,
            d,
            weights,
            rf,
            credit,
            survival,
        })
    }

    fn discount(&self, up: (T, T), down: (T, T), parity: T, final_step: bool) -> (T, T) {
        let cash = self.weights.discounted(up.1, down.1, self.credit);
        let total = match self
            .weights
            .mixed_terminal(final_step, parity, up.1, down.1, || self.survival)
        {
            Some(mixed) => self.rf * mixed,
            None => {
                cash + self
                    .weights
                    .discounted(up.0 - up.1, down.0 - down.1, self.rf)
            }
        };
        (total, cash)
    }
}

// A notice payoff is piecewise affine in spot. Roll its total/cash coefficients
// back once, rather than solving the same countdown at every main-tree node.
// Cash can jump at a conversion boundary, so retain both affine components.
#[derive(Clone, Copy)]
struct NoticePiece<T: Real> {
    lower: f64,
    coefficients: [T; 4], // total slope/intercept, cash slope/intercept
}

struct NoticeSurface<T: Real> {
    pieces: Vec<NoticePiece<T>>,
}

impl<T: Real> NoticeSurface<T> {
    fn at(&self, spot: T) -> (T, T) {
        let i = self
            .pieces
            .partition_point(|p| p.lower < spot.val())
            .saturating_sub(1);
        let [a, b, c, d] = self.pieces[i].coefficients;
        (a * spot + b, c * spot + d)
    }

    fn coupon_and_conversion(&mut self, coupon: T, ratio: T, american: bool) {
        let mut pieces = Vec::with_capacity(self.pieces.len() + 1);
        let mut previous_converted = false;
        for (i, piece) in self.pieces.iter().enumerate() {
            let [a, b, c, d] = piece.coefficients;
            let b = b + coupon;
            let d = d + coupon;
            let upper = self.pieces.get(i + 1).map(|p| p.lower);
            let slope = a.val() - ratio.val();
            let root = if american && slope != 0.0 {
                Some(-b.val() / slope)
            } else {
                None
            };
            let root =
                root.filter(|r| r.is_finite() && *r > piece.lower && upper.is_none_or(|u| *r < u));
            let boundaries = [Some(piece.lower), root];
            for (j, lower) in boundaries.into_iter().enumerate() {
                let Some(lower) = lower else { continue };
                let end = if j == 0 { root.or(upper) } else { upper };
                let sample = end.map_or(lower * 2.0 + 1.0, |u| (lower + u) * 0.5);
                let converted = american && slope * sample + b.val() < 0.0;
                let coefficients = if converted {
                    [ratio, T::zero(), T::zero(), T::zero()]
                } else {
                    [a, b, c, d]
                };
                // Real equality compares primal values only, not AD tangents.
                // Only merge regions known to be the identical conversion claim.
                if !converted || !previous_converted {
                    pieces.push(NoticePiece {
                        lower,
                        coefficients,
                    });
                }
                previous_converted = converted;
            }
        }
        self.pieces = pieces;
    }

    fn rollback(
        &mut self,
        b: &ConvertibleBondSpec<T>,
        dt: T,
        coupons: &[T],
        american: bool,
    ) -> Result<(), ConvertibleBondError> {
        let NoticeStep {
            u,
            d,
            weights,
            rf,
            credit,
            ..
        } = NoticeStep::new(b, dt)?;
        for &coupon in coupons.iter().rev() {
            let mut boundaries: Vec<_> = self
                .pieces
                .iter()
                .flat_map(|piece| [piece.lower / u.val(), piece.lower / d.val()])
                .collect();
            boundaries.sort_by(f64::total_cmp);
            // Algebraically identical CRR knots can differ by a few ulps after scaling.
            boundaries
                .dedup_by(|a, b| (*a - *b).abs() <= 16.0 * f64::EPSILON * a.abs().max(b.abs()));
            let mut pieces = Vec::with_capacity(boundaries.len());
            let (mut up, mut down) = (0, 0);
            for (i, &lower) in boundaries.iter().enumerate() {
                let sample = boundaries
                    .get(i + 1)
                    .map_or(lower * 2.0 + 1.0, |&hi| (lower + hi) * 0.5);
                while up + 1 < self.pieces.len() && self.pieces[up + 1].lower < sample * u.val() {
                    up += 1;
                }
                while down + 1 < self.pieces.len() && self.pieces[down + 1].lower < sample * d.val()
                {
                    down += 1;
                }
                let [au, bu, cu, du] = self.pieces[up].coefficients;
                let [ad, bd, cd, dd] = self.pieces[down].coefficients;
                let cash_slope = weights.discounted_slope(cu, cd, u, d, credit);
                let cash_intercept = weights.discounted(du, dd, credit);
                pieces.push(NoticePiece {
                    lower,
                    coefficients: [
                        weights.discounted_slope(au - cu, ad - cd, u, d, rf) + cash_slope,
                        weights.discounted(bu - du, bd - dd, rf) + cash_intercept,
                        cash_slope,
                        cash_intercept,
                    ],
                });
            }
            self.pieces = pieces;
            self.coupon_and_conversion(coupon, b.conversion_ratio, american);
        }
        Ok(())
    }
}

fn notice_segment_coupons<T: Real>(
    b: &ConvertibleBondSpec<T>,
    start: T,
    end: T,
    steps: usize,
) -> Vec<T> {
    let dt = (end.val() - start.val()) / steps as f64;
    let mut coupons = vec![T::zero(); steps + 1];
    let mut previous = T::zero();
    for &time in &b.coupon_times {
        if time.val() > start.val() && time.val() <= end.val() {
            let k = (((time.val() - start.val()) / dt).round() as usize).clamp(1, steps);
            coupons[k] += b.face_value * b.coupon_rate * (time - previous);
        }
        previous = time;
    }
    coupons
}

fn notice_surface<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    start: T,
    end: T,
    duration: T,
    steps: usize,
    american: bool,
) -> Result<NoticeSurface<T>, ConvertibleBondError> {
    let b = &spec.bond;
    let call = b.call_price.expect("notice requires a call price");
    let split = spec
        .dividend_time
        .filter(|t| t.val() > start.val() && t.val() <= end.val());
    let stop = split.unwrap_or(end);
    let mut surface = if split.is_some() {
        let mut after = notice_surface(spec, stop, end, end - stop, steps, american)?;
        let at_zero = after.at(T::zero());
        for piece in &mut after.pieces {
            piece.lower += spec.dividend_amount.val();
            piece.coefficients[1] -= piece.coefficients[0] * spec.dividend_amount;
            piece.coefficients[3] -= piece.coefficients[2] * spec.dividend_amount;
        }
        if spec.dividend_amount.val() > 0.0 {
            after.pieces.insert(
                0,
                NoticePiece {
                    lower: 0.,
                    coefficients: [T::zero(), at_zero.0, T::zero(), at_zero.1],
                },
            );
        }
        after
    } else {
        NoticeSurface {
            pieces: vec![NoticePiece {
                lower: 0.,
                coefficients: [T::zero(), call, T::zero(), call],
            }],
        }
    };
    if duration.val() == 0. {
        surface.coupon_and_conversion(T::zero(), b.conversion_ratio, true);
        return Ok(surface);
    }
    let coupons = notice_segment_coupons(b, start, stop, steps);
    surface.coupon_and_conversion(
        coupons[steps],
        b.conversion_ratio,
        american || split.is_none(),
    );
    // Use the supplied duration directly on an unsplit window: identical full
    // notices must have identical countdown kernels despite time subtraction noise.
    let length = if split.is_some() {
        stop - start
    } else {
        duration
    };
    surface.rollback(b, length / steps as f64, &coupons[..steps], american)?;
    Ok(surface)
}

enum NoticeQuote<T: Real> {
    Surface(NoticeSurface<T>),
    Single { step: NoticeStep<T>, cash: T },
}

impl<T: Real> NoticeQuote<T> {
    fn at(&self, spot: T, parity: T) -> (T, T) {
        match self {
            Self::Surface(surface) => surface.at(spot),
            Self::Single { step, cash } => {
                let redemption = (*cash, *cash);
                let up = notice_conversion(parity * step.u, redemption, step.weights.rounded_jump);
                let down = notice_conversion(parity * step.d, redemption, false);
                step.discount(up, down, parity, true)
            }
        }
    }
}

type NoticeCache<T> = std::collections::BTreeMap<Vec<u64>, NoticeQuote<T>>;

fn cached_notice_surface<'a, T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    time: T,
    steps: usize,
    american: bool,
    cache: &'a mut NoticeCache<T>,
) -> Result<&'a NoticeQuote<T>, ConvertibleBondError> {
    use std::collections::btree_map::Entry;
    let remaining = spec.bond.maturity - time;
    let duration = spec.notice_period.min_val(remaining);
    // A window cut off by maturity ends exactly there. Reconstructing the
    // endpoint as time + (maturity - time) can exclude the last coupon.
    let end = if remaining.val() < spec.notice_period.val() {
        spec.bond.maturity
    } else {
        time + duration
    };
    let split = spec
        .dividend_time
        .filter(|t| t.val() > time.val() && t.val() <= end.val());
    let mut key = vec![
        duration.val().to_bits(),
        u64::from(remaining.val() < spec.notice_period.val()),
        split.map_or(0, |t| (t.val() - time.val()).to_bits()),
    ];
    for (start, stop) in [(time, split.unwrap_or(end))]
        .into_iter()
        .chain(split.map(|t| (t, end)))
    {
        // Key coupon provenance, not cash values: two zero coupons can carry
        // different AD tangents and must not share a countdown surface.
        key.push(u64::MAX);
        let dt = (stop.val() - start.val()) / steps as f64;
        for (i, &coupon_time) in spec.bond.coupon_times.iter().enumerate() {
            if coupon_time.val() > start.val() && coupon_time.val() <= stop.val() {
                let step =
                    (((coupon_time.val() - start.val()) / dt).round() as usize).clamp(1, steps);
                key.extend([i as u64, step as u64]);
            }
        }
    }
    Ok(match cache.entry(key) {
        Entry::Occupied(entry) => entry.into_mut(),
        // One jump needs no interpolated surface. Its two conversion
        // thresholds can even round to the same spot.
        Entry::Vacant(entry) if steps == 1 && split.is_none() && duration.val() > 0. => {
            let b = &spec.bond;
            let coupon = notice_segment_coupons(b, time, end, steps)[1];
            entry.insert(NoticeQuote::Single {
                step: NoticeStep::new(b, duration)?,
                cash: b.call_price.expect("notice requires a call price") + coupon,
            })
        }
        Entry::Vacant(entry) => entry.insert(NoticeQuote::Surface(notice_surface(
            spec, time, end, duration, steps, american,
        )?)),
    })
}

fn notice_main<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    spot: T,
    start: T,
    main_steps: usize,
    notice_steps: usize,
    american_notice: bool,
    cache: &mut NoticeCache<T>,
) -> Result<(T, T), ConvertibleBondError> {
    let b = &spec.bond;
    let split = spec.dividend_time.filter(|t| t.val() > start.val());
    let end = split.unwrap_or(b.maturity);
    let steps = (((end.val() - start.val()) / b.maturity.val()) * main_steps as f64)
        .ceil()
        .max(1.0) as usize;
    let dt = (end - start) / steps as f64;
    let step = NoticeStep::new(b, dt)?;
    let coupons = notice_segment_coupons(b, start, end, steps);
    let powers: Vec<_> = (0..=steps)
        .map(|k| (step.u.powf(k as f64), step.d.powf(k as f64)))
        .collect();
    let stock = |k: usize, j: usize| spot * powers[k - j].0 * powers[j].1;
    let mut values = Vec::with_capacity(steps + 1);
    for j in 0..=steps {
        let s = stock(steps, j);
        if !s.all_lanes_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        let (total, cash) = if split.is_some() {
            notice_main(
                spec,
                (s - spec.dividend_amount).max_val(T::zero()),
                end,
                main_steps,
                notice_steps,
                american_notice,
                cache,
            )?
        } else {
            (b.face_value, b.face_value)
        };
        let value = notice_conversion(
            s * b.conversion_ratio,
            (total + coupons[steps], cash + coupons[steps]),
            split.is_none() && step.weights.rounded_jump && j < steps - j,
        );
        if !value.0.all_lanes_finite() || !value.1.all_lanes_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        values.push(value);
    }
    for k in (0..steps).rev() {
        // The all-up node has the highest stock. Borrow one surface for the
        // entire date only when a call can be triggered.
        let trigger = spec.soft_call_trigger_spot.val();
        let surface = if b.call_price.is_some() && spot.val() * powers[k].0.val() >= trigger {
            Some(cached_notice_surface(
                spec,
                start + dt * k as f64,
                notice_steps,
                american_notice,
                cache,
            )?)
        } else {
            None
        };
        for j in 0..=k {
            let s = stock(k, j);
            let parity = s * b.conversion_ratio;
            let (total, cash) = step.discount(
                values[j],
                values[j + 1],
                parity,
                split.is_none() && k + 1 == steps,
            );
            let mut value = (total + coupons[k], cash + coupons[k]);
            if let Some(surface) = surface.filter(|_| s.val() >= trigger) {
                let ceiling = surface.at(s, parity);
                if !ceiling.0.all_lanes_finite() || !ceiling.1.all_lanes_finite() {
                    return Err(ConvertibleBondError::NonFiniteValue);
                }
                if ceiling.0.val() < value.0.val() {
                    value = ceiling;
                }
            }
            if let Some(put) = b.put_price.filter(|put| put.val() > value.0.val()) {
                value = (put, put);
            }
            let value = notice_conversion(parity, value, false);
            if !value.0.all_lanes_finite() || !value.1.all_lanes_finite() {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            values[j] = value;
        }
    }
    Ok(values[0])
}

/// Price only the American notice contract, without the European diagnostic solve.
pub fn price_convertible_bond_with_notice<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    main_steps: usize,
    notice_substeps: usize,
) -> (T, T) {
    try_price_convertible_bond_with_notice(spec, main_steps, notice_substeps)
        .expect("invalid notice-period convertible")
}

/// Checked notice-period pricing. Both grids must admit CRR probabilities in [0, 1].
pub fn try_price_convertible_bond_with_notice<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    main_steps: usize,
    notice_substeps: usize,
) -> Result<(T, T), ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        check_notice_spec(spec)?;
        if main_steps == 0
            || notice_substeps == 0
            || std::alloc::Layout::array::<(T, T)>(
                main_steps.max(notice_substeps).saturating_add(1),
            )
            .is_err()
        {
            return Err(ConvertibleBondError::InvalidInput(
                "invalid notice grid size",
            ));
        }
        notice_main(
            spec,
            spec.bond.spot,
            T::zero(),
            main_steps,
            notice_substeps,
            true,
            &mut NoticeCache::default(),
        )
    })
}

/// American notice-period conversion tree with an exact-date cash-dividend jump.
/// Segment trees recombine; the dividend creates separate continuation subtrees.
/// Panics on invalid terms or a time grid admitting CRR arbitrage.
pub fn price_convertible_bond_with_notice_shout<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    main_steps: usize,
    notice_substeps: usize,
) -> NoticePeriodConvertibleReport<T> {
    let (total_price, bond_floor) =
        price_convertible_bond_with_notice(spec, main_steps, notice_substeps);
    let european_notice_price = notice_main(
        spec,
        spec.bond.spot,
        T::zero(),
        main_steps,
        notice_substeps,
        false,
        &mut NoticeCache::default(),
    )
    .expect("invalid European notice lattice")
    .0;
    NoticePeriodConvertibleReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        european_notice_price,
        early_conversion_premium: total_price - european_notice_price,
    }
}

enum Exercise {
    Continue,
    Cash,
    Convert,
}

fn ordered_exercise<T: Real>(
    value: [T; 2],
    conversion: T,
    call: Option<T>,
    put: Option<T>,
    put_precedes_call: bool,
) -> ([T; 2], Exercise) {
    // Prices here are dirty. Apply the senior right last.
    let apply_put = |outcome: ([T; 2], Exercise)| {
        if let Some(price) = put.filter(|p| p.val() > outcome.0[0].val()) {
            ([price; 2], Exercise::Cash)
        } else {
            outcome
        }
    };
    let mut outcome = (value, Exercise::Continue);
    if !put_precedes_call {
        outcome = apply_put(outcome);
    }
    if let Some(price) = call {
        let called = tf_redemption(conversion, price);
        if outcome.0[0].val() > called[0].val() {
            outcome = (
                called,
                if conversion.val() >= price.val() {
                    Exercise::Convert
                } else {
                    Exercise::Cash
                },
            );
        }
    }
    if put_precedes_call {
        outcome = apply_put(outcome);
    }
    if conversion.val() > outcome.0[0].val() {
        ([conversion, T::zero()], Exercise::Convert)
    } else {
        outcome
    }
}

pub(super) fn tf_exercise<T: Real>(
    value: [T; 2],
    conversion: T,
    call_price: Option<T>,
    put_price: Option<T>,
) -> [T; 2] {
    ordered_exercise(value, conversion, call_price, put_price, true).0
}

pub(super) fn tf_redemption<T: Real>(conversion: T, redemption: T) -> [T; 2] {
    if conversion.val() >= redemption.val() {
        [conversion, T::zero()]
    } else {
        [redemption; 2]
    }
}

pub(super) fn tf_terminal<T: Real>(conversion: T, cash: T, rounded_down: bool) -> [T; 2] {
    // A nonzero log jump can round both stock multipliers to one.
    // Below parity the down claim is still cash.
    if rounded_down && conversion.val() == cash.val() && cash.val() > 0. {
        [cash; 2]
    } else {
        tf_redemption(conversion, cash)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConvertibleBondError {
    #[error("invalid convertible input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite convertible coefficients or value")]
    NonFiniteValue,
}

// Integral of exp(-rate * t), with its AD derivative intact at rate = 0.
pub(crate) fn annuity<T: Real>(rate: T, time: T) -> T {
    time * ql_math::ou_moments::decay_ratio(rate * time)
}

// Central drift where monotone, otherwise an upwind generator.
pub(crate) fn diffusion_stencil<T: Real>(variance: T, drift: T, spacing: T) -> [T; 3] {
    let diffusion = variance / (spacing * spacing) * 0.5;
    let wind = drift / spacing;
    let (lo, hi) = if diffusion.val() >= wind.val().abs() * 0.5 {
        (diffusion - wind * 0.5, diffusion + wind * 0.5)
    } else {
        (
            diffusion + (-wind).max_val(T::zero()),
            diffusion + wind.max_val(T::zero()),
        )
    };
    [lo, -lo - hi, hi]
}
