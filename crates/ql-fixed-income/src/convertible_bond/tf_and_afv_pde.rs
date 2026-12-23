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
        let (n, u, d, p) = try_refined_crr_step(s.rate - s.div_yield, s.vol, s.maturity, steps)?;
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
                let k = ((time / dt).val().round() as usize).clamp(1, n);
                Some((dt * k as f64, coupon))
            })
            .collect();
        let maturity_coupon = step_coupons[n];
        let cash = s.face_value + maturity_coupon;
        for i in 0..=n {
            let spot = s.spot * u_pows[n - i] * d_pows[i];
            let conv = s.conversion_ratio * spot;
            v[i] = conv.max_val(cash);
            b[i] = if conv.val() >= cash.val() {
                T::zero()
            } else {
                cash
            };
        }
        let one_minus_p = T::one() - p;
        let conv_spot = s.conversion_ratio * s.spot;
        for k in (0..n).rev() {
            let accrued =
                ex_coupon_accrued_interest(dt * k as f64, coupon_schedule.iter().copied());
            let call_dirty = s.call_price.map(|c| c + accrued);
            let put_dirty = s.put_price.map(|q| q + accrued);
            let coupon = if k > 0 { step_coupons[k] } else { T::zero() };
            for i in 0..=k {
                let ev = p * v[i] + one_minus_p * v[i + 1];
                let eb = p * b[i] + one_minus_p * b[i + 1];
                let mut bb = df_credit * eb;
                let mut val = df_rf * (ev - eb) + bb;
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
                let conv = conv_spot * (u_pows[k - i] * d_pows[i]);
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

pub fn price_convertible_bond_afv_pde<T: Real>(
    spec: &AfvConvertibleBondSpec<T>,
    n_spot_nodes: usize,
    n_time_steps: usize,
) -> AfvConvertibleValuation<T> {
    let m = (n_spot_nodes.max(15)) | 1;
    let mid = m / 2;
    let nt = n_time_steps.max(8);
    let dt = spec.maturity.max_val(T::from_f64(1e-6)) / nt as f64;
    let x_max = 1.6_f64;
    let dx = 2.0 * x_max / (m - 1) as f64;
    let eps = T::from_f64(1e-4);
    let eps2 = eps * eps;
    let smooth_max = |a: T, b: T| crate::smooth_max(a, b, eps2);
    let smooth_min = |a: T, b: T| crate::smooth_min(a, b, eps2);

    let mut spots = Vec::with_capacity(m);
    let mut lambdas = Vec::with_capacity(m);
    for i in 0..m {
        let x_i = -x_max + i as f64 * dx;
        let s_i = spec.spot * x_i.exp();
        let lam_i = spec.base_hazard_rate * (-spec.hazard_equity_elasticity * x_i).exp();
        spots.push(s_i);
        lambdas.push(lam_i);
    }

    let mut u_cb = vec![T::zero(); m];
    let mut u_bf = vec![T::zero(); m];
    let coupon_dt = spec.face_value * spec.coupon_rate * dt;
    for i in 0..m {
        let conv = spec.conversion_ratio * spots[i];
        let redemption = spec.face_value;
        u_cb[i] = smooth_max(redemption, conv);
        u_bf[i] = redemption;
    }
    let convs: Vec<T> = spots
        .iter()
        .map(|&spot| spec.conversion_ratio * spot)
        .collect();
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
    let mut rhs_cb = vec![T::zero(); m];
    let mut rhs_bf = vec![T::zero(); m];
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
            rhs_cb[i] = u_cb[i] + coupon_dt + def_rhs_cb[i];
            rhs_bf[i] = u_bf[i] + coupon_dt + def_rhs_bf[i];
        }

        factors.solve(&mut rhs_cb);
        u_cb.copy_from_slice(&rhs_cb);
        factors.solve(&mut rhs_bf);
        u_bf.copy_from_slice(&rhs_bf);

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

fn step_up_effective_ratio<T: Real>(spec: &StepUpConvertibleBondSpec<T>, spot: T) -> T {
    let base = spec.conversion_ratio.max_val(T::zero());
    let Some(trigger) = spec.reset_trigger_spot else {
        return base;
    };
    if spot.val() >= trigger.val() {
        return base;
    }
    let floor = spec
        .reset_floor_conversion_price
        .unwrap_or_else(T::zero)
        .max_val(T::from_f64(1e-12));
    let reset_ratio = spec.face_value / spot.max_val(floor);
    base.max_val(reset_ratio)
}

/// Prices a step-up convertible bond on a recombining CRR lattice.
///
/// The rollback keeps a separate debt component and a conversion-probability
/// state.  The former is the Tsiveriotis--Fernandes decomposition; when the
/// Goldman Sachs switch is enabled, the probability-weighted effective rate is
/// used for the full continuation value instead.
/// Refines inadmissible CRR grids; panics if more than 4096 steps are required.
pub fn price_step_up_convertible_bond<T: Real>(
    spec: &StepUpConvertibleBondSpec<T>,
    steps: usize,
) -> StepUpConvertibleValuation<T> {
    assert!(
        spec.maturity.val().is_finite() && spec.maturity.val() >= 0.0,
        "finite nonnegative maturity required"
    );
    let maturity = spec.maturity.max_val(T::from_f64(1e-8));
    let (n, u, d, probability) =
        refined_crr_step(spec.rate - spec.div_yield, spec.vol, maturity, steps);
    let dt = maturity / n as f64;

    let dilution = spec
        .dilution_ratio
        .max_val(T::zero())
        .min_val(T::from_f64(0.95));
    let diluted_spot = |spot: T| spot / (T::one() + dilution);
    let coupons = step_up_coupon_cash(spec, n, dt);
    let maturity_coupon = coupons[n];
    let redemption = spec.face_value * (spec.maturity_redemption_pct / 100.0);
    let recovery_floor = spec.face_value * spec.recovery_rate.max_val(T::zero()).min_val(T::one());
    let terminal_cash = (redemption + maturity_coupon).max_val(recovery_floor);

    let u_pows: Vec<T> = (0..=n).map(|m| u.powf(m as f64)).collect();
    let d_pows: Vec<T> = (0..=n).map(|m| d.powf(m as f64)).collect();
    let mut values = vec![T::zero(); n + 1];
    let mut bonds = vec![T::zero(); n + 1];
    let mut probabilities = vec![T::zero(); n + 1];
    for i in 0..=n {
        let node_spot = spec.spot * u_pows[n - i] * d_pows[i];
        let ratio = step_up_effective_ratio(spec, node_spot);
        let conversion = ratio * diluted_spot(node_spot);
        let converted = conversion.val() >= terminal_cash.val();
        values[i] = conversion.max_val(terminal_cash);
        bonds[i] = if converted { T::zero() } else { terminal_cash };
        probabilities[i] = if converted { T::one() } else { T::zero() };
    }

    let one_minus_p = T::one() - probability;
    let credit_spread = spec.credit_spread.max_val(T::zero());
    let recovery = spec.recovery_rate.max_val(T::zero()).min_val(T::one());
    let risk_free_discount = (-spec.rate * dt).exp();
    let hazard_dt = credit_spread * (T::one() - recovery) * dt;
    let survival = (-hazard_dt).exp();
    let credit_discount = risk_free_discount * survival;
    let default_probability = -(-hazard_dt).exp_m1();
    let recovery_cash = risk_free_discount * default_probability * spec.face_value * recovery;
    for k in (0..n).rev() {
        for i in 0..=k {
            let continuation = probability * values[i] + one_minus_p * values[i + 1];
            let bond_continuation = probability * bonds[i] + one_minus_p * bonds[i + 1];
            let conversion_probability = (probability * probabilities[i]
                + one_minus_p * probabilities[i + 1])
                .max_val(T::zero())
                .min_val(T::one());
            let mut value;
            let mut bond;
            if spec.use_goldman_sachs_discounting {
                let effective_rate = conversion_probability * spec.rate
                    + (T::one() - conversion_probability)
                        * (spec.rate + credit_spread * (T::one() - recovery));
                let discount = (-effective_rate * dt).exp();
                value = discount * continuation;
                bond = discount * bond_continuation;
            } else {
                bond = credit_discount * bond_continuation + recovery_cash;
                value = risk_free_discount * (continuation - bond_continuation) + bond;
            }

            let node_spot = spec.spot * u_pows[k - i] * d_pows[i];
            let ratio = step_up_effective_ratio(spec, node_spot);
            let conversion = ratio * diluted_spot(node_spot);
            let mut node_conversion_probability = conversion_probability;
            let coupon = coupons[k];
            value += coupon;
            bond += coupon;
            let put_active = spec
                .put_trigger_spot
                .is_none_or(|trigger| node_spot.val() < trigger.val());
            if let Some(put_price) = spec
                .put_price
                .filter(|_| put_active)
                .filter(|put_price| value.val() < (*put_price + coupon).val())
            {
                value = put_price + coupon;
                bond = value;
                // A holder put terminates the equity leg.
                node_conversion_probability = T::zero();
            }
            let call_active = spec
                .soft_call_trigger_spot
                .is_none_or(|trigger| node_spot.val() >= trigger.val());
            if let Some(call_price) = spec.call_price.filter(|_| call_active) {
                let cash_call = call_price + coupon;
                let ceiling = cash_call.max_val(conversion);
                if value.val() > ceiling.val() {
                    value = ceiling;
                    let forced_conversion = conversion.val() >= cash_call.val();
                    bond = if forced_conversion {
                        T::zero()
                    } else {
                        ceiling
                    };
                    node_conversion_probability = if forced_conversion {
                        T::one()
                    } else {
                        T::zero()
                    };
                }
            }
            if conversion.val() > value.val() {
                value = conversion;
                bond = T::zero();
                node_conversion_probability = T::one();
            }
            values[i] = value;
            bonds[i] = bond;
            probabilities[i] = node_conversion_probability;
        }
    }

    let root_spot = spec.spot;
    let root_ratio = step_up_effective_ratio(spec, root_spot);
    let parity = root_ratio * diluted_spot(root_spot);
    let total_price = values[0];
    let bond_floor = bonds[0].max_val(T::zero());
    StepUpConvertibleValuation {
        total_price,
        bond_floor,
        equity_option_value: (total_price - bond_floor).max_val(T::zero()),
        parity,
        conversion_probability: probabilities[0].max_val(T::zero()).min_val(T::one()),
    }
}

/// Forward-mode sensitivities for the six primary step-up convertible inputs:
/// spot, volatility, rate, credit spread, conversion ratio, and dilution.
pub fn step_up_convertible_greeks_dual6(
    spec: &StepUpConvertibleBondSpec<f64>,
    steps: usize,
) -> (StepUpConvertibleValuation<f64>, [f64; 6]) {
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
    let dual_value = price_step_up_convertible_bond(&dual_spec, steps);
    let value = StepUpConvertibleValuation {
        total_price: dual_value.total_price.val,
        bond_floor: dual_value.bond_floor.val,
        equity_option_value: dual_value.equity_option_value.val,
        parity: dual_value.parity.val,
        conversion_probability: dual_value.conversion_probability.val,
    };
    (
        value,
        [
            dual_value.total_price.d[0],
            dual_value.total_price.d[1],
            dual_value.total_price.d[2],
            dual_value.total_price.d[3],
            dual_value.total_price.d[4],
            dual_value.total_price.d[5],
        ],
    )
}

// Grid selection uses primal inputs; derivatives are conditional on this grid.
fn refined_crr_step<T: Real>(carry: T, vol: T, maturity: T, steps: usize) -> (usize, T, T, T) {
    try_refined_crr_step(carry, vol, maturity, steps).expect("invalid CRR grid")
}

fn try_refined_crr_step<T: Real>(
    carry: T,
    vol: T,
    maturity: T,
    steps: usize,
) -> Result<(usize, T, T, T), ConvertibleBondError> {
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
        let sigma = if vol.val().abs() < 1e-14 {
            T::zero()
        } else {
            vol
        };
        let mut n = steps.max(1);
        let admissible = |p: T| p.all_lanes_finite() && p.val() > 0.0 && p.val() < 1.0;
        let mut step = crr_step(carry, sigma, maturity / n as f64);
        if !admissible(step.2) {
            let required = (maturity.val() * (carry.val() / sigma.val()).powi(2)).ceil();
            if !required.is_finite() || required >= 4096.0 {
                return Err(ConvertibleBondError::InvalidInput(
                    "CRR refinement exceeds 4096 steps",
                ));
            }
            n = n.max(required as usize + 1);
            step = crr_step(carry, sigma, maturity / n as f64);
            // Roundoff can put the sufficient mathematical bound on an endpoint.
            while !admissible(step.2) && n < 4096 {
                n += 1;
                step = crr_step(carry, sigma, maturity / n as f64);
            }
            if !admissible(step.2) {
                return Err(ConvertibleBondError::InvalidInput(
                    "inadmissible CRR probability",
                ));
            }
        }
        if !step.0.all_lanes_finite() || !step.1.all_lanes_finite() || !step.2.all_lanes_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok((n, step.0, step.1, step.2))
    })
}

pub(super) fn crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
    if vol.val() == 0.0 || dt.val() == 0.0 {
        let growth = (carry * dt).exp();
        return (growth, growth, T::from_f64(0.5));
    }
    let h = vol * dt.sqrt();
    let up = h.exp();
    let down = T::one() / up;
    (up, down, (carry * dt + h).exp_m1() / (h * 2.0).exp_m1())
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
    if !(0.0..=1.0).contains(&p.val()) {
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
            let k = ((time / dt).val().round() as usize).clamp(1, steps);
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

fn notice_conversion<T: Real>(spot: T, ratio: T, continuation: (T, T)) -> (T, T) {
    let conversion = spot * ratio;
    if conversion.val() > continuation.0.val() {
        (conversion, T::zero())
    } else {
        continuation
    }
}

// A notice payoff is piecewise affine in spot. Roll its total/cash coefficients
// back once, rather than solving the same countdown at every main-tree node.
// Cash can jump at a conversion boundary, so retain both affine components.
#[derive(Clone, Copy)]
struct NoticePiece<T: Real> {
    lower: T,
    coefficients: [T; 4], // total slope/intercept, cash slope/intercept
}

struct NoticeSurface<T: Real> {
    pieces: Vec<NoticePiece<T>>,
}

impl<T: Real> NoticeSurface<T> {
    fn at(&self, spot: T) -> (T, T) {
        let i = self
            .pieces
            .partition_point(|p| p.lower.val() < spot.val())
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
            let slope = a - ratio;
            let root = if american && slope.val() != 0.0 {
                Some(-b / slope)
            } else {
                None
            };
            let root = root.filter(|r| {
                r.val().is_finite()
                    && r.val() > piece.lower.val()
                    && upper.is_none_or(|u| r.val() < u.val())
            });
            let boundaries = [Some(piece.lower), root];
            for (j, lower) in boundaries.into_iter().enumerate() {
                let Some(lower) = lower else { continue };
                let end = if j == 0 { root.or(upper) } else { upper };
                let sample = end.map_or(lower * 2.0 + 1.0, |u| (lower + u) * 0.5);
                let converted = american && (slope * sample + b).val() < 0.0;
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
        let (u, d, p) = try_crr_step(b.rate - b.div_yield, b.vol, dt)?;
        let q = T::one() - p;
        let (rf, credit) = tf_step_discounts(b.rate, b.credit_spread, dt);
        for &coupon in coupons.iter().rev() {
            let mut boundaries: Vec<_> = self
                .pieces
                .iter()
                .flat_map(|piece| [piece.lower / u, piece.lower / d])
                .collect();
            boundaries.sort_by(|a, b| a.val().total_cmp(&b.val()));
            // Algebraically identical CRR knots can differ by a few ulps after scaling.
            boundaries.dedup_by(|a, b| {
                (a.val() - b.val()).abs() <= 16.0 * f64::EPSILON * a.val().abs().max(b.val().abs())
            });
            let mut pieces = Vec::with_capacity(boundaries.len());
            let (mut up, mut down) = (0, 0);
            for (i, &lower) in boundaries.iter().enumerate() {
                let sample = boundaries
                    .get(i + 1)
                    .map_or(lower * 2.0 + 1.0, |&hi| (lower + hi) * 0.5);
                while up + 1 < self.pieces.len()
                    && self.pieces[up + 1].lower.val() < (sample * u).val()
                {
                    up += 1;
                }
                while down + 1 < self.pieces.len()
                    && self.pieces[down + 1].lower.val() < (sample * d).val()
                {
                    down += 1;
                }
                let [au, bu, cu, du] = self.pieces[up].coefficients;
                let [ad, bd, cd, dd] = self.pieces[down].coefficients;
                let cash_slope = credit * (p * cu * u + q * cd * d);
                let cash_intercept = credit * (p * du + q * dd);
                pieces.push(NoticePiece {
                    lower,
                    coefficients: [
                        rf * (p * (au - cu) * u + q * (ad - cd) * d) + cash_slope,
                        rf * (p * (bu - du) + q * (bd - dd)) + cash_intercept,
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
    let dt = (end - start) / steps as f64;
    let mut coupons = vec![T::zero(); steps + 1];
    let mut previous = T::zero();
    for &time in &b.coupon_times {
        if time.val() > start.val() + 1e-12 && time.val() <= end.val() + 1e-12 {
            let k = (((time - start) / dt).val().round() as usize).clamp(1, steps);
            coupons[k] += b.face_value * b.coupon_rate * (time - previous);
        }
        previous = time;
    }
    coupons
}

fn notice_surface<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    start: T,
    duration: T,
    steps: usize,
    american: bool,
) -> Result<NoticeSurface<T>, ConvertibleBondError> {
    let b = &spec.bond;
    let call = b.call_price.expect("notice requires a call price");
    let end = start + duration;
    let split = spec
        .dividend_time
        .filter(|t| t.val() > start.val() + 1e-12 && t.val() <= end.val() + 1e-12);
    let stop = split.unwrap_or(end);
    let mut surface = if split.is_some() {
        let mut after = notice_surface(spec, stop, end - stop, steps, american)?;
        let at_zero = after.at(T::zero());
        for piece in &mut after.pieces {
            piece.lower += spec.dividend_amount;
            piece.coefficients[1] -= piece.coefficients[0] * spec.dividend_amount;
            piece.coefficients[3] -= piece.coefficients[2] * spec.dividend_amount;
        }
        if spec.dividend_amount.val() > 0.0 {
            after.pieces.insert(
                0,
                NoticePiece {
                    lower: T::zero(),
                    coefficients: [T::zero(), at_zero.0, T::zero(), at_zero.1],
                },
            );
        }
        after
    } else {
        NoticeSurface {
            pieces: vec![NoticePiece {
                lower: T::zero(),
                coefficients: [T::zero(), call, T::zero(), call],
            }],
        }
    };
    if duration.val() <= 1e-12 {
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

type NoticeCache<T> = std::collections::BTreeMap<Vec<u64>, NoticeSurface<T>>;

fn cached_notice_surface<'a, T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    time: T,
    steps: usize,
    american: bool,
    cache: &'a mut NoticeCache<T>,
) -> Result<&'a NoticeSurface<T>, ConvertibleBondError> {
    use std::collections::btree_map::Entry;
    let remaining = spec.bond.maturity - time;
    let duration = spec.notice_period.min_val(remaining);
    let end = time + duration;
    let split = spec
        .dividend_time
        .filter(|t| t.val() > time.val() + 1e-12 && t.val() <= end.val() + 1e-12);
    let mut key = vec![
        duration.val().to_bits(),
        u64::from(remaining.val() < spec.notice_period.val()),
        split.map_or(0, |t| (t - time).val().to_bits()),
    ];
    for (start, stop) in [(time, split.unwrap_or(end))]
        .into_iter()
        .chain(split.map(|t| (t, end)))
    {
        // Key coupon provenance, not cash values: two zero coupons can carry
        // different AD tangents and must not share a countdown surface.
        key.push(u64::MAX);
        let dt = (stop - start) / steps as f64;
        for (i, &coupon_time) in spec.bond.coupon_times.iter().enumerate() {
            if coupon_time.val() > start.val() + 1e-12 && coupon_time.val() <= stop.val() + 1e-12 {
                let step = (((coupon_time - start) / dt).val().round() as usize).clamp(1, steps);
                key.extend([i as u64, step as u64]);
            }
        }
    }
    Ok(match cache.entry(key) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            entry.insert(notice_surface(spec, time, duration, steps, american)?)
        }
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
    let split = spec.dividend_time.filter(|t| t.val() > start.val() + 1e-12);
    let end = split.unwrap_or(b.maturity);
    let steps = (((end - start) / b.maturity).val() * main_steps as f64)
        .ceil()
        .max(1.0) as usize;
    let dt = (end - start) / steps as f64;
    let (u, d, p) = try_crr_step(b.rate - b.div_yield, b.vol, dt)?;
    let q = T::one() - p;
    let (rf, credit) = tf_step_discounts(b.rate, b.credit_spread, dt);
    let coupons = notice_segment_coupons(b, start, end, steps);
    let powers: Vec<_> = (0..=steps)
        .map(|k| (u.powf(k as f64), d.powf(k as f64)))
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
            s,
            b.conversion_ratio,
            (total + coupons[steps], cash + coupons[steps]),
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
        let surface = if b.call_price.is_some() && stock(k, 0).val() >= trigger {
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
            let cash = credit * (p * values[j].1 + q * values[j + 1].1);
            let equity =
                rf * (p * (values[j].0 - values[j].1) + q * (values[j + 1].0 - values[j + 1].1));
            let mut value = (cash + equity + coupons[k], cash + coupons[k]);
            if let Some(surface) = surface.filter(|_| s.val() >= trigger) {
                let ceiling = surface.at(s);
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
            let value = notice_conversion(s, b.conversion_ratio, value);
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

pub(super) fn tf_exercise<T: Real>(
    mut value: [T; 2],
    conversion: T,
    call_price: Option<T>,
    put_price: Option<T>,
) -> [T; 2] {
    // Prices here are dirty; only clean-quoted callers add accrued interest.
    if let Some(call) = call_price {
        let ceiling = call.max_val(conversion);
        if value[0].val() > ceiling.val() {
            value = [
                ceiling,
                if conversion.val() >= call.val() {
                    T::zero()
                } else {
                    call
                },
            ];
        }
    }
    if let Some(put) = put_price.filter(|put| put.val() > value[0].val()) {
        value = [put, put];
    }
    if conversion.val() > value[0].val() {
        value = [conversion, T::zero()];
    }
    value
}

pub(super) fn tf_redemption<T: Real>(conversion: T, redemption: T) -> [T; 2] {
    if conversion.val() >= redemption.val() {
        [conversion, T::zero()]
    } else {
        [redemption; 2]
    }
}

pub(super) fn tf_discount<T: Real>(expected: [T; 2], coupon: T, rf: T, risky: T) -> [T; 2] {
    // The current observation's coupon is not a next-period cash flow.
    let debt = risky * expected[1] + coupon;
    [rf * (expected[0] - expected[1]) + debt, debt]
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
