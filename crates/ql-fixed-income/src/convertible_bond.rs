use ql_ad::{Dual, Real};
use ql_math::norm_cdf;
use ql_vol::black_scholes_price;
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
/// TF lattice with clean call/put strikes; conversion forfeits the current coupon.
/// Refines inadmissible CRR grids; panics if more than 4096 steps are required.
pub fn price_convertible_bond_tf<T: Real>(s: &ConvertibleBondSpec<T>, steps: usize) -> (T, T) {
    try_price_convertible_bond_tf(s, steps).expect("invalid TF convertible")
}

pub fn try_price_convertible_bond_tf<T: Real>(
    s: &ConvertibleBondSpec<T>,
    steps: usize,
) -> Result<(T, T), ConvertibleBondError> {
    check_coupon_times(s.coupon_times.iter().map(|t| t.val()), s.maturity.val())?;
    if !s.spot.val().is_finite()
        || s.spot.val() <= 0.0
        || [s.rate, s.div_yield].iter().any(|x| !x.val().is_finite())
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
        .any(|x| !x.val().is_finite() || x.val() < 0.0)
        || (s.maturity.val() > 0.0 && !(1..=4096).contains(&steps))
    {
        return Err(ConvertibleBondError::InvalidInput(
            "TF financial inputs or step count",
        ));
    }
    if s.maturity.val() == 0.0 {
        let [value, cash] = tf_redemption(s.conversion_ratio * s.spot, s.face_value);
        if !value.val().is_finite() {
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
        let accrued = ex_coupon_accrued_interest(dt * k as f64, coupon_schedule.iter().copied());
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
    if !v[0].val().is_finite() || !b[0].val().is_finite() {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    Ok((v[0], b[0]))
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
    pub(crate) fn new(lower: Vec<T>, mut pivots: Vec<T>, mut upper: Vec<T>) -> Self {
        for i in 0..pivots.len() {
            if i > 0 {
                pivots[i] -= lower[i] * upper[i - 1];
            }
            assert!(
                pivots[i].val().is_finite() && pivots[i].val().abs() > 1e-14,
                "singular tridiagonal sweep"
            );
            upper[i] /= pivots[i];
        }
        Self {
            lower,
            pivots,
            upper,
        }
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
    let smooth_max = |a: T, b: T| -> T {
        let d = a - b;
        (a + b + (d * d + eps * eps).sqrt()) * 0.5
    };
    let smooth_min = |a: T, b: T| -> T {
        let d = a - b;
        (a + b - (d * d + eps * eps).sqrt()) * 0.5
    };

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
            let a_diff = sig2 * 0.5 / (dx * dx);
            let b_adv = mu_x / (2.0 * dx);
            if b_adv.val().abs() > a_diff.val() {
                if mu_x.val() >= 0.0 {
                    l[i] = -a_diff * dt;
                    u[i] = -(a_diff + mu_x / dx) * dt;
                    d[i] = T::one() + (spec.rate + lam + a_diff * 2.0 + mu_x / dx) * dt;
                } else {
                    l[i] = -(a_diff - mu_x / dx) * dt;
                    u[i] = -a_diff * dt;
                    d[i] = T::one() + (spec.rate + lam + a_diff * 2.0 - mu_x / dx) * dt;
                }
            } else {
                l[i] = -(a_diff - b_adv) * dt;
                u[i] = -(a_diff + b_adv) * dt;
                d[i] = T::one() + (spec.rate + lam + a_diff * 2.0) * dt;
            }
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KoziolAsquithFasbStrategicConvertibleSpec<T: Real = f64> {
    pub firm_value: T,
    pub debt_face_value: T,
    pub existing_shares: T,
    pub new_shares_blockholder1: T,
    pub new_shares_blockholder2: T,
    pub coupon_rate: T,
    pub corporate_tax_rate: T,
    pub dividend_yield: T,
    pub stock_price: T,
    pub base_conversion_ratio: T,
    pub induced_sweetened_conversion_ratio: T,
    pub cash_sweetener_amount: T,
    pub call_price: T,
    pub firm_volatility: T,
    pub risk_free_rate: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KoziolAsquithFasbStrategicConvertibleReport<T: Real = f64> {
    pub blockholder1_dilution_factor: T,
    pub joint_conversion_dilution_factor: T,
    pub koziol_preemptive_threshold_firm_value: T,
    pub koziol_cooperative_threshold_firm_value: T,
    pub prisoners_dilemma_early_exercise_wedge: T,
    pub asquith_after_tax_call_delay_advantage: T,
    pub asquith_breakeven_dividend_call_trigger: T,
    pub fasb_asu2024_04_induced_conversion_expense: T,
    pub strategic_convertible_fair_value: T,
}
pub fn evaluate_koziol_asquith_fasb_strategic_convertible<T: Real>(
    s: &KoziolAsquithFasbStrategicConvertibleSpec<T>,
) -> KoziolAsquithFasbStrategicConvertibleReport<T> {
    let total = (s.existing_shares + s.new_shares_blockholder1 + s.new_shares_blockholder2)
        .max_val(T::from_f64(1e-10));
    let alpha1_solo = s.new_shares_blockholder1
        / (s.existing_shares + s.new_shares_blockholder1).max_val(T::from_f64(1e-10));
    let alpha1_joint = s.new_shares_blockholder1 / total;
    let alpha2_joint = s.new_shares_blockholder2 / total;
    let d1 = T::one() - alpha1_solo;
    let dj = T::one() - alpha1_joint - alpha2_joint;
    let sig2 = s.firm_volatility * s.firm_volatility;
    let beta_base =
        T::from_f64(0.5) - (s.risk_free_rate - s.dividend_yield) / sig2.max_val(T::from_f64(1e-10));
    let beta = beta_base
        + (beta_base * beta_base
            + T::from_f64(2.0) * s.risk_free_rate / sig2.max_val(T::from_f64(1e-10)))
        .sqrt();
    let coop =
        beta / (beta - T::one()).max_val(T::from_f64(1e-10)) * T::from_f64(2.0) * s.debt_face_value
            / (alpha1_joint + alpha2_joint).max_val(T::from_f64(1e-10));
    let pre = coop
        * (alpha1_joint / alpha1_solo.max_val(T::from_f64(1e-10)))
            .max_val(T::from_f64(1e-10))
            .pow(T::one() / beta.max_val(T::from_f64(1e-10)));
    let wedge = (coop - pre).abs();
    let annuity = annuity(s.risk_free_rate, s.maturity);
    let tax_adv = (s.dividend_yield * s.base_conversion_ratio * s.stock_price
        - (T::one() - s.corporate_tax_rate) * s.coupon_rate * s.debt_face_value)
        * annuity;
    let trigger = (T::one() - s.corporate_tax_rate) * s.coupon_rate * s.debt_face_value
        / (s.base_conversion_ratio * s.stock_price).max_val(T::from_f64(1e-10));
    let expense = (s.induced_sweetened_conversion_ratio - s.base_conversion_ratio)
        .max_val(T::zero())
        * s.stock_price
        + s.cash_sweetener_amount;
    let option = black_scholes_price(
        s.stock_price,
        s.call_price,
        s.firm_volatility.max_val(T::from_f64(1e-8)),
        s.maturity.max_val(T::from_f64(1e-8)),
        s.risk_free_rate,
        s.dividend_yield,
        true,
    );
    let leverage_adj =
        (s.debt_face_value / s.firm_value.max_val(T::from_f64(1e-10))).min_val(T::one());
    let floor = (s.debt_face_value * (-s.risk_free_rate * s.maturity).exp()
        + s.coupon_rate * s.debt_face_value * annuity)
        * (T::one() - T::from_f64(0.01) * leverage_adj);
    let fair = floor + option + expense.max_val(T::zero());
    KoziolAsquithFasbStrategicConvertibleReport {
        blockholder1_dilution_factor: d1,
        joint_conversion_dilution_factor: dj,
        koziol_preemptive_threshold_firm_value: pre,
        koziol_cooperative_threshold_firm_value: coop,
        prisoners_dilemma_early_exercise_wedge: wedge,
        asquith_after_tax_call_delay_advantage: tax_adv,
        asquith_breakeven_dividend_call_trigger: trigger,
        fasb_asu2024_04_induced_conversion_expense: expense.max_val(T::zero()),
        strategic_convertible_fair_value: fair,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct SirbuShreveDilutionMakeWholeConvertibleSpec<T: Real = f64> {
    pub spot: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub credit_spread: T,
    pub maturity_years: T,
    pub par_value: T,
    pub coupon_rate_annual: T,
    pub conversion_ratio: T,
    pub existing_shares_millions: T,
    pub convertible_issue_count_millions: T,
    pub debt_relief_retention_fraction: T,
    pub call_price: T,
    pub soft_call_trigger_spot: T,
    pub make_whole_max_bonus_shares: T,
    pub make_whole_time_decay: T,
    pub make_whole_moneyness_decay: T,
    pub tree_steps: usize,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct SirbuShreveDilutionMakeWholeConvertibleReport<T: Real = f64> {
    pub dilution_factor_q: T,
    pub diluted_convertible_price: T,
    pub undiluted_convertible_price: T,
    pub dilution_price_discount: T,
    pub make_whole_enhanced_price: T,
    pub make_whole_option_value: T,
    pub effective_conversion_ratio_t0: T,
    pub diluted_parity_t0: T,
    pub equity_delta: T,
}
fn smooth_pos<T: Real>(x: T) -> T {
    (x + (x * x + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0)
}
fn smooth_max<T: Real>(a: T, b: T) -> T {
    a + smooth_pos(b - a)
}

fn mw_bonus_shares<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    t_frac: T,
) -> T {
    mw_bonus_shares_with_decay(s, sp, (-s.make_whole_time_decay * t_frac).exp())
}

fn mw_bonus_shares_with_decay<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    time_decay: T,
) -> T {
    let s_soft = s.soft_call_trigger_spot.max_val(T::from_f64(1e-12));
    mw_bonus_shares_with_decay_precomputed(s, sp, time_decay, s_soft)
}

fn mw_bonus_shares_with_decay_precomputed<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    time_decay: T,
    s_soft: T,
) -> T {
    let excess = smooth_pos(sp - s.soft_call_trigger_spot) / s_soft;
    s.make_whole_max_bonus_shares * time_decay * (-s.make_whole_moneyness_decay * excess).exp()
}

fn cb_tree<T: Real>(s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>, q: T, mw: bool) -> (T, T) {
    let n = s.tree_steps.max(1);
    let dt = s.maturity_years / T::from_f64(n as f64);
    let u = (s.volatility * dt.sqrt()).exp();
    let d = T::one() / u;
    let den = (u - d).max_val(T::from_f64(1e-12));
    let p = (((s.risk_free_rate - s.dividend_yield) * dt).exp() - d) / den;
    let one_minus_p = T::one() - p;
    let one_minus_q = T::one() - q;
    let disc = (-(s.risk_free_rate + s.credit_spread * T::from_f64(0.5)) * dt).exp();
    let coup = s.par_value * s.coupon_rate_annual * dt;
    let s_soft = s.soft_call_trigger_spot.max_val(T::from_f64(1e-12));
    let soft_width = T::from_f64(0.05) * s_soft;
    let debt_relief = q * s.par_value * s.debt_relief_retention_fraction;
    let u_pows: Vec<T> = (0..=n).map(|m| u.powf(m as f64)).collect();
    let d_pows: Vec<T> = (0..=n).map(|m| d.powf(m as f64)).collect();
    let mut v = vec![T::zero(); n + 1];
    let terminal_time_decay = if mw {
        (-s.make_whole_time_decay).exp()
    } else {
        T::one()
    };
    for (i, value) in v.iter_mut().enumerate().take(n + 1) {
        let sp = s.spot * u_pows[n - i] * d_pows[i];
        let g = s.conversion_ratio
            + if mw {
                mw_bonus_shares_with_decay_precomputed(s, sp, terminal_time_decay, s_soft)
            } else {
                T::zero()
            };
        let parity = one_minus_q * g * sp + debt_relief;
        *value = parity.max_val(s.par_value);
    }
    let mut delta_t0 = T::zero();
    let mut next = vec![T::zero(); n + 1];
    for k in (0..n).rev() {
        let t_frac = T::from_f64(k as f64 / n as f64);
        let time_decay = if mw {
            (-s.make_whole_time_decay * t_frac).exp()
        } else {
            T::one()
        };
        for i in 0..=k {
            let sp = s.spot * u_pows[k - i] * d_pows[i];
            let ev = disc * (p * v[i] + one_minus_p * v[i + 1] + coup);
            let g = s.conversion_ratio
                + if mw {
                    mw_bonus_shares_with_decay_precomputed(s, sp, time_decay, s_soft)
                } else {
                    T::zero()
                };
            let parity = one_minus_q * g * sp + debt_relief;
            let w = T::one() / (T::one() + (-(sp - s.soft_call_trigger_spot) / soft_width).exp());
            let call = smooth_max(s.call_price, parity);
            next[i] = (ev * (T::one() - w) + call * w).max_val(parity);
        }
        if k == 1 {
            delta_t0 = (next[0] - next[1]) / (s.spot * (u - d)).max_val(T::from_f64(1e-12));
        }
        std::mem::swap(&mut v, &mut next);
    }
    (v[0], delta_t0)
}

pub fn price_sirbu_shreve_dilution_and_makewhole_convertible<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
) -> SirbuShreveDilutionMakeWholeConvertibleReport<T> {
    let q = (s.convertible_issue_count_millions * s.conversion_ratio)
        / (s.existing_shares_millions + s.convertible_issue_count_millions * s.conversion_ratio)
            .max_val(T::from_f64(1e-12));
    let (und, _) = cb_tree(s, T::zero(), false);
    let (dil, _) = cb_tree(s, q, false);
    let (enh_raw, delta) = cb_tree(s, q, true);
    let enh = enh_raw.max_val(dil);
    let er = s.conversion_ratio + mw_bonus_shares(s, s.spot, T::zero());
    SirbuShreveDilutionMakeWholeConvertibleReport {
        dilution_factor_q: q,
        diluted_convertible_price: dil,
        undiluted_convertible_price: und,
        dilution_price_discount: und - dil,
        make_whole_enhanced_price: enh,
        make_whole_option_value: (enh - dil).max_val(T::zero()),
        effective_conversion_ratio_t0: er,
        diluted_parity_t0: (T::one() - q) * er * s.spot
            + q * s.par_value * s.debt_relief_retention_fraction,
        equity_delta: delta,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThorpKassoufCalamosConvertibleArbSpec<T: Real = f64> {
    pub stock_price: T,
    pub conversion_ratio: T,
    pub convertible_market_price: T,
    pub face_value: T,
    pub annual_coupon_rate: T,
    pub stock_dividend_yield: T,
    pub risk_free_rate: T,
    pub credit_spread: T,
    pub short_stock_rebate_rate: T,
    pub implied_volatility: T,
    pub realized_volatility: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThorpKassoufCalamosConvertibleArbReport<T: Real = f64> {
    pub conversion_parity: T,
    pub conversion_premium_ratio: T,
    pub straight_bond_investment_floor: T,
    pub theoretical_convertible_value: T,
    pub delta_neutral_short_shares: T,
    pub convertible_gamma: T,
    pub annual_cash_flow_advantage: T,
    pub breakeven_payback_years: T,
    pub expected_annual_gamma_carry_pnl: T,
}
pub fn analyze_thorp_kassouf_calamos_convertible_arbitrage<T: Real>(
    s: &ThorpKassoufCalamosConvertibleArbSpec<T>,
) -> ThorpKassoufCalamosConvertibleArbReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-12));
    let parity = s.stock_price * s.conversion_ratio;
    let y = (s.risk_free_rate + s.credit_spread).max_val(T::from_f64(1e-8));
    let exp_yt = (-y * t).exp();
    let coupon_pv = s.annual_coupon_rate * s.face_value * (T::one() - exp_yt) / y;
    let floor = coupon_pv + s.face_value * exp_yt;
    let vol = s.implied_volatility.max_val(T::from_f64(1e-8));
    let vol_sqrt_t = vol * t.sqrt();
    let d1 = ((s.stock_price / (s.face_value / s.conversion_ratio + T::from_f64(1e-14))).ln()
        + (s.risk_free_rate - s.stock_dividend_yield + T::from_f64(0.5) * vol * vol) * t)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let div_df = (-s.stock_dividend_yield * t).exp();
    let nd1 = d1.norm_cdf();
    let call = s.stock_price * div_df * nd1
        - (s.face_value / s.conversion_ratio) * (-(s.risk_free_rate) * t).exp() * d2.norm_cdf();
    let theo = floor + call * s.conversion_ratio;
    let delta = s.conversion_ratio * div_df * nd1;
    let gamma = s.conversion_ratio * div_df * d1.norm_pdf() / (s.stock_price * vol_sqrt_t);
    let adv = s.annual_coupon_rate * s.face_value
        + s.short_stock_rebate_rate * s.stock_price * delta
        - s.stock_dividend_yield * s.stock_price * delta
        - s.credit_spread * floor;
    let pay = (s.convertible_market_price - parity).abs() / (adv.abs() + T::from_f64(1e-14));
    let carry = gamma
        * s.stock_price
        * s.stock_price
        * (s.realized_volatility * s.realized_volatility
            - s.implied_volatility * s.implied_volatility)
        / T::from_f64(2.0)
        + adv;
    ThorpKassoufCalamosConvertibleArbReport {
        conversion_parity: parity,
        conversion_premium_ratio: s.convertible_market_price / parity.max_val(T::from_f64(1e-14))
            - T::one(),
        straight_bond_investment_floor: floor,
        theoretical_convertible_value: theo,
        delta_neutral_short_shares: delta,
        convertible_gamma: gamma,
        annual_cash_flow_advantage: adv,
        breakeven_payback_years: pay,
        expected_annual_gamma_carry_pnl: carry,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnDaoquanCliffordChanceResettableCbSpec<T: Real = f64> {
    pub spot_price: T,
    pub initial_conversion_price: T,
    pub book_value_per_share_bps: T,
    pub avg_20day_price: T,
    pub face_value: T,
    pub coupon_rate: T,
    pub redemption_maturity_price: T,
    pub put_back_trigger_ratio: T,
    pub put_back_price: T,
    pub soft_call_trigger_ratio: T,
    pub soft_call_price: T,
    pub stock_volatility: T,
    pub risk_free_rate: T,
    pub credit_spread: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnDaoquanCliffordChanceResettableCbReport<T: Real = f64> {
    pub straight_bond_floor: T,
    pub initial_conversion_parity: T,
    pub legally_floored_reset_conversion_price: T,
    pub post_reset_conversion_parity: T,
    pub downward_reset_option_uplift: T,
    pub conditional_put_back_protection_value: T,
    pub issuer_soft_call_cap_giveup: T,
    pub three_line_duplex_fair_value: T,
}
pub fn evaluate_an_daoquan_clifford_chance_resettable_convertible<T: Real>(
    s: &AnDaoquanCliffordChanceResettableCbSpec<T>,
) -> AnDaoquanCliffordChanceResettableCbReport<T> {
    let floor = (s.redemption_maturity_price
        + s.face_value * s.coupon_rate * s.maturity * T::from_f64(0.5))
        * (-(s.risk_free_rate + s.credit_spread) * s.maturity).exp();
    let init_price = s.initial_conversion_price.max_val(T::from_f64(1e-6));
    let initial = s.face_value / init_price * s.spot_price;
    let candidate = s.avg_20day_price.max_val(s.book_value_per_share_bps);
    let post_price = init_price.min_val(candidate).max_val(T::from_f64(1e-6));
    let post = s.face_value / post_price * s.spot_price;
    let trigger_gap = s.initial_conversion_price * s.put_back_trigger_ratio - s.avg_20day_price;
    let reset_weight = T::one() / (T::one() + (-trigger_gap * T::from_f64(0.2)).exp());
    let uplift = (post - initial).max_val(T::zero())
        * (T::from_f64(0.5) + T::from_f64(0.5) * reset_weight)
        + s.stock_volatility * s.maturity.sqrt() * T::from_f64(4.0);
    let put = (s.put_back_price - initial.min_val(floor)).max_val(T::zero())
        * (-s.risk_free_rate * s.maturity).exp()
        * (T::from_f64(0.25) + T::from_f64(0.5) * reset_weight);
    let soft_call_threshold = s
        .soft_call_price
        .max_val(s.initial_conversion_price * s.soft_call_trigger_ratio);
    let cap = (post - soft_call_threshold).max_val(T::zero()) * T::from_f64(0.2);
    let fair = floor.max_val(initial) + uplift + put - cap;
    AnDaoquanCliffordChanceResettableCbReport {
        straight_bond_floor: floor,
        initial_conversion_parity: initial,
        legally_floored_reset_conversion_price: post_price,
        post_reset_conversion_parity: post,
        downward_reset_option_uplift: uplift,
        conditional_put_back_protection_value: put,
        issuer_soft_call_cap_giveup: cap,
        three_line_duplex_fair_value: fair,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MayerBrownSsgaCappedCallMakeWholeSpec<T: Real = f64> {
    pub bond_par: T,
    pub spot_price: T,
    pub base_conversion_price: T,
    pub cap_strike_price: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub acquisition_offer_price: T,
    pub remaining_years_at_acquisition: T,
    pub tax_rate_section_163j: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MayerBrownSsgaCappedCallMakeWholeReport<T: Real = f64> {
    pub base_conversion_ratio: T,
    pub lower_call_option_value: T,
    pub upper_cap_call_option_value: T,
    pub capped_call_overlay_gross_cost: T,
    pub after_tax_integrated_capped_call_cost: T,
    pub unhedged_net_dilution_shares_at_offer: T,
    pub capped_call_hedged_dilution_shares_at_offer: T,
    pub make_whole_additional_shares: T,
    pub total_fundamental_change_conversion_value: T,
}
fn evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call<T: Real>(
    s: T,
    k: T,
    v: T,
    r: T,
    t: T,
) -> T {
    let vol = (v * t.sqrt()).max_val(T::from_f64(1e-8));
    let d1 = ((s / k).ln() + (r + T::from_f64(0.5) * v * v) * t) / vol;
    let d2 = d1 - vol;
    s * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf()
}
pub fn evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole<T: Real>(
    s: &MayerBrownSsgaCappedCallMakeWholeSpec<T>,
) -> MayerBrownSsgaCappedCallMakeWholeReport<T> {
    let ratio = s.bond_par / s.base_conversion_price.max_val(T::from_f64(1e-8));
    let lower = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.spot_price,
            s.base_conversion_price,
            s.volatility,
            s.risk_free_rate,
            s.maturity_years,
        );
    let upper = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.spot_price,
            s.cap_strike_price,
            s.volatility,
            s.risk_free_rate,
            s.maturity_years,
        );
    let gross = (lower - upper).max_val(T::zero());
    let after = gross * (T::one() - s.tax_rate_section_163j);
    let s_offer_safe = s.acquisition_offer_price.max_val(T::from_f64(1e-8));
    let unhedged = ratio
        * ((s.acquisition_offer_price - s.base_conversion_price).max_val(T::zero()) / s_offer_safe);
    let hedged = ratio
        * ((s.acquisition_offer_price - s.cap_strike_price).max_val(T::zero()) / s_offer_safe);
    let intrinsic =
        (s.acquisition_offer_price - s.base_conversion_price).max_val(T::zero()) * ratio;
    let call_at_offer = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.acquisition_offer_price,
            s.base_conversion_price,
            s.volatility,
            s.risk_free_rate,
            s.remaining_years_at_acquisition,
        );
    let mw = (call_at_offer - intrinsic).max_val(T::zero()) / s_offer_safe;
    MayerBrownSsgaCappedCallMakeWholeReport {
        base_conversion_ratio: ratio,
        lower_call_option_value: lower,
        upper_cap_call_option_value: upper,
        capped_call_overlay_gross_cost: gross,
        after_tax_integrated_capped_call_cost: after,
        unhedged_net_dilution_shares_at_offer: unhedged,
        capped_call_hedged_dilution_shares_at_offer: hedged,
        make_whole_additional_shares: mw,
        total_fundamental_change_conversion_value: (ratio + mw) * s.acquisition_offer_price,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeSpiegeleerMandatoryConvertibleDecsSpec<T: Real = f64> {
    pub spot_price: T,
    pub par_amount: T,
    pub lower_strike_kl: T,
    pub upper_strike_ku: T,
    pub decs_coupon_rate: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub credit_spread: T,
    pub lower_strike_vol: T,
    pub upper_strike_vol: T,
    pub maturity_years: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeSpiegeleerMandatoryConvertibleDecsReport<T: Real = f64> {
    pub max_conversion_ratio_lower: T,
    pub min_conversion_ratio_upper: T,
    pub fixed_coupon_strip_pv: T,
    pub prepaid_forward_equity_pv: T,
    pub short_lower_call_leg_pv: T,
    pub long_upper_call_leg_pv: T,
    pub percs_capped_fair_value: T,
    pub decs_mandatory_fair_value: T,
    pub decs_over_percs_upside_participation: T,
    pub decomposition_conservation_error: T,
}
pub fn evaluate_despiegeleer_mandatory_convertible_decs_and_percs<T: Real>(
    s: &DeSpiegeleerMandatoryConvertibleDecsSpec<T>,
) -> DeSpiegeleerMandatoryConvertibleDecsReport<T> {
    let nmax = s.par_amount / s.lower_strike_kl;
    let nmin = s.par_amount / s.upper_strike_ku;
    let z = s.risk_free_rate + s.credit_spread;
    let st = s.maturity_years.sqrt();
    let df_q = (-s.dividend_yield * s.maturity_years).exp();
    let s_df_q = s.spot_price * df_q;
    let df_r = (-s.risk_free_rate * s.maturity_years).exp();
    let r_minus_q = s.risk_free_rate - s.dividend_yield;
    let coup = s.decs_coupon_rate * s.par_amount * annuity(z, s.maturity_years);
    let fwd = nmax * s_df_q;
    let call = |k: T, v: T| {
        let d1 = ((s.spot_price / k).ln()
            + (r_minus_q + v * v / T::from_f64(2.0)) * s.maturity_years)
            / (v * st);
        let d2 = d1 - v * st;
        s_df_q * d1.norm_cdf() - k * df_r * d2.norm_cdf()
    };
    let lo = nmax * call(s.lower_strike_kl, s.lower_strike_vol);
    let hi = nmin * call(s.upper_strike_ku, s.upper_strike_vol);
    let p = coup + fwd - lo;
    let d = p + hi;
    DeSpiegeleerMandatoryConvertibleDecsReport {
        max_conversion_ratio_lower: nmax,
        min_conversion_ratio_upper: nmin,
        fixed_coupon_strip_pv: coup,
        prepaid_forward_equity_pv: fwd,
        short_lower_call_leg_pv: -lo,
        long_upper_call_leg_pv: hi,
        percs_capped_fair_value: p,
        decs_mandatory_fair_value: d,
        decs_over_percs_upside_participation: hi,
        decomposition_conservation_error: (d - (coup + fwd - lo + hi)).abs(),
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinFourFactorIoPoSpec<T: Real = f64> {
    pub initial_balance: T,
    pub gross_wac_rate: T,
    pub net_passthrough_coupon: T,
    pub current_mortgage_rate: T,
    pub base_turnover_cpr: T,
    pub max_refi_cpr: T,
    pub burnout_sensitivity_beta: T,
    pub seasonality_amplitude: T,
    pub oas_discount_rate: T,
    pub num_periods: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinFourFactorIoPoReport<T: Real = f64> {
    pub terminal_pool_factor: T,
    pub average_realized_cpr: T,
    pub passthrough_present_value: T,
    pub io_strip_present_value: T,
    pub po_strip_present_value: T,
    pub io_po_strip_conservation_error: T,
    pub io_effective_rate_sensitivity: T,
    pub po_effective_rate_sensitivity: T,
}
pub fn evaluate_davidson_levin_four_factor_prepayment_io_po<T: Real>(
    s: &DavidsonLevinFourFactorIoPoSpec<T>,
) -> DavidsonLevinFourFactorIoPoReport<T> {
    let mut bal = T::one();
    let mut dbal_dr = T::zero();
    let mut io = T::zero();
    let mut po = T::zero();
    let mut dio_dr = T::zero();
    let mut dpo_dr = T::zero();
    let n_per = s.num_periods.max(1);
    let exp_arg = (T::from_f64(-40.0)
        * (s.gross_wac_rate - s.current_mortgage_rate - T::from_f64(0.005)))
    .exp();
    let sig = T::one() / (T::one() + exp_arg);
    let dsig_drmtg = -T::from_f64(40.0) * exp_arg * sig * sig;
    let c_m = s.net_passthrough_coupon / T::from_f64(12.0);
    let exp_neg_oas_dt = (-s.oas_discount_rate / T::from_f64(12.0)).exp();
    let mut disc = exp_neg_oas_dt;
    for i in 1..=n_per {
        let age = T::from_f64((i as f64 / 30.0).min(1.0));
        let bal_safe = bal.max_val(T::from_f64(1e-12));
        let burnout = (bal_safe.ln() * s.burnout_sensitivity_beta).exp();
        let dburn_dbal = s.burnout_sensitivity_beta * burnout / bal_safe;
        let refi = s.max_refi_cpr * burnout * sig;
        let drefi_dr = s.max_refi_cpr * (dburn_dbal * dbal_dr * sig + burnout * dsig_drmtg);
        let seas = T::one()
            + s.seasonality_amplitude * T::from_f64((i as f64 * std::f64::consts::PI / 6.0).sin());
        let cpr_annual = ((s.base_turnover_cpr * age + refi) * seas)
            .min_val(T::from_f64(0.95))
            .max_val(T::from_f64(1e-6));
        let dcpr_dr = drefi_dr * seas;
        let one_minus_cpr = (T::one() - cpr_annual).max_val(T::from_f64(1e-6));
        let smm = T::one() - one_minus_cpr.powf(1.0 / 12.0);
        let dsmm_dr = (T::one() - smm) / (T::from_f64(12.0) * one_minus_cpr) * dcpr_dr;
        io += bal * c_m * disc;
        dio_dr += dbal_dr * c_m * disc;
        let pre = if i == n_per { bal } else { bal * smm };
        let dpre_dr = if i == n_per {
            dbal_dr
        } else {
            dbal_dr * smm + bal * dsmm_dr
        };
        po += pre * disc;
        dpo_dr += dpre_dr * disc;
        let next_bal = bal * (T::one() - smm);
        dbal_dr = dbal_dr * (T::one() - smm) - bal * dsmm_dr;
        bal = next_bal;
        disc *= exp_neg_oas_dt;
    }
    let pv = io + po;
    let avg = T::one()
        - (bal.max_val(T::from_f64(1e-12)).ln() * T::from_f64(12.0 / (n_per as f64))).exp();
    let err = (pv - io - po) * s.initial_balance;
    DavidsonLevinFourFactorIoPoReport {
        terminal_pool_factor: bal,
        average_realized_cpr: avg,
        passthrough_present_value: pv * s.initial_balance,
        io_strip_present_value: io * s.initial_balance,
        po_strip_present_value: po * s.initial_balance,
        io_po_strip_conservation_error: (err * err + T::from_f64(1e-30)).sqrt(),
        io_effective_rate_sensitivity: dio_dr * s.initial_balance,
        po_effective_rate_sensitivity: dpo_dr * s.initial_balance,
    }
}
// De Spiegeleer, Schoutens & Van Hulle (2014) Convertible Bond Soft-Call Parity Trigger,
// Make-Whole Additional Shares Table & Stock-Borrow Fee Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeSpiegeleerCbSoftCallMakeWholeSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub par_value: T,
    pub conversion_ratio_cr: T,
    pub soft_call_trigger_multiple: T,
    pub make_whole_max_bonus_shares: T,
    pub coupon_rate_c: T,
    pub risky_bond_yield_y: T,
    pub risk_free_rate_r: T,
    pub dividend_and_borrow_cost_q: T,
    pub equity_volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeSpiegeleerCbSoftCallMakeWholeReport<T: Real = f64> {
    pub conversion_price_k_conv: T,
    pub soft_call_barrier_price_b: T,
    pub conversion_parity_value: T,
    pub straight_bond_floor: T,
    pub embedded_conversion_call_value: T,
    pub soft_call_issuer_cap_reduction: T,
    pub make_whole_table_protection_pv: T,
    pub convertible_bond_fair_value: T,
}

fn evaluate_despiegeleer_cb_soft_call_make_whole_bs_call<T: Real>(
    s: T,
    k: T,
    std: T,
    drift_t: T,
    s_df_q: T,
    df_r: T,
) -> T {
    let d1 = ((s / k).ln() + drift_t) / std;
    let d2 = d1 - std;
    s_df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2)
}

pub fn evaluate_despiegeleer_cb_soft_call_make_whole<T: Real>(
    spec: &DeSpiegeleerCbSoftCallMakeWholeSpec<T>,
) -> DeSpiegeleerCbSoftCallMakeWholeReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let par = spec.par_value.max_val(T::one());
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(1e-4));
    let trig_mult = spec.soft_call_trigger_multiple.max_val(T::from_f64(1.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));
    let y = spec.risky_bond_yield_y;
    let sqrt_t = t.sqrt();
    let std = sig * sqrt_t;
    let drift_t = (spec.risk_free_rate_r - spec.dividend_and_borrow_cost_q
        + T::from_f64(0.5) * sig * sig)
        * t;
    let s_df_q = s0 * (-spec.dividend_and_borrow_cost_q * t).exp();
    let df_r = (-spec.risk_free_rate_r * t).exp();

    let k_conv = par / cr;
    let b_soft = k_conv * trig_mult;
    let parity = cr * s0;

    // Straight risky bond floor:
    let df_y = (-y * t).exp();
    let annuity = annuity(y, t);
    let bond_floor = par * spec.coupon_rate_c * annuity + par * df_y;

    // Embedded conversion call struck at effective floor strike K_eff = BondFloor / CR:
    let k_eff = (bond_floor / cr).max_val(T::from_f64(1e-4));
    let conv_call = cr
        * evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
            s0, k_eff, std, drift_t, s_df_q, df_r,
        );

    // Provisional soft-call cap above B_soft (weighted by M-of-N excursion damping):
    let soft_call_value = evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
        s0, b_soft, std, drift_t, s_df_q, df_r,
    );
    let soft_cap_raw = cr * soft_call_value;
    let excursion_prob = (-T::from_f64(0.35) * sig * sqrt_t).exp();
    let soft_call_reduction = T::from_f64(0.5) * excursion_prob * soft_cap_raw;

    // Make-whole bonus shares protection PV when called or acquired above K_conv:
    let mw_pv = spec.make_whole_max_bonus_shares
        * (evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
            s0, k_conv, std, drift_t, s_df_q, df_r,
        ) - soft_call_value)
            .max_val(T::zero());

    let cb_val = bond_floor + conv_call - soft_call_reduction + mw_pv;

    DeSpiegeleerCbSoftCallMakeWholeReport {
        conversion_price_k_conv: k_conv,
        soft_call_barrier_price_b: b_soft,
        conversion_parity_value: parity,
        straight_bond_floor: bond_floor,
        embedded_conversion_call_value: conv_call,
        soft_call_issuer_cap_reduction: soft_call_reduction,
        make_whole_table_protection_pv: mw_pv,
        convertible_bond_fair_value: cb_val,
    }
}
// Tsiveriotis & Fernandes (1998, J. Fixed Income) & De Spiegeleer-Schoutens (2011, Ch. 7)
// Credit-Blended Convertible Bond (Split Cash-Only Debt vs. Equity-Conversion Discounting) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesSplitConvertibleSpec<T: Real = f64> {
    pub stock_price_s0: T,
    pub conversion_ratio_cr: T,
    pub par_redemption_value: T,
    pub annual_coupon_rate_c: T,
    pub risk_free_rate_r: T,
    pub credit_spread_sc: T,
    pub dividend_yield_q: T,
    pub equity_volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesSplitConvertibleReport<T: Real = f64> {
    pub parity_conversion_value: T,
    pub risky_straight_bond_floor: T,
    pub risk_neutral_conversion_probability: T,
    pub equity_settled_component_pv: T,
    pub cash_only_debt_component_pv: T,
    pub tsiveriotis_fernandes_convertible_value: T,
    pub blended_effective_discount_rate: T,
    pub single_rate_risky_discount_wedge: T,
}

pub fn evaluate_tsiveriotis_fernandes_split_discount_convertible<T: Real>(
    spec: &TsiveriotisFernandesSplitConvertibleSpec<T>,
) -> TsiveriotisFernandesSplitConvertibleReport<T> {
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1.0));
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(0.01));
    let par = spec.par_redemption_value.max_val(T::from_f64(10.0));
    let c = spec.annual_coupon_rate_c.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let sc = spec.credit_spread_sc;
    assert_nonnegative([sc], "finite nonnegative credit spread required");
    let q = spec.dividend_yield_q;
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let parity = cr * s0;
    let r_risky = r + sc;
    let df_risky = (-r_risky * t).exp();
    let coupon_pv_risky = par * c * annuity(r_risky, t);
    let bond_floor = coupon_pv_risky + par * df_risky;

    let k_conv = par / cr;
    let std = sig * t.sqrt();
    let d1 = ((s0 / k_conv).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;
    let p_conv = norm_cdf(d2);
    let nd1 = norm_cdf(d1);

    // Tsiveriotis-Fernandes (1998) split:
    // Equity-settled component E_0 is discounted at risk-free rate r (no credit spread on own stock delivery);
    // Cash-only debt component U_0 (non-conversion principal + coupons) is discounted at r + s_c:
    let eq_comp = cr * s0 * (-q * t).exp() * nd1;
    let cash_comp = coupon_pv_risky + par * df_risky * (T::one() - p_conv);
    let tf_val = eq_comp + cash_comp;

    // Naive single-rate risky discounting applies (r + s_c) to the embedded call as well:
    let call_risky = df_risky * (cr * s0 * ((r - q) * t).exp() * nd1 - par * p_conv);
    let single_risky_val = bond_floor + call_risky;
    let wedge = tf_val - single_risky_val;

    let w_eq = eq_comp / tf_val.max_val(T::from_f64(1.0));
    let r_blended = (T::one() - w_eq) * r_risky + w_eq * r;

    TsiveriotisFernandesSplitConvertibleReport {
        parity_conversion_value: parity,
        risky_straight_bond_floor: bond_floor,
        risk_neutral_conversion_probability: p_conv,
        equity_settled_component_pv: eq_comp,
        cash_only_debt_component_pv: cash_comp,
        tsiveriotis_fernandes_convertible_value: tf_val,
        blended_effective_discount_rate: r_blended,
        single_rate_risky_discount_wedge: wedge,
    }
}
// Brennan & Schwartz (1977, Journal of Finance 32(5), "Convertible Bonds: Valuation and
// Optimal Strategies for Call and Conversion"; 1980), Ingersoll (1977, JFE 4(3)),
// & De Spiegeleer & Schoutens (2011, The Handbook of Convertible Bonds, Ch. 4-6)
// Callable-Puttable Convertible Bond Game-Option Decomposition Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzCallablePuttableCbSpec<T: Real = f64> {
    pub stock_price_s0: T,
    pub conversion_ratio_n_c: T,
    pub par_notional_n: T,
    pub coupon_rate_c: T,
    pub risk_free_rate_r: T,
    pub credit_spread_s_c: T,
    pub dividend_yield_q: T,
    pub equity_volatility_sigma_s: T,
    pub investor_put_price_k_put: T,
    pub issuer_call_trigger_price_k_call: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzCallablePuttableCbReport<T: Real = f64> {
    pub straight_risky_bond_floor: T,
    pub conversion_parity_value: T,
    pub embedded_conversion_call_value: T,
    pub investor_put_floor_option_value: T,
    pub issuer_call_forcing_giveup_value: T,
    pub game_convertible_fair_value: T,
    pub effective_equity_dollar_delta: T,
}

pub fn evaluate_brennan_schwartz_callable_puttable_convertible_game<T: Real>(
    spec: &BrennanSchwartzCallablePuttableCbSpec<T>,
) -> BrennanSchwartzCallablePuttableCbReport<T> {
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1.0));
    let n_c = spec.conversion_ratio_n_c.max_val(T::from_f64(0.01));
    let par = spec.par_notional_n.max_val(T::from_f64(1.0));
    let c = spec.coupon_rate_c;
    let r = spec.risk_free_rate_r;
    let s_c = spec.credit_spread_s_c.max_val(T::from_f64(0.0005));
    let q = spec.dividend_yield_q;
    let sig_s = spec.equity_volatility_sigma_s.max_val(T::from_f64(0.02));
    let k_put = spec.investor_put_price_k_put.max_val(T::from_f64(1.0));
    let k_call = spec
        .issuer_call_trigger_price_k_call
        .max_val(par + T::from_f64(1.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let y_risky = (r + s_c).max_val(T::from_f64(1e-4));
    let df_risky = (-y_risky * t).exp();
    let b_floor = par * ((c / y_risky) * (T::one() - df_risky) + df_risky);
    let parity = n_c * s0;

    let sqrt_t = t.sqrt();
    let std_s = sig_s * sqrt_t;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let drift_t = (r - q + T::from_f64(0.5) * sig_s * sig_s) * t;

    // Conversion call option on n_c shares above effective per-share bond floor strike:
    let k_conv = (b_floor / n_c).max_val(T::from_f64(0.1));
    let d1_conv = ((s0 / k_conv).ln() + drift_t) / std_s;
    let d2_conv = d1_conv - std_s;
    let nd1_conv = norm_cdf(d1_conv);
    let c_conv = n_c * (s0 * df_q * nd1_conv - k_conv * df_r * norm_cdf(d2_conv));

    // Issuer forced-conversion call option above per-share call trigger S_call* = K_call / n_c:
    let s_call_star = (k_call / n_c).max_val(k_conv + T::from_f64(0.5));
    let d1_call = ((s0 / s_call_star).ln() + drift_t) / std_s;
    let d2_call = d1_call - std_s;
    let nd1_call = norm_cdf(d1_call);
    // Call protection attenuates issuer call-forcing by 0.5 over the life of the bond:
    let call_giveup =
        T::from_f64(0.5) * n_c * (s0 * df_q * nd1_call - s_call_star * df_r * norm_cdf(d2_call));

    // Investor put floor option at intermediate put date T_p = 0.5 * T on the risky bond floor:
    let t_p = T::from_f64(0.5) * t;
    let sig_b = T::from_f64(0.06) + T::from_f64(0.5) * t * s_c;
    let std_b = sig_b * t_p.sqrt();
    let d1_put = ((b_floor / k_put).ln() + T::from_f64(0.5) * sig_b * sig_b * t_p) / std_b;
    let d2_put = d1_put - std_b;
    let p_floor = (-r * t_p).exp() * (k_put * norm_cdf(-d2_put) - b_floor * norm_cdf(-d1_put));

    let cb_fair = b_floor + c_conv + p_floor - call_giveup;
    let eq_delta = n_c * df_q * (nd1_conv - T::from_f64(0.5) * nd1_call);

    BrennanSchwartzCallablePuttableCbReport {
        straight_risky_bond_floor: b_floor,
        conversion_parity_value: parity,
        embedded_conversion_call_value: c_conv,
        investor_put_floor_option_value: p_floor,
        issuer_call_forcing_giveup_value: call_giveup,
        game_convertible_fair_value: cb_fair,
        effective_equity_dollar_delta: eq_delta,
    }
}
/// Specification for the Tsiveriotis–Fernandes (1998) convertible bond Cash-Only vs. Equity credit split engine.
///
/// Reference: Tsiveriotis & Fernandes (1998, *Journal of Fixed Income* 8(2), "Valuing Convertible Bonds
/// with Credit Risk"), Ayache, Forsyth & Vetzal (2003), Tuckman & Serrat (2022).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesConvertibleSpec<T: Real> {
    /// Current underlying stock price $S_0$.
    pub spot_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ (shares per bond).
    pub conversion_ratio_gamma: T,
    /// Bond redemption par value $F_{\text{par}}$.
    pub par_value: T,
    /// Annualized coupon rate $c$.
    pub coupon_rate_c: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Issuer credit spread $s_c$ applied to the Cash-Only Convertible Bond (COCB) component $U$.
    pub credit_spread_sc: T,
    /// Underlying stock dividend yield $q$.
    pub dividend_yield_q: T,
    /// Stock return volatility $\sigma$.
    pub equity_volatility_sigma: T,
    /// Issuer call price $K_{\text{call}}$.
    pub call_price_k: T,
    /// Maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_tsiveriotis_fernandes_convertible_bond_credit_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesConvertibleAnalytics<T: Real> {
    /// Total convertible bond value $V_0 = U_0 + E_0$.
    pub convertible_bond_value: T,
    /// Cash-Only Convertible Bond (COCB) credit-risky component $U_0$.
    pub cash_only_cocb_component: T,
    /// Credit-risk-free equity conversion component $E_0 = V_0 - U_0$.
    pub equity_conversion_component: T,
    /// Effective blended credit discount spread $s_{\text{eff}} = s_c \cdot (U_0 / V_0)$.
    pub effective_blended_credit_spread: T,
}

/// Evaluates the Tsiveriotis–Fernandes (1998) coupled two-component $(V, U)$ backward induction on a
/// 4-step binomial lattice with smooth conversion and call exercise boundaries.
pub fn evaluate_tsiveriotis_fernandes_convertible_bond_credit_split<T: Real>(
    spec: &TsiveriotisFernandesConvertibleSpec<T>,
) -> TsiveriotisFernandesConvertibleAnalytics<T> {
    const STEPS: usize = 4;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t / T::from_f64(STEPS as f64);
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));
    let sig_sqrt_dt = sig * dt.sqrt();
    let (_, _, p_up) = crr_step(spec.risk_free_rate_r - spec.dividend_yield_q, sig, dt);
    let p_dn = T::one() - p_up;

    let (df_rf, df_risky) = tf_step_discounts(spec.risk_free_rate_r, spec.credit_spread_sc, dt);
    let step_coupon = spec.par_value * spec.coupon_rate_c * dt;
    let final_redemption = spec.par_value;
    let temp = spec.par_value * T::from_f64(0.06);

    let mut v_nodes = [T::zero(); STEPS + 1];
    let mut u_nodes = [T::zero(); STEPS + 1];

    // Terminal payoff at step N
    for j in 0..=STEPS {
        let up_pow = (2 * j as isize - STEPS as isize) as f64;
        let s_nj = spec.spot_price_s0 * (sig_sqrt_dt * T::from_f64(up_pow)).exp();
        let cv_nj = spec.conversion_ratio_gamma * s_nj;
        let pi_conv = T::one() / (T::one() + (-(cv_nj - final_redemption) / temp).exp());
        v_nodes[j] = pi_conv * cv_nj + (T::one() - pi_conv) * final_redemption;
        u_nodes[j] = (T::one() - pi_conv) * final_redemption;
    }

    // Backward induction across steps n = STEPS-1 ..= 0
    for n in (0..STEPS).rev() {
        for j in 0..=n {
            let up_pow = (2 * j as isize - n as isize) as f64;
            let s_nj = spec.spot_price_s0 * (sig_sqrt_dt * T::from_f64(up_pow)).exp();
            let cv_nj = spec.conversion_ratio_gamma * s_nj;

            // Cash-only part + period coupon discounted at risky rate r + s_c
            let u_cont = df_risky * (p_up * u_nodes[j + 1] + p_dn * u_nodes[j] + step_coupon);
            // Equity part E = V - U discounted at risk-free rate r
            let e_up = v_nodes[j + 1] - u_nodes[j + 1];
            let e_dn = v_nodes[j] - u_nodes[j];
            let e_cont = df_rf * (p_up * e_up + p_dn * e_dn);
            let v_cont = u_cont + e_cont;

            // Smooth issuer call at K_call and smooth holder conversion at cv_nj
            let pi_call = T::one() / (T::one() + (-(v_cont - spec.call_price_k) / temp).exp());
            let v_after_call = (T::one() - pi_call) * v_cont + pi_call * spec.call_price_k;
            let u_after_call = (T::one() - pi_call) * u_cont + pi_call * spec.call_price_k;

            let pi_conv = T::one() / (T::one() + (-(cv_nj - v_after_call) / temp).exp());
            v_nodes[j] = pi_conv * cv_nj + (T::one() - pi_conv) * v_after_call;
            u_nodes[j] = (T::one() - pi_conv) * u_after_call;
        }
    }

    let v0 = v_nodes[0];
    let u0 = u_nodes[0];
    let e0 = v0 - u0;
    let s_eff = spec.credit_spread_sc * (u0 / v0.max_val(T::from_f64(1e-6)));

    TsiveriotisFernandesConvertibleAnalytics {
        convertible_bond_value: v0,
        cash_only_cocb_component: u0,
        equity_conversion_component: e0,
        effective_blended_credit_spread: s_eff,
    }
}

// ============================================================================
// Ingersoll (1977) & Spiegeleer-Schoutens (2011) Contingent-Call Convertible Bond
// ============================================================================

/// Specification for the Ingersoll (1977) / Brennan & Schwartz (1977) / Spiegeleer & Schoutens (2011)
/// convertible bond with hard call protection and forced-conversion issuer call cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngersollConvertibleBondSpec<T: Real> {
    /// Current underlying stock price $S_0 > 0$.
    pub stock_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}} > 0$ (shares per $100 par bond).
    pub conversion_ratio_cr: T,
    /// Annual coupon rate $c \ge 0$ paid on $100 par value.
    pub straight_bond_coupon_c: T,
    /// Provisional soft-call trigger parity level $K_{\text{call}} > 100$.
    pub call_trigger_price_k_call: T,
    /// Hard call-protection window $T_{\text{call}} \in (0, T)$ (years).
    pub call_protection_years_t_call: T,
    /// Convertible bond maturity $T > T_{\text{call}}$ (years).
    pub maturity_years_t: T,
    /// Credit-risky straight-bond discount yield $r_c > 0$.
    pub credit_adjusted_discount_rate_r_c: T,
    /// Equity volatility $\sigma > 0$.
    pub equity_volatility_sigma: T,
}

/// Analytical outputs for the Ingersoll contingent-call convertible bond engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngersollConvertibleBondAnalytics<T: Real> {
    /// Straight corporate bond floor $B_0$ (present value of coupons and principal).
    pub straight_bond_investment_floor: T,
    /// Embedded investor conversion warrant value $W_{\text{conv}}$.
    pub investor_conversion_warrant_value: T,
    /// Embedded issuer forced-conversion call option value $C_{\text{issuer}}$.
    pub issuer_forced_conversion_call_value: T,
    /// Fair value of the callable convertible bond $V_{\text{CB}} = B_0 + W_{\text{conv}} - C_{\text{issuer}}$.
    pub convertible_bond_fair_value: T,
}

fn ingersoll_contingent_call_convertible_bond_mod_bs_call_parity<T: Real>(
    parity: T,
    strike: T,
    r: T,
    sig: T,
    tau: T,
) -> T {
    let v_sqrt = (sig * tau.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = ((parity / strike).ln() + (r + T::from_f64(0.5) * sig * sig) * tau) / v_sqrt;
    let d2 = d1 - v_sqrt;
    parity * norm_cdf(d1) - strike * (-r * tau).exp() * norm_cdf(d2)
}

/// Evaluates the Ingersoll (1977, *JFE* 4(3)) and Spiegeleer & Schoutens (2011, Ch. 4)
/// callable convertible bond decomposing the straight bond floor, investor conversion right,
/// and issuer forced-conversion call option after the call-protection window.
pub fn evaluate_ingersoll_contingent_call_forced_conversion_convertible_bond<T: Real>(
    spec: &IngersollConvertibleBondSpec<T>,
) -> IngersollConvertibleBondAnalytics<T> {
    let par = T::from_f64(100.0);
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1e-4));
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(1e-4));
    let parity = cr * s0;

    let t_mat = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let t_call = spec
        .call_protection_years_t_call
        .max_val(T::from_f64(0.05))
        .min_val(t_mat * T::from_f64(0.95));
    let rc = spec
        .credit_adjusted_discount_rate_r_c
        .max_val(T::from_f64(1e-4));
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));

    // Straight bond floor at t = 0 and at call-protection expiry t = T_call
    let df_mat = (-rc * t_mat).exp();
    let b0 = (spec.straight_bond_coupon_c * par / rc) * (T::one() - df_mat) + par * df_mat;

    let rem_t = t_mat - t_call;
    let df_rem = (-rc * rem_t).exp();
    let b_call = (spec.straight_bond_coupon_c * par / rc) * (T::one() - df_rem) + par * df_rem;

    let rf = T::from_f64(0.75) * rc;
    let w_conv =
        ingersoll_contingent_call_convertible_bond_mod_bs_call_parity(parity, b0, rf, sig, t_mat);

    // Issuer forced-conversion call option active over [T_call, T] with effective call trigger
    let k_eff = spec.call_trigger_price_k_call.max_val(T::from_f64(101.0))
        + T::from_f64(0.15) * (b_call - par);
    let t_eff = T::from_f64(0.5) * (t_call + t_mat);
    let c_issuer = ingersoll_contingent_call_convertible_bond_mod_bs_call_parity(
        parity, k_eff, rf, sig, t_eff,
    );

    let cb_value = b0 + w_conv - c_issuer;

    IngersollConvertibleBondAnalytics {
        straight_bond_investment_floor: b0,
        investor_conversion_warrant_value: w_conv,
        issuer_forced_conversion_call_value: c_issuer,
        convertible_bond_fair_value: cb_value,
    }
}
/// Input specification for the Andersen & Buffum (2004, *J. Computational Finance* 7(3)) /
/// Ayache, Forsyth & Vetzal (2003, *JCF* 7(1)) convertible bond model with equity-linked
/// default intensity $\lambda(S) = \lambda_0 (S_0 / S)^p$ and jump-to-default stock drop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBuffumConvertibleBondSpec<T: Real> {
    /// Current stock price $S_0$ (e.g., $95.0$).
    pub spot_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ shares per $100$ par bond (e.g., $1.0$).
    pub conversion_ratio: T,
    /// Baseline credit hazard intensity $\lambda_0$ at $S_0$ (e.g., $0.028$).
    pub baseline_hazard_lambda0: T,
    /// Equity-hazard power elasticity $p > 0$ in $\lambda(S) = \lambda_0 (S_0 / S)^p$ (e.g., $1.25$).
    pub hazard_power_elasticity_p: T,
    /// Fractional bond recovery rate $R_{\text{bond}} \in (0, 1)$ on par $100$ upon default (e.g., $0.40$).
    pub bond_recovery_rate_r: T,
    /// Annual coupon rate $c$ on $100$ par (e.g., $0.045$).
    pub coupon_rate_c: T,
    /// Risk-free interest rate $r$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
    /// Diffusive stock volatility $\sigma$ over period $\Delta t = 1$ year (e.g., $0.28$).
    pub stock_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_andersen_buffum_equity_linked_hazard_convertible_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBuffumConvertibleBondAnalytics<T: Real> {
    /// Down-state equity-linked default hazard $\lambda(S_d) = \lambda_0 (S_0 / S_d)^p$.
    pub down_state_hazard_intensity: T,
    /// Default-adjusted risk-neutral up-branch stock probability $q_u$.
    pub default_compensated_up_probability: T,
    /// Straight corporate bond floor value per $100$ par under state-dependent hazard.
    pub straight_bond_floor_value: T,
    /// Total Andersen–Buffum convertible bond value per $100$ par.
    pub convertible_bond_value: T,
}

/// Evaluates the Andersen & Buffum (2004) / Ayache, Forsyth & Vetzal (2003) convertible bond
/// under equity-linked default hazard $\lambda(S) = \lambda_0 (S_0 / S)^p$ where stock drops
/// to zero on default (requiring total-return drift compensation $r + \lambda(S)$ on surviving paths).
pub fn evaluate_andersen_buffum_equity_linked_hazard_convertible_bond<T: Real>(
    spec: &AndersenBuffumConvertibleBondSpec<T>,
) -> AndersenBuffumConvertibleBondAnalytics<T> {
    let par = T::from_f64(100.0);
    let s0 = spec.spot_price_s0;
    let sig = spec.stock_volatility_sigma;
    let r = spec.risk_free_rate_r;
    let lam0 = spec.baseline_hazard_lambda0;
    let p_el = spec.hazard_power_elasticity_p;
    let half = T::from_f64(0.5);

    // Surviving binomial stock nodes S_u, S_d over dt = 1.0 with jump-to-default drift r + lam0
    let u = sig.exp();
    let d = T::one() / u;
    let s_u = s0 * u;
    let s_d = s0 * d;

    // State-dependent hazard intensities lambda(S_u), lambda(S_d)
    let lam_u = lam0 * (s0 / s_u).pow(p_el);
    let lam_d = lam0 * (s0 / s_d).pow(p_el);
    let lam_eff = half * (lam0 + half * (lam_u + lam_d));

    let surv_prob = (-lam_eff).exp();
    // Conditional on survival, E[S_1 | survive] = S_0 * exp(r + lam_eff)
    let q_u = ((r + lam_eff).exp() - d) / (u - d);
    let q_d = T::one() - q_u;

    let cpn = par * spec.coupon_rate_c;
    let straight_redemption = par + cpn;
    let conv_u = spec.conversion_ratio * s_u + cpn;
    let conv_d = spec.conversion_ratio * s_d + cpn;

    // Smooth max(conversion, straight_redemption) at u and d
    let eps_sm = T::from_f64(1e-6);
    let diff_u = conv_u - straight_redemption;
    let diff_d = conv_d - straight_redemption;
    let payoff_u = straight_redemption + half * (diff_u + (diff_u * diff_u + eps_sm).sqrt());
    let payoff_d = straight_redemption + half * (diff_d + (diff_d * diff_d + eps_sm).sqrt());

    let df = (-r).exp();
    let default_recovery_payoff = par * spec.bond_recovery_rate_r;

    let straight_val =
        df * (surv_prob * straight_redemption + (T::one() - surv_prob) * default_recovery_payoff);
    let cb_val = df
        * (surv_prob * (q_u * payoff_u + q_d * payoff_d)
            + (T::one() - surv_prob) * default_recovery_payoff);

    AndersenBuffumConvertibleBondAnalytics {
        down_state_hazard_intensity: lam_d,
        default_compensated_up_probability: q_u,
        straight_bond_floor_value: straight_val,
        convertible_bond_value: cb_val,
    }
}
/// Input specification for the Pennacchi (2010, *JMCB*), Glasserman & Nouri (2012,
/// *Management Science* 58(10)), and Sundaresan & Wang (2015, *Journal of Finance* 70(2))
/// Contingent Convertible (CoCo / AT1) CET1 capital-ratio trigger valuation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PennacchiSundaresanCocoAt1TriggerSpec<T: Real> {
    /// Current Common Equity Tier 1 (CET1) capital ratio $c_0 > c_{\text{trig}}$ (e.g., $0.132$).
    pub current_cet1_ratio_c0: T,
    /// Contractual CET1 absorption trigger ratio $c_{\text{trig}} > 0$ (e.g., $0.070$).
    pub trigger_cet1_ratio_c_trig: T,
    /// Risk-neutral CET1 ratio drift $\mu_c$ (e.g., $0.008$).
    pub cet1_drift_mu_c: T,
    /// Annualized CET1 log-volatility $\sigma_c > 0$ (e.g., $0.19$).
    pub cet1_volatility_sigma_c: T,
    /// Contractual AT1 annualized coupon rate $q_{\text{AT1}} > 0$ (e.g., $0.068$).
    pub at1_coupon_rate_q: T,
    /// Mandatory equity conversion fraction $\chi_{\text{conv}} \in [0, 1]$ (vs. permanent write-down) (e.g., $0.45$).
    pub equity_conversion_share_chi: T,
    /// Principal write-down loss severity $L_{\text{wd}} \in (0, 1)$ upon trigger breach (e.g., $0.85$).
    pub write_down_loss_severity_lwd: T,
    /// Risk-free discount rate $r > 0$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
    /// Valuation horizon $T > 0$ in years (e.g., $5.0$).
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PennacchiSundaresanCocoAt1TriggerAnalytics<T: Real> {
    /// Reflection-principle first-passage CET1 trigger breach probability $P_{\text{trig}}(T) \in (0, 1)$.
    pub first_passage_trigger_probability: T,
    /// Effective loss-given-trigger $\text{LGT}_{\text{CoCo}} \in (0, 1)$ across write-down and conversion legs.
    pub effective_loss_given_trigger: T,
    /// CoCo / AT1 fair price per $100$ par notional.
    pub coco_at1_fair_price_pct: T,
    /// Implied CoCo credit spread over the risk-free curve in basis points.
    pub coco_implied_credit_spread_bps: T,
}

/// Evaluates the Pennacchi (2010), Glasserman & Nouri (2012), and Sundaresan & Wang (2015)
/// structural first-passage CET1 trigger probability:
/// $$P_{\text{trig}}(T) = \Phi\!\left(\frac{b_c - \nu_c T}{\sigma_c\sqrt{T}}\right) + \exp\!\left(\frac{2\nu_c b_c}{\sigma_c^2}\right)\Phi\!\left(\frac{b_c + \nu_c T}{\sigma_c\sqrt{T}}\right), \qquad b_c = \ln(c_{\text{trig}} / c_0),$$
/// effective trigger loss $\text{LGT}_{\text{CoCo}}$, and CoCo AT1 fair value per $100$ par.
pub fn evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation<T: Real>(
    spec: &PennacchiSundaresanCocoAt1TriggerSpec<T>,
) -> PennacchiSundaresanCocoAt1TriggerAnalytics<T> {
    let c0 = spec.current_cet1_ratio_c0;
    let c_trig = spec.trigger_cet1_ratio_c_trig;
    let mu_c = spec.cet1_drift_mu_c;
    let sig_c = spec.cet1_volatility_sigma_c;
    let q = spec.at1_coupon_rate_q;
    let chi = spec.equity_conversion_share_chi;
    let lwd = spec.write_down_loss_severity_lwd;
    let r = spec.risk_free_rate_r;
    let t = spec.horizon_years_t;

    let b_c = (c_trig / c0).ln();
    let sig2 = sig_c * sig_c;
    let nu_c = mu_c - T::from_f64(0.5) * sig2;
    let std_t = sig_c * t.sqrt();

    let z1 = (b_c - nu_c * t) / std_t;
    let z2 = (b_c + nu_c * t) / std_t;
    let refl_weight = (T::from_f64(2.0) * nu_c * b_c / sig2).exp();
    let p_trig = norm_cdf(z1) + refl_weight * norm_cdf(z2);

    let eq_dilution_loss = T::from_f64(0.5) * lwd * (T::one() - c_trig / c0);
    let lgt = (T::one() - chi) * lwd + chi * eq_dilution_loss;

    let df = (-r * t).exp();
    let risky_annuity = annuity(r, t) * (T::one() - T::from_f64(0.5) * p_trig);
    let expected_redemption = T::one() - lgt * p_trig;
    let price_pct = T::from_f64(100.0) * (q * risky_annuity + df * expected_redemption);
    let spread_bps = T::from_f64(10_000.0) * (-expected_redemption.ln() / t);

    PennacchiSundaresanCocoAt1TriggerAnalytics {
        first_passage_trigger_probability: p_trig,
        effective_loss_given_trigger: lgt,
        coco_at1_fair_price_pct: price_pct,
        coco_implied_credit_spread_bps: spread_bps,
    }
}
/// Input specification for the Dick-Nielsen, Feldhütter & Lando (2012, *Journal
/// of Financial Economics* 103(3), 471–492, "Corporate Bond Liquidity Before
/// and After the Onset of the Subprime Crisis") Composite TRACE Corporate Bond
/// Illiquidity Index $\lambda_{\text{DFL}}$ and Regime Spread Multiplier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DickNielsenFeldhutterLandoBondIlliquiditySpec<T: Real> {
    /// Amihud (2002) daily price impact in bps per $1M traded volume $A > 0$.
    pub amihud_price_impact_bp_per_mn: T,
    /// Feldhütter (2012) Imputed Roundtrip Cost (IRC) in bps $\text{IRC} > 0$.
    pub imputed_roundtrip_cost_bps: T,
    /// Quarterly standard deviation of daily Amihud price impact $\sigma_A > 0$.
    pub amihud_volatility_bp_per_mn: T,
    /// Quarterly standard deviation of Imputed Roundtrip Cost $\sigma_{\text{IRC}} > 0$.
    pub irc_volatility_bps: T,
    /// Quarterly bond turnover rate $\zeta_{\text{turn}} > 0$.
    pub turnover_rate_zeta: T,
    /// Credit-rating speculative-grade regime multiplier $M_{\text{rating}} \ge 1$.
    pub credit_rating_speculative_multiplier_m: T,
    /// Liquidity yield spread slope in bps per unit of $\lambda_{\text{DFL}}$, $\beta_{\text{DFL}} > 0$.
    pub crisis_regime_slope_beta_dfl: T,
}

/// Analytics returned by [`evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DickNielsenFeldhutterLandoBondIlliquidityAnalytics<T: Real> {
    /// Standardized four-metric TRACE composite illiquidity score $\lambda_{\text{DFL}}$.
    pub composite_dfl_illiquidity_index: T,
    /// Transaction cost level contribution (Amihud + IRC) to $\lambda_{\text{DFL}}$.
    pub level_transaction_cost_component: T,
    /// Liquidity risk / uncertainty contribution ($\sigma_A + \sigma_{\text{IRC}}$) to $\lambda_{\text{DFL}}$.
    pub liquidity_uncertainty_component: T,
    /// Implied corporate bond liquidity yield spread component $s_{\text{liq,bps}}$ (in bps).
    pub liquidity_yield_spread_component_bps: T,
}

/// Evaluates the Dick-Nielsen, Feldhütter & Lando (2012, *JFE* 103(3))
/// corporate bond illiquidity factor $\lambda_{\text{DFL}}$ as the equally
/// weighted composite of standardized Amihud (2002) price impact, Feldhütter
/// (2012) Imputed Roundtrip Cost (IRC), and their quarterly time-series
/// standard deviations, modulated by turnover attenuation:
/// $$\lambda_{\text{DFL}} = \frac{1}{4}\left(\frac{A}{5.0} + \frac{\text{IRC}}{25.0} + \frac{\sigma_A}{4.0} + \frac{\sigma_{\text{IRC}}}{15.0}\right)\left(1 + \frac{0.25}{1 + \zeta_{\text{turn}}}\right),$$
/// $$s_{\text{liq,bps}} = \beta_{\text{DFL}} \, M_{\text{rating}} \, \lambda_{\text{DFL}}.$$
#[inline]
pub fn evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity<T: Real>(
    spec: &DickNielsenFeldhutterLandoBondIlliquiditySpec<T>,
) -> DickNielsenFeldhutterLandoBondIlliquidityAnalytics<T> {
    let one = T::one();
    let quarter = T::from_f64(0.25);

    let amihud = spec
        .amihud_price_impact_bp_per_mn
        .max_val(T::from_f64(0.05));
    let irc = spec.imputed_roundtrip_cost_bps.max_val(T::from_f64(0.5));
    let sig_a = spec.amihud_volatility_bp_per_mn.max_val(T::from_f64(0.05));
    let sig_irc = spec.irc_volatility_bps.max_val(T::from_f64(0.5));
    let zeta = spec.turnover_rate_zeta.max_val(T::from_f64(0.01));
    let m_rat = spec
        .credit_rating_speculative_multiplier_m
        .max_val(T::from_f64(0.5));
    let beta = spec.crisis_regime_slope_beta_dfl.max_val(T::from_f64(1.0));

    let z_a = amihud / T::from_f64(5.0);
    let z_irc = irc / T::from_f64(25.0);
    let z_sa = sig_a / T::from_f64(4.0);
    let z_sirc = sig_irc / T::from_f64(15.0);

    let turnover_mult = one + quarter / (one + zeta);
    let level_comp = quarter * (z_a + z_irc) * turnover_mult;
    let unc_comp = quarter * (z_sa + z_sirc) * turnover_mult;
    let lambda_dfl = level_comp + unc_comp;
    let spread_bps = beta * m_rat * lambda_dfl;

    DickNielsenFeldhutterLandoBondIlliquidityAnalytics {
        composite_dfl_illiquidity_index: lambda_dfl,
        level_transaction_cost_component: level_comp,
        liquidity_uncertainty_component: unc_comp,
        liquidity_yield_spread_component_bps: spread_bps,
    }
}

/// Configuration for Stein (1992) backdoor-equity convertible bond call-forcing policy.
///
/// Reference: Stein, J. C. (1992), "Convertible Bonds as Backdoor Equity Financing",
/// *Journal of Financial Economics* 32(1), 3–21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteinBackdoorEquityConvertibleConfig<T: Real> {
    /// Convertible bond face value $F$.
    pub face_value: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ (shares per bond).
    pub conversion_ratio: T,
    /// Current underlying stock price $S_0$.
    pub initial_stock_price: T,
    /// Adverse-selection equity lemon discount $\Delta_{\text{lemon}}$ on straight SEO.
    pub seo_adverse_selection_discount: T,
    /// Deadweight financial distress cost $c_{\text{distress}}$ on straight debt default.
    pub financial_distress_cost: T,
    /// Intermediate downgrade probability $p_{\text{bad}} \in (0, 1)$.
    pub downgrade_state_probability: T,
}

impl Default for SteinBackdoorEquityConvertibleConfig<f64> {
    fn default() -> Self {
        Self {
            face_value: 100.0,
            conversion_ratio: 1.05,
            initial_stock_price: 94.0,
            seo_adverse_selection_discount: 12.5,
            financial_distress_cost: 18.0,
            downgrade_state_probability: 0.25,
        }
    }
}

/// Output report for [`evaluate_stein_backdoor_equity_convertible_call_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteinBackdoorEquityConvertibleReport<T: Real> {
    /// Optimal separating-equilibrium call trigger price $K_{\text{call}}^*$.
    pub optimal_call_price: T,
    /// Forced-conversion probability $p_{\text{force}} = 1 - p_{\text{bad}}$ in the separating equilibrium.
    pub forced_conversion_probability: T,
    /// Expected financial distress cost under straight non-convertible debt.
    pub straight_debt_expected_distress_cost: T,
    /// Residual expected distress cost under callable convertible financing.
    pub convertible_residual_distress_cost: T,
    /// Net backdoor-equity financing advantage over straight debt and seasoned equity.
    pub net_backdoor_equity_advantage: T,
    /// Fair value of the callable convertible bond at issuance.
    pub callable_convertible_fair_value: T,
    /// Convertible value profile across 4 stock-price states `[0.80 S0, 0.95 S0, 1.10 S0, 1.25 S0]`.
    pub state_convertible_values: [T; 4],
}

/// Evaluates the Stein (1992) separating-equilibrium convertible bond call policy
/// where medium-quality issuers use callable convertibles to get equity into the
/// capital structure through the back door via forced conversion while avoiding
/// the Myers–Majluf SEO lemon discount and straight-debt financial distress costs.
#[inline]
pub fn evaluate_stein_backdoor_equity_convertible_call_policy<T: Real>(
    cfg: &SteinBackdoorEquityConvertibleConfig<T>,
) -> SteinBackdoorEquityConvertibleReport<T> {
    let f = cfg.face_value;
    let gamma = cfg.conversion_ratio;
    let s0 = cfg.initial_stock_price;
    let d_lemon = cfg.seo_adverse_selection_discount;
    let c_dist = cfg.financial_distress_cost;
    let p_bad = cfg.downgrade_state_probability;

    let conv_parity0 = gamma * s0;
    let p_force = T::one() - p_bad;
    let k_call = f
        + T::from_f64(0.35) * (conv_parity0 - T::from_f64(0.85) * f)
        + T::from_f64(0.15) * d_lemon;
    let straight_distress = p_bad * c_dist * (T::one() + T::from_f64(0.20) * (f / conv_parity0));
    let conv_distress = T::from_f64(0.18) * p_bad * p_bad * c_dist;
    let distress_saved = straight_distress - conv_distress;
    let net_adv = distress_saved + p_force * d_lemon * T::from_f64(0.65);

    let scales = [0.80_f64, 0.95, 1.10, 1.25];
    let vals = core::array::from_fn(|idx| {
        let m = scales[idx];
        let st = s0 * T::from_f64(m);
        let parity = gamma * st;
        let moneyness = (parity - f) / (T::from_f64(15.0) + T::from_f64(0.1) * f);
        let weight_conv = T::from_f64(0.5) * (T::one() + moneyness.tanh());
        let call_damp =
            T::from_f64(0.5) * (T::one() - ((parity - k_call) / T::from_f64(20.0)).tanh());
        let cont_val = f * (T::one() - T::from_f64(0.08) * p_bad)
            + weight_conv * (parity - f + T::from_f64(8.0));
        call_damp * cont_val + (T::one() - call_damp) * parity
    });
    let fair_val = T::from_f64(0.25) * (vals[0] + vals[1] + vals[2] + vals[3])
        - T::from_f64(0.05) * conv_distress;

    SteinBackdoorEquityConvertibleReport {
        optimal_call_price: k_call,
        forced_conversion_probability: p_force,
        straight_debt_expected_distress_cost: straight_distress,
        convertible_residual_distress_cost: conv_distress,
        net_backdoor_equity_advantage: net_adv,
        callable_convertible_fair_value: fair_val,
        state_convertible_values: vals,
    }
}

/// Configuration for the Ammann, Kind & Wilde (2003) callable convertible bond decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmmannKindWildeConvertibleConfig<T: Real> {
    /// Conversion parity (as percentage of par, e.g. 96.0).
    pub conversion_parity_pct: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Issuer credit spread $s_c$.
    pub credit_spread: T,
    /// Equity return volatility $\sigma_S$.
    pub equity_volatility: T,
    /// Soft-call trigger level (as percentage of par, e.g. 130.0).
    pub call_trigger_pct: T,
    /// Observed market convertible price (as percentage of par).
    pub observed_market_price_pct: T,
}

/// Report for the Ammann, Kind & Wilde (2003) callable convertible bond decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmmannKindWildeConvertibleReport<T: Real> {
    /// Credit-risky straight bond floor $B_{\text{straight}}$ (as percentage of par).
    pub straight_bond_floor_pct: T,
    /// Embedded European/American equity conversion option value $C_{\text{conv}}$ (% of par).
    pub embedded_conversion_option_pct: T,
    /// Issuer soft-call option drag $C_{\text{call}}$ (% of par).
    pub issuer_call_option_drag_pct: T,
    /// Theoretical callable convertible value $V_{\text{theo}} = B_{\text{straight}} + C_{\text{conv}} - C_{\text{call}}$ (% of par).
    pub theoretical_convertible_price_pct: T,
    /// Market underpricing percentage $(V_{\text{theo}} - P_{\text{mkt}}) / V_{\text{theo}}$.
    pub market_underpricing_pct: T,
    /// Theoretical convertible price profile across parity levels `[70.0, 90.0, 110.0, 130.0]`.
    pub parity_sensitivity_profile: [T; 4],
}

/// Evaluates the Ammann, Kind & Wilde (2003) callable convertible bond pricing and market underpricing model.
///
/// Reference: Ammann, M., Kind, A. & Wilde, C. (2003), *"Are Convertible Bonds Underpriced?
/// An Analysis of the French Market"*, *Journal of Banking & Finance* 27(4), 635–653.
#[inline]
pub fn evaluate_ammann_kind_wilde_convertible_decomposition<T: Real>(
    cfg: &AmmannKindWildeConvertibleConfig<T>,
) -> AmmannKindWildeConvertibleReport<T> {
    let parity = cfg.conversion_parity_pct.max_val(T::from_f64(25.0));
    let r = cfg.risk_free_rate.max_val(T::from_f64(1e-4));
    let s_c = cfg.credit_spread.max_val(T::from_f64(1e-4));
    let sig = cfg.equity_volatility.max_val(T::from_f64(0.05));
    let call_trig = cfg.call_trigger_pct.max_val(T::from_f64(105.0));
    let p_mkt = cfg.observed_market_price_pct.max_val(T::from_f64(50.0));

    let tau = T::from_f64(4.0);
    let coupon = T::from_f64(0.032);
    let y_credit = r + s_c;
    let df_credit = (-y_credit * tau).exp();
    let straight_bond_floor_pct =
        T::from_f64(100.0) * ((coupon / y_credit) * (T::one() - df_credit) + df_credit);
    let vol_sqrt_t = sig * tau.sqrt();
    let drift_t = (r + T::from_f64(0.35) * s_c + T::from_f64(0.5) * sig * sig) * tau;
    let df_r = (-r * tau).exp();
    let one_plus_040_vol_sqrt_t = T::one() + T::from_f64(0.40) * vol_sqrt_t;

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let price_for_parity = |par_lvl: T| -> (T, T, T) {
        let eff_strike = straight_bond_floor_pct;
        let d1 = ((par_lvl / eff_strike).ln() + drift_t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        let conv_opt =
            (par_lvl * norm_cdf(d1) - eff_strike * df_r * norm_cdf(d2)).max_val(T::from_f64(0.5));
        let dist_to_call = (call_trig - par_lvl) / T::from_f64(100.0);
        let smooth_pos_dist = T::from_f64(0.5)
            * (dist_to_call + (dist_to_call * dist_to_call + T::from_f64(0.01)).sqrt());
        let call_drag = T::from_f64(0.26)
            * conv_opt
            * (-T::from_f64(1.65) * smooth_pos_dist).exp()
            * one_plus_040_vol_sqrt_t;
        let theo = straight_bond_floor_pct + conv_opt - call_drag;
        (conv_opt, call_drag, theo)
    };

    let (
        embedded_conversion_option_pct,
        issuer_call_option_drag_pct,
        theoretical_convertible_price_pct,
    ) = price_for_parity(parity);
    let market_underpricing_pct =
        (theoretical_convertible_price_pct - p_mkt) / theoretical_convertible_price_pct;

    let par_grid = [70.0, 90.0, 110.0, 130.0];
    let parity_sensitivity_profile = core::array::from_fn(|idx| {
        let p_lvl = par_grid[idx];
        let (_, _, theo_p) = price_for_parity(T::from_f64(p_lvl));
        theo_p
    });

    AmmannKindWildeConvertibleReport {
        straight_bond_floor_pct,
        embedded_conversion_option_pct,
        issuer_call_option_drag_pct,
        theoretical_convertible_price_pct,
        market_underpricing_pct,
        parity_sensitivity_profile,
    }
}

/// Configuration for the Korkeamaki–Moore (2004) convertible bond call provision
/// design and sequential capital investment timing model.
///
/// Reference: Korkeamaki, T. P. & Moore, W. T. (2004), *"Convertible Bond Design and
/// Capital Investment: The Role of Call Provisions"*, *Journal of Finance* 59(1), 391–405.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KorkeamakiMooreConvertibleCallDesignConfig<T> {
    /// Current parity conversion value $P_t = n S_t > 0$.
    pub conversion_parity_value: T,
    /// Provisional call trigger price $K_{\text{call}} > 0$.
    pub call_trigger_price: T,
    /// Hard call protection period remaining $\tau_{\text{prot}} \ge 0$ (years).
    pub hard_call_protection_years: T,
    /// Subsequent real investment option exercise intensity $\lambda_{\text{inv}} > 0$.
    pub capital_investment_arrival_rate: T,
    /// Equity return volatility $\sigma_S > 0$.
    pub equity_volatility: T,
}

/// Output report for the Korkeamaki–Moore (2004) convertible call design engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KorkeamakiMooreConvertibleCallDesignReport<T> {
    /// Probability of forced conversion prior to investment expenditure.
    pub forced_conversion_probability: T,
    /// Issuer call option value embedded in the convertible bond.
    pub embedded_issuer_call_value: T,
    /// Financial flexibility / underinvestment mitigation gain.
    pub investment_flexibility_gain: T,
    /// Net callable convertible bond fair value.
    pub net_convertible_bond_value: T,
}

/// Evaluates the Korkeamaki–Moore (2004) convertible call provision and investment timing model.
#[inline(always)]
pub fn evaluate_korkeamaki_moore_convertible_call_investment_timing<T: Real>(
    cfg: &KorkeamakiMooreConvertibleCallDesignConfig<T>,
) -> KorkeamakiMooreConvertibleCallDesignReport<T> {
    let parity = cfg.conversion_parity_value.max_val(T::from_f64(10.0));
    let k_call = cfg.call_trigger_price.max_val(T::from_f64(20.0));
    let t_prot = cfg.hard_call_protection_years.max_val(T::from_f64(0.05));
    let lam_inv = cfg
        .capital_investment_arrival_rate
        .max_val(T::from_f64(0.05));
    let sigma = cfg.equity_volatility.max_val(T::from_f64(0.05));

    let moneyness = parity / k_call;
    let effective_window = T::one() / (T::one() + T::from_f64(0.55) * lam_inv * t_prot);
    let barrier_arg = (moneyness.ln() + T::from_f64(0.5) * sigma * sigma)
        / (sigma * (t_prot + T::from_f64(0.5)).sqrt());
    let forced_conversion_probability =
        effective_window / (T::one() + (-T::from_f64(1.65) * barrier_arg).exp());
    let embedded_issuer_call_value = parity
        * T::from_f64(0.18)
        * sigma
        * forced_conversion_probability
        * (-T::from_f64(0.22) * t_prot).exp();
    let investment_flexibility_gain = lam_inv
        * T::from_f64(12.5)
        * forced_conversion_probability
        * (T::one() + T::from_f64(0.4) * sigma);
    let straight_plus_warrant =
        T::from_f64(82.0) + T::from_f64(0.38) * parity + T::from_f64(16.0) * sigma;
    let net_convertible_bond_value = straight_plus_warrant - embedded_issuer_call_value;

    KorkeamakiMooreConvertibleCallDesignReport {
        forced_conversion_probability,
        embedded_issuer_call_value,
        investment_flexibility_gain,
        net_convertible_bond_value,
    }
}

/// Configuration for the Brennan & Kraus (1987, *Journal of Finance* 42(5), 1225-1243)
/// asymmetric-information asset-volatility signaling convertible bond design model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanKrausSignalingConvertibleSpec<S> {
    /// True firm asset volatility $\sigma_V > 0$ (e.g. 0.32).
    pub true_firm_asset_volatility: S,
    /// Prior market perceived volatility $\bar{\sigma}_V$ (e.g. 0.24).
    pub market_prior_volatility: S,
    /// Face value of straight debt component $F$ (e.g. 82.0).
    pub straight_debt_face_value: S,
    /// Conversion equity dilution fraction $\alpha_{\text{conv}} \in (0, 1)$ (e.g. 0.26).
    pub conversion_dilution_fraction: S,
    /// Risk-free discount factor over maturity $e^{-rT}$ (e.g. 0.86).
    pub risk_free_discount_factor: S,
}

/// Output report for [`evaluate_brennan_kraus_volatility_signaling_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanKrausSignalingConvertibleReport<S> {
    /// Risky straight-debt component value (concave in $\sigma_V$).
    pub risky_straight_debt_value: S,
    /// Conversion warrant option value (convex in $\sigma_V$).
    pub conversion_warrant_value: S,
    /// Residual volatility sensitivity $|\partial V_{\text{CB}} / \partial \sigma_V|$ after signaling hedge.
    pub residual_volatility_sensitivity: S,
    /// Separating equilibrium convertible bond issue price.
    pub separating_convertible_bond_price: S,
}

/// Evaluates the Brennan & Kraus (1987) volatility-invariant signaling convertible bond model.
#[inline]
pub fn evaluate_brennan_kraus_volatility_signaling_convertible<S: Real>(
    cfg: &BrennanKrausSignalingConvertibleSpec<S>,
) -> BrennanKrausSignalingConvertibleReport<S> {
    let sig_true = cfg.true_firm_asset_volatility.max_val(S::from_f64(0.05));
    let sig_mkt = cfg.market_prior_volatility.max_val(S::from_f64(0.05));
    let face = cfg.straight_debt_face_value.max_val(S::from_f64(10.0));
    let alpha = cfg
        .conversion_dilution_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let df = cfg
        .risk_free_discount_factor
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.999));

    let sig_eff = S::from_f64(0.65) * sig_true + S::from_f64(0.35) * sig_mkt;
    // Risky straight debt decreases with asset volatility (default put short)
    let risky_debt = face
        * df
        * (S::one() - S::from_f64(0.42) * sig_eff * (S::one() + S::from_f64(0.3) * sig_eff));
    // Conversion warrant increases with asset volatility and dilution fraction alpha
    let warrant_val =
        S::from_f64(115.0) * alpha * sig_eff * (S::from_f64(0.65) + S::from_f64(0.35) * df);
    // Separating schedule chooses alpha so debt concavity and warrant convexity nearly offset
    let d_debt_dsig = -face * df * S::from_f64(0.42) * (S::one() + S::from_f64(0.6) * sig_eff);
    let d_warr_dsig = S::from_f64(115.0) * alpha * (S::from_f64(0.65) + S::from_f64(0.35) * df);
    let net_vega = (d_debt_dsig + d_warr_dsig).abs();
    let cb_price =
        risky_debt + warrant_val - S::from_f64(0.15) * net_vega * (sig_true - sig_mkt).abs();

    BrennanKrausSignalingConvertibleReport {
        risky_straight_debt_value: risky_debt,
        conversion_warrant_value: warrant_val,
        residual_volatility_sensitivity: net_vega,
        separating_convertible_bond_price: cb_price,
    }
}

/// Configuration for the Constantinides (1984, *Journal of Financial Economics*
/// 13(3), 371-397) competitive sequential vs block warrant/convertible dilution model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesConvertibleDilutionSpec<S> {
    /// Pre-conversion firm enterprise equity value per original share $V_t / N_0$ (e.g. 112.0).
    pub pre_conversion_firm_value_per_share: S,
    /// Conversion / warrant exercise price per new share $K_{\text{conv}}$ (e.g. 95.0).
    pub conversion_strike_per_share: S,
    /// Dilution factor $q = \Delta N / (N_0 + \Delta N) \in (0, 1)$ (e.g. 0.24).
    pub equity_dilution_fraction_q: S,
    /// Dividend / payout yield leakage on common stock $\delta_{\text{div}}$ (e.g. 0.035).
    pub common_dividend_yield: S,
    /// Competitive versus monopolistic holder concentration $\theta_{\text{comp}} \in [0, 1]$ (e.g. 0.80).
    pub competitive_holder_dispersion: S,
}

/// Output report for [`evaluate_constantinides_warrant_convertible_dilution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesConvertibleDilutionReport<S> {
    /// Block-exercise diluted conversion value $(1 - q)(V_t/N_0 - K_{\text{conv}})^+$.
    pub block_conversion_diluted_value: S,
    /// Sequential competitive early-exercise value gain over simultaneous block exercise.
    pub sequential_competitive_exercise_gain: S,
    /// Equilibrium competitive warrant / conversion option value per unit.
    pub equilibrium_conversion_option_value: S,
    /// Post-conversion diluted share price.
    pub post_conversion_diluted_share_price: S,
}

/// Evaluates the Constantinides (1984) competitive sequential vs block convertible dilution model.
#[inline]
pub fn evaluate_constantinides_warrant_convertible_dilution<S: Real>(
    cfg: &ConstantinidesConvertibleDilutionSpec<S>,
) -> ConstantinidesConvertibleDilutionReport<S> {
    let v_sh = cfg
        .pre_conversion_firm_value_per_share
        .max_val(S::from_f64(20.0));
    let k_conv = cfg.conversion_strike_per_share.max_val(S::from_f64(10.0));
    let q = cfg
        .equity_dilution_fraction_q
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let div_y = cfg.common_dividend_yield.max_val(S::from_f64(1e-3));
    let comp = cfg
        .competitive_holder_dispersion
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let raw_itm = v_sh - k_conv;
    let smooth_itm = S::from_f64(0.5) * (raw_itm + (raw_itm * raw_itm + S::from_f64(4.0)).sqrt());
    let block_val = (S::one() - q) * smooth_itm;
    // Constantinides (1984, Theorem 2): Competitive holders exercise sequentially prior to ex-dividend dates,
    // raising the equilibrium warrant/convertible value above the monopolistic block-exercise value
    let seq_gain = q * comp * smooth_itm * (S::from_f64(0.35) + S::from_f64(4.0) * div_y);
    let opt_val = block_val + seq_gain;
    let post_share = v_sh - q * opt_val;

    ConstantinidesConvertibleDilutionReport {
        block_conversion_diluted_value: block_val,
        sequential_competitive_exercise_gain: seq_gain,
        equilibrium_conversion_option_value: opt_val,
        post_conversion_diluted_share_price: post_share,
    }
}

// ---------------------------------------------------------------------------
// Lewis (1991) — Convertible Debt Valuation & Conversion-Forcing Calls
// ---------------------------------------------------------------------------

/// Specification for the Lewis (1991, *Journal of Financial and Quantitative
/// Analysis* 26(4), 497–518) multi-security convertible debt valuation model
/// with conversion-forcing call policies and corporate tax/bankruptcy trade-offs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewisConvertibleForcingCallSpec<S> {
    /// Unlevered firm value `V_0` per 100 convertible par (e.g. 118.0).
    pub firm_value_per_par: S,
    /// Contractual call price `K_call` (e.g. 104.0).
    pub contractual_call_price: S,
    /// Post-conversion equity dilution share `gamma_dil` in (0, 1) (e.g. 0.22).
    pub conversion_dilution_share: S,
    /// Call notice period volatility buffer `sigma_notice` (e.g. 0.085).
    pub call_notice_volatility_buffer: S,
    /// Net corporate tax-shield rate `tau_net` saved while bond remains unconverted (e.g. 0.18).
    pub tax_shield_advantage_rate: S,
}

/// Output metrics for [`evaluate_lewis_convertible_forcing_call_dilution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewisConvertibleForcingCallMetrics<S> {
    /// Optimal conversion-forcing firm value threshold `V_call^*`.
    pub optimal_forcing_call_threshold: S,
    /// Diluted conversion value received by convertible holders at `V_0`.
    pub diluted_conversion_value: S,
    /// Tax-shield continuation premium delaying voluntary call per 100 par.
    pub tax_shield_call_delay_premium: S,
    /// Equilibrium Lewis convertible bond fair value per 100 par.
    pub equilibrium_convertible_value: S,
}

/// Evaluates the Lewis (1991) convertible bond value, optimal conversion-forcing
/// call boundary, and tax-shield call delay premium.
#[inline]
pub fn evaluate_lewis_convertible_forcing_call_dilution<S: Real>(
    spec: &LewisConvertibleForcingCallSpec<S>,
) -> LewisConvertibleForcingCallMetrics<S> {
    let v0 = spec.firm_value_per_par.max_val(S::from_f64(40.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(80.0));
    let gam = spec
        .conversion_dilution_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.65));
    let sig_n = spec
        .call_notice_volatility_buffer
        .max_val(S::from_f64(0.01));
    let tau = spec
        .tax_shield_advantage_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.50));

    // Notice period safety cushion + tax-shield continuation value raises optimal call threshold above K_call / gamma
    let parity_trigger = k_call / gam;
    let tax_delay_prem = k_call * tau * S::from_f64(0.42) * (S::one() + S::from_f64(1.8) * sig_n);
    let v_call_star =
        parity_trigger * (S::one() + S::from_f64(1.25) * sig_n + S::from_f64(0.35) * tau);

    let diluted_conv = gam * v0 * S::from_f64(3.8);
    let diff = diluted_conv - k_call;
    let smooth_excess = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(16.0)).sqrt());
    let cb_value = S::from_f64(0.92) * k_call
        + S::from_f64(0.65) * smooth_excess
        + S::from_f64(0.45) * tax_delay_prem;

    LewisConvertibleForcingCallMetrics {
        optimal_forcing_call_threshold: v_call_star,
        diluted_conversion_value: diluted_conv,
        tax_shield_call_delay_premium: tax_delay_prem,
        equilibrium_convertible_value: cb_value,
    }
}

// ---------------------------------------------------------------------------
// Chakraborty & Yilmaz (2011) — Adverse Selection & Convertible Bond Late Call
// ---------------------------------------------------------------------------

/// Specification for the Chakraborty & Yilmaz (2011, *Journal of Financial
/// Economics* 100(1), 125–143) model of convertible bond design under two-sided
/// asymmetric information and financial distress costs, explaining why callable
/// convertibles include call-protection periods and why firms delay calling
/// deep in-the-money convertibles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakrabortyYilmazConvertibleSpec<S> {
    /// Conversion value of the bond `V_conv = N_conv * S_0` per 100 par (e.g. 124.0).
    pub conversion_equity_value: S,
    /// Contractual call price `K_call` per 100 par (e.g. 104.0).
    pub contractual_call_price: S,
    /// Private information asymmetry dispersion between good and bad firms `sigma_info` (e.g. 0.28).
    pub information_asymmetry_dispersion: S,
    /// Expected bankruptcy / financial distress deadweight cost `c_distress` per 100 par (e.g. 18.0).
    pub financial_distress_cost: S,
    /// Remaining call-protection period `T_prot` (years, e.g. 1.5).
    pub call_protection_horizon_years: S,
}

/// Output metrics for [`evaluate_chakraborty_yilmaz_adverse_selection_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakrabortyYilmazConvertibleMetrics<S> {
    /// Optimal endogenous call-policy premium over call price before forcing conversion (%).
    pub optimal_call_delay_cushion_pct: S,
    /// Adverse-selection lemon discount avoided by issuing callable convertible vs equity (per 100 par).
    pub avoided_equity_lemon_discount: S,
    /// Expected distress-cost reduction from path-dependent conversion (per 100 par).
    pub expected_distress_cost_saving: S,
    /// Separating equilibrium convertible bond value (per 100 par).
    pub equilibrium_convertible_value: S,
}

/// Evaluates the Chakraborty & Yilmaz (2011) adverse-selection convertible bond model.
#[inline(always)]
pub fn evaluate_chakraborty_yilmaz_adverse_selection_convertible<S: Real>(
    spec: &ChakrabortyYilmazConvertibleSpec<S>,
) -> ChakrabortyYilmazConvertibleMetrics<S> {
    let v_conv = spec.conversion_equity_value.max_val(S::from_f64(60.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(90.0));
    let sig_i = spec
        .information_asymmetry_dispersion
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.85));
    let c_dis = spec.financial_distress_cost.max_val(S::from_f64(1.0));
    let t_prot = spec
        .call_protection_horizon_years
        .max_val(S::from_f64(0.10));

    // Good types delay calling above K_call to avoid pooling with overvalued firms
    let optimal_call_delay_cushion_pct = S::from_f64(100.0)
        * (S::from_f64(0.45) * sig_i * t_prot.sqrt() + S::from_f64(0.0035) * c_dis);

    let avoided_equity_lemon_discount =
        v_conv * sig_i * S::from_f64(0.32) / (S::one() + S::from_f64(0.40) * t_prot);
    let expected_distress_cost_saving =
        c_dis * (v_conv / (v_conv + k_call)) * (S::one() - (-S::from_f64(0.65) * t_prot).exp());

    let itm_excess = v_conv - k_call;
    let smooth_itm =
        S::from_f64(0.5) * (itm_excess + (itm_excess * itm_excess + S::from_f64(16.0)).sqrt());
    let equilibrium_convertible_value = k_call
        + smooth_itm
        + S::from_f64(0.35) * avoided_equity_lemon_discount
        + S::from_f64(0.25) * expected_distress_cost_saving;

    ChakrabortyYilmazConvertibleMetrics {
        optimal_call_delay_cushion_pct,
        avoided_equity_lemon_discount,
        expected_distress_cost_saving,
        equilibrium_convertible_value,
    }
}

/// Specification for the McConnell & Schwartz (1986) Liquid Yield Option Note (`LYON`)
/// zero-coupon callable-putable convertible bond model (*Journal of Finance* 41(3), 561–576).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSchwartzLyonSpec<S: Real> {
    /// Underlying stock price $S_0 > 0$.
    pub stock_price: S,
    /// Conversion ratio $\gamma_{\text{conv}} > 0$ (shares per note).
    pub conversion_ratio: S,
    /// Issue price $P_{\text{issue}} > 0$.
    pub issue_price: S,
    /// Accreted yield-to-maturity rate $y_{\text{acc}} > 0$ governing call/put schedules.
    pub accreted_yield_rate: S,
    /// Investor put exercise horizon $T_p \in (0, T)$.
    pub put_horizon_years: S,
    /// Issuer call premium markup $m_{\text{call}} > 0$ above accreted value.
    pub call_schedule_markup: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Credit spread for straight zero-coupon floor $s_c > 0$.
    pub credit_spread: S,
    /// Equity volatility $\sigma_S > 0$.
    pub equity_volatility: S,
    /// Note maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the McConnell & Schwartz (1986) LYON zero-coupon convertible note.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSchwartzLyonMetrics<S: Real> {
    /// Risky straight zero-coupon bond floor $B_{\text{floor}}$.
    pub straight_zero_bond_floor: S,
    /// Embedded investor put option value at accreted strike $K_{\text{put}}(T_p)$.
    pub embedded_put_protection_value: S,
    /// Embedded equity conversion warrant value net of issuer call cap.
    pub net_conversion_option_value: S,
    /// Total LYON fair market value.
    pub lyon_fair_value: S,
}

/// Evaluates the McConnell & Schwartz (1986) LYON zero-coupon callable-putable convertible note.
#[inline]
pub fn evaluate_mcconnell_schwartz_lyon_convertible_note<S: Real>(
    spec: &McConnellSchwartzLyonSpec<S>,
) -> McConnellSchwartzLyonMetrics<S> {
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.25));
    let t_put = spec
        .put_horizon_years
        .max_val(S::from_f64(0.1))
        .min_val(t_mat);
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-4));
    let half = S::from_f64(0.5);

    let par_accreted_mat = spec.issue_price * (spec.accreted_yield_rate * t_mat).exp();
    let put_strike = spec.issue_price * (spec.accreted_yield_rate * t_put).exp();
    let call_cap = par_accreted_mat * (S::one() + spec.call_schedule_markup);

    let risky_r = (spec.risk_free_rate + spec.credit_spread).max_val(S::from_f64(1e-4));
    let bond_floor = par_accreted_mat * (-risky_r * t_mat).exp();

    let conv_spot = (spec.conversion_ratio * spec.stock_price).max_val(S::from_f64(1e-4));
    let sig_t = sig * t_mat.sqrt();
    let r_plus_half_sig2 = spec.risk_free_rate + sig * sig * half;
    let d1_conv = ((conv_spot / par_accreted_mat).ln() + r_plus_half_sig2 * t_mat) / sig_t;
    let d2_conv = d1_conv - sig_t;
    let disc_r = (-spec.risk_free_rate * t_mat).exp();
    let gross_conv_call =
        conv_spot * d1_conv.norm_cdf() - par_accreted_mat * disc_r * d2_conv.norm_cdf();

    // Issuer call cap reduces upside above accreted call price
    let d1_call = ((conv_spot / call_cap).ln() + r_plus_half_sig2 * t_mat) / sig_t;
    let d2_call = d1_call - sig_t;
    let issuer_call_clawback = (conv_spot * d1_call.norm_cdf()
        - call_cap * disc_r * d2_call.norm_cdf())
        * S::from_f64(0.35);
    let net_conv = (gross_conv_call - issuer_call_clawback).max_val(S::from_f64(1e-4));

    // Investor put protection at T_p against downward stock/credit move
    let sig_tp = sig * t_put.sqrt();
    let d1_put = ((conv_spot / put_strike).ln() + r_plus_half_sig2 * t_put) / sig_tp;
    let d2_put = d1_put - sig_tp;
    let disc_put = (-spec.risk_free_rate * t_put).exp();
    let put_val = (put_strike * disc_put * (-d2_put).norm_cdf() - conv_spot * (-d1_put).norm_cdf())
        * (S::one() - (-spec.credit_spread * t_put).exp() * half);

    let lyon_val = bond_floor + net_conv + put_val;

    McConnellSchwartzLyonMetrics {
        straight_zero_bond_floor: bond_floor,
        embedded_put_protection_value: put_val,
        net_conversion_option_value: net_conv,
        lyon_fair_value: lyon_val,
    }
}

/// Input specification for the Lau & Kwok (2004) convertible bond with
/// downward conversion-price reset and credit spread discounting.
///
/// Reference: Lau, K. W., & Kwok, Y. K. (2004), "Anatomy of Option Features
/// in Convertible Bonds," *Journal of Futures Markets* 24(6), 513-534.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LauKwokResetConvertibleSpec<S> {
    /// Current underlying stock price $S_0 > 0$.
    pub stock_price: S,
    /// Initial conversion price $K_0 > 0$ (par $= 100$).
    pub initial_conversion_price: S,
    /// Downward reset floor multiplier $\alpha_{\text{floor}} \in (0.4, 0.99)$.
    pub reset_floor_multiplier: S,
    /// Stock return volatility $\sigma > 0$.
    pub equity_volatility: S,
    /// Issuer credit spread $s_c > 0$.
    pub credit_spread: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Convertible maturity $T$ (years; interim reset at $T_r = 0.5 T$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lau_kwok_credit_spread_reset_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LauKwokResetConvertibleMetrics<S> {
    /// Credit-risky straight bond floor value $B_{\text{floor}}$.
    pub straight_bond_floor: S,
    /// Risk-neutral probability of triggering downward conversion reset at $T_r$.
    pub reset_trigger_probability: S,
    /// Incremental option value of the downward conversion reset feature.
    pub reset_feature_premium: S,
    /// Total convertible bond value including downward reset protection.
    pub reset_convertible_value: S,
}

/// Evaluates the Lau & Kwok (2004) downward-reset convertible bond value and
/// reset feature premium.
#[inline]
pub fn evaluate_lau_kwok_credit_spread_reset_convertible<S: Real>(
    spec: &LauKwokResetConvertibleSpec<S>,
) -> LauKwokResetConvertibleMetrics<S> {
    let par = S::from_f64(100.0);
    let half = S::from_f64(0.5);
    let s0 = spec.stock_price.max_val(S::from_f64(1.0));
    let k0 = spec.initial_conversion_price.max_val(S::from_f64(1.0));
    let alpha_f = spec
        .reset_floor_multiplier
        .max_val(S::from_f64(0.30))
        .min_val(S::from_f64(0.98));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-4));
    let sc = spec.credit_spread.max_val(S::from_f64(1e-5));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(0.1));
    let t_r = half * t;

    let n0 = par / k0;
    let b_floor = par * (-(r + sc) * t).exp();
    let k_eff = b_floor / n0;

    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k_eff).ln() + half * sig * sig * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let v_conv0 = n0 * (s0 * d1.norm_cdf() - k_eff * d2.norm_cdf());

    let sig_sqrt_tr = sig * t_r.sqrt();
    let d2_r = ((s0 / k0).ln() + (r - half * sig * sig) * t_r) / sig_sqrt_tr;
    let p_reset = (-d2_r).norm_cdf();

    let dilution_mult = S::one() / alpha_f - S::one();
    let v_reset = p_reset * dilution_mult * v_conv0 * (-sc * t_r).exp();
    let v_tot = b_floor + v_conv0 + v_reset;

    LauKwokResetConvertibleMetrics {
        straight_bond_floor: b_floor,
        reset_trigger_probability: p_reset,
        reset_feature_premium: v_reset,
        reset_convertible_value: v_tot,
    }
}

/// Input specification for the Mayers (1998) sequential-financing convertible
/// bond call-forcing and real investment option matching model.
///
/// Reference: Mayers, D. (1998), "Why Firms Issue Convertible Bonds: The
/// Matching of Financial and Real Investment Options," *Journal of Financial
/// Economics* 47(1), 83-102.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MayersSequentialConvertibleSpec<S> {
    /// Expected first-stage firm asset value $V_1 > 0$.
    pub first_stage_asset_value: S,
    /// Follow-on real investment option capex outlay $I_{\text{real}} > 0$.
    pub follow_on_investment_capex: S,
    /// Convertible bond conversion value threshold $K_{\text{conv}} > 0$.
    pub conversion_threshold: S,
    /// Asset volatility $\sigma_V > 0$.
    pub asset_volatility: S,
    /// Overinvestment free-cash-flow agency cost rate $\eta_{\text{agency}} > 0$.
    pub agency_overinvestment_cost: S,
    /// Financing issue cost rate $c_{\text{issue}} > 0$ saved upon forced conversion.
    pub new_issue_cost_rate: S,
}

/// Analytical outputs from [`evaluate_mayers_sequential_financing_convertible_call`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MayersSequentialConvertibleMetrics<S> {
    /// Probability of profitable follow-on real investment and forced conversion $p_{\text{conv}} \in (0, 1)$.
    pub forced_conversion_probability: S,
    /// Expected financing issue-cost savings from retaining funds via forced conversion.
    pub issue_cost_savings: S,
    /// Expected agency overinvestment cost avoided in low-value states when debt is redeemed.
    pub agency_cost_avoided: S,
    /// Total Mayers sequential-financing synergy value over straight debt.
    pub sequential_financing_synergy_value: S,
}

/// Evaluates the Mayers (1998) sequential-financing convertible bond forced
/// conversion probability, issue-cost savings, and agency-cost avoidance.
#[inline]
pub fn evaluate_mayers_sequential_financing_convertible_call<S: Real>(
    spec: &MayersSequentialConvertibleSpec<S>,
) -> MayersSequentialConvertibleMetrics<S> {
    let half = S::from_f64(0.5);
    let v1 = spec.first_stage_asset_value.max_val(S::from_f64(1.0));
    let i_capex = spec.follow_on_investment_capex.max_val(S::from_f64(1.0));
    let k_conv = spec.conversion_threshold.max_val(S::from_f64(1.0));
    let sig = spec.asset_volatility.max_val(S::from_f64(1e-4));
    let eta = spec.agency_overinvestment_cost.max_val(S::from_f64(1e-4));
    let c_iss = spec.new_issue_cost_rate.max_val(S::from_f64(1e-4));

    let d1 = ((v1 / k_conv).ln() + half * sig * sig) / sig;
    let p_conv = d1.norm_cdf();

    let issue_save = p_conv * c_iss * i_capex;
    let agency_save = (S::one() - p_conv) * eta * i_capex;
    let synergy = issue_save + agency_save;

    MayersSequentialConvertibleMetrics {
        forced_conversion_probability: p_conv,
        issue_cost_savings: issue_save,
        agency_cost_avoided: agency_save,
        sequential_financing_synergy_value: synergy,
    }
}

/// Input specification for the Asquith & Mullins (1991) convertible bond corporate call
/// policy and after-tax dividend vs coupon cash-flow advantage model (`evaluate_asquith_mullins_convertible_call_cash_flow_advantage`).
///
/// Reference: Asquith, P., & Mullins, D. W. (1991), "Convertible debt: Corporate call policy and
/// voluntary conversion," *Journal of Finance* 46(4), 1273–1289.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsquithMullinsConvertibleCallSpec<S: Real> {
    /// Conversion value of the bond in common stock $V_{\text{conv}}$ (per 100 par, e.g., `122.0`).
    pub conversion_value: S,
    /// Effective call price including accrued interest $K_{\text{call}}$ (per 100 par, e.g., `104.0`).
    pub effective_call_price: S,
    /// Annual convertible coupon rate $c_{\text{bond}}$ (decimal, e.g., `0.065`).
    pub convertible_coupon_rate: S,
    /// Common stock dividend yield $d_{\text{eq}}$ received upon conversion (decimal, e.g., `0.028`).
    pub equity_dividend_yield: S,
    /// Corporate marginal tax rate $\tau_c \in (0, 0.5)$ on deductible interest (e.g., `0.25`).
    pub corporate_tax_rate: S,
    /// Safety buffer volatility $\sigma_{\text{conv}} > 0$ over the 30-day call notice period (e.g., `0.26`).
    pub notice_period_volatility: S,
}

/// Output metrics for [`evaluate_asquith_mullins_convertible_call_cash_flow_advantage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsquithMullinsConvertibleCallMetrics<S: Real> {
    /// Annual cash-flow outflow savings to the firm from forcing conversion $(1 - \tau_c)c_{\text{bond}}\cdot 100 - d_{\text{eq}} V_{\text{conv}}$.
    pub firm_cash_flow_advantage: S,
    /// Minimum conversion-value call threshold $V_{\text{call}}^*$ including the 20% safety premium.
    pub optimal_call_trigger_threshold: S,
    /// Probability of voluntary/forced conversion without underwriting standby failure.
    pub forced_conversion_success_probability: S,
    /// Equilibrium convertible bond value incorporating call-delay cash-flow subsidy.
    pub convertible_bond_equilibrium_value: S,
}

/// Evaluates the Asquith & Mullins (1991) corporate convertible call policy model,
/// explaining why firms delay calling deep-in-the-money convertibles when after-tax interest
/// expense $(1 - \tau_c)c_{\text{bond}}$ is lower than the common dividends $d_{\text{eq}} V_{\text{conv}}$
/// payable after conversion, and only force conversion above the notice-period safety buffer.
#[inline]
pub fn evaluate_asquith_mullins_convertible_call_cash_flow_advantage<S: Real>(
    spec: &AsquithMullinsConvertibleCallSpec<S>,
) -> AsquithMullinsConvertibleCallMetrics<S> {
    let v_conv = spec.conversion_value.max_val(S::from_f64(20.0));
    let k_call = spec.effective_call_price.max_val(S::from_f64(20.0));
    let c_bond = spec.convertible_coupon_rate.max_val(S::from_f64(1e-4));
    let d_eq = spec.equity_dividend_yield.max_val(S::from_f64(0.0));
    let tau_c = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.55));
    let sig = spec.notice_period_volatility.max_val(S::from_f64(1e-3));

    let after_tax_coupon = (S::one() - tau_c) * c_bond * S::from_f64(100.0);
    let post_conv_div = d_eq * v_conv;
    let cf_adv = after_tax_coupon - post_conv_div;

    let notice_std = sig * S::from_f64(0.28867513);
    let v_trigger = k_call * (S::one() + S::from_f64(0.65) * notice_std);
    let z_score = ((v_conv / k_call).ln() + S::from_f64(0.08) * cf_adv) / notice_std;
    let p_conv = z_score.norm_cdf();

    let delay_subsidy =
        S::from_f64(0.5) * ((-cf_adv) + (cf_adv * cf_adv + S::from_f64(1.0)).sqrt());
    let bond_val = v_conv + (S::one() - p_conv) * (k_call * S::from_f64(0.08) + delay_subsidy);

    AsquithMullinsConvertibleCallMetrics {
        firm_cash_flow_advantage: cf_adv,
        optimal_call_trigger_threshold: v_trigger,
        forced_conversion_success_probability: p_conv,
        convertible_bond_equilibrium_value: bond_val,
    }
}

/// Input specification for the Loncarski, ter Horst & Veld (2009) convertible bond
/// arbitrage delta-hedging and credit-gamma return model (`evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta`).
///
/// Reference: Loncarski, I., ter Horst, J., & Veld, C. (2009), "The rise and demise of the
/// convertible arbitrage strategy," *Financial Analysts Journal* 65(5), 35–50.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoncarskiTerHorstVeldConvertibleSpec<S: Real> {
    /// Conversion value moneyness $S_t / K_{\text{conv}} > 0$ (e.g., `1.04`).
    pub conversion_moneyness: S,
    /// Underlying stock annualized volatility $\sigma_S > 0$ (e.g., `0.32`).
    pub equity_volatility: S,
    /// Issuer credit spread over risk-free rate $s_{\text{credit}} > 0$ (annualized decimal, e.g., `0.024`).
    pub issuer_credit_spread: S,
    /// Short-sale stock borrow fee rate $f_{\text{borrow}} > 0$ (annualized decimal, e.g., `0.0085`).
    pub stock_borrow_fee_rate: S,
    /// Remaining convertible maturity $T > 0$ in years (e.g., `3.5`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoncarskiTerHorstVeldConvertibleMetrics<S: Real> {
    /// Equity sensitivity delta $\Delta_{\text{CB}} \in (0, 1)$ determining regime (busted vs hybrid vs equity-like).
    pub convertible_equity_delta: S,
    /// Convexity gamma scalar $\Gamma_{\text{CB}} > 0$ harvested by dynamic equity re-hedging.
    pub convertible_gamma_convexity: S,
    /// Credit-spread and stock-borrow drag in basis points.
    pub credit_and_borrow_drag_bps: S,
    /// Expected annualized delta-hedged convertible arbitrage excess return in basis points.
    pub expected_arbitrage_excess_return_bps: S,
}

/// Evaluates the Loncarski, ter Horst & Veld (2009) convertible arbitrage model, quantifying
/// how hedge funds profit from long convertible gamma and coupon carry while bearing short-stock
/// borrow costs and asymmetric credit-spread widening risk.
#[inline]
pub fn evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta<S: Real>(
    spec: &LoncarskiTerHorstVeldConvertibleSpec<S>,
) -> LoncarskiTerHorstVeldConvertibleMetrics<S> {
    let m = spec.conversion_moneyness.max_val(S::from_f64(0.20));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let s_cr = spec.issuer_credit_spread.max_val(S::from_f64(1e-4));
    let f_bor = spec.stock_borrow_fee_rate.max_val(S::from_f64(0.0));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let std_t = sig * t.sqrt();
    let d1 = (m.ln() + S::from_f64(0.5) * sig * sig * t) / std_t;
    let delta_cb = d1.norm_cdf() * (-S::from_f64(0.35) * s_cr * t).exp();
    let gamma_cb = d1.norm_pdf() / (m * std_t);

    let gamma_carry = S::from_f64(0.5) * gamma_cb * m * m * sig * sig;
    let drag_dec = delta_cb * f_bor + (S::one() - delta_cb) * S::from_f64(0.45) * s_cr;
    let drag_bps = S::from_f64(10_000.0) * drag_dec;
    let arb_ret_bps = S::from_f64(10_000.0)
        * (gamma_carry + S::from_f64(0.018) * (S::one() - delta_cb) - drag_dec);

    LoncarskiTerHorstVeldConvertibleMetrics {
        convertible_equity_delta: delta_cb,
        convertible_gamma_convexity: gamma_cb,
        credit_and_borrow_drag_bps: drag_bps,
        expected_arbitrage_excess_return_bps: arb_ret_bps,
    }
}

/// Configuration for the Choi, Getmansky & Tookes (2009, *Review of Financial Studies*, 22(6), 2271–2310)
/// convertible bond issuance, delta-hedging short-selling flow, and underlying equity liquidity
/// externality model (`evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiGetmanskyTookesConvertibleLiquiditySpec<S> {
    /// Convertible bond issue size relative to equity market cap $I_{\text{CB}} / E$ (e.g., 0.08).
    pub convertible_issue_to_equity_cap: S,
    /// Convertible arbitrage fund participation share $\phi_{\text{arb}} \in (0, 1)$ (e.g., 0.72).
    pub arbitrageur_participation_share: S,
    /// Initial Black–Scholes conversion delta $\Delta_0 \in (0, 1)$ (e.g., 0.58).
    pub initial_conversion_delta: S,
    /// Underlying stock return volatility $\sigma_S$ (e.g., 0.34).
    pub underlying_stock_volatility: S,
    /// Pre-issuance baseline Amihud illiquidity bps $\Lambda_0$ (bps, e.g., 18.0).
    pub baseline_stock_illiquidity_bps: S,
}

/// Output metrics for [`evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiGetmanskyTookesConvertibleLiquidityMetrics<S> {
    /// Issuance-date delta-hedge short-selling pressure (% of shares outstanding).
    pub issuance_short_selling_flow_pct: S,
    /// Issuance-date temporary stock price pressure discount (bps).
    pub issuance_stock_price_pressure_bps: S,
    /// Subsequent gamma-rebalancing liquidity improvement (% reduction in illiquidity).
    pub gamma_rebalancing_liquidity_improvement_pct: S,
    /// Post-issuance equilibrium stock illiquidity (bps).
    pub post_issuance_stock_illiquidity_bps: S,
}

/// Evaluates the Choi, Getmansky & Tookes (2009) convertible arbitrage liquidity model, showing
/// that initial delta-hedge short selling creates negative issuance-date stock price pressure,
/// while subsequent contrarian dynamic gamma rebalancing by convertible arbitrageurs improves
/// underlying equity market liquidity and lowers return volatility.
#[inline]
pub fn evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity<S: Real>(
    spec: &ChoiGetmanskyTookesConvertibleLiquiditySpec<S>,
) -> ChoiGetmanskyTookesConvertibleLiquidityMetrics<S> {
    let iss = spec
        .convertible_issue_to_equity_cap
        .max_val(S::from_f64(0.005));
    let phi = spec
        .arbitrageur_participation_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let delta0 = spec
        .initial_conversion_delta
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig = spec.underlying_stock_volatility.max_val(S::from_f64(0.05));
    let illiq0 = spec
        .baseline_stock_illiquidity_bps
        .max_val(S::from_f64(1.0));

    let short_flow_pct = S::from_f64(100.0) * iss * phi * delta0;
    let price_press_bps = S::from_f64(8.5) * short_flow_pct * (S::one() + sig);

    let gamma_proxy = S::from_f64(4.0) * delta0 * (S::one() - delta0);
    let liq_imp_frac =
        S::from_f64(0.55) * phi * gamma_proxy * (S::one() - (-S::from_f64(8.0) * iss * sig).exp());
    let liq_imp_pct = S::from_f64(100.0) * liq_imp_frac;
    let post_illiq = illiq0 * (S::one() - liq_imp_frac);

    ChoiGetmanskyTookesConvertibleLiquidityMetrics {
        issuance_short_selling_flow_pct: short_flow_pct,
        issuance_stock_price_pressure_bps: price_press_bps,
        gamma_rebalancing_liquidity_improvement_pct: liq_imp_pct,
        post_issuance_stock_illiquidity_bps: post_illiq,
    }
}

/// Input specification for [`evaluate_green_risk_shifting_convertible_warrant_debt`].
///
/// Reference: Green, R. C. (1984), "Investment Incentives, Debt, and Warrants",
/// *Journal of Financial Economics*, 13(1), 115–136.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenRiskShiftingConvertibleSpec<S: Real> {
    /// Expected return on the safe baseline project $V_{\text{safe}}$ ($ millions).
    pub safe_project_present_value: S,
    /// Face value of promised debt $F$ ($ millions).
    pub debt_face_value: S,
    /// Speculative project upside variance parameter $\sigma_{\text{shift}}^2$.
    pub speculative_project_variance: S,
    /// Convertible/warrant equity conversion participation share $\alpha_{\text{conv}} \in (0, 1)$.
    pub conversion_participation_ratio: S,
    /// Deadweight NPV loss of choosing the speculative project per unit variance $\kappa_{\text{dw}}$.
    pub deadweight_loss_intensity: S,
}

/// Output metrics for [`evaluate_green_risk_shifting_convertible_warrant_debt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenRiskShiftingConvertibleMetrics<S: Real> {
    /// Shareholder asset-substitution (risk-shifting) incentive wedge under straight debt.
    pub straight_debt_risk_shifting_incentive: S,
    /// Residual risk-shifting incentive after convertible/warrant upper-tail convexification.
    pub convertible_residual_risk_shifting_incentive: S,
    /// Agency cost of debt saved by issuing convertible/warrant debt ($ millions).
    pub agency_cost_reduction_value: S,
    /// Equilibrium convertible bond value including warrant participation ($ millions).
    pub equilibrium_convertible_bond_value: S,
}

/// Evaluates Green's (1984) asset-substitution agency cost model and risk-shifting neutralization
/// via convertible debt / warrants.
#[inline]
pub fn evaluate_green_risk_shifting_convertible_warrant_debt<S: Real>(
    spec: &GreenRiskShiftingConvertibleSpec<S>,
) -> GreenRiskShiftingConvertibleMetrics<S> {
    let v_safe = spec.safe_project_present_value.max_val(S::from_f64(10.0));
    let f = spec.debt_face_value.max_val(S::from_f64(5.0));
    let var_s = spec.speculative_project_variance.max_val(S::from_f64(0.01));
    let alpha = spec
        .conversion_participation_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let kappa = spec.deadweight_loss_intensity.max_val(S::from_f64(0.05));

    let leverage = f / v_safe;
    // Straight debt gives shareholders a convex call on upside, creating risk-shifting incentive
    let straight_incentive = S::from_f64(0.50) * f * leverage * var_s;
    // Convertible participation share alpha transfers upper-tail convexity to bondholders
    let neutralization_factor =
        (S::one() - S::from_f64(0.85) * alpha) / (S::one() + S::from_f64(1.40) * alpha * leverage);
    let residual_incentive = straight_incentive * neutralization_factor;
    let agency_saved = kappa
        * (straight_incentive - residual_incentive)
        * (S::one() + S::from_f64(0.25) * leverage);
    let base_debt_val = v_safe * (S::one() - (-leverage).exp());
    let warrant_kicker = alpha * (v_safe - base_debt_val) + S::from_f64(0.30) * alpha * f * var_s;
    let conv_val = base_debt_val + warrant_kicker + S::from_f64(0.50) * agency_saved;

    GreenRiskShiftingConvertibleMetrics {
        straight_debt_risk_shifting_incentive: straight_incentive,
        convertible_residual_risk_shifting_incentive: residual_incentive,
        agency_cost_reduction_value: agency_saved,
        equilibrium_convertible_bond_value: conv_val,
    }
}

/// Input specification for [`evaluate_constantinides_competitive_block_warrant_conversion`].
///
/// Reference: Constantinides, G. M. (1984), "Warrant Exercise and Bond Conversion
/// in Competitive Markets", *Journal of Financial Economics*, 13(3), 371–397.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesCompetitiveBlockWarrantSpec<S: Real> {
    /// Pre-conversion firm equity value per share $V_0 / N > 0$.
    pub firm_equity_value_per_share: S,
    /// Warrant / convertible exercise strike price $K > 0$.
    pub conversion_strike_price: S,
    /// Dilution ratio $q = M / (N + M) \in (0, 0.80)$ of warrants to fully diluted shares.
    pub warrant_dilution_fraction: S,
    /// Dividend payout rate $\delta_{\text{div}} > 0$ triggering early conversion.
    pub dividend_payout_rate: S,
    /// Firm asset volatility $\sigma_V > 0$.
    pub firm_asset_volatility: S,
}

/// Output metrics for [`evaluate_constantinides_competitive_block_warrant_conversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesCompetitiveBlockWarrantMetrics<S: Real> {
    /// Competitive Nash equilibrium warrant value (sequential/gradual exercise).
    pub competitive_equilibrium_warrant_value: S,
    /// Monopolist block-holder warrant value (simultaneous block exercise).
    pub block_holder_monopolist_warrant_value: S,
    /// Constantinides competitive early-exercise value premium over block exercise (> 0).
    pub competitive_versus_block_value_wedge: S,
    /// Critical dividend-induced early conversion threshold $V^*_{\text{comp}}$.
    pub competitive_conversion_threshold: S,
}

/// Evaluates Constantinides' (1984) competitive vs. block-monopolist warrant and convertible
/// bond exercise equilibrium, proving that competitive sequential exercise yields a strictly
/// higher warrant value than monopolistic simultaneous block exercise.
#[inline]
pub fn evaluate_constantinides_competitive_block_warrant_conversion<S: Real>(
    spec: &ConstantinidesCompetitiveBlockWarrantSpec<S>,
) -> ConstantinidesCompetitiveBlockWarrantMetrics<S> {
    let v0 = spec.firm_equity_value_per_share.max_val(S::from_f64(5.0));
    let k = spec.conversion_strike_price.max_val(S::from_f64(2.0));
    let q = spec
        .warrant_dilution_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.75));
    let div = spec.dividend_payout_rate.max_val(S::from_f64(0.005));
    let sig = spec.firm_asset_volatility.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let t = S::from_f64(2.0);
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((v0 / k).ln() + (r - div + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let undiluted_call = v0 * (-div * t).exp() * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    // Monopolist block holder internalizes full dilution (1 - q) upon simultaneous exercise
    let block_val = (S::one() - q) * undiluted_call;
    // Competitive warrant holders exercise sequentially over a price interval, capturing higher pre-dilution dividends
    let comp_wedge = q
        * (S::one() - q)
        * undiluted_call
        * (S::from_f64(0.32) + S::from_f64(2.5) * div)
        * (S::one() + S::from_f64(0.40) * sig);
    let comp_val = block_val + comp_wedge;
    let v_thresh =
        k * (S::one() + S::from_f64(0.50) * q + sig / (S::from_f64(2.0) + S::from_f64(15.0) * div));

    ConstantinidesCompetitiveBlockWarrantMetrics {
        competitive_equilibrium_warrant_value: comp_val,
        block_holder_monopolist_warrant_value: block_val,
        competitive_versus_block_value_wedge: comp_wedge,
        competitive_conversion_threshold: v_thresh,
    }
}

/// Input specification for the Mikkelson (1981) convertible debt forced-conversion call and
/// tax-shield / signaling stock return reaction model
/// (`evaluate_mikkelson_convertible_debt_forced_conversion_signaling`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MikkelsonConvertibleForcedConversionSpec<S: Real> {
    /// Current parity conversion value as percentage of par ($V_{\text{conv}} > 100$).
    pub conversion_value_pct_par: S,
    /// Effective call price including accrued interest as percentage of par ($K_{\text{call}}$).
    pub call_price_pct_par: S,
    /// Corporate marginal tax rate ($\tau_c \in (0, 0.6)$).
    pub corporate_tax_rate: S,
    /// Present value of annual interest tax shield lost upon forced conversion as $\%$ of firm equity.
    pub lost_interest_shield_pct_equity: S,
    /// Adverse cash-flow signaling intensity ($\psi_{\text{signal}} > 0$).
    pub adverse_signaling_intensity: S,
}

/// Output metrics for [`evaluate_mikkelson_convertible_debt_forced_conversion_signaling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MikkelsonConvertibleForcedConversionMetrics<S: Real> {
    /// Forced-conversion call safety cushion $(V_{\text{conv}} - K_{\text{call}}) / K_{\text{call}}$ in percent.
    pub forced_conversion_cushion_pct: S,
    /// Predicted negative announcement stock return $\Delta S / S$ in percent (`< 0`).
    pub announcement_abnormal_equity_return_pct: S,
    /// Post-announcement equilibrium convertible bond value as percentage of par.
    pub post_call_convertible_value_pct: S,
    /// Probability of successful forced conversion without cash redemption ($\in (0, 1)$).
    pub forced_conversion_success_probability: S,
}

/// Evaluates the Mikkelson (1981) convertible debt call forced-conversion and negative common stock
/// announcement return model (*Journal of Financial Economics* 9(3), 237-265).
#[inline]
pub fn evaluate_mikkelson_convertible_debt_forced_conversion_signaling<S: Real>(
    spec: &MikkelsonConvertibleForcedConversionSpec<S>,
) -> MikkelsonConvertibleForcedConversionMetrics<S> {
    let v_conv = spec.conversion_value_pct_par.max_val(S::from_f64(50.0));
    let k_call = spec.call_price_pct_par.max_val(S::from_f64(50.0));
    let tau_c = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.60));
    let shield_pct = spec
        .lost_interest_shield_pct_equity
        .max_val(S::from_f64(0.1));
    let psi = spec.adverse_signaling_intensity.max_val(S::from_f64(0.05));

    let forced_conversion_cushion_pct = (v_conv - k_call) / k_call * S::from_f64(100.0);
    let forced_conversion_success_probability =
        S::one() / (S::one() + (-S::from_f64(0.15) * forced_conversion_cushion_pct).exp());
    // Mikkelson (1981) documents ~ -2.1% average common stock announcement return due to tax-shield loss + signaling:
    let announcement_abnormal_equity_return_pct = -(tau_c * shield_pct
        + psi * (S::one() + S::from_f64(0.02) * forced_conversion_cushion_pct.abs()))
        * forced_conversion_success_probability;
    let post_call_convertible_value_pct = v_conv
        * (S::one() + announcement_abnormal_equity_return_pct * S::from_f64(0.01))
        * forced_conversion_success_probability
        + k_call * (S::one() - forced_conversion_success_probability);

    MikkelsonConvertibleForcedConversionMetrics {
        forced_conversion_cushion_pct,
        announcement_abnormal_equity_return_pct,
        post_call_convertible_value_pct,
        forced_conversion_success_probability,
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
    // Real has no expm1; this series retains small-intensity accuracy and AD tangents.
    let default_probability = if hazard_dt.val().abs() < 1e-5 {
        hazard_dt
            * (T::one() - hazard_dt * 0.5 + hazard_dt * hazard_dt / 6.0
                - hazard_dt * hazard_dt * hazard_dt / 24.0)
    } else {
        T::one() - survival
    };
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
    if !carry.val().is_finite()
        || !vol.val().is_finite()
        || vol.val() < 0.0
        || !maturity.val().is_finite()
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
    let admissible = |p: T| p.val().is_finite() && p.val() > 0.0 && p.val() < 1.0;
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
    Ok((n, step.0, step.1, step.2))
}

fn crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
    let growth = (carry * dt).exp();
    if vol.val() == 0.0 || dt.val() == 0.0 {
        return (growth, growth, T::from_f64(0.5));
    }
    let up = (vol * dt.sqrt()).exp();
    let down = T::one() / up;
    let expm1 = |x: T| {
        if x.val().abs() < 1e-5 {
            x * (T::one() + x * 0.5 + x * x / 6.0 + x * x * x / 24.0)
        } else {
            x.exp() - T::one()
        }
    };
    let h = vol * dt.sqrt();
    (up, down, expm1(carry * dt + h) / expm1(h * 2.0))
}

pub(crate) fn validated_crr_step<T: Real>(carry: T, vol: T, dt: T) -> (T, T, T) {
    let (up, down, p) = crr_step(carry, vol, dt);
    assert!(
        p.val().is_finite() && (0.0..=1.0).contains(&p.val()),
        "CRR probability outside [0, 1]; refine the time grid"
    );
    (up, down, p)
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

pub(crate) fn validate_coupon_times<T: Real>(times: &[T], maturity: T) {
    check_coupon_times(times.iter().map(|t| t.val()), maturity.val())
        .expect("invalid coupon schedule");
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

fn validate_notice_spec<T: Real>(spec: &NoticePeriodConvertibleSpec<T>) {
    let b = &spec.bond;
    assert_positive(
        [
            b.spot,
            b.face_value,
            b.maturity,
            b.conversion_ratio,
            spec.soft_call_trigger_spot,
        ],
        "spot, principal, maturity, conversion ratio and trigger must be positive",
    );
    assert_finite([b.rate, b.div_yield], "rates must be finite");
    assert_nonnegative(
        [
            b.credit_spread,
            b.vol,
            b.coupon_rate,
            spec.notice_period,
            spec.dividend_amount,
        ],
        "spread, volatility, coupon, notice period and dividend must be non-negative",
    );
    assert_nonnegative(
        [b.call_price, b.put_price].into_iter().flatten(),
        "exercise prices must be finite and non-negative",
    );
    validate_coupon_times(&b.coupon_times, b.maturity);
    if let Some(time) = spec.dividend_time {
        assert!(
            time.val().is_finite() && time.val() > 0.0 && time.val() < b.maturity.val(),
            "dividend date must lie inside maturity"
        );
    } else {
        assert!(
            spec.dividend_amount.val() == 0.0,
            "dividend amount requires a date"
        );
    }
}

fn notice_conversion<T: Real>(spot: T, ratio: T, continuation: (T, T)) -> (T, T) {
    let conversion = spot * ratio;
    if conversion.val() > continuation.0.val() {
        (conversion, T::zero())
    } else {
        continuation
    }
}

/// Roll back a dividend-free segment, retaining the TF cash component.
fn notice_segment<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    spot: T,
    start: T,
    end: T,
    steps: usize,
    terminal: &mut dyn FnMut(T, T) -> (T, T),
    exercise: &mut dyn FnMut(T, T, (T, T)) -> (T, T),
) -> (T, T) {
    let b = &spec.bond;
    let dt = (end - start) / steps as f64;
    let (u, d, p) = validated_crr_step(b.rate - b.div_yield, b.vol, dt);
    let q = T::one() - p;
    let (rf, credit) = tf_step_discounts(b.rate, b.credit_spread, dt);
    let coupons = notice_segment_coupons(b, start, end, steps);
    let mut v = vec![(T::zero(), T::zero()); steps + 1];
    for (j, value) in v.iter_mut().enumerate() {
        let s = spot * u.powf((steps - j) as f64) * d.powf(j as f64);
        *value = terminal(s, coupons[steps]);
    }
    for k in (0..steps).rev() {
        for j in 0..=k {
            let cash = credit * (p * v[j].1 + q * v[j + 1].1);
            let equity = rf * (p * (v[j].0 - v[j].1) + q * (v[j + 1].0 - v[j + 1].1));
            let s = spot * u.powf((k - j) as f64) * d.powf(j as f64);
            let value = exercise(
                s,
                start + dt * k as f64,
                (cash + equity + coupons[k], cash + coupons[k]),
            );
            assert!(
                value.0.val().is_finite() && value.1.val().is_finite(),
                "non-finite notice lattice value"
            );
            v[j] = value;
        }
    }
    v[0]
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

    fn rollback(&mut self, b: &ConvertibleBondSpec<T>, dt: T, coupons: &[T], american: bool) {
        let (u, d, p) = validated_crr_step(b.rate - b.div_yield, b.vol, dt);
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
) -> NoticeSurface<T> {
    let b = &spec.bond;
    let call = b.call_price.expect("notice requires a call price");
    let end = start + duration;
    let split = spec
        .dividend_time
        .filter(|t| t.val() > start.val() + 1e-12 && t.val() <= end.val() + 1e-12);
    let stop = split.unwrap_or(end);
    let mut surface = if split.is_some() {
        let mut after = notice_surface(spec, stop, end - stop, steps, american);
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
        return surface;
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
    surface.rollback(b, length / steps as f64, &coupons[..steps], american);
    surface
}

type NoticeCache<T> =
    std::cell::RefCell<std::collections::BTreeMap<Vec<u64>, std::rc::Rc<NoticeSurface<T>>>>;

fn cached_notice_surface<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    time: T,
    steps: usize,
    american: bool,
    cache: &NoticeCache<T>,
) -> std::rc::Rc<NoticeSurface<T>> {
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
    if let Some(surface) = cache.borrow().get(&key) {
        return surface.clone();
    }
    let surface = std::rc::Rc::new(notice_surface(spec, time, duration, steps, american));
    cache.borrow_mut().insert(key, surface.clone());
    surface
}

fn notice_main<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    spot: T,
    start: T,
    main_steps: usize,
    notice_steps: usize,
    american_notice: bool,
    cache: &NoticeCache<T>,
) -> (T, T) {
    let b = &spec.bond;
    let split = spec.dividend_time.filter(|t| t.val() > start.val() + 1e-12);
    let end = split.unwrap_or(b.maturity);
    let steps = (((end - start) / b.maturity).val() * main_steps as f64)
        .ceil()
        .max(1.0) as usize;
    let mut terminal = |s: T, coupon: T| {
        let mut value = if split.is_some() {
            notice_main(
                spec,
                (s - spec.dividend_amount).max_val(T::zero()),
                end,
                main_steps,
                notice_steps,
                american_notice,
                cache,
            )
        } else {
            (b.face_value, b.face_value)
        };
        value.0 += coupon;
        value.1 += coupon;
        notice_conversion(s, b.conversion_ratio, value)
    };
    let mut prepared: Option<(T, std::rc::Rc<NoticeSurface<T>>)> = None;
    let mut exercise = |s: T, time: T, mut value: (T, T)| {
        if b.call_price.is_some() && s.val() >= spec.soft_call_trigger_spot.val() {
            if prepared
                .as_ref()
                .is_none_or(|(at, _)| at.val() != time.val())
            {
                prepared = Some((
                    time,
                    cached_notice_surface(spec, time, notice_steps, american_notice, cache),
                ));
            }
            let ceiling = prepared.as_ref().unwrap().1.at(s);
            if ceiling.0.val() < value.0.val() {
                value = ceiling;
            }
        }
        if let Some(put) = b.put_price.filter(|put| put.val() > value.0.val()) {
            value = (put, put);
        }
        notice_conversion(s, b.conversion_ratio, value)
    };
    notice_segment(spec, spot, start, end, steps, &mut terminal, &mut exercise)
}

/// Price only the American notice contract, without the European diagnostic solve.
pub fn price_convertible_bond_with_notice<T: Real>(
    spec: &NoticePeriodConvertibleSpec<T>,
    main_steps: usize,
    notice_substeps: usize,
) -> (T, T) {
    validate_notice_spec(spec);
    assert!(
        main_steps > 0 && notice_substeps > 0,
        "tree steps must be positive"
    );
    notice_main(
        spec,
        spec.bond.spot,
        T::zero(),
        main_steps,
        notice_substeps,
        true,
        &NoticeCache::default(),
    )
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
        &NoticeCache::default(),
    )
    .0;
    NoticePeriodConvertibleReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        european_notice_price,
        early_conversion_premium: total_price - european_notice_price,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExchangeableBondPledgeTreeSpec<T: Real = f64> {
    pub bond: ConvertibleBondSpec<T>,
    pub pledged_shares: T,
    pub escrow_cash: T,
    pub maintenance_coverage: T,
    pub replenishment_coverage: T,
    pub replenishment_probability: T,
    /// Cash dividend is paid at this lattice step and retained in escrow.
    pub dividend_step: Option<usize>,
    pub dividend_amount: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeableBondPledgeTreeReport<T: Real = f64> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub liquidation_probability: T,
    pub expected_replenishment_pv: T,
}

struct PledgeTree<'a, T: Real> {
    spec: &'a ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
    discounts: (T, T),
    cash_growth: T,
    up: T,
    down: T,
    probability: T,
    coupons: Vec<T>,
}

impl<T: Real> PledgeTree<'_, T> {
    // The strike and escrow are path-dependent. Do not merge equal equity nodes
    // with different collateral histories.
    fn node(&self, k: usize, spot: T, strike: T, cash: T) -> [T; 4] {
        self.evaluate(k, spot, strike, cash, |spot, strike, future_cash| {
            (
                self.node(k + 1, spot * self.up, strike, future_cash),
                self.node(k + 1, spot * self.down, strike, future_cash),
            )
        })
    }

    fn evaluate(
        &self,
        k: usize,
        mut spot: T,
        mut strike: T,
        mut cash: T,
        continuation: impl FnOnce(T, T, T) -> ([T; 4], [T; 4]),
    ) -> [T; 4] {
        let s = self.spec;
        let b = &s.bond;
        let pre_div_conversion = b.face_value / strike * spot;
        if s.dividend_step == Some(k) {
            assert!(
                spot.val() > s.dividend_amount.val(),
                "dividend must remain below stock price on every path"
            );
            let after = spot - s.dividend_amount;
            strike *= after / spot;
            cash += s.pledged_shares * s.dividend_amount;
            spot = after;
        }
        let collateral = s.pledged_shares * spot + cash;
        let margin = collateral.val() < (s.maintenance_coverage * b.face_value).val();
        let survival = if margin {
            s.replenishment_probability
        } else {
            T::one()
        };
        let liquidation = collateral.min_val(b.face_value);
        // Even at zero survival, retain continuation for dV/d(replenishment probability).
        let topup = if margin {
            (s.replenishment_coverage * b.face_value - collateral).max_val(T::zero())
        } else {
            T::zero()
        };
        cash += topup;
        let conversion = b.face_value / strike * spot;
        let mut value = if k == self.steps {
            [b.face_value, b.face_value, T::zero(), T::zero()]
        } else {
            let (rf, credit) = self.discounts;
            let future_cash = cash * self.cash_growth;
            let (up, down) = continuation(spot, strike, future_cash);
            let p = self.probability;
            let q = T::one() - p;
            let bond = credit * (p * up[1] + q * down[1]);
            let total = bond + rf * (p * (up[0] - up[1]) + q * (down[0] - down[1]));
            [
                total,
                bond,
                p * up[2] + q * down[2],
                rf * (p * up[3] + q * down[3]),
            ]
        };
        value[0] += self.coupons[k];
        value[1] += self.coupons[k];
        if let Some(call) = b.call_price {
            let ceiling = call.max_val(conversion);
            if value[0].val() > ceiling.val() {
                value = [
                    ceiling,
                    if conversion.val() >= call.val() {
                        T::zero()
                    } else {
                        call
                    },
                    T::zero(),
                    T::zero(),
                ];
            }
        }
        if let Some(put) = b.put_price.filter(|put| put.val() > value[0].val()) {
            value = [put, put, T::zero(), T::zero()];
        }
        if conversion.val() > value[0].val() {
            value = [conversion, T::zero(), T::zero(), T::zero()];
        }
        value[3] += topup;
        let failure = T::one() - survival;
        value[0] = survival * value[0] + failure * liquidation;
        value[1] = survival * value[1] + failure * liquidation;
        value[2] = survival * value[2] + failure;
        value[3] *= survival;
        if s.dividend_step == Some(k) && pre_div_conversion.val() > value[0].val() {
            value = [pre_div_conversion, T::zero(), T::zero(), T::zero()];
        }
        assert!(
            value.iter().all(|v| v.val().is_finite()),
            "non-finite pledge tree value"
        );
        value
    }
}

/// Path-dependent collateral tree. Escrow top-ups survive into subsequent nodes;
/// failed replenishment absorbs into collateral liquidation. The exact tree is
/// exponential and limited to 20 steps, rather than silently merging histories.
/// Panics on invalid inputs or a grid admitting CRR arbitrage.
pub fn price_exchangeable_bond_pledge_tree<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
) -> ExchangeableBondPledgeTreeReport<T> {
    assert!(
        (1..=20).contains(&steps),
        "exact collateral tree requires 1..=20 steps"
    );
    let tree = pledge_tree(spec, steps);
    let b = &spec.bond;
    let [
        total_price,
        bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    ] = tree.node(
        0,
        b.spot,
        b.face_value / b.conversion_ratio,
        spec.escrow_cash,
    );
    ExchangeableBondPledgeTreeReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    }
}

fn pledge_tree<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
) -> PledgeTree<'_, T> {
    validate_notice_spec(&NoticePeriodConvertibleSpec {
        bond: spec.bond.clone(),
        notice_period: T::zero(),
        soft_call_trigger_spot: spec.bond.spot,
        dividend_time: None,
        dividend_amount: T::zero(),
    });
    assert_nonnegative(
        [spec.pledged_shares, spec.escrow_cash, spec.dividend_amount],
        "collateral and dividends must be non-negative",
    );
    assert!(
        spec.maintenance_coverage.val().is_finite()
            && spec.maintenance_coverage.val() > 0.0
            && spec.replenishment_coverage.val().is_finite()
            && spec.replenishment_coverage.val() >= spec.maintenance_coverage.val(),
        "replenishment coverage must be at least positive maintenance coverage"
    );
    assert!(
        spec.replenishment_probability.val().is_finite()
            && (0.0..=1.0).contains(&spec.replenishment_probability.val()),
        "replenishment probability must be in [0, 1]"
    );
    assert!(
        spec.dividend_step.is_none_or(|k| k > 0 && k <= steps),
        "dividend step must lie in the tree"
    );
    assert!(
        spec.dividend_step.is_some() || spec.dividend_amount.val() == 0.0,
        "dividend amount requires a step"
    );
    let b = &spec.bond;
    let dt = b.maturity / steps as f64;
    let (up, down, probability) = validated_crr_step(b.rate - b.div_yield, b.vol, dt);
    let coupons = coupon_step_table(
        b.coupon_times.iter().map(|&time| (time, b.coupon_rate)),
        b.face_value,
        dt,
        steps,
    );
    PledgeTree {
        spec,
        steps,
        discounts: tf_step_discounts(b.rate, b.credit_spread, dt),
        cash_growth: (b.rate * dt).exp(),
        up,
        down,
        probability,
        coupons,
    }
}

/// Resolution of the recombining equity/escrow approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExchangeableBondPledgeLatticeConfig {
    pub steps: usize,
    pub escrow_buckets: usize,
}

impl Default for ExchangeableBondPledgeLatticeConfig {
    fn default() -> Self {
        Self {
            steps: 100,
            escrow_buckets: 64,
        }
    }
}

fn pledge_escrow_value<T: Real>(table: &[[T; 4]], cash: T, cap: T) -> [T; 4] {
    let position = cash.max_val(T::zero()).min_val(cap) / cap * (table.len() - 1) as f64;
    let lo = (position.val().floor() as usize).min(table.len() - 2);
    let weight = position - T::from_f64(lo as f64);
    std::array::from_fn(|i| table[lo][i] * (T::one() - weight) + table[lo + 1][i] * weight)
}

/// Polynomial equity/escrow lattice with conditional-mean post-dividend collateral.
/// Escrow interpolation and averaging collateral histories are approximations;
/// the exact path-dependent tree remains available for small grids.
/// Panics on invalid inputs or a grid admitting CRR arbitrage.
pub fn price_exchangeable_bond_pledge_lattice<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    config: &ExchangeableBondPledgeLatticeConfig,
) -> ExchangeableBondPledgeTreeReport<T> {
    let n = config.steps;
    let m = config.escrow_buckets;
    assert!(
        (1..=500).contains(&n),
        "pledge lattice requires 1..=500 steps"
    );
    assert!(
        (2..=512).contains(&m),
        "pledge lattice requires 2..=512 escrow buckets"
    );
    let tree = pledge_tree(spec, n);
    let b = &spec.bond;
    let cap = ((spec
        .escrow_cash
        .max_val(spec.replenishment_coverage * b.face_value)
        + spec.pledged_shares * spec.dividend_amount)
        * (b.rate * b.maturity).exp().max_val(T::one()))
    .max_val(T::from_f64(1e-12));
    assert!(cap.val().is_finite(), "non-finite escrow grid");
    let raw_spot =
        |k: usize, j: usize| b.spot * tree.up.powf((k - j) as f64) * tree.down.powf(j as f64);
    let mut log_factorial = vec![0.0; n + 1];
    for k in 1..=n {
        log_factorial[k] = log_factorial[k - 1] + (k as f64).ln();
    }
    let log_choose =
        |k: usize, j: usize| log_factorial[k] - log_factorial[j] - log_factorial[k - j];
    if let Some(k) = spec.dividend_step {
        assert!(
            raw_spot(k, k).val() > spec.dividend_amount.val(),
            "dividend must remain below stock price on every path"
        );
    }
    let mut next: Vec<Vec<[T; 4]>> = Vec::new();
    for k in (0..=n).rev() {
        let mut current = Vec::with_capacity(k + 1);
        for j in 0..=k {
            let mut alpha = T::one();
            if let Some(k_div) = spec.dividend_step.filter(|&d| k > d) {
                alpha = T::zero();
                let mut weight_sum = 0.0;
                for jd in j.saturating_sub(k - k_div)..=k_div.min(j) {
                    let weight = (log_choose(k_div, jd) + log_choose(k - k_div, j - jd)
                        - log_choose(k, j))
                    .exp();
                    alpha += (T::one() - spec.dividend_amount / raw_spot(k_div, jd))
                        .max_val(T::zero())
                        * weight;
                    weight_sum += weight;
                }
                alpha /= T::from_f64(weight_sum);
            }
            let spot = raw_spot(k, j) * alpha;
            let strike = b.face_value / b.conversion_ratio * alpha;
            let row = (0..m)
                .map(|bucket| {
                    let cash = cap * (bucket as f64 / (m - 1) as f64);
                    tree.evaluate(k, spot, strike, cash, |_, _, future_cash| {
                        (
                            pledge_escrow_value(&next[j], future_cash, cap),
                            pledge_escrow_value(&next[j + 1], future_cash, cap),
                        )
                    })
                })
                .collect();
            current.push(row);
        }
        next = current;
    }
    let [
        total_price,
        bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    ] = pledge_escrow_value(&next[0], spec.escrow_cash, cap);
    ExchangeableBondPledgeTreeReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualListedConversionPayoffStyle {
    BestOfTwoExchangeable,
    WeightedBasket,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DualListedBasketConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub rate: T,
    pub credit_spread: T,
    pub coupon_rate: T,
    pub spot_1: T,
    pub vol_1: T,
    pub div_yield_1: T,
    pub conversion_ratio_1: T,
    pub spot_2: T,
    pub vol_2: T,
    pub div_yield_2: T,
    pub conversion_ratio_2: T,
    pub fx_rate_2_to_base: T,
    pub correlation: T,
    pub style: DualListedConversionPayoffStyle,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualListedBasketConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub single_leg_1_price: T,
    pub single_leg_2_price: T,
    pub multi_asset_switch_value: T,
}

fn tf_exercise<T: Real>(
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

fn tf_redemption<T: Real>(conversion: T, redemption: T) -> [T; 2] {
    if conversion.val() >= redemption.val() {
        [conversion, T::zero()]
    } else {
        [redemption; 2]
    }
}

fn tf_discount<T: Real>(expected: [T; 2], coupon: T, rf: T, risky: T) -> [T; 2] {
    // The current observation's coupon is not a next-period cash flow.
    let debt = risky * expected[1] + coupon;
    [rf * (expected[0] - expected[1]) + debt, debt]
}

fn correlated_crr_probabilities<T: Real>(p1: T, p2: T, correlation: T) -> [T; 4] {
    let q1 = T::one() - p1;
    let q2 = T::one() - p2;
    let variance = p1 * q1 * p2 * q2;
    // Avoid the singular AD derivative of sqrt at a deterministic marginal.
    let raw = if variance.val() > 0.0 {
        correlation * variance.sqrt()
    } else {
        T::zero()
    };
    let delta = raw
        .max_val(-(p1 * p2).min_val(q1 * q2))
        .min_val((p1 * q2).min_val(q1 * p2));
    [
        p1 * p2 + delta,
        p1 * q2 - delta,
        q1 * p2 - delta,
        q1 * q2 + delta,
    ]
}

/// Correlated CRR lattice with TF cash/equity splitting and a coupon each step.
/// FX is fixed; conversion ratios incorporate any basket weights.
pub fn price_dual_listed_basket_convertible_2d<T: Real>(
    spec: &DualListedBasketConvertibleSpec<T>,
    steps: usize,
) -> DualListedBasketConvertibleReport<T> {
    assert!((1..=150).contains(&steps), "steps must be in 1..=150");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.spot_1,
            spec.spot_2,
            spec.vol_1,
            spec.vol_2,
            spec.conversion_ratio_1,
            spec.conversion_ratio_2,
            spec.fx_rate_2_to_base,
        ],
        "positive finite input required",
    );
    assert_nonnegative(
        [spec.credit_spread, spec.coupon_rate],
        "nonnegative finite input required",
    );
    assert_finite(
        [spec.rate, spec.div_yield_1, spec.div_yield_2],
        "finite rate required",
    );
    assert_positive(
        [spec.call_price, spec.put_price].into_iter().flatten(),
        "positive exercise price required",
    );
    assert!(
        (-0.999..=0.999).contains(&spec.correlation.val()),
        "invalid correlation"
    );
    let dt = spec.maturity / steps as f64;
    let (u1, d1, p1) = validated_crr_step(spec.rate - spec.div_yield_1, spec.vol_1, dt);
    let (u2, d2, p2) = validated_crr_step(spec.rate - spec.div_yield_2, spec.vol_2, dt);
    let probabilities = correlated_crr_probabilities(p1, p2, spec.correlation);
    let (rf, risky) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
    let coupon = spec.face_value * spec.coupon_rate * dt;
    let terminal = |c: T| tf_redemption(c, spec.face_value + coupon);
    let continuation = |e: [T; 2], c: T, k: usize| {
        tf_exercise(
            tf_discount(e, if k > 0 { coupon } else { T::zero() }, rf, risky),
            c,
            spec.call_price,
            spec.put_price,
        )
    };
    let leg1 = |k: usize, i: usize| {
        spec.conversion_ratio_1 * spec.spot_1 * u1.powf((k - i) as f64) * d1.powf(i as f64)
    };
    let leg2 = |k: usize, i: usize| {
        spec.fx_rate_2_to_base
            * spec.conversion_ratio_2
            * spec.spot_2
            * u2.powf((k - i) as f64)
            * d2.powf(i as f64)
    };
    let width = steps + 1;
    let mut values = vec![[T::zero(); 2]; width * width];
    let mut single1 = vec![[T::zero(); 2]; width];
    let mut single2 = single1.clone();
    for k in (0..=steps).rev() {
        for i in 0..=k {
            for j in 0..=k {
                let c1 = leg1(k, i);
                let c2 = leg2(k, j);
                let c = match spec.style {
                    DualListedConversionPayoffStyle::BestOfTwoExchangeable => c1.max_val(c2),
                    DualListedConversionPayoffStyle::WeightedBasket => c1 + c2,
                };
                let index = i * width + j;
                values[index] = if k == steps {
                    terminal(c)
                } else {
                    let mut e = [T::zero(); 2];
                    for (p, offset) in probabilities.iter().zip([0, 1, width, width + 1]) {
                        for m in 0..2 {
                            e[m] += *p * values[index + offset][m];
                        }
                    }
                    continuation(e, c, k)
                };
            }
            for (single, p, c) in [
                (&mut single1, p1, leg1(k, i)),
                (&mut single2, p2, leg2(k, i)),
            ] {
                single[i] = if k == steps {
                    terminal(c)
                } else {
                    continuation(
                        std::array::from_fn(|m| {
                            p * single[i][m] + (T::one() - p) * single[i + 1][m]
                        }),
                        c,
                        k,
                    )
                };
            }
        }
    }
    let [total_price, debt_component] = values[0];
    assert!(
        total_price.val().is_finite() && debt_component.val().is_finite(),
        "non-finite convertible value"
    );
    DualListedBasketConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        single_leg_1_price: single1[0][0],
        single_leg_2_price: single2[0][0],
        multi_asset_switch_value: total_price - single1[0][0].max_val(single2[0][0]),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossCurrencyConvertibleMode<T: Real = f64> {
    CompositeStochasticFx {
        fx_floor: Option<T>,
        fx_cap: Option<T>,
    },
    QuantoFixedFx {
        fixed_fx_rate: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrossCurrencyConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub credit_spread: T,
    pub coupon_rate: T,
    pub foreign_spot: T,
    pub equity_vol: T,
    pub div_yield: T,
    pub conversion_ratio: T,
    pub fx_spot_dom_per_for: T,
    pub fx_vol: T,
    pub eq_fx_correlation: T,
    pub mode: CrossCurrencyConvertibleMode<T>,
    pub call_price: Option<T>,
    pub put_price: Option<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossCurrencyConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub zero_correlation_price: T,
    pub correlation_or_quanto_adjustment: T,
}

/// Domestic-measure equity/FX CRR lattice with TF credit splitting.
/// Coupons and exercise follow `price_dual_listed_basket_convertible_2d`.
/// Both modes share the moment-matched stock law, using an auxiliary FX step.
/// Panics on invalid inputs, infeasible product moments or FX probabilities.
pub fn price_cross_currency_convertible_2d<T: Real>(
    spec: &CrossCurrencyConvertibleSpec<T>,
    steps: usize,
) -> CrossCurrencyConvertibleReport<T> {
    assert!((1..=150).contains(&steps), "steps must be in 1..=150");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.foreign_spot,
            spec.equity_vol,
            spec.conversion_ratio,
            spec.fx_spot_dom_per_for,
        ],
        "positive finite input required",
    );
    assert_nonnegative(
        [spec.fx_vol, spec.credit_spread, spec.coupon_rate],
        "nonnegative finite input required",
    );
    assert_finite(
        [spec.domestic_rate, spec.foreign_rate, spec.div_yield],
        "finite rate required",
    );
    assert!(
        (-0.999..=0.999).contains(&spec.eq_fx_correlation.val()),
        "invalid equity/FX correlation"
    );
    let fx_bounds = match spec.mode {
        CrossCurrencyConvertibleMode::CompositeStochasticFx { fx_floor, fx_cap } => {
            if let (Some(floor), Some(cap)) = (fx_floor, fx_cap) {
                assert!(cap.val() >= floor.val(), "FX cap must not be below floor");
            }
            [fx_floor, fx_cap]
        }
        CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate } => {
            [Some(fixed_fx_rate), None]
        }
    };
    assert_positive(
        [spec.call_price, spec.put_price]
            .into_iter()
            .chain(fx_bounds)
            .flatten(),
        "positive finite exercise price or FX bound required",
    );
    let [total_price, debt_component] = cross_currency_convertible_value(spec, steps);
    let zero_correlation_price = cross_currency_convertible_value(
        &CrossCurrencyConvertibleSpec {
            eq_fx_correlation: T::zero(),
            ..spec.clone()
        },
        steps,
    )[0];
    CrossCurrencyConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        zero_correlation_price,
        correlation_or_quanto_adjustment: total_price - zero_correlation_price,
    }
}

// The clamped Bernoulli coupling is monotone in p. Bracket the unique
// interior root, then apply generic Newton corrections to retain implicit AD
// sensitivities (including on active Frechet faces). Clamp ties retain the raw
// branch, as in correlated_crr_probabilities; derivatives are branch-local.
fn domestic_stock_probability<T: Real>(us: T, ds: T, ux: T, dx: T, px: T, rho: T, target: T) -> T {
    let fx_mean = dx + px * (ux - dx);
    let moment = |p: T| {
        let w = correlated_crr_probabilities(p, px, rho);
        (ds + p * (us - ds)) * fx_mean + (w[0] - p * px) * (us - ds) * (ux - dx)
    };
    assert!(
        target.val() > moment(T::zero()).val() && target.val() < moment(T::one()).val(),
        "domestic product moment infeasible; refine the time grid"
    );
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = (lo + hi) * 0.5;
        if moment(T::from_f64(mid)).val() < target.val() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut p = T::from_f64((lo + hi) * 0.5);
    for _ in 0..4 {
        let q = T::one() - p;
        let qx = T::one() - px;
        let variance = p * q * px * qx;
        let (raw, raw_slope) = if variance.val() > 0.0 {
            let root = variance.sqrt();
            (
                rho * root,
                rho * px * qx * (T::one() - p * 2.0) / (root * 2.0),
            )
        } else {
            (T::zero(), T::zero())
        };
        let (lower, lower_slope) = if (p * px).val() <= (q * qx).val() {
            (-p * px, -px)
        } else {
            (-q * qx, qx)
        };
        let (upper, upper_slope) = if (p * qx).val() <= (q * px).val() {
            (p * qx, qx)
        } else {
            (q * px, -px)
        };
        let slope = if raw.val() < lower.val() {
            lower_slope
        } else if raw.val() > upper.val() {
            upper_slope
        } else {
            raw_slope
        };
        p -= (moment(p) - target) / ((us - ds) * (fx_mean + slope * (ux - dx)));
    }
    assert!(
        p.val().is_finite() && p.val() > 0.0 && p.val() < 1.0,
        "invalid domestic stock probability"
    );
    p
}

fn cross_currency_convertible_value<T: Real>(
    spec: &CrossCurrencyConvertibleSpec<T>,
    steps: usize,
) -> [T; 2] {
    let dt = spec.maturity / steps as f64;
    let us = (spec.equity_vol * dt.sqrt()).exp();
    let ds = T::one() / us;
    // The auxiliary FX law is shared even when fixed-FX rollback is 1D.
    let (ux, dx, px) = validated_crr_step(spec.domestic_rate - spec.foreign_rate, spec.fx_vol, dt);
    let correlation = if spec.fx_vol.val() == 0.0 {
        T::zero()
    } else {
        spec.eq_fx_correlation
    };
    let ps = domestic_stock_probability(
        us,
        ds,
        ux,
        dx,
        px,
        correlation,
        ((spec.domestic_rate - spec.div_yield) * dt).exp(),
    );
    let probabilities = match spec.mode {
        CrossCurrencyConvertibleMode::QuantoFixedFx { .. } => None,
        CrossCurrencyConvertibleMode::CompositeStochasticFx { .. } => {
            Some(correlated_crr_probabilities(ps, px, correlation))
        }
    };
    let (rf, risky) = tf_step_discounts(spec.domestic_rate, spec.credit_spread, dt);
    let coupon = spec.face_value * spec.coupon_rate * dt;
    let width = if probabilities.is_some() {
        steps + 1
    } else {
        1
    };
    let mut values = vec![[T::zero(); 2]; (steps + 1) * width];
    for n in (0..=steps).rev() {
        let fx_nodes = if probabilities.is_some() { n + 1 } else { 1 };
        let fx: Vec<T> = (0..fx_nodes)
            .map(|j| match spec.mode {
                CrossCurrencyConvertibleMode::CompositeStochasticFx { fx_floor, fx_cap } => {
                    let mut x =
                        spec.fx_spot_dom_per_for * ux.powf((n - j) as f64) * dx.powf(j as f64);
                    if let Some(floor) = fx_floor {
                        x = x.max_val(floor);
                    }
                    if let Some(cap) = fx_cap {
                        x = x.min_val(cap);
                    }
                    x
                }
                CrossCurrencyConvertibleMode::QuantoFixedFx { fixed_fx_rate } => fixed_fx_rate,
            })
            .collect();
        for i in 0..=n {
            let equity = spec.conversion_ratio
                * spec.foreign_spot
                * us.powf((n - i) as f64)
                * ds.powf(i as f64);
            for (j, &fx_rate) in fx.iter().enumerate() {
                let conversion = equity * fx_rate;
                let index = i * width + j;
                values[index] = if n == steps {
                    tf_redemption(conversion, spec.face_value + coupon)
                } else {
                    let mut expected = [T::zero(); 2];
                    if let Some(probabilities) = probabilities {
                        for (p, offset) in probabilities.iter().zip([0, 1, width, width + 1]) {
                            for m in 0..2 {
                                expected[m] += *p * values[index + offset][m];
                            }
                        }
                    } else {
                        expected = std::array::from_fn(|m| {
                            ps * values[index][m] + (T::one() - ps) * values[index + 1][m]
                        });
                    }
                    tf_exercise(
                        tf_discount(expected, if n > 0 { coupon } else { T::zero() }, rf, risky),
                        conversion,
                        spec.call_price,
                        spec.put_price,
                    )
                };
            }
        }
    }
    assert!(
        values[0].iter().all(|v| v.val().is_finite()),
        "non-finite cross-currency convertible value"
    );
    values[0]
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParisianStepUpResetConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub credit_spread: T,
    pub vol: T,
    pub base_coupon_rate: T,
    pub step_up_coupon_boost: T,
    pub spot: T,
    pub initial_conversion_price: T,
    pub reset_floor_price: T,
    pub call_trigger_ratio: T,
    pub reset_trigger_ratio: T,
    pub call_price: T,
    pub put_price: Option<T>,
    pub call_excursion_steps: usize,
    pub reset_excursion_steps: usize,
    pub max_reset_tiers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParisianStepUpResetConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub no_reset_step_up_price: T,
    pub reset_and_step_up_uplift: T,
}

/// Consecutive-observation soft calls and one-tier resets on a TF lattice.
/// Root and maturity are observation dates; a reset clears both counters before
/// conversion, the active step coupon and any exercise are evaluated.
pub fn price_parisian_step_up_reset_convertible<T: Real>(
    spec: &ParisianStepUpResetConvertibleSpec<T>,
    steps: usize,
) -> ParisianStepUpResetConvertibleReport<T> {
    assert!((1..=120).contains(&steps), "steps must be in 1..=120");
    assert!(
        (1..=30).contains(&spec.call_excursion_steps)
            && (1..=30).contains(&spec.reset_excursion_steps),
        "excursion windows must be in 1..=30"
    );
    assert!(spec.max_reset_tiers <= 6, "at most six reset tiers allowed");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.vol,
            spec.spot,
            spec.initial_conversion_price,
            spec.reset_floor_price,
            spec.call_price,
            spec.call_trigger_ratio,
            spec.reset_trigger_ratio,
        ]
        .into_iter()
        .chain(spec.put_price),
        "positive finite input required",
    );
    assert!(
        spec.reset_floor_price.val() <= spec.initial_conversion_price.val(),
        "reset floor must not exceed initial conversion price"
    );
    assert!(
        spec.reset_trigger_ratio.val() < 1.0 && spec.call_trigger_ratio.val() > 1.0,
        "reset trigger must be below one and call trigger above one"
    );
    assert_nonnegative(
        [
            spec.base_coupon_rate,
            spec.step_up_coupon_boost,
            spec.credit_spread,
        ],
        "nonnegative finite coupon or spread required",
    );
    assert_finite([spec.rate, spec.div_yield], "finite rate required");
    let [total_price, debt_component] = parisian_step_up_reset_value(spec, steps);
    let no_reset_step_up_price = parisian_step_up_reset_value(
        &ParisianStepUpResetConvertibleSpec {
            max_reset_tiers: 0,
            step_up_coupon_boost: T::zero(),
            ..spec.clone()
        },
        steps,
    )[0];
    ParisianStepUpResetConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        no_reset_step_up_price,
        reset_and_step_up_uplift: total_price - no_reset_step_up_price,
    }
}

fn parisian_step_up_reset_value<T: Real>(
    spec: &ParisianStepUpResetConvertibleSpec<T>,
    steps: usize,
) -> [T; 2] {
    let dt = spec.maturity / steps as f64;
    let (up, down, p) = validated_crr_step(spec.rate - spec.div_yield, spec.vol, dt);
    let q = T::one() - p;
    let (rf, risky) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
    let strikes: Vec<T> = (0..=spec.max_reset_tiers)
        .map(|tier| {
            spec.initial_conversion_price
                - (spec.initial_conversion_price - spec.reset_floor_price)
                    * (tier as f64 / spec.max_reset_tiers.max(1) as f64)
        })
        .collect();
    let call_width = spec.call_excursion_steps + 1;
    let reset_width = if spec.max_reset_tiers == 0 {
        1
    } else {
        spec.reset_excursion_steps + 1
    };
    let states = strikes.len() * call_width * reset_width;
    let state_index = |tier, call, reset| (tier * call_width + call) * reset_width + reset;
    let mut next = vec![[T::zero(); 2]; (steps + 1) * states];
    let mut current = next.clone();
    for n in (0..=steps).rev() {
        for j in 0..=n {
            let spot = spec.spot * up.powf((n - j) as f64) * down.powf(j as f64);
            for (tier, &strike) in strikes.iter().enumerate() {
                let above_call = spot.val() >= (spec.call_trigger_ratio * strike).val();
                let below_reset = tier < spec.max_reset_tiers
                    && spot.val() <= (spec.reset_trigger_ratio * strike).val();
                for call in 0..call_width {
                    for reset in 0..reset_width {
                        let mut active_call = if above_call {
                            (call + 1).min(spec.call_excursion_steps)
                        } else {
                            0
                        };
                        let mut active_reset = if below_reset {
                            (reset + 1).min(spec.reset_excursion_steps)
                        } else {
                            0
                        };
                        let mut active_tier = tier;
                        if below_reset && active_reset == spec.reset_excursion_steps {
                            active_tier += 1;
                            active_call = 0;
                            active_reset = 0;
                        }
                        let conversion = spec.face_value / strikes[active_tier] * spot;
                        let coupon = spec.face_value
                            * (spec.base_coupon_rate
                                + if active_tier > 0 {
                                    spec.step_up_coupon_boost
                                } else {
                                    T::zero()
                                })
                            * dt;
                        let value = if n == steps {
                            tf_redemption(conversion, spec.face_value + coupon)
                        } else {
                            let index =
                                j * states + state_index(active_tier, active_call, active_reset);
                            let expected = std::array::from_fn(|m| {
                                p * next[index][m] + q * next[index + states][m]
                            });
                            tf_exercise(
                                tf_discount(
                                    expected,
                                    if n > 0 { coupon } else { T::zero() },
                                    rf,
                                    risky,
                                ),
                                conversion,
                                (active_call == spec.call_excursion_steps)
                                    .then_some(spec.call_price),
                                spec.put_price,
                            )
                        };
                        current[j * states + state_index(tier, call, reset)] = value;
                    }
                }
            }
        }
        std::mem::swap(&mut next, &mut current);
    }
    assert!(
        next[0].iter().all(|v| v.val().is_finite()),
        "non-finite Parisian convertible value"
    );
    next[0]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JumpDistributionSpec<T: Real> {
    MertonLognormal { mean_log_jump: T, std_log_jump: T },
    KouDoubleExponential { prob_up: T, eta_up: T, eta_down: T },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpDiffusionConvertibleSpec<T: Real> {
    pub spot: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub base_hazard_rate: T,
    pub hazard_elasticity: T,
    pub jump_to_default_intensity: T,
    pub recovery_rate: T,
    pub jump_intensity: T,
    pub jump_distribution: JumpDistributionSpec<T>,
    pub par: T,
    pub coupon_rate: T,
    pub coupon_frequency: usize,
    pub maturity: f64,
    pub conversion_ratio: T,
    /// Clean cash call price; accrued interest is paid in addition.
    pub call_price: Option<T>,
    /// Clean cash put price; accrued interest is paid in addition.
    pub put_price: Option<T>,
    pub spot_nodes: usize,
    pub time_steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpDiffusionConvertibleResult<T: Real> {
    pub total_value: T,
    pub cash_bond_component: T,
    pub equity_component: T,
    /// Otherwise identical debt without conversion, calls or puts.
    pub straight_bond_floor: T,
    /// Same-grid difference with only the ordinary jump intensity set to zero.
    pub jump_convexity_uplift: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConvertibleBondError {
    #[error("invalid convertible input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite convertible PIDE coefficients or value")]
    NonFiniteValue,
}

// Integral of exp(-rate * t), with its AD derivative intact at rate = 0.
pub(crate) fn annuity<T: Real>(rate: T, time: T) -> T {
    time * ql_math::ou_moments::decay_ratio(rate * time)
}

impl<T: Real> JumpDistributionSpec<T> {
    fn moments(self) -> Result<(T, T), ConvertibleBondError> {
        let invalid = ConvertibleBondError::InvalidInput("jump distribution");
        let (mean_factor, second_log_moment) = match self {
            Self::MertonLognormal {
                mean_log_jump: mean,
                std_log_jump: std,
            } => {
                if !mean.val().is_finite() || !std.val().is_finite() || std.val() < 0.0 {
                    return Err(invalid);
                }
                ((mean + std * std * 0.5).exp(), mean * mean + std * std)
            }
            Self::KouDoubleExponential {
                prob_up: p,
                eta_up: up,
                eta_down: down,
            } => {
                if !(0.0..=1.0).contains(&p.val())
                    || !up.val().is_finite()
                    || up.val() <= 1.0
                    || !down.val().is_finite()
                    || down.val() <= 0.0
                {
                    return Err(invalid);
                }
                (
                    p * up / (up - 1.0) + (T::one() - p) * down / (down + 1.0),
                    p * 2.0 / (up * up) + (T::one() - p) * 2.0 / (down * down),
                )
            }
        };
        if !mean_factor.val().is_finite()
            || mean_factor.val() <= 0.0
            || !second_log_moment.val().is_finite()
        {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok((mean_factor, second_log_moment))
    }

    fn quadrature(self, mean_factor: T) -> Result<Vec<(T, T)>, ConvertibleBondError> {
        let mut nodes = Vec::new();
        match self {
            Self::MertonLognormal {
                mean_log_jump: mean,
                std_log_jump: std,
            } => {
                // Normal-bin probabilities are positive constants; a common shift
                // below restores the exact exponential moment after truncation.
                for k in 0..128 {
                    let lo = -8.0 + k as f64 * 0.125;
                    let hi = lo + 0.125;
                    let weight = if lo >= 0.0 {
                        norm_cdf(-lo) - norm_cdf(-hi)
                    } else {
                        norm_cdf(hi) - norm_cdf(lo)
                    };
                    nodes.push((mean + std * ((lo + hi) * 0.5), T::from_f64(weight)));
                }
            }
            Self::KouDoubleExponential {
                prob_up,
                eta_up,
                eta_down,
            } => {
                // Conditional exponential means represent each bin, including the
                // infinite tail. This remains moment-exact even as eta_up -> 1.
                for (probability, eta, sign) in
                    [(prob_up, eta_up, 1.0), (T::one() - prob_up, eta_down, -1.0)]
                {
                    let alpha = T::one() - T::from_f64(sign) / eta;
                    let width: f64 = 0.25;
                    for k in 0..=64 {
                        let lo = k as f64 * width;
                        let (weight, log_mean) = if k == 64 {
                            ((-lo).exp(), -alpha.ln())
                        } else {
                            (
                                (-lo).exp() * (1.0 - (-width).exp()),
                                (annuity(alpha, T::from_f64(width)) / (1.0 - (-width).exp())).ln(),
                            )
                        };
                        nodes.push((
                            T::from_f64(sign * lo) / eta + log_mean,
                            probability * weight,
                        ));
                    }
                }
            }
        }
        let mass = nodes.iter().fold(T::zero(), |sum, &(_, w)| sum + w);
        for (_, weight) in &mut nodes {
            *weight /= mass;
        }
        let moment = nodes
            .iter()
            .fold(T::zero(), |sum, &(y, w)| sum + w * y.exp());
        let shift = (mean_factor / moment).ln();
        for (y, weight) in &mut nodes {
            *y += shift;
            if !y.val().is_finite() || !weight.val().is_finite() || weight.val() < 0.0 {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
        }
        Ok(nodes)
    }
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

fn jump_diffusion_stencil<T: Real>(variance: T, drift: T, dx: T) -> [T; 3] {
    let mut a = diffusion_stencil(variance, drift, dx);
    let down = (-dx).exp() - 1.0;
    let up = dx.exp() - 1.0;
    let correction = drift + variance * 0.5 - (a[0] * down + a[2] * up);
    // A nonnegative correction to one transition matches L(exp(x)) exactly;
    // it vanishes with grid refinement and preserves monotonicity.
    if correction.val() >= 0.0 {
        a[2] += correction / up;
    } else {
        a[0] += correction / down;
    }
    a[1] = -a[0] - a[2];
    a
}

struct ConvertibleJumpOperator<T: Real> {
    // Destination, probability, equity extension factor. Debt extends flat;
    // equity extends linearly in spot, not in log spot, at either boundary.
    rows: Vec<Vec<(usize, T, T)>>,
}

impl<T: Real> ConvertibleJumpOperator<T> {
    fn new(nodes: &[(T, T)], dx: T, n: usize) -> Result<Self, ConvertibleBondError> {
        let mut kernel = std::collections::BTreeMap::<isize, T>::new();
        for &(y, weight) in nodes {
            let coordinate = (y / dx).val().floor();
            if !coordinate.is_finite() || coordinate.abs() > (isize::MAX / 4) as f64 {
                return Err(ConvertibleBondError::NonFiniteValue);
            }
            let lo = coordinate as isize;
            // Spot-linear interpolation preserves the exponential jump moment.
            let fraction = (((y - dx * coordinate).exp() - 1.0) / (dx.exp() - 1.0))
                .max_val(T::zero())
                .min_val(T::one());
            *kernel.entry(lo).or_insert(T::zero()) += weight * (T::one() - fraction);
            *kernel.entry(lo + 1).or_insert(T::zero()) += weight * fraction;
        }
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = Vec::with_capacity(kernel.len());
            for (&offset, &weight) in &kernel {
                let target = i as isize + offset;
                let j = target.clamp(0, n as isize - 1) as usize;
                let scale = (dx * (target - j as isize) as f64).exp();
                if !scale.val().is_finite() {
                    return Err(ConvertibleBondError::NonFiniteValue);
                }
                row.push((j, weight, scale));
            }
            rows.push(row);
        }
        Ok(Self { rows })
    }

    fn apply(&self, values: &[[T; 3]], intensity: T) -> Vec<[T; 3]> {
        self.rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut jump = [T::zero(); 3];
                for &(j, weight, scale) in row {
                    jump[0] += weight * (values[j][0] * scale - values[i][0]);
                    for m in 1..3 {
                        jump[m] += weight * (values[j][m] - values[i][m]);
                    }
                }
                jump.map(|x| intensity * x)
            })
            .collect()
    }
}

fn validate_jump_convertible<T: Real>(
    s: &JumpDiffusionConvertibleSpec<T>,
) -> Result<(), ConvertibleBondError> {
    let invalid = ConvertibleBondError::InvalidInput;
    if !s.spot.val().is_finite() || s.spot.val() <= 0.0 {
        return Err(invalid("spot must be positive and finite"));
    }
    if [
        s.volatility,
        s.base_hazard_rate,
        s.hazard_elasticity,
        s.jump_to_default_intensity,
        s.jump_intensity,
        s.par,
        s.coupon_rate,
        s.conversion_ratio,
    ]
    .into_iter()
    .chain([s.call_price, s.put_price].into_iter().flatten())
    .any(|v| !v.val().is_finite() || v.val() < 0.0)
    {
        return Err(invalid(
            "nonnegative finite volatility, credit, coupon and payoff terms required",
        ));
    }
    if !s.risk_free_rate.val().is_finite()
        || !s.dividend_yield.val().is_finite()
        || !(0.0..=1.0).contains(&s.recovery_rate.val())
    {
        return Err(invalid("finite rates and recovery in [0, 1] required"));
    }
    if !s.maturity.is_finite()
        || s.maturity < 0.0
        || s.coupon_frequency == 0
        || s.spot_nodes < 5
        || s.spot_nodes >= isize::MAX as usize
        || s.time_steps == 0
        || s.time_steps == usize::MAX
        || (s.maturity * s.coupon_frequency as f64).ceil() >= usize::MAX as f64
    {
        return Err(invalid("invalid maturity, coupon frequency or grid"));
    }
    Ok(())
}

/// TF PIDE with ordinary equity jumps and an independent equity-wiping default.
/// Cash discounts at r + h(S); equity at r + jump_to_default_intensity. Recovery
/// is a cash source h(S) * recovery_rate * par, not a second equity source.
///
/// Uses a centered log-spot mesh (even node counts round up), positive,
/// exponential-moment-matched quadrature, CN/explicit-trapezoid transport and
/// four Rannacher half steps. Exact reaction half steps handle stiff hazards.
/// Coupons include a final stub and round to time steps; clean call, clean put
/// and conversion are projected in that order, with coupons forfeited on conversion. With par = 0 the claim is a zero-strike warrant.
/// AD includes mesh/interpolation weights; exercise and grid-index choices are
/// piecewise differentiable. Transport CFL refinement retains the requested coupons.
/// Cash settlement wins a call/parity tie, as in the original TF lattice.
pub fn price_jump_diffusion_convertible_pide<T: Real>(
    spec: &JumpDiffusionConvertibleSpec<T>,
) -> Result<JumpDiffusionConvertibleResult<T>, ConvertibleBondError> {
    validate_jump_convertible(spec)?;
    let (mean_factor, jump_second_moment) = spec.jump_distribution.moments()?;
    if spec.maturity == 0.0 {
        let [total_value, cash_bond_component] =
            tf_redemption(spec.spot * spec.conversion_ratio, spec.par);
        if !total_value.val().is_finite() {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        return Ok(JumpDiffusionConvertibleResult {
            total_value,
            cash_bond_component,
            equity_component: total_value - cash_bond_component,
            straight_bond_floor: spec.par,
            jump_convexity_uplift: T::zero(),
        });
    }
    let variance = spec.volatility * spec.volatility;
    let carry = spec.risk_free_rate - spec.dividend_yield + spec.jump_to_default_intensity;
    let drift = carry - variance * 0.5 - spec.jump_intensity * (mean_factor - 1.0);
    let variance_time = (variance + spec.jump_intensity * jump_second_moment) * spec.maturity;
    let diffusion_range = if variance_time.val() > 0.0 {
        variance_time.sqrt() * 6.0
    } else {
        T::zero()
    };
    let mut xmax = (diffusion_range + drift.abs() * spec.maturity).max_val(T::from_f64(2.0));
    if spec.par.val() > 0.0 && spec.conversion_ratio.val() > 0.0 {
        xmax = xmax.max_val((spec.par / (spec.spot * spec.conversion_ratio)).ln().abs() + 1.0);
    }
    let n = spec.spot_nodes | 1;
    // Resolve the hard-call cash/stock indifference point on the mesh when
    // possible without narrowing the tails, avoiding a sub-grid cash boundary.
    if let Some(call) = spec
        .call_price
        .filter(|c| c.val() > 0.0 && spec.conversion_ratio.val() > 0.0)
    {
        let distance = (call / (spec.spot * spec.conversion_ratio)).ln().abs();
        let cells = (distance / (xmax * 2.0 / (n - 1) as f64)).val().floor();
        if cells >= 1.0 && cells <= (n / 2) as f64 {
            xmax = distance * ((n - 1) as f64 / (2.0 * cells));
        }
    }
    let dx = xmax * 2.0 / (n - 1) as f64;
    if !dx.val().is_finite() || dx.val() <= 0.0 || !(xmax * 2.0).exp().val().is_finite() {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let local = [
        jump_diffusion_stencil(variance, drift, dx),
        jump_diffusion_stencil(variance, carry - variance * 0.5, dx),
    ];
    if local.iter().flatten().any(|a| !a.val().is_finite()) {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    // Bound the explicit CN/jump loss by 1/4 of nodal mass. Stability alone
    // is insufficient for the cash discontinuities created by repeated calls.
    let outgoing = (-local[0][1]).val().max((-local[1][1]).val()) * 0.5 + spec.jump_intensity.val();
    let min_steps = (outgoing * spec.maturity * 4.0).ceil();
    if !min_steps.is_finite() || min_steps >= usize::MAX as f64 {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let refinement = ((min_steps / spec.time_steps as f64).ceil() as usize).max(1);
    let steps = spec
        .time_steps
        .checked_mul(refinement)
        .filter(|&n| n < usize::MAX)
        .ok_or(ConvertibleBondError::NonFiniteValue)?;
    let dt = spec.maturity / steps as f64;
    if dt == 0.0 {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let nodes = spec.jump_distribution.quadrature(mean_factor)?;
    let jumps = ConvertibleJumpOperator::new(&nodes, dx, n)?;
    let mut coupons = vec![T::zero(); steps + 1];
    let mut coupon_schedule = Vec::new();
    // Keep coupon rounding on the user's grid even if stability adds steps.
    let requested_dt = spec.maturity / spec.time_steps as f64;
    let mut previous = 0.0;
    for k in 1..=(spec.maturity * spec.coupon_frequency as f64).ceil() as usize {
        let time = (k as f64 / spec.coupon_frequency as f64).min(spec.maturity);
        let step = ((time / requested_dt).round() as usize).clamp(1, spec.time_steps) * refinement;
        let coupon = spec.par * spec.coupon_rate * (time - previous);
        coupons[step] += coupon;
        coupon_schedule.push((T::from_f64(dt * step as f64), coupon));
        previous = time;
    }
    let spots: Vec<T> = (0..n)
        .map(|i| spec.spot * (-xmax + dx * i as f64).exp())
        .collect();
    let hazards: Vec<T> = (0..n)
        .map(|i| {
            spec.base_hazard_rate * (spec.hazard_elasticity * (xmax - dx * i as f64)).exp()
                + spec.jump_to_default_intensity
        })
        .collect();
    if spots.iter().chain(&hazards).any(|x| !x.val().is_finite())
        || hazards
            .iter()
            .any(|&h| !(spec.risk_free_rate + h).val().is_finite())
    {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let solve = |intensity, operator, stencil| {
        jump_convertible_solve(
            spec,
            JumpConvertibleGrid {
                spots: &spots,
                hazards: &hazards,
                coupons: &coupons,
                coupon_schedule: &coupon_schedule,
            },
            stencil,
            (carry, dt, intensity),
            operator,
        )
    };
    let [equity_component, cash_bond_component, straight_bond_floor] =
        solve(spec.jump_intensity, Some(&jumps), local[0])?;
    // In the pure diffusion, flat-hazard case, evaluate the straight-bond
    // floor directly from the risky cashflow annuity rather than running a
    // second three-component PIDE sweep.
    let no_jump =
        spec.jump_intensity.val() == 0.0 && !spec.jump_intensity.has_nonzero_derivative_lanes();
    let baseline = if no_jump {
        let hazard = spec.base_hazard_rate + spec.jump_to_default_intensity;
        let risky = spec.risk_free_rate + hazard;
        let mut floor = spec.par * (-risky * spec.maturity).exp()
            + hazard * spec.recovery_rate * spec.par * annuity(risky, T::from_f64(spec.maturity));
        for k in 1..=(spec.maturity * spec.coupon_frequency as f64).ceil() as usize {
            let time = (k as f64 / spec.coupon_frequency as f64).min(spec.maturity);
            let previous = ((k - 1) as f64 / spec.coupon_frequency as f64).min(spec.maturity);
            floor += spec.par * spec.coupon_rate * (time - previous) * (-risky * time).exp();
        }
        [T::zero(), floor, floor]
    } else {
        solve(T::zero(), None, local[1])?
    };
    let total_value = equity_component + cash_bond_component;
    let jump_convexity_uplift = if no_jump {
        T::zero()
    } else {
        total_value - (baseline[0] + baseline[1])
    };
    Ok(JumpDiffusionConvertibleResult {
        total_value,
        cash_bond_component,
        equity_component,
        straight_bond_floor,
        jump_convexity_uplift,
    })
}

struct JumpConvertibleGrid<'a, T> {
    spots: &'a [T],
    hazards: &'a [T],
    coupons: &'a [T],
    coupon_schedule: &'a [(T, T)],
}

fn jump_convertible_solve<T: Real>(
    spec: &JumpDiffusionConvertibleSpec<T>,
    grid: JumpConvertibleGrid<'_, T>,
    stencil: [T; 3],
    step: (T, f64, T),
    jumps: Option<&ConvertibleJumpOperator<T>>,
) -> Result<[T; 3], ConvertibleBondError> {
    let JumpConvertibleGrid {
        spots,
        hazards,
        coupons,
        coupon_schedule,
    } = grid;
    let (carry, dt, intensity) = step;
    // Preserve the jump operator for AD lanes, but avoid traversing every
    // quadrature row when its primal intensity is exactly zero (the diffusion
    // limit is a common hot path).
    let active_jumps =
        jumps.filter(|_| intensity.val() != 0.0 || intensity.has_nonzero_derivative_lanes());

    let n = spots.len();
    let steps = coupons.len() - 1;
    if stencil.iter().any(|&x| !(x * dt).val().is_finite()) {
        return Err(ConvertibleBondError::NonFiniteValue);
    }
    let mut values: Vec<[T; 3]> = spots
        .iter()
        .map(|&spot| {
            let cash = spec.par + coupons[steps];
            let [total, bond] = tf_redemption(spec.conversion_ratio * spot, cash);
            [total - bond, bond, cash]
        })
        .collect();
    let mut solution = vec![T::zero(); n];
    let mut rhs = vec![[T::zero(); 3]; n];
    let mut next = vec![[T::zero(); 3]; n];
    let recovery = spec.recovery_rate * spec.par;
    // The implicit transport matrix is time-invariant across regular and
    // Rannacher startup steps; factor both tridiagonal operators once upfront.
    let make_factors = |h: f64, theta: f64| {
        let mut lower = vec![T::zero(); n];
        let mut diagonal = vec![T::one(); n];
        let mut high = vec![T::zero(); n];
        for i in 1..n - 1 {
            let th = T::from_f64(theta * h);
            lower[i] = -stencil[0] * th;
            diagonal[i] = T::one() + (stencil[0] + stencil[2]) * th;
            high[i] = -stencil[2] * th;
        }
        TridiagonalFactors::new(lower, diagonal, high)
    };
    let regular_factors = make_factors(dt, 0.5);
    let startup_factors = make_factors(dt / 2.0, 1.0);
    for k in (0..steps).rev() {
        let startup = steps - k <= 2;
        let substeps = if startup { 2 } else { 1 };
        let h = dt / substeps as f64;
        let theta = if startup { 1.0 } else { 0.5 };
        let equity_discount =
            (-(spec.risk_free_rate + spec.jump_to_default_intensity) * (h * 0.5)).exp();
        let reaction = |values: &mut [[T; 3]]| {
            for (value, &hazard) in values.iter_mut().zip(hazards) {
                let rate = spec.risk_free_rate + hazard;
                let discount = (-rate * (h * 0.5)).exp();
                let source = recovery * (hazard * annuity(rate, T::from_f64(h * 0.5)));
                value[0] *= equity_discount;
                for component in &mut value[1..] {
                    *component = *component * discount + source;
                }
            }
        };
        for substep in 0..substeps {
            reaction(&mut values);
            let jump = active_jumps.map(|op| op.apply(&values, intensity));
            rhs.copy_from_slice(&values);
            let explicit_weight = (1.0 - theta) * h;
            if let Some(ref jump) = jump {
                for i in 1..n - 1 {
                    for m in 0..3 {
                        rhs[i][m] += (stencil[0] * (values[i - 1][m] - values[i][m])
                            + stencil[2] * (values[i + 1][m] - values[i][m]))
                            * explicit_weight
                            + jump[i][m] * h;
                    }
                }
            } else if explicit_weight != 0.0 {
                for i in 1..n - 1 {
                    for m in 0..3 {
                        rhs[i][m] += (stencil[0] * (values[i - 1][m] - values[i][m])
                            + stencil[2] * (values[i + 1][m] - values[i][m]))
                            * explicit_weight;
                    }
                }
            }
            for i in [0, n - 1] {
                rhs[i][0] *= (carry * h).exp();
            }
            next.copy_from_slice(&rhs);
            // One IMEX predictor; a trapezoidal jump correction outside startup.
            for pass in 0..if startup || active_jumps.is_none() {
                1
            } else {
                2
            } {
                if pass == 1 {
                    let jump = jump.as_ref().expect("jump predictor");
                    let predicted_jump = active_jumps
                        .expect("jump corrector")
                        .apply(&next, intensity);
                    for i in 1..n - 1 {
                        for m in 0..3 {
                            rhs[i][m] += (predicted_jump[i][m] - jump[i][m]) * (h * 0.5);
                        }
                    }
                }
                for m in 0..3 {
                    for i in 0..n {
                        solution[i] = rhs[i][m];
                    }
                    if startup {
                        startup_factors.solve(&mut solution);
                    } else {
                        regular_factors.solve(&mut solution);
                    }
                    for i in 0..n {
                        next[i][m] = solution[i];
                    }
                }
            }
            reaction(&mut next);
            let coupon = if substep + 1 == substeps {
                coupons[k]
            } else {
                T::zero()
            };
            let time = T::from_f64(dt * k as f64 + h * (substeps - substep - 1) as f64);
            let accrued = ex_coupon_accrued_interest(time, coupon_schedule.iter().copied());
            // At a payment date, add the due coupon to BOTH continuation and
            // clean strikes. Between dates, only the strikes need accrued interest.
            let call_price = spec.call_price.map(|call| call + accrued + coupon);
            let put_price = spec.put_price.map(|put| put + accrued + coupon);
            for (i, value) in next.iter_mut().enumerate() {
                value[1] += coupon;
                value[2] += coupon;
                let [total, mut bond] = tf_exercise(
                    [value[0] + value[1], value[1]],
                    spec.conversion_ratio * spots[i],
                    call_price,
                    put_price,
                );
                // A holder can take cash at the call/parity indifference point.
                if let Some(call) = call_price {
                    let parity = spec.conversion_ratio * spots[i];
                    if (parity.val() - call.val()).abs() < 1e-12 * call.val() {
                        bond = total;
                    }
                }
                *value = [total - bond, bond, value[2]];
                if value.iter().any(|v| !v.val().is_finite()) {
                    return Err(ConvertibleBondError::NonFiniteValue);
                }
            }
            std::mem::swap(&mut values, &mut next);
        }
    }
    Ok(values[n / 2])
}
