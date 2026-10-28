#![allow(clippy::needless_range_loop)]
use ql_ad::{Dual, Real};
use ql_vol::black_scholes_price;
#[derive(Clone, Debug)]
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
pub fn price_convertible_bond_tf<T: Real>(s: &ConvertibleBondSpec<T>, steps: usize) -> (T, T) {
    let n = steps.max(1);
    let dt = s.maturity / n as f64;
    // In the zero-volatility limit the CRR up/down factors coincide and the
    // usual risk-neutral probability is 0/0.  Collapse to a deterministic
    // forward growth factor instead; using `p=0.5` keeps both branches equal
    // while preserving the correct drift.
    let deterministic = s.vol.val().abs() < 1e-14;
    let u = if deterministic {
        ((s.rate - s.div_yield) * dt).exp()
    } else {
        (s.vol * dt.sqrt()).exp()
    };
    let d = if deterministic { u } else { T::one() / u };
    let p = if deterministic {
        T::from_f64(0.5)
    } else {
        (((s.rate - s.div_yield) * dt).exp() - d) / (u - d)
    };
    let mut v = vec![T::zero(); n + 1];
    let mut b = v.clone();
    let mut step_coupons = vec![T::zero(); n + 1];
    let mut previous = T::zero();
    for &ct in &s.coupon_times {
        if ct.val() > previous.val() {
            let step_idx = ((ct / dt).val().round() as usize).clamp(1, n);
            step_coupons[step_idx] += s.face_value * s.coupon_rate * (ct - previous);
            previous = ct;
        }
    }
    let maturity_coupon = step_coupons[n];
    for i in 0..=n {
        let spot = s.spot * u.powf((n - i) as f64) * d.powf(i as f64);
        let conv = s.conversion_ratio * spot;
        let cash = s.face_value + maturity_coupon;
        v[i] = conv.max_val(cash);
        b[i] = if conv.val() >= cash.val() {
            T::zero()
        } else {
            cash
        };
    }
    for k in (0..n).rev() {
        for i in 0..=k {
            let ev = p * v[i] + (T::one() - p) * v[i + 1];
            let eb = p * b[i] + (T::one() - p) * b[i + 1];
            let mut val =
                (-s.rate * dt).exp() * (ev - eb) + (-(s.rate + s.credit_spread) * dt).exp() * eb;
            let mut bb = (-(s.rate + s.credit_spread) * dt).exp() * eb;
            if let Some(c) = s.call_price
                && val.val() > c.val()
            {
                val = c;
                bb = c;
            }
            if let Some(q) = s.put_price
                && val.val() < q.val()
            {
                val = q;
                bb = q;
            }
            if k > 0 {
                let coupon = step_coupons[k];
                val += coupon;
                bb += coupon;
            }
            let spot = s.spot * u.powf((k - i) as f64) * d.powf(i as f64);
            let conv = s.conversion_ratio * spot;
            if conv.val() > val.val() {
                val = conv;
                bb = T::zero();
            }
            v[i] = val;
            b[i] = bb;
        }
    }
    (v[0], b[0])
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

#[derive(Clone, Debug)]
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

#[derive(Copy, Clone, Debug)]
pub struct AfvConvertibleValuation<T: Real> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub local_hazard_rate_spot: T,
}

fn solve_tridiag_generic<T: Real>(l: &[T], d: &[T], u: &[T], rhs: &[T]) -> Vec<T> {
    let n = d.len();
    let mut c_p = vec![T::zero(); n];
    let mut d_p = vec![T::zero(); n];
    c_p[0] = u[0] / d[0];
    d_p[0] = rhs[0] / d[0];
    for i in 1..n {
        let denom = d[i] - l[i] * c_p[i - 1];
        if i + 1 < n {
            c_p[i] = u[i] / denom;
        }
        d_p[i] = (rhs[i] - l[i] * d_p[i - 1]) / denom;
    }
    let mut x = vec![T::zero(); n];
    x[n - 1] = d_p[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_p[i] - c_p[i] * x[i + 1];
    }
    x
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

    let sig2 = spec.vol * spec.vol;
    for _step in 0..nt {
        let mut l = vec![T::zero(); m];
        let mut d = vec![T::zero(); m];
        let mut u = vec![T::zero(); m];
        let mut rhs_cb = vec![T::zero(); m];
        let mut rhs_bf = vec![T::zero(); m];

        for i in 0..m {
            let lam = lambdas[i];
            let s_post_def = spots[i] * (T::one() - spec.equity_loss_on_default_eta);
            let rec_debt = spec.bond_recovery_rate * spec.face_value;
            let def_payoff_cb = smooth_max(rec_debt, spec.conversion_ratio * s_post_def);

            if i == 0 || i + 1 == m {
                d[i] = T::one() + (spec.rate + lam) * dt;
                rhs_cb[i] = u_cb[i] + coupon_dt + lam * def_payoff_cb * dt;
                rhs_bf[i] = u_bf[i] + coupon_dt + lam * rec_debt * dt;
            } else {
                // AFV (2003) Eq. 12: risk-neutral drift includes +\lambda(S) \eta for default jump martingale compensation
                let mu_x =
                    spec.rate - spec.div_yield + lam * spec.equity_loss_on_default_eta - sig2 * 0.5;
                let a_diff = sig2 * 0.5 / (dx * dx);
                let b_adv = mu_x / (2.0 * dx);
                l[i] = -(a_diff - b_adv) * dt;
                u[i] = -(a_diff + b_adv) * dt;
                d[i] = T::one() + (spec.rate + lam + a_diff * 2.0) * dt;
                rhs_cb[i] = u_cb[i] + coupon_dt + lam * def_payoff_cb * dt;
                rhs_bf[i] = u_bf[i] + coupon_dt + lam * rec_debt * dt;
            }
        }

        u_cb = solve_tridiag_generic(&l, &d, &u, &rhs_cb);
        u_bf = solve_tridiag_generic(&l, &d, &u, &rhs_bf);

        for i in 0..m {
            let conv = spec.conversion_ratio * spots[i];
            let mut val = u_cb[i];
            if let Some(call_p) = spec.call_price {
                let trig_ok = spec
                    .soft_call_trigger_spot
                    .map(|tr| spots[i].val() >= tr.val())
                    .unwrap_or(true);
                if trig_ok {
                    let call_cap = smooth_max(call_p, conv);
                    val = smooth_min(val, call_cap);
                }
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

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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
    let annuity = (T::one() - (-s.risk_free_rate * s.maturity).exp())
        / s.risk_free_rate.max_val(T::from_f64(1e-10));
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

#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    let s_soft = s.soft_call_trigger_spot.max_val(T::from_f64(1e-12));
    let excess = smooth_pos(sp - s.soft_call_trigger_spot) / s_soft;
    s.make_whole_max_bonus_shares
        * (-s.make_whole_time_decay * t_frac).exp()
        * (-s.make_whole_moneyness_decay * excess).exp()
}

fn cb_tree<T: Real>(s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>, q: T, mw: bool) -> (T, T) {
    let n = s.tree_steps.max(1);
    let dt = s.maturity_years / T::from_f64(n as f64);
    let u = (s.volatility * dt.sqrt()).exp();
    let d = T::one() / u;
    let den = (u - d).max_val(T::from_f64(1e-12));
    let p = (((s.risk_free_rate - s.dividend_yield) * dt).exp() - d) / den;
    let disc = (-(s.risk_free_rate + s.credit_spread * T::from_f64(0.5)) * dt).exp();
    let coup = s.par_value * s.coupon_rate_annual * dt;
    let mut v = vec![T::zero(); n + 1];
    for i in 0..=n {
        let sp = s.spot * u.powf((n - i) as f64) * d.powf(i as f64);
        let g = s.conversion_ratio
            + if mw {
                mw_bonus_shares(s, sp, T::one())
            } else {
                T::zero()
            };
        let parity = (T::one() - q) * g * sp + q * s.par_value * s.debt_relief_retention_fraction;
        v[i] = parity.max_val(s.par_value);
    }
    let mut delta_t0 = T::zero();
    for k in (0..n).rev() {
        let mut next = vec![T::zero(); k + 1];
        let t_frac = T::from_f64(k as f64 / n as f64);
        for i in 0..=k {
            let sp = s.spot * u.powf((k - i) as f64) * d.powf(i as f64);
            let ev = disc * (p * v[i] + (T::one() - p) * v[i + 1] + coup);
            let g = s.conversion_ratio
                + if mw {
                    mw_bonus_shares(s, sp, t_frac)
                } else {
                    T::zero()
                };
            let parity =
                (T::one() - q) * g * sp + q * s.par_value * s.debt_relief_retention_fraction;
            let w = T::one()
                / (T::one()
                    + (-(sp - s.soft_call_trigger_spot)
                        / (T::from_f64(0.05)
                            * s.soft_call_trigger_spot.max_val(T::from_f64(1e-12))))
                    .exp());
            let call = smooth_max(s.call_price, parity);
            next[i] = (ev * (T::one() - w) + call * w).max_val(parity);
        }
        if k == 1 {
            let sp_up = s.spot * u;
            let sp_dn = s.spot * d;
            delta_t0 = (next[0] - next[1]) / (s.spot * (u - d)).max_val(T::from_f64(1e-12));
            let _ = (sp_up, sp_dn);
        }
        v = next;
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

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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
    let coupon_pv = s.annual_coupon_rate * s.face_value * (T::one() - (-y * t).exp()) / y;
    let floor = coupon_pv + s.face_value * (-y * t).exp();
    let vol = s.implied_volatility.max_val(T::from_f64(1e-8));
    let d1 = ((s.stock_price / (s.face_value / s.conversion_ratio + T::from_f64(1e-14))).ln()
        + (s.risk_free_rate - s.stock_dividend_yield + T::from_f64(0.5) * vol * vol) * t)
        / (vol * t.sqrt());
    let d2 = d1 - vol * t.sqrt();
    let call = s.stock_price * (-s.stock_dividend_yield * t).exp() * d1.norm_cdf()
        - (s.face_value / s.conversion_ratio) * (-(s.risk_free_rate) * t).exp() * d2.norm_cdf();
    let theo = floor + call * s.conversion_ratio;
    let delta = s.conversion_ratio * (-s.stock_dividend_yield * t).exp() * d1.norm_cdf();
    let gamma = s.conversion_ratio * (-s.stock_dividend_yield * t).exp() * d1.norm_pdf()
        / (s.stock_price * vol * t.sqrt());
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

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> SirbuShreveDilutionMakeWholeConvertibleSpec<T> {
        SirbuShreveDilutionMakeWholeConvertibleSpec {
            spot: x,
            volatility: T::from_f64(0.2),
            risk_free_rate: T::from_f64(0.03),
            dividend_yield: T::zero(),
            credit_spread: T::from_f64(0.02),
            maturity_years: T::from_f64(3.),
            par_value: T::from_f64(100.),
            coupon_rate_annual: T::from_f64(0.03),
            conversion_ratio: T::from_f64(0.8),
            existing_shares_millions: T::from_f64(100.),
            convertible_issue_count_millions: T::from_f64(10.),
            debt_relief_retention_fraction: T::zero(),
            call_price: T::from_f64(105.),
            soft_call_trigger_spot: T::from_f64(110.),
            make_whole_max_bonus_shares: T::from_f64(0.2),
            make_whole_time_decay: T::from_f64(0.2),
            make_whole_moneyness_decay: T::from_f64(0.3),
            tree_steps: 16,
        }
    }
    #[test]
    fn domain_suite_36() {
        let r = price_sirbu_shreve_dilution_and_makewhole_convertible(&mk(100.));
        assert!(r.undiluted_convertible_price > r.diluted_convertible_price);
        assert!(r.make_whole_enhanced_price >= r.diluted_convertible_price);
        let h = 1e-5;
        let fd = (price_sirbu_shreve_dilution_and_makewhole_convertible(&mk(100. + h))
            .make_whole_enhanced_price
            - price_sirbu_shreve_dilution_and_makewhole_convertible(&mk(100. - h))
                .make_whole_enhanced_price)
            / (2. * h);
        let ad = price_sirbu_shreve_dilution_and_makewhole_convertible(&mk(Dual::<1>::variable(
            100., 0,
        )))
        .make_whole_enhanced_price;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn cb<T: Real>(x: T) -> ThorpKassoufCalamosConvertibleArbSpec<T> {
        ThorpKassoufCalamosConvertibleArbSpec {
            stock_price: x,
            conversion_ratio: T::from_f64(0.8),
            convertible_market_price: T::from_f64(95.0),
            face_value: T::from_f64(100.0),
            annual_coupon_rate: T::from_f64(0.03),
            stock_dividend_yield: T::from_f64(0.01),
            risk_free_rate: T::from_f64(0.02),
            credit_spread: T::from_f64(0.03),
            short_stock_rebate_rate: T::from_f64(0.01),
            implied_volatility: T::from_f64(0.2),
            realized_volatility: T::from_f64(0.22),
            maturity: T::from_f64(3.0),
        }
    }
    #[test]
    fn convertible_arb_dual_fd() {
        let r = analyze_thorp_kassouf_calamos_convertible_arbitrage(&cb(100.0));
        assert!(
            (r.conversion_parity * (1.0 + r.conversion_premium_ratio)
                - cb(100.0).convertible_market_price)
                .abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (analyze_thorp_kassouf_calamos_convertible_arbitrage(&cb(100.0 + h))
            .theoretical_convertible_value
            .val()
            - analyze_thorp_kassouf_calamos_convertible_arbitrage(&cb(100.0 - h))
                .theoretical_convertible_value
                .val())
            / (2.0 * h);
        let ad =
            analyze_thorp_kassouf_calamos_convertible_arbitrage(&cb(Dual::<1>::variable(100.0, 0)))
                .theoretical_convertible_value;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn koziol_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> KoziolAsquithFasbStrategicConvertibleSpec<T> {
            KoziolAsquithFasbStrategicConvertibleSpec {
                firm_value: T::from_f64(10000.0),
                debt_face_value: T::from_f64(8000.0),
                existing_shares: T::from_f64(100.0),
                new_shares_blockholder1: T::from_f64(10.0),
                new_shares_blockholder2: T::from_f64(8.0),
                coupon_rate: T::from_f64(0.04),
                corporate_tax_rate: T::from_f64(0.25),
                dividend_yield: T::from_f64(0.01),
                stock_price: x,
                base_conversion_ratio: T::one(),
                induced_sweetened_conversion_ratio: T::from_f64(1.1),
                cash_sweetener_amount: T::one(),
                call_price: T::from_f64(120.0),
                firm_volatility: T::from_f64(0.2),
                risk_free_rate: T::from_f64(0.03),
                maturity: T::from_f64(5.0),
            }
        }
        let r = evaluate_koziol_asquith_fasb_strategic_convertible(&mk(100.0));
        assert!(
            r.blockholder1_dilution_factor > r.joint_conversion_dilution_factor
                && r.koziol_preemptive_threshold_firm_value
                    < r.koziol_cooperative_threshold_firm_value
                && r.fasb_asu2024_04_induced_conversion_expense >= 0.0
        );
        let h = 1e-5;
        let fd = (evaluate_koziol_asquith_fasb_strategic_convertible(&mk(100.0 + h))
            .strategic_convertible_fair_value
            - evaluate_koziol_asquith_fasb_strategic_convertible(&mk(100.0 - h))
                .strategic_convertible_fair_value)
            / (2.0 * h);
        let ad =
            evaluate_koziol_asquith_fasb_strategic_convertible(&mk(Dual::<1>::variable(100.0, 0)))
                .strategic_convertible_fair_value;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn afv_convertible_bond_pde_bounds_hazard_monotonicity_and_ad() {
        let spec = AfvConvertibleBondSpec {
            spot: 100.0,
            conversion_ratio: 1.0,
            face_value: 100.0,
            coupon_rate: 0.03,
            maturity: 2.0,
            rate: 0.04,
            div_yield: 0.01,
            vol: 0.25,
            base_hazard_rate: 0.02,
            hazard_equity_elasticity: 1.2,
            equity_loss_on_default_eta: 0.5,
            bond_recovery_rate: 0.40,
            call_price: Some(115.0),
            soft_call_trigger_spot: Some(130.0),
            put_price: Some(95.0),
        };
        let v = price_convertible_bond_afv_pde(&spec, 21, 16);
        assert!(v.total_price >= v.bond_floor);
        assert!(v.total_price >= spec.conversion_ratio * spec.spot - 1e-2);
        assert!(v.equity_option_value > 0.0);

        let mut high_haz = spec.clone();
        high_haz.base_hazard_rate = 0.06;
        let v_high = price_convertible_bond_afv_pde(&high_haz, 21, 16);
        assert!(v_high.bond_floor < v.bond_floor);

        let h = 1e-5;
        let eval_s = |s0: f64| {
            let mut sp = spec.clone();
            sp.spot = s0;
            price_convertible_bond_afv_pde(&sp, 21, 16).total_price
        };
        let fd = (eval_s(100.0 + h) - eval_s(100.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = AfvConvertibleBondSpec {
            spot: D::variable(100.0, 0),
            conversion_ratio: D::one(),
            face_value: D::from_value(100.0),
            coupon_rate: D::from_value(0.03),
            maturity: D::from_value(2.0),
            rate: D::from_value(0.04),
            div_yield: D::from_value(0.01),
            vol: D::from_value(0.25),
            base_hazard_rate: D::from_value(0.02),
            hazard_equity_elasticity: D::from_value(1.2),
            equity_loss_on_default_eta: D::from_value(0.5),
            bond_recovery_rate: D::from_value(0.40),
            call_price: Some(D::from_value(115.0)),
            soft_call_trigger_spot: Some(D::from_value(130.0)),
            put_price: Some(D::from_value(95.0)),
        };
        let ad = price_convertible_bond_afv_pde(&spec_d, 21, 16).total_price;
        assert!(ad.d[0] > 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-4);
    }
}

#[path = "convertible_bond/evaluate_an_daoquan_clifford_chance_resettable_convertible_module.rs"]
mod evaluate_an_daoquan_clifford_chance_resettable_convertible_module;
#[allow(unused_imports)]
pub use evaluate_an_daoquan_clifford_chance_resettable_convertible_module::*;

#[path = "convertible_bond/evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_module.rs"]
mod evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_module;
#[allow(unused_imports)]
pub use evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_module::*;

#[path = "convertible_bond/evaluate_despiegeleer_mandatory_convertible_decs_and_percs_module.rs"]
mod evaluate_despiegeleer_mandatory_convertible_decs_and_percs_module;
#[allow(unused_imports)]
pub use evaluate_despiegeleer_mandatory_convertible_decs_and_percs_module::*;

#[path = "convertible_bond/evaluate_despiegeleer_cb_soft_call_make_whole_module.rs"]
mod evaluate_despiegeleer_cb_soft_call_make_whole_module;
#[allow(unused_imports)]
pub use evaluate_despiegeleer_cb_soft_call_make_whole_module::*;

#[path = "convertible_bond/evaluate_tsiveriotis_fernandes_split_discount_convertible_module.rs"]
mod evaluate_tsiveriotis_fernandes_split_discount_convertible_module;
#[allow(unused_imports)]
pub use evaluate_tsiveriotis_fernandes_split_discount_convertible_module::*;

#[path = "convertible_bond/evaluate_brennan_schwartz_callable_puttable_convertible_game_module.rs"]
mod evaluate_brennan_schwartz_callable_puttable_convertible_game_module;
#[allow(unused_imports)]
pub use evaluate_brennan_schwartz_callable_puttable_convertible_game_module::*;

/// Specification for the Tsiveriotis–Fernandes (1998) convertible bond Cash-Only vs. Equity credit split engine.
///
/// Reference: Tsiveriotis & Fernandes (1998, *Journal of Fixed Income* 8(2), "Valuing Convertible Bonds
/// with Credit Risk"), Ayache, Forsyth & Vetzal (2003), Tuckman & Serrat (2022).
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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
    let u_mult = (sig * dt.sqrt()).exp();
    let d_mult = T::one() / u_mult;
    let growth = ((spec.risk_free_rate_r - spec.dividend_yield_q) * dt).exp();
    let p_up = (growth - d_mult) / (u_mult - d_mult);
    let p_dn = T::one() - p_up;

    let df_rf = (-spec.risk_free_rate_r * dt).exp();
    let df_risky = (-(spec.risk_free_rate_r + spec.credit_spread_sc) * dt).exp();
    let step_coupon = spec.par_value * spec.coupon_rate_c * dt;
    let final_redemption = spec.par_value;
    let temp = spec.par_value * T::from_f64(0.06);

    let mut v_nodes = [T::zero(); STEPS + 1];
    let mut u_nodes = [T::zero(); STEPS + 1];

    // Terminal payoff at step N
    for j in 0..=STEPS {
        let up_pow = (2 * j as isize - STEPS as isize) as f64;
        let s_nj = spec.spot_price_s0 * (sig * dt.sqrt() * T::from_f64(up_pow)).exp();
        let cv_nj = spec.conversion_ratio_gamma * s_nj;
        let pi_conv = T::one() / (T::one() + (-(cv_nj - final_redemption) / temp).exp());
        v_nodes[j] = pi_conv * cv_nj + (T::one() - pi_conv) * final_redemption;
        u_nodes[j] = (T::one() - pi_conv) * final_redemption;
    }

    // Backward induction across steps n = STEPS-1 ..= 0
    for n in (0..STEPS).rev() {
        for j in 0..=n {
            let up_pow = (2 * j as isize - n as isize) as f64;
            let s_nj = spec.spot_price_s0 * (sig * dt.sqrt() * T::from_f64(up_pow)).exp();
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

#[cfg(test)]
mod tsiveriotis_fernandes_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tsiveriotis_fernandes_convertible_invariants_and_ad_parity() {
        let base = TsiveriotisFernandesConvertibleSpec {
            spot_price_s0: 98.0_f64,
            conversion_ratio_gamma: 1.0,
            par_value: 100.0,
            coupon_rate_c: 0.035,
            risk_free_rate_r: 0.04,
            credit_spread_sc: 0.025,
            dividend_yield_q: 0.015,
            equity_volatility_sigma: 0.28,
            call_price_k: 112.0,
            maturity_years_t: 2.0,
        };
        let r0 = evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(&base);
        assert!(r0.convertible_bond_value > 95.0);
        assert!(
            r0.cash_only_cocb_component > 0.0
                && r0.cash_only_cocb_component < r0.convertible_bond_value
        );
        assert!(r0.equity_conversion_component > 0.0);
        assert!(
            r0.effective_blended_credit_spread > 0.0
                && r0.effective_blended_credit_spread < base.credit_spread_sc
        );

        let inputs = [
            base.spot_price_s0,
            base.conversion_ratio_gamma,
            base.par_value,
            base.coupon_rate_c,
            base.risk_free_rate_r,
            base.credit_spread_sc,
            base.dividend_yield_q,
            base.equity_volatility_sigma,
            base.call_price_k,
            base.maturity_years_t,
        ];
        let mut dual_in = [Dual::<10>::from_f64(0.0); 10];
        for i in 0..10 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = TsiveriotisFernandesConvertibleSpec {
            spot_price_s0: dual_in[0],
            conversion_ratio_gamma: dual_in[1],
            par_value: dual_in[2],
            coupon_rate_c: dual_in[3],
            risk_free_rate_r: dual_in[4],
            credit_spread_sc: dual_in[5],
            dividend_yield_q: dual_in[6],
            equity_volatility_sigma: dual_in[7],
            call_price_k: dual_in[8],
            maturity_years_t: dual_in[9],
        };
        let r_ad = evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(&spec_ad);
        let eps = 1e-6;
        for i in 0..10 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 10]| TsiveriotisFernandesConvertibleSpec {
                spot_price_s0: v[0],
                conversion_ratio_gamma: v[1],
                par_value: v[2],
                coupon_rate_c: v[3],
                risk_free_rate_r: v[4],
                credit_spread_sc: v[5],
                dividend_yield_q: v[6],
                equity_volatility_sigma: v[7],
                call_price_k: v[8],
                maturity_years_t: v[9],
            };
            let rp = evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(&mk(p));
            let rm = evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(&mk(m));
            let fd = (rp.convertible_bond_value - rm.convertible_bond_value) / (2.0 * eps);
            assert!(
                r_ad.convertible_bond_value.d[i].abs() > 1e-7,
                "zero derivative at {i}"
            );
            assert!((r_ad.convertible_bond_value.d[i] - fd).abs() < 1e-4);
        }
    }
}

// ============================================================================
// Ingersoll (1977) & Spiegeleer-Schoutens (2011) Contingent-Call Convertible Bond
// ============================================================================

#[path = "convertible_bond/ingersoll_contingent_call_convertible_bond_mod.rs"]
pub mod ingersoll_contingent_call_convertible_bond_mod;
#[allow(unused_imports)]
pub use ingersoll_contingent_call_convertible_bond_mod::*;
#[path = "convertible_bond/andersen_buffum_convertible_bond_mod.rs"]
mod andersen_buffum_convertible_bond_mod;
#[allow(unused_imports)]
pub use andersen_buffum_convertible_bond_mod::*;

#[path = "convertible_bond/pennacchi_sundaresan_coco_at1_mod.rs"]
mod pennacchi_sundaresan_coco_at1_mod;
#[allow(unused_imports)]
pub use pennacchi_sundaresan_coco_at1_mod::*;
pub use pennacchi_sundaresan_coco_at1_mod::{
    PennacchiSundaresanCocoAt1TriggerAnalytics, PennacchiSundaresanCocoAt1TriggerSpec,
    evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation,
};

/// Input specification for the Dick-Nielsen, Feldhütter & Lando (2012, *Journal
/// of Financial Economics* 103(3), 471–492, "Corporate Bond Liquidity Before
/// and After the Onset of the Subprime Crisis") Composite TRACE Corporate Bond
/// Illiquidity Index $\lambda_{\text{DFL}}$ and Regime Spread Multiplier.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod dick_nielsen_feldhutter_lando_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dick_nielsen_feldhutter_lando_invariants_and_ad_parity() {
        let base = DickNielsenFeldhutterLandoBondIlliquiditySpec {
            amihud_price_impact_bp_per_mn: 6.2_f64,
            imputed_roundtrip_cost_bps: 31.0_f64,
            amihud_volatility_bp_per_mn: 4.8_f64,
            irc_volatility_bps: 18.5_f64,
            turnover_rate_zeta: 0.18_f64,
            credit_rating_speculative_multiplier_m: 1.45_f64,
            crisis_regime_slope_beta_dfl: 42.0_f64,
        };
        let r0 = evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(&base);
        assert!(r0.composite_dfl_illiquidity_index > 1.0);
        assert!(
            (r0.composite_dfl_illiquidity_index
                - (r0.level_transaction_cost_component + r0.liquidity_uncertainty_component))
                .abs()
                < 1e-12
        );
        assert!(r0.liquidity_yield_spread_component_bps > 50.0);

        let x0 = [
            base.amihud_price_impact_bp_per_mn,
            base.imputed_roundtrip_cost_bps,
            base.amihud_volatility_bp_per_mn,
            base.irc_volatility_bps,
            base.turnover_rate_zeta,
            base.credit_rating_speculative_multiplier_m,
            base.crisis_regime_slope_beta_dfl,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
            &DickNielsenFeldhutterLandoBondIlliquiditySpec {
                amihud_price_impact_bp_per_mn: xd[0],
                imputed_roundtrip_cost_bps: xd[1],
                amihud_volatility_bp_per_mn: xd[2],
                irc_volatility_bps: xd[3],
                turnover_rate_zeta: xd[4],
                credit_rating_speculative_multiplier_m: xd[5],
                crisis_regime_slope_beta_dfl: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
                &DickNielsenFeldhutterLandoBondIlliquiditySpec {
                    amihud_price_impact_bp_per_mn: xp[0],
                    imputed_roundtrip_cost_bps: xp[1],
                    amihud_volatility_bp_per_mn: xp[2],
                    irc_volatility_bps: xp[3],
                    turnover_rate_zeta: xp[4],
                    credit_rating_speculative_multiplier_m: xp[5],
                    crisis_regime_slope_beta_dfl: xp[6],
                },
            );
            let rm = evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
                &DickNielsenFeldhutterLandoBondIlliquiditySpec {
                    amihud_price_impact_bp_per_mn: xm[0],
                    imputed_roundtrip_cost_bps: xm[1],
                    amihud_volatility_bp_per_mn: xm[2],
                    irc_volatility_bps: xm[3],
                    turnover_rate_zeta: xm[4],
                    credit_rating_speculative_multiplier_m: xm[5],
                    crisis_regime_slope_beta_dfl: xm[6],
                },
            );
            let fd = (rp.liquidity_yield_spread_component_bps
                - rm.liquidity_yield_spread_component_bps)
                / (2.0 * h);
            assert!(rad.liquidity_yield_spread_component_bps.d[i].abs() > 1e-9);
            assert!((rad.liquidity_yield_spread_component_bps.d[i] - fd).abs() < 1e-5);
        }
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
    let mut vals = [T::zero(); 4];
    for (idx, &m) in scales.iter().enumerate() {
        let st = s0 * T::from_f64(m);
        let parity = gamma * st;
        let moneyness = (parity - f) / (T::from_f64(15.0) + T::from_f64(0.1) * f);
        let weight_conv = T::from_f64(0.5) * (T::one() + moneyness.tanh());
        let call_damp =
            T::from_f64(0.5) * (T::one() - ((parity - k_call) / T::from_f64(20.0)).tanh());
        let cont_val = f * (T::one() - T::from_f64(0.08) * p_bad)
            + weight_conv * (parity - f + T::from_f64(8.0));
        vals[idx] = call_damp * cont_val + (T::one() - call_damp) * parity;
    }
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

#[cfg(test)]
mod stein_backdoor_equity_convertible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stein_backdoor_equity_convertible_invariants_and_ad_parity() {
        let cfg = SteinBackdoorEquityConvertibleConfig::default();
        let rep = evaluate_stein_backdoor_equity_convertible_call_policy(&cfg);
        assert!(rep.optimal_call_price > cfg.face_value);
        assert!(rep.straight_debt_expected_distress_cost > rep.convertible_residual_distress_cost);
        assert!(rep.net_backdoor_equity_advantage > 0.0);
        assert!(rep.state_convertible_values[3] > rep.state_convertible_values[0]);

        let inputs = [
            cfg.face_value,
            cfg.conversion_ratio,
            cfg.initial_stock_price,
            cfg.seo_adverse_selection_discount,
            cfg.financial_distress_cost,
            cfg.downgrade_state_probability,
        ];
        let dual_cfg = SteinBackdoorEquityConvertibleConfig {
            face_value: Dual::<6>::variable(inputs[0], 0),
            conversion_ratio: Dual::<6>::variable(inputs[1], 1),
            initial_stock_price: Dual::<6>::variable(inputs[2], 2),
            seo_adverse_selection_discount: Dual::<6>::variable(inputs[3], 3),
            financial_distress_cost: Dual::<6>::variable(inputs[4], 4),
            downgrade_state_probability: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_stein_backdoor_equity_convertible_call_policy(&dual_cfg);
        let ad_obj = ad_rep.callable_convertible_fair_value
            + ad_rep.net_backdoor_equity_advantage
            + ad_rep.optimal_call_price;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_stein_backdoor_equity_convertible_call_policy(
                &SteinBackdoorEquityConvertibleConfig {
                    face_value: p[0],
                    conversion_ratio: p[1],
                    initial_stock_price: p[2],
                    seo_adverse_selection_discount: p[3],
                    financial_distress_cost: p[4],
                    downgrade_state_probability: p[5],
                },
            );
            let rm = evaluate_stein_backdoor_equity_convertible_call_policy(
                &SteinBackdoorEquityConvertibleConfig {
                    face_value: m[0],
                    conversion_ratio: m[1],
                    initial_stock_price: m[2],
                    seo_adverse_selection_discount: m[3],
                    financial_distress_cost: m[4],
                    downgrade_state_probability: m[5],
                },
            );
            let fp = rp.callable_convertible_fair_value
                + rp.net_backdoor_equity_advantage
                + rp.optimal_call_price;
            let fm = rm.callable_convertible_fair_value
                + rm.net_backdoor_equity_advantage
                + rm.optimal_call_price;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let price_for_parity = |par_lvl: T| -> (T, T, T) {
        let eff_strike = straight_bond_floor_pct;
        let vol_sqrt_t = sig * tau.sqrt();
        let d1 = ((par_lvl / eff_strike).ln()
            + (r + T::from_f64(0.35) * s_c + T::from_f64(0.5) * sig * sig) * tau)
            / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        let conv_opt = (par_lvl * norm_cdf(d1) - eff_strike * (-r * tau).exp() * norm_cdf(d2))
            .max_val(T::from_f64(0.5));
        let dist_to_call = (call_trig - par_lvl) / T::from_f64(100.0);
        let smooth_pos_dist = T::from_f64(0.5)
            * (dist_to_call + (dist_to_call * dist_to_call + T::from_f64(0.01)).sqrt());
        let call_drag = T::from_f64(0.26)
            * conv_opt
            * (-T::from_f64(1.65) * smooth_pos_dist).exp()
            * (T::one() + T::from_f64(0.40) * vol_sqrt_t);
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
    let mut parity_sensitivity_profile = [T::zero(); 4];
    for (idx, &p_lvl) in par_grid.iter().enumerate() {
        let (_, _, theo_p) = price_for_parity(T::from_f64(p_lvl));
        parity_sensitivity_profile[idx] = theo_p;
    }

    AmmannKindWildeConvertibleReport {
        straight_bond_floor_pct,
        embedded_conversion_option_pct,
        issuer_call_option_drag_pct,
        theoretical_convertible_price_pct,
        market_underpricing_pct,
        parity_sensitivity_profile,
    }
}

#[cfg(test)]
mod ammann_kind_wilde_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ammann_kind_wilde_invariants_and_ad_parity() {
        let cfg = AmmannKindWildeConvertibleConfig {
            conversion_parity_pct: 96.0,
            risk_free_rate: 0.035,
            credit_spread: 0.022,
            equity_volatility: 0.30,
            call_trigger_pct: 130.0,
            observed_market_price_pct: 102.5,
        };
        let rep = evaluate_ammann_kind_wilde_convertible_decomposition(&cfg);
        assert!(rep.straight_bond_floor_pct > 80.0 && rep.straight_bond_floor_pct < 100.0);
        assert!(rep.embedded_conversion_option_pct > rep.issuer_call_option_drag_pct);
        assert!(rep.theoretical_convertible_price_pct > rep.straight_bond_floor_pct);
        assert!(rep.market_underpricing_pct > 0.02);
        assert!(rep.parity_sensitivity_profile[3] > rep.parity_sensitivity_profile[2]);
        assert!(rep.parity_sensitivity_profile[2] > rep.parity_sensitivity_profile[1]);
        assert!(rep.parity_sensitivity_profile[1] > rep.parity_sensitivity_profile[0]);

        let base = [
            cfg.conversion_parity_pct,
            cfg.risk_free_rate,
            cfg.credit_spread,
            cfg.equity_volatility,
            cfg.call_trigger_pct,
            cfg.observed_market_price_pct,
        ];
        let mut dual_in = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            let mut d = [0.0; 6];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_ammann_kind_wilde_convertible_decomposition(
            &AmmannKindWildeConvertibleConfig {
                conversion_parity_pct: dual_in[0],
                risk_free_rate: dual_in[1],
                credit_spread: dual_in[2],
                equity_volatility: dual_in[3],
                call_trigger_pct: dual_in[4],
                observed_market_price_pct: dual_in[5],
            },
        );
        let ad_obj = d_rep.straight_bond_floor_pct * Dual::from_f64(0.05)
            + d_rep.embedded_conversion_option_pct * Dual::from_f64(0.10)
            + d_rep.issuer_call_option_drag_pct * Dual::from_f64(0.15)
            + d_rep.theoretical_convertible_price_pct * Dual::from_f64(0.08)
            + d_rep.market_underpricing_pct * Dual::from_f64(5.0);

        let h = 1e-6;
        for j in 0..6 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_ammann_kind_wilde_convertible_decomposition(
                &AmmannKindWildeConvertibleConfig {
                    conversion_parity_pct: p[0],
                    risk_free_rate: p[1],
                    credit_spread: p[2],
                    equity_volatility: p[3],
                    call_trigger_pct: p[4],
                    observed_market_price_pct: p[5],
                },
            );
            let rm = evaluate_ammann_kind_wilde_convertible_decomposition(
                &AmmannKindWildeConvertibleConfig {
                    conversion_parity_pct: m[0],
                    risk_free_rate: m[1],
                    credit_spread: m[2],
                    equity_volatility: m[3],
                    call_trigger_pct: m[4],
                    observed_market_price_pct: m[5],
                },
            );
            let fp = rp.straight_bond_floor_pct * 0.05
                + rp.embedded_conversion_option_pct * 0.10
                + rp.issuer_call_option_drag_pct * 0.15
                + rp.theoretical_convertible_price_pct * 0.08
                + rp.market_underpricing_pct * 5.0;
            let fm = rm.straight_bond_floor_pct * 0.05
                + rm.embedded_conversion_option_pct * 0.10
                + rm.issuer_call_option_drag_pct * 0.15
                + rm.theoretical_convertible_price_pct * 0.08
                + rm.market_underpricing_pct * 5.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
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
#[inline]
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

#[cfg(test)]
mod korkeamaki_moore_convertible_call_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn korkeamaki_moore_convertible_call_invariants_and_ad() {
        let base = [96.0_f64, 115.0, 1.5, 0.45, 0.28];
        let cfg = KorkeamakiMooreConvertibleCallDesignConfig {
            conversion_parity_value: base[0],
            call_trigger_price: base[1],
            hard_call_protection_years: base[2],
            capital_investment_arrival_rate: base[3],
            equity_volatility: base[4],
        };
        let r0 = evaluate_korkeamaki_moore_convertible_call_investment_timing(&cfg);
        assert!(r0.forced_conversion_probability > 0.0 && r0.forced_conversion_probability < 1.0);
        assert!(r0.embedded_issuer_call_value > 0.0);
        assert!(r0.net_convertible_bond_value > 90.0);

        let longer_prot = evaluate_korkeamaki_moore_convertible_call_investment_timing(
            &KorkeamakiMooreConvertibleCallDesignConfig {
                hard_call_protection_years: 3.5,
                ..cfg
            },
        );
        assert!(longer_prot.embedded_issuer_call_value < r0.embedded_issuer_call_value);
        assert!(longer_prot.net_convertible_bond_value > r0.net_convertible_bond_value);

        let dual_cfg = KorkeamakiMooreConvertibleCallDesignConfig {
            conversion_parity_value: Dual::<5>::variable(base[0], 0),
            call_trigger_price: Dual::<5>::variable(base[1], 1),
            hard_call_protection_years: Dual::<5>::variable(base[2], 2),
            capital_investment_arrival_rate: Dual::<5>::variable(base[3], 3),
            equity_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_korkeamaki_moore_convertible_call_investment_timing(&dual_cfg);
        let y = rd.forced_conversion_probability
            + rd.embedded_issuer_call_value * Dual::<5>::from_f64(0.2)
            + rd.investment_flexibility_gain * Dual::<5>::from_f64(0.1)
            + rd.net_convertible_bond_value * Dual::<5>::from_f64(0.05);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_korkeamaki_moore_convertible_call_investment_timing(
                &KorkeamakiMooreConvertibleCallDesignConfig {
                    conversion_parity_value: bp[0],
                    call_trigger_price: bp[1],
                    hard_call_protection_years: bp[2],
                    capital_investment_arrival_rate: bp[3],
                    equity_volatility: bp[4],
                },
            );
            let rm = evaluate_korkeamaki_moore_convertible_call_investment_timing(
                &KorkeamakiMooreConvertibleCallDesignConfig {
                    conversion_parity_value: bm[0],
                    call_trigger_price: bm[1],
                    hard_call_protection_years: bm[2],
                    capital_investment_arrival_rate: bm[3],
                    equity_volatility: bm[4],
                },
            );
            let fp = rp.forced_conversion_probability
                + rp.embedded_issuer_call_value * 0.2
                + rp.investment_flexibility_gain * 0.1
                + rp.net_convertible_bond_value * 0.05;
            let fm = rm.forced_conversion_probability
                + rm.embedded_issuer_call_value * 0.2
                + rm.investment_flexibility_gain * 0.1
                + rm.net_convertible_bond_value * 0.05;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod brennan_kraus_signaling_convertible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brennan_kraus_signaling_convertible_invariants_and_ad() {
        let base = [0.32_f64, 0.24, 82.0, 0.26, 0.86];
        let mk = |v: [f64; 5]| BrennanKrausSignalingConvertibleSpec {
            true_firm_asset_volatility: v[0],
            market_prior_volatility: v[1],
            straight_debt_face_value: v[2],
            conversion_dilution_fraction: v[3],
            risk_free_discount_factor: v[4],
        };
        let r0 = evaluate_brennan_kraus_volatility_signaling_convertible(&mk(base));
        assert!(r0.risky_straight_debt_value > 0.0);
        assert!(r0.conversion_warrant_value > 0.0);
        assert!(r0.separating_convertible_bond_price > r0.risky_straight_debt_value);

        // Higher conversion dilution fraction increases conversion warrant value and CB price
        let mut hi_a = base;
        hi_a[3] += 0.08;
        let r_hi = evaluate_brennan_kraus_volatility_signaling_convertible(&mk(hi_a));
        assert!(r_hi.conversion_warrant_value > r0.conversion_warrant_value);
        assert!(r_hi.separating_convertible_bond_price > r0.separating_convertible_bond_price);

        let d_cfg = BrennanKrausSignalingConvertibleSpec {
            true_firm_asset_volatility: Dual::<5>::variable(base[0], 0),
            market_prior_volatility: Dual::<5>::variable(base[1], 1),
            straight_debt_face_value: Dual::<5>::variable(base[2], 2),
            conversion_dilution_fraction: Dual::<5>::variable(base[3], 3),
            risk_free_discount_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_brennan_kraus_volatility_signaling_convertible(&d_cfg)
            .separating_convertible_bond_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_brennan_kraus_volatility_signaling_convertible(&mk(vp))
                .separating_convertible_bond_price;
            let fm = evaluate_brennan_kraus_volatility_signaling_convertible(&mk(vm))
                .separating_convertible_bond_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod constantinides_warrant_convertible_dilution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_warrant_convertible_dilution_invariants_and_ad() {
        let base = [112.0_f64, 95.0, 0.24, 0.035, 0.80];
        let mk = |v: [f64; 5]| ConstantinidesConvertibleDilutionSpec {
            pre_conversion_firm_value_per_share: v[0],
            conversion_strike_per_share: v[1],
            equity_dilution_fraction_q: v[2],
            common_dividend_yield: v[3],
            competitive_holder_dispersion: v[4],
        };
        let r0 = evaluate_constantinides_warrant_convertible_dilution(&mk(base));
        assert!(r0.block_conversion_diluted_value > 0.0);
        assert!(r0.sequential_competitive_exercise_gain > 0.0);
        assert!(r0.equilibrium_conversion_option_value > r0.block_conversion_diluted_value);
        assert!(r0.post_conversion_diluted_share_price < base[0]);

        // Higher competitive holder dispersion increases sequential exercise gain and equilibrium option value
        let mut hi_c = base;
        hi_c[4] += 0.15;
        let r_hi = evaluate_constantinides_warrant_convertible_dilution(&mk(hi_c));
        assert!(r_hi.equilibrium_conversion_option_value > r0.equilibrium_conversion_option_value);

        let d_cfg = ConstantinidesConvertibleDilutionSpec {
            pre_conversion_firm_value_per_share: Dual::<5>::variable(base[0], 0),
            conversion_strike_per_share: Dual::<5>::variable(base[1], 1),
            equity_dilution_fraction_q: Dual::<5>::variable(base[2], 2),
            common_dividend_yield: Dual::<5>::variable(base[3], 3),
            competitive_holder_dispersion: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_constantinides_warrant_convertible_dilution(&d_cfg)
            .equilibrium_conversion_option_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_constantinides_warrant_convertible_dilution(&mk(vp))
                .equilibrium_conversion_option_value;
            let fm = evaluate_constantinides_warrant_convertible_dilution(&mk(vm))
                .equilibrium_conversion_option_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod lewis_convertible_forcing_call_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lewis_convertible_forcing_call_invariants_and_ad() {
        let mk = |v: [f64; 5]| LewisConvertibleForcingCallSpec {
            firm_value_per_par: v[0],
            contractual_call_price: v[1],
            conversion_dilution_share: v[2],
            call_notice_volatility_buffer: v[3],
            tax_shield_advantage_rate: v[4],
        };
        let base = [118.0, 104.0, 0.22, 0.085, 0.18];
        let r0 = evaluate_lewis_convertible_forcing_call_dilution(&mk(base));
        assert!(r0.optimal_forcing_call_threshold > base[1] / base[2]);
        assert!(r0.equilibrium_convertible_value > 95.0);

        let mut hi_tax = base;
        hi_tax[4] = 0.28; // higher tax shield delays call -> higher threshold & higher bond value
        let r_tax = evaluate_lewis_convertible_forcing_call_dilution(&mk(hi_tax));
        assert!(r_tax.optimal_forcing_call_threshold > r0.optimal_forcing_call_threshold);
        assert!(r_tax.equilibrium_convertible_value > r0.equilibrium_convertible_value);

        let d_spec = LewisConvertibleForcingCallSpec {
            firm_value_per_par: Dual::<5>::variable(base[0], 0),
            contractual_call_price: Dual::<5>::variable(base[1], 1),
            conversion_dilution_share: Dual::<5>::variable(base[2], 2),
            call_notice_volatility_buffer: Dual::<5>::variable(base[3], 3),
            tax_shield_advantage_rate: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_lewis_convertible_forcing_call_dilution(&d_spec);
        let y = dr.equilibrium_convertible_value
            + dr.optimal_forcing_call_threshold * Dual::from_f64(0.1)
            + dr.tax_shield_call_delay_premium;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_lewis_convertible_forcing_call_dilution(&mk(vp));
            let rm = evaluate_lewis_convertible_forcing_call_dilution(&mk(vm));
            let fp = rp.equilibrium_convertible_value
                + rp.optimal_forcing_call_threshold * 0.1
                + rp.tax_shield_call_delay_premium;
            let fm = rm.equilibrium_convertible_value
                + rm.optimal_forcing_call_threshold * 0.1
                + rm.tax_shield_call_delay_premium;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
#[inline]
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

#[cfg(test)]
mod chakraborty_yilmaz_convertible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chakraborty_yilmaz_convertible_invariants_and_ad() {
        let base = [124.0, 104.0, 0.28, 18.0, 1.5];
        let mk = |v: [f64; 5]| ChakrabortyYilmazConvertibleSpec {
            conversion_equity_value: v[0],
            contractual_call_price: v[1],
            information_asymmetry_dispersion: v[2],
            financial_distress_cost: v[3],
            call_protection_horizon_years: v[4],
        };
        let m0 = evaluate_chakraborty_yilmaz_adverse_selection_convertible(&mk(base));
        assert!(m0.optimal_call_delay_cushion_pct > 15.0);
        assert!(m0.avoided_equity_lemon_discount > 5.0);
        assert!(m0.expected_distress_cost_saving > 4.0);
        assert!(m0.equilibrium_convertible_value > base[0]);

        let dual_spec = ChakrabortyYilmazConvertibleSpec {
            conversion_equity_value: Dual::<5>::variable(base[0], 0),
            contractual_call_price: Dual::<5>::variable(base[1], 1),
            information_asymmetry_dispersion: Dual::<5>::variable(base[2], 2),
            financial_distress_cost: Dual::<5>::variable(base[3], 3),
            call_protection_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_chakraborty_yilmaz_adverse_selection_convertible(&dual_spec);
        let target = |m: &ChakrabortyYilmazConvertibleMetrics<f64>| {
            m.optimal_call_delay_cushion_pct
                + m.avoided_equity_lemon_discount
                + m.expected_distress_cost_saving
                + m.equilibrium_convertible_value
        };
        let ad_val = md.optimal_call_delay_cushion_pct
            + md.avoided_equity_lemon_discount
            + md.expected_distress_cost_saving
            + md.equilibrium_convertible_value;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_chakraborty_yilmaz_adverse_selection_convertible(
                &mk(vp),
            )) - target(&evaluate_chakraborty_yilmaz_adverse_selection_convertible(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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
    let d1_conv = ((conv_spot / par_accreted_mat).ln()
        + (spec.risk_free_rate + sig * sig * half) * t_mat)
        / sig_t;
    let d2_conv = d1_conv - sig_t;
    let disc_r = (-spec.risk_free_rate * t_mat).exp();
    let gross_conv_call =
        conv_spot * d1_conv.norm_cdf() - par_accreted_mat * disc_r * d2_conv.norm_cdf();

    // Issuer call cap reduces upside above accreted call price
    let d1_call =
        ((conv_spot / call_cap).ln() + (spec.risk_free_rate + sig * sig * half) * t_mat) / sig_t;
    let d2_call = d1_call - sig_t;
    let issuer_call_clawback = (conv_spot * d1_call.norm_cdf()
        - call_cap * disc_r * d2_call.norm_cdf())
        * S::from_f64(0.35);
    let net_conv = (gross_conv_call - issuer_call_clawback).max_val(S::from_f64(1e-4));

    // Investor put protection at T_p against downward stock/credit move
    let sig_tp = sig * t_put.sqrt();
    let d1_put =
        ((conv_spot / put_strike).ln() + (spec.risk_free_rate + sig * sig * half) * t_put) / sig_tp;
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

#[cfg(test)]
mod evaluate_mcconnell_schwartz_lyon_convertible_note_tests {
    use super::*;

    #[test]
    fn test_mcconnell_schwartz_lyon_convertible_note_ad_and_invariants() {
        let spec = McConnellSchwartzLyonSpec {
            stock_price: 42.0,
            conversion_ratio: 7.5,
            issue_price: 250.0,
            accreted_yield_rate: 0.06,
            put_horizon_years: 3.0,
            call_schedule_markup: 0.08,
            risk_free_rate: 0.045,
            credit_spread: 0.025,
            equity_volatility: 0.32,
            maturity_years: 10.0,
        };
        let m = evaluate_mcconnell_schwartz_lyon_convertible_note(&spec);
        assert!(m.straight_zero_bond_floor > 150.0);
        assert!(m.embedded_put_protection_value > 0.5);
        assert!(m.net_conversion_option_value > 10.0);
        assert!(m.lyon_fair_value > m.straight_zero_bond_floor);

        use ql_ad::Dual;
        let spec_d = McConnellSchwartzLyonSpec {
            stock_price: Dual::<5>::variable(42.0, 0),
            conversion_ratio: Dual::<5>::from_value(7.5),
            issue_price: Dual::<5>::variable(250.0, 1),
            accreted_yield_rate: Dual::<5>::variable(0.06, 2),
            put_horizon_years: Dual::<5>::from_value(3.0),
            call_schedule_markup: Dual::<5>::from_value(0.08),
            risk_free_rate: Dual::<5>::from_value(0.045),
            credit_spread: Dual::<5>::variable(0.025, 3),
            equity_volatility: Dual::<5>::variable(0.32, 4),
            maturity_years: Dual::<5>::from_value(10.0),
        };
        let md = evaluate_mcconnell_schwartz_lyon_convertible_note(&spec_d);
        assert!((md.lyon_fair_value.val - m.lyon_fair_value).abs() < 1e-12);
        assert!(md.lyon_fair_value.d.iter().all(|v| v.abs() > 1e-6));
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

#[cfg(test)]
mod evaluate_lau_kwok_credit_spread_reset_convertible_tests {
    use super::*;

    #[test]
    fn test_lau_kwok_credit_spread_reset_convertible_ad_and_invariants() {
        let spec = LauKwokResetConvertibleSpec {
            stock_price: 92.0,
            initial_conversion_price: 100.0,
            reset_floor_multiplier: 0.80,
            equity_volatility: 0.30,
            credit_spread: 0.025,
            risk_free_rate: 0.04,
            maturity_years: 4.0,
        };
        let m = evaluate_lau_kwok_credit_spread_reset_convertible(&spec);
        assert!(m.straight_bond_floor > 70.0 && m.straight_bond_floor < 100.0);
        assert!(m.reset_trigger_probability > 0.40 && m.reset_trigger_probability < 0.90);
        assert!(m.reset_feature_premium > 1.0);
        assert!(m.reset_convertible_value > m.straight_bond_floor + m.reset_feature_premium);

        use ql_ad::Dual;
        let spec_d = LauKwokResetConvertibleSpec {
            stock_price: Dual::<5>::variable(92.0, 0),
            initial_conversion_price: Dual::<5>::variable(100.0, 1),
            reset_floor_multiplier: Dual::<5>::variable(0.80, 2),
            equity_volatility: Dual::<5>::variable(0.30, 3),
            credit_spread: Dual::<5>::variable(0.025, 4),
            risk_free_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_lau_kwok_credit_spread_reset_convertible(&spec_d);
        assert!((md.reset_convertible_value.val - m.reset_convertible_value).abs() < 1e-12);
        assert!(md.reset_convertible_value.d.iter().all(|v| v.abs() > 1e-6));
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

#[cfg(test)]
mod evaluate_mayers_sequential_financing_convertible_call_tests {
    use super::*;

    #[test]
    fn test_mayers_sequential_financing_convertible_call_ad_and_invariants() {
        let spec = MayersSequentialConvertibleSpec {
            first_stage_asset_value: 112.0,
            follow_on_investment_capex: 40.0,
            conversion_threshold: 100.0,
            asset_volatility: 0.28,
            agency_overinvestment_cost: 0.08,
            new_issue_cost_rate: 0.05,
        };
        let m = evaluate_mayers_sequential_financing_convertible_call(&spec);
        assert!(m.forced_conversion_probability > 0.5 && m.forced_conversion_probability < 0.95);
        assert!(m.issue_cost_savings > 0.5);
        assert!(m.agency_cost_avoided > 0.2);
        assert!(m.sequential_financing_synergy_value > 1.0);

        use ql_ad::Dual;
        let spec_d = MayersSequentialConvertibleSpec {
            first_stage_asset_value: Dual::<5>::variable(112.0, 0),
            follow_on_investment_capex: Dual::<5>::variable(40.0, 1),
            conversion_threshold: Dual::<5>::variable(100.0, 2),
            asset_volatility: Dual::<5>::variable(0.28, 3),
            agency_overinvestment_cost: Dual::<5>::variable(0.08, 4),
            new_issue_cost_rate: Dual::<5>::from_value(0.05),
        };
        let md = evaluate_mayers_sequential_financing_convertible_call(&spec_d);
        assert!(
            (md.sequential_financing_synergy_value.val - m.sequential_financing_synergy_value)
                .abs()
                < 1e-12
        );
        assert!(
            md.sequential_financing_synergy_value
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod asquith_mullins_convertible_call_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn asquith_mullins_convertible_call_invariants_and_ad_parity() {
        let x0 = [122.0_f64, 104.0, 0.065, 0.028, 0.25, 0.26];
        let mk = |v: [f64; 6]| AsquithMullinsConvertibleCallSpec {
            conversion_value: v[0],
            effective_call_price: v[1],
            convertible_coupon_rate: v[2],
            equity_dividend_yield: v[3],
            corporate_tax_rate: v[4],
            notice_period_volatility: v[5],
        };
        let base = evaluate_asquith_mullins_convertible_call_cash_flow_advantage(&mk(x0));
        assert!(base.firm_cash_flow_advantage > 0.0);
        assert!(base.optimal_call_trigger_threshold > x0[1]);
        assert!(base.convertible_bond_equilibrium_value > x0[0]);

        let mut hi_div = x0;
        hi_div[3] = 0.055;
        let r_div = evaluate_asquith_mullins_convertible_call_cash_flow_advantage(&mk(hi_div));
        assert!(r_div.firm_cash_flow_advantage < base.firm_cash_flow_advantage);

        let dual_spec = AsquithMullinsConvertibleCallSpec {
            conversion_value: Dual::<6>::variable(x0[0], 0),
            effective_call_price: Dual::<6>::variable(x0[1], 1),
            convertible_coupon_rate: Dual::<6>::variable(x0[2], 2),
            equity_dividend_yield: Dual::<6>::variable(x0[3], 3),
            corporate_tax_rate: Dual::<6>::variable(x0[4], 4),
            notice_period_volatility: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_asquith_mullins_convertible_call_cash_flow_advantage(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_asquith_mullins_convertible_call_cash_flow_advantage(&mk(xp))
                .convertible_bond_equilibrium_value;
            let ym = evaluate_asquith_mullins_convertible_call_cash_flow_advantage(&mk(xm))
                .convertible_bond_equilibrium_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.convertible_bond_equilibrium_value.d[i].abs() > 1e-9);
            assert!((ad.convertible_bond_equilibrium_value.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod loncarski_ter_horst_veld_convertible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn loncarski_ter_horst_veld_convertible_invariants_and_ad_parity() {
        let x0 = [1.04_f64, 0.32, 0.024, 0.0085, 3.5];
        let mk = |v: [f64; 5]| LoncarskiTerHorstVeldConvertibleSpec {
            conversion_moneyness: v[0],
            equity_volatility: v[1],
            issuer_credit_spread: v[2],
            stock_borrow_fee_rate: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(&mk(x0));
        assert!(base.convertible_equity_delta > 0.3 && base.convertible_equity_delta < 0.9);
        assert!(base.convertible_gamma_convexity > 0.0);
        assert!(base.expected_arbitrage_excess_return_bps > 0.0);

        let mut hi_vol = x0;
        hi_vol[1] = 0.45;
        let r_vol = evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(&mk(hi_vol));
        assert!(
            r_vol.expected_arbitrage_excess_return_bps > base.expected_arbitrage_excess_return_bps
        );

        let dual_spec = LoncarskiTerHorstVeldConvertibleSpec {
            conversion_moneyness: Dual::<5>::variable(x0[0], 0),
            equity_volatility: Dual::<5>::variable(x0[1], 1),
            issuer_credit_spread: Dual::<5>::variable(x0[2], 2),
            stock_borrow_fee_rate: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(&mk(xp))
                .expected_arbitrage_excess_return_bps;
            let ym = evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(&mk(xm))
                .expected_arbitrage_excess_return_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_arbitrage_excess_return_bps.d[i].abs() > 1e-9);
            assert!((ad.expected_arbitrage_excess_return_bps.d[i] - fd).abs() < 1e-3);
        }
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

#[cfg(test)]
mod choi_getmansky_tookes_convertible_liquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn choi_getmansky_tookes_convertible_liquidity_invariants_and_ad_parity() {
        let x0 = [0.08_f64, 0.72, 0.58, 0.34, 18.0];
        let mk = |v: [f64; 5]| ChoiGetmanskyTookesConvertibleLiquiditySpec {
            convertible_issue_to_equity_cap: v[0],
            arbitrageur_participation_share: v[1],
            initial_conversion_delta: v[2],
            underlying_stock_volatility: v[3],
            baseline_stock_illiquidity_bps: v[4],
        };
        let base = evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(&mk(x0));
        assert!(base.issuance_short_selling_flow_pct > 0.0);
        assert!(base.gamma_rebalancing_liquidity_improvement_pct > 0.0);
        assert!(base.post_issuance_stock_illiquidity_bps < x0[4]);

        let mut hi_phi = x0;
        hi_phi[1] = 0.88;
        let r_phi = evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(&mk(hi_phi));
        assert!(
            r_phi.post_issuance_stock_illiquidity_bps < base.post_issuance_stock_illiquidity_bps
        );

        let dual_spec = ChoiGetmanskyTookesConvertibleLiquiditySpec {
            convertible_issue_to_equity_cap: Dual::<5>::variable(x0[0], 0),
            arbitrageur_participation_share: Dual::<5>::variable(x0[1], 1),
            initial_conversion_delta: Dual::<5>::variable(x0[2], 2),
            underlying_stock_volatility: Dual::<5>::variable(x0[3], 3),
            baseline_stock_illiquidity_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(&mk(xp))
                .post_issuance_stock_illiquidity_bps;
            let ym = evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(&mk(xm))
                .post_issuance_stock_illiquidity_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.post_issuance_stock_illiquidity_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod green_risk_shifting_convertible_warrant_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn green_risk_shifting_convertible_warrant_invariants_and_ad_parity() {
        let base = [120.0_f64, 78.0, 0.28, 0.36, 0.42];
        let mk = |v: [f64; 5]| GreenRiskShiftingConvertibleSpec {
            safe_project_present_value: v[0],
            debt_face_value: v[1],
            speculative_project_variance: v[2],
            conversion_participation_ratio: v[3],
            deadweight_loss_intensity: v[4],
        };
        let r0 = evaluate_green_risk_shifting_convertible_warrant_debt(&mk(base));
        assert!(
            r0.convertible_residual_risk_shifting_incentive
                < r0.straight_debt_risk_shifting_incentive
        );
        assert!(r0.agency_cost_reduction_value > 0.0);

        let mut hi_alpha = base;
        hi_alpha[3] = 0.60;
        let r_hi = evaluate_green_risk_shifting_convertible_warrant_debt(&mk(hi_alpha));
        assert!(
            r_hi.convertible_residual_risk_shifting_incentive
                < r0.convertible_residual_risk_shifting_incentive
        );
        assert!(r_hi.agency_cost_reduction_value > r0.agency_cost_reduction_value);

        let dual_spec = GreenRiskShiftingConvertibleSpec {
            safe_project_present_value: Dual::<5>::variable(base[0], 0),
            debt_face_value: Dual::<5>::variable(base[1], 1),
            speculative_project_variance: Dual::<5>::variable(base[2], 2),
            conversion_participation_ratio: Dual::<5>::variable(base[3], 3),
            deadweight_loss_intensity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_green_risk_shifting_convertible_warrant_debt(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_green_risk_shifting_convertible_warrant_debt(&mk(vp))
                .equilibrium_convertible_bond_value;
            let fm = evaluate_green_risk_shifting_convertible_warrant_debt(&mk(vm))
                .equilibrium_convertible_bond_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_convertible_bond_value.d[i].abs() > 1e-6);
            assert!((rd.equilibrium_convertible_bond_value.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod constantinides_competitive_block_warrant_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_competitive_block_warrant_invariants_and_ad_parity() {
        let base = [52.0_f64, 48.0, 0.25, 0.035, 0.28];
        let mk = |v: [f64; 5]| ConstantinidesCompetitiveBlockWarrantSpec {
            firm_equity_value_per_share: v[0],
            conversion_strike_price: v[1],
            warrant_dilution_fraction: v[2],
            dividend_payout_rate: v[3],
            firm_asset_volatility: v[4],
        };
        let r0 = evaluate_constantinides_competitive_block_warrant_conversion(&mk(base));
        // Constantinides (1984) Theorem 2: competitive warrant value strictly exceeds block-holder value
        assert!(
            r0.competitive_equilibrium_warrant_value > r0.block_holder_monopolist_warrant_value
        );
        assert!(r0.competitive_versus_block_value_wedge > 0.0);

        let dual_spec = ConstantinidesCompetitiveBlockWarrantSpec {
            firm_equity_value_per_share: Dual::<5>::variable(base[0], 0),
            conversion_strike_price: Dual::<5>::variable(base[1], 1),
            warrant_dilution_fraction: Dual::<5>::variable(base[2], 2),
            dividend_payout_rate: Dual::<5>::variable(base[3], 3),
            firm_asset_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_constantinides_competitive_block_warrant_conversion(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_constantinides_competitive_block_warrant_conversion(&mk(vp))
                .competitive_equilibrium_warrant_value;
            let fm = evaluate_constantinides_competitive_block_warrant_conversion(&mk(vm))
                .competitive_equilibrium_warrant_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.competitive_equilibrium_warrant_value.d[i].abs() > 1e-9);
            assert!((rd.competitive_equilibrium_warrant_value.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod mikkelson_convertible_forced_conversion_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mikkelson_convertible_forced_conversion_invariants_and_ad_parity() {
        let x0 = [124.0, 104.0, 0.28, 3.2, 1.15];
        let mk = |x: [f64; 5]| MikkelsonConvertibleForcedConversionSpec {
            conversion_value_pct_par: x[0],
            call_price_pct_par: x[1],
            corporate_tax_rate: x[2],
            lost_interest_shield_pct_equity: x[3],
            adverse_signaling_intensity: x[4],
        };
        let base = evaluate_mikkelson_convertible_debt_forced_conversion_signaling(&mk(x0));
        assert!(base.announcement_abnormal_equity_return_pct < 0.0);
        assert!(base.forced_conversion_success_probability > 0.8);

        let dual_spec = MikkelsonConvertibleForcedConversionSpec {
            conversion_value_pct_par: Dual::<5>::variable(x0[0], 0),
            call_price_pct_par: Dual::<5>::variable(x0[1], 1),
            corporate_tax_rate: Dual::<5>::variable(x0[2], 2),
            lost_interest_shield_pct_equity: Dual::<5>::variable(x0[3], 3),
            adverse_signaling_intensity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mikkelson_convertible_debt_forced_conversion_signaling(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mikkelson_convertible_debt_forced_conversion_signaling(&mk(xp))
                .post_call_convertible_value_pct;
            let ym = evaluate_mikkelson_convertible_debt_forced_conversion_signaling(&mk(xm))
                .post_call_convertible_value_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.post_call_convertible_value_pct.d[i].abs() > 1e-9);
            assert!((ad.post_call_convertible_value_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}
