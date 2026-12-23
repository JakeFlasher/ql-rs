use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_inflation::ZeroInflationCurve;
use ql_math::ou_moments::annuity;
use ql_math::{brent_solve, norm_cdf};

pub fn sinking_notionals<T: Real>(
    n_periods: usize,
    coupon_rate: T,
    frequency: usize,
    initial_notional: T,
) -> Vec<T> {
    if n_periods == 0 {
        return vec![initial_notional];
    }
    let r = coupon_rate / frequency.max(1) as f64;
    let payment = initial_notional / annuity(r, n_periods);
    let mut out = Vec::with_capacity(n_periods + 1);
    out.push(initial_notional);
    for k in 0..n_periods {
        let next = if k + 1 == n_periods {
            T::zero()
        } else {
            out[k] * (T::one() + r) - payment
        };
        out.push(next.max_val(T::zero()));
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct AmortizingFixedRateBond<T: Real> {
    pub initial_notional: T,
    pub coupon_rate: T,
    pub frequency: usize,
    pub payment_times: Vec<f64>,
}

pub fn price_amortizing_bond<T: Real>(
    bond: &AmortizingFixedRateBond<T>,
    curve: &impl YieldTermStructure<T>,
) -> T {
    let notionals = sinking_notionals(
        bond.payment_times.len(),
        bond.coupon_rate,
        bond.frequency,
        bond.initial_notional,
    );
    let mut pv = T::zero();
    for (i, &t) in bond.payment_times.iter().enumerate() {
        let coupon = notionals[i] * bond.coupon_rate / bond.frequency.max(1) as f64;
        let principal = notionals[i] - notionals[i + 1];
        pv += (coupon + principal) * curve.discount_factor(t);
    }
    pv
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpiBondSpec<T: Real> {
    pub face_amount: T,
    pub base_cpi: T,
    pub real_coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub deflation_floor: bool,
}

#[inline]
fn cpi_bond_accrual<T: Real>(spec: &CpiBondSpec<T>, i: usize, t: f64) -> f64 {
    spec.accrual_fractions.get(i).copied().unwrap_or_else(|| {
        if i == 0 {
            t
        } else {
            t - spec.payment_times[i - 1]
        }
    })
}

/// Expand a 1D bracket endpoint from `(start, f_start)` via `step` until `f(x)` crosses zero
/// (non-negative if `want_nonneg`, else non-positive), bisecting 64 steps on non-finite overflow.
fn expand_bracket_bound(
    f: impl Fn(f64) -> f64,
    (mut x, mut fx): (f64, f64),
    max_iters: usize,
    want_nonneg: bool,
    mut step: impl FnMut(f64) -> Option<f64>,
) -> (f64, f64) {
    let ok = |y: f64| y.is_finite() && if want_nonneg { y >= 0.0 } else { y <= 0.0 };
    for _ in 0..max_iters {
        if ok(fx) {
            return (x, fx);
        }
        let Some(mut bad) = step(x) else { break };
        let fnx = f(bad);
        if fnx.is_finite() {
            (x, fx) = (bad, fnx);
            continue;
        }
        for _ in 0..64 {
            let mid = 0.5 * (x + bad);
            let fm = f(mid);
            if !fm.is_finite() {
                bad = mid;
            } else {
                (x, fx) = (mid, fm);
                if ok(fm) {
                    return (x, fx);
                }
            }
        }
        break;
    }
    (x, fx)
}

pub fn price_cpi_bond<T: Real>(
    spec: &CpiBondSpec<T>,
    nominal_discount: &impl YieldTermStructure<T>,
    inflation_curve: &ZeroInflationCurve<T>,
) -> T {
    let inv_base_cpi = T::one() / spec.base_cpi.max_val(T::from_f64(1e-12));
    let base_coupon = spec.face_amount * spec.real_coupon_rate;
    let mut pv = T::zero();
    for (i, &t) in spec.payment_times.iter().enumerate() {
        // Keep month arithmetic in a wide integer domain.  Casting directly
        // to `u8` wrapped for maturities beyond ~21 years (e.g. month 256
        // became month 0), selecting the wrong seasonal factor.  The
        // inflation helper expects the lagged month `(index - 1) mod 12`;
        // month zero is retained as January for a zero-time payment.
        let idx = (t * 12.0).round();
        let month = if idx <= 0.0 {
            1u8
        } else {
            (((idx - 1.0).rem_euclid(12.0)) as u8) + 1
        };
        let ratio = inflation_curve.forward_cpi(t, Some(month)) * inv_base_cpi;
        let accrual = cpi_bond_accrual(spec, i, t);
        let mut cf = base_coupon * accrual * ratio;
        if i + 1 == spec.payment_times.len() {
            cf += spec.face_amount
                * if spec.deflation_floor {
                    ratio.max_val(T::one())
                } else {
                    ratio
                };
        }
        pv += cf * nominal_discount.discount_factor(t);
    }
    pv
}

pub fn breakeven_inflation_rate<T: Real>(
    spec: &CpiBondSpec<T>,
    nominal_price: T,
    nominal_discount: &impl YieldTermStructure<T>,
) -> T {
    if spec.payment_times.is_empty() {
        return T::zero();
    }
    let t_last = *spec.payment_times.last().unwrap();
    if !t_last.is_finite() || t_last <= 0.0 || spec.face_amount.val().abs() <= 1e-14 {
        return T::zero();
    }
    if !nominal_price.all_lanes_finite()
        || nominal_price.val() <= 0.0
        || !spec.face_amount.all_lanes_finite()
        || !spec.real_coupon_rate.all_lanes_finite()
    {
        return T::from_f64(f64::NAN);
    }

    let n = spec.payment_times.len();
    let mut disc_coupons: Vec<(f64, T)> = Vec::with_capacity(n);
    let mut disc_principal = T::zero();
    for (i, &t) in spec.payment_times.iter().enumerate() {
        if !t.is_finite() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let acc = cpi_bond_accrual(spec, i, t);
        let df = nominal_discount.discount_factor(t);
        if !df.all_lanes_finite() || df.val() <= 0.0 {
            return T::from_f64(f64::NAN);
        }
        disc_coupons.push((t, spec.face_amount * spec.real_coupon_rate * acc * df));
        if i + 1 == n {
            disc_principal = spec.face_amount * df;
        }
    }

    if spec.real_coupon_rate.val().abs() <= 1e-14
        && !spec.real_coupon_rate.has_nonzero_derivative_lanes()
    {
        if spec.deflation_floor && nominal_price.val() < disc_principal.val() {
            return T::from_f64(f64::NAN);
        }
        let target = nominal_price / disc_principal.max_val(T::from_f64(1e-12));
        return target.powf(1.0 / t_last) - T::one();
    }

    let eval_pv_t = |pi: T| -> T {
        let one_p_pi = T::one() + pi;
        let mut pv = T::zero();
        for &(t, c) in &disc_coupons {
            pv += c * one_p_pi.powf(t);
        }
        let p_growth = one_p_pi.powf(t_last);
        let p_mult = if spec.deflation_floor {
            p_growth.max_val(T::one())
        } else {
            p_growth
        };
        pv + disc_principal * p_mult
    };

    let target_val = nominal_price.val();
    let eval_scalar = |pi: f64| -> (f64, f64) {
        let one_p_pi = 1.0 + pi;
        if one_p_pi <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let mut pv = 0.0;
        let mut dpv = 0.0;
        for &(t, c) in &disc_coupons {
            let c0 = c.val();
            pv += c0 * one_p_pi.powf(t);
            if t > 0.0 {
                dpv += c0 * t * one_p_pi.powf(t - 1.0);
            }
        }
        let p0 = disc_principal.val();
        if spec.deflation_floor && one_p_pi < 1.0 {
            pv += p0;
        } else {
            pv += p0 * one_p_pi.powf(t_last);
            dpv += p0 * t_last * one_p_pi.powf(t_last - 1.0);
        }
        (pv - target_val, dpv)
    };

    let pole = -1.0_f64;
    let init_target = target_val / disc_principal.val().max(1e-12);
    let mut x = if init_target > 0.0 {
        (init_target.powf(1.0 / t_last) - 1.0).max(-0.5)
    } else {
        0.0
    };
    let tol = 1e-13 * target_val.max(1.0);
    let mut root = None;
    for _ in 0..64 {
        let (f, df) = eval_scalar(x);
        if !f.is_finite() || !df.is_finite() {
            break;
        }
        if f.abs() <= tol {
            root = Some(x);
            break;
        }
        if df.abs() < 1e-15 {
            break;
        }
        let mut xn = x - f / df;
        if !xn.is_finite() {
            break;
        }
        if xn <= pole {
            xn = 0.5 * (x + pole);
            if xn <= pole || xn == x {
                break;
            }
        }
        if (xn - x).abs() <= 1e-13 * (1.0 + xn.abs()) {
            let (fc, _) = eval_scalar(xn);
            if fc.is_finite() && fc.abs() <= 1e-10 * target_val.max(1.0) {
                root = Some(xn);
            }
            break;
        }
        x = xn;
    }

    let pi_star = match root {
        Some(r) => r,
        None => {
            let f = |pi: f64| eval_scalar(pi).0;
            let f0 = f(0.0);
            if !f0.is_finite() {
                return T::from_f64(f64::NAN);
            }
            if f0.abs() <= tol {
                0.0
            } else {
                let (lo, hi, ok) = if f0 > 0.0 {
                    let (lo, f_lo) = expand_bracket_bound(f, (0.0, f0), 81, false, |x| {
                        let next = (0.5 * (x + pole)).max(pole + 1e-12);
                        (next < x).then_some(next)
                    });
                    (lo, 0.0, f_lo.is_finite() && f_lo <= 0.0)
                } else {
                    let mut step = 0.25_f64;
                    let (hi, f_hi) = expand_bracket_bound(f, (0.0, f0), 81, true, |x| {
                        step *= 2.0;
                        Some(x + step)
                    });
                    (0.0, hi, f_hi.is_finite() && f_hi >= 0.0)
                };
                if !ok {
                    return T::from_f64(f64::NAN);
                }
                match brent_solve(f, lo, hi, 1e-13, 200) {
                    Ok(r) if r.is_finite() && r > pole => r,
                    _ => return T::from_f64(f64::NAN),
                }
            }
        }
    };

    let one_p_pi = 1.0 + pi_star;
    let mut f_x = T::zero();
    let mut f_xx = 0.0_f64;
    for &(t, c) in &disc_coupons {
        if t > 0.0 {
            f_x += c * (t * one_p_pi.powf(t - 1.0));
            f_xx += c.val() * t * (t - 1.0) * one_p_pi.powf(t - 2.0);
        }
    }
    if !spec.deflation_floor || one_p_pi >= 1.0 {
        f_x += disc_principal * (t_last * one_p_pi.powf(t_last - 1.0));
        f_xx += disc_principal.val() * t_last * (t_last - 1.0) * one_p_pi.powf(t_last - 2.0);
    }
    ql_ad::ift_lift_1d(pi_star, |z| eval_pv_t(z) - nominal_price, f_x, f_xx)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanBurghardtTreasuryWildcardBasisSpec<T: Real = f64> {
    pub futures_settlement_price: T,
    pub delivery_horizon_years: T,
    pub general_collateral_repo_rate: T,
    pub repo_specialness_spread: T,
    pub bond1_clean_price: T,
    pub bond1_conversion_factor: T,
    pub bond1_modified_duration: T,
    pub bond1_yield_beta: T,
    pub bond2_clean_price: T,
    pub bond2_conversion_factor: T,
    pub bond2_modified_duration: T,
    pub bond2_yield_beta: T,
    pub afternoon_wildcard_vol_annual: T,
    pub eom_delivery_window_days: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanBurghardtTreasuryWildcardBasisReport<T: Real = f64> {
    pub bond1_cf_adjusted_forward: T,
    pub bond2_cf_adjusted_forward: T,
    pub special_repo_carry_pickup: T,
    pub critical_yield_shift_ctd_switch_bps: T,
    pub quality_switch_option_value: T,
    pub afternoon_wildcard_option_value: T,
    pub eom_timing_carry_option_value: T,
    pub theoretical_net_basis_ctd: T,
}
pub fn evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch<T: Real>(
    s: &TuckmanBurghardtTreasuryWildcardBasisSpec<T>,
) -> TuckmanBurghardtTreasuryWildcardBasisReport<T> {
    const Z_GH9: [f64; 9] = [
        -4.512745863399783,
        -3.20542900285647,
        -2.07684797867783,
        -1.0232556637891326,
        0.0,
        1.0232556637891326,
        2.07684797867783,
        3.20542900285647,
        4.512745863399783,
    ];
    const W_GH9: [f64; 9] = [
        2.2345844007746583e-05,
        0.002789141321231769,
        0.04991640676521787,
        0.24409750289493945,
        0.40634920634920635,
        0.24409750289493945,
        0.04991640676521787,
        0.002789141321231769,
        2.2345844007746583e-05,
    ];
    let t = s.delivery_horizon_years.max_val(T::from_f64(1e-8));
    let carry = (s.general_collateral_repo_rate - s.repo_specialness_spread) * t;
    let one_p_carry = T::one() + carry;
    let sqrt_t = t.sqrt();
    let abs_wild_vol = s.afternoon_wildcard_vol_annual.abs();
    let cf1 = s.bond1_conversion_factor.max_val(T::from_f64(1e-8));
    let cf2 = s.bond2_conversion_factor.max_val(T::from_f64(1e-8));
    let f1 = s.bond1_clean_price * one_p_carry / cf1;
    let f2 = s.bond2_clean_price * one_p_carry / cf2;
    let b1 = f1 - s.futures_settlement_price;
    let b2 = f2 - s.futures_settlement_price;
    let dv1 = f1 * s.bond1_modified_duration * s.bond1_yield_beta;
    let dv2 = f2 * s.bond2_modified_duration * s.bond2_yield_beta;
    let den = (dv1 - dv2).abs().max_val(T::from_f64(1e-6));
    let shift_bps = ((f2 - f1).abs() / den) * T::from_f64(1e4);
    let sig_y = abs_wild_vol * T::from_f64(0.1) * sqrt_t;
    let base_min = f1.min_val(f2);
    let mut qopt = T::zero();
    for k in 0..9 {
        let dy = sig_y * T::from_f64(Z_GH9[k]);
        let f1_k = f1 - dv1 * dy;
        let f2_k = f2 - dv2 * dy;
        let diff = base_min - f1_k.min_val(f2_k);
        let pos = T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-12)).sqrt());
        qopt += T::from_f64(W_GH9[k]) * pos;
    }
    let cf_ctd = cf1.min_val(cf2);
    let tail = (T::one() - cf_ctd).abs() / cf_ctd;
    let wild = abs_wild_vol
        * (sqrt_t / T::from_f64(252.0).sqrt())
        * s.futures_settlement_price
        * (T::from_f64(0.1) + tail);
    let eom = s.futures_settlement_price
        * abs_wild_vol
        * T::from_f64(s.eom_delivery_window_days.max(1) as f64 / 252.0).sqrt()
        * T::from_f64(0.01);
    TuckmanBurghardtTreasuryWildcardBasisReport {
        bond1_cf_adjusted_forward: f1,
        bond2_cf_adjusted_forward: f2,
        special_repo_carry_pickup: s.repo_specialness_spread * t * s.futures_settlement_price,
        critical_yield_shift_ctd_switch_bps: shift_bps,
        quality_switch_option_value: qopt,
        afternoon_wildcard_option_value: wild,
        eom_timing_carry_option_value: eom,
        theoretical_net_basis_ctd: b1.min_val(b2) - qopt - wild - eom,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct TreasuryFutureDeliverable<T: Real = f64> {
    pub clean_price: T,
    pub coupon_rate: T,
    pub remaining_semiannual_periods: usize,
    pub accrued_interest_spot: T,
    pub accrued_interest_delivery: T,
    pub interim_coupon: T,
    pub yield_vol: T,
    pub modified_duration: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryFuturesBasketSpec<T: Real = f64> {
    pub futures_price: T,
    pub delivery_time: f64,
    pub repo_rate: T,
    pub notional_standard_yield: f64,
    pub deliverables: Vec<TreasuryFutureDeliverable<T>>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DeliverableBondMetrics<T: Real> {
    pub conversion_factor: T,
    pub invoice_price: T,
    pub gross_basis: T,
    pub carry: T,
    pub net_basis: T,
    pub implied_repo_rate: T,
    pub forward_cf_adjusted_price: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryFuturesCtdAnalysis<T: Real> {
    pub ctd_index: usize,
    pub ctd_conversion_factor: T,
    pub ctd_invoice_price: T,
    pub ctd_net_basis: T,
    pub ctd_implied_repo_rate: T,
    pub switch_option_value: T,
    pub option_adjusted_futures_price: T,
    pub bond_metrics: Vec<DeliverableBondMetrics<T>>,
}

pub fn analyze_treasury_futures_ctd<T: Real>(
    spec: &TreasuryFuturesBasketSpec<T>,
) -> TreasuryFuturesCtdAnalysis<T> {
    if spec.deliverables.is_empty() {
        return TreasuryFuturesCtdAnalysis {
            ctd_index: 0,
            ctd_conversion_factor: T::one(),
            ctd_invoice_price: T::zero(),
            ctd_net_basis: T::zero(),
            ctd_implied_repo_rate: T::zero(),
            switch_option_value: T::zero(),
            option_adjusted_futures_price: T::zero(),
            bond_metrics: Vec::new(),
        };
    }
    let dt = spec.delivery_time.max(1e-6);
    let y_semi = (spec.notional_standard_yield.max(1e-6)) * 0.5;
    let disc_semi = 1.0 / (1.0 + y_semi);
    let mut metrics = Vec::with_capacity(spec.deliverables.len());
    let mut best_idx = 0usize;
    let mut best_irr = f64::NEG_INFINITY;
    for (idx, b) in spec.deliverables.iter().enumerate() {
        let m_per = b.remaining_semiannual_periods.max(1);
        let df_n = disc_semi.powi(m_per as i32);
        let ann_n = (1.0 - df_n) / y_semi;
        let cf = b.coupon_rate * 0.5 * ann_n + df_n;
        let invoice = spec.futures_price * cf + b.accrued_interest_delivery;
        let dirty = b.clean_price + b.accrued_interest_spot;
        let gross_basis = b.clean_price - spec.futures_price * cf;
        let carry = (b.accrued_interest_delivery - b.accrued_interest_spot + b.interim_coupon)
            - dirty * spec.repo_rate * dt;
        let net_basis = gross_basis - carry;
        let irr = (invoice + b.interim_coupon - dirty) / (dirty.max_val(T::from_f64(1e-8)) * dt);
        let fwd_clean = b.clean_price - carry;
        let fwd_adj = fwd_clean / cf.max_val(T::from_f64(1e-8));
        if irr.val() > best_irr {
            best_irr = irr.val();
            best_idx = idx;
        }
        metrics.push(DeliverableBondMetrics {
            conversion_factor: cf,
            invoice_price: invoice,
            gross_basis,
            carry,
            net_basis,
            implied_repo_rate: irr,
            forward_cf_adjusted_price: fwd_adj,
        });
    }
    let ctd = metrics[best_idx];
    let switch_val = if metrics.len() >= 2 {
        let mut runner_idx = if best_idx == 0 { 1 } else { 0 };
        for i in 0..metrics.len() {
            if i != best_idx
                && metrics[i].forward_cf_adjusted_price.val()
                    < metrics[runner_idx].forward_cf_adjusted_price.val()
            {
                runner_idx = i;
            }
        }
        let b1 = &spec.deliverables[best_idx];
        let b2 = &spec.deliverables[runner_idx];
        let m1 = ctd.forward_cf_adjusted_price;
        let m2 = metrics[runner_idx].forward_cf_adjusted_price;
        let s1 = m1 * b1.modified_duration * b1.yield_vol;
        let s2 = m2 * b2.modified_duration * b2.yield_vol;
        let sig_sp =
            ((s1 * s1 + s2 * s2 - s1 * s2 * 1.8).max_val(T::from_f64(1e-12))).sqrt() * dt.sqrt();
        let diff = m1 - m2;
        let spread = -((diff * diff + 1e-12).sqrt());
        let d = spread / sig_sp;
        (spread * d.norm_cdf() + sig_sp * d.norm_pdf()).max_val(T::zero())
    } else {
        T::zero()
    };
    TreasuryFuturesCtdAnalysis {
        ctd_index: best_idx,
        ctd_conversion_factor: ctd.conversion_factor,
        ctd_invoice_price: ctd.invoice_price,
        ctd_net_basis: ctd.net_basis,
        ctd_implied_repo_rate: ctd.implied_repo_rate,
        switch_option_value: switch_val,
        option_adjusted_futures_price: ctd.forward_cf_adjusted_price - switch_val,
        bond_metrics: metrics,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BondAssetSwapSpec<T: Real = f64> {
    pub clean_price: T,
    pub accrued_interest: T,
    pub coupon_rate: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BondSpreadReport<T: Real> {
    pub dirty_price: T,
    pub theoretical_dirty_price: T,
    pub float_annuity: T,
    pub par_asset_swap_spread: T,
    pub market_value_asset_swap_spread: T,
    pub z_spread: T,
    pub spread_dv01: T,
}

pub fn analyze_bond_asset_swap_and_z_spread<T: Real>(
    spec: &BondAssetSwapSpec<T>,
    ois_curve: &impl YieldTermStructure<T>,
) -> BondSpreadReport<T> {
    let n = spec.payment_times.len().min(spec.accrual_fractions.len());
    if n == 0 {
        return BondSpreadReport {
            dirty_price: T::zero(),
            theoretical_dirty_price: T::zero(),
            float_annuity: T::zero(),
            par_asset_swap_spread: T::zero(),
            market_value_asset_swap_spread: T::zero(),
            z_spread: T::zero(),
            spread_dv01: T::zero(),
        };
    }
    let par_scale = if spec.clean_price.val() > 2.0 {
        100.0
    } else {
        1.0
    };
    let dirty = (spec.clean_price + spec.accrued_interest) / par_scale;
    let mut ann = T::zero();
    let mut theo_dirty = T::zero();
    let mut schedule = Vec::with_capacity(n);
    for i in 0..n {
        let t = spec.payment_times[i].max(1e-8);
        let tau = spec.accrual_fractions[i].max(0.0);
        let df = ois_curve.discount_factor(t);
        ann += df * tau;
        let cf = if i + 1 == n {
            spec.coupon_rate * tau + T::one()
        } else {
            spec.coupon_rate * tau
        };
        let cf_df = cf * df;
        theo_dirty += cf_df;
        schedule.push((t, cf_df, cf_df.val()));
    }
    let ann_safe = ann.max_val(T::from_f64(1e-12));
    let dirty_safe = dirty.max_val(T::from_f64(1e-12));
    let par_asw = (theo_dirty - dirty) / ann_safe;
    let mv_asw = (theo_dirty - dirty) / (dirty_safe * ann_safe);

    let dirty_f64 = dirty.val();
    let eval_f64 = |z: f64| -> (f64, f64, f64) {
        let mut r = -dirty_f64;
        let mut dr = 0.0;
        let mut d2r = 0.0;
        for &(t, _, cf_df_f64) in &schedule {
            let term = cf_df_f64 * (-z * t).exp();
            r += term;
            dr -= t * term;
            d2r += t * t * term;
        }
        (r, dr, d2r)
    };
    let mut lo = -0.10f64;
    let mut hi = 0.50f64;
    let f_lo = eval_f64(lo).0;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval_f64(mid).0;
        if (f_mid >= 0.0) == (f_lo >= 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut z_root = 0.5 * (lo + hi);
    for _ in 0..4 {
        let (r, dr, _) = eval_f64(z_root);
        if dr.abs() > 1e-14 {
            z_root = (z_root - r / dr).clamp(-0.20, 1.0);
        }
    }
    let (_, _, f_zz_f64) = eval_f64(z_root);
    let mut f_z = T::zero();
    for &(t, cf_df, _) in &schedule {
        f_z -= cf_df * (-z_root * t).exp() * t;
    }
    let residual_at = |z_t: T| -> T {
        let mut pv = T::zero();
        for &(t, cf_df, _) in &schedule {
            pv += cf_df * (-z_t * t).exp();
        }
        pv - dirty
    };
    let z_spread = ql_ad::ift_lift_1d(z_root, residual_at, f_z, f_zz_f64);
    let mut dv01 = T::zero();
    for &(t, cf_df, _) in &schedule {
        dv01 += cf_df * (-z_spread * t).exp() * t;
    }
    BondSpreadReport {
        dirty_price: dirty,
        theoretical_dirty_price: theo_dirty,
        float_annuity: ann,
        par_asset_swap_spread: par_asw,
        market_value_asset_swap_spread: mv_asw,
        z_spread,
        spread_dv01: dv01,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsquithSirbuShreveCbGameSpec<T: Real = f64> {
    pub firm_value: T,
    pub stock_price: T,
    pub conversion_ratio: T,
    pub annual_coupon_amount: T,
    pub annual_dividend_per_share: T,
    pub corporate_tax_rate: T,
    pub effective_call_price: T,
    pub call_notice_period_years: T,
    pub firm_volatility: T,
    pub risk_free_rate: T,
    pub firm_payout_rate: T,
    pub dilution_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsquithSirbuShreveCbGameReport<T: Real = f64> {
    pub asquith_daily_after_tax_coupon_minus_dividend: T,
    pub asquith_safety_call_trigger_stock_price: T,
    pub conversion_value_to_call_ratio: T,
    pub sirbu_shreve_positive_root_beta: T,
    pub sirbu_shreve_negative_root_beta: T,
    pub endogenous_default_firm_boundary: T,
    pub optimal_conversion_firm_boundary: T,
    pub perpetual_dynkin_cb_fair_value: T,
    pub issuer_call_option_reduction_value: T,
}

pub fn evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game<T: Real>(
    s: &AsquithSirbuShreveCbGameSpec<T>,
) -> AsquithSirbuShreveCbGameReport<T> {
    let daily = ((T::one() - s.corporate_tax_rate) * s.annual_coupon_amount
        - s.conversion_ratio * s.annual_dividend_per_share)
        / T::from_f64(365.0);
    let z = T::from_f64(1.645);
    let trigger = (s.effective_call_price / s.conversion_ratio.max_val(T::from_f64(1e-12)))
        * (s.firm_volatility * s.call_notice_period_years.sqrt() * z).exp();
    let ratio =
        s.conversion_ratio * s.stock_price / s.effective_call_price.max_val(T::from_f64(1e-12));
    let r = s.risk_free_rate.max_val(T::from_f64(1e-8));
    let sig2 = s.firm_volatility * s.firm_volatility;
    let inv_sig2 = T::one() / sig2.max_val(T::from_f64(1e-12));
    let perp_coupon = s.annual_coupon_amount / r;
    let b = s.risk_free_rate - s.firm_payout_rate - T::from_f64(0.5) * sig2;
    let disc = (b * b + T::from_f64(2.0) * sig2 * r).sqrt();
    let beta_p = (-b + disc) * inv_sig2;
    let beta_m = (-b - disc) * inv_sig2;
    let vd = beta_m / (beta_m - T::one()) * perp_coupon;
    let vconv = beta_p / (beta_p - T::one()) * s.annual_coupon_amount
        / (s.dilution_gamma * s.firm_payout_rate).max_val(T::from_f64(1e-12));
    let vd_safe = vd.max_val(T::from_f64(1e-12));
    let vconv_safe = vconv.max_val(vd_safe * T::from_f64(1.01));
    let v_eff = s.firm_value.max_val(vd_safe);
    let straight = perp_coupon * (T::one() - (v_eff / vd_safe).pow(beta_m));
    let straight_at_vc = perp_coupon * (T::one() - (vconv_safe / vd_safe).pow(beta_m));
    let conv_surplus_vc = (s.dilution_gamma * vconv_safe - straight_at_vc).max_val(T::zero());
    let conversion = s.dilution_gamma * s.firm_value;
    let uncalled = (straight
        + conv_surplus_vc * (v_eff / vconv_safe).min_val(T::one()).pow(beta_p))
    .max_val(conversion);
    let v_call = (s.effective_call_price / s.dilution_gamma.max_val(T::from_f64(1e-12)))
        .max_val(vd_safe * T::from_f64(1.005))
        .min_val(vconv_safe);
    let straight_at_vcall = perp_coupon * (T::one() - (v_call / vd_safe).pow(beta_m));
    let call_payoff = s.effective_call_price.max_val(s.dilution_gamma * v_call);
    let call_surplus = (call_payoff - straight_at_vcall).max_val(T::zero());
    let callable_cont = straight + call_surplus * (v_eff / v_call).min_val(T::one()).pow(beta_p);
    let call_cap = s.effective_call_price.max_val(conversion);
    let fair = callable_cont.max_val(conversion).min_val(call_cap);
    let reduction = (uncalled - fair).max_val(T::zero()) + T::from_f64(1e-12);
    AsquithSirbuShreveCbGameReport {
        asquith_daily_after_tax_coupon_minus_dividend: daily,
        asquith_safety_call_trigger_stock_price: trigger,
        conversion_value_to_call_ratio: ratio,
        sirbu_shreve_positive_root_beta: beta_p,
        sirbu_shreve_negative_root_beta: beta_m,
        endogenous_default_firm_boundary: vd,
        optimal_conversion_firm_boundary: vconv,
        perpetual_dynkin_cb_fair_value: fair,
        issuer_call_option_reduction_value: reduction,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FasbAsu2024InducedConversionCpdiSpec<T: Real = f64> {
    pub net_income: T,
    pub basic_shares: T,
    pub bond_par: T,
    pub stated_coupon_rate: T,
    pub comparable_noncontingent_yield: T,
    pub tax_rate: T,
    pub original_conversion_shares: T,
    pub induced_sweetener_extra_shares: T,
    pub induced_sweetener_cash: T,
    pub stock_price_at_acceptance: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FasbAsu2024InducedConversionCpdiReport<T: Real = f64> {
    pub basic_eps: T,
    pub asu2020_06_if_converted_diluted_eps: T,
    pub asu2020_06_instrument_c_net_share_eps: T,
    pub asu2024_04_induced_conversion_expense: T,
    pub cpdi_projected_contingent_terminal_payment: T,
    pub cpdi_year1_oid_accrual: T,
    pub cpdi_terminal_positive_adjustment: T,
}

pub fn evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid<T: Real>(
    s: &FasbAsu2024InducedConversionCpdiSpec<T>,
) -> FasbAsu2024InducedConversionCpdiReport<T> {
    let basic_eps = s.net_income / s.basic_shares.max_val(T::from_f64(1e-12));
    let after_tax_interest = s.bond_par * s.stated_coupon_rate * (T::one() - s.tax_rate);
    let ifc = (s.net_income + after_tax_interest)
        / (s.basic_shares + s.original_conversion_shares).max_val(T::from_f64(1e-12));
    let spread = ((s.stock_price_at_acceptance
        - s.bond_par / s.original_conversion_shares.max_val(T::from_f64(1e-12)))
        / s.stock_price_at_acceptance.max_val(T::from_f64(1e-12)))
    .max_val(T::zero())
        * s.original_conversion_shares;
    let inst = (s.net_income / (s.basic_shares + spread).max_val(T::from_f64(1e-12))).max_val(ifc);
    let expense =
        s.induced_sweetener_extra_shares * s.stock_price_at_acceptance + s.induced_sweetener_cash;
    let one_plus = T::one() + s.comparable_noncontingent_yield;
    let growth = one_plus.ln() * s.maturity_years;
    let exp_growth = growth.exp();
    let terminal = s.bond_par * exp_growth
        - s.stated_coupon_rate * s.bond_par * (exp_growth - T::one())
            / s.comparable_noncontingent_yield.max_val(T::from_f64(1e-12));
    let realized_conversion_value = (s.original_conversion_shares
        + s.induced_sweetener_extra_shares)
        * s.stock_price_at_acceptance
        + s.induced_sweetener_cash;
    let pos_adj = (realized_conversion_value - terminal).max_val(T::zero());
    FasbAsu2024InducedConversionCpdiReport {
        basic_eps,
        asu2020_06_if_converted_diluted_eps: ifc,
        asu2020_06_instrument_c_net_share_eps: inst,
        asu2024_04_induced_conversion_expense: expense,
        cpdi_projected_contingent_terminal_payment: terminal,
        cpdi_year1_oid_accrual: s.bond_par
            * (s.comparable_noncontingent_yield - s.stated_coupon_rate),
        cpdi_terminal_positive_adjustment: pos_adj,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalamosDeSpiegeleerAscotGammaSpec<T: Real = f64> {
    pub spot_price: T,
    pub reference_spot: T,
    pub bond_par: T,
    pub coupon_rate: T,
    pub conversion_ratio: T,
    pub implied_vol: T,
    pub realized_vol: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub base_hazard_rate: T,
    pub equity_credit_power_p: T,
    pub recovery_rate: T,
    pub maturity_years: T,
    pub holding_period_years: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalamosDeSpiegeleerAscotGammaReport<T: Real = f64> {
    pub stock_dependent_hazard_rate: T,
    pub risky_credit_bond_floor: T,
    pub conversion_parity_value: T,
    pub convertible_bond_fair_value: T,
    pub ascot_option_strip_value: T,
    pub cb_equity_delta: T,
    pub cb_dollar_gamma: T,
    pub expected_gamma_scalp_pnl: T,
}
pub fn evaluate_calamos_despiegeleer_ascot_and_gamma_scalp<T: Real>(
    s: &CalamosDeSpiegeleerAscotGammaSpec<T>,
) -> CalamosDeSpiegeleerAscotGammaReport<T> {
    let lambda =
        s.base_hazard_rate * (s.reference_spot / s.spot_price).pow(s.equity_credit_power_p);
    let rr = s.risk_free_rate + (T::one() - s.recovery_rate) * lambda;
    let disc = (-rr * s.maturity_years).exp();
    let floor = s.bond_par * disc + s.coupon_rate * s.bond_par * (T::one() - disc) / rr;
    let rr0 = s.risk_free_rate + (T::one() - s.recovery_rate) * s.base_hazard_rate;
    let disc0 = (-rr0 * s.maturity_years).exp();
    let k_recall = s.bond_par * disc0 + s.coupon_rate * s.bond_par * (T::one() - disc0) / rr0;
    let strike = s.bond_par / s.conversion_ratio;
    let st = s.spot_price;
    let v = s.implied_vol;
    let t = s.maturity_years;
    let v_sqrt_t = v * t.sqrt();
    let df_div = (-s.dividend_yield * t).exp();
    let d1 = ((st / strike).ln()
        + (s.risk_free_rate - s.dividend_yield + T::from_f64(0.5) * v * v) * t)
        / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let call = st * df_div * d1.norm_cdf() - strike * (-s.risk_free_rate * t).exp() * d2.norm_cdf();
    let cb = floor + s.conversion_ratio * call;
    let diff_recall = cb - k_recall;
    let delta = s.conversion_ratio * df_div * d1.norm_cdf();
    let gamma = s.conversion_ratio * df_div * d1.norm_pdf() / (st * v_sqrt_t);
    let dollar_gamma = gamma * st * st;
    CalamosDeSpiegeleerAscotGammaReport {
        stock_dependent_hazard_rate: lambda,
        risky_credit_bond_floor: floor,
        conversion_parity_value: s.conversion_ratio * st,
        convertible_bond_fair_value: cb,
        ascot_option_strip_value: T::from_f64(0.5)
            * (diff_recall + (diff_recall * diff_recall + T::from_f64(1e-16)).sqrt()),
        cb_equity_delta: delta,
        cb_dollar_gamma: dollar_gamma,
        expected_gamma_scalp_pnl: T::from_f64(0.5)
            * dollar_gamma
            * (s.realized_vol * s.realized_vol - s.implied_vol * s.implied_vol)
            * s.holding_period_years,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanFabozziTipsDeflationFloorSpec<T: Real = f64> {
    pub base_cpi_index: T,
    pub current_cpi_index: T,
    pub nominal_treasury_yield: T,
    pub real_tips_yield: T,
    pub real_coupon_rate: T,
    pub cpi_volatility: T,
    pub inflation_risk_premium: T,
    pub tips_liquidity_premium: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuckmanFabozziTipsDeflationFloorReport<T: Real = f64> {
    pub canadian_index_ratio: T,
    pub inflation_accreted_principal: T,
    pub exact_fisher_breakeven_inflation: T,
    pub risk_adjusted_expected_inflation: T,
    pub bei_decomposition_error: T,
    pub unfloored_tips_dirty_price: T,
    pub embedded_deflation_floor_put_value: T,
    pub floored_tips_fair_value: T,
    pub floor_adjusted_real_yield: T,
}

pub fn evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei<T: Real>(
    spec: &TuckmanFabozziTipsDeflationFloorSpec<T>,
) -> TuckmanFabozziTipsDeflationFloorReport<T> {
    let ir_t = spec.current_cpi_index / spec.base_cpi_index.max_val(T::from_f64(1e-6));
    let par = T::from_f64(100.0);
    let acc_prin = par * ir_t;

    let bei = (T::one() + spec.nominal_treasury_yield)
        / (T::one() + spec.real_tips_yield).max_val(T::from_f64(1e-6))
        - T::one();
    let exp_inf = bei - spec.inflation_risk_premium + spec.tips_liquidity_premium;
    let d_bei = bei - (exp_inf + spec.inflation_risk_premium - spec.tips_liquidity_premium);
    let bei_err = (d_bei * d_bei + T::from_f64(1e-30)).sqrt();

    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
    let y_r = spec.real_tips_yield.max_val(T::from_f64(1e-6));
    let df_real = (-y_r * mat).exp();
    let ann_real = (T::one() - df_real) / y_r;
    let unfloored_pv = acc_prin * (spec.real_coupon_rate * ann_real + df_real);

    let f_ir = ir_t * (bei * mat).exp();
    let k_fl = T::one();
    let st = (spec.cpi_volatility * mat.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = ((f_ir / k_fl).ln() + T::from_f64(0.5) * st * st) / st;
    let d2 = d1 - st;
    let df_nom = (-spec.nominal_treasury_yield * mat).exp();
    let floor_put = par * df_nom * (k_fl * norm_cdf(-d2) - f_ir * norm_cdf(-d1));
    let floored_pv = unfloored_pv + floor_put;
    let floor_adj_yield = spec.real_tips_yield - floor_put / (acc_prin * mat);

    TuckmanFabozziTipsDeflationFloorReport {
        canadian_index_ratio: ir_t,
        inflation_accreted_principal: acc_prin,
        exact_fisher_breakeven_inflation: bei,
        risk_adjusted_expected_inflation: exp_inf,
        bei_decomposition_error: bei_err,
        unfloored_tips_dirty_price: unfloored_pv,
        embedded_deflation_floor_put_value: floor_put,
        floored_tips_fair_value: floored_pv,
        floor_adjusted_real_yield: floor_adj_yield,
    }
}

// Tuckman & Serrat (2022, Fixed Income Securities, 4th ed., Ch. 20),
// Fabozzi (2021, The Handbook of Fixed Income Securities, 9th ed., Ch. 13),
// & Deacon, Derry & Mirfendereski (2004, Inflation-Indexed Securities, 2nd ed., Ch. 2 & 6)
// ZCIIS & TIPS Breakeven Inflation, Seasonal CPI Indexation Lag & Carry Decomposition Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanCpiInflationSwapSeasonalitySpec<T: Real = f64> {
    pub notional_n: T,
    pub nominal_treasury_yield_y_nom: T,
    pub tips_real_yield_r_real: T,
    pub inflation_risk_premium_irp: T,
    pub tips_liquidity_discount_liq: T,
    pub monthly_seasonal_cpi_factor_s_m: T,
    pub swap_maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuckmanCpiInflationSwapSeasonalityReport<T: Real = f64> {
    pub fisher_breakeven_inflation_rate: T,
    pub liquidity_adjusted_expected_inflation: T,
    pub seasonally_adjusted_cpi_index_ratio: T,
    pub zciis_seasonal_mark_to_market_npv: T,
    pub annualized_tips_seasonal_carry_bps: T,
    pub real_over_nominal_carry_advantage_bps: T,
}

pub fn evaluate_tuckman_cpi_inflation_swap_seasonality_carry<T: Real>(
    spec: &TuckmanCpiInflationSwapSeasonalitySpec<T>,
) -> TuckmanCpiInflationSwapSeasonalityReport<T> {
    let n = spec.notional_n.max_val(T::from_f64(1.0));
    let y_nom = spec.nominal_treasury_yield_y_nom;
    let r_real = spec.tips_real_yield_r_real;
    let irp = spec.inflation_risk_premium_irp;
    let liq = spec.tips_liquidity_discount_liq;
    let s_m = spec.monthly_seasonal_cpi_factor_s_m;
    let t = spec.swap_maturity_years_t.max_val(T::from_f64(0.25));

    // Exact compound Fisher equation: (1 + y_nom) = (1 + r_real) * (1 + pi_BEI)
    let pi_bei = (T::one() + y_nom) / (T::one() + r_real) - T::one();
    // Tuckman & Serrat (2022, Ch. 20): pi_BEI = pi_exp + IRP - Liq => pi_exp = pi_BEI - IRP + Liq
    let pi_exp = pi_bei - irp + liq;

    let cpi_ratio = ((T::one() + pi_bei).ln() * t).exp() * (T::one() + s_m);
    let fixed_leg_ratio = ((T::one() + pi_exp).ln() * t).exp();
    let df_nom = (-(T::one() + y_nom).ln() * t).exp();
    let zciis_npv = n * df_nom * (cpi_ratio - fixed_leg_ratio);

    // 1-month TIPS seasonal carry (annualized in bps) vs. nominal Treasury funding yield:
    let tips_annual_carry = r_real + pi_exp + T::from_f64(12.0) * s_m;
    let tips_carry_bps = tips_annual_carry * T::from_f64(10_000.0);
    let net_carry_adv_bps = (tips_annual_carry - y_nom) * T::from_f64(10_000.0);

    TuckmanCpiInflationSwapSeasonalityReport {
        fisher_breakeven_inflation_rate: pi_bei,
        liquidity_adjusted_expected_inflation: pi_exp,
        seasonally_adjusted_cpi_index_ratio: cpi_ratio,
        zciis_seasonal_mark_to_market_npv: zciis_npv,
        annualized_tips_seasonal_carry_bps: tips_carry_bps,
        real_over_nominal_carry_advantage_bps: net_carry_adv_bps,
    }
}

/// Input specification for the Jarrow & Yildirim (2003, *JFQA* 38(2)) &
/// Brigo & Mercurio (2006, *Interest Rate Models — Theory and Practice*, Ch. 16, §16.4)
/// Year-on-Year (YoY) inflation swap convexity adjustment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYildirimYoyInflationConvexitySpec<T: Real> {
    /// Forward nominal rate $f_n(0; T_{i-1}, T_i)$ over $[T_{i-1}, T_i]$ (e.g., $0.041$).
    pub nominal_forward_rate_f_n: T,
    /// Forward real TIPS rate $f_r(0; T_{i-1}, T_i)$ over $[T_{i-1}, T_i]$ (e.g., $0.017$).
    pub real_forward_rate_f_r: T,
    /// Nominal Hull–White short-rate volatility $\sigma_n$ (e.g., $0.0085$).
    pub nominal_rate_volatility_sigma_n: T,
    /// Real Hull–White short-rate volatility $\sigma_r$ (e.g., $0.0065$).
    pub real_rate_volatility_sigma_r: T,
    /// CPI index volatility $\sigma_I$ (e.g., $0.012$).
    pub cpi_index_volatility_sigma_i: T,
    /// Correlation $\rho_{n,r}$ between nominal and real rates (e.g., $0.55$).
    pub nominal_real_correlation_rho_nr: T,
    /// Correlation $\rho_{r,I}$ between real rate and CPI index (e.g., $-0.25$).
    pub real_cpi_correlation_rho_ri: T,
    /// Measurement start date $T_{i-1}$ in years (e.g., $4.0$, with $\tau = 1$ year to $T_i = T_{i-1} + 1$).
    pub period_start_years_t_prev: T,
}

/// Analytics returned by [`evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYildirimYoyInflationConvexityAnalytics<T: Real> {
    /// Unadjusted Fisher breakeven inflation rate $\frac{1 + f_n}{1 + f_r} - 1$.
    pub unadjusted_breakeven_inflation_rate: T,
    /// Jarrow–Yildirim (2003) / Brigo–Mercurio (2006, Eq. 16.21) multiplicative convexity correction $C_{\text{YoY}}$.
    pub yoy_convexity_adjustment_bps: T,
    /// Convexity-adjusted expected Year-on-Year inflation rate $\mathbb{E}^{T_i}[I(T_i)/I(T_{i-1}) - 1]$.
    pub convexity_adjusted_yoy_inflation_rate: T,
    /// Present value of a 1-period YoY inflation swaplet per $100$ notional.
    pub discounted_yoy_swaplet_value: T,
}

/// Evaluates the Jarrow & Yildirim (2003) / Brigo & Mercurio (2006, Ch. 16, Eq. 16.21)
/// Year-on-Year inflation swaplet rate under the $T_i$-forward measure:
/// $$\mathbb{E}^{T_i}\!\left[\frac{I(T_i)}{I(T_{i-1})} - 1\right] = \frac{1 + f_n}{1 + f_r} e^{\mathcal{C}_{\text{JY}}(T_{i-1}, T_i)} - 1,$$
/// where $\mathcal{C}_{\text{JY}}(T_{i-1}, T_i) = T_{i-1}\big(\sigma_r^2 - \rho_{n,r}\sigma_n\sigma_r - \rho_{r,I}\sigma_r\sigma_I\big)$ over a 1-year accrual period.
pub fn evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment<T: Real>(
    spec: &JarrowYildirimYoyInflationConvexitySpec<T>,
) -> JarrowYildirimYoyInflationConvexityAnalytics<T> {
    let one_plus_fn = T::one() + spec.nominal_forward_rate_f_n;
    let one_plus_fr = T::one() + spec.real_forward_rate_f_r;
    let fisher_ratio = one_plus_fn / one_plus_fr;
    let breakeven = fisher_ratio - T::one();

    let sig_n = spec.nominal_rate_volatility_sigma_n;
    let sig_r = spec.real_rate_volatility_sigma_r;
    let sig_i = spec.cpi_index_volatility_sigma_i;
    let t_prev = spec.period_start_years_t_prev;

    // Brigo & Mercurio (2006, Eq. 16.21) YoY measure-change covariance exponent over tau = 1.0 yr
    let cov_term = sig_r * sig_r
        - spec.nominal_real_correlation_rho_nr * sig_n * sig_r
        - spec.real_cpi_correlation_rho_ri * sig_r * sig_i;
    let c_exp = t_prev * cov_term;

    let adj_ratio = fisher_ratio * c_exp.exp();
    let adj_yoy = adj_ratio - T::one();
    let conv_bps = (adj_yoy - breakeven) * T::from_f64(10_000.0);

    let df_ti = (-spec.nominal_forward_rate_f_n * (t_prev + T::one())).exp();
    let swaplet_pv = T::from_f64(100.0) * df_ti * adj_yoy;

    JarrowYildirimYoyInflationConvexityAnalytics {
        unadjusted_breakeven_inflation_rate: breakeven,
        yoy_convexity_adjustment_bps: conv_bps,
        convexity_adjusted_yoy_inflation_rate: adj_yoy,
        discounted_yoy_swaplet_value: swaplet_pv,
    }
}

/// Input specification for the Fleckenstein, Longstaff & Lustig (2014, *Journal
/// of Finance* 69(5), "The TIPS-Treasury Bond Puzzle") Nominal-vs-Synthetic
/// Inflation-Swapped TIPS Arbitrage & Deflation Floor Wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec<T: Real> {
    /// Nominal Treasury yield $y_{\text{nom}}$.
    pub nominal_treasury_yield_y_nom: T,
    /// Maturity-matched TIPS real yield $y_{\text{TIPS}}$.
    pub tips_real_yield_y_tips: T,
    /// Zero-coupon CPI inflation swap fixed rate $s_{\text{ZCIIS}}$.
    pub zero_coupon_inflation_swap_rate_s_cpi: T,
    /// Cumulative deflation floor strike $K_{\text{floor}}$ (typically $0.0$).
    pub tips_deflation_floor_strike_k_floor: T,
    /// Annualized CPI inflation volatility $\sigma_\pi > 0$.
    pub cpi_inflation_volatility_sigma_pi: T,
    /// Nominal Treasury vs. TIPS special repo financing differential $\Delta r_{\text{repo}} > 0$.
    pub repo_specialness_differential_delta_repo: T,
    /// Dealer balance-sheet leverage cost shadow price $\eta_{\text{BS}} > 0$.
    pub dealer_balance_sheet_leverage_cost_eta: T,
    /// Maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics<T: Real> {
    /// Synthetic inflation-swapped real yield $y_{\text{real}}^{\text{synth}} = y_{\text{nom}} - s_{\text{ZCIIS}}$.
    pub synthetic_swapped_real_yield: T,
    /// Raw TIPS-minus-Treasury breakeven mispricing in basis points.
    pub raw_tips_treasury_mispricing_bps: T,
    /// Annualized yield value of the embedded TIPS principal deflation floor $v_{\text{floor}}$.
    pub embedded_deflation_floor_yield_value: T,
    /// Net present-value TIPS-Treasury arbitrage wedge per $100 par $W_{\text{FLL}}$.
    pub tips_treasury_arbitrage_wedge_per_100: T,
}

/// Evaluates the Fleckenstein, Longstaff & Lustig (2014, *JF* 69(5)) TIPS-Treasury
/// bond puzzle arbitrage wedge decomposing raw breakeven mispricing into the
/// embedded principal deflation floor, repo specialness, and intermediary balance-sheet cost.
pub fn evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle<T: Real>(
    spec: &FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec<T>,
) -> FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let y_nom = spec.nominal_treasury_yield_y_nom;
    let y_tips = spec.tips_real_yield_y_tips;
    let s_cpi = spec.zero_coupon_inflation_swap_rate_s_cpi;
    let k_fl = spec.tips_deflation_floor_strike_k_floor;
    let sig_pi = spec
        .cpi_inflation_volatility_sigma_pi
        .max_val(T::from_f64(1e-4));
    let d_repo = spec.repo_specialness_differential_delta_repo;
    let eta_bs = spec.dealer_balance_sheet_leverage_cost_eta;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.1));

    let y_synth = y_nom - s_cpi;
    let raw_bps = (y_tips - y_synth) * T::from_f64(10_000.0);

    let sig_t = sig_pi * t.sqrt();
    let diff_fl = k_fl - s_cpi * t;
    let d_fl = diff_fl / sig_t;
    let nd_fl = half * (one + (d_fl * inv_sqrt_2).erf());
    let pdf_fl = inv_sqrt_2pi * (-half * d_fl * d_fl).exp();
    let v_floor = (diff_fl * nd_fl + sig_t * pdf_fl) / t;

    let net_spread = y_tips - y_synth + v_floor - d_repo + half * eta_bs * d_repo;
    let wedge_100 = T::from_f64(100.0) * t * (-y_nom * t).exp() * net_spread;

    FleckensteinLongstaffLustigTipsTreasuryPuzzleAnalytics {
        synthetic_swapped_real_yield: y_synth,
        raw_tips_treasury_mispricing_bps: raw_bps,
        embedded_deflation_floor_yield_value: v_floor,
        tips_treasury_arbitrage_wedge_per_100: wedge_100,
    }
}

/// Input specification for the D'Amico, Fan & Kitsul (2018, *Journal of
/// Financial Economics* 127(2), 397–415, "The Term Structure of Real Rates and
/// Expected Inflation") TIPS Liquidity Premium vs. Inflation Risk Premium
/// Break-Even Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamicoFanKitsulTipsLiquidityPremiumSpec<T: Real> {
    /// Observed nominal Treasury yield $y_t^{\text{nom}}(\tau) > 0$.
    pub nominal_treasury_yield_y_nom: T,
    /// Observed TIPS real yield $y_t^{\text{TIPS}}(\tau)$.
    pub tips_real_yield_y_tips: T,
    /// TIPS-Treasury special repo and bid-ask illiquidity wedge $s_{\text{repo}} > 0$.
    pub tips_repo_bid_ask_wedge_s_repo: T,
    /// Flight-to-safety VIX/funding stress factor $v_{\text{fts}} > 0$.
    pub flight_to_safety_stress_v_fts: T,
    /// Conditional inflation volatility $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Inflation risk premium loading $\beta_{\text{irp}} > 0$.
    pub inflation_risk_premium_loading_beta: T,
    /// TIPS liquidity premium maturity decay $\kappa_L > 0$.
    pub liquidity_decay_kappa_l: T,
    /// Maturity horizon in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamicoFanKitsulTipsLiquidityPremiumAnalytics<T: Real> {
    /// Raw TIPS break-even inflation rate $\text{BEI}_t(\tau) = y_t^{\text{nom}}(\tau) - y_t^{\text{TIPS}}(\tau)$ (in bps).
    pub raw_breakeven_inflation_bps: T,
    /// TIPS illiquidity yield premium $L_t^{\text{TIPS}}(\tau) > 0$ (in bps).
    pub tips_liquidity_premium_bps: T,
    /// Inflation risk premium $\phi_t^\pi(\tau)$ (in bps).
    pub inflation_risk_premium_bps: T,
    /// Liquidity-and-risk-adjusted true expected inflation $\pi_t^e(\tau) = \text{BEI}_t(\tau) + L_t^{\text{TIPS}}(\tau) - \phi_t^\pi(\tau)$ (in bps).
    pub true_expected_inflation_bps: T,
}

/// Evaluates the D'Amico, Fan & Kitsul (2018, *JFE* 127(2)) three-part
/// decomposition of TIPS break-even inflation $\text{BEI}_t(\tau)$ into true
/// expected inflation $\pi_t^e(\tau)$, the inflation risk premium
/// $\phi_t^\pi(\tau)$, and the negative TIPS liquidity distortion
/// $-L_t^{\text{TIPS}}(\tau)$:
/// $$\text{BEI}_t(\tau) = \pi_t^e(\tau) + \phi_t^\pi(\tau) - L_t^{\text{TIPS}}(\tau),$$
/// $$L_t^{\text{TIPS}}(\tau) = \left(1.40\,s_{\text{repo}} + 0.012\,v_{\text{fts}}\right)\frac{1 + e^{-\kappa_L \tau}}{2}, \qquad \phi_t^\pi(\tau) = \beta_{\text{irp}}\,\sigma_\pi\left(1 - e^{-0.5\kappa_L \tau}\right).$$
#[inline]
pub fn evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge<T: Real>(
    spec: &DamicoFanKitsulTipsLiquidityPremiumSpec<T>,
) -> DamicoFanKitsulTipsLiquidityPremiumAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let y_nom = spec.nominal_treasury_yield_y_nom;
    let y_tips = spec.tips_real_yield_y_tips;
    let s_repo = spec
        .tips_repo_bid_ask_wedge_s_repo
        .max_val(T::from_f64(1e-4));
    let v_fts = spec
        .flight_to_safety_stress_v_fts
        .max_val(T::from_f64(0.01));
    let sig_pi = spec
        .inflation_volatility_sigma_pi
        .max_val(T::from_f64(1e-4));
    let beta_irp = spec
        .inflation_risk_premium_loading_beta
        .max_val(T::from_f64(0.05));
    let kappa_l = spec.liquidity_decay_kappa_l.max_val(T::from_f64(0.02));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let raw_bei = y_nom - y_tips;
    let l_tips = (T::from_f64(1.40) * s_repo + T::from_f64(0.012) * v_fts)
        * half
        * (one + (-(kappa_l * tau)).exp());
    let phi_pi = beta_irp * sig_pi * (one - (-(half * kappa_l * tau)).exp());
    let pi_exp = raw_bei + l_tips - phi_pi;

    DamicoFanKitsulTipsLiquidityPremiumAnalytics {
        raw_breakeven_inflation_bps: raw_bei * bps,
        tips_liquidity_premium_bps: l_tips * bps,
        inflation_risk_premium_bps: phi_pi * bps,
        true_expected_inflation_bps: pi_exp * bps,
    }
}

/// Input specification for the Krishnamurthy & Vissing-Jorgensen (2012,
/// *Journal of Political Economy* 120(2), 233–267, "The Aggregate Demand for
/// Treasury Debt") Treasury Safety and Liquidity Convenience Yield Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrishnamurthyVissingJorgensenTreasuryConvenienceSpec<T: Real> {
    /// Publicly held US Treasury Debt-to-GDP ratio $d_t = B_t / Y_t > 0$.
    pub treasury_debt_to_gdp_ratio_d: T,
    /// Maximum convenience yield asymptote at scarce debt supply $b_{\text{conv}} > 0$ (in bps).
    pub convenience_asymptote_bps_b: T,
    /// Exponential saturation decay slope in Debt-to-GDP $\eta_{\text{supply}} > 0$.
    pub debt_supply_saturation_slope_eta: T,
    /// Share of convenience yield attributable to liquidity vs. absolute safety $\omega_{\text{liq}} \in (0, 1)$.
    pub liquidity_share_of_convenience_omega: T,
    /// Aggregate financial market volatility / flight-to-safety demand shifter $v_{\text{vix}} > 0$.
    pub volatility_demand_shifter_v: T,
    /// Cyclical Baa-minus-AAA default credit component in bps $s_{\text{def,bps}} > 0$.
    pub cyclical_default_spread_bps: T,
}

/// Analytics returned by [`evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics<T: Real> {
    /// Total equilibrium Treasury convenience yield $\mathcal{Y}_{\text{conv}}(d_t)$ (in bps).
    pub total_treasury_convenience_yield_bps: T,
    /// Liquidity component of the Treasury convenience yield $\mathcal{Y}_{\text{liq}}(d_t)$ (in bps).
    pub liquidity_convenience_yield_bps: T,
    /// Default-free safety component of the Treasury convenience yield $\mathcal{Y}_{\text{safe}}(d_t)$ (in bps).
    pub safety_convenience_yield_bps: T,
    /// Predicted Baa–Treasury corporate yield spread (in bps).
    pub predicted_baa_treasury_spread_bps: T,
    /// Marginal semi-elasticity of convenience yield with respect to Debt-to-GDP $-\partial\mathcal{Y}_{\text{conv}}/\partial d_t$ (in bps).
    pub marginal_supply_semi_elasticity_bps: T,
}

/// Evaluates the Krishnamurthy & Vissing-Jorgensen (2012, *JPE* 120(2))
/// downward-sloping aggregate demand curve for US Treasury debt convenience:
/// $$\mathcal{Y}_{\text{conv}}(d_t) = b_{\text{conv}}\exp(-\eta_{\text{supply}} d_t)(1 + 0.65\,v_{\text{vix}}),$$
/// decomposing the convenience yield into a liquidity premium (reflected in
/// AAA–Treasury spreads) and a safety attribute (reflected in both AAA–Treasury
/// and Baa–AAA spreads).
#[inline]
pub fn evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield<T: Real>(
    spec: &KrishnamurthyVissingJorgensenTreasuryConvenienceSpec<T>,
) -> KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics<T> {
    let one = T::one();

    let d_gdp = spec.treasury_debt_to_gdp_ratio_d.max_val(T::from_f64(0.05));
    let b_asy = spec.convenience_asymptote_bps_b.max_val(T::from_f64(10.0));
    let eta = spec
        .debt_supply_saturation_slope_eta
        .max_val(T::from_f64(0.1));
    let om_liq = spec
        .liquidity_share_of_convenience_omega
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let v_shift = spec.volatility_demand_shifter_v.max_val(T::from_f64(0.01));
    let s_def = spec.cyclical_default_spread_bps.max_val(T::from_f64(5.0));

    let decay = (-(eta * d_gdp)).exp();
    let tot_conv = b_asy * decay * (one + T::from_f64(0.65) * v_shift);
    let liq_conv = om_liq * tot_conv;
    let safe_conv = (one - om_liq) * tot_conv;
    let baa_tsy = tot_conv + T::from_f64(0.45) * safe_conv + s_def;
    let marg_slope = eta * tot_conv;

    KrishnamurthyVissingJorgensenTreasuryConvenienceAnalytics {
        total_treasury_convenience_yield_bps: tot_conv,
        liquidity_convenience_yield_bps: liq_conv,
        safety_convenience_yield_bps: safe_conv,
        predicted_baa_treasury_spread_bps: baa_tsy,
        marginal_supply_semi_elasticity_bps: marg_slope,
    }
}

/// Input specification for the Gürkaynak, Sack & Wright (2010, *American
/// Economic Journal: Macroeconomics* 2(1), 70–92, "The TIPS Yield Curve and
/// Inflation Compensation") TIPS Breakeven Inflation and Illiquidity Wedge
/// Decomposition Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GurkaynakSackWrightTipsBreakevenSpec<T: Real> {
    /// Nominal Svensson Treasury zero-coupon yield $y_{t,n}^{\text{nom}} > 0$.
    pub nominal_svensson_yield: T,
    /// TIPS real Svensson zero-coupon yield $y_{t,n}^{\text{real}}$.
    pub tips_real_svensson_yield: T,
    /// TIPS relative bid-ask / turnover illiquidity wedge $w_{\text{tips,bps}} > 0$ (in bps).
    pub tips_bid_ask_illiquidity_wedge_bps: T,
    /// Nominal Treasury on-the-run repo specialness advantage $s_{\text{repo,bps}} > 0$ (in bps).
    pub nominal_on_the_run_repo_specialness_bps: T,
    /// Inflation shock volatility $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Maturity horizon in years $n > 0$.
    pub horizon_years_n: T,
}

/// Analytics returned by [`evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GurkaynakSackWrightTipsBreakevenAnalytics<T: Real> {
    /// Raw unadjusted TIPS breakeven inflation rate $\text{BEI}_{t,n}^{\text{raw}} = y_{t,n}^{\text{nom}} - y_{t,n}^{\text{real}}$ (in bps).
    pub raw_breakeven_inflation_bps: T,
    /// Total TIPS relative illiquidity premium $\mathcal{L}_{t,n}^{\text{TIPS}}$ (in bps).
    pub tips_illiquidity_discount_bps: T,
    /// Horizon-scaled inflation risk premium $\text{IRP}_{t,n}$ (in bps).
    pub inflation_risk_premium_bps: T,
    /// True liquidity-and-risk-adjusted expected inflation $\pi_{t,n}^e = \text{BEI}_{t,n}^{\text{raw}} + \mathcal{L}_{t,n}^{\text{TIPS}} - \text{IRP}_{t,n}$ (in bps).
    pub liquidity_adjusted_expected_inflation_bps: T,
}

/// Evaluates the Gürkaynak, Sack & Wright (2010, *AEJ: Macroeconomics* 2(1))
/// decomposition of TIPS breakeven inflation compensation into true expected
/// inflation $\pi_{t,n}^e$, the inflation risk premium $\text{IRP}_{t,n}$, and
/// the TIPS relative illiquidity discount $\mathcal{L}_{t,n}^{\text{TIPS}}$.
#[inline]
pub fn evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition<T: Real>(
    spec: &GurkaynakSackWrightTipsBreakevenSpec<T>,
) -> GurkaynakSackWrightTipsBreakevenAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let y_nom = spec.nominal_svensson_yield;
    let y_real = spec.tips_real_svensson_yield;
    let w_tips = spec
        .tips_bid_ask_illiquidity_wedge_bps
        .max_val(T::from_f64(0.5));
    let s_repo = spec
        .nominal_on_the_run_repo_specialness_bps
        .max_val(T::from_f64(0.5));
    let sig_pi = spec
        .inflation_volatility_sigma_pi
        .max_val(T::from_f64(0.001));
    let n_yr = spec.horizon_years_n.max_val(T::from_f64(0.5));

    let raw_bei_bps = bps * (y_nom - y_real);
    let liq_disc_bps = T::from_f64(0.75) * w_tips
        + T::from_f64(0.60) * s_repo / (T::one() + T::from_f64(0.08) * n_yr);
    let irp_bps = bps * T::from_f64(4.5) * sig_pi * sig_pi * n_yr.sqrt();
    let true_exp_inf_bps = raw_bei_bps + liq_disc_bps - irp_bps;

    GurkaynakSackWrightTipsBreakevenAnalytics {
        raw_breakeven_inflation_bps: raw_bei_bps,
        tips_illiquidity_discount_bps: liq_disc_bps,
        inflation_risk_premium_bps: irp_bps,
        liquidity_adjusted_expected_inflation_bps: true_exp_inf_bps,
    }
}

/// Configuration for Kang & Pflueger (2015) corporate bond inflation risk
/// (debt-deflation volatility and stagflation cyclicality channels).
///
/// Reference: Kang, J., & Pflueger, C. E. (2015), "Inflation Risk in Corporate
/// Bonds", *Journal of Finance* 70(1), 115–162.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangPfluegerCorporateInflationRiskConfig<T: Real> {
    /// Real frictionless baseline credit spread $s_{\text{real},0}$ in basis points.
    pub baseline_real_credit_spread_bps: T,
    /// Annualized expected inflation volatility $\sigma_\pi$.
    pub inflation_volatility: T,
    /// Stock-inflation correlation $\rho_{s,\pi}$ (negative in stagflation regimes).
    pub stock_inflation_correlation: T,
    /// Firm financial leverage ratio $L \in (0, 1)$.
    pub firm_leverage_ratio: T,
    /// Real asset volatility $\sigma_A$.
    pub real_asset_volatility: T,
}

impl Default for KangPfluegerCorporateInflationRiskConfig<f64> {
    fn default() -> Self {
        Self {
            baseline_real_credit_spread_bps: 95.0,
            inflation_volatility: 0.024,
            stock_inflation_correlation: -0.32,
            firm_leverage_ratio: 0.44,
            real_asset_volatility: 0.22,
        }
    }
}

/// Output report for [`evaluate_kang_pflueger_corporate_bond_inflation_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangPfluegerCorporateInflationRiskReport<T: Real> {
    /// Credit spread component driven by inflation volatility / debt-deflation risk (bps).
    pub debt_deflation_volatility_spread_bps: T,
    /// Credit spread component driven by stock-inflation cyclicality / stagflation risk (bps).
    pub stagflation_cyclicality_spread_bps: T,
    /// Total inflation-induced corporate credit spread wedge in basis points.
    pub total_inflation_credit_wedge_bps: T,
    /// Equilibrium nominal corporate bond credit spread in basis points.
    pub equilibrium_nominal_credit_spread_bps: T,
    /// Implied real-to-nominal default probability amplification ratio.
    pub nominal_to_real_default_amplification: T,
    /// Nominal corporate credit spread across 4 leverage tiers `[0.25, 0.40, 0.55, 0.70]`.
    pub leverage_tier_credit_spreads_bps: [T; 4],
}

/// Evaluates the Kang & Pflueger (2015) structural corporate bond pricing model
/// quantifying how inflation volatility (debt deflation) and stock-inflation
/// covariance (stagflation) widen nominal corporate bond credit spreads.
#[inline]
pub fn evaluate_kang_pflueger_corporate_bond_inflation_risk<T: Real>(
    cfg: &KangPfluegerCorporateInflationRiskConfig<T>,
) -> KangPfluegerCorporateInflationRiskReport<T> {
    let s_base = cfg.baseline_real_credit_spread_bps;
    let sig_pi = cfg.inflation_volatility;
    let rho_sp = cfg.stock_inflation_correlation;
    let lev = cfg.firm_leverage_ratio;
    let sig_a = cfg.real_asset_volatility;

    // Debt-deflation channel: higher sig_pi widens nominal default boundary variance
    let debt_deflation_bps = T::from_f64(42000.0)
        * sig_pi
        * sig_pi
        * (T::from_f64(0.5) + lev)
        * (T::one() + T::from_f64(0.8) * sig_a);
    // Stagflation / procyclicality channel: negative stock-inflation correlation raises default risk premium
    let cyclical_factor = T::from_f64(0.5) * (T::one() + (T::from_f64(0.45) - rho_sp).tanh());
    let stagflation_bps = T::from_f64(1850.0) * sig_pi * sig_a * lev * cyclical_factor;

    let total_wedge = debt_deflation_bps + stagflation_bps;
    let nom_spread = s_base + total_wedge;
    let amp_ratio = nom_spread / s_base;

    let levs = [0.25_f64, 0.40, 0.55, 0.70];
    let tiers: [T; 4] = std::array::from_fn(|idx| {
        let lv_t = T::from_f64(levs[idx]);
        let scale = (lv_t / lev).powf(1.35);
        s_base * scale + total_wedge * scale
    });

    KangPfluegerCorporateInflationRiskReport {
        debt_deflation_volatility_spread_bps: debt_deflation_bps,
        stagflation_cyclicality_spread_bps: stagflation_bps,
        total_inflation_credit_wedge_bps: total_wedge,
        equilibrium_nominal_credit_spread_bps: nom_spread,
        nominal_to_real_default_amplification: amp_ratio,
        leverage_tier_credit_spreads_bps: tiers,
    }
}

/// Configuration for the Kitsul & Wright (2013) options-implied inflation probability density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KitsulWrightInflationOptionDensityConfig<T: Real> {
    /// Forward breakeven inflation rate $\pi^e$.
    pub mean_inflation_expectation: T,
    /// ATM inflation cap/floor implied volatility $\sigma_\pi$.
    pub atm_inflation_volatility: T,
    /// Downside deflation floor wing skew $\xi_{\text{defl}}$.
    pub deflation_wing_skew: T,
    /// Upside high-inflation cap tail kurtosis $\kappa_{\text{tail}}$.
    pub tail_kurtosis_parameter: T,
    /// Pricing kernel aversion to deflationary slump $\gamma_{\text{defl}}$.
    pub deflation_state_price_aversion: T,
}

/// Report for the Kitsul & Wright (2013) options-implied inflation probability density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KitsulWrightInflationOptionDensityReport<T: Real> {
    /// Risk-neutral ($\mathbb{Q}$) probability of deflation $\mathbb{Q}(\pi_T < 0)$.
    pub risk_neutral_deflation_prob: T,
    /// Physical ($\mathbb{P}$) probability of deflation $\mathbb{P}(\pi_T < 0)$ after Radon-Nikodym adjustment.
    pub physical_deflation_prob: T,
    /// Risk-neutral probability of high inflation $\mathbb{Q}(\pi_T > 4\%)$.
    pub risk_neutral_high_inflation_prob: T,
    /// Deflation state-price density ratio $\mathbb{Q}(\pi_T < 0) / \mathbb{P}(\pi_T < 0) > 1$.
    pub deflation_radon_nikodym_wedge: T,
    /// Breeden-Litzenberger implied tail probabilities across strikes `[0.0%, 1.0%, 3.0%, 4.0%]`.
    pub strike_tail_probability_curve: [T; 4],
}

/// Evaluates the Kitsul & Wright (2013) CPI cap/floor Breeden-Litzenberger inflation density and tail risk model.
///
/// Reference: Kitsul, Y. & Wright, J. H. (2013), *"The Economics of Options-Implied Inflation
/// Probability Densities"*, *Journal of Financial Economics* 110(3), 696–711.
#[inline]
pub fn evaluate_kitsul_wright_inflation_caps_floors_density<T: Real>(
    cfg: &KitsulWrightInflationOptionDensityConfig<T>,
) -> KitsulWrightInflationOptionDensityReport<T> {
    let mu_pi = cfg.mean_inflation_expectation;
    let sig_pi = cfg.atm_inflation_volatility.max_val(T::from_f64(0.003));
    let skew_d = cfg.deflation_wing_skew.max_val(T::from_f64(0.01));
    let kurt = cfg.tail_kurtosis_parameter.max_val(T::from_f64(0.01));
    let gam_d = cfg
        .deflation_state_price_aversion
        .max_val(T::from_f64(0.05));

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let eff_down_vol = sig_pi * (T::one() + T::from_f64(0.45) * skew_d + T::from_f64(0.20) * kurt);
    let z_zero = -mu_pi / eff_down_vol;
    let risk_neutral_deflation_prob = norm_cdf(z_zero);

    let rn_multiplier = (gam_d * (sig_pi * T::from_f64(25.0) + T::from_f64(0.30) * skew_d)).exp();
    let physical_deflation_prob = risk_neutral_deflation_prob / rn_multiplier;
    let deflation_radon_nikodym_wedge = rn_multiplier;

    let eff_up_vol = sig_pi * (T::one() + T::from_f64(0.35) * kurt);
    let z_high = (mu_pi - T::from_f64(0.04)) / eff_up_vol;
    let risk_neutral_high_inflation_prob = norm_cdf(z_high);

    let strikes = [0.0, 0.01, 0.03, 0.04];
    let inv_vol_kurt = T::one() / (sig_pi * (T::one() + T::from_f64(0.25) * kurt));
    let strike_tail_probability_curve: [T; 4] = std::array::from_fn(|idx| {
        let k_pi = strikes[idx];
        let k_t = T::from_f64(k_pi);
        let z_k = (k_t - mu_pi) * inv_vol_kurt;
        norm_cdf(z_k)
    });

    KitsulWrightInflationOptionDensityReport {
        risk_neutral_deflation_prob,
        physical_deflation_prob,
        risk_neutral_high_inflation_prob,
        deflation_radon_nikodym_wedge,
        strike_tail_probability_curve,
    }
}
