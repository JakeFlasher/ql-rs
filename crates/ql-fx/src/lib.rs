use ql_ad::Real;

fn stable_annuity<T: Real>(y: T, t: T) -> T {
    let yt = y * t;
    if yt.val().abs() < 1e-6 {
        t * (T::one() - yt * 0.5 + yt * yt / 6.0 - yt * yt * yt / 24.0)
    } else {
        -(-yt).exp_m1() / y
    }
}

#[derive(Copy, Clone, Debug)]
pub struct CrossCurrencyConvertibleWarrantSpec<T: Real = f64> {
    pub domestic_stock_spot: T,
    pub domestic_conversion_strike: T,
    pub spot_fx_for_per_dom: T,
    pub fixed_contractual_fx_for_per_dom: T,
    pub foreign_bond_par: T,
    pub foreign_coupon_rate: T,
    pub r_domestic: T,
    pub r_foreign: T,
    pub stock_dividend_yield: T,
    pub credit_spread: T,
    pub stock_vol: T,
    pub fx_vol: T,
    pub corr_stock_fx: T,
    pub maturity: T,
}
#[derive(Copy, Clone, Debug)]
pub struct CrossCurrencyConvertibleWarrantReport<T: Real = f64> {
    pub composite_fx_equity_vol: T,
    pub quanto_adjusted_dividend_yield: T,
    pub straight_foreign_bond_floor: T,
    pub straight_bond_floor_foreign: T,
    pub composite_detachable_warrant_bond_price: T,
    pub quanto_detachable_warrant_bond_price: T,
    pub embedded_cross_currency_cb_price: T,
    pub composite_vs_quanto_warrant_spread: T,
    pub stock_delta_in_foreign_ccy: T,
    pub fx_delta_in_foreign_ccy: T,
}

pub fn price_cross_currency_convertible_and_warrant_bond<T: Real>(
    s: &CrossCurrencyConvertibleWarrantSpec<T>,
) -> CrossCurrencyConvertibleWarrantReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let sqrt_t = t.sqrt();
    let cov_sf = s.corr_stock_fx * s.stock_vol * s.fx_vol;
    let df_for_t = (-s.r_foreign * t).exp();
    let df_div_t = (-s.stock_dividend_yield * t).exp();
    let sigc = (s.stock_vol * s.stock_vol + s.fx_vol * s.fx_vol + T::from_f64(2.0) * cov_sf)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let qquanto = s.stock_dividend_yield + s.r_foreign - s.r_domestic - cov_sf;
    let k_for = (s.domestic_conversion_strike * s.fixed_contractual_fx_for_per_dom)
        .max_val(T::from_f64(1e-8));
    let n_conv = s.foreign_bond_par / k_for;
    let spot_comp = s.domestic_stock_spot * s.spot_fx_for_per_dom;
    let spot_quanto = s.domestic_stock_spot * s.fixed_contractual_fx_for_per_dom;
    let dfc = (-(s.r_foreign + s.credit_spread) * t).exp();
    let floor = s.foreign_bond_par * dfc
        + s.foreign_coupon_rate
            * s.foreign_bond_par
            * stable_annuity(s.r_foreign + s.credit_spread, t);
    let bs = |spot: T, strike: T, q: T, vol: T, df_q: T| {
        let vs = vol * sqrt_t;
        let d1 = ((spot / strike).ln() + (s.r_foreign - q + T::from_f64(0.5) * vol * vol) * t)
            / vs.max_val(T::from_f64(1e-8));
        let d2 = d1 - vs;
        spot * df_q * d1.norm_cdf() - strike * df_for_t * d2.norm_cdf()
    };
    let df_quanto_t = (-qquanto * t).exp();
    let comp = n_conv * bs(spot_comp, k_for, s.stock_dividend_yield, sigc, df_div_t);
    let quanto = n_conv * bs(spot_quanto, k_for, qquanto, s.stock_vol, df_quanto_t);
    let steps = 16usize;
    let dt = t / T::from_f64(steps as f64);
    let u = (sigc * dt.sqrt()).exp();
    let d = T::one() / u.max_val(T::from_f64(1e-12));
    let p = (((s.r_foreign - s.stock_dividend_yield) * dt).exp() - d)
        / (u - d).max_val(T::from_f64(1e-12));
    let c_step = s.foreign_coupon_rate * s.foreign_bond_par * dt;
    let df_cb = (-(s.r_foreign + s.credit_spread) * dt).exp();
    let one_minus_p = T::one() - p;
    let c_step_df = c_step * df_cb;
    let mut u_pows = [T::one(); 17];
    let mut d_pows = [T::one(); 17];
    for j in 1..=steps {
        u_pows[j] = u_pows[j - 1] * u;
        d_pows[j] = d_pows[j - 1] * d;
    }
    let mut v_tree = [T::zero(); 17];
    for (j, value) in v_tree.iter_mut().enumerate().take(steps + 1) {
        let s_node = spot_comp * u_pows[j] * d_pows[steps - j];
        let conv = n_conv * s_node;
        *value = (s.foreign_bond_par + c_step).max_val(conv);
    }
    for i in (0..steps).rev() {
        for j in 0..=i {
            let s_node = spot_comp * u_pows[j] * d_pows[i - j];
            let cont = df_cb * (p * v_tree[j + 1] + one_minus_p * v_tree[j]) + c_step_df;
            let conv = n_conv * s_node;
            let diff = conv - cont;
            v_tree[j] =
                cont + T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-10)).sqrt());
        }
    }
    let cb = v_tree[0].max_val(floor).min_val(floor + comp);
    let d1_comp = ((spot_comp / k_for).ln()
        + (s.r_foreign - s.stock_dividend_yield + T::from_f64(0.5) * sigc * sigc) * t)
        / (sigc * sqrt_t).max_val(T::from_f64(1e-8));
    let common = df_div_t * d1_comp.norm_cdf();
    CrossCurrencyConvertibleWarrantReport {
        composite_fx_equity_vol: sigc,
        quanto_adjusted_dividend_yield: qquanto,
        straight_foreign_bond_floor: floor,
        straight_bond_floor_foreign: floor,
        composite_detachable_warrant_bond_price: floor + comp,
        quanto_detachable_warrant_bond_price: floor + quanto,
        embedded_cross_currency_cb_price: cb,
        composite_vs_quanto_warrant_spread: comp - quanto,
        stock_delta_in_foreign_ccy: n_conv * s.spot_fx_for_per_dom * common,
        fx_delta_in_foreign_ccy: n_conv * s.domestic_stock_spot * common,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CastagnaFullVannaVolgaHedgeSpec<T: Real = f64> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    pub expiry: T,
    pub atm_vol: T,
    pub rr_25d: T,
    pub bf_25d: T,
    pub target_strike: T,
    pub knockout_barrier: T,
    pub unwind_attenuation_factor: T,
    pub is_up_and_out: bool,
    pub is_call: bool,
}
#[derive(Copy, Clone, Debug)]
pub struct CastagnaFullVannaVolgaHedgeReport<T: Real = f64> {
    pub pillar_strikes: [T; 3],
    pub exact_vv_hedge_weights: [T; 3],
    pub greek_matching_max_residual: T,
    pub vanilla_bs_base_price: T,
    pub vanna_risk_reversal_cost: T,
    pub volga_butterfly_cost: T,
    pub exact_vv_vanilla_price: T,
    pub barrier_survival_probability: T,
    pub expected_conditional_hit_time_ratio: T,
    pub castagna_vv_knockout_price: T,
}
fn solve3_fx_checked<T: Real>(mut a: [[T; 4]; 3]) -> Option<[T; 3]> {
    for row in &mut a {
        if row.iter().any(|x| !x.all_lanes_finite()) {
            return None;
        }
        let scale = row[..3].iter().map(|x| x.val().abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return None;
        }
        for value in row {
            *value = *value / scale;
            if !value.all_lanes_finite() {
                return None;
            }
        }
    }
    let original = a;
    for i in 0..3 {
        let mut p = i;
        for r in i + 1..3 {
            if a[r][i].abs().val() > a[p][i].abs().val() {
                p = r;
            }
        }
        a.swap(i, p);
        let d = a[i][i];
        if !d.all_lanes_finite() || d.val().abs() <= 1e-14 {
            return None;
        }
        for value in a[i][i..].iter_mut() {
            *value /= d;
        }
        let pivot_row = a[i];
        for (r, row) in a.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for (value, pivot_value) in row[i..].iter_mut().zip(pivot_row[i..].iter()) {
                    *value -= f * *pivot_value;
                }
            }
        }
    }
    let x = [a[0][3], a[1][3], a[2][3]];
    if x.iter().any(|v| !v.all_lanes_finite()) {
        return None;
    }
    for row in &original {
        let residual = row[0] * x[0] + row[1] * x[1] + row[2] * x[2] - row[3];
        if !residual.all_lanes_finite() || residual.val().abs() > 1e-10 * (1.0 + row[3].val().abs())
        {
            return None;
        }
    }
    Some(x)
}

pub fn evaluate_castagna_full_vanna_volga_hedge_and_barrier<T: Real>(
    s: &CastagnaFullVannaVolgaHedgeSpec<T>,
) -> CastagnaFullVannaVolgaHedgeReport<T> {
    try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(s)
        .expect("valid, nonsingular FX vanna-volga hedge")
}

/// Checked vanna-volga hedge; singular Greek systems are not priced.
pub fn try_evaluate_castagna_full_vanna_volga_hedge_and_barrier<T: Real>(
    s: &CastagnaFullVannaVolgaHedgeSpec<T>,
) -> Result<CastagnaFullVannaVolgaHedgeReport<T>, &'static str> {
    if [s.spot, s.target_strike, s.knockout_barrier]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
        || [
            s.r_dom,
            s.r_for,
            s.expiry,
            s.atm_vol,
            s.rr_25d,
            s.bf_25d,
            s.unwind_attenuation_factor,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
    {
        return Err("invalid FX vanna-volga inputs");
    }
    let t = s.expiry.max_val(T::from_f64(1e-12));
    let st = t.sqrt();
    let f = s.spot * ((s.r_dom - s.r_for) * t).exp();
    let v1 = (s.atm_vol + s.bf_25d - T::from_f64(0.5) * s.rr_25d).max_val(T::from_f64(1e-8));
    let v2 = s.atm_vol.max_val(T::from_f64(1e-8));
    let v3 = (s.atm_vol + s.bf_25d + T::from_f64(0.5) * s.rr_25d).max_val(T::from_f64(1e-8));
    let v2_st = v2 * st;
    let half_v2_sq_t = T::from_f64(0.5) * v2 * v2 * t;
    let df_for = (-s.r_for * t).exp();
    let q25 = (T::from_f64(0.25) * (s.r_for * t).exp()).min_val(T::from_f64(0.499));
    let alpha = -inv_norm_cdf(q25);
    let k2 = f * half_v2_sq_t.exp();
    let k1 = f * (-alpha * v1 * st + T::from_f64(0.5) * v1 * v1 * t).exp();
    let k3 = f * (alpha * v3 * st + T::from_f64(0.5) * v3 * v3 * t).exp();
    let greeks = |k: T| {
        let d1 = ((f / k).ln() + half_v2_sq_t) / v2_st;
        let d2 = d1 - v2_st;
        let vg = s.spot * df_for * d1.norm_pdf() * st;
        (vg, -vg * d2 / (s.spot * v2_st), vg * d1 * d2 / v2)
    };
    let g1 = greeks(k1);
    let g2 = greeks(k2);
    let g3 = greeks(k3);
    let gt = greeks(s.target_strike);
    let x = solve3_fx_checked([
        [g1.0, g2.0, g3.0, gt.0],
        [g1.1, g2.1, g3.1, gt.1],
        [g1.2, g2.2, g3.2, gt.2],
    ])
    .ok_or("singular or ill-conditioned FX vanna-volga hedge")?;
    let mut res = T::zero();
    for (vals, target_g) in [
        ([g1.0, g2.0, g3.0], gt.0),
        ([g1.1, g2.1, g3.1], gt.1),
        ([g1.2, g2.2, g3.2], gt.2),
    ] {
        let z = vals[0] * x[0] + vals[1] * x[1] + vals[2] * x[2] - target_g;
        res = res.max_val(z.abs());
    }
    let cbase = garman_kohlhagen_price(s.spot, s.target_strike, v2, t, s.r_dom, s.r_for, s.is_call);
    let dc1 = garman_kohlhagen_price(s.spot, k1, v1, t, s.r_dom, s.r_for, s.is_call)
        - garman_kohlhagen_price(s.spot, k1, v2, t, s.r_dom, s.r_for, s.is_call);
    let dc3 = garman_kohlhagen_price(s.spot, k3, v3, t, s.r_dom, s.r_for, s.is_call)
        - garman_kohlhagen_price(s.spot, k3, v2, t, s.r_dom, s.r_for, s.is_call);
    let bf = T::from_f64(0.5) * (dc3 + dc1);
    let rr = T::from_f64(0.5) * (dc3 - dc1);
    let rr_cost = (x[2] - x[0]) * rr;
    let bf_cost = (x[2] + x[0]) * bf;
    let smile = FxVannaVolgaSmile::new(
        s.spot,
        s.r_dom,
        s.r_for,
        t,
        FxSmileQuote {
            atm_vol: v2,
            rr_25d: s.rr_25d,
            bf_25d: s.bf_25d,
        },
    );
    let base_ko = smile.flat_knock_out(
        s.target_strike,
        s.knockout_barrier,
        v2,
        s.is_up_and_out,
        s.is_call,
    );
    let p_hit = smile.flat_one_touch(s.knockout_barrier, v2, s.is_up_and_out, false);
    let surv = (T::one() - p_hit).max_val(T::zero()).min_val(T::one());
    let abs_log_bk = (s.knockout_barrier / s.spot).ln().abs();
    let hit = (abs_log_bk / (v2 * st + abs_log_bk))
        .max_val(T::zero())
        .min_val(T::one());
    let ratio = T::one() / (T::one() + v2 * st / abs_log_bk.max_val(T::from_f64(1e-12)));
    let att = hit + (T::one() - hit) * ratio * s.unwind_attenuation_factor;
    let report = CastagnaFullVannaVolgaHedgeReport {
        pillar_strikes: [k1, k2, k3],
        exact_vv_hedge_weights: x,
        greek_matching_max_residual: res,
        vanilla_bs_base_price: cbase,
        vanna_risk_reversal_cost: rr_cost,
        volga_butterfly_cost: bf_cost,
        exact_vv_vanilla_price: cbase + rr_cost + bf_cost,
        barrier_survival_probability: surv,
        expected_conditional_hit_time_ratio: ratio,
        castagna_vv_knockout_price: (base_ko + att * (x[0] * dc1 + x[2] * dc3)).max_val(T::zero()),
    };
    if [
        report.greek_matching_max_residual,
        report.vanilla_bs_base_price,
        report.vanna_risk_reversal_cost,
        report.volga_butterfly_cost,
        report.exact_vv_vanilla_price,
        report.barrier_survival_probability,
        report.expected_conditional_hit_time_ratio,
        report.castagna_vv_knockout_price,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err("non-finite FX vanna-volga valuation");
    }
    Ok(report)
}
use ql_math::inv_norm_cdf;
use thiserror::Error;

pub mod tarf;
pub mod xccs;
pub use tarf::*;
pub use xccs::*;

#[derive(Debug, Error, Clone)]
pub enum FxError {
    #[error("invalid FX smile quote")]
    InvalidQuote,
}

#[derive(Copy, Clone, Debug)]
pub struct ClarkFxDeltaConventionSpec<T: Real = f64> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    pub expiry: T,
    pub atm_vol: T,
    pub rr_25d: T,
    pub market_strangle_25d: T,
    pub is_premium_included_delta: bool,
    pub is_forward_delta: bool,
    pub query_strike: T,
}
#[derive(Copy, Clone, Debug)]
pub struct ClarkFxSmileCalibrationReport<T: Real = f64> {
    pub k_atm_dns: T,
    pub k_25d_put_ms: T,
    pub k_25d_call_ms: T,
    pub k_25d_put_smile: T,
    pub k_25d_call_smile: T,
    pub calibrated_smile_bf_25d: T,
    pub strangle_convexity_spread: T,
    pub query_implied_vol: T,
    pub query_call_price: T,
    pub query_premium_adjusted_delta: T,
}
fn clark_invert_strike<T: Real>(
    f: T,
    sigma: T,
    t: T,
    w: T,
    target: T,
    is_call: bool,
    pa: bool,
) -> T {
    let df = (target / w)
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let st = sigma.max_val(T::from_f64(1e-8)) * t.max_val(T::from_f64(1e-12)).sqrt();
    let om = if is_call { 1.0 } else { -1.0 };
    let om_t = T::from_f64(om);
    let half_st2 = st * st * T::from_f64(0.5);
    let mut x = om_t * (-st * crate::inv_norm_cdf_real(df)) + half_st2;
    if pa {
        if is_call {
            x = x.max_val(-half_st2 + st + 0.05);
        }
        for _ in 0..10 {
            let d2 = (-x - half_st2) / st;
            let e = x.exp();
            let cdf = (om_t * d2).norm_cdf();
            let e_cdf = e * cdf;
            let g = e_cdf - df;
            let gp = e_cdf - om_t * e * d2.norm_pdf() / st;
            let gp_safe = if is_call {
                gp.min_val(T::from_f64(-1e-10))
            } else {
                gp.max_val(T::from_f64(1e-10))
            };
            x -= g / gp_safe;
        }
    }
    f * x.exp()
}
pub fn calibrate_clark_fx_delta_smile<T: Real>(
    s: &ClarkFxDeltaConventionSpec<T>,
) -> ClarkFxSmileCalibrationReport<T> {
    let f = s.spot * ((s.r_dom - s.r_for) * s.expiry).exp();
    let w = if s.is_forward_delta {
        T::one()
    } else {
        (-s.r_for * s.expiry).exp()
    };
    let st = s.atm_vol * s.atm_vol * s.expiry;
    let katm = f
        * (T::from_f64(if s.is_premium_included_delta {
            -0.5
        } else {
            0.5
        }) * st)
            .exp();
    let ms = s.atm_vol + s.market_strangle_25d;
    let kp = clark_invert_strike(
        f,
        ms,
        s.expiry,
        w,
        T::from_f64(0.25),
        false,
        s.is_premium_included_delta,
    );
    let kc = clark_invert_strike(
        f,
        ms,
        s.expiry,
        w,
        T::from_f64(0.25),
        true,
        s.is_premium_included_delta,
    );
    let rr = s.rr_25d;
    let bf = s.market_strangle_25d;
    let x2_atm = katm.ln();
    let kp_ln = kp.ln();
    let kc_ln = kc.ln();
    let target_ms = garman_kohlhagen_price(s.spot, kp, ms, s.expiry, s.r_dom, s.r_for, false)
        + garman_kohlhagen_price(s.spot, kc, ms, s.expiry, s.r_dom, s.r_for, true);
    let eval_smile_at_bf = |bfv: T| -> (T, T, T, T, T) {
        let vp = s.atm_vol + bfv - rr * 0.5;
        let vc = s.atm_vol + bfv + rr * 0.5;
        let kp2 = clark_invert_strike(
            f,
            vp,
            s.expiry,
            w,
            T::from_f64(0.25),
            false,
            s.is_premium_included_delta,
        );
        let kc2 = clark_invert_strike(
            f,
            vc,
            s.expiry,
            w,
            T::from_f64(0.25),
            true,
            s.is_premium_included_delta,
        );
        let x1 = kp2.ln();
        let x2 = x2_atm;
        let x3 = kc2.ln();
        let denom1 = (x2 - x1) * (x3 - x1);
        let denom2 = (x2 - x1) * (x3 - x2);
        let denom3 = (x3 - x1) * (x3 - x2);
        let vol_at = |x: T| {
            let a = (x2 - x) * (x3 - x) / denom1;
            let b = (x - x1) * (x3 - x) / denom2;
            let c = (x - x1) * (x - x2) / denom3;
            (a * vp + b * s.atm_vol + c * vc).max_val(T::from_f64(1e-8))
        };
        let value =
            garman_kohlhagen_price(s.spot, kp, vol_at(kp_ln), s.expiry, s.r_dom, s.r_for, false)
                + garman_kohlhagen_price(
                    s.spot,
                    kc,
                    vol_at(kc_ln),
                    s.expiry,
                    s.r_dom,
                    s.r_for,
                    true,
                );
        (value, vp, vc, kp2, kc2)
    };
    let mut bf_cal = bf;
    for _ in 0..6 {
        let (v, sp, sc, _, _) = eval_smile_at_bf(bf_cal);
        let vega_ms = garman_kohlhagen_vega(s.spot, kp, sp, s.expiry, s.r_dom, s.r_for)
            + garman_kohlhagen_vega(s.spot, kc, sc, s.expiry, s.r_dom, s.r_for);
        bf_cal -= (v - target_ms) / vega_ms.max_val(T::from_f64(1e-10));
    }
    let (_, sp_cal, sc_cal, kps, kcs) = eval_smile_at_bf(bf_cal);
    let x1 = kps.ln();
    let x2 = x2_atm;
    let x3 = kcs.ln();
    let qx = s.query_strike.ln();
    let l1 = (x2 - qx) * (x3 - qx) / ((x2 - x1) * (x3 - x1));
    let l2 = (qx - x1) * (x3 - qx) / ((x2 - x1) * (x3 - x2));
    let l3 = (qx - x1) * (qx - x2) / ((x3 - x1) * (x3 - x2));
    let qvol = (l1 * sp_cal + l2 * s.atm_vol + l3 * sc_cal).max_val(T::from_f64(1e-8));
    let price = garman_kohlhagen_price(
        s.spot,
        s.query_strike,
        qvol,
        s.expiry,
        s.r_dom,
        s.r_for,
        true,
    );
    let d = garman_kohlhagen_spot_delta(
        s.spot,
        s.query_strike,
        qvol,
        s.expiry,
        s.r_dom,
        s.r_for,
        true,
    );
    let delta_scale = if s.is_forward_delta {
        (s.r_for * s.expiry).exp()
    } else {
        T::one()
    };
    let scaled_delta = d * delta_scale;
    let pa_delta = if s.is_premium_included_delta {
        scaled_delta - price / s.spot.max_val(T::from_f64(1e-12)) * delta_scale
    } else {
        scaled_delta
    };
    ClarkFxSmileCalibrationReport {
        k_atm_dns: katm,
        k_25d_put_ms: kp,
        k_25d_call_ms: kc,
        k_25d_put_smile: kps,
        k_25d_call_smile: kcs,
        calibrated_smile_bf_25d: bf_cal,
        strangle_convexity_spread: bf - bf_cal,
        query_implied_vol: qvol,
        query_call_price: price,
        query_premium_adjusted_delta: pa_delta,
    }
}
#[inline]
pub fn garman_kohlhagen_price<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    r_dom: T,
    r_for: T,
    is_call: bool,
) -> T {
    if spot.val().is_nan()
        || strike.val().is_nan()
        || vol.val().is_nan()
        || expiry.val().is_nan()
        || r_dom.val().is_nan()
        || r_for.val().is_nan()
    {
        return T::from_f64(f64::NAN);
    }
    if expiry.val() <= 0. {
        return (if is_call {
            spot - strike
        } else {
            strike - spot
        })
        .max_val(T::zero());
    }
    let f = spot * ((r_dom - r_for) * expiry).exp();
    let df = (-r_dom * expiry).exp();
    if vol.val() <= 0. {
        let moneyness = f - strike;
        if vol.val() == 0.0
            && spot.val() > 0.0
            && strike.val() > 0.0
            && moneyness.val() == 0.0
            && !moneyness.has_nonzero_derivative_lanes()
        {
            // Fixed-ATM right-volatility jet, not a joint spot/vol Hessian.
            return vol * spot * (-r_for * expiry).exp() * (expiry / std::f64::consts::TAU).sqrt();
        }
        // With zero volatility the terminal spot is deterministic.  The
        // payoff is therefore evaluated at the forward and discounted at the
        // domestic rate; using max(spot - strike) * DF_for would incorrectly
        // ignore the carry over a positive expiry.
        return df * (if is_call { f - strike } else { strike - f }).max_val(T::zero());
    }
    let s = vol * expiry.sqrt();
    let d1 = ((f / strike).ln() + vol * vol * expiry * 0.5) / s;
    let d2 = d1 - s;
    let sign = if is_call { 1. } else { -1. };
    // The option orientation multiplies the whole Black payoff; the
    // notionals retain their signs to preserve put-call parity.
    let sign_t = T::from_f64(sign);
    df * sign_t * (f * (sign_t * d1).norm_cdf() - strike * (sign_t * d2).norm_cdf())
}
#[inline]
pub fn garman_kohlhagen_spot_delta<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    r_dom: T,
    r_for: T,
    is_call: bool,
) -> T {
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        let (moneyness, carry) = if expiry.val() <= 0.0 {
            (spot.val() - strike.val(), T::one())
        } else {
            let carry = (-r_for * expiry).exp();
            (
                (spot * carry - strike * (-r_dom * expiry).exp()).val(),
                carry,
            )
        };
        // The deterministic payoff has no classical delta at exact ATM.
        if moneyness == 0.0 {
            return T::from_f64(f64::NAN);
        }
        return if is_call {
            if moneyness > 0.0 { carry } else { T::zero() }
        } else if moneyness < 0.0 {
            -carry
        } else {
            T::zero()
        };
    }
    let f = spot * ((r_dom - r_for) * expiry).exp();
    let sign_t = T::from_f64(if is_call { 1.0 } else { -1.0 });
    let s = vol * expiry.sqrt();
    let d1 = ((f / strike).ln() + vol * vol * expiry * 0.5) / s;
    sign_t * (-r_for * expiry).exp() * (sign_t * d1).norm_cdf()
}
#[inline]
pub fn garman_kohlhagen_vega<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    r_dom: T,
    r_for: T,
) -> T {
    if expiry.val() <= 0.0 || vol.val() < 0.0 {
        return T::zero();
    }
    let f = spot * ((r_dom - r_for) * expiry).exp();
    if vol.val() == 0.0 {
        return if spot.val() > 0.0 && strike.val() > 0.0 && f.val() == strike.val() {
            spot * (-r_for * expiry).exp() * (expiry / std::f64::consts::TAU).sqrt()
        } else {
            T::zero()
        };
    }
    let sqrt_t = expiry.sqrt();
    let s = vol * sqrt_t;
    let d1 = ((f / strike).ln() + vol * vol * expiry * 0.5) / s;
    (-r_dom * expiry).exp() * f * d1.norm_pdf() * sqrt_t
}
/// Checked inverse normal with analytic, scale-separated first and second jets.
pub fn try_inv_norm_cdf_real<T: Real>(p: T) -> Result<T, ql_math::MathError> {
    if !p.all_lanes_finite() {
        return Err(ql_math::MathError::NonFiniteEvaluation);
    }
    ql_math::try_inv_norm_cdf_f64(p.val())?;
    Ok(inv_norm_cdf_real(p))
}

pub fn inv_norm_cdf_real<T: Real>(p: T) -> T {
    let value = p.val();
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return T::from_f64(inv_norm_cdf(value));
    }
    let root = ql_math::try_inv_norm_cdf_f64(value).expect("interior probability");
    let log_slope = root * root * 0.5 + std::f64::consts::TAU.ln() * 0.5;
    let scaled_exp = |log: f64, sign: f64| {
        let exponent = (log / std::f64::consts::LN_2).floor() as i64;
        ql_ad::ScaledJetCoeff::from_dd_exp2(
            sign * (log - exponent as f64 * std::f64::consts::LN_2).exp(),
            0.0,
            exponent,
        )
    };
    let slope = scaled_exp(log_slope, 1.0);
    let curvature = if root == 0.0 {
        ql_ad::ScaledJetCoeff::ZERO
    } else {
        scaled_exp(2.0 * log_slope + root.abs().ln(), root.signum())
    };
    T::lift_jet2(
        &[p],
        root,
        &ql_ad::Jet2Term {
            grad: [slope],
            hess: [[curvature]],
        },
    )
}
#[derive(Copy, Clone, Debug)]
pub struct FxSmileQuote<T: Real> {
    pub atm_vol: T,
    pub rr_25d: T,
    pub bf_25d: T,
}
impl<T: Real> FxSmileQuote<T> {
    pub fn vol_25d_put(&self) -> T {
        self.atm_vol + self.bf_25d - self.rr_25d * 0.5
    }
    pub fn vol_25d_call(&self) -> T {
        self.atm_vol + self.bf_25d + self.rr_25d * 0.5
    }
}
#[derive(Copy, Clone, Debug)]
pub struct FxVannaVolgaSmile<T: Real> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    pub expiry: T,
    pub quote: FxSmileQuote<T>,
    pub k1: T,
    pub k2: T,
    pub k3: T,
    pub sigma1: T,
    pub sigma2: T,
    pub sigma3: T,
}
impl<T: Real> FxVannaVolgaSmile<T> {
    pub fn new(spot: T, r_dom: T, r_for: T, expiry: T, quote: FxSmileQuote<T>) -> Self {
        let f = spot * ((r_dom - r_for) * expiry).exp();
        let sqrt_t = expiry.sqrt();
        let root = inv_norm_cdf_real(T::from_f64(0.25) * (r_for * expiry).exp());
        let s1 = quote.vol_25d_put();
        let s2 = quote.atm_vol;
        let s3 = quote.vol_25d_call();
        let k2 = f * (s2 * s2 * expiry * 0.5).exp();
        let k1 = f * (s1 * sqrt_t * root + s1 * s1 * expiry * 0.5).exp();
        let k3 = f * (-s3 * sqrt_t * root + s3 * s3 * expiry * 0.5).exp();
        Self {
            spot,
            r_dom,
            r_for,
            expiry,
            quote,
            k1,
            k2,
            k3,
            sigma1: s1,
            sigma2: s2,
            sigma3: s3,
        }
    }
    fn weights(&self, k: T) -> (T, T, T) {
        let x1 = self.k1.ln();
        let x2 = self.k2.ln();
        let x3 = self.k3.ln();
        let x = k.ln();
        let l1 = (x2 - x) * (x3 - x) / ((x2 - x1) * (x3 - x1));
        let l2 = (x - x1) * (x3 - x) / ((x2 - x1) * (x3 - x2));
        let l3 = (x - x1) * (x - x2) / ((x3 - x1) * (x3 - x2));
        (l1, l2, l3)
    }
    pub fn implied_vol_first_order(&self, k: T) -> T {
        let (a, b, c) = self.weights(k);
        a * self.sigma1 + b * self.sigma2 + c * self.sigma3
    }
    pub fn implied_vol(&self, k: T) -> T {
        let (l1, l2, l3) = self.weights(k);
        let first = l1 * self.sigma1 + l2 * self.sigma2 + l3 * self.sigma3;
        let forward = self.spot * ((self.r_dom - self.r_for) * self.expiry).exp();
        let sqrt_t = self.expiry.sqrt();
        let half_s2_sq_t = self.sigma2 * self.sigma2 * self.expiry * T::from_f64(0.5);
        let d12 = |strike: T, sigma: T| {
            let s = sigma * sqrt_t;
            let d1 = ((forward / strike).ln() + half_s2_sq_t) / s;
            (d1, d1 - s)
        };
        let (d1, d2) = d12(k, self.sigma2);
        // Castagna--Mercurio's second-order correction is expressed in
        // vega/volga units at the ATM volatility.  Using the pillar
        // volatilities here breaks the exact interpolation property and
        // requires non-differentiable special cases at the pillars.
        let (d1p, d2p) = d12(self.k1, self.sigma2);
        let (d1c, d2c) = d12(self.k3, self.sigma2);
        let dprod = d1 * d2;
        let ds1 = self.sigma1 - self.sigma2;
        let ds3 = self.sigma3 - self.sigma2;
        let d2corr = l1 * d1p * d2p * (ds1 * ds1) + l3 * d1c * d2c * (ds3 * ds3);
        let num = self.sigma2 * (first - self.sigma2) * 2.0 + d2corr;
        // Rationalising the Castagna--Mercurio root removes the removable
        // singularity at d1*d2=0 while retaining all AD lanes.
        let rad = (self.sigma2 * self.sigma2 + dprod * num)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        self.sigma2 + num / (self.sigma2 + rad)
    }
    pub fn price_vanna_volga(&self, k: T, is_call: bool) -> T {
        let base = garman_kohlhagen_price(
            self.spot,
            k,
            self.sigma2,
            self.expiry,
            self.r_dom,
            self.r_for,
            is_call,
        );
        let (a, _, c) = self.weights(k);
        let v = garman_kohlhagen_vega(
            self.spot,
            k,
            self.sigma2,
            self.expiry,
            self.r_dom,
            self.r_for,
        );
        let v1 = garman_kohlhagen_vega(
            self.spot,
            self.k1,
            self.sigma2,
            self.expiry,
            self.r_dom,
            self.r_for,
        );
        let v3 = garman_kohlhagen_vega(
            self.spot,
            self.k3,
            self.sigma2,
            self.expiry,
            self.r_dom,
            self.r_for,
        );
        base + v / v1
            * a
            * (garman_kohlhagen_price(
                self.spot,
                self.k1,
                self.sigma1,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            ) - garman_kohlhagen_price(
                self.spot,
                self.k1,
                self.sigma2,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            ))
            + v / v3
                * c
                * (garman_kohlhagen_price(
                    self.spot,
                    self.k3,
                    self.sigma3,
                    self.expiry,
                    self.r_dom,
                    self.r_for,
                    is_call,
                ) - garman_kohlhagen_price(
                    self.spot,
                    self.k3,
                    self.sigma2,
                    self.expiry,
                    self.r_dom,
                    self.r_for,
                    is_call,
                ))
    }

    pub fn implied_vol_and_strike_slope(&self, k: T) -> (T, T) {
        let h = T::from_f64(1e-5) * k.max_val(T::from_f64(1e-4));
        let x1 = self.k1.ln();
        let x2 = self.k2.ln();
        let x3 = self.k3.ln();
        let denom1 = (x2 - x1) * (x3 - x1);
        let denom2 = (x2 - x1) * (x3 - x2);
        let denom3 = (x3 - x1) * (x3 - x2);
        let forward = self.spot * ((self.r_dom - self.r_for) * self.expiry).exp();
        let sqrt_t = self.expiry.sqrt();
        let half_s2_sq_t = self.sigma2 * self.sigma2 * self.expiry * T::from_f64(0.5);
        let s2 = self.sigma2 * sqrt_t;
        let d1p = ((forward / self.k1).ln() + half_s2_sq_t) / s2;
        let d2p = d1p - s2;
        let d1c = ((forward / self.k3).ln() + half_s2_sq_t) / s2;
        let d2c = d1c - s2;
        let ds1 = self.sigma1 - self.sigma2;
        let ds3 = self.sigma3 - self.sigma2;
        let d1p_d2p_ds1_sq = d1p * d2p * (ds1 * ds1);
        let d1c_d2c_ds3_sq = d1c * d2c * (ds3 * ds3);
        let s2_sq = self.sigma2 * self.sigma2;
        let implied_at = |strike: T| {
            let x = strike.ln();
            let l1 = (x2 - x) * (x3 - x) / denom1;
            let l2 = (x - x1) * (x3 - x) / denom2;
            let l3 = (x - x1) * (x - x2) / denom3;
            let first = l1 * self.sigma1 + l2 * self.sigma2 + l3 * self.sigma3;
            let d1 = ((forward / strike).ln() + half_s2_sq_t) / s2;
            let dprod = d1 * (d1 - s2);
            let d2corr = l1 * d1p_d2p_ds1_sq + l3 * d1c_d2c_ds3_sq;
            let num = self.sigma2 * (first - self.sigma2) * 2.0 + d2corr;
            let rad = (s2_sq + dprod * num).max_val(T::from_f64(1e-16)).sqrt();
            self.sigma2 + num / (self.sigma2 + rad)
        };
        let sig = implied_at(k);
        let slope = (implied_at(k + h) - implied_at(k - h)) / (h * 2.0);
        (sig, slope)
    }
    pub fn price_digital_cash_dom(&self, strike: T, is_call: bool) -> T {
        let (sig, dsig) = self.implied_vol_and_strike_slope(strike);
        let st = sig * self.expiry.sqrt();
        let df_dom = (-self.r_dom * self.expiry).exp();
        if st.val() <= 1e-14 {
            return df_dom
                * if is_call {
                    T::from_f64((self.spot.val() > strike.val()) as i32 as f64)
                } else {
                    T::from_f64((self.spot.val() <= strike.val()) as i32 as f64)
                };
        }
        let f = self.spot * ((self.r_dom - self.r_for) * self.expiry).exp();
        let d1 = ((f / strike).ln() + sig * sig * self.expiry * 0.5) / st;
        let d2 = d1 - st;
        let base = df_dom * d2.norm_cdf();
        let v = garman_kohlhagen_vega(self.spot, strike, sig, self.expiry, self.r_dom, self.r_for);
        let call = (base - v * dsig).max_val(T::zero());
        if is_call { call } else { df_dom - call }
    }
    fn flat_one_touch(&self, barrier: T, sig: T, is_up_and_in: bool, rebate_at_expiry: bool) -> T {
        let df = (-self.r_dom * self.expiry).exp();
        if (is_up_and_in && self.spot.val() >= barrier.val())
            || (!is_up_and_in && self.spot.val() <= barrier.val())
        {
            return if rebate_at_expiry { df } else { T::one() };
        }
        let sv = sig.max_val(T::from_f64(1e-8));
        let st = sv * self.expiry.max_val(T::from_f64(1e-12)).sqrt();
        let sv2 = sv * sv;
        let b_over_s = barrier / self.spot;
        let log_b_over_s = b_over_s.ln();
        let mu = (self.r_dom - self.r_for - sv2 * 0.5) / sv2;
        let mu_plus_1_st = (mu + 1.0) * st;
        let eta = if is_up_and_in { -1.0 } else { 1.0 };
        let eta_t = T::from_f64(eta);
        if rebate_at_expiry {
            let x2 = -log_b_over_s / st + mu_plus_1_st;
            let y2 = log_b_over_s / st + mu_plus_1_st;
            df * ((-eta_t * (x2 - st)).norm_cdf()
                + b_over_s.pow(mu * 2.0) * (eta_t * (y2 - st)).norm_cdf())
        } else {
            let lam = (mu * mu + self.r_dom * 2.0 / sv2).max_val(T::zero()).sqrt();
            let z = log_b_over_s / st + lam * st;
            b_over_s.pow(mu + lam) * (eta_t * z).norm_cdf()
                + b_over_s.pow(mu - lam) * (eta_t * (z - lam * st * 2.0)).norm_cdf()
        }
    }
    pub fn price_one_touch(&self, barrier: T, is_up_and_in: bool, rebate_at_expiry: bool) -> T {
        let sig = self.sigma2.max_val(T::from_f64(1e-8));
        let base = self.flat_one_touch(barrier, sig, is_up_and_in, rebate_at_expiry);
        let hit = if rebate_at_expiry {
            self.flat_one_touch(barrier, sig, is_up_and_in, false)
        } else {
            base
        };
        let surv = (T::one() - hit).max_val(T::zero());
        let sm = self.implied_vol(barrier).max_val(T::from_f64(1e-8));
        let smile = self.flat_one_touch(barrier, sm, is_up_and_in, rebate_at_expiry);
        (base + surv * (smile - base)).max_val(T::zero())
    }
    fn flat_double_no_touch(&self, lower: T, upper: T, sig: T) -> T {
        if lower.val() >= upper.val()
            || self.spot.val() <= lower.val()
            || self.spot.val() >= upper.val()
        {
            return T::zero();
        }
        let sv = sig.max_val(T::from_f64(1e-8));
        let st = sv * self.expiry.max_val(T::from_f64(1e-12)).sqrt();
        let x0 = (self.spot / lower).ln();
        let w = (upper / lower).ln();
        let nu = self.r_dom - self.r_for - sv * sv * 0.5;
        let inv_sv2 = T::one() / (sv * sv);
        let inv_st = T::one() / st;
        let nu_exp = nu * self.expiry;
        let two_x0 = x0 * 2.0;
        let mut sum = T::zero();
        for n in -4..=4 {
            let nf = n as f64;
            let sh = w * (2.0 * nf);
            let e1 = (nu * sh * inv_sv2).min_val(T::from_f64(50.0)).exp();
            let p1 = ((w - x0 - sh - nu_exp) * inv_st).norm_cdf()
                - ((-x0 - sh - nu_exp) * inv_st).norm_cdf();
            let e2 = (nu * (sh - two_x0) * inv_sv2)
                .min_val(T::from_f64(50.0))
                .exp();
            let p2 = ((w + x0 - sh - nu_exp) * inv_st).norm_cdf()
                - ((x0 - sh - nu_exp) * inv_st).norm_cdf();
            sum += e1 * p1 - e2 * p2;
        }
        ((-self.r_dom * self.expiry).exp() * sum).max_val(T::zero())
    }
    pub fn price_double_no_touch(&self, lower: T, upper: T) -> T {
        if lower.val() >= upper.val()
            || self.spot.val() <= lower.val()
            || self.spot.val() >= upper.val()
        {
            return T::zero();
        }
        let sig = self.sigma2.max_val(T::from_f64(1e-8));
        let base = self.flat_double_no_touch(lower, upper, sig);
        let sm = (self.implied_vol(lower) + self.implied_vol(upper)) * 0.5;
        let surv = (base * (self.r_dom * self.expiry).exp())
            .max_val(T::zero())
            .min_val(T::one());
        let eff = (sig + surv * (sm - sig)).max_val(T::from_f64(1e-8));
        self.flat_double_no_touch(lower, upper, eff)
    }
    fn flat_knock_out(
        &self,
        strike: T,
        barrier: T,
        sig: T,
        is_up_and_out: bool,
        is_call: bool,
    ) -> T {
        if (is_up_and_out && self.spot.val() >= barrier.val())
            || (!is_up_and_out && self.spot.val() <= barrier.val())
        {
            return T::zero();
        }
        let sv = sig.max_val(T::from_f64(1e-8));
        let st = sv * self.expiry.max_val(T::from_f64(1e-12)).sqrt();
        let sv2 = sv * sv;
        let mu = (self.r_dom - self.r_for - sv2 * 0.5) / sv2;
        let b_over_s = barrier / self.spot;
        let log_b_over_s = b_over_s.ln();
        let mu_plus_1_st = (mu + 1.0) * st;
        let phi = if is_call { 1.0 } else { -1.0 };
        let eta = if is_up_and_out { -1.0 } else { 1.0 };
        let phi_t = T::from_f64(phi);
        let eta_t = T::from_f64(eta);
        let dfd = (-self.r_dom * self.expiry).exp();
        let dff = (-self.r_for * self.expiry).exp();
        let spot_leg = phi_t * self.spot * dff;
        let strike_leg = phi_t * strike * dfd;
        let x1 = (self.spot / strike).ln() / st + mu_plus_1_st;
        let x2 = -log_b_over_s / st + mu_plus_1_st;
        let y1 = (barrier * barrier / (self.spot * strike)).ln() / st + mu_plus_1_st;
        let y2 = log_b_over_s / st + mu_plus_1_st;
        let hs = b_over_s.pow(mu * 2.0);
        let hs2 = hs * b_over_s * b_over_s;
        let a = spot_leg * (phi_t * x1).norm_cdf() - strike_leg * (phi_t * (x1 - st)).norm_cdf();
        let b = spot_leg * (phi_t * x2).norm_cdf() - strike_leg * (phi_t * (x2 - st)).norm_cdf();
        let c = spot_leg * hs2 * (eta_t * y1).norm_cdf()
            - strike_leg * hs * (eta_t * (y1 - st)).norm_cdf();
        let d = spot_leg * hs2 * (eta_t * y2).norm_cdf()
            - strike_leg * hs * (eta_t * (y2 - st)).norm_cdf();
        let val = match (is_up_and_out, is_call, strike.val() > barrier.val()) {
            (false, true, true) => a - c,
            (false, true, false) => b - d,
            (true, true, true) => T::zero(),
            (true, true, false) => a - b + c - d,
            (false, false, true) => a - b + c - d,
            (false, false, false) => T::zero(),
            (true, false, true) => b - d,
            (true, false, false) => a - c,
        };
        val.max_val(T::zero())
    }
    pub fn price_knock_out_barrier(
        &self,
        strike: T,
        barrier: T,
        is_up_and_out: bool,
        is_call: bool,
    ) -> T {
        if (is_up_and_out && self.spot.val() >= barrier.val())
            || (!is_up_and_out && self.spot.val() <= barrier.val())
        {
            return T::zero();
        }
        let sig = self.sigma2.max_val(T::from_f64(1e-8));
        let base = self.flat_knock_out(strike, barrier, sig, is_up_and_out, is_call);
        let hit = self.flat_one_touch(barrier, sig, is_up_and_out, false);
        let surv = (T::one() - hit).max_val(T::zero());
        let sm = self.implied_vol(strike).max_val(T::from_f64(1e-8));
        let smile = self.flat_knock_out(strike, barrier, sm, is_up_and_out, is_call);
        (base + surv * (smile - base)).max_val(T::zero())
    }
}

pub fn price_fx_double_no_touch<T: Real>(
    spot: T,
    lower: T,
    upper: T,
    vol: T,
    expiry: T,
    r_dom: T,
    r_for: T,
) -> T {
    let quote = FxSmileQuote {
        atm_vol: vol,
        rr_25d: T::zero(),
        bf_25d: T::zero(),
    };
    let smile = FxVannaVolgaSmile::new(spot, r_dom, r_for, expiry, quote);
    smile.price_double_no_touch(lower, upper)
}

#[derive(Copy, Clone, Debug)]
pub struct FxKikoOptionSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub lower_barrier: T,
    pub upper_barrier: T,
    pub vol: T,
    pub expiry: T,
    pub r_dom: T,
    pub r_for: T,
    pub is_call: bool,
    pub lower_is_ko_upper_is_ki: bool,
}

pub fn price_fx_kiko_option<T: Real>(s: &FxKikoOptionSpec<T>) -> T {
    let quote = FxSmileQuote {
        atm_vol: s.vol,
        rr_25d: T::zero(),
        bf_25d: T::zero(),
    };
    let smile = FxVannaVolgaSmile::new(s.spot, s.r_dom, s.r_for, s.expiry, quote);
    let do_l = smile.price_knock_out_barrier(s.strike, s.lower_barrier, false, s.is_call);
    let uo_u = smile.price_knock_out_barrier(s.strike, s.upper_barrier, true, s.is_call);
    let van = garman_kohlhagen_price(
        s.spot, s.strike, s.vol, s.expiry, s.r_dom, s.r_for, s.is_call,
    )
    .max_val(T::from_f64(1e-12));
    // Double-knock-out (DKO) via Ikeda-Kunitomo survival probability reflection product
    let dnt_prob = (price_fx_double_no_touch(
        s.spot,
        s.lower_barrier,
        s.upper_barrier,
        s.vol,
        s.expiry,
        s.r_dom,
        s.r_for,
    ) * (s.r_dom * s.expiry).exp())
    .max_val(T::zero())
    .min_val(T::one());
    let single_ko_min = do_l.min_val(uo_u);
    let dko = (do_l * uo_u / van * (T::from_f64(0.5) + dnt_prob * 0.5))
        .min_val(single_ko_min)
        .max_val(T::zero());
    if s.lower_is_ko_upper_is_ki {
        (do_l - dko).max_val(T::zero())
    } else {
        (uo_u - dko).max_val(T::zero())
    }
}

#[derive(Copy, Clone, Debug)]
pub struct FxWindowBarrierSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    pub vol: T,
    pub expiry: T,
    pub r_dom: T,
    pub r_for: T,
    pub window_start: T,
    pub window_end: T,
    pub is_up_and_out: bool,
    pub is_call: bool,
}

pub fn price_fx_window_barrier_option<T: Real>(s: &FxWindowBarrierSpec<T>) -> T {
    let t_exp = s.expiry.max_val(T::from_f64(1e-12));
    let van = garman_kohlhagen_price(s.spot, s.strike, s.vol, t_exp, s.r_dom, s.r_for, s.is_call);
    let q = FxSmileQuote {
        atm_vol: s.vol,
        rr_25d: T::zero(),
        bf_25d: T::zero(),
    };
    let smile = FxVannaVolgaSmile::new(s.spot, s.r_dom, s.r_for, t_exp, q);
    let full = smile.price_knock_out_barrier(s.strike, s.barrier, s.is_up_and_out, s.is_call);
    let t1 = s.window_start.max_val(T::zero()).min_val(t_exp);
    let t2 = s.window_end.max_val(t1).min_val(t_exp);
    let w = (t2 - t1) / t_exp;
    // Heynen & Kat (1994) terminal-to-window correlation \rho_w = \sqrt{t_2 / T}
    let rho_w = (t2 / t_exp).max_val(T::zero()).sqrt();
    let w_eff = w * (T::from_f64(0.5) * (T::one() + rho_w));
    van + (full - van) * w_eff
}

#[derive(Clone, Debug)]
pub struct PrdcNoteSpec<T: Real = f64> {
    pub notional: T,
    pub spot_fx: T,
    pub r_dom: T,
    pub r_for: T,
    pub a_dom: T,
    pub sigma_dom: T,
    pub a_for: T,
    pub sigma_for: T,
    pub sigma_fx: T,
    pub rho_fx_dom: T,
    pub rho_fx_for: T,
    pub rho_dom_for: T,
    pub coupon_times: Vec<f64>,
    pub foreign_gearing: T,
    pub domestic_gearing: T,
    pub coupon_cap: T,
    pub fx_knockout_barrier: Option<T>,
}

#[derive(Copy, Clone, Debug)]
pub struct PrdcValuation<T: Real> {
    pub npv: T,
    pub survival_probability: T,
    pub expected_coupon_pv: T,
}

// Compile-time Maclaurin coefficients; no factorial work in the hot paths.
const INV_FACTORIAL: [f64; 27] = {
    let mut c = [1.0; 27];
    let mut n = 2;
    while n < c.len() {
        c[n] = c[n - 1] / n as f64;
        n += 1;
    }
    c
};
const DECAY_RATIO_COEFFS: [f64; 25] = {
    let mut c = [1.0; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 1) as f64;
        n += 1;
    }
    c
};

fn lift_series<T: Real>(x: T, value: f64, coefficients: &[f64]) -> T {
    let second_order = T::needs_second_order();
    if !second_order && !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let (mut first, mut second) = (0.0, 0.0);
    for n in (1..coefficients.len()).rev() {
        first = first * x.val() + n as f64 * coefficients[n];
        if second_order && n >= 2 {
            second = second * x.val() + (n * (n - 1)) as f64 * coefficients[n];
        }
    }
    if !second_order {
        T::from_f64(value) + (x - x.val()) * first
    } else {
        T::lift_jet2(
            &[x],
            value,
            &ql_ad::Jet2Term {
                grad: [ql_ad::ScaledJetCoeff::from_f64(first)],
                hess: [[ql_ad::ScaledJetCoeff::from_f64(second)]],
            },
        )
    }
}

fn lift_kernel2<T: Real>(
    x: T,
    y: T,
    scalar: fn(f64, f64) -> f64,
    first: fn(ql_ad::Dual<2>, ql_ad::Dual<2>) -> ql_ad::Dual<2>,
    second: fn(ql_ad::Dual2<2>, ql_ad::Dual2<2>) -> ql_ad::Dual2<2>,
) -> T {
    let (x0, y0) = (x.val(), y.val());
    let value = scalar(x0, y0);
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() && !y.has_nonzero_derivative_lanes() {
            return T::from_f64(value);
        }
        let jet = first(ql_ad::Dual::variable(x0, 0), ql_ad::Dual::variable(y0, 1));
        T::from_f64(value) + (x - x0) * jet.d[0] + (y - y0) * jet.d[1]
    } else {
        let jet = second(ql_ad::Dual2::variable(x0, 0), ql_ad::Dual2::variable(y0, 1));
        T::lift_jet2(
            &[x, y],
            value,
            &ql_ad::Jet2Term {
                grad: jet.d1.map(ql_ad::ScaledJetCoeff::from_f64),
                hess: jet.d2.map(|row| row.map(ql_ad::ScaledJetCoeff::from_f64)),
            },
        )
    }
}

// Carry the rounding residual through (a * (hi + lo) + b) / c. The
// downward recurrence otherwise accumulates more than a few ulps at x=32.
fn moment_step(a: f64, hi: f64, lo: f64, b: f64, c: f64) -> (f64, f64) {
    let product = a * hi;
    let sum = product + b;
    let z = sum - product;
    let error = (product - (sum - z)) + (b - z);
    let tail = a.mul_add(hi, -product) + a * lo + error;
    let q = sum / c;
    let r = ((-q).mul_add(c, sum) + tail) / c;
    let value = q + r;
    (value, (q - value) + r)
}

// M_m(x) = integral_0^1 w^m exp(-x*w) dw, |x| <= 32. Two extra
// moments give exact local derivatives M'_m = -M_(m+1), M''_m = M_(m+2).
fn exponential_moment_values(x: f64) -> [f64; 28] {
    let ex = (-x).exp();
    let mut moments = [0.0; 28];
    let split = if x < 0.0 { (-x) as usize } else { 0 }.min(27);
    if x < 0.0 {
        moments[0] = -(-x).exp_m1() / x;
        let mut lo = 0.0;
        for m in 1..=split {
            (moments[m], lo) = moment_step(m as f64, moments[m - 1], lo, -ex, x);
        }
        if split == 27 {
            return moments;
        }
    }
    // Expansion about w=1. Its 96-term relative tail at |x|=32 is <1e-33;
    // for negative x the upward/downward split keeps each recurrence stable.
    let (mut top, mut lo) = (1.0, 0.0);
    for k in (1..=96).rev() {
        let d = (28 + k) as f64;
        (top, lo) = moment_step(x, top, lo, d, d);
    }
    (moments[27], lo) = moment_step(ex, top, lo, 0.0, 28.0);
    let stop = if x < 0.0 { split + 1 } else { 0 };
    for m in (stop + 1..=27).rev() {
        (moments[m - 1], lo) = moment_step(x, moments[m], lo, ex, m as f64);
    }
    moments
}

fn local_moment_jets<T: Real>(x: T) -> [T; 26] {
    let moments = exponential_moment_values(x.val());
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return std::array::from_fn(|m| T::from_f64(moments[m]));
        }
        let dx = x - x.val();
        std::array::from_fn(|m| T::from_f64(moments[m]) - dx * moments[m + 1])
    } else {
        std::array::from_fn(|m| {
            T::lift_jet2(
                &[x],
                moments[m],
                &ql_ad::Jet2Term {
                    grad: [ql_ad::ScaledJetCoeff::from_f64(-moments[m + 1])],
                    hess: [[ql_ad::ScaledJetCoeff::from_f64(moments[m + 2])]],
                },
            )
        })
    }
}

// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
pub(crate) fn decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        // Retain the original scalar division/Horner order for the primal.
        let mut p = 1.0;
        for n in (2..=25).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p, &DECAY_RATIO_COEFFS)
    } else {
        -(-x).exp_m1() / x
    }
}
const DECAY_MOMENT2_COEFFS: [f64; 25] = {
    let mut c = [0.5; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 2) as f64;
        n += 1;
    }
    c
};
pub(crate) fn decay_moment2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut p = 1.0;
        for n in (3..=26).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p * 0.5, &DECAY_MOMENT2_COEFFS)
    } else {
        (T::one() + (-x).exp_m1() / x) / x
    }
}
fn exponential_moments<T: Real>(x: T) -> [T; 26] {
    if x.val().abs() <= 32.0 {
        return local_moment_jets(x);
    }
    let neg_exp = |w: T| {
        if w.val() > 1500.0 {
            T::zero()
        } else {
            (-w).exp()
        }
    };
    let ex = neg_exp(x);
    let mut moments = [T::zero(); 26];
    moments[0] = decay_ratio(x);
    for m in 1..moments.len() {
        moments[m] = (moments[m - 1] * m as f64 - ex) / x;
    }
    moments
}
fn integrated_b_product<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    let sum = if x.val().abs().min(y.val().abs()) <= 0.5 && x.val().abs().max(y.val().abs()) <= 32.0
    {
        lift_kernel2(x, y, b_product_kernel, b_product_kernel, b_product_kernel)
    } else {
        // Keep wide-seeded quotients in T outside the bounded local kernel.
        b_product_kernel(x, y)
    };
    sum * (t * t * t)
}
fn b_product_kernel<T: Real>(mut x: T, mut y: T) -> T {
    if x.val().abs() > y.val().abs() {
        std::mem::swap(&mut x, &mut y);
    }
    if y.val().abs() <= 0.5 {
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let mut row = T::zero();
            for q in (0..=24 - p).rev() {
                row = -y * row + INV_FACTORIAL[q + 1] / (p + q + 3) as f64;
            }
            sum = -x * sum + row * INV_FACTORIAL[p + 1];
        }
        sum
    } else if x.val().abs() <= 0.5 {
        let moments = exponential_moments(y);
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let coefficient = (T::from_f64(1.0 / (p + 2) as f64) - moments[p + 1]) / y;
            sum = -x * sum + coefficient * INV_FACTORIAL[p + 1];
        }
        sum
    } else {
        ((T::one() - decay_ratio(x) - decay_ratio(y) + decay_ratio(x + y)) / x) / y
    }
}

pub fn price_prdc_note_hybrid<T: Real>(s: &PrdcNoteSpec<T>) -> PrdcValuation<T> {
    if s.coupon_times.is_empty() || s.spot_fx.val() <= 0.0 {
        return PrdcValuation {
            npv: T::zero(),
            survival_probability: T::one(),
            expected_coupon_pv: T::zero(),
        };
    }
    let mut coupon_pv = T::zero();
    let mut surv = T::one();
    let mut prev_t = 0.0;
    let gf = s.foreign_gearing.max_val(T::from_f64(1e-8));
    let k1 = s.spot_fx * (s.domestic_gearing / gf);
    let k2 = s.spot_fx * ((s.domestic_gearing + s.coupon_cap) / gf);
    let sig_fx2 = s.sigma_fx * s.sigma_fx;
    let sig_dom2 = s.sigma_dom * s.sigma_dom;
    let sig_for2 = s.sigma_for * s.sigma_for;
    let two_rho_fx_dom = s.rho_fx_dom * 2.0;
    let two_rho_fx_for = s.rho_fx_for * 2.0;
    let two_rho_dom_for = s.rho_dom_for * 2.0;
    let cov_fx_dom = two_rho_fx_dom * s.sigma_fx * s.sigma_dom;
    let cov_fx_for = two_rho_fx_for * s.sigma_fx * s.sigma_for;
    let cov_dom_for = two_rho_dom_for * s.sigma_dom * s.sigma_for;
    let notional_gf_over_s = s.notional * (gf / s.spot_fx);
    for &tk in &s.coupon_times {
        if tk <= prev_t {
            continue;
        }
        let tau = tk - prev_t;
        let var_fx = sig_fx2 * tk
            + sig_dom2 * integrated_b_product(s.a_dom, s.a_dom, tk)
            + sig_for2 * integrated_b_product(s.a_for, s.a_for, tk)
            + cov_fx_dom * decay_moment2(s.a_dom * tk) * (tk * tk)
            - cov_fx_for * decay_moment2(s.a_for * tk) * (tk * tk)
            - cov_dom_for * integrated_b_product(s.a_dom, s.a_for, tk);
        let sig_eff = (var_fx.max_val(T::from_f64(1e-12)) / tk).sqrt();
        let sqrt_tk = tk.sqrt();
        let c1 = garman_kohlhagen_price(
            s.spot_fx,
            k1,
            sig_eff,
            T::from_f64(tk),
            s.r_dom,
            s.r_for,
            true,
        );
        let c2 = garman_kohlhagen_price(
            s.spot_fx,
            k2,
            sig_eff,
            T::from_f64(tk),
            s.r_dom,
            s.r_for,
            true,
        );
        let step_pv = notional_gf_over_s * tau * (c1 - c2).max_val(T::zero()) * surv;
        coupon_pv += step_pv;
        if let Some(h_ko) = s.fx_knockout_barrier {
            if h_ko.val() <= s.spot_fx.val() {
                surv = T::from_f64(1e-8);
            } else {
                let fwd_fx = s.spot_fx * ((s.r_dom - s.r_for) * tk).exp();
                let st = (sig_eff * sqrt_tk).max_val(T::from_f64(1e-8));
                let var_t = st * st;
                let h_eff = h_ko * (st * (tau / tk).sqrt() * 0.5826).exp();
                let b = (h_eff / s.spot_fx).ln();
                let mu_t = (fwd_fx / s.spot_fx).ln() - var_t * 0.5;
                let d1 = (b - mu_t) / st;
                let d2 = (-b - mu_t) / st;
                let exp_arg = (mu_t * b * 2.0 / var_t).min_val(T::from_f64(50.0));
                let p_no_hit = (d1.norm_cdf() - exp_arg.exp() * d2.norm_cdf())
                    .max_val(T::from_f64(1e-8))
                    .min_val(T::one());
                surv = surv.min_val(p_no_hit);
            }
        }
        prev_t = tk;
    }
    PrdcValuation {
        npv: coupon_pv,
        survival_probability: surv,
        expected_coupon_pv: coupon_pv,
    }
}

pub mod smile_and_vanna_volga;
pub use smile_and_vanna_volga::*;
pub mod barriers_and_prdc;
pub use barriers_and_prdc::*;

#[cfg(test)]
mod checked_vanna_volga_tests {
    use super::*;
    use ql_ad::Dual;

    fn spec() -> CastagnaFullVannaVolgaHedgeSpec {
        CastagnaFullVannaVolgaHedgeSpec {
            spot: 1.1,
            r_dom: 0.03,
            r_for: 0.0,
            expiry: 1.0,
            atm_vol: 0.2,
            rr_25d: -0.01,
            bf_25d: 0.005,
            target_strike: 1.15,
            knockout_barrier: 1.4,
            unwind_attenuation_factor: 0.5,
            is_up_and_out: true,
            is_call: true,
        }
    }

    #[test]
    fn row_equilibration_preserves_solution_and_dual_lanes() {
        let expected = [
            Dual::<1>::variable(1.0, 0),
            Dual::from_value(-2.0),
            Dual::from_value(0.5),
        ];
        let coefficients = [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]];
        let scales = [1e-120, 1e120, 1e-80];
        let mut system = [[Dual::from_value(0.0); 4]; 3];
        for (i, row) in system.iter_mut().enumerate() {
            for (j, value) in expected.iter().enumerate() {
                row[j] = Dual::from_value(coefficients[i][j] * scales[i]);
                row[3] += row[j] * *value;
            }
        }
        let result = solve3_fx_checked(system).unwrap();
        for (actual, expected) in result.iter().zip(expected) {
            assert!((actual.val - expected.val).abs() < 1e-14);
            assert!((actual.d[0] - expected.d[0]).abs() < 1e-14);
        }
    }

    #[test]
    fn checked_hedge_rejects_singular_systems_instead_of_returning_nan() {
        assert!(solve3_fx_checked([[0.0; 4]; 3]).is_none());
        assert!(
            solve3_fx_checked([
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 4.0, 6.0, 8.0],
                [0.0, 1.0, 1.0, 2.0],
            ])
            .is_none()
        );
        let mut s = spec();
        let alpha = -inv_norm_cdf(0.25_f64);
        let v3 = 0.5;
        let v1 = v3 + 2.0 * alpha;
        s.rr_25d = v3 - v1;
        s.bf_25d = 0.5 * (v1 + v3) - s.atm_vol;
        assert_eq!(
            try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).unwrap_err(),
            "singular or ill-conditioned FX vanna-volga hedge",
        );
        s = spec();
        s.spot = 0.0;
        assert!(try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).is_err());
        let checked = try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&spec()).unwrap();
        assert!(checked.greek_matching_max_residual < 1e-12);
        assert_eq!(
            checked.castagna_vv_knockout_price,
            evaluate_castagna_full_vanna_volga_hedge_and_barrier(&spec())
                .castagna_vv_knockout_price,
        );
    }
}

#[cfg(test)]
mod scalar_jet_tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope, TapeVar};

    fn close(actual: f64, expected: f64) {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 5e-13 * expected.abs().max(1e-300),
            "{actual:e} != {expected:e}"
        );
    }

    #[test]
    fn local_series_preserve_legacy_primals_and_curved_seeds() {
        for k in -1000..=1000 {
            let x = k as f64 / 2000.0;
            let mut ratio = 1.0;
            for n in (2..=25).rev() {
                ratio = 1.0 - x * ratio / n as f64;
            }
            assert_eq!(decay_ratio(x).to_bits(), ratio.to_bits());
            let mut moment = 1.0;
            for n in (3..=26).rev() {
                moment = 1.0 - x * moment / n as f64;
            }
            assert_eq!(decay_moment2(x).to_bits(), (moment * 0.5).to_bits());
        }
        for x in [-0.5, -0.125, 0.0, 0.125, 0.5] {
            let unit = decay_ratio(Dual2::<1>::variable(x, 0));
            let first = decay_ratio(Dual::<1>::variable(x, 0));
            assert_eq!(unit.val.to_bits(), decay_ratio(x).to_bits());
            assert_eq!(first.val.to_bits(), unit.val.to_bits());
            close(first.d[0], unit.d1[0]);
            let curved = decay_ratio(Dual2 {
                val: x,
                d1: [0.0],
                d2: [[1e300]],
            });
            close(curved.d2[0][0], unit.d1[0] * 1e300);
            let scaled = decay_ratio(Dual2 {
                val: x,
                d1: [1e150],
                d2: [[0.0]],
            });
            close(scaled.d2[0][0], unit.d2[0][0] * 1e300);
        }
    }

    fn kernel<T: Real>(x: T, y: T, _kind: usize) -> T {
        integrated_b_product(x, y, 1.0)
    }

    #[test]
    fn local_bivariate_jets_match_integrals_and_backend_primals() {
        // Independent 200-digit integrals: value, gradient, xx/xy/yy Hessian.
        for (kind, [x, y], expected) in [
            (
                0,
                [0.0, 0.0],
                [
                    0.3333333333333333,
                    -0.125,
                    -0.125,
                    0.06666666666666667,
                    0.05,
                    0.06666666666666667,
                ],
            ),
            (
                0,
                [0.25, -0.375],
                [
                    0.35114327639082904,
                    -0.12774868224786415,
                    -0.13877497964212732,
                    0.06700283268809935,
                    0.05381494169248341,
                    0.07624001101980897,
                ],
            ),
            (
                0,
                [0.125, 32.0],
                [
                    0.014963406336505993,
                    -0.004893741609078417,
                    -0.00046571021732913747,
                    0.002416696640991501,
                    0.00015284094286029904,
                    2.8929462590673365e-05,
                ],
            ),
            (
                0,
                [0.125, -32.0],
                [
                    70352496779.12737,
                    -33420874142.669083,
                    -66022444361.53072,
                    21405555071.779434,
                    31394845559.06741,
                    62092038695.07398,
                ],
            ),
            (
                0,
                [0.5, 0.5000000000000001],
                [
                    0.23297279071636548,
                    -0.07964588516439457,
                    -0.07964588516439457,
                    0.040183327342607926,
                    0.029103554363269907,
                    0.040183327342607926,
                ],
            ),
        ] {
            let value = kernel(x, y, kind);
            let first = kernel(Dual::<2>::variable(x, 0), Dual::variable(y, 1), kind);
            let second = kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), kind);
            assert_eq!(value.to_bits(), first.val.to_bits());
            assert_eq!(value.to_bits(), second.val.to_bits());
            for (a, b) in [
                second.val,
                second.d1[0],
                second.d1[1],
                second.d2[0][0],
                second.d2[0][1],
                second.d2[1][1],
            ]
            .into_iter()
            .zip(expected)
            {
                close(a, b);
            }
            for i in 0..2 {
                close(first.d[i], second.d1[i]);
            }
            for hessian in [false, true] {
                let _guard = if hessian {
                    TapeScope::guard_with_hessian()
                } else {
                    TapeScope::guard()
                };
                let inputs = TapeScope::with_active(|t| [t.input(x), t.input(y)]);
                let output: TapeVar = kernel(inputs[0], inputs[1], kind);
                assert_eq!(output.val.to_bits(), value.to_bits());
                let gradient = TapeScope::gradient_from(output);
                for i in 0..2 {
                    close(gradient.gradient(inputs[i]), second.d1[i]);
                }
                if hessian {
                    let (_, _, h) =
                        TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
                    for (a, b) in h.iter().flatten().zip(second.d2.iter().flatten()) {
                        close(*a, *b);
                    }
                }
            }
        }
    }

    #[test]
    fn local_lifts_and_large_argument_quotients_keep_extreme_seed_scale() {
        for kind in 0..1 {
            let unit = kernel(
                Dual2::<2>::variable(0.125, 0),
                Dual2::variable(0.375, 1),
                kind,
            );
            let curved = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [0.0],
                    d2: [[1e300]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [0.0],
                    d2: [[-2.5e299]],
                },
                kind,
            );
            close(curved.d2[0][0], (unit.d1[0] - 0.25 * unit.d1[1]) * 1e300);
            let scaled = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [1e150],
                    d2: [[0.0]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [-2.5e149],
                    d2: [[0.0]],
                },
                kind,
            );
            close(
                scaled.d2[0][0],
                (unit.d2[0][0] - 0.5 * unit.d2[0][1] + 0.0625 * unit.d2[1][1]) * 1e300,
            );
            for x in [0.0, 2.0] {
                let c = if kind == 0 {
                    if x == 0.0 {
                        0.5
                    } else {
                        (1.0 - decay_ratio(x)) / x
                    }
                } else {
                    decay_ratio(x)
                };
                let large = kernel(
                    Dual2::from_value(x),
                    Dual2 {
                        val: 1e150,
                        d1: [1e300],
                        d2: [[0.0]],
                    },
                    kind,
                );
                close(large.val, c * 1e-150);
                close(large.d1[0], -c);
                close(large.d2[0][0], 2.0 * c * 1e150);
            }
        }

        let large = Dual2 {
            val: 1e150,
            d1: [1e150],
            d2: [[1e300]],
        };
        let moment = decay_moment2(large);
        close(moment.val, 1e-150);
        close(moment.d1[0], -1e-150);
        close(moment.d2[0][0], -1.0);
        for (other, coefficient) in [(0.0, 0.5), (2.5, (1.0 - decay_ratio(2.5)) / 2.5)] {
            let product = integrated_b_product(large, Dual2::from_value(other), 1.0);
            close(product.val, coefficient * 1e-150);
            close(product.d1[0], -coefficient * 1e-150);
            close(product.d2[0][0], -coefficient);
        }
        let square = integrated_b_product(large, large, 1.0);
        close(square.val, 1e-300);
        close(square.d1[0], -2e-300);
        close(square.d2[0][0], -2e-150);
    }
}

pub mod lsv_tarf_cross;
pub use lsv_tarf_cross::*;
