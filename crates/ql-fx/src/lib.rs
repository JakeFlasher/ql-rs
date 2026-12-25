#![feature(portable_simd)]
use ql_ad::Real;
use ql_math::ou_moments::{decay_moment2, integrated_b_product};

pub mod black_delta;
pub use black_delta::*;
pub mod clark_strangle;
pub use clark_strangle::*;
pub mod currency_money;
pub use currency_money::*;
pub mod dated_delta_surface;
pub use dated_delta_surface::*;
pub mod dated_fx_forward;
pub use dated_fx_forward::*;
pub mod dated_xccy;
pub use dated_xccy::*;
pub mod dated_xccy_helper;
pub use dated_xccy_helper::*;
pub mod dated_xccy_fixed_float;
pub use dated_xccy_fixed_float::*;
pub mod dated_fx_reset;
pub use dated_fx_reset::*;
pub mod delta_smile_section;
pub use delta_smile_section::*;
pub mod fx_double_barrier;
pub use fx_double_barrier::*;
pub mod fx_first_exit;
pub use fx_first_exit::*;
pub mod fx_slv_tarf_adi;
pub use fx_slv_tarf_adi::*;
pub mod fx_triangle_local_corr;
pub use fx_triangle_local_corr::*;
pub mod lsv_tarf_cross;
pub use lsv_tarf_cross::*;
pub mod mtm_reset_xccy_kiko_and_vol_weight;
pub use mtm_reset_xccy_kiko_and_vol_weight::*;
pub mod sabr_fx_smile;
pub use sabr_fx_smile::*;
pub mod vv_barrier;
pub use vv_barrier::*;
use vv_barrier::{FlatOut, touched};
pub mod vv_double_barrier;
pub use vv_double_barrier::*;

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

// Keep the legacy fallback only for nonpositive quotes or extrapolations.
fn barrier_volatility<T: Real>(vol: T) -> T {
    if vol.val() <= 0. {
        T::from_f64(1e-8)
    } else {
        vol
    }
}

/// Checked vanna-volga hedge; singular Greek systems are not priced.
pub fn try_evaluate_castagna_full_vanna_volga_hedge_and_barrier<T: Real>(
    s: &CastagnaFullVannaVolgaHedgeSpec<T>,
) -> Result<CastagnaFullVannaVolgaHedgeReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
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
        let t = if s.expiry.val() <= 0. {
            T::from_f64(1e-12)
        } else {
            s.expiry
        };
        let st = t.sqrt();
        let f = s.spot * ((s.r_dom - s.r_for) * t).exp();
        let quote = FxSmileQuote {
            atm_vol: s.atm_vol,
            rr_25d: s.rr_25d,
            bf_25d: s.bf_25d,
        };
        let v1 = barrier_volatility(quote.vol_25d_put());
        let v2 = barrier_volatility(quote.atm_vol);
        let v3 = barrier_volatility(quote.vol_25d_call());
        let v2_st = v2 * st;
        let half_v2_sq_t = T::from_f64(0.5) * v2 * v2 * t;
        let df_for = (-s.r_for * t).exp();
        let q25 = (T::from_f64(0.25) * (s.r_for * t).exp()).min_val(T::from_f64(0.499));
        let alpha = -inv_norm_cdf(q25);
        let k2 = f * half_v2_sq_t.exp();
        let k1 = f * (-alpha * v1 * st + T::from_f64(0.5) * v1 * v1 * t).exp();
        let k3 = f * (alpha * v3 * st + T::from_f64(0.5) * v3 * v3 * t).exp();
        let greeks = |k: T| {
            let d1 = fx_d1(f, k, v2_st);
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
        let cbase =
            garman_kohlhagen_price(s.spot, s.target_strike, v2, t, s.r_dom, s.r_for, s.is_call);
        let dc1 = garman_kohlhagen_price(s.spot, k1, v1, t, s.r_dom, s.r_for, s.is_call)
            - garman_kohlhagen_price(s.spot, k1, v2, t, s.r_dom, s.r_for, s.is_call);
        let dc3 = garman_kohlhagen_price(s.spot, k3, v3, t, s.r_dom, s.r_for, s.is_call)
            - garman_kohlhagen_price(s.spot, k3, v2, t, s.r_dom, s.r_for, s.is_call);
        let bf = T::from_f64(0.5) * (dc3 + dc1);
        let rr = T::from_f64(0.5) * (dc3 - dc1);
        let rr_cost = (x[2] - x[0]) * rr;
        let bf_cost = (x[2] + x[0]) * bf;
        let flat = FlatOut {
            dd: (-s.r_dom * t).exp(),
            df: df_for,
            t,
            k: s.target_strike,
            h: s.knockout_barrier,
            up: s.is_up_and_out,
            call: s.is_call,
        };
        let (base_ko, surv) = flat
            .price_and_survival(s.spot, v2)
            .map_err(|_| "non-finite FX vanna-volga valuation")?;
        let hit = touched(s.spot, flat.h, flat.up);
        let ratio = if hit {
            T::zero()
        } else {
            let distance = black_delta::log_ratio(flat.h, s.spot).abs();
            distance / (v2_st + distance)
        };
        let knockout = if hit || flat.unreachable() {
            T::zero()
        } else {
            let att = ratio + (T::one() - ratio) * ratio * s.unwind_attenuation_factor;
            (base_ko + att * (x[0] * dc1 + x[2] * dc3)).max_val(T::zero())
        };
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
            castagna_vv_knockout_price: knockout,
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
    })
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
/// Compatibility wrapper. Use the checked form to distinguish inadmissible
/// market quotes and a failed fit. On failure no calibrated field is reported.
pub fn calibrate_clark_fx_delta_smile<T: Real>(
    s: &ClarkFxDeltaConventionSpec<T>,
) -> ClarkFxSmileCalibrationReport<T> {
    crate::clark_strangle::try_calibrate_clark_fx_delta_smile(s)
        .unwrap_or_else(|_| crate::clark_strangle::invalid_report())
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
    if spot.val() < 0. || strike.val() < 0. {
        return T::from_f64(f64::NAN);
    }
    ql_vol::black76_price(f, strike, vol, expiry, df, is_call)
}

fn fx_d1<T: Real>(forward: T, strike: T, total_vol: T) -> T {
    black_delta::log_ratio(forward, strike) / total_vol + total_vol * 0.5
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
            let forward = spot.val() * ((r_dom.val() - r_for.val()) * expiry.val()).exp();
            (forward - strike.val(), (-r_for * expiry).exp())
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
    let d1 = fx_d1(f, strike, vol * expiry.sqrt());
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
    let d1 = fx_d1(f, strike, vol * sqrt_t);
    (-r_dom * expiry).exp() * f * d1.norm_pdf() * sqrt_t
}
/// Checked inverse normal with analytic, scale-separated first and second jets.
pub fn try_inv_norm_cdf_real<T: Real>(p: T) -> Result<T, ql_math::MathError> {
    ql_math::try_inv_norm_cdf(p)
}

pub fn inv_norm_cdf_real<T: Real>(p: T) -> T {
    ql_math::inv_norm_cdf(p)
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
        let t = expiry.max_val(T::zero());
        let f = spot * ((r_dom - r_for) * t).exp();
        let sqrt_t = if expiry.val() <= 0.0 {
            T::zero()
        } else {
            t.sqrt()
        };
        let rf_t = r_for * t;
        let q25 = if rf_t.val() >= (0.49_f64 / 0.25_f64).ln() {
            // Long-dated / high foreign-rate regime where 25D spot delta approaches
            // or exceeds invertibility: fall back to forward-delta (0.25) convention.
            T::from_f64(0.25)
        } else if rf_t.val() < -4.0 {
            T::from_f64(0.01)
        } else {
            (T::from_f64(0.25) * rf_t.exp()).max_val(T::from_f64(0.01))
        };
        let root = inv_norm_cdf_real(q25);
        let s1 = quote.vol_25d_put();
        let s2 = quote.atm_vol;
        let s3 = quote.vol_25d_call();
        let k2 = f * (s2 * s2 * t * 0.5).exp();
        let k1 = f * (s1 * sqrt_t * root + s1 * s1 * t * 0.5).exp();
        let k3 = f * (-s3 * sqrt_t * root + s3 * s3 * t * 0.5).exp();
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
    fn has_degenerate_pillars(&self) -> bool {
        if self.expiry.val() <= 0.0
            || self.sigma2.val() <= 0.0
            || (self.sigma2.val() * self.expiry.val().sqrt()) <= 1e-15
            || self.k1.val() <= 0.0
            || self.k2.val() <= 0.0
            || self.k3.val() <= 0.0
            || !self.k1.val().is_finite()
            || !self.k2.val().is_finite()
            || !self.k3.val().is_finite()
        {
            return true;
        }
        let x1 = self.k1.val().ln();
        let x2 = self.k2.val().ln();
        let x3 = self.k3.val().ln();
        (x2 - x1).abs() <= 1e-14 || (x3 - x2).abs() <= 1e-14 || (x3 - x1).abs() <= 1e-14
    }
    fn can_interpolate(&self, k: T) -> bool {
        k.val().is_finite() && k.val() > 0. && !self.has_degenerate_pillars() && !self.flat_smile()
    }

    fn wing_weights(&self) -> impl Fn(T) -> (T, T) {
        let x1 = self.k1.ln();
        let x2 = self.k2.ln();
        let x3 = self.k3.ln();
        let d1 = (x2 - x1) * (x3 - x1);
        let d3 = (x3 - x1) * (x3 - x2);
        move |k| {
            let x = k.ln();
            ((x2 - x) * (x3 - x) / d1, (x - x1) * (x - x2) / d3)
        }
    }

    pub fn implied_vol_first_order(&self, k: T) -> T {
        if !self.can_interpolate(k) {
            return self.sigma2;
        }
        let (a, c) = self.wing_weights()(k);
        self.sigma2 + a * (self.sigma1 - self.sigma2) + c * (self.sigma3 - self.sigma2)
    }

    pub fn implied_vol(&self, k: T) -> T {
        self.implied_vol_and_strike_slope(k).0
    }
    pub fn price_vanna_volga(&self, k: T, is_call: bool) -> T {
        let price = |k, vol| {
            garman_kohlhagen_price(
                self.spot,
                k,
                vol,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            )
        };
        let base = price(k, self.sigma2);
        if !self.can_interpolate(k) {
            return base;
        }
        let vega = |k| {
            garman_kohlhagen_vega(
                self.spot,
                k,
                self.sigma2,
                self.expiry,
                self.r_dom,
                self.r_for,
            )
        };
        let (v, v1, v3) = (vega(k), vega(self.k1), vega(self.k3));
        if !v.val().is_finite()
            || !v1.val().is_finite()
            || !v3.val().is_finite()
            || v1.val() <= 1e-30
            || v3.val() <= 1e-30
        {
            return base;
        }
        let (a, c) = self.wing_weights()(k);
        base + v / v1 * a * (price(self.k1, self.sigma1) - price(self.k1, self.sigma2))
            + v / v3 * c * (price(self.k3, self.sigma3) - price(self.k3, self.sigma2))
    }

    pub fn implied_vol_and_strike_slope(&self, k: T) -> (T, T) {
        if !self.can_interpolate(k) {
            return (self.sigma2, T::zero());
        }
        // Scale-invariant log-strike differences and their exact d/d(ln K) derivatives.
        let dx1 = black_delta::log_ratio(k, self.k1);
        let dx2 = black_delta::log_ratio(k, self.k2);
        let dx3 = black_delta::log_ratio(k, self.k3);
        let d12 = black_delta::log_ratio(self.k2, self.k1);
        let d13 = black_delta::log_ratio(self.k3, self.k1);
        let d23 = black_delta::log_ratio(self.k3, self.k2);
        let den1 = d12 * d13;
        let den3 = d13 * d23;
        let l1 = (dx2 * dx3) / den1;
        let l3 = (dx1 * dx2) / den3;
        let dl1_dx = (dx2 + dx3) / den1;
        let dl3_dx = (dx1 + dx2) / den3;

        let forward = self.spot * ((self.r_dom - self.r_for) * self.expiry).exp();
        let st = self.sigma2 * self.expiry.sqrt();
        let dprod_at = |strike: T| {
            let d1 = fx_d1(forward, strike, st);
            d1 * (d1 - st)
        };
        let ds1 = self.sigma1 - self.sigma2;
        let ds3 = self.sigma3 - self.sigma2;
        let correction1 = dprod_at(self.k1) * (ds1 * ds1);
        let correction3 = dprod_at(self.k3) * (ds3 * ds3);

        let shift = l1 * ds1 + l3 * ds3;
        let dshift_dx = dl1_dx * ds1 + dl3_dx * ds3;
        let correction = l1 * correction1 + l3 * correction3;
        let dcorrection_dx = dl1_dx * correction1 + dl3_dx * correction3;
        let num = self.sigma2 * shift * 2.0 + correction;
        let dnum_dx = self.sigma2 * dshift_dx * 2.0 + dcorrection_dx;

        let d1_k = fx_d1(forward, k, st);
        let d2_k = d1_k - st;
        let p = d1_k * d2_k;
        let dp_dx = -(d1_k + d2_k) / st;

        let s2_sq = self.sigma2 * self.sigma2;
        let disc = s2_sq + p * num;
        let ddisc_dx = dp_dx * num + p * dnum_dx;
        let (rad, drad_dx) = if disc.val() <= 0.0 {
            (T::from_f64(1e-8), T::zero())
        } else {
            let r = disc.sqrt();
            (r, ddisc_dx / (r * 2.0))
        };
        let den = self.sigma2 + rad;
        let vol = self.sigma2 + num / den;
        let dvol_dx = (dnum_dx * den - num * drad_dx) / (den * den);
        (vol, dvol_dx / k)
    }
    pub fn price_digital_cash_dom(&self, strike: T, is_call: bool) -> T {
        let (sig, dsig) = self.implied_vol_and_strike_slope(strike);
        let df_dom = (-self.r_dom * self.expiry).exp();
        let f = self.spot * ((self.r_dom - self.r_for) * self.expiry).exp();
        let st = sig * self.expiry.sqrt();
        if st.val() <= 0. {
            return if (f.val() > strike.val()) == is_call {
                df_dom
            } else {
                T::zero()
            };
        }
        let d1 = fx_d1(f, strike, st);
        let d2 = d1 - st;
        let base = df_dom * d2.norm_cdf();
        let v = garman_kohlhagen_vega(self.spot, strike, sig, self.expiry, self.r_dom, self.r_for);
        let call = (base - v * dsig).max_val(T::zero()).min_val(df_dom);
        if is_call { call } else { df_dom - call }
    }
    // With no diffusion the spot follows a monotone exponential path.
    fn deterministic_hit_time(&self, barrier: T, up: bool) -> Option<T> {
        if touched(self.spot, barrier, up) {
            return Some(T::zero());
        }
        let carry = self.r_dom - self.r_for;
        let forward = self.spot * (carry * self.expiry).exp();
        (self.expiry.val() > 0. && touched(forward, barrier, up))
            .then(|| black_delta::log_ratio(barrier, self.spot) / carry)
    }
    fn flat_smile(&self) -> bool {
        [self.sigma1, self.sigma3].into_iter().all(|v| {
            v.val() == self.sigma2.val() && !(v - self.sigma2).has_nonzero_derivative_lanes()
        })
    }

    pub fn price_one_touch(&self, barrier: T, is_up_and_in: bool, rebate_at_expiry: bool) -> T {
        if self.expiry.val() <= 0.
            || self.sigma2.val() <= 0.
            || touched(self.spot, barrier, is_up_and_in)
        {
            return match self.deterministic_hit_time(barrier, is_up_and_in) {
                None => T::zero(),
                Some(t) => (-self.r_dom * if rebate_at_expiry { self.expiry } else { t }).exp(),
            };
        }
        let ld = -self.r_dom * self.expiry;
        let gap = black_delta::log_ratio(barrier, self.spot).abs();
        let eta = if is_up_and_in { -1. } else { 1. };
        let flat = |sig: T| {
            let sd = sig * self.expiry.sqrt();
            let drift = ((self.r_dom - self.r_for) * self.expiry - sd * sd * 0.5) * eta;
            fx_first_exit::flux(gap / sd, None, drift / sd, ld, (gap + drift) / sd)
        };
        let cash = |[p, at_hit]: [T; 2]| {
            if rebate_at_expiry {
                ld.exp() * p
            } else {
                at_hit
            }
        };
        let Ok(atm) = flat(self.sigma2) else {
            return T::from_f64(f64::NAN);
        };
        let base = cash(atm);
        if self.flat_smile() {
            return base;
        }
        let Ok(smile) = flat(barrier_volatility(self.implied_vol(barrier))) else {
            return T::from_f64(f64::NAN);
        };
        let surv = (T::one() - atm[0]).max_val(T::zero());
        (base + surv * (cash(smile) - base)).max_val(T::zero())
    }

    pub fn price_double_no_touch(&self, lower: T, upper: T) -> T {
        if lower.val() >= upper.val()
            || self.spot.val() <= lower.val()
            || self.spot.val() >= upper.val()
        {
            return T::zero();
        }
        let df = (-self.r_dom * self.expiry).exp();
        let carry = (self.r_dom - self.r_for) * self.expiry;
        if self.expiry.val() <= 0. || self.sigma2.val() <= 0. {
            let f = self.spot * carry.exp();
            return if f.val() <= lower.val() || f.val() >= upper.val() {
                T::zero()
            } else {
                df
            };
        }
        let survival = |vol: T| {
            fx_double_barrier::cash_probabilities(
                self.spot,
                lower,
                upper,
                vol * self.expiry.sqrt(),
                carry,
            )
            .map(|pair| pair[0])
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
        };
        let surv = survival(self.sigma2);
        if self.flat_smile() || !surv.all_lanes_finite() {
            return df * surv;
        }
        let sm = (self.implied_vol(lower) + self.implied_vol(upper)) * 0.5;
        let eff = barrier_volatility(self.sigma2 + surv * (sm - self.sigma2));
        df * survival(eff)
    }
    pub fn price_knock_out_barrier(
        &self,
        strike: T,
        barrier: T,
        is_up_and_out: bool,
        is_call: bool,
    ) -> T {
        if self.expiry.val() <= 0. || self.sigma2.val() <= 0. {
            if self
                .deterministic_hit_time(barrier, is_up_and_out)
                .is_some()
            {
                return T::zero();
            }
            return garman_kohlhagen_price(
                self.spot,
                strike,
                self.sigma2,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            );
        }
        let flat = FlatOut {
            dd: (-self.r_dom * self.expiry).exp(),
            df: (-self.r_for * self.expiry).exp(),
            t: self.expiry,
            k: strike,
            h: barrier,
            up: is_up_and_out,
            call: is_call,
        };
        if touched(self.spot, barrier, is_up_and_out) || flat.unreachable() {
            return T::zero();
        }
        let Ok((base, surv)) = flat.price_and_survival(self.spot, self.sigma2) else {
            return T::from_f64(f64::NAN);
        };
        if self.flat_smile() {
            return base;
        }
        let vol = barrier_volatility(self.implied_vol(strike));
        let Ok((smile, _)) = flat.price_and_survival(self.spot, vol) else {
            return T::from_f64(f64::NAN);
        };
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

/// Independent continuous triggers. Paths surviving the knockout pay only
/// if they have touched the other wall at least once by expiry.
pub fn price_fx_kiko_option<T: Real>(s: &FxKikoOptionSpec<T>) -> T {
    let up = !s.lower_is_ko_upper_is_ki;
    let (ko, ki) = if up {
        (s.upper_barrier, s.lower_barrier)
    } else {
        (s.lower_barrier, s.upper_barrier)
    };
    if touched(s.spot, ko, up) {
        return T::zero();
    }
    let knocked_in = touched(s.spot, ki, !up);
    if s.expiry.val() <= 0. || s.vol.val() <= 0. {
        let f = s.spot * ((s.r_dom - s.r_for) * s.expiry.max_val(T::zero())).exp();
        return if touched(f, ko, up) || (!knocked_in && !touched(f, ki, !up)) {
            T::zero()
        } else {
            garman_kohlhagen_price(
                s.spot, s.strike, s.vol, s.expiry, s.r_dom, s.r_for, s.is_call,
            )
        };
    }
    let out = FlatOut {
        dd: (-s.r_dom * s.expiry).exp(),
        df: (-s.r_for * s.expiry).exp(),
        t: s.expiry,
        k: s.strike,
        h: ko,
        up,
        call: s.is_call,
    };
    let Ok((single, _)) = out.price_and_survival(s.spot, s.vol) else {
        return T::from_f64(f64::NAN);
    };
    if knocked_in || out.unreachable() {
        return single;
    }
    let double = FxDoubleBarrier {
        side: if s.is_call {
            FxOptionSide::Call
        } else {
            FxOptionSide::Put
        },
        spot: s.spot,
        strike: s.strike,
        lower: s.lower_barrier,
        upper: s.upper_barrier,
        // Time-change to one year so the total deviation carries expiry risk.
        time: 1.,
        volatility: s.vol * s.expiry.sqrt(),
        domestic_df: out.dd,
        foreign_df: out.df,
        previously_touched: false,
    };
    match double.price() {
        Ok(v) => (single - v.knock_out).max_val(T::zero()),
        Err(_) => T::from_f64(f64::NAN),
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

/// A continuous zero-rebate knockout monitored over the clipped, inclusive
/// interval. A zero-width interval is one observation. Returns NaN if the
/// conditional valuation cannot be resolved.
pub fn price_fx_window_barrier_option<T: Real>(s: &FxWindowBarrierSpec<T>) -> T {
    ql_ad::TapeScope::rollback_on_err(|| {
        let t = s.expiry.max_val(T::zero());
        let start = s.window_start.max_val(T::zero()).min_val(t);
        let end = s.window_end.max_val(start).min_val(t);
        if start.val() == 0. && touched(s.spot, s.barrier, s.is_up_and_out) {
            return Ok(T::zero());
        }
        if end.val() == 0. || s.vol.val() <= 0. || s.spot.val() == 0. || s.barrier.val() <= 0. {
            let hit = |u: T| {
                touched(
                    s.spot * ((s.r_dom - s.r_for) * u).exp(),
                    s.barrier,
                    s.is_up_and_out,
                )
            };
            return Ok(if hit(start) || hit(end) {
                T::zero()
            } else {
                garman_kohlhagen_price(s.spot, s.strike, s.vol, t, s.r_dom, s.r_for, s.is_call)
            });
        }
        let flat = FlatOut {
            dd: (-s.r_dom * t).exp(),
            df: (-s.r_for * t).exp(),
            t,
            k: s.strike,
            h: s.barrier,
            up: s.is_up_and_out,
            call: s.is_call,
        };
        if end.val() == t.val() {
            if flat.unreachable() {
                return Ok(T::zero());
            }
            if start.val() == 0. {
                return flat.price_and_survival(s.spot, s.vol).map(|p| p.0);
            }
        }
        flat.window_price(s.spot, s.vol, start, end)
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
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

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PrdcError {
    #[error("invalid PRDC input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite PRDC output")]
    NonFiniteOutput,
}

fn prdc_eval_core<T: Real>(s: &PrdcNoteSpec<T>, include_principal: bool) -> PrdcValuation<T> {
    if let Some(h_ko) = s.fx_knockout_barrier
        && h_ko.val() <= s.spot_fx.val()
    {
        let principal = if include_principal {
            s.notional
        } else {
            T::zero()
        };
        return PrdcValuation {
            npv: principal,
            survival_probability: T::zero(),
            expected_coupon_pv: T::zero(),
        };
    }
    let mut coupon_pv = T::zero();
    let mut principal_pv = T::zero();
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
        let prev_surv = surv;
        let step_pv = if let Some(h_ko) = s.fx_knockout_barrier {
            // Exact single-barrier up-and-out call spread capped at H_KO so surviving paths
            // (S < H_KO) never receive impossible payoffs above the knockout barrier.
            let dd = (-s.r_dom * tk).exp();
            let df = (-s.r_for * tk).exp();
            let t_k = T::from_f64(tk);
            let flat1 = FlatOut {
                dd,
                df,
                t: t_k,
                k: k1,
                h: h_ko,
                up: true,
                call: true,
            };
            let flat2 = FlatOut {
                dd,
                df,
                t: t_k,
                k: k2,
                h: h_ko,
                up: true,
                call: true,
            };
            let Ok((uoc1, p_no_hit)) = flat1.price_and_survival(s.spot_fx, sig_eff) else {
                let nan = T::from_f64(f64::NAN);
                return PrdcValuation {
                    npv: nan,
                    survival_probability: nan,
                    expected_coupon_pv: nan,
                };
            };
            let uoc2 = if flat2.unreachable() {
                T::zero()
            } else {
                match flat2.price_and_survival(s.spot_fx, sig_eff) {
                    Ok((v, _)) => v,
                    Err(_) => {
                        let nan = T::from_f64(f64::NAN);
                        return PrdcValuation {
                            npv: nan,
                            survival_probability: nan,
                            expected_coupon_pv: nan,
                        };
                    }
                }
            };
            surv = surv.min_val(p_no_hit.max_val(T::zero()).min_val(T::one()));
            notional_gf_over_s * tau * (uoc1 - uoc2).max_val(T::zero())
        } else {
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
            notional_gf_over_s * tau * (c1 - c2).max_val(T::zero())
        };
        coupon_pv += step_pv;
        if include_principal {
            let ko_prob = prev_surv - surv;
            principal_pv += s.notional * (-s.r_dom * T::from_f64(tk)).exp() * ko_prob;
        }
        prev_t = tk;
    }
    if include_principal && prev_t > 0.0 {
        principal_pv += s.notional * (-s.r_dom * T::from_f64(prev_t)).exp() * surv;
    }
    PrdcValuation {
        npv: coupon_pv + principal_pv,
        survival_probability: surv,
        expected_coupon_pv: coupon_pv,
    }
}

/// Checked 3-factor hybrid PRDC note pricer with pre-coupon KO gating, optional
/// par principal redemption, and `ArenaTape` rollback on error.
pub fn try_price_prdc_note_hybrid<T: Real>(
    s: &PrdcNoteSpec<T>,
    include_principal: bool,
) -> Result<PrdcValuation<T>, PrdcError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let scalars_finite = [
            s.notional,
            s.spot_fx,
            s.r_dom,
            s.r_for,
            s.a_dom,
            s.sigma_dom,
            s.a_for,
            s.sigma_for,
            s.sigma_fx,
            s.rho_fx_dom,
            s.rho_fx_for,
            s.rho_dom_for,
            s.foreign_gearing,
            s.domestic_gearing,
            s.coupon_cap,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            && s.fx_knockout_barrier
                .is_none_or(|h| h.all_lanes_finite() && h.val() > 0.0);
        if !scalars_finite {
            return Err(PrdcError::InvalidInput(
                "PRDC parameters must have finite AD lanes and positive KO barrier",
            ));
        }
        if s.notional.val() < 0.0
            || s.spot_fx.val() <= 0.0
            || s.a_dom.val() < 0.0
            || s.a_for.val() < 0.0
            || s.sigma_dom.val() < 0.0
            || s.sigma_for.val() < 0.0
            || s.sigma_fx.val() < 0.0
            || s.foreign_gearing.val() <= 0.0
            || s.domestic_gearing.val() < 0.0
            || s.coupon_cap.val() < 0.0
        {
            return Err(PrdcError::InvalidInput(
                "PRDC requires positive spot_fx/foreign_gearing and non-negative notional/vols/mean-reversions/domestic_gearing/cap",
            ));
        }
        let (rsd, rsf, rdf) = (s.rho_fx_dom.val(), s.rho_fx_for.val(), s.rho_dom_for.val());
        let det = 1.0 + 2.0 * rsd * rsf * rdf - rsd * rsd - rsf * rsf - rdf * rdf;
        if rsd.abs() > 1.0 || rsf.abs() > 1.0 || rdf.abs() > 1.0 || det < -1e-12 {
            return Err(PrdcError::InvalidInput(
                "PRDC 3-factor correlation matrix must be positive semidefinite",
            ));
        }
        if s.coupon_times.is_empty()
            || s.coupon_times.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || s.coupon_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(PrdcError::InvalidInput(
                "coupon_times must be non-empty, finite, positive, and strictly increasing",
            ));
        }
        let val = prdc_eval_core(s, include_principal);
        if ![val.npv, val.survival_probability, val.expected_coupon_pv]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(PrdcError::NonFiniteOutput);
        }
        Ok(val)
    })
}

pub fn price_prdc_note_hybrid<T: Real>(s: &PrdcNoteSpec<T>) -> PrdcValuation<T> {
    if s.coupon_times.is_empty() || s.spot_fx.val() <= 0.0 {
        return PrdcValuation {
            npv: T::zero(),
            survival_probability: T::one(),
            expected_coupon_pv: T::zero(),
        };
    }
    prdc_eval_core(s, false)
}

pub mod smile_and_vanna_volga;
pub use smile_and_vanna_volga::*;
pub mod barriers_and_prdc;
pub use barriers_and_prdc::*;
pub mod xccy_prdc_3f;
pub use xccy_prdc_3f::*;
