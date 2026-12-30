use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

use ql_math::scaled_math::{forward_gap, forward_log_ratio, hypot, mul_ratio};

use crate::black_delta::{forward_level, log_ratio};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WystupClarkFxDoubleNoTouchSpec<T: Real = f64> {
    pub spot_fx: T,
    pub lower_barrier_l: T,
    pub upper_barrier_u: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub atm_vol: T,
    pub risk_reversal_25d: T,
    pub butterfly_25d: T,
    pub overhedge_survival_weight: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WystupClarkFxDoubleNoTouchReport<T: Real = f64> {
    pub log_corridor_width: T,
    pub tv_survival_probability: T,
    pub tv_double_no_touch_pv: T,
    pub tv_double_one_touch_pv: T,
    pub touch_no_touch_parity_error: T,
    pub vanna_volga_overhedge_adjustment: T,
    pub smile_adjusted_dnt_pv: T,
    pub smile_adjusted_dot_pv: T,
}

// A unit of domestic cash paid at expiry. Keep both complementary bridge
// masses, since subtracting the larger one from unity can erase a tiny tail.
fn double_barrier_cash<T: Real>(
    [spot, lower, upper]: [T; 3],
    [rd, rf]: [T; 2],
    vol: T,
    t: T,
    smile_proxy: impl FnOnce(T, T) -> T,
) -> WystupClarkFxDoubleNoTouchReport<T> {
    let df = (-rd * t).exp();
    let carry = (rd - rf) * t;
    let width = log_ratio(upper, lower);
    let touched = |x: T| x.val() <= lower.val() || x.val() >= upper.val();
    let (survival, touch, raw) = if touched(spot) {
        (T::zero(), T::one(), T::zero())
    } else if t.val() <= 0. || vol.val() <= 0. {
        let f = forward_level(spot, carry);
        if forward_gap(spot, lower, carry, f).val() <= 0.
            || forward_gap(spot, upper, carry, f).val() >= 0.
        {
            (T::zero(), T::one(), T::zero())
        } else {
            (T::one(), T::zero(), T::zero())
        }
    } else {
        let [survival, touch] = ql_ad::TapeScope::rollback_on_err(|| {
            crate::fx_double_barrier::cash_probabilities(spot, lower, upper, vol * t.sqrt(), carry)
        })
        .unwrap_or([T::from_f64(f64::NAN); 2]);
        (
            survival,
            touch,
            df * smile_proxy(log_ratio(spot, lower) / width, width),
        )
    };
    let flat = df * survival;
    let hit = df * touch;
    // The proxy can only transfer value between the two complementary claims.
    let (adj, dnt, dot) = if raw.val() <= -flat.val() {
        (-flat, T::zero(), df)
    } else if raw.val() >= hit.val() {
        (hit, df, T::zero())
    } else {
        (raw, flat + raw, hit - raw)
    };
    WystupClarkFxDoubleNoTouchReport {
        log_corridor_width: width,
        tv_survival_probability: survival,
        tv_double_no_touch_pv: flat,
        tv_double_one_touch_pv: hit,
        touch_no_touch_parity_error: (df - (flat + hit)).abs(),
        vanna_volga_overhedge_adjustment: adj,
        smile_adjusted_dnt_pv: dnt,
        smile_adjusted_dot_pv: dot,
    }
}

/// Continuous flat-volatility barrier cash with an approximate smile overhedge.
/// The reported adjustment is the amount applied after enforcing cash bounds.
pub fn evaluate_wystup_clark_fx_double_no_touch_vanna_volga<T: Real>(
    spec: &WystupClarkFxDoubleNoTouchSpec<T>,
) -> WystupClarkFxDoubleNoTouchReport<T> {
    double_barrier_cash(
        [spec.spot_fx, spec.lower_barrier_l, spec.upper_barrier_u],
        [spec.domestic_rate, spec.foreign_rate],
        spec.atm_vol,
        spec.maturity_years,
        |x, _| {
            spec.overhedge_survival_weight
                * ((T::from_f64(0.5) - x) * spec.risk_reversal_25d + spec.butterfly_25d * 1.5)
                * spec.maturity_years.sqrt()
        },
    )
}
// Wystup (2017) & Clark (2011) FX Power-Reverse Dual-Currency (`PRDC`) Coupon &
// 3-Factor FX-IR Correlation Convexity Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupPrdcThreeFactorCouponSpec<T: Real = f64> {
    pub initial_spot_fx_s0: T,
    pub current_spot_fx_st: T,
    pub foreign_coupon_rate_cf: T,
    pub domestic_strike_coupon_cd: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub spot_fx_vol_sigma_s: T,
    pub dom_rate_vol_sigma_rd: T,
    pub for_rate_vol_sigma_rf: T,
    pub corr_fx_dom_rho_sd: T,
    pub corr_fx_for_rho_sf: T,
    pub maturity_years_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupPrdcThreeFactorCouponReport<T: Real = f64> {
    pub prdc_fx_strike_k: T,
    pub prdc_fx_leverage_notional: T,
    pub forward_fx_rate: T,
    pub three_factor_hybrid_fx_vol: T,
    pub ir_fx_correlation_vol_uplift: T,
    pub prdc_coupon_present_value: T,
}

// T-forward FX diffusion with zero rate mean reversion. The bond
// loadings are proportional to time remaining. Average their squared
// norm over the coupon horizon, assuming uncorrelated rate shocks.
fn hybrid_vol<T: Real>(fx: T, dom: T, foreign: T, rho_d: T, rho_f: T) -> T {
    let scale = fx.val().abs().max(dom.val().abs()).max(foreign.val().abs());
    if scale == 0.
        || (dom.val() == 0.
            && foreign.val() == 0.
            && !dom.has_nonzero_derivative_lanes()
            && !foreign.has_nonzero_derivative_lanes())
    {
        return fx;
    }
    let (s, d, f) = (fx / scale, dom / scale, foreign / scale);
    (s * s + s * (rho_d * d - rho_f * f) + (d * d + f * f) / 3.).sqrt() * scale
}

fn fx_strike<T: Real>(reference: T, deduction: T, foreign: T) -> T {
    if foreign.val() == 0. {
        T::zero()
    } else {
        mul_ratio(reference, deduction, foreign)
    }
}

// Price in coupon-rate units. Multiplying foreign gearing by spot /
// reference first avoids taking the difference of two large FX levels.
fn coupon_call<T: Real>(rate: T, k: T, growth: T, sig: T, t: T, df: T) -> T {
    let f = forward_level(rate, growth);
    ql_vol::black76_price_with_difference(f, k, forward_gap(rate, k, growth, f), sig, t, df, true)
}

/// Discounted positive part of the foreign coupon converted at the
/// terminal FX rate, less the domestic deduction. The reported FX
/// strike is zero when foreign gearing is zero.
pub fn evaluate_wystup_prdc_three_factor_coupon<T: Real>(
    spec: &WystupPrdcThreeFactorCouponSpec<T>,
) -> WystupPrdcThreeFactorCouponReport<T> {
    let s0 = spec.initial_spot_fx_s0;
    let st = spec.current_spot_fx_st;
    let cf = spec.foreign_coupon_rate_cf;
    let cd = spec.domestic_strike_coupon_cd;
    let t = spec.maturity_years_t;
    let growth = (spec.domestic_rate_rd - spec.foreign_rate_rf) * t;
    let df = (-spec.domestic_rate_rd * t).exp();
    let hybrid = hybrid_vol(
        spec.spot_fx_vol_sigma_s,
        spec.dom_rate_vol_sigma_rd * t,
        spec.for_rate_vol_sigma_rf * t,
        spec.corr_fx_dom_rho_sd,
        spec.corr_fx_for_rho_sf,
    );
    let rate = mul_ratio(cf, st, s0);
    WystupPrdcThreeFactorCouponReport {
        prdc_fx_strike_k: fx_strike(s0, cd, cf),
        prdc_fx_leverage_notional: cf / s0,
        forward_fx_rate: forward_level(st, growth),
        three_factor_hybrid_fx_vol: hybrid,
        ir_fx_correlation_vol_uplift: hybrid - spec.spot_fx_vol_sigma_s,
        prdc_coupon_present_value: coupon_call(rate, cd, growth, hybrid, t, df),
    }
}
// Wystup (2017) & Clark (2011) FX Power-Reverse Dual-Currency (`PRDC`)
// Callable Cap, Knock-Out Trigger & Quanto-CMS FX-Rate Convexity Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxPrdcCallableCapSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub initial_fx_s_init: T,
    pub foreign_coupon_cf: T,
    pub domestic_deduction_cd: T,
    pub cap_rate_k_cap: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub fx_vol_sigma_s: T,
    pub dom_rate_vol_sigma_d: T,
    pub fx_dom_corr_rho_sd: T,
    pub coupon_horizon_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxPrdcCallableCapReport<T: Real = f64> {
    pub convexity_adjusted_forward_fx: T,
    pub lower_call_strike_fx_k1: T,
    pub upper_cap_strike_fx_k2: T,
    pub uncapped_prdc_coupon_pv: T,
    pub embedded_issuer_cap_pv: T,
    pub capped_prdc_coupon_pv: T,
    pub fx_rate_correlation_convexity_uplift: T,
}

fn coupon_spread<T: Real>(rate: T, k: T, cap: T, growth: T, sig: T, t: T, df: T) -> (T, T, T) {
    let f = forward_level(rate, growth);
    let gap = forward_gap(rate, k, growth, f);
    let price = |offset: T, call| {
        ql_vol::black76_price_with_difference(f, k + offset, gap - offset, sig, t, df, call)
    };
    let uncapped = price(T::zero(), true);
    let issuer = price(cap, true);
    let sd = if t.val() > 0. {
        sig * t.sqrt()
    } else {
        T::zero()
    };
    let capped = if sd.val() == 0. {
        df * gap.max_val(T::zero()).min_val(cap)
    } else if k.val() > 0. && cap.val() / k.val() <= 0.05_f64.min(sd.val() * 0.1) {
        // Integrate digitals when subtracting the two calls loses the cap.
        crate::vv_barrier::narrow_call_spread(rate, k, cap, growth, sd, None)
            .map_or_else(|_| T::from_f64(f64::NAN), |(value, _)| df * value)
    } else if gap.val() > cap.val() {
        df * cap + (price(T::zero(), false) - price(cap, false))
    } else {
        uncapped - issuer
    };

    (uncapped, issuer, capped)
}

/// Single capped coupon, with the exponential FX/rate correlation
/// adjustment as a forward proxy. The uplift compares uncapped values.
/// Both FX strikes are reported as zero when foreign gearing is zero.
pub fn evaluate_wystup_fx_prdc_coupon_convexity<T: Real>(
    spec: &WystupFxPrdcCallableCapSpec<T>,
) -> WystupFxPrdcCallableCapReport<T> {
    let s = spec.spot_fx_s0;
    let reference = spec.initial_fx_s_init;
    let cf = spec.foreign_coupon_cf;
    let k = spec.domestic_deduction_cd;
    let cap = spec.cap_rate_k_cap;
    let t = spec.coupon_horizon_t;
    let sig = spec.fx_vol_sigma_s;
    let df = (-spec.domestic_rate_rd * t).exp();
    let base = (spec.domestic_rate_rd - spec.foreign_rate_rf) * t;
    let growth = base + spec.fx_dom_corr_rho_sd * sig * spec.dom_rate_vol_sigma_d * t * t * 0.5;
    let rate = mul_ratio(cf, s, reference);
    let (uncapped, issuer, capped) = coupon_spread(rate, k, cap, growth, sig, t, df);

    WystupFxPrdcCallableCapReport {
        convexity_adjusted_forward_fx: forward_level(s, growth),
        lower_call_strike_fx_k1: fx_strike(reference, k, cf),
        upper_cap_strike_fx_k2: fx_strike(reference, k + cap, cf),
        uncapped_prdc_coupon_pv: uncapped,
        embedded_issuer_cap_pv: issuer,
        capped_prdc_coupon_pv: capped,
        fx_rate_correlation_convexity_uplift: uncapped - coupon_call(rate, k, base, sig, t, df),
    }
}
// Wystup (2017) & Ikeda–Kunitomo (1992) FX Window Barrier & KIKO (`Knock-In Knock-Out`)
// Double-Barrier Eigenfunction Series Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxWindowKikoBarrierSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub strike_fx_k: T,
    pub lower_knock_in_barrier_l: T,
    pub upper_knock_out_barrier_u: T,
    pub window_start_years_t1: T,
    pub window_end_years_t2: T,
    pub maturity_years_t: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub volatility_sigma: T,
    pub upper_ko_rebate_r: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxWindowKikoBarrierReport<T: Real = f64> {
    pub garman_kohlhagen_vanilla_call: T,
    pub window_knock_out_probability: T,
    pub window_knock_in_probability: T,
    pub double_barrier_survival_probability: T,
    pub knock_out_rebate_present_value: T,
    pub window_kiko_call_value: T,
    pub kiko_to_vanilla_price_ratio: T,
}

mod window;

/// Only the closed monitoring window is active. The lower knock-in and
/// upper knock-out are independent triggers, including the opening spot.
/// An upper touch pays the rebate at that first hit and cancels the call.
/// A zero-length window is a single observation. Survival means neither
/// wall was touched. The ratio is reported as zero if vanilla is worthless.
/// Invalid terms or numerical failure give NaN fields.
pub fn evaluate_wystup_fx_window_kiko_barrier<T: Real>(
    spec: &WystupFxWindowKikoBarrierSpec<T>,
) -> WystupFxWindowKikoBarrierReport<T> {
    let [ko, ki, neither, rebate, value, vanilla, ratio] =
        ql_ad::TapeScope::rollback_on_err(|| window::evaluate(spec))
            .unwrap_or([T::from_f64(f64::NAN); 7]);
    WystupFxWindowKikoBarrierReport {
        garman_kohlhagen_vanilla_call: vanilla,
        window_knock_out_probability: ko,
        window_knock_in_probability: ki,
        double_barrier_survival_probability: neither,
        knock_out_rebate_present_value: rebate,
        window_kiko_call_value: value,
        kiko_to_vanilla_price_ratio: ratio,
    }
}
// Wystup (2017) & Rubinstein (1994) FX Fader Option (`Fade-In` / `Fade-Out`
// Proportionally Accruing Corridor Option) & Range Accrual Forward Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxFaderRangeAccrualSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub strike_fx_k: T,
    pub accrual_corridor_lower_l: T,
    pub accrual_corridor_upper_u: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxFaderRangeAccrualReport<T: Real = f64> {
    pub garman_kohlhagen_vanilla_call: T,
    pub expected_corridor_accrual_fraction: T,
    pub fade_in_call_value: T,
    pub fade_out_call_value: T,
    pub fade_in_plus_fade_out_parity_residual: T,
    pub range_accrual_forward_pv: T,
    pub terminal_spot_corridor_covariance_wedge: T,
}

/// Equally weighted corridor fixings at one, two and three quarters of maturity.
/// Strictly interior fixings accrue the same fraction of the terminal call
/// and the signed terminal forward payoff.
pub fn evaluate_wystup_fx_fader_range_accrual<T: Real>(
    spec: &WystupFxFaderRangeAccrualSpec<T>,
) -> WystupFxFaderRangeAccrualReport<T> {
    fader_values(spec, &[0.25, 0.50, 0.75])
}

pub(crate) fn fader_values<T: Real>(
    spec: &WystupFxFaderRangeAccrualSpec<T>,
    fixings: &[f64],
) -> WystupFxFaderRangeAccrualReport<T> {
    let [vanilla, accrual, fade_in, fade_out, forward] =
        ql_ad::TapeScope::rollback_on_err(|| window::fader(spec, fixings))
            .unwrap_or([T::from_f64(f64::NAN); 5]);
    WystupFxFaderRangeAccrualReport {
        garman_kohlhagen_vanilla_call: vanilla,
        expected_corridor_accrual_fraction: accrual,
        fade_in_call_value: fade_in,
        fade_out_call_value: fade_out,
        fade_in_plus_fade_out_parity_residual: (fade_in + fade_out) - vanilla,
        range_accrual_forward_pv: forward,
        terminal_spot_corridor_covariance_wedge: fade_in - accrual * vanilla,
    }
}
// Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 1.6) & Castagna (2010, Ch. 4)
// FX Digital Option Smile-Skew Vega Correction, Call-Spread Over-Hedge & Pin-Risk Gamma Bound Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxDigitalSkewOverhedgeSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub digital_strike_k: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub atm_or_strike_vol_sigma_k: T,
    pub smile_slope_dsigma_dk: T,
    pub call_spread_half_width_dk: T,
    pub expiry_years_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxDigitalSkewOverhedgeReport<T: Real = f64> {
    pub flat_smile_digital_call_price: T,
    pub vanilla_garman_kohlhagen_vega: T,
    pub smile_skew_digital_correction: T,
    pub skew_adjusted_digital_call_price: T,
    pub call_spread_overhedge_notional_gearing: T,
    pub call_spread_replicated_digital_price: T,
}

// Average a smooth integrand over the unit interval.
fn unit_average<T: Real>(f: impl Fn(f64) -> T) -> T {
    let rule = ql_math::quadrature::gauss_legendre(8);
    rule.nodes()
        .iter()
        .zip(rule.weights())
        .fold(T::zero(), |sum, (&x, &w)| {
            sum + f(0.5 * (1. + x)) * (w * 0.5)
        })
}

/// A domestic cash digital and a centered call spread, with volatility
/// linear in strike across the two wings. A deterministic tie pays half
/// per the symmetric limit. At zero width the report gives that limit
/// and uses zero for the unused spread gearing.
pub fn evaluate_wystup_fx_digital_call_spread_skew_overhedge<T: Real>(
    spec: &WystupFxDigitalSkewOverhedgeSpec<T>,
) -> WystupFxDigitalSkewOverhedgeReport<T> {
    let s = spec.spot_fx_s0;
    let k = spec.digital_strike_k;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.atm_or_strike_vol_sigma_k;
    let slope = spec.smile_slope_dsigma_dk;
    let dk = spec.call_spread_half_width_dk;
    let t = spec.expiry_years_t;
    let root_t = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let sd = sig * root_t;
    let df = (-rd * t).exp();
    let carry = (rd - rf) * t;
    let f = forward_level(s, carry);
    let gap = forward_gap(s, k, carry, f);
    let dig_flat = ql_vol::black76_digital_with_difference(f, k, gap, sd, df, true);
    let vega_gk = crate::garman_kohlhagen_vega(s, k, sig, t, rd, rf);
    let skew_corr = -vega_gk * slope;
    let dig_skew = dig_flat + skew_corr;
    let gearing = if dk.val() == 0. {
        T::zero()
    } else {
        T::from_f64(0.5) / dk
    };
    let cs_replicated = if dk.val() == 0. {
        dig_skew
    } else if sd.val() > 0.
        && dk.val() / k.val() <= 0.02_f64.min(0.02 * sd.val())
        && (slope.val() * dk.val()).abs() <= 0.02 * sig.val()
    {
        // Average -dC/dK while retaining each offset separately from K.
        unit_average(|u| {
            let x = dk * (2. * u - 1.);
            let strike = k + x;
            let width = (sig + slope * x) * root_t;
            let log = if (gap - x).val().abs() <= strike.val() * 0.5 {
                ((gap - x) / strike).ln_1p()
            } else {
                log_ratio(f, strike)
            };
            let d2 = log / width - width * 0.5;
            df * (norm_cdf(d2) - norm_pdf(d2) * root_t * (slope * strike))
        })
    } else {
        // Use put parity when both calls are in the money.
        let call = gap.val() <= dk.val();
        let pv = |x: T| {
            ql_vol::black76_price_with_difference(f, k + x, gap - x, sig + slope * x, t, df, call)
        };
        let value = (pv(-dk) - pv(dk)) * 0.5 / dk;
        if call { value } else { df + value }
    };

    WystupFxDigitalSkewOverhedgeReport {
        flat_smile_digital_call_price: dig_flat,
        vanilla_garman_kohlhagen_vega: vega_gk,
        smile_skew_digital_correction: skew_corr,
        skew_adjusted_digital_call_price: dig_skew,
        call_spread_overhedge_notional_gearing: gearing,
        call_spread_replicated_digital_price: cs_replicated,
    }
}
// Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 9, "Target Forwards"),
// Lipton (2001, Mathematical Methods for Foreign Exchange), & Clark (2011, Ch. 10)
// FX Target Redemption Forward (TARF) Cumulative Gain Cap & Knock-Out Horizon Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupLiptonFxTarfSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub tarf_strike_k: T,
    pub target_redemption_cap_t_cap: T,
    pub downside_gearing_leverage_l: T,
    pub total_fixing_dates_m: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub fx_volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupLiptonFxTarfReport<T: Real = f64> {
    pub uncapped_cumulative_expected_gain: T,
    pub capped_cumulative_expected_gain: T,
    pub expected_active_fixing_count: T,
    pub target_cap_giveup_option_value: T,
    pub discounted_capped_upside_leg_pv: T,
    pub discounted_geared_downside_leg_pv: T,
    pub client_tarf_net_present_value: T,
}

struct TargetStrip<T: Real> {
    gain: T,
    gain_pv: T,
    zero_corr_pv: T,
    giveup_pv: T,
    paid: crate::tarf::TargetCash<T>,
}

// Quote both the underlying and the strike in cash per fixing. A PRDC
// multiplies them by accrual before entering this calculation.
fn target_strip<T: Real>(
    [spot, k, leverage, cap]: [T; 4],
    [rd, rf]: [T; 2],
    [vol, rate_vol, rho]: [T; 3],
    maturity: T,
    count: usize,
) -> Result<TargetStrip<T>, ()> {
    use crate::tarf::{TargetCash, TargetDate, accrue_gain, call_target_grid};
    if [spot, k, leverage, cap, rd, rf, vol, rate_vol, rho, maturity]
        .iter()
        .any(|x| !x.all_lanes_finite())
        || [spot, k, leverage, cap, vol, rate_vol, maturity]
            .iter()
            .any(|x| x.val() < 0.)
        || rho.val().abs() > 1.
    {
        return Err(());
    }
    let mut gain = T::zero();
    let mut gain_pv = T::zero();
    let mut zero_corr_pv = T::zero();
    let mut issuer_pv = None;
    let mut loss_pv = T::zero();
    let mut max_df = T::zero();
    let mut accrued = T::zero();
    let mut rounding = 0.;
    let mut paid = TargetCash {
        gain: T::zero(),
        gain_pv: T::zero(),
        loss_pv: T::zero(),
        active: T::zero(),
        terminal: if cap.val() > 0. { T::one() } else { T::zero() },
    };
    let mut dates = Vec::new();
    let mut prev = T::zero();
    for i in 1..=count {
        let t = maturity * (i as f64 / count as f64);
        let df = (-rd * t).exp();
        let growth = (rd - rf) * t;
        let f = forward_level(spot, growth);
        let gap = forward_gap(spot, k, growth, f);
        let sigma = |corr| hybrid_vol(vol, rate_vol * t, T::zero(), corr, T::zero());
        let sig = sigma(rho);
        let width = if t.val() > 0. {
            sig * t.sqrt()
        } else {
            T::zero()
        };
        if ![df, growth, f, width].iter().all(Real::all_lanes_finite) {
            return Err(());
        }
        let call = ql_vol::black76_with_difference(f, k, gap, sig, t, true);
        let loss = leverage * ql_vol::black76_with_difference(f, k, gap, sig, t, false);
        gain += call;
        gain_pv += call * df;
        loss_pv += loss * df;
        zero_corr_pv +=
            ql_vol::black76_price_with_difference(f, k, gap, sigma(T::zero()), t, df, true);
        max_df = max_df.max_val(df);
        if paid.terminal.val() == 0. {
            continue;
        }
        if width.val() == 0. || spot.val() == 0. {
            let room = cap - (accrued + rounding);
            let amount = if accrue_gain(&mut accrued, &mut rounding, call) >= cap.val() {
                paid.terminal = T::zero();
                room
            } else {
                call
            };
            paid.active += T::one();
            paid.gain += amount;
            paid.gain_pv += amount * df;
            paid.loss_pv += loss * df;
        } else if count == 1 {
            paid.active = T::one();
            let (_, issuer, capped) = coupon_spread(spot, k, cap, growth, sig, t, T::one());
            issuer_pv = Some(issuer * df);
            paid.gain = capped;
            paid.gain_pv = paid.gain * df;
            paid.loss_pv = loss * df;
            paid.terminal = ql_vol::black76_digital_with_difference(
                f,
                k + cap,
                gap - cap,
                width,
                T::one(),
                false,
            );
        } else {
            // The standardized Brownian level has correlation sqrt(V_prev/V).
            let alpha = prev / width;
            let beta = ((T::one() - alpha) * (T::one() + alpha)).sqrt();
            if !beta.all_lanes_finite() || beta.val() <= 0. {
                return Err(());
            }
            dates.push(TargetDate {
                growth,
                width,
                df,
                alpha,
                beta,
            });
            prev = width;
        }
    }
    if !dates.is_empty() {
        if let Some(q) = call_target_grid(spot, k, leverage, &dates, cap - (accrued + rounding)) {
            if ![q.gain, q.gain_pv, q.loss_pv]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(());
            }
            paid.active += q.active;
            paid.terminal = q.terminal;
            // Bound extrapolation by the strip and the most valuable possible redemption.
            paid.gain = (paid.gain + q.gain)
                .max_val(T::zero())
                .min_val(gain.min_val(cap));
            paid.gain_pv = (paid.gain_pv + q.gain_pv)
                .max_val(T::zero())
                .min_val(gain_pv.min_val(cap * max_df));
            paid.loss_pv = (paid.loss_pv + q.loss_pv)
                .max_val(T::zero())
                .min_val(loss_pv);
        } else {
            paid = TargetCash {
                gain,
                gain_pv,
                loss_pv,
                active: T::from_f64(count as f64),
                terminal: T::one(),
            };
        }
    }
    let giveup_pv = issuer_pv.unwrap_or_else(|| gain_pv - paid.gain_pv);
    if ![
        gain,
        gain_pv,
        zero_corr_pv,
        giveup_pv,
        paid.gain,
        paid.gain_pv,
        paid.loss_pv,
        paid.active,
        paid.terminal,
    ]
    .iter()
    .all(Real::all_lanes_finite)
    {
        return Err(());
    }
    Ok(TargetStrip {
        gain,
        gain_pv,
        zero_corr_pv,
        giveup_pv,
        paid,
    })
}

/// Equally spaced, same-day settlements in domestic currency per unit of
/// foreign. Only positive intrinsic consumes the undiscounted target. Pay
/// exactly the remaining cash on redemption and cancel all later fixings.
/// A zero cap starts redeemed. Active fixings include the redemption date.
/// Give-up is the discounted value of foregone gains alone.
///
/// One stochastic fixing uses a call spread and a geared put. Multiple
/// fixings use Gaussian quadrature with interpolation in accumulated cash.
/// The fixing count is a discrete schedule parameter. Invalid inputs return
/// NaN fields, including counts outside 1..=ql_time::MAX_SCHEDULE_PERIODS.
pub fn evaluate_wystup_lipton_fx_tarf_target_redemption_cap<T: Real>(
    spec: &WystupLiptonFxTarfSpec<T>,
) -> WystupLiptonFxTarfReport<T> {
    let n = spec.total_fixing_dates_m;
    let result = ql_ad::TapeScope::rollback_on_err(|| {
        if !n.all_lanes_finite()
            || n.val().fract() != 0.
            || !(1.0..=ql_time::MAX_SCHEDULE_PERIODS as f64).contains(&n.val())
            || spec.spot_fx_s0.val() <= 0.
            || spec.tarf_strike_k.val() <= 0.
        {
            return Err(());
        }
        target_strip(
            [
                spec.spot_fx_s0,
                spec.tarf_strike_k,
                spec.downside_gearing_leverage_l,
                spec.target_redemption_cap_t_cap,
            ],
            [spec.domestic_rate_rd, spec.foreign_rate_rf],
            [spec.fx_volatility_sigma, T::zero(), T::zero()],
            spec.maturity_years_t,
            n.val() as usize,
        )
    });
    let Ok(strip) = result else {
        let nan = T::from_f64(f64::NAN);
        return WystupLiptonFxTarfReport {
            uncapped_cumulative_expected_gain: nan,
            capped_cumulative_expected_gain: nan,
            expected_active_fixing_count: nan,
            target_cap_giveup_option_value: nan,
            discounted_capped_upside_leg_pv: nan,
            discounted_geared_downside_leg_pv: nan,
            client_tarf_net_present_value: nan,
        };
    };
    let paid = strip.paid;
    WystupLiptonFxTarfReport {
        uncapped_cumulative_expected_gain: strip.gain,
        capped_cumulative_expected_gain: paid.gain,
        expected_active_fixing_count: paid.active,
        target_cap_giveup_option_value: strip.giveup_pv,
        discounted_capped_upside_leg_pv: paid.gain_pv,
        discounted_geared_downside_leg_pv: paid.loss_pv,
        client_tarf_net_present_value: paid.gain_pv - paid.loss_pv,
    }
}
// Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 4, "Range Accrual Notes"),
// Clark (2011, Foreign Exchange Option Pricing, Ch. 7), & Breeden & Litzenberger (1978)
// FX Corridor Range Accrual Strip & Digital Skew Overhedge Engine.

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxCorridorAccrualRangeNoteSpec<T: Real = f64> {
    pub notional_coupon_max: T,
    pub spot_fx_s0: T,
    pub lower_corridor_barrier_l: T,
    pub upper_corridor_barrier_u: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub atm_volatility_sigma: T,
    pub log_moneyness_skew_slope_xi: T,
    pub maturity_years_t: T,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct WystupFxCorridorAccrualRangeNoteReport<T: Real = f64> {
    pub black_scholes_corridor_accrual_fraction: T,
    pub smile_adjusted_corridor_accrual_fraction: T,
    pub black_scholes_range_note_pv: T,
    pub smile_adjusted_range_note_pv: T,
    pub digital_skew_overhedge_pv_adjustment: T,
    pub terminal_corridor_width_ratio: T,
}

// Each smile digital is N(z) - xi * sqrt(t) * n(z), z=d2. On
// short intervals integrate its derivative using the exact log width.
fn corridor_mass<T: Real>(lo: T, hi: T, width: T, vol: T, xi: T, root_t: T) -> T {
    let (vl, vu) = (vol - xi * lo, vol - xi * hi);
    let slope = xi * root_t;
    let z = |x: T, v: T| x / (v * root_t) - v * root_t * 0.5;
    if vl.val() <= 0. || vu.val() <= 0. {
        // The linear smile ends where it reaches zero volatility.
        let digital = |x: T, v: T| {
            if v.val() > 0. {
                let d = z(x, v);
                norm_cdf(d) - slope * norm_pdf(d)
            } else if x.val() > 0. {
                T::one()
            } else {
                T::zero()
            }
        };
        return digital(lo, vl) - digital(hi, vu);
    }
    let (a, b) = (z(hi, vu), z(lo, vl));
    let dz = width * (vol / vl / (vu * root_t) + slope * 0.5);
    if dz.val().abs() <= 0.125 {
        return dz
            * unit_average(|u| {
                let d = a + dz * u;
                (T::one() + slope * d) * norm_pdf(d)
            });
    }
    let flat = if a.val() > 0. {
        norm_cdf(-a) - norm_cdf(-b)
    } else {
        norm_cdf(b) - norm_cdf(a)
    };
    flat - slope * (norm_pdf(b) - norm_pdf(a))
}

/// Four equally weighted observations, paid at maturity. The flat
/// reference uses ATM volatility. The smile uses log(K/F) at each fixing
/// and holds the volatility at zero beyond a zero-volatility wing.
/// A deterministic observation must lie strictly inside the corridor.
pub fn evaluate_wystup_fx_corridor_accrual_range_note<T: Real>(
    spec: &WystupFxCorridorAccrualRangeNoteSpec<T>,
) -> WystupFxCorridorAccrualRangeNoteReport<T> {
    let coupon_max = spec.notional_coupon_max;
    let s0 = spec.spot_fx_s0;
    let l_bar = spec.lower_corridor_barrier_l;
    let u_bar = spec.upper_corridor_barrier_u;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.atm_volatility_sigma;
    let xi = spec.log_moneyness_skew_slope_xi;
    let t = spec.maturity_years_t;
    let width = log_ratio(u_bar, l_bar);
    let mut frac_bs = T::zero();
    let mut frac_smile = T::zero();
    for q in 1..=4 {
        let tm = t * (f64::from(q) * 0.25);
        let growth = (rd - rf) * tm;
        if tm.val() <= 0. || sig.val() <= 0. {
            let f = forward_level(s0, growth);
            if forward_gap(s0, l_bar, growth, f).val() > 0.
                && forward_gap(s0, u_bar, growth, f).val() < 0.
            {
                frac_bs += T::from_f64(0.25);
                frac_smile += T::from_f64(0.25);
            }
        } else {
            let lo = forward_log_ratio(s0, l_bar, growth);
            let hi = forward_log_ratio(s0, u_bar, growth);
            let root_t = tm.sqrt();
            frac_bs += corridor_mass(lo, hi, width, sig, T::zero(), root_t) * 0.25;
            frac_smile += corridor_mass(lo, hi, width, sig, xi, root_t) * 0.25;
        }
    }

    let df_rd = (-rd * t).exp();
    let pv_bs = coupon_max * df_rd * frac_bs;
    let pv_smile = coupon_max * df_rd * frac_smile;
    let skew_adj = pv_smile - pv_bs;
    let width_ratio = (u_bar - l_bar) / s0;

    WystupFxCorridorAccrualRangeNoteReport {
        black_scholes_corridor_accrual_fraction: frac_bs,
        smile_adjusted_corridor_accrual_fraction: frac_smile,
        black_scholes_range_note_pv: pv_bs,
        smile_adjusted_range_note_pv: pv_smile,
        digital_skew_overhedge_pv_adjustment: skew_adj,
        terminal_corridor_width_ratio: width_ratio,
    }
}
/// Four equal PRDC accruals with automatic target redemption. The
/// contractual FX reference is 100 domestic units per foreign unit.
#[derive(Debug, PartialEq, Clone, Copy)]
pub struct PiterbargPrdcBermudanSpec<T: Real> {
    /// Notional $N$.
    pub notional_n: T,
    /// Current spot FX rate $S_0$ (domestic per foreign unit).
    pub spot_fx_s0: T,
    /// Foreign coupon gearing multiplier $g_f$.
    pub foreign_coupon_gearing_gf: T,
    /// Domestic coupon floor/strike deduction $g_d$.
    pub domestic_funding_deduction_gd: T,
    /// Domestic interest rate $r_d$.
    pub domestic_rate_rd: T,
    /// Foreign interest rate $r_f$.
    pub foreign_rate_rf: T,
    /// FX spot volatility $\sigma_{\text{FX}}$.
    pub fx_volatility_sigma_fx: T,
    /// Domestic interest-rate volatility $\sigma_d$.
    pub domestic_rate_vol_sigma_d: T,
    /// Correlation $\rho_{d,\text{FX}}$ between domestic rate and FX spot.
    pub domestic_fx_correlation_rho: T,
    /// Target cumulative coupon cap $C_{\text{target}}$ (as fraction of notional).
    pub target_redemption_cap_c_target: T,
    /// Total maturity $T$ across $M = 4$ coupon dates (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption`].
#[derive(Debug, PartialEq, Clone, Copy)]
pub struct PiterbargPrdcBermudanAnalytics<T: Real> {
    /// Present value of the unredeemed (no-TARN) PRDC coupon strip with FX–IR convexity.
    pub unredeemed_prdc_strip_pv: T,
    /// Strip PV minus the same strip at zero correlation.
    pub fx_ir_correlation_convexity_wedge: T,
    /// Expected survival probability through the final reset date.
    pub terminal_survival_probability: T,
    /// Coupon PV after redemption, excluding any principal exchanges.
    pub tarn_capped_prdc_present_value: T,
}

/// Pay N times (T/4) times the positive part of gf S(t)/100 − gd on
/// each reset. The last payment fills the remaining target exactly. A
/// zero target starts redeemed. Survival is measured after reset four.
/// This automatic stop has no discretionary exercise or funding leg.
/// See [Dang et al.](https://www.cs.toronto.edu/pub/reports/na/ccc/prdcTARN.pdf#page=7), version 1.
///
/// Under zero rate mean reversion each forward marginal has integrated
/// variance V(t) = σ² t + ρ σ σd t² + σd² t³/3. Keep the FX forward
/// S(0) exp((rd − rf)t) and use a single Brownian clock V for the joint
/// cash grid. This approximates the hybrid dependence between resets.
/// Invalid inputs return NaN fields.
pub fn evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption<T: Real>(
    spec: &PiterbargPrdcBermudanSpec<T>,
) -> PiterbargPrdcBermudanAnalytics<T> {
    let n = spec.notional_n;
    ql_ad::TapeScope::rollback_on_err(|| {
        let spot = spec.spot_fx_s0;
        let gf = spec.foreign_coupon_gearing_gf;
        let gd = spec.domestic_funding_deduction_gd;
        if ![n, spot, gf, gd].iter().all(Real::all_lanes_finite)
            || n.val() < 0.
            || spot.val() <= 0.
            || gf.val() < 0.
            || gd.val() < 0.
        {
            return Err(());
        }
        let dt = spec.maturity_years_t * 0.25;
        let rate = mul_ratio(gf, spot, T::from_f64(100.));
        let strip = target_strip(
            [
                rate * dt,
                gd * dt,
                T::zero(),
                spec.target_redemption_cap_c_target,
            ],
            [spec.domestic_rate_rd, spec.foreign_rate_rf],
            [
                spec.fx_volatility_sigma_fx,
                spec.domestic_rate_vol_sigma_d,
                spec.domestic_fx_correlation_rho,
            ],
            spec.maturity_years_t,
            4,
        )?;
        let unredeemed = n * strip.gain_pv;
        let wedge = n * (strip.gain_pv - strip.zero_corr_pv);
        let redeemed = n * strip.paid.gain_pv;
        if ![unredeemed, wedge, redeemed]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(());
        }
        Ok(PiterbargPrdcBermudanAnalytics {
            unredeemed_prdc_strip_pv: unredeemed,
            fx_ir_correlation_convexity_wedge: wedge,
            terminal_survival_probability: strip.paid.terminal,
            tarn_capped_prdc_present_value: redeemed,
        })
    })
    .unwrap_or_else(|()| {
        let nan = T::from_f64(f64::NAN);
        PiterbargPrdcBermudanAnalytics {
            unredeemed_prdc_strip_pv: nan,
            fx_ir_correlation_convexity_wedge: nan,
            terminal_survival_probability: nan,
            tarn_capped_prdc_present_value: nan,
        }
    })
}
/// Specification for the Wystup (2017, Ch. 2) / Clark (2011, Ch. 3) FX 25-delta
/// smile strangle vs. broker market-strangle convention engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WystupClarkFxSmileStrangleSpec<T: Real> {
    /// Spot FX rate $S_0 > 0$ (domestic per unit foreign).
    pub spot_fx_s0: T,
    /// Domestic continuous interest rate $r_d$.
    pub domestic_rate_rd: T,
    /// Foreign continuous interest rate $r_f$.
    pub foreign_rate_rf: T,
    /// Delta-neutral ATM implied volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma_atm: T,
    /// 25-delta Risk Reversal quote $\text{RR}_{25} = \sigma_{25C} - \sigma_{25P}$.
    pub risk_reversal_25d_rr: T,
    /// 25-delta Smile Butterfly quote $\text{BF}_{25} = \frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$.
    pub butterfly_25d_bf: T,
    /// Option expiry $T > 0$ (years).
    pub expiry_years_t: T,
}

/// Analytical outputs for the Wystup-Clark FX smile strangle convention engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WystupClarkFxSmileStrangleAnalytics<T: Real> {
    /// Market-strangle 25-delta call strike $K_{25C}^{\text{MS}}$.
    pub call_25d_strike_kc: T,
    /// Market-strangle 25-delta put strike $K_{25P}^{\text{MS}}$.
    pub put_25d_strike_kp: T,
    /// Smile-vs-market strangle premium wedge (in domestic currency per unit foreign notional).
    pub smile_vs_market_strangle_premium_wedge: T,
    /// Smile-consistent 25-delta strangle present value (in domestic currency).
    pub smile_adjusted_strangle_present_value: T,
}

/// Compares the same two unadjusted forward-delta strikes at the single
/// market volatility and on a log-strike quadratic smile. The butterfly
/// specifies the arithmetic mean of the own-delta wings less ATM. This
/// reports the premium difference in Reiswich–Wystup (24)–(30) before
/// the separate broker-strangle calibration.
pub fn evaluate_wystup_clark_fx_smile_strangle_market_convention<T: Real>(
    spec: &WystupClarkFxSmileStrangleSpec<T>,
) -> WystupClarkFxSmileStrangleAnalytics<T> {
    let t = spec.expiry_years_t;
    let root_t = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let fwd = forward_level(
        spec.spot_fx_s0,
        (spec.domestic_rate_rd - spec.foreign_rate_rf) * t,
    );
    let df = (-spec.domestic_rate_rd * t).exp();
    let atm = spec.atm_volatility_sigma_atm;
    let ms = atm + spec.butterfly_25d_bf;
    let half_rr = spec.risk_reversal_25d_rr * 0.5;
    let (vp, vc) = (ms - half_rr, ms + half_rr);
    // log(K/F)/sqrt(T) stays resolved for very short expiries.
    const Z: f64 = 0.674_489_750_196_081_7;
    let x = |v: T, z: f64| v * (v * root_t * 0.5 + z);
    let (p, a, c) = (x(vp, -Z), x(atm, 0.), x(vc, Z));
    let leg = |z: f64| {
        let y = x(ms, z);
        let log_kf = y * root_t;
        let k = forward_level(fwd, log_kf);
        let gap = -fwd * log_kf.exp_m1();
        let pv = |vol: T| ql_vol::black76_price_with_difference(fwd, k, gap, vol, t, df, z > 0.);
        let smile = if ms.val() == 0. && atm.val() == 0. && half_rr.val() == 0. {
            ms
        } else {
            let w = |u: T, v: T| ((y - a) / (u - a)) * ((y - v) / (u - v));
            atm + w(p, c) * (vp - atm) + w(c, p) * (vc - atm)
        };
        (k, pv(ms), pv(smile))
    };
    let (kc, mc, sc) = leg(Z);
    let (kp, mp, sp) = leg(-Z);

    WystupClarkFxSmileStrangleAnalytics {
        call_25d_strike_kc: kc,
        put_25d_strike_kp: kp,
        smile_vs_market_strangle_premium_wedge: (sc - mc) + (sp - mp),
        smile_adjusted_strangle_present_value: sc + sp,
    }
}
// ============================================================================
// Reiner (1992) & Haug (2007, Ch. 4.13) Foreign Equity Domestic-Strike & Quanto Call
// ============================================================================

/// Specification for the Reiner (1992, *Risk* 5(3)) and Haug (2007, Ch. 4.13.1 & 4.13.4)
/// foreign equity call struck in domestic currency vs. fixed-exchange-rate quanto call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReinerHaugQuantoEquityCallSpec<T: Real> {
    /// Foreign equity spot price $S_0 > 0$ (in foreign currency).
    pub foreign_equity_spot_s0: T,
    /// Spot exchange rate $E_0 > 0$ (domestic currency per unit of foreign currency).
    pub fx_spot_e0: T,
    /// Option strike $K_{\text{for}} > 0$ (in foreign currency units).
    pub foreign_strike_k_for: T,
    /// Domestic risk-free rate $r_d > 0$.
    pub domestic_rate_rd: T,
    /// Foreign risk-free rate $r_f > 0$.
    pub foreign_rate_rf: T,
    /// Foreign equity continuous dividend yield $q \ge 0$.
    pub equity_dividend_yield_q: T,
    /// Foreign equity volatility $\sigma_S > 0$.
    pub equity_volatility_sigma_s: T,
    /// Exchange-rate volatility $\sigma_E > 0$.
    pub fx_volatility_sigma_e: T,
    /// Correlation between foreign equity and exchange rate $\rho_{SE} \in (-1, 1)$.
    pub equity_fx_correlation_rho: T,
}

/// Analytical outputs for the Reiner-Haug quanto and composite equity option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReinerHaugQuantoEquityCallAnalytics<T: Real> {
    /// Quanto covariance drift adjustment $-\rho_{SE}\sigma_S\sigma_E$.
    pub quanto_covariance_drift_adjustment: T,
    /// Composite domestic-currency equity volatility $\sigma_{\text{comp}} = \sqrt{\sigma_S^2 + \sigma_E^2 + 2\rho_{SE}\sigma_S\sigma_E}$.
    pub composite_domestic_volatility: T,
    /// Foreign equity call struck in domestic currency $K_{\text{dom}} = E_0 K_{\text{for}}$.
    pub domestic_strike_composite_call_value: T,
    /// Fixed-exchange-rate quanto call value in domestic currency $C_{\text{quanto}}$.
    pub fixed_fx_quanto_call_present_value: T,
}

/// Evaluates the Reiner (1992) / Haug (2007, Section 4.13.1 & 4.13.4) fixed-FX quanto call
/// and domestic-strike composite foreign equity call at a one-year expiry.
pub fn evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call<T: Real>(
    spec: &ReinerHaugQuantoEquityCallSpec<T>,
) -> ReinerHaugQuantoEquityCallAnalytics<T> {
    let sig_s = spec.equity_volatility_sigma_s;
    let sig_e = spec.fx_volatility_sigma_e;
    let rho = spec.equity_fx_correlation_rho;
    let (quanto_adj, _, c_quanto) = crate::ReinerWystupQuantoFxSpec {
        foreign_asset_spot_s0: spec.foreign_equity_spot_s0,
        strike_price_k: spec.foreign_strike_k_for,
        fixed_quanto_exchange_rate_q_fx: spec.fx_spot_e0,
        domestic_rate_rd: spec.domestic_rate_rd,
        foreign_rate_rf: spec.foreign_rate_rf,
        foreign_dividend_yield_q: spec.equity_dividend_yield_q,
        asset_volatility_sigma_s: sig_s,
        fx_volatility_sigma_x: sig_e,
        asset_fx_correlation_rho_sx: rho,
        maturity_years_t: T::one(),
    }
    .quanto_call();
    // In a one-factor market preserve the surviving right vega at zero.
    let sig_comp = if sig_e.val() == 0. && !sig_e.has_nonzero_derivative_lanes() {
        sig_s
    } else if sig_s.val() == 0. && !sig_s.has_nonzero_derivative_lanes() {
        sig_e
    } else {
        ql_math::correlated_difference_std_dev(sig_s, sig_e, -rho)
    };
    let c_dom = spec.fx_spot_e0
        * crate::garman_kohlhagen_price(
            spec.foreign_equity_spot_s0,
            spec.foreign_strike_k_for,
            sig_comp,
            T::one(),
            spec.domestic_rate_rd,
            spec.equity_dividend_yield_q,
            true,
        );

    ReinerHaugQuantoEquityCallAnalytics {
        quanto_covariance_drift_adjustment: quanto_adj,
        composite_domestic_volatility: sig_comp,
        domestic_strike_composite_call_value: c_dom,
        fixed_fx_quanto_call_present_value: c_quanto,
    }
}
/// Input specification for the Garman & Kohlhagen (1983, *JIMF* 2(3)), Biger & Hull (1983),
/// and Barone-Adesi & Whaley (1987, *J. Finance* 42(2)) European vs. American FX option
/// quadratic early-exercise premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarmanKohlhagenBawFxSpec<T: Real> {
    /// Spot FX rate $S_0$ (domestic per unit foreign currency, e.g., $1.10$).
    pub spot_fx_s0: T,
    /// Option strike $K$ (e.g., $1.08$).
    pub strike_k: T,
    /// Domestic risk-free rate $r_d$ (e.g., $0.032$).
    pub domestic_rate_rd: T,
    /// Foreign risk-free rate $r_f > r_d$ (positive foreign carry motivating early call exercise, e.g., $0.055$).
    pub foreign_rate_rf: T,
    /// FX volatility $\sigma$ (e.g., $0.12$).
    pub fx_volatility_sigma: T,
    /// Option maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarmanKohlhagenBawFxAnalytics<T: Real> {
    /// European Garman–Kohlhagen FX call value $c_{\text{GK}}(S_0, K, T)$.
    pub european_garman_kohlhagen_call: T,
    /// Barone-Adesi & Whaley (1987) positive quadratic root $q_2$.
    pub baw_quadratic_exponent_q2: T,
    /// Early-exercise foreign-interest carry premium $C_{\text{Am}} - c_{\text{GK}}$.
    pub american_early_exercise_premium: T,
    /// Total American FX call value $C_{\text{Am}}(S_0, K, T)$.
    pub american_fx_call_value: T,
}

/// Barone-Adesi & Whaley (1987), equations (13), (19) and (20).
/// Uses the American engine's exercise boundary and rate regimes. The
/// exponent is reported as zero when the option is deterministic.
pub fn evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium<T: Real>(
    spec: &GarmanKohlhagenBawFxSpec<T>,
) -> GarmanKohlhagenBawFxAnalytics<T> {
    let s0 = spec.spot_fx_s0;
    let k = spec.strike_k;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.fx_volatility_sigma;
    let t = spec.maturity_years_t;
    use ql_instruments::BaroneAdesiWhaleyEngine as Baw;
    let euro_call = crate::garman_kohlhagen_price(s0, k, sig, t, rd, rf, true);
    let q2 = Baw::quadratic_exponent(rd, rf, sig, t, true);
    let am_call = Baw::price(s0, k, rd, rf, sig, t, true);

    GarmanKohlhagenBawFxAnalytics {
        european_garman_kohlhagen_call: euro_call,
        baw_quadratic_exponent_q2: q2,
        american_early_exercise_premium: am_call - euro_call,
        american_fx_call_value: am_call,
    }
}
/// Input specification for [Carr and Chou (1997, Risk)](https://spekulant.com.pl/article/Volatility%20products/breakingbarriers.pdf) and
/// Bowie & Carr (1994) Put-Call Symmetry (PCS) static replication of a down-and-out
/// FX call option using a vanilla call and a reflected geometric-strike put.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouSymmetryBarrierReplicationSpec<T: Real> {
    /// Spot FX rate $S_0 > H$ (e.g., $1.12$).
    pub spot_fx_s0: T,
    /// Call strike $K > H$ (e.g., $1.10$).
    pub strike_k: T,
    /// Lower knock-out barrier $H < \min(S_0, K)$ (e.g., $1.02$).
    pub down_barrier_h: T,
    /// Domestic risk-free rate $r_d$ (e.g., $0.034$).
    pub domestic_rate_rd: T,
    /// Foreign risk-free rate $r_f$ (e.g., $0.028$).
    pub foreign_rate_rf: T,
    /// Implied volatility $\sigma_K$ at the primary strike $K$ (e.g., $0.115$).
    pub call_strike_volatility_sigma_k: T,
    /// Implied volatility $\sigma_{K^*}$ at the reflected put strike $K^* = H^2 / K$ (e.g., $0.132$).
    pub reflected_put_volatility_sigma_star: T,
    /// Option maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_carr_chou_put_call_symmetry_static_barrier_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouSymmetryBarrierReplicationAnalytics<T: Real> {
    /// Geometric reflected put strike $K^* = H^2 / K < H$.
    pub reflected_put_strike_k_star: T,
    /// Static replication put notional ratio $(K / H) \cdot (H / S_0)^{2(r_d - r_f)/\bar{\sigma}^2}$.
    pub reflected_put_hedge_weight: T,
    /// Primary vanilla Garman–Kohlhagen call value $C(S_0, K, \sigma_K)$.
    pub primary_vanilla_call_value: T,
    /// Down-and-out call, bounded by the primary call for a two-volatility proxy.
    pub static_replicated_down_and_out_call: T,
}

/// For a common volatility the image term is the reflected put with
/// domestic and foreign rates interchanged. Use the absorbing transition
/// law directly to avoid subtracting nearly equal values at the barrier.
/// With distinct smile quotes the weighted put is a proxy. Restrict its
/// deduction to the primary call value. Monitoring includes time zero.
pub fn evaluate_carr_chou_put_call_symmetry_static_barrier_replication<T: Real>(
    spec: &CarrChouSymmetryBarrierReplicationSpec<T>,
) -> CarrChouSymmetryBarrierReplicationAnalytics<T> {
    let s0 = spec.spot_fx_s0;
    let k = spec.strike_k;
    let h = spec.down_barrier_h;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig_k = spec.call_strike_volatility_sigma_k;
    let sig_star = spec.reflected_put_volatility_sigma_star;
    let t = spec.maturity_years_t;
    let k_star = mul_ratio(h, h, k);
    let call_val = crate::garman_kohlhagen_price(s0, k, sig_k, t, rd, rf, true);
    let sigma = hypot(sig_k, sig_star);
    let touched = s0.val() <= h.val();
    let w_put = if sigma.val() == 0. || touched || t.val() == 0. {
        k / h
    } else {
        forward_level(k / h, (rd - rf) * 4. / sigma * (log_ratio(h, s0) / sigma))
    };
    let doc_val = if touched {
        T::zero()
    } else if t.val() == 0. || sigma.val() == 0. {
        let carry = (rd - rf) * t;
        if forward_gap(s0, h, carry, forward_level(s0, carry)).val() <= 0. {
            T::zero()
        } else {
            call_val
        }
    } else if sig_k.same_value_and_risk(&sig_star) {
        let out = crate::vv_barrier::FlatOut {
            dd: (-rd * t).exp(),
            df: (-rf * t).exp(),
            t,
            k,
            h,
            up: false,
            call: true,
        };
        ql_ad::TapeScope::rollback_on_err(|| out.price_and_survival(s0, sig_k)).map_or_else(
            |_| T::from_f64(f64::NAN),
            |(value, _)| value.min_val(call_val),
        )
    } else {
        let put = crate::garman_kohlhagen_price(s0, k_star, sig_star, t, rf, rd, false);
        (call_val - w_put * put).max_val(T::zero())
    };

    CarrChouSymmetryBarrierReplicationAnalytics {
        reflected_put_strike_k_star: k_star,
        reflected_put_hedge_weight: w_put,
        primary_vanilla_call_value: call_val,
        static_replicated_down_and_out_call: doc_val,
    }
}
/// Input specification for the Piterbarg (2006, *Risk* 19(5), *"Smiling Hybrids"*), Sippel &
/// Ohkoshi (2002), and Andersen & Piterbarg (2010, Vol. III, Ch. 27) Power Reverse Dual
/// Currency (PRDC) multi-currency FX-IR hybrid coupon and Bermudan cancelability engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargPrdcHybridSmileCouponSpec<T: Real> {
    /// Current spot FX rate $S_0 > 0$ (domestic per unit foreign, e.g., $104.0$ vs. initial $S_{\text{init}} = 100.0$).
    pub spot_fx_s0: T,
    /// Domestic (e.g., JPY) continuous interest rate $r_d$ (e.g., $0.008$).
    pub domestic_rate_rd: T,
    /// Foreign (e.g., USD) continuous interest rate $r_f$ (e.g., $0.044$).
    pub foreign_rate_rf: T,
    /// Foreign coupon gearing weight $g_f > 0$ (e.g., $0.12$).
    pub foreign_coupon_gearing_gf: T,
    /// Domestic coupon floor strike weight $g_d > 0$ (e.g., $0.08$).
    pub domestic_coupon_strike_gd: T,
    /// Spot FX volatility $\sigma_S > 0$ (e.g., $0.115$).
    pub fx_spot_volatility_sigma_s: T,
    /// Interest-rate differential volatility $\sigma_{ir} > 0$ (e.g., $0.012$).
    pub rate_diff_volatility_sigma_ir: T,
    /// FX vs. interest-rate differential correlation $\rho_{S,ir} \in (-1, 1)$ (e.g., $0.35$).
    pub fx_ir_correlation_rho: T,
    /// Coupon maturity $T > 0$ in years (e.g., $10.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargPrdcHybridSmileCouponAnalytics<T: Real> {
    /// Effective FX strike $K_{\text{FX}} = 100 \cdot (g_d / g_f)$.
    pub effective_fx_strike_k: T,
    /// Annualized FX-IR hybrid forward FX volatility $\sigma_{\text{hyb}}(T)$.
    pub hybrid_effective_fx_volatility: T,
    /// Discounted PRDC exotic FX call coupon present value $V_{\text{coupon}}(T)$.
    pub discounted_prdc_coupon_pv: T,
    /// Proxy for net PRDC value after issuer cancellation $V_{\text{net}}^{\text{PRDC}}(T)$.
    pub cancelable_prdc_net_value: T,
}

/// Evaluates the Piterbarg (2006) and Andersen & Piterbarg (2010, Prop. 27.2.1) multi-currency
/// FX-IR hybrid integrated variance under the domestic $T$-forward measure:
/// $$V_{\text{hyb}}(T) = \sigma_S^2 T + \rho_{S,ir}\sigma_S\sigma_{ir} T^2 + \frac{1}{3}\sigma_{ir}^2 T^3,$$
/// and prices the long-dated PRDC coupon option $C_T = \max\big(g_f \frac{S_T}{100} - g_d, 0\big)$.
pub fn evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation<T: Real>(
    spec: &PiterbargPrdcHybridSmileCouponSpec<T>,
) -> PiterbargPrdcHybridSmileCouponAnalytics<T> {
    let s0 = spec.spot_fx_s0;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let gf = spec.foreign_coupon_gearing_gf;
    let gd = spec.domestic_coupon_strike_gd;
    let sig_s = spec.fx_spot_volatility_sigma_s;
    let sig_ir = spec.rate_diff_volatility_sigma_ir;
    let rho = spec.fx_ir_correlation_rho;
    let t = spec.maturity_years_t;

    let reference = T::from_f64(100.);
    let k_fx = fx_strike(reference, gd, gf);
    let sig_hyb = hybrid_vol(sig_s, sig_ir * t, T::zero(), rho, T::zero());
    let rate = mul_ratio(gf, s0, reference);
    let growth = (rd - rf) * t;
    let coupon_pv = coupon_call(rate, gd, growth, sig_hyb, t, (-rd * t).exp());
    // Retain the single-coupon cancellation proxy. No exercise schedule is supplied.
    let f = forward_level(rate, growth);
    let gap = forward_gap(rate, gd, growth, f);
    let nd2 = if t.val() <= 0. || sig_hyb.val() <= 0. {
        if gap.val() > 0. { T::one() } else { T::zero() }
    } else {
        ql_vol::black76_digital_with_difference(f, gd, gap, sig_hyb * t.sqrt(), T::one(), true)
    };
    let net_prdc = coupon_pv * (T::one() - T::from_f64(0.5) * nd2);

    PiterbargPrdcHybridSmileCouponAnalytics {
        effective_fx_strike_k: k_fx,
        hybrid_effective_fx_volatility: sig_hyb,
        discounted_prdc_coupon_pv: coupon_pv,
        cancelable_prdc_net_value: net_prdc,
    }
}
/// Input specification for the Lipton (2001, *Mathematical Methods for Foreign
/// Exchange*) & Castagna (2010) FX Double-No-Touch (DNT) & One-Touch Vanna-Volga
/// Survival Probability engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec<T: Real> {
    /// Spot FX rate $S_0 > 0$.
    pub spot_fx_s0: T,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_barrier_l: T,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_barrier_u: T,
    /// Domestic interest rate $r_d$.
    pub domestic_rate_rd: T,
    /// Foreign interest rate $r_f$.
    pub foreign_rate_rf: T,
    /// At-the-money volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma: T,
    /// 25-delta Risk Reversal volatility quote $\text{RR}_{25}$.
    pub risk_reversal_25d_rr: T,
    /// 25-delta Butterfly volatility quote $\text{BF}_{25} > 0$.
    pub butterfly_25d_bf: T,
}

/// Analytics returned by [`evaluate_lipton_castagna_fx_double_no_touch_vanna_volga`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics<T: Real> {
    /// Flat-volatility theoretical DNT price $P_{\text{TV}}^{\text{DNT}}$.
    pub theoretical_flat_vol_dnt_value: T,
    /// Vanna-Volga smile overhedge adjustment $\Delta_{\text{VV}}^{\text{DNT}}$.
    pub vanna_volga_smile_adjustment: T,
    /// Smile-adjusted FX Double-No-Touch fair value $V_{\text{DNT}}^{\text{VV}}$.
    pub vanna_volga_dnt_fair_value: T,
    /// Implied Double-One-Touch knock-in complement $e^{-r_d T} - V_{\text{DNT}}^{\text{VV}}$.
    pub implied_double_one_touch_value: T,
}

/// Half-year FX double-no-touch with a flat-volatility bridge valuation.
/// The first-harmonic skew and curvature weights are a smile proxy. The
/// adjustment is limited to the available discounted cash on either side.
pub fn evaluate_lipton_castagna_fx_double_no_touch_vanna_volga<T: Real>(
    spec: &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec<T>,
) -> LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics<T> {
    let t = T::from_f64(0.5);
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.atm_volatility_sigma;
    let cash = double_barrier_cash(
        [spec.spot_fx_s0, spec.lower_barrier_l, spec.upper_barrier_u],
        [rd, rf],
        sig,
        t,
        |x, width| {
            let pi = std::f64::consts::PI;
            let mode = (x * pi).sin();
            let asym = (x * 2. - T::one()) + (rd - rf) * 0.15;
            let curvature = sig * t * (pi * pi) / (width * width);
            mode * (spec.risk_reversal_25d_rr * 0.5 * asym - spec.butterfly_25d_bf * curvature)
        },
    );
    LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics {
        theoretical_flat_vol_dnt_value: cash.tv_double_no_touch_pv,
        vanna_volga_smile_adjustment: cash.vanna_volga_overhedge_adjustment,
        vanna_volga_dnt_fair_value: cash.smile_adjusted_dnt_pv,
        implied_double_one_touch_value: cash.smile_adjusted_dot_pv,
    }
}

fn nonnegative_or_nan<T: Real>(value: T) -> T {
    if value.val() >= 0. && value.all_lanes_finite() {
        value
    } else {
        T::from_f64(f64::NAN)
    }
}

fn fraction_or_nan<T: Real>(value: T) -> T {
    if value.val() <= 1. {
        nonnegative_or_nan(value)
    } else {
        T::from_f64(f64::NAN)
    }
}

fn share<T: Real>(amount: T, total: T) -> T {
    if total.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        amount / total
    }
}

fn regime_probability<T: Real>(index: T) -> T {
    if index.val() < 0. {
        let e = index.exp();
        e / (T::one() + e)
    } else {
        T::one() / (T::one() + (-index).exp())
    }
}

/// Della Corte, Ramadorai & Sarno volatility premium and a single-currency
/// forecast scenario. Volatilities and rates are annualized decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec<T: Real> {
    /// Prior realized FX volatility over a matching horizon.
    pub realized_fx_volatility_rv: T,
    /// Model-free option-implied FX volatility swap strike.
    pub model_free_implied_fx_vol_iv: T,
    /// Compatibility input. The supplied swap strike already incorporates the smile.
    pub butterfly_25d_smile_convexity_bf: T,
    /// Foreign-minus-domestic carry.
    pub forward_discount_carry_idiff: T,
    /// Scenario slope of annual spot appreciation on the volatility premium.
    pub vrp_spot_predictability_beta: T,
    /// Compatibility input. The forecast has no separate hedging-demand term.
    pub volatility_insurance_hedging_gamma: T,
    /// Forecast horizon in years.
    pub horizon_years_tau: T,
}

/// Analytics returned by [`evaluate_della_corte_ramadorai_sarno_fx_volatility_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics<T: Real> {
    /// Supplied model-free FX volatility swap rate.
    pub model_free_fx_volatility_swap_rate: T,
    /// FX Volatility Risk Premium $\text{VRP}_t^{\text{FX}} = RV_t - SW_t^{\text{FX}}$ (negative when insurance is expensive).
    pub fx_volatility_risk_premium_vrp: T,
    /// Predicted fractional foreign currency appreciation over the horizon.
    pub predicted_spot_fx_appreciation: T,
    /// Expected excess return on the foreign currency, per unit of spot.
    pub vrp_strategy_expected_excess_return: T,
}

/// [Della Corte, Ramadorai & Sarno](https://spiral.imperial.ac.uk/server/api/core/bitstreams/c988ac14-6658-4c33-aa07-b4a8d70e94a1/content),
/// equation (5) and section 3. Use lagged realized volatility for the physical
/// expectation. The caller prescribes a linear spot forecast. Add first-order
/// interest carry to obtain the excess return on a long foreign forward.
#[inline]
pub fn evaluate_della_corte_ramadorai_sarno_fx_volatility_premium<T: Real>(
    spec: &DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec<T>,
) -> DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics<T> {
    let iv = nonnegative_or_nan(spec.model_free_implied_fx_vol_iv);
    let vrp = nonnegative_or_nan(spec.realized_fx_volatility_rv) - iv;
    let appreciation = spec.vrp_spot_predictability_beta * vrp;
    let tau = nonnegative_or_nan(spec.horizon_years_tau);

    DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics {
        model_free_fx_volatility_swap_rate: iv,
        fx_volatility_risk_premium_vrp: vrp,
        predicted_spot_fx_appreciation: appreciation * tau,
        vrp_strategy_expected_excess_return: (appreciation + spec.forward_discount_carry_idiff)
            * tau,
    }
}

/// Input specification for the Lustig, Roussanov & Verdelhan (2014, *Journal of
/// Financial Economics* 111(3), "Countercyclical Currency Risk Premia") Dollar
/// Carry Trade Conditional on Average U.S. Forward Discount & Countercyclical
/// Currency Excess Returns engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigRoussanovVerdelhanDollarCarrySpec<T: Real> {
    /// U.S. short-term risk-free interest rate $r_{\$,t}$.
    pub us_short_rate_r_usd: T,
    /// Equal-weighted basket foreign short-term interest rate $\bar{r}_{*,t} = \frac{1}{N}\sum_{i=1}^N r_{i,t}$.
    pub basket_foreign_short_rate_r_star: T,
    /// Annualized volatility of the U.S. log stochastic discount factor.
    pub us_sdf_volatility_sigma_us: T,
    /// Root mean square of annualized foreign log-SDF volatilities.
    pub foreign_sdf_volatility_sigma_star: T,
    /// Compatibility input for the separate empirical regression.
    pub us_recession_macro_slowdown_z: T,
    /// Compatibility input for the separate empirical regression.
    pub afd_predictability_slope_beta: T,
}

/// Analytics returned by [`evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigRoussanovVerdelhanDollarCarryAnalytics<T: Real> {
    /// Average Forward Discount against the USD $\overline{AFD}_t = \bar{r}_{*,t} - r_{\$,t}$.
    pub average_forward_discount_afd: T,
    /// Long foreign (+1), short foreign (−1) or flat at zero discount.
    pub dollar_carry_position_weight: T,
    /// Annual expected log excess return on the foreign basket.
    pub expected_basket_excess_return: T,
    /// Expected return of the conditional Dollar Carry trade $w_{\text{DC},t} \, \mathbb{E}_t[rx_{\text{DOL},t+1}]$.
    pub conditional_dollar_carry_expected_return: T,
}

fn carry_position<T: Real>(signal: T) -> T {
    if signal.val() == 0. {
        T::zero()
    } else {
        T::from_f64(signal.val().signum())
    }
}

fn log_currency_premium<T: Real>(domestic: T, foreign: T) -> T {
    if [domestic, foreign]
        .iter()
        .any(|s| !s.all_lanes_finite() || s.val() < 0.)
    {
        return T::from_f64(f64::NAN);
    }
    let half = ql_ad::ScaledJetCoeff::from_f64(0.5);
    T::sum_products(&[(half, [domestic, domestic]), (-half, [foreign, foreign])])
}

/// [Lustig, Roussanov & Verdelhan](https://conference.nber.org/confer/2012/APs12/Lustig_Roussanov_Verdelhan.pdf#page=18),
/// section 3.1. With complete markets and lognormal pricing kernels, half
/// the difference in log-SDF variances already includes carry and appreciation.
/// The sign of the average forward discount determines the position.
#[inline]
pub fn evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry<T: Real>(
    spec: &LustigRoussanovVerdelhanDollarCarrySpec<T>,
) -> LustigRoussanovVerdelhanDollarCarryAnalytics<T> {
    let afd = spec.basket_foreign_short_rate_r_star - spec.us_short_rate_r_usd;
    let weight = carry_position(afd);
    let rx = log_currency_premium(
        spec.us_sdf_volatility_sigma_us,
        spec.foreign_sdf_volatility_sigma_star,
    );

    LustigRoussanovVerdelhanDollarCarryAnalytics {
        average_forward_discount_afd: afd,
        dollar_carry_position_weight: weight,
        expected_basket_excess_return: rx,
        conditional_dollar_carry_expected_return: weight * rx,
    }
}

/// Input specification for the Mueller, Tahbaz-Salehi & Vedolin (2017, *Journal
/// of Finance* 72(3), 1213–1252, "Exchange Rates and Monetary Policy
/// Uncertainty") FOMC Announcement-Window FX Excess Return and Monetary Policy
/// Uncertainty Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerTahbazSalehiVedolinFomcFxSpec<T: Real> {
    /// Short-dated interest-rate option Monetary Policy Uncertainty index.
    pub monetary_policy_uncertainty_sigma_mpu: T,
    /// Foreign minus US short-term interest rate differential $i^* - i_{\text{USD}}$.
    pub foreign_minus_us_rate_differential_di: T,
    /// Baseline FOMC announcement-day short-USD drift.
    pub baseline_fomc_drift_alpha: T,
    /// Unconditional MPU loading on FOMC currency excess returns.
    pub mpu_return_loading_beta_mpu: T,
    /// Conditional carry-times-MPU interaction slope.
    pub carry_mpu_interaction_slope_beta_c: T,
    /// Global dealer balance-sheet intermediary risk aversion $\gamma_{\text{dealer}} > 0$.
    pub dealer_intermediary_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerTahbazSalehiVedolinFomcFxAnalytics<T: Real> {
    /// Unconditional FOMC announcement-window short-USD excess return (in bps).
    pub unconditional_fomc_fx_return_bps: T,
    /// Carry-conditional MPU interaction premium on FOMC days (in bps).
    pub carry_conditional_mpu_premium_bps: T,
    /// Total expected FOMC announcement-day currency excess return (in bps).
    pub total_fomc_announcement_fx_premium_bps: T,
}

/// FOMC announcement-window scenario motivated by [Mueller, Tahbaz-Salehi
/// & Vedolin (2017)](https://doi.org/10.1111/jofi.12499). The caller specifies
/// the drift, uncertainty and carry loadings, and the dealer multiplier.
/// $$\text{ER}_{\text{FOMC,bps}} = 10^4 \gamma_{\text{dealer}}\left[\alpha_{\text{FOMC}} + \beta_{\text{mpu}}\sigma_{\text{MPU}} + \beta_{\text{carry}}\sigma_{\text{MPU}}(i^* - i_{\text{USD}})\right].$$
#[inline]
pub fn evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty<T: Real>(
    spec: &MuellerTahbazSalehiVedolinFomcFxSpec<T>,
) -> MuellerTahbazSalehiVedolinFomcFxAnalytics<T> {
    let mpu = nonnegative_or_nan(spec.monetary_policy_uncertainty_sigma_mpu);
    let di = spec.foreign_minus_us_rate_differential_di;
    let scale = nonnegative_or_nan(spec.dealer_intermediary_risk_aversion_gamma) * 10_000.;
    let uncond_bps =
        scale * (spec.baseline_fomc_drift_alpha + spec.mpu_return_loading_beta_mpu * mpu);
    let carry_int_bps = scale * (spec.carry_mpu_interaction_slope_beta_c * mpu * di);

    MuellerTahbazSalehiVedolinFomcFxAnalytics {
        unconditional_fomc_fx_return_bps: uncond_bps,
        carry_conditional_mpu_premium_bps: carry_int_bps,
        total_fomc_announcement_fx_premium_bps: uncond_bps + carry_int_bps,
    }
}

/// Input specification for the Verdelhan (2010, *Journal of Finance* 65(1),
/// 123–146, "A Habit-Based Explanation of the Exchange Rate Risk Premium")
/// Two-Country External Habit Surplus Consumption FX Forward Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerdelhanHabitExchangeRateSpec<T: Real> {
    /// Domestic surplus consumption ratio, positive and at most one.
    pub domestic_surplus_consumption_ratio_sd: T,
    /// Foreign surplus consumption ratio, positive and at most one.
    pub foreign_surplus_consumption_ratio_sf: T,
    /// Steady-state surplus consumption ratio.
    pub steady_state_surplus_ratio_sbar: T,
    /// Nonnegative utility curvature.
    pub utility_curvature_gamma: T,
    /// Annual consumption growth volatility.
    pub consumption_volatility_sigma_c: T,
    /// Fraction of the frictionless premium removed by the trade wedge.
    pub international_trade_cost_wedge_tau: T,
}

/// Analytics returned by [`evaluate_verdelhan_external_habit_fx_forward_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerdelhanHabitExchangeRateAnalytics<T: Real> {
    /// Domestic minus foreign real interest rate differential $r_{d,t} - r_{f,t}$ (in bps).
    pub real_interest_rate_differential_bps: T,
    /// Expected bilateral FX carry excess return $\mathbb{E}_t[rx_{t+1}^{\text{FX}}]$ (in bps).
    pub expected_habit_fx_excess_return_bps: T,
    /// Scenario UIP slope, NaN outside the linear region or at zero variance.
    pub implied_fama_uip_slope: T,
}

/// [Verdelhan (2010)](https://users.ssc.wisc.edu/~cengel/IMF/VerdelhanJF2010.pdf#page=9),
/// equations (1)–(5). Before the trade wedge, expected log excess equals
/// half the home-minus-foreign log SDF variance. The sensitivity vanishes
/// above the surplus cutoff. The scenario fixes the linear rate loading at
/// 0.45 times the variance scale, then attenuates rates by 1−τ/2 and
/// excess by 1−τ. The UIP slope refers to the common linear region only.
#[inline]
pub fn evaluate_verdelhan_external_habit_fx_forward_premium<T: Real>(
    spec: &VerdelhanHabitExchangeRateSpec<T>,
) -> VerdelhanHabitExchangeRateAnalytics<T> {
    let sd = spec.domestic_surplus_consumption_ratio_sd;
    let sf = spec.foreign_surplus_consumption_ratio_sf;
    let sbar = spec.steady_state_surplus_ratio_sbar;
    if [sd, sf, sbar]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0. || x.val() > 1.)
    {
        let nan = T::from_f64(f64::NAN);
        return VerdelhanHabitExchangeRateAnalytics {
            real_interest_rate_differential_bps: nan,
            expected_habit_fx_excess_return_bps: nan,
            implied_fama_uip_slope: nan,
        };
    }
    let gamma = nonnegative_or_nan(spec.utility_curvature_gamma);
    let sigma = nonnegative_or_nan(spec.consumption_volatility_sigma_c);
    let tau = fraction_or_nan(spec.international_trade_cost_wedge_tau);
    let one = T::one();
    let loading = mul_ratio(gamma, sigma, sbar);
    let scale = loading * loading * 10000.;
    let cutoff = (one - sbar * sbar) * 0.5;
    let (a, b) = (log_ratio(sd, sbar), log_ratio(sf, sbar));
    let gap = log_ratio(sf, sd);
    let linear = a.val() <= cutoff.val() && b.val() <= cutoff.val();
    let effective = if linear {
        gap
    } else {
        b.min_val(cutoff) - a.min_val(cutoff)
    };
    let ir_diff_bps = scale * (gap * 0.55 - effective) * (one - tau * 0.5);
    let fx_rp_bps = scale * effective * (one - tau);
    let beta_uip = if linear && scale.val() > 0. {
        one - (one - tau) / ((one - tau * 0.5) * 0.45)
    } else {
        T::from_f64(f64::NAN)
    };

    VerdelhanHabitExchangeRateAnalytics {
        real_interest_rate_differential_bps: ir_diff_bps,
        expected_habit_fx_excess_return_bps: fx_rp_bps,
        implied_fama_uip_slope: beta_uip,
    }
}

/// Input specification for the Burnside, Eichenbaum, Kleshchelski & Rebelo
/// (2011, *Review of Financial Studies* 24(3), 853–899, "Do Peso Problems
/// Explain the Returns to the Carry Trade?") Crash-Hedged FX Carry Trade and
/// Peso-State SDF Jump Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnsideEichenbaumRebeloPesoCarrySpec<T: Real> {
    /// Annual simple carry, foreign minus domestic, per unit of spot.
    pub interest_rate_differential_carry: T,
    /// Annual Peso-state currency crash probability.
    pub peso_disaster_probability_p: T,
    /// Foreign currency fractional depreciation in a Peso crash.
    pub disaster_currency_depreciation_d: T,
    /// Forward-value put premium paid in either state, per unit of spot.
    pub otm_put_option_premium_cost: T,
    /// Maximum fractional currency loss after the put payoff.
    pub otm_put_moneyness_floor_loss: T,
    /// Annual conditional return volatility in the normal state.
    pub normal_fx_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnsideEichenbaumRebeloPesoCarryAnalytics<T: Real> {
    /// Expected excess return of the unhedged carry trade (including Peso crash, in bps).
    pub unhedged_carry_expected_return_bps: T,
    /// Expected excess return of the OTM-put-protected hedged carry trade (in bps).
    pub put_protected_hedged_carry_return_bps: T,
    /// Crash to normal SDF ratio pricing the unhedged carry. NaN when no
    /// unique, strictly positive ratio exists.
    pub implied_peso_state_sdf_jump_ratio: T,
    /// Sharpe ratio of hedged carry including crash risk. NaN at zero variance.
    pub peso_adjusted_carry_sharpe_ratio: T,
}

/// Two-state scenario based on [Burnside et al.](https://people.duke.edu/~acb8/bekr_app.pdf#page=7),
/// appendix 6.2. The normal state has zero mean currency move, a constant
/// discount factor and no put exercise. The crash loss is deterministic.
/// Only unhedged carry enters the Euler equation for the SDF ratio.
#[inline]
pub fn evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf<T: Real>(
    spec: &BurnsideEichenbaumRebeloPesoCarrySpec<T>,
) -> BurnsideEichenbaumRebeloPesoCarryAnalytics<T> {
    let nan = T::from_f64(f64::NAN);
    let carry = spec.interest_rate_differential_carry;
    let p = spec.peso_disaster_probability_p;
    let d = spec.disaster_currency_depreciation_d;
    let cap = spec.otm_put_moneyness_floor_loss;
    let premium = spec.otm_put_option_premium_cost;
    let sigma = spec.normal_fx_volatility_sigma;
    let p = if (0.0..=1.0).contains(&p.val()) && (0.0..=1.0).contains(&d.val()) {
        p
    } else {
        nan
    };
    let q = T::one() - p;
    let loss = if cap.val() >= 0. && premium.val() >= 0. {
        cap.min_val(d)
    } else {
        nan
    };
    let m_ratio = if p.val() > 0. && q.val() > 0. && carry.val() > 0. && d.val() > carry.val() {
        mul_ratio(carry / (d - carry), q, p)
    } else {
        nan
    };
    let hedged = carry - premium - p * loss;
    // Scale q (σ² + p loss²) before the square root. Taking an active
    // square root of p separately would erase the boundary derivative.
    let scale = sigma.val().max(p.val().sqrt() * loss.val());
    let sharpe = if sigma.val() >= 0. && q.val() > 0. && scale > 0. {
        let w = ql_ad::ScaledJetCoeff::from_f64(1.) / scale / scale;
        let var = T::sum_products(&[(w, [sigma, sigma, T::one()]), (w, [p, loss, loss])]);
        hedged / ((q * var).sqrt() * scale)
    } else {
        nan
    };

    BurnsideEichenbaumRebeloPesoCarryAnalytics {
        unhedged_carry_expected_return_bps: (carry - p * d) * 10_000.,
        put_protected_hedged_carry_return_bps: hedged * 10_000.,
        implied_peso_state_sdf_jump_ratio: m_ratio,
        peso_adjusted_carry_sharpe_ratio: sharpe,
    }
}

/// Specification for the Ready, Roussanov & Ward (2017, *Journal of
/// Monetary Economics* 85, 69–86) commodity-exporter vs. complex-goods
/// producer currency carry and trade-shipping friction model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadyRoussanovWardCommodityFxSpec<T: Real> {
    /// Net commodity export specialization fraction.
    pub commodity_export_specialization: T,
    /// Global shipping / trade capacity utilization $u_{\text{ship}}$ (e.g., `0.68`).
    pub shipping_capacity_utilization: T,
    /// Risk aversion / consumption curvature $\gamma$ (e.g., `4.5`).
    pub risk_aversion_gamma: T,
    /// Global productivity shock volatility $\sigma_g$ (e.g., `0.024`).
    pub global_productivity_vol: T,
    /// Commodity supply shock volatility $\sigma_y$ (e.g., `0.032`).
    pub commodity_supply_vol: T,
}

/// Analytics returned by [`evaluate_ready_roussanov_ward_commodity_importer_exporter_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadyRoussanovWardCommodityFxAnalytics<T: Real> {
    /// Endogenous real interest rate differential $r_{\text{comm}} - r_{\text{manuf}}$ in bps.
    pub real_interest_rate_differential_bps: T,
    /// Commodity-vs-manufactured currency carry risk premium in bps.
    pub commodity_currency_carry_premium_bps: T,
    /// Safe-haven precautionary savings yield compression of the manufactured-goods producer in bps.
    pub safe_haven_precautionary_discount_bps: T,
    /// Implied real exchange rate terms-of-trade beta.
    pub terms_of_trade_fx_beta: T,
}

/// Commodity-trade scenario motivated by [Ready et al.](https://conference.nber.org/confer/2013/CWf13/Ready_Roussanov_Ward.pdf).
/// Shipping utilization increases specialization exposure by up to 85%.
/// The 30%, 55% and 40% supply-variance loadings are assumptions.
/// Annualized volatilities generate annual basis-point premia.
#[inline(always)]
pub fn evaluate_ready_roussanov_ward_commodity_importer_exporter_fx<T: Real>(
    spec: &ReadyRoussanovWardCommodityFxSpec<T>,
) -> ReadyRoussanovWardCommodityFxAnalytics<T> {
    let iota = fraction_or_nan(spec.commodity_export_specialization);
    let u_ship = fraction_or_nan(spec.shipping_capacity_utilization);
    let gamma = nonnegative_or_nan(spec.risk_aversion_gamma);
    let sig_g = nonnegative_or_nan(spec.global_productivity_vol);
    let sig_y = nonnegative_or_nan(spec.commodity_supply_vol);
    let half_gamma_g1 = gamma * (gamma + 1.) * 0.5;
    let sig_g2 = sig_g * sig_g;
    let sig_y2 = sig_y * sig_y;
    let tot_beta = iota * (u_ship * 0.85 + 1.);
    let prec_manuf = half_gamma_g1 * (sig_g2 * (u_ship + 1.) + sig_y2 * 0.3);
    let prec_comm = half_gamma_g1 * sig_y2 * (T::one() - iota * 0.55);
    let rate_diff_bps = (prec_manuf - prec_comm) * 10_000.;
    let carry_prem_bps = gamma * tot_beta * (sig_g2 + sig_y2 * 0.4) * 10_000.;
    let safe_haven_bps = prec_manuf * 10_000.;

    ReadyRoussanovWardCommodityFxAnalytics {
        real_interest_rate_differential_bps: rate_diff_bps,
        commodity_currency_carry_premium_bps: carry_prem_bps,
        safe_haven_precautionary_discount_bps: safe_haven_bps,
        terms_of_trade_fx_beta: tot_beta,
    }
}
/// Engel (2016) level decomposition. The real exchange rate is the
/// domestic price of a foreign basket. The quoted differential is home
/// minus foreign, so the carry on a foreign deposit has the opposite sign.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxLevelRiskPremiumReversalSpec<T: Real> {
    /// Home-minus-foreign real interest rate differential $\hat{r}_t$ in bps (e.g., `180.0`).
    pub real_rate_differential_bps: T,
    /// Short-horizon liquidity / safety demand shock $z_{\text{liq},t}$ (e.g., `0.45`).
    pub short_run_liquidity_shock: T,
    /// Interest-rate differential persistence $\rho_r \in (0, 1)$ (e.g., `0.86`).
    pub rate_differential_persistence: T,
    /// Long-horizon risk-premium reversal decay speed $\phi_{\text{rev}}$ (e.g., `0.32`).
    pub reversal_decay_speed: T,
    /// Evaluation horizon $k$ in years for cumulative FX excess return (e.g., `4.0`).
    pub horizon_years: T,
}

/// Analytics returned by [`evaluate_engel_interest_rate_fx_level_risk_premium_reversal`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxLevelRiskPremiumReversalAnalytics<T: Real> {
    /// Short-run (1-year) expected foreign currency excess return $\lambda_t$ in bps.
    pub short_run_fx_risk_premium_bps: T,
    /// Infinite-horizon cumulative risk-premium sum $E_t \sum_{j=0}^\infty \lambda_{t+j}$ in bps.
    pub infinite_horizon_cumulative_rp_bps: T,
    /// Transitory real exchange rate level over-appreciation relative to UIP path in bps.
    pub real_fx_level_excess_strength_bps: T,
    /// Horizon-$k$ expected forward risk premium $\lambda_{t,k}$ in bps (reversing sign at long $k$).
    pub horizon_k_forward_risk_premium_bps: T,
}

/// Two exponential scenarios for [Engel’s level identity](https://users.ssc.wisc.edu/~cengel/PublishedPapers/AERExchangeRates.pdf).
/// The initial foreign excess is 65% of foreign carry plus 85 bp per shock.
/// The reversal removes 55% of cumulative foreign carry across annual dates
/// at speed φ. The fast component decays at 1.15 per year. Sum that same
/// path from date zero, including the first premium.
#[inline]
pub fn evaluate_engel_interest_rate_fx_level_risk_premium_reversal<T: Real>(
    spec: &EngelFxLevelRiskPremiumReversalSpec<T>,
) -> EngelFxLevelRiskPremiumReversalAnalytics<T> {
    let one = T::one();
    let rate = -spec.real_rate_differential_bps;
    let rho = spec.rate_differential_persistence;
    let phi = nonnegative_or_nan(spec.reversal_decay_speed);
    let k = nonnegative_or_nan(spec.horizon_years);
    let lambda_1_bps = rate * 0.65 + spec.short_run_liquidity_shock * 85.;
    let slow_sum = if phi.val() == 0. {
        T::zero()
    } else if rho.val().abs() < 1. {
        rate * 0.55 / (one - rho)
    } else {
        T::from_f64(f64::NAN)
    };
    let slow = -slow_sum * (-phi).exp_m1();
    let fast = lambda_1_bps + slow;
    let rev_sum_bps = fast / -(-1.15_f64).exp_m1() - slow_sum;
    let excess_level_bps = -rev_sum_bps;
    let decay = (-k * 1.15).exp();
    let lambda_k_bps = lambda_1_bps * decay + slow * (decay - (-phi * k).exp());

    EngelFxLevelRiskPremiumReversalAnalytics {
        short_run_fx_risk_premium_bps: lambda_1_bps,
        infinite_horizon_cumulative_rp_bps: rev_sum_bps,
        real_fx_level_excess_strength_bps: excess_level_bps,
        horizon_k_forward_risk_premium_bps: lambda_k_bps,
    }
}
/// Specification for the Bansal & Dahlquist (2000, *Journal of International Economics*
/// 51(1), 115–144) state-dependent Uncovered Interest Parity (UIP) model
/// ("The Forward Premium Puzzle: Different Tales from Developed and Emerging
/// Economies"), capturing the sign switch in Fama slope between low-inflation
/// developed states ($\beta < 0$) and high-inflation emerging states ($\beta > 0$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalDahlquistStateDependentUipSpec<T: Real> {
    /// Domestic-minus-foreign nominal interest differential $i_t^d - i_t^f$ in bps (e.g., `165.0`).
    pub nominal_rate_differential_bps: T,
    /// Foreign annual inflation rate $\pi_t^f$ in decimal (e.g., `0.024`).
    pub foreign_inflation_rate: T,
    /// Institutional development index from zero to one.
    pub institutional_development_score: T,
    /// Global dollar risk-appetite volatility $\sigma_{\text{G}}$ (e.g., `0.11`).
    pub global_dollar_volatility: T,
    /// Country sovereign default / convertibility spread in bps (e.g., `45.0`).
    pub sovereign_risk_spread_bps: T,
}

/// Analytics returned by [`evaluate_bansal_dahlquist_state_dependent_uip_asymmetry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalDahlquistStateDependentUipAnalytics<T: Real> {
    /// State-dependent conditional UIP Fama slope $\beta_{\text{UIP}}(\pi_t^f, g_{\text{dev}})$.
    pub conditional_fama_uip_slope: T,
    /// Expected annualized exchange-rate depreciation in basis points.
    pub expected_fx_depreciation_bps: T,
    /// Expected currency excess return (carry + spot change) in basis points.
    pub expected_currency_excess_return_bps: T,
    /// Smooth regime weight on the developed-market forward-bias anomaly $\in (0, 1)$.
    pub developed_anomaly_regime_weight: T,
}

/// Smooth illustrative interpolation motivated by [Bansal and Dahlquist](https://people.duke.edu/~rb7/bio/JIE2000.pdf).
/// The logit assigns 4.5 per development unit above 0.5, −18 per inflation
/// unit above 6% and −0.004 per sovereign basis point. The scenario slopes
/// are −0.85 times (1+1.5σ) and 0.78. Excess is the domestic carry position.
#[inline]
pub fn evaluate_bansal_dahlquist_state_dependent_uip_asymmetry<T: Real>(
    spec: &BansalDahlquistStateDependentUipSpec<T>,
) -> BansalDahlquistStateDependentUipAnalytics<T> {
    let one = T::one();
    let di_bps = spec.nominal_rate_differential_bps;
    let pi_f = spec.foreign_inflation_rate;
    let g_dev = fraction_or_nan(spec.institutional_development_score);
    let sig_g = nonnegative_or_nan(spec.global_dollar_volatility);
    let sov_bps = spec.sovereign_risk_spread_bps;
    let z_reg = (g_dev - 0.50) * 4.5 - (pi_f - 0.06) * 18. - sov_bps * 0.004;
    let w_dev = regime_probability(z_reg);
    let beta_dev = -(one + sig_g * 1.5) * 0.85;
    let beta_cond = w_dev * beta_dev + (one - w_dev) * 0.78;
    let exp_dep_bps = beta_cond * di_bps;
    let excess_ret_bps = di_bps - exp_dep_bps;

    BansalDahlquistStateDependentUipAnalytics {
        conditional_fama_uip_slope: beta_cond,
        expected_fx_depreciation_bps: exp_dep_bps,
        expected_currency_excess_return_bps: excess_ret_bps,
        developed_anomaly_regime_weight: w_dev,
    }
}
/// Configuration for Jordà & Taylor (2012) FEER-conditioned FX carry trade strategy.
///
/// Reference: Jordà, Ò., & Taylor, A. M. (2012), "The Carry Trade and Fundamentals: Nothing to Fear
/// But FEER Itself", *Journal of International Economics* 88(1), 74–90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JordaTaylorFeerConditionedFxCarryConfig<T: Real> {
    /// Nominal foreign-minus-domestic short rate carry `i_t^* - i_t`.
    pub nominal_interest_carry_spread: T,
    /// Log real exchange rate overvaluation gap relative to Fundamental Equilibrium Exchange Rate (`q_t - q_t^{\text{FEER}}`).
    pub feer_real_overvaluation_gap: T,
    /// Error-correction mean-reversion speed `\phi_{\text{FEER}} > 0` toward FEER equilibrium.
    pub feer_error_correction_speed: T,
    /// Terms-of-trade / net-foreign-asset fundamental drift `\mu_{\text{fund}}`.
    pub fundamental_equilibrium_drift: T,
    /// Unconditional FX return volatility `\sigma_{FX}`.
    pub fx_return_volatility: T,
}

/// Currency-pair state point for [`JordaTaylorFeerConditionedFxCarryReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JordaTaylorCurrencyPairPoint<T: Real> {
    /// FEER overvaluation state `gap_k`.
    pub feer_gap: T,
    /// Naive carry weight (`sign(i^* - i)`).
    pub naive_carry_signal: T,
    /// FEER-conditioned fundamental carry signal.
    pub feer_conditioned_signal: T,
}

/// Output report for [`evaluate_jorda_taylor_feer_conditioned_fx_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JordaTaylorFeerConditionedFxCarryReport<T: Real> {
    /// Expected return of the naive unhedged carry trade (exposed to overvaluation crash risk).
    pub naive_carry_expected_return: T,
    /// Expected return of the Jordà-Taylor FEER-conditioned carry trade.
    pub feer_conditioned_expected_return: T,
    /// Compatibility field. Skewness is unidentified from the supplied
    /// forecast and volatility, so this field is NaN.
    pub crash_skewness_shield_improvement: T,
    /// FEER-conditioned annual return per unit of FX volatility, NaN at zero volatility.
    pub feer_conditioned_sharpe_ratio: T,
    /// 4-state FEER overvaluation profile.
    pub pair_profile: [JordaTaylorCurrencyPairPoint<T>; 4],
}

/// [Jordà & Taylor](https://www.nber.org/papers/w15518) directional carry
/// scenario. Both strategies earn the same underlying annual log excess
/// return. Their positions use the signs of carry and the error-corrected
/// forecast respectively, with no position for a zero signal.
#[inline]
pub fn evaluate_jorda_taylor_feer_conditioned_fx_carry<T: Real>(
    cfg: &JordaTaylorFeerConditionedFxCarryConfig<T>,
) -> JordaTaylorFeerConditionedFxCarryReport<T> {
    let carry = cfg.nominal_interest_carry_spread;
    let sig = cfg.fx_return_volatility;
    let forecast = |gap: T| {
        carry + (cfg.fundamental_equilibrium_drift - cfg.feer_error_correction_speed * gap)
    };
    let naive = carry_position(carry);
    let rx = forecast(cfg.feer_real_overvaluation_gap);
    let conditioned = carry_position(rx) * rx;
    let pair_profile = [-0.10, -0.03, 0.04, 0.12].map(|g| {
        let gap = T::from_f64(g);
        JordaTaylorCurrencyPairPoint {
            feer_gap: gap,
            naive_carry_signal: naive,
            feer_conditioned_signal: carry_position(forecast(gap)),
        }
    });

    JordaTaylorFeerConditionedFxCarryReport {
        naive_carry_expected_return: naive * rx,
        feer_conditioned_expected_return: conditioned,
        crash_skewness_shield_improvement: T::from_f64(f64::NAN),
        feer_conditioned_sharpe_ratio: if sig.val() > 0. {
            conditioned / sig
        } else {
            T::from_f64(f64::NAN)
        },
        pair_profile,
    }
}

/// Lustig, Stathopoulos & Verdelhan bond carry over a fixed one-month
/// holding period. All premia are annualized log excess returns in decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigStathopoulosVerdelhanTermCarryConfig<T: Real> {
    /// Short-horizon 1-month FX carry trade expected excess return $rx_t^{\text{FX}}(0)$.
    pub short_horizon_fx_carry_premium: T,
    /// Domestic (low-rate funding currency) 10-year local bond term premium $TP_d(10)$.
    pub funding_currency_bond_term_premium: T,
    /// Foreign (investment currency) 10-year local bond term premium.
    pub investment_currency_bond_term_premium: T,
    /// Common annual mean-reversion speed for the local bond loadings.
    pub country_factor_mean_reversion: T,
    /// Compatibility input. Both ten-year local term premia are already supplied.
    pub permanent_sdf_component_share: T,
}

impl Default for LustigStathopoulosVerdelhanTermCarryConfig<f64> {
    fn default() -> Self {
        Self {
            short_horizon_fx_carry_premium: 0.048,
            funding_currency_bond_term_premium: 0.024,
            investment_currency_bond_term_premium: -0.012,
            country_factor_mean_reversion: 0.28,
            permanent_sdf_component_share: 0.78,
        }
    }
}

/// Output report for [`evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigStathopoulosVerdelhanTermCarryReport<T: Real> {
    /// Investment minus funding currency ten-year local term premium.
    pub local_bond_term_premium_differential: T,
    /// Ten-year bond-funded currency carry expected excess return.
    pub ten_year_bond_carry_excess_return: T,
    /// One-year minus ten-year carry.
    pub short_minus_long_carry_slope: T,
    /// Fractional reduction in absolute carry at ten years versus short FX.
    /// NaN when the short FX premium is zero.
    pub long_horizon_urp_convergence_ratio: T,
    /// Currency bond carry expected excess return across maturities `[1Y, 2Y, 5Y, 10Y]`.
    pub maturity_carry_excess_returns: [T; 4],
}

/// [Lustig, Stathopoulos & Verdelhan](https://w4.stern.nyu.edu/finance/docs/pdfs/Seminars/1901/1901w-verdelhan.pdf#page=6),
/// equations (2)–(3) and Appendix D.1. Bond carry equals FX carry plus the
/// local bond premium spread. For intermediate tenors assume Vasicek factors
/// with equal variance and reversion. The Jensen terms then cancel and the
/// spread scales with the loading at the **remaining** maturity.
#[inline]
pub fn evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry<T: Real>(
    cfg: &LustigStathopoulosVerdelhanTermCarryConfig<T>,
) -> LustigStathopoulosVerdelhanTermCarryReport<T> {
    let rx0 = cfg.short_horizon_fx_carry_premium;
    let spread = cfg.investment_currency_bond_term_premium - cfg.funding_currency_bond_term_premium;
    let carry10 = rx0 + spread;
    let kappa = nonnegative_or_nan(cfg.country_factor_mean_reversion);
    let remaining = kappa * (119. / 12.);
    // With B(t) = (1 - exp(-κt)) / κ, evaluate B(119m) - B(n-1m)
    // as exp(-κ(n-1m)) B(120m-n) to retain small maturity spreads.
    let [slope, two, five] = [12., 24., 60.].map(|months| {
        use ql_math::ou_moments::decay_ratio;
        let gap = 120. - months;
        let ratio = if remaining.val() < 0.5 {
            decay_ratio(kappa * (gap / 12.)) / decay_ratio(remaining) * (gap / 119.)
        } else {
            (-kappa * (gap / 12.)).exp_m1() / (-remaining).exp_m1()
        };
        -spread * (-kappa * ((months - 1.) / 12.)).exp() * ratio
    });

    LustigStathopoulosVerdelhanTermCarryReport {
        local_bond_term_premium_differential: spread,
        ten_year_bond_carry_excess_return: carry10,
        short_minus_long_carry_slope: slope,
        long_horizon_urp_convergence_ratio: if rx0.val() == 0. {
            T::from_f64(f64::NAN)
        } else {
            T::one() - (carry10 / rx0).abs()
        },
        maturity_carry_excess_returns: [carry10 + slope, carry10 + two, carry10 + five, carry10],
    }
}

/// Clarida, Davis & Pedersen two-regime FX carry scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaridaDavisPedersenCarryRegimeConfig<T: Real> {
    /// Signed annual carry for a long foreign position, foreign minus domestic.
    pub interest_rate_differential: T,
    /// Current global FX realized/implied volatility level $\sigma_{\text{FX}}$.
    pub fx_volatility_level: T,
    /// Regime transition threshold volatility $\sigma^*$.
    pub regime_threshold_volatility: T,
    /// Low-volatility regime Fama slope $\beta_{\text{low}} < 0$ (forward bias puzzle).
    pub low_vol_fama_beta: T,
    /// High-volatility regime crash-unwinding Fama slope $\beta_{\text{high}} > 1$.
    pub high_vol_unwind_beta: T,
}

/// Report for the Clarida, Davis & Pedersen two-regime scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaridaDavisPedersenCarryRegimeReport<T: Real> {
    /// High-volatility regime weight, zero below the threshold and one above.
    pub high_volatility_regime_prob: T,
    /// Regime-blended Fama UIP regression slope $\beta(\sigma_{\text{FX}})$.
    pub regime_blended_fama_slope: T,
    /// Expected annualized carry trade excess return $(1 - \beta(\sigma_{\text{FX}}))(i_f - i_d)$ (in bps).
    pub expected_carry_excess_return_bps: T,
    /// Compatibility field. Fama slopes do not identify a 25-delta option
    /// risk reversal, so this field is NaN.
    pub implied_risk_reversal_skew_vol_pts: T,
    /// Expected carry excess returns across FX volatility states `[0.07, 0.11, 0.15, 0.21]` (in bps).
    pub volatility_regime_carry_returns_bps: [T; 4],
}

/// [Clarida, Davis & Pedersen](https://www.nber.org/papers/w15523) estimate
/// different Fama slopes in high and low volatility subsamples. The caller
/// supplies the threshold and slopes. At equality average the two forecasts.
#[inline]
pub fn evaluate_clarida_davis_pedersen_fx_carry_vol_regime<T: Real>(
    cfg: &ClaridaDavisPedersenCarryRegimeConfig<T>,
) -> ClaridaDavisPedersenCarryRegimeReport<T> {
    let idiff = cfg.interest_rate_differential;
    let sig = nonnegative_or_nan(cfg.fx_volatility_level);
    let sig_star = nonnegative_or_nan(cfg.regime_threshold_volatility);
    let b_low = cfg.low_vol_fama_beta;
    let b_high = cfg.high_vol_unwind_beta;

    let eval_at_vol = |v_fx: T| -> (T, T, T) {
        use std::cmp::Ordering::*;
        let (p_high, fama_beta) = match v_fx.val().partial_cmp(&sig_star.val()) {
            Some(Less) => (T::zero(), b_low),
            Some(Greater) => (T::one(), b_high),
            Some(Equal) => (T::from_f64(0.5), b_low * 0.5 + b_high * 0.5),
            None => (T::from_f64(f64::NAN), T::from_f64(f64::NAN)),
        };
        let carry_bps = T::from_f64(1e4) * (T::one() - fama_beta) * idiff;
        (p_high, fama_beta, carry_bps)
    };

    let (high_volatility_regime_prob, regime_blended_fama_slope, expected_carry_excess_return_bps) =
        eval_at_vol(sig);

    ClaridaDavisPedersenCarryRegimeReport {
        high_volatility_regime_prob,
        regime_blended_fama_slope,
        expected_carry_excess_return_bps,
        implied_risk_reversal_skew_vol_pts: T::from_f64(f64::NAN),
        volatility_regime_carry_returns_bps: [0.07, 0.11, 0.15, 0.21]
            .map(|v| eval_at_vol(T::from_f64(v)).2),
    }
}

/// Configuration for the Della Corte–Riddiough–Sarno (2016) global external
/// imbalances, net foreign asset (NFA) valuation channel, and currency risk premium model.
///
/// Reference: Della Corte, P., Riddiough, S. J. & Sarno, L. (2016), *"Currency Premia
/// and Global Imbalances"*, *Review of Financial Studies* 29(8), 2161–2193.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRiddioughSarnoGlobalImbalanceConfig<T> {
    /// Net Foreign Debt to GDP ratio $\text{NFD}_t = -\text{NFA}_t / \text{GDP}_t$.
    pub net_foreign_debt_to_gdp: T,
    /// Fraction of liabilities denominated in foreign currency.
    pub foreign_currency_liability_share: T,
    /// Global financier risk-bearing capacity tightness $\Gamma_t > 0$.
    pub intermediary_risk_aversion_gamma: T,
    /// Bilateral interest rate differential $i^*_t - i_t$ (bps).
    pub interest_rate_differential_bps: T,
    /// Global FX funding illiquidity shock $\Delta \text{TED}_t$.
    pub global_funding_illiquidity_shock: T,
}

/// Output report for the Della Corte–Riddiough–Sarno (2016) global imbalance FX engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRiddioughSarnoGlobalImbalanceReport<T> {
    /// Composite external imbalance vulnerability score.
    pub external_imbalance_vulnerability: T,
    /// Pure global imbalance currency risk premium component (bps).
    pub global_imbalance_fx_premium_bps: T,
    /// Total expected currency excess return including interest carry (bps).
    pub total_expected_currency_excess_return_bps: T,
    /// Valuation-channel exchange rate depreciation pressure under funding stress (bps).
    pub stress_depreciation_pressure_bps: T,
}

/// [Della Corte et al.](https://openaccess.city.ac.uk/id/eprint/13287/1/FX_NFA_full.pdf)
/// motivate a joint debt and liability-currency exposure. Scenario weights
/// are 0.65 on debt, 0.85 on its interaction and 0.25 on the liability share.
/// The premium loads 340 bp per unit of risk-adjusted exposure and includes
/// 75% of carry in total return. The 210, 0.15 and 45 stress loadings and
/// the two funding multipliers are illustrative.
#[inline]
pub fn evaluate_della_corte_riddiough_sarno_global_imbalance_fx<T: Real>(
    cfg: &DellaCorteRiddioughSarnoGlobalImbalanceConfig<T>,
) -> DellaCorteRiddioughSarnoGlobalImbalanceReport<T> {
    let nfd = cfg.net_foreign_debt_to_gdp;
    let fcl = fraction_or_nan(cfg.foreign_currency_liability_share);
    let gamma = nonnegative_or_nan(cfg.intermediary_risk_aversion_gamma);
    let carry_bps = cfg.interest_rate_differential_bps;
    let shock = cfg.global_funding_illiquidity_shock;
    let external_imbalance_vulnerability = nfd * (fcl * 0.85 + 0.65) + fcl * 0.25;
    let global_imbalance_fx_premium_bps =
        gamma * 340. * external_imbalance_vulnerability * (shock * 0.45 + 1.);
    let total_expected_currency_excess_return_bps =
        carry_bps * 0.75 + global_imbalance_fx_premium_bps;
    let stress_depreciation_pressure_bps =
        external_imbalance_vulnerability * 210. * (shock * 1.6 + 1.)
            + carry_bps * 0.15
            + gamma * 45.;

    DellaCorteRiddioughSarnoGlobalImbalanceReport {
        external_imbalance_vulnerability,
        global_imbalance_fx_premium_bps,
        total_expected_currency_excess_return_bps,
        stress_depreciation_pressure_bps,
    }
}

/// Configuration for the Mancini, Ranaldo & Wrampelmeyer (2013, *Journal of Finance*
/// 68(5), 1805-1841) FX systematic market illiquidity and carry risk premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRanaldoWrampelmeyerFxLiquiditySpec<S> {
    /// High-minus-low interest rate carry differential $i^*_t - i_t$ (in bps, e.g. 310.0).
    pub interest_rate_carry_bps: S,
    /// Systematic market-wide FX illiquidity shock $L_t^{\text{FX}}$ (in bps, e.g. 8.5).
    pub systematic_fx_illiquidity_bps: S,
    /// Signed investment-minus-funding currency liquidity loading.
    pub currency_illiquidity_beta_spread: S,
    /// Pairwise effective bid-ask transaction cost $c_{\text{ba}}$ (in bps, e.g. 4.2).
    pub effective_bid_ask_cost_bps: S,
    /// Funding liquidity risk aversion parameter $\gamma_{\text{liq}}$ (e.g. 2.2).
    pub liquidity_risk_price_gamma: S,
}

/// Output report for [`evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRanaldoWrampelmeyerFxLiquidityReport<S> {
    /// Required FX illiquidity risk premium compensation (in bps/yr).
    pub fx_illiquidity_risk_premium_bps: S,
    /// Contemporaneous carry drawdown impact from systematic illiquidity shock (in bps).
    pub illiquidity_spiral_drawdown_bps: S,
    /// Net transaction-cost and liquidity-adjusted expected carry return (in bps/yr).
    pub net_liquidity_adjusted_carry_bps: S,
    /// Credited liquidity premium divided by signed gross carry. NaN at zero gross carry.
    pub illiquidity_premium_share_of_carry: S,
}

/// [Mancini et al.](https://www.snb.ch/public/asset/it/www-snb-ch/publications/research/working-papers/2010/working_paper_2010_03/publications0_it/working_paper_2010_03.n.pdf)
/// motivate exposure to common liquidity risk. This annual scenario prices the
/// signed beta shock at 3.2γ, credits 35% of the required premium, incurs a
/// drawdown of (1+0.12γ) times the shock and charges four portfolio trades.
#[inline]
pub fn evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry<S: Real>(
    cfg: &ManciniRanaldoWrampelmeyerFxLiquiditySpec<S>,
) -> ManciniRanaldoWrampelmeyerFxLiquidityReport<S> {
    let carry = cfg.interest_rate_carry_bps;
    let exposure = cfg.currency_illiquidity_beta_spread * cfg.systematic_fx_illiquidity_bps;
    let cost = nonnegative_or_nan(cfg.effective_bid_ask_cost_bps);
    let gamma = nonnegative_or_nan(cfg.liquidity_risk_price_gamma);
    let liq_prem_bps = exposure * gamma * 3.2;
    let drawdown_bps = exposure * (gamma * 0.12 + 1.);
    let gross = carry + liq_prem_bps * 0.35;
    let net_carry_bps = gross - cost * 4. - drawdown_bps;
    let share = share(liq_prem_bps * 0.35, gross);

    ManciniRanaldoWrampelmeyerFxLiquidityReport {
        fx_illiquidity_risk_premium_bps: liq_prem_bps,
        illiquidity_spiral_drawdown_bps: drawdown_bps,
        net_liquidity_adjusted_carry_bps: net_carry_bps,
        illiquidity_premium_share_of_carry: share,
    }
}

/// Configuration for the Menkhoff, Sarno, Schmeling & Schrimpf (2012, *Journal of
/// Financial Economics* 106(3), 660-684) currency momentum & limits-to-arbitrage model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec<S> {
    /// Past formation-period currency excess return spread $R^{\text{form}}_{t-k,t}$ (e.g. 0.085).
    pub formation_period_excess_return: S,
    /// Idiosyncratic exchange rate volatility $\sigma_{\text{idio}}$ (e.g. 0.11).
    pub idiosyncratic_fx_volatility: S,
    /// Effective round-trip bid-ask transaction cost (in bps, e.g. 18.0).
    pub effective_transaction_cost_bps: S,
    /// Country sovereign / convertibility risk index $\text{CR}_i > 0$ (e.g. 1.35).
    pub country_convertibility_risk: S,
    /// Fraction of the portfolio turned over each month.
    pub monthly_turnover_fraction: S,
}

/// Output report for [`evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxMomentumReport<S> {
    /// Gross annualized currency momentum continuation return (in bps/yr).
    pub gross_fx_momentum_return_bps: S,
    /// Gross exposure multiplier for idiosyncratic volatility and country risk.
    pub limits_to_arbitrage_multiplier: S,
    /// Annualized turnover-weighted transaction cost drag (in bps/yr).
    pub annualized_transaction_cost_drag_bps: S,
    /// Net implemented currency momentum excess return (in bps/yr).
    pub net_fx_momentum_return_bps: S,
}

/// [Menkhoff et al.](https://www.bis.org/publications/working-paper-366-currency-momentum-strategies.pdf#page=14)
/// charge executed trades. Here turnover counts round trips at an all-in
/// cost. There are no separate spot and forward roll quotes. Gross annual
/// continuation assumes 62% of formation return scaled by 1+2.4σ+0.18 CR.
#[inline]
pub fn evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits<S: Real>(
    cfg: &MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec<S>,
) -> MenkhoffSarnoSchmelingSchrimpfFxMomentumReport<S> {
    let sig = nonnegative_or_nan(cfg.idiosyncratic_fx_volatility);
    let risk = nonnegative_or_nan(cfg.country_convertibility_risk);
    let turn = fraction_or_nan(cfg.monthly_turnover_fraction);
    let cost = nonnegative_or_nan(cfg.effective_transaction_cost_bps);
    let lta_mult = S::one() + sig * 2.4 + risk * 0.18;
    let gross_mom_bps = cfg.formation_period_excess_return * 6200. * lta_mult;
    let tc_drag_bps = turn * 12. * cost;
    let net_mom_bps = gross_mom_bps - tc_drag_bps;

    MenkhoffSarnoSchmelingSchrimpfFxMomentumReport {
        gross_fx_momentum_return_bps: gross_mom_bps,
        limits_to_arbitrage_multiplier: lta_mult,
        annualized_transaction_cost_drag_bps: tc_drag_bps,
        net_fx_momentum_return_bps: net_mom_bps,
    }
}

/// Configuration for the Maggiori, Neiman & Schreger (2020, *Journal of Political Economy*
/// 128(6), 2019-2066) home-currency bias & international bond capital allocation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaggioriNeimanSchregerCurrencyAllocSpec<S> {
    /// Fractional home-currency denomination bias.
    pub investor_home_currency_bias: S,
    /// Issuer FX balance-sheet mismatch hedging cost $c_{\text{FX}}$ (in bps, e.g. 65.0).
    pub issuer_fx_hedging_cost_bps: S,
    /// Dollar share of cross-border portfolios.
    pub global_dollar_portfolio_share: S,
    /// Nonnegative relative issuer size.
    pub firm_international_size_factor: S,
    /// Local-currency sovereign yield spread over USD (in bps, e.g. 185.0).
    pub local_currency_yield_spread_bps: S,
}

/// Output report for [`evaluate_maggiori_neiman_schreger_currency_capital_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaggioriNeimanSchregerCurrencyAllocReport<S> {
    /// Borrowing cost wedge between local-currency and USD-denominated corporate bonds (in bps).
    pub currency_denomination_yield_wedge_bps: S,
    /// Fraction allocated to foreign institutions.
    pub foreign_investor_allocation_share: S,
    /// Reserve-currency exorbitant privilege financing discount for USD issuers (in bps).
    pub dollar_international_financing_discount_bps: S,
    /// Net cross-border capital allocation efficiency index.
    pub capital_allocation_efficiency_index: S,
}

/// Currency-denomination scenario motivated by [Maggiori et al.](https://matteomaggiori.s3.us-east-2.amazonaws.com/mns_international_currencies.pdf).
/// The funding wedge combines 45% of the signed spread and 65% of hedging cost.
/// The discount uses 15% and 35%. Demand, size and home-bias loadings are
/// illustrative. The index subtracts 0.12 points per basis point of wedge
/// from the allocation in percentage points.
#[inline(always)]
pub fn evaluate_maggiori_neiman_schreger_currency_capital_allocation<S: Real>(
    cfg: &MaggioriNeimanSchregerCurrencyAllocSpec<S>,
) -> MaggioriNeimanSchregerCurrencyAllocReport<S> {
    let bias = fraction_or_nan(cfg.investor_home_currency_bias);
    let c_fx = nonnegative_or_nan(cfg.issuer_fx_hedging_cost_bps);
    let s_usd = fraction_or_nan(cfg.global_dollar_portfolio_share);
    let size = nonnegative_or_nan(cfg.firm_international_size_factor);
    let spread = cfg.local_currency_yield_spread_bps;
    let demand = s_usd * 0.2 + 0.8;
    let denom_wedge_bps = demand * bias * (spread * 0.45 + c_fx * 0.65) / (size + 0.5);
    let foreign_share = (S::one() - bias * 0.65) * s_usd * size / (size + 1.);
    let usd_disc_bps = s_usd * bias * (c_fx * 0.35 + spread * 0.15);
    let eff_idx = foreign_share * 100. - denom_wedge_bps * 0.12;

    MaggioriNeimanSchregerCurrencyAllocReport {
        currency_denomination_yield_wedge_bps: denom_wedge_bps,
        foreign_investor_allocation_share: foreign_share,
        dollar_international_financing_discount_bps: usd_disc_bps,
        capital_allocation_efficiency_index: eff_idx,
    }
}

/// Configuration for the Bacchetta & van Wincoop (2010, *American Economic Review*
/// 100(3), 870-904) infrequent FX portfolio decisions, delayed overshooting & UIP puzzle model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacchettaVanWincoopInfrequentFxSpec<S> {
    /// Foreign-minus-domestic short rate differential $i_t^* - i_t$ (in bps, e.g. 180.0).
    pub interest_rate_differential_bps: S,
    /// Fraction of investors that rebalance this period.
    pub active_rebalancing_investor_share: S,
    /// Interest-rate differential persistence $\rho_i \in (0, 1)$ (e.g. 0.84).
    pub rate_differential_persistence_rho: S,
    /// FX risk aversion times exchange-rate return variance $\gamma \sigma_{\Delta s}^2$ (e.g. 0.36).
    pub fx_risk_aversion_variance_product: S,
    /// Passive portfolio currency drift accumulation factor $\kappa_{\text{drift}}$ (e.g. 0.48).
    pub passive_portfolio_drift_factor: S,
}

/// Output report for [`evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacchettaVanWincoopInfrequentFxReport<S> {
    /// Expected excess currency return $\mathbb{E}_t[s_{t+1} - s_t + i_t^* - i_t]$ (in bps).
    pub expected_currency_excess_return_bps: S,
    /// Scenario slope for expected spot changes against the rate gap.
    pub implied_fama_uip_slope_beta: S,
    /// Delayed overshooting multiplier.
    pub delayed_overshooting_amplification: S,
    /// Active vs passive investor portfolio risk premium wedge (in bps).
    pub infrequent_rebalancing_premium_bps: S,
}

/// [Bacchetta and van Wincoop](https://users.ssc.wisc.edu/~cengel/IMF/BachettavanWincoop2010.pdf)
/// motivate a passive-investor effect. This scenario uses slope and overshoot
/// loadings 2.4 and 1.6 with liquidity offsets 0.15 and 0.10. The full
/// participation benchmark has a unit UIP slope and zero excess, so all
/// excess is the infrequent-rebalancing wedge.
#[inline]
pub fn evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio<S: Real>(
    cfg: &BacchettaVanWincoopInfrequentFxSpec<S>,
) -> BacchettaVanWincoopInfrequentFxReport<S> {
    let active = fraction_or_nan(cfg.active_rebalancing_investor_share);
    let passive = S::one() - active;
    let rho = cfg.rate_differential_persistence_rho;
    let gamma_var = nonnegative_or_nan(cfg.fx_risk_aversion_variance_product);
    let drift = cfg.passive_portfolio_drift_factor;
    let loading = passive * gamma_var * (S::one() + drift * rho) * 2.4 / (active + 0.15);
    let fama_beta = S::one() - loading;
    let ex_ret_bps = cfg.interest_rate_differential_bps * loading;
    let overshoot_amp = S::one() + passive * 1.6 * rho / (active + 0.10);
    let infreq_prem_bps = ex_ret_bps;

    BacchettaVanWincoopInfrequentFxReport {
        expected_currency_excess_return_bps: ex_ret_bps,
        implied_fama_uip_slope_beta: fama_beta,
        delayed_overshooting_amplification: overshoot_amp,
        infrequent_rebalancing_premium_bps: infreq_prem_bps,
    }
}

// ---------------------------------------------------------------------------
// Gourinchas & Rey (2007) — International Financial Adjustment & External Valuation FX
// ---------------------------------------------------------------------------

/// Specification for the Gourinchas & Rey (2007, *Journal of Political Economy*
/// 115(4), 665–703) intertemporal external budget constraint, valuation channel,
/// and exchange rate predictability model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourinchasReyExternalAdjustmentSpec<S> {
    /// Cyclical external imbalance measure `nxa_t` (deviations from trend, e.g. -0.045).
    pub cyclical_external_imbalance_nxa: S,
    /// Gross foreign asset leverage weight `mu_a = A / (A - L)` (e.g. 2.85).
    pub gross_external_asset_weight: S,
    /// Exchange rate elasticity of net foreign asset return `gamma_fx` (e.g. 0.62).
    pub fx_valuation_pass_through: S,
    /// Trade-balance absorption adjustment speed `lambda_nx` (e.g. 0.24).
    pub trade_channel_adjustment_speed: S,
    /// Expected cross-border portfolio excess return differential `r_a - r_l` (e.g. 0.028).
    pub exorbitant_privilege_return_wedge: S,
}

/// Output metrics for [`evaluate_gourinchas_rey_external_valuation_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourinchasReyExternalAdjustmentMetrics<S> {
    /// Expected 1-year home currency depreciation rate (% annualized).
    pub expected_currency_depreciation_pct: S,
    /// Share of adjustment through valuation. Both shares are NaN if both channels vanish.
    pub valuation_channel_adjustment_share: S,
    /// Expected net foreign asset portfolio excess return (% annualized).
    pub expected_nfa_valuation_return_pct: S,
    /// Present-value future trade balance contribution (% of external imbalance).
    pub trade_channel_contribution_pct: S,
}

/// Two-channel scenario motivated by [Gourinchas and Rey](https://users.ssc.wisc.edu/~cengel/IMF/Gourinchas_Rey2007.pdf).
/// Valuation exposure is the absolute leveraged pass-through weighted by
/// 1+3.5 times the absolute privilege wedge. Trade intensity is 2.8 times
/// the supplied speed. Shares sum to one when any channel is present.
/// The 0.85, 0.30 and 0.95 forecast loadings are scenario assumptions.
/// Signed asset leverage enters the return on the net portfolio.
#[inline]
pub fn evaluate_gourinchas_rey_external_valuation_fx<S: Real>(
    spec: &GourinchasReyExternalAdjustmentSpec<S>,
) -> GourinchasReyExternalAdjustmentMetrics<S> {
    let nxa = spec.cyclical_external_imbalance_nxa;
    let leverage = spec.gross_external_asset_weight;
    let pass = spec.fx_valuation_pass_through;
    let wedge = spec.exorbitant_privilege_return_wedge;
    let trade = nonnegative_or_nan(spec.trade_channel_adjustment_speed) * 2.8;
    let valuation = (leverage * pass).abs() * (wedge.abs() * 3.5 + 1.);
    let total = valuation + trade;
    let val_share = share(valuation, total);
    let trade_contrib_pct = share(trade, total) * 100.;
    let exp_depr_pct = (-nxa * 0.85 * val_share * pass + wedge * 0.30) * 100.;
    let exp_nfa_ret_pct = (leverage * wedge - nxa * 0.95 * val_share) * 100.;

    GourinchasReyExternalAdjustmentMetrics {
        expected_currency_depreciation_pct: exp_depr_pct,
        valuation_channel_adjustment_share: val_share,
        expected_nfa_valuation_return_pct: exp_nfa_ret_pct,
        trade_channel_contribution_pct: trade_contrib_pct,
    }
}

// Return correlation as an origin and a correction. For a nearly flat
// cross this preserves ρ - 1 and its risk even when ρ rounds to one.
fn triangle_correlation<T: Real>(a: T, b: T, cross: T) -> (T, T) {
    let lower = (a.val() - b.val()).abs();
    let upper = a.val() + b.val();
    if [a, b, cross].iter().any(|s| !s.all_lanes_finite())
        || a.val() <= 0.
        || b.val() <= 0.
        || cross.val() < lower
        || cross.val() > upper
    {
        return (T::zero(), T::from_f64(f64::NAN));
    }
    // Both contractions use the same fixed scale, including for tiny legs.
    let w = ql_ad::ScaledJetCoeff::from_f64(1.) / a.val() / b.val();
    let den = T::sum_products(&[(w, [a, b])]) * 2.;
    // At a quoted endpoint use the same rounded sum or difference as the
    // feasibility check. Widely separated legs can share a rounded endpoint.
    let endpoint = lower < upper && (cross.val() == upper || cross.val() == lower);
    if endpoint || cross.val() < a.val().max(b.val()) * 0.5 {
        let (origin, bound) = if cross.val() == upper {
            (-T::one(), a + b)
        } else {
            (T::one(), a - b)
        };
        let delta = T::sum_products(&[(w, [bound, bound]), (-w, [cross, cross])]);
        (origin, delta / den)
    } else {
        let n = T::sum_products(&[(w, [a, a]), (w, [b, b]), (-w, [cross, cross])]);
        (T::zero(), n / den)
    }
}

/// Mueller, Stathopoulos & Vedolin FX correlation premium. All three
/// volatilities are annualized over the same horizon and in the same measure.
/// The first two quotes share a numeraire and the cross is their ratio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerStathopoulosVedolinFxCorrSpec<S> {
    /// Pair 1 (`USD/EUR`) implied volatility `sigma_1` (annualized, e.g. 0.098).
    pub pair1_implied_vol: S,
    /// Pair 2 (`USD/JPY`) implied volatility `sigma_2` (annualized, e.g. 0.112).
    pub pair2_implied_vol: S,
    /// Cross-pair (`EUR/JPY`) implied volatility `sigma_12` (annualized, e.g. 0.104).
    pub cross_pair_implied_vol: S,
    /// Physical expected realized correlation in [−1, 1].
    pub physical_realized_correlation: S,
    /// Compatibility input. Both market and physical correlations are supplied or implied.
    pub global_sdf_crash_price: S,
}

/// Output metrics for [`evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerStathopoulosVedolinFxCorrMetrics<S> {
    /// Currency-triangle implied correlation in [−1, 1]. NaN for a zero
    /// underlying volatility, an impossible triangle or nonfinite inputs.
    pub triangle_implied_correlation_q: S,
    /// FX correlation risk premium `CRP = rho_Q - rho_P` (correlation points, %).
    pub correlation_risk_premium_pct: S,
    /// Expected short correlation swap payoff as a percentage of notional
    /// over the quoted term. It equals the premium in percentage points.
    pub fx_dispersion_strategy_return_pct: S,
    /// Complete-market RMS of three log-SDF shocks about their equal-weight mean.
    pub cross_country_sdf_dispersion: S,
}

/// [Mueller, Stathopoulos & Vedolin](https://www.aeaweb.org/conference/2016/retrieve.php?pdfid=21930&tk=E3a47a7r),
/// Appendix B. The log cross return is the difference of the two leg returns.
/// For the short swap scenario take the implied correlation as the strike
/// and receive strike less realized correlation on one unit of notional.
#[inline]
pub fn evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk<S: Real>(
    spec: &MuellerStathopoulosVedolinFxCorrSpec<S>,
) -> MuellerStathopoulosVedolinFxCorrMetrics<S> {
    let (a, b, cross) = (
        spec.pair1_implied_vol,
        spec.pair2_implied_vol,
        spec.cross_pair_implied_vol,
    );
    let (base, correction) = triangle_correlation(a, b, cross);
    let implied = base + correction;
    let physical = spec.physical_realized_correlation;
    let premium = if physical.all_lanes_finite() && physical.val().abs() <= 1. {
        (base - physical + correction) * 100.
    } else {
        S::from_f64(f64::NAN)
    };

    MuellerStathopoulosVedolinFxCorrMetrics {
        triangle_implied_correlation_q: implied,
        correlation_risk_premium_pct: premium,
        fx_dispersion_strategy_return_pct: premium,
        // Population variance is the sum of pairwise squared distances divided by N².
        cross_country_sdf_dispersion: if implied.val().is_finite() {
            hypot(hypot(a / 3., b / 3.), cross / 3.)
        } else {
            S::from_f64(f64::NAN)
        },
    }
}

// ---------------------------------------------------------------------------
// Farhi, Fraiberger, Gabaix, Ranciere & Verdelhan (2015) — Crash Risk in Currency Markets
// ---------------------------------------------------------------------------

/// Specification for the Farhi, Fraiberger, Gabaix, Ranciere & Verdelhan (2015)
/// two-component Gaussian-plus-disaster FX option and carry trade model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiFraibergerGabaixFxCrashSpec<S> {
    /// Foreign minus domestic interest-rate carry differential `r_for - r_dom` (annualized, e.g. 0.042).
    pub interest_rate_carry_differential: S,
    /// 25-delta FX risk reversal skew `RR_25d = sigma_call - sigma_put` (`< 0` for high-yielders, e.g. -0.028).
    pub risk_reversal_25d_skew: S,
    /// ATM Gaussian currency volatility `sigma_atm` (annualized, e.g. 0.105).
    pub atm_gaussian_volatility: S,
    /// Global disaster arrival probability `p_dis` (annualized, e.g. 0.035).
    pub global_disaster_probability: S,
    /// Currency crash resilience gap `b_for - b_dom` (`> 0` for fragile carry currency, e.g. 0.22).
    pub disaster_depreciation_exposure: S,
}

/// Output metrics for [`evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiFraibergerGabaixFxCrashMetrics<S> {
    /// Disaster-component currency risk premium (% annualized).
    pub disaster_crash_risk_premium_pct: S,
    /// Gaussian diffusive currency risk premium (% annualized).
    pub gaussian_diffusive_premium_pct: S,
    /// Signed disaster share of the total premium, NaN at zero total.
    pub disaster_share_of_carry_return: S,
    /// Illustrative fully hedged scenario (% annualized).
    pub crash_hedged_carry_return_pct: S,
}

/// Crash and diffusion scenario motivated by [Farhi et al.](https://benny.aeaweb.org/conference/2010/retrieve.php?pdfid=358).
/// One annual disaster has a conditional compensation exp(2.2 b)−1.
/// Diffusion uses 35% of carry plus 1.2 times ATM variance. The illustrative
/// hedge removes the crash term and charges 25% of negative risk-reversal
/// volatility points. A single quote cannot identify option-market disaster
/// premia or an actual put price.
#[inline]
pub fn evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash<S: Real>(
    spec: &FarhiFraibergerGabaixFxCrashSpec<S>,
) -> FarhiFraibergerGabaixFxCrashMetrics<S> {
    let p = fraction_or_nan(spec.global_disaster_probability);
    let b = spec.disaster_depreciation_exposure;
    let vol = nonnegative_or_nan(spec.atm_gaussian_volatility);
    let rr = spec.risk_reversal_25d_skew;
    let disaster_crash_risk_premium_pct = p * (b * 2.2).exp_m1() * 100.;
    let gaussian_diffusive_premium_pct =
        (spec.interest_rate_carry_differential * 0.35 + vol * vol * 1.2) * 100.;
    let total = disaster_crash_risk_premium_pct + gaussian_diffusive_premium_pct;
    let disaster_share_of_carry_return = share(disaster_crash_risk_premium_pct, total);
    let crash_hedged_carry_return_pct = if rr.all_lanes_finite() {
        gaussian_diffusive_premium_pct + rr.min_val(S::zero()) * 25.
    } else {
        S::from_f64(f64::NAN)
    };

    FarhiFraibergerGabaixFxCrashMetrics {
        disaster_crash_risk_premium_pct,
        gaussian_diffusive_premium_pct,
        disaster_share_of_carry_return,
        crash_hedged_carry_return_pct,
    }
}

/// Specification for the Lettau, Maggiori & Weber (2014) downside-risk conditional
/// CAPM currency carry pricing model (*Journal of Financial Economics* 114(2), 197–225).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauMaggioriWeberDownsideFxSpec<S: Real> {
    /// Foreign minus domestic interest rate differential $i^* - i$.
    pub interest_rate_differential: S,
    /// Expected log appreciation of foreign currency in domestic terms.
    pub expected_spot_change: S,
    /// Unconditional market beta $\beta_{\text{CAPM}}$.
    pub unconditional_market_beta: S,
    /// Conditional downside market beta $\beta^-$ when market return is below threshold.
    pub conditional_downside_beta: S,
    /// Unconditional market price of risk $\lambda_m > 0$.
    pub market_risk_price: S,
    /// Downside beta price of risk $\lambda_- > 0$.
    pub downside_beta_risk_price: S,
    /// Conditional FX volatility in downside market states $\sigma_{\text{fx}}^- > 0$.
    pub downside_fx_volatility: S,
}

/// Output metrics for the Lettau, Maggiori & Weber (2014) downside-risk FX carry model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauMaggioriWeberDownsideFxMetrics<S: Real> {
    /// DR-CAPM required currency excess return $\mathbb{E}[r_{\text{fx}}^e]$ (bps).
    pub required_downside_risk_premia_bps: S,
    /// Pure downside-beta incremental risk compensation $\lambda_-(\beta^- - \beta)$ (bps).
    pub downside_beta_spread_premia_bps: S,
    /// Pricing error alpha $\alpha_{\text{DR-CAPM}}$ relative to observed carry return (bps).
    pub dr_capm_pricing_alpha_bps: S,
    /// Observed log excess return per unit of downside volatility. NaN at zero volatility.
    pub carry_to_downside_vol_ratio: S,
}

/// [Lettau, Maggiori & Weber (2014)](https://matteomaggiori.s3.us-east-2.amazonaws.com/LMW_Cond_Risk.pdf#page=4).
/// The DR-CAPM prices the beta spread. The observed return in equation (3)
/// combines the interest differential and foreign currency appreciation.
#[inline]
pub fn evaluate_lettau_maggiori_weber_downside_risk_fx_carry<S: Real>(
    spec: &LettauMaggioriWeberDownsideFxSpec<S>,
) -> LettauMaggioriWeberDownsideFxMetrics<S> {
    let beta_spread = spec.conditional_downside_beta - spec.unconditional_market_beta;
    let downside_comp = spec.downside_beta_risk_price * beta_spread;
    let required_premia = spec.market_risk_price * spec.unconditional_market_beta + downside_comp;

    let observed_carry_excess = spec.interest_rate_differential + spec.expected_spot_change;
    let alpha = observed_carry_excess - required_premia;
    let down_vol = spec.downside_fx_volatility;

    LettauMaggioriWeberDownsideFxMetrics {
        required_downside_risk_premia_bps: required_premia * 10_000.0,
        downside_beta_spread_premia_bps: downside_comp * 10_000.0,
        dr_capm_pricing_alpha_bps: alpha * 10_000.0,
        carry_to_downside_vol_ratio: if down_vol.val() > 0. {
            observed_carry_excess / down_vol
        } else {
            S::from_f64(f64::NAN)
        },
    }
}

/// Specification for the Campa & Chang (1996) arbitrage-based FX target-zone
/// credibility and realignment intensity model (*American Economic Review* 86(4), 726–740).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampaChangTargetZoneSpec<S: Real> {
    /// Current forward exchange rate $F_0 > 0$.
    pub forward_exchange_rate: S,
    /// Upper (weak-currency) target-zone band ceiling $U_{\text{band}} > F_0$.
    pub upper_band_ceiling: S,
    /// Observed European call price $C_{\text{mkt}}(K)$ at strike $K \ge U_{\text{band}}$.
    pub observed_outside_band_call: S,
    /// Option strike $K \ge U_{\text{band}}$.
    pub outside_band_strike: S,
    /// Risk-neutral mean overshoot of the upper band conditional on a breach, in quote units.
    pub conditional_realignment_jump: S,
    /// Domestic risk-free rate $r_d$.
    pub domestic_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Campa & Chang (1996) FX target-zone credibility model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampaChangTargetZoneMetrics<S: Real> {
    /// Maximum possible forward rate under 100% band credibility.
    pub credible_band_ceiling: S,
    /// Lower bound on the risk-neutral breach probability given the supplied overshoot.
    pub minimal_realignment_probability: S,
    /// Upper bound on the probability of remaining within the upper band at expiry.
    pub target_zone_credibility_index: S,
    /// Lower bound on the expected overshoot in basis points of the forward.
    pub realignment_forward_premium_bps: S,
}

/// [Campa, Chang & Refalo](https://media.iese.edu/research/pdfs/DI-0425-E.pdf),
/// equations (4)–(5). A call struck at the ceiling pays the overshoot.
/// A higher strike gives a lower bound. If the forward cannot fund even
/// the minimum expected terminal spot on breach, the bounds are NaN.
#[inline]
pub fn evaluate_campa_chang_target_zone_credibility_option<S: Real>(
    spec: &CampaChangTargetZoneSpec<S>,
) -> CampaChangTargetZoneMetrics<S> {
    let f = spec.forward_exchange_rate;
    let u = spec.upper_band_ceiling;
    let k = spec.outside_band_strike;
    let call = spec.observed_outside_band_call;
    let jump = spec.conditional_realignment_jump;
    let t = spec.maturity_years;
    let invalid = (S::from_f64(f64::NAN), S::from_f64(f64::NAN));
    let (p_min, bps) = if [f, u, k, call, jump, t, spec.domestic_rate]
        .iter()
        .all(|v| v.all_lanes_finite())
        && f.val() > 0.
        && u.val() >= f.val()
        && k.val() >= u.val()
        && call.val() >= 0.
        && jump.val() > 0.
        && t.val() > 0.
    {
        let intensity = forward_level(call, spec.domestic_rate * t);
        let p = intensity / jump;
        if p.val() * u.val() + intensity.val() <= f.val() {
            (p, mul_ratio(intensity, S::from_f64(10_000.), f))
        } else {
            invalid
        }
    } else {
        invalid
    };

    CampaChangTargetZoneMetrics {
        credible_band_ceiling: u,
        minimal_realignment_probability: p_min,
        target_zone_credibility_index: S::one() - p_min,
        realignment_forward_premium_bps: bps,
    }
}

/// Specification for the Brennan & Xia (2006) international capital markets and
/// foreign exchange SDF risk premium model (*Review of Financial Studies* 19(3), 753–795).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanXiaInternationalSdfSpec<S: Real> {
    /// Annual domestic log pricing-kernel volatility.
    pub domestic_sdf_volatility: S,
    /// Annual foreign log pricing-kernel volatility.
    pub foreign_sdf_volatility: S,
    /// Annual log exchange-rate volatility for the implied correlation.
    pub exchange_rate_volatility: S,
    /// Compatibility input. The volatility triangle already fixes this correlation.
    pub corr_domestic_sdf_fx: S,
    /// Compatibility input. The rate differential cancels in the excess return.
    pub interest_rate_differential: S,
}

/// Output metrics for the Brennan & Xia (2006) international SDF currency risk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanXiaInternationalSdfMetrics<S: Real> {
    /// Implied cross-country SDF correlation. NaN for zero SDF volatility,
    /// nonfinite data or an impossible volatility triangle.
    pub implied_international_sdf_correlation: S,
    /// Compatibility field. Unspanned risk is unidentified from pricing-kernel
    /// volatilities and a currency pair, so this field is NaN.
    pub market_incompleteness_volatility: S,
    /// Compatibility field. A Fama slope requires time-series moments, so
    /// this field is NaN.
    pub implied_fama_forward_beta: S,
    /// Expected annual log excess on foreign currency in domestic terms, in basis points.
    pub currency_risk_premium_bps: S,
}

/// [Brennan & Xia](https://www.anderson.ucla.edu/documents/areas/fac/finance/brennan_international.pdf#page=7),
/// equations (6)–(10). The relative log pricing kernel implies the volatility
/// triangle. The two pricing-kernel variances suffice for the log premium.
#[inline]
pub fn evaluate_brennan_xia_international_stochastic_discount_factor_fx<S: Real>(
    spec: &BrennanXiaInternationalSdfSpec<S>,
) -> BrennanXiaInternationalSdfMetrics<S> {
    let domestic = spec.domestic_sdf_volatility;
    let foreign = spec.foreign_sdf_volatility;
    let (base, correction) = triangle_correlation(domestic, foreign, spec.exchange_rate_volatility);

    BrennanXiaInternationalSdfMetrics {
        implied_international_sdf_correlation: base + correction,
        market_incompleteness_volatility: S::from_f64(f64::NAN),
        implied_fama_forward_beta: S::from_f64(f64::NAN),
        currency_risk_premium_bps: log_currency_premium(domestic, foreign) * 10_000.,
    }
}

/// Input specification for the Engel (2016) real exchange rate, interest-rate
/// differential, and horizon-reversing currency risk premium model.
///
/// Reference: Engel, C. (2016), "Exchange Rates, Interest Rates, and the Risk
/// Premium," *American Economic Review* 106(2), 436-474.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxInterestRateRiskPremiumSpec<S> {
    /// Real interest-rate differential $d_t = r_t - r_t^*$ (home minus foreign, decimal).
    pub real_interest_differential: S,
    /// Stationary persistence of the real interest-rate differential.
    pub interest_differential_persistence: S,
    /// Home relative to foreign liquidity yield shock (decimal).
    pub home_liquidity_yield: S,
    /// Stationary persistence of the liquidity yield.
    pub liquidity_persistence: S,
    /// Short-horizon foreign excess-return loading on the home rate differential.
    pub short_horizon_carry_loading: S,
}

/// Analytical outputs from [`evaluate_engel_exchange_rate_interest_rate_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxInterestRateRiskPremiumMetrics<S> {
    /// Short-horizon expected foreign currency excess return $\lambda_{1,t}$ (in bps).
    pub short_run_fx_risk_premium_bps: S,
    /// Cumulative expected interest-rate differential component $q_{\text{EH},t}$.
    pub cumulative_interest_differential_level: S,
    /// Level effect of excess returns, equal to minus their expected cumulative sum.
    pub cumulative_risk_premium_level: S,
    /// Equilibrium log real exchange rate deviation from PPP $q_t = q_{\text{EH},t} + q_{\text{RP},t}$.
    pub equilibrium_real_exchange_rate_deviation: S,
}

/// [Engel (2016)](https://users.ssc.wisc.edu/~cengel/PublishedPapers/AERExchangeRates.pdf),
/// equations (3) and (27). Use the home real rate spread in the liquidity
/// equation assuming equal expected inflation. Both shocks follow centered
/// AR(1) processes. Level components requiring a divergent sum are NaN.
#[inline]
pub fn evaluate_engel_exchange_rate_interest_rate_risk_premium<S: Real>(
    spec: &EngelFxInterestRateRiskPremiumSpec<S>,
) -> EngelFxInterestRateRiskPremiumMetrics<S> {
    let d = spec.real_interest_differential;
    let liquidity = spec.home_liquidity_yield;
    let beta = spec.short_horizon_carry_loading;
    let level = |shock: S, rho: S| {
        if rho.val().abs() < 1. {
            -shock / (S::one() - rho)
        } else {
            S::from_f64(f64::NAN)
        }
    };
    let q_eh = level(d, spec.interest_differential_persistence);
    let q_rp = beta * q_eh + level(liquidity, spec.liquidity_persistence);

    EngelFxInterestRateRiskPremiumMetrics {
        short_run_fx_risk_premium_bps: (beta * d + liquidity) * 10_000.,
        cumulative_interest_differential_level: q_eh,
        cumulative_risk_premium_level: q_rp,
        equilibrium_real_exchange_rate_deviation: q_eh + q_rp,
    }
}

/// Input specification for the Chernov, Graveline & Zviadadze (2018) currency
/// crash jump-intensity scenario.
///
/// Reference: Chernov, M., Graveline, J., & Zviadadze, I. (2018), "Crash Risk
/// in Currency Returns," *Journal of Financial and Quantitative Analysis*
/// 53(1), 137-170.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovGravelineZviadadzeFxCrashSpec<S> {
    /// Foreign-minus-domestic interest rate differential $i_f - i_d$ (decimal).
    pub interest_rate_differential: S,
    /// Compatibility input. Diffusive volatility does not enter the jump premium.
    pub diffusive_fx_volatility: S,
    /// Nonnegative baseline crash intensity per year.
    pub baseline_jump_intensity: S,
    /// Sensitivity of crash intensity to positive carry.
    pub carry_jump_intensity_slope: S,
    /// Fixed downward log jump magnitude.
    pub mean_crash_jump_size: S,
    /// Pricing-kernel sensitivity to the jump.
    pub jump_risk_aversion: S,
}

/// Analytical outputs from [`evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovGravelineZviadadzeFxCrashMetrics<S> {
    /// Physical crash jump intensity $\lambda_t^{\mathbb{P}} = \lambda_0 + \lambda_1 (i_f - i_d)_+$.
    pub physical_crash_intensity: S,
    /// Risk-neutral crash jump intensity $\lambda_t^{\mathbb{Q}} = \lambda_t^{\mathbb{P}} e^{\gamma_J \mu_J}$.
    pub risk_neutral_crash_intensity: S,
    /// Crash jump currency risk premium (in bps p.a.).
    pub crash_jump_risk_premium_bps: S,
    /// Compatibility field. A 25-delta risk reversal requires an expiry and
    /// a quote convention. These are absent, so this field is NaN.
    pub implied_risk_reversal_skew: S,
}

/// One-sided fixed-jump scenario motivated by [Chernov, Graveline &
/// Zviadadze](https://www.anderson.ucla.edu/documents/areas/fac/finance/mikhail%20Chernov.pdf).
/// The caller specifies an exponential tilt. The annual simple premium is
/// the difference in intensities times the fractional loss on a crash.
/// Negative intensities, slopes or loss magnitudes give NaN in affected outputs.
#[inline]
pub fn evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity<S: Real>(
    spec: &ChernovGravelineZviadadzeFxCrashSpec<S>,
) -> ChernovGravelineZviadadzeFxCrashMetrics<S> {
    let carry = spec.interest_rate_differential;
    let pos = if carry.val() <= 0. { S::zero() } else { carry };
    let lam_p = nonnegative_or_nan(spec.baseline_jump_intensity)
        + nonnegative_or_nan(spec.carry_jump_intensity_slope) * pos;
    let jump = nonnegative_or_nan(spec.mean_crash_jump_size);
    let tilt = spec.jump_risk_aversion * jump;
    let lam_q = forward_level(lam_p, tilt);
    let spread = if tilt.val().abs() < 0.5 {
        lam_p * tilt.exp_m1()
    } else {
        lam_q - lam_p
    };

    ChernovGravelineZviadadzeFxCrashMetrics {
        physical_crash_intensity: lam_p,
        risk_neutral_crash_intensity: lam_q,
        crash_jump_risk_premium_bps: spread * -(-jump).exp_m1() * 10_000.,
        implied_risk_reversal_skew: S::from_f64(f64::NAN),
    }
}

/// Input specification for the Pasquariello (2007) central bank FX intervention
/// signaling vs microstructure noise model (`evaluate_pasquariello_central_bank_intervention_microstructure_fx`).
///
/// Reference: Pasquariello, P. (2007), "Informative trading or just costly noise? An analysis of
/// Central Bank interventions," *Journal of Financial Markets* 10(2), 107–143.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PasquarielloCentralBankFxSpec<S: Real> {
    /// Central bank intervention trade size $I_{\text{CB}}$ (in $ billions, e.g., `1.50`).
    pub intervention_order_size: S,
    /// Fundamental macro-policy signal precision $\tau_{\text{signal}} > 0$ of the intervention (e.g., `0.65`).
    pub policy_signal_precision: S,
    /// Number of competing informed FX dealers $M_{\text{dealers}} \ge 1$ (e.g., `8.0`).
    pub competing_informed_dealers: S,
    /// Uninformed liquidity order flow volatility $\sigma_u > 0$ (e.g., `2.20`).
    pub liquidity_flow_volatility: S,
    /// Dealer inventory holding cost parameter $\gamma_{\text{inv}} > 0$ (e.g., `0.18`).
    pub dealer_inventory_aversion: S,
}

/// Output metrics for [`evaluate_pasquariello_central_bank_intervention_microstructure_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PasquarielloCentralBankFxMetrics<S: Real> {
    /// Permanent signaling price impact $\Delta S_{\text{signal}}$ (in basis points).
    pub permanent_signaling_impact_bps: S,
    /// Transitory inventory/microstructure spread widening $\Delta \text{Spread}_{\text{CB}}$ (in basis points).
    pub transitory_spread_widening_bps: S,
    /// Kyle-type aggregate FX order-flow price impact slope $\lambda_{\text{FX}}$ (bps per $B).
    pub equilibrium_kyle_lambda_bps: S,
    /// Total immediate exchange rate move $\Delta S_{\text{total}}$ (in basis points).
    pub total_intervention_fx_move_bps: S,
}

/// Intervention scenario motivated by [Pasquariello](https://webuser.bus.umich.edu/ppasquar/theorycb.pdf).
/// The assumed depth and inventory scales are 38 and 12 bp, with precision
/// coefficients 0.45 and 0.35. Treat dealer count as effective competition.
/// Spread widening is measured relative to no order. The execution move
/// includes half the widening on the order side.
#[inline]
pub fn evaluate_pasquariello_central_bank_intervention_microstructure_fx<S: Real>(
    spec: &PasquarielloCentralBankFxSpec<S>,
) -> PasquarielloCentralBankFxMetrics<S> {
    let order = spec.intervention_order_size;
    let signal = nonnegative_or_nan(spec.policy_signal_precision);
    let dealers = spec.competing_informed_dealers;
    let noise = nonnegative_or_nan(spec.liquidity_flow_volatility);
    let aversion = nonnegative_or_nan(spec.dealer_inventory_aversion);
    let kyle_lambda = if dealers.val() >= 1. && noise.val() > 0. {
        (dealers * signal).sqrt() * 38. / (dealers + 1.) / noise
    } else {
        S::from_f64(f64::NAN)
    };
    let perm_impact_bps = kyle_lambda * order * (signal * 0.45 + 1.);
    let base = noise * 0.5;
    let increase = if base.val() == 0. {
        order.abs()
    } else {
        order * (order / (hypot(order, base) + base))
    };
    let spread_widening_bps = aversion * 12. * increase / (signal * 0.35 + 1.);
    let total_move_bps = perm_impact_bps + carry_position(order) * spread_widening_bps * 0.5;

    PasquarielloCentralBankFxMetrics {
        permanent_signaling_impact_bps: perm_impact_bps,
        transitory_spread_widening_bps: spread_widening_bps,
        equilibrium_kyle_lambda_bps: kyle_lambda,
        total_intervention_fx_move_bps: total_move_bps,
    }
}

/// Input specification for the Christiansen, Ranaldo & Söderlind (2011) logistic smooth
/// transition volatility-regime FX carry trade factor beta model (`evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta`).
///
/// Reference: Christiansen, C., Ranaldo, A., & Söderlind, P. (2011), "The time-varying
/// systematic risk of carry trade strategies," *Journal of Financial and Quantitative Analysis* 46(4), 1107–1125.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristiansenRanaldoSoderlindCarrySpec<S: Real> {
    /// Baseline tranquil-regime equity market beta of the FX carry trade $\beta_{\text{eq},0}$ (e.g., `0.15`).
    pub tranquil_equity_beta: S,
    /// Signed change in equity beta from tranquil to crisis conditions.
    pub crisis_equity_beta_increment: S,
    /// Global FX volatility / VIX transition variable $V_t$ minus threshold $c_V$ (e.g., `0.04`).
    pub fx_volatility_regime_gap: S,
    /// Nonnegative speed of the logistic transition.
    pub transition_steepness: S,
    /// Signed annual equity risk premium, in decimal form.
    pub equity_risk_premium: S,
}

/// Output metrics for [`evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristiansenRanaldoSoderlindCarryMetrics<S: Real> {
    /// Logistic Smooth Transition Regression (LSTR) stress regime weight $G(V_t) \in (0, 1)$.
    pub logistic_turbulence_weight: S,
    /// Regime-dependent FX carry equity beta $\beta_{\text{carry},\text{eq}}(V_t)$.
    pub state_dependent_equity_beta: S,
    /// Scenario exposure to the safe-haven bond.
    pub state_dependent_bond_beta: S,
    /// Systematic regime-conditional carry risk premium in basis points.
    pub regime_conditional_carry_premium_bps: S,
}

/// [Christiansen et al.](https://repec.econ.au.dk/repec/creates/rp/09/rp09_15.pdf)
/// use logistic transition weights. Apply the signed equity increment and
/// premium. The bond scenario uses a 0.05 baseline, a −0.45 transition
/// scaled by 1+Δβ/2 and a fixed annual price of risk of −2.5%.
#[inline]
pub fn evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta<S: Real>(
    spec: &ChristiansenRanaldoSoderlindCarrySpec<S>,
) -> ChristiansenRanaldoSoderlindCarryMetrics<S> {
    let db = spec.crisis_equity_beta_increment;
    let speed = nonnegative_or_nan(spec.transition_steepness);
    let g_wt = regime_probability(speed * spec.fx_volatility_regime_gap);
    let beta_eq = spec.tranquil_equity_beta + g_wt * db;
    let beta_bond = S::from_f64(0.05) - g_wt * 0.45 * (db * 0.5 + 1.);
    let carry_rp_bps = (beta_eq * spec.equity_risk_premium - beta_bond * 0.025) * 10000.;

    ChristiansenRanaldoSoderlindCarryMetrics {
        logistic_turbulence_weight: g_wt,
        state_dependent_equity_beta: beta_eq,
        state_dependent_bond_beta: beta_bond,
        regime_conditional_carry_premium_bps: carry_rp_bps,
    }
}

/// Input specification for the Müller, Dacorogna, Davé, Olsen, Pictet & von Weizsäcker (1997)
/// Heterogeneous ARCH (HARCH) multi-timescale FX volatility model (`evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility`).
///
/// Reference: Müller, U. A., Dacorogna, M. M., Davé, R. D., Olsen, R. B., Pictet, O. V., &
/// von Weizsäcker, J. E. (1997), "Volatilities of different time resolutions — Analyzing the
/// dynamics of market components," *Journal of Empirical Finance* 4(2–3), 213–239.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MullerDacorognaHarchFxSpec<S: Real> {
    /// Annualized short-window mean squared innovation.
    pub intraday_dealer_return_sq: S,
    /// Annualized medium-window mean squared innovation.
    pub medium_horizon_return_sq: S,
    /// Annualized long-window mean squared innovation.
    pub coarse_macro_return_sq: S,
    /// Nonnegative long-window coefficient.
    pub coarse_to_fine_transmission: S,
    /// Nonnegative annual variance intercept.
    pub baseline_fx_variance: S,
}

/// Output metrics for [`evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MullerDacorognaHarchFxMetrics<S: Real> {
    /// Conditional HARCH multi-horizon FX variance $\sigma_{\text{HARCH}}^2$.
    pub harch_conditional_variance: S,
    /// Annualized HARCH FX volatility $\sigma_{\text{HARCH}}$.
    pub harch_annualized_volatility: S,
    /// Coarse divided by short variance contribution, NaN at zero short contribution.
    pub coarse_to_fine_asymmetry_ratio: S,
    /// Sum of lag coefficients, independent of the current innovations.
    pub heterogeneous_persistence_score: S,
}

/// One-step HARCH with [window means of squared innovations](https://github.com/bashtage/arch/blob/5ab73f66e3ea213e59aa605e84873e5aef142811/arch/univariate/volatility.py#L2031-L2049).
/// All windows and the intercept use annual variance units (252 sessions).
/// Short and medium coefficients are fixed at 0.18 and 0.28. Persistence is
/// the sum of ARCH lag coefficients. Values ≥1 indicate no finite stationary
/// second moment for a positive intercept.
#[inline]
pub fn evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility<S: Real>(
    spec: &MullerDacorognaHarchFxSpec<S>,
) -> MullerDacorognaHarchFxMetrics<S> {
    let short = nonnegative_or_nan(spec.intraday_dealer_return_sq) * 0.18;
    let medium = nonnegative_or_nan(spec.medium_horizon_return_sq) * 0.28;
    let weight = nonnegative_or_nan(spec.coarse_to_fine_transmission);
    let coarse = weight * nonnegative_or_nan(spec.coarse_macro_return_sq);
    let h_var = nonnegative_or_nan(spec.baseline_fx_variance) + short + medium + coarse;
    let h_vol = if h_var.val() == 0. {
        S::zero()
    } else {
        h_var.sqrt()
    };
    let asym_ratio = share(coarse, short);
    let persist = weight + (0.18 + 0.28);

    MullerDacorognaHarchFxMetrics {
        harch_conditional_variance: h_var,
        harch_annualized_volatility: h_vol,
        coarse_to_fine_asymmetry_ratio: asym_ratio,
        heterogeneous_persistence_score: persist,
    }
}

/// Input specification for the Melvin & Taylor (2009) FX crisis liquidity spiral,
/// VaR deleveraging, and carry drawdown model (`evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown`).
///
/// Reference: Melvin, M., & Taylor, M. P. (2009), "The crisis in the foreign exchange market,"
/// *Journal of International Money and Finance* 28(8), 1317–1330.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelvinTaylorFxCrisisSpec<S: Real> {
    /// Signed annual carry rate differential, in decimal form.
    pub carry_rate_differential: S,
    /// Annualized FX volatility level, in decimal form.
    pub fx_volatility_shock: S,
    /// Nonnegative funding stress index.
    pub funding_liquidity_stress: S,
    /// Nonnegative relative size of the crowded position.
    pub carry_crowding_intensity: S,
}

/// Output metrics for [`evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelvinTaylorFxCrisisMetrics<S: Real> {
    /// Expected fraction of exposure unwound in the stress scenario.
    pub forced_deleveraging_fraction: S,
    /// Cost multiplier, one at zero funding stress.
    pub transaction_cost_surge_multiplier: S,
    /// Expected carry-unwind drawdown loss in percent.
    pub carry_unwind_drawdown_pct: S,
    /// Crisis-adjusted net FX carry annualized return (decimal).
    pub crisis_adjusted_carry_return: S,
}

/// Stress scenario motivated by [Melvin and Taylor](https://www.ifo.de/DocDL/cesifo1_wp2707.pdf).
/// The probit index uses 4.5 times volatility above 10% and 1.8 times
/// funding stress. The assumed position multiplier is 1+4 times absolute
/// carry. Transaction costs use loadings 2.4 and 3.0, losses use 0.8.
/// Drawdown is in percentage points and net carry is a decimal.
#[inline]
pub fn evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown<S: Real>(
    spec: &MelvinTaylorFxCrisisSpec<S>,
) -> MelvinTaylorFxCrisisMetrics<S> {
    let carry = spec.carry_rate_differential;
    let vol = nonnegative_or_nan(spec.fx_volatility_shock);
    let stress = nonnegative_or_nan(spec.funding_liquidity_stress);
    let crowd = nonnegative_or_nan(spec.carry_crowding_intensity);
    let delev_frac = ((vol - 0.10) * 4.5 + stress * 1.8).norm_cdf();
    let tc_mult = S::one() + stress * 2.4 * (vol * 3. + 1.);
    let position = crowd * (carry.abs() * 4. + 1.);
    let drawdown_pct = delev_frac * position * vol * (stress * 0.8 + 1.) * 100.;
    let net_ret = carry - drawdown_pct / 100.;

    MelvinTaylorFxCrisisMetrics {
        forced_deleveraging_fraction: delev_frac,
        transaction_cost_surge_multiplier: tc_mult,
        carry_unwind_drawdown_pct: drawdown_pct,
        crisis_adjusted_carry_return: net_ret,
    }
}

/// Input specification for the Sarno & Valente (2009) evolving macro-fundamental
/// model selection and scapegoat weight FX forecasting model (`evaluate_sarno_valente_time_varying_fundamentals_fx_selection`).
///
/// Reference: Sarno, L., & Valente, G. (2009), "Exchange rates and fundamentals: Footloose
/// or evolving relationship?" *Journal of the European Economic Association* 7(4), 786–830.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoValenteEvolvingFxSpec<S: Real> {
    /// Monetary / PPP fundamental signal $f_{\text{PPP},t}$ (e.g., `0.032`).
    pub monetary_ppp_signal: S,
    /// Taylor-rule interest rate differential signal $f_{\text{Taylor},t}$ (e.g., `0.018`).
    pub taylor_rule_rate_signal: S,
    /// External net foreign asset / trade balance signal $f_{\text{NFA},t}$ (e.g., `-0.012`).
    pub net_foreign_asset_signal: S,
    /// Nonnegative structural instability intensity.
    pub regime_instability_intensity: S,
}

/// Output metrics for [`evaluate_sarno_valente_time_varying_fundamentals_fx_selection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoValenteEvolvingFxMetrics<S: Real> {
    /// Relative weight of the Taylor-rule signal.
    pub dynamic_taylor_model_weight: S,
    /// Signal-weighted FX return forecast (annualized decimal).
    pub dynamic_selected_fx_forecast: S,
    /// NaN. The supplied signals cannot identify an out-of-sample RMSE reduction.
    pub static_model_overfitting_penalty_pct: S,
    /// NaN. No paired forecast errors are available.
    pub clark_west_predictive_score: S,
}

/// Illustrative signal blend motivated by [Sarno and Valente](https://www.bankofcanada.ca/wp-content/uploads/2010/08/sarno_valente.pdf).
/// Add a common prior of 1e−5 to both squared signals and tilt the Taylor
/// weight by 1+instability. The coefficients 0.75, 0.45 and 0.25 map signals
/// to an annual return. Relative RMSE and the [Clark–West test](https://users.ssc.wisc.edu/~cengel/IMF/ClarkWest2007.pdf)
/// require a history of competing forecasts and realized outcomes.
#[inline]
pub fn evaluate_sarno_valente_time_varying_fundamentals_fx_selection<S: Real>(
    spec: &SarnoValenteEvolvingFxSpec<S>,
) -> SarnoValenteEvolvingFxMetrics<S> {
    let ppp = spec.monetary_ppp_signal;
    let taylor = spec.taylor_rule_rate_signal;
    let breaks = nonnegative_or_nan(spec.regime_instability_intensity);
    let strength = (taylor * taylor + 1e-5) * (S::one() + breaks);
    let w_tay = strength / (strength + (ppp * ppp + 1e-5));
    let dyn_fcst = w_tay * 0.75 * taylor
        + (S::one() - w_tay) * 0.45 * ppp
        + spec.net_foreign_asset_signal * 0.25;

    SarnoValenteEvolvingFxMetrics {
        dynamic_taylor_model_weight: w_tay,
        dynamic_selected_fx_forecast: dyn_fcst,
        static_model_overfitting_penalty_pct: S::from_f64(f64::NAN),
        clark_west_predictive_score: S::from_f64(f64::NAN),
    }
}

/// Configuration for the Froot & Ramadorai (2005, *Journal of Finance*, 60(3), 1535–1566)
/// institutional cross-border portfolio flow, transitory price pressure, and Campbell–Shiller
/// currency return decomposition model (`evaluate_froot_ramadorai_institutional_cross_border_fx_flow`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootRamadoraiInstitutionalFxFlowSpec<S> {
    /// Standardized cross-border institutional net purchase flow $f_t$ (z-score, e.g., 1.45).
    pub standardized_institutional_flow: S,
    /// Real interest rate differential innovation $\Delta(r_d - r_f)$ (e.g., 0.012).
    pub real_interest_rate_differential_shock: S,
    /// Flow price-pressure impact coefficient $\lambda_{\text{flow}}$ (bps per sd, e.g., 42.0).
    pub flow_price_pressure_lambda_bps: S,
    /// Transitory expected-return reversal decay speed $\phi_{\text{rev}}$ (e.g., 0.38).
    pub expected_return_decay_speed: S,
}

/// Output metrics for [`evaluate_froot_ramadorai_institutional_cross_border_fx_flow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootRamadoraiInstitutionalFxFlowMetrics<S> {
    /// Short-horizon contemporaneous flow-driven appreciation (bps).
    pub short_horizon_flow_appreciation_bps: S,
    /// Permanent intrinsic-value cash-flow/interest-rate news component (bps).
    pub permanent_intrinsic_value_news_bps: S,
    /// Transitory expected-excess-return discount-rate news component (bps).
    pub transitory_expected_return_news_bps: S,
    /// Long-horizon cumulative currency return after flow reversal (bps).
    pub long_horizon_post_reversal_return_bps: S,
}

/// [Froot and Ramadorai](https://www.tarunramadorai.com/TarunPapers/froot_ramadorai.pdf#page=7),
/// equations (1)–(4). The home-minus-foreign rate shock enters foreign
/// news with a minus sign. A positive flow creates a contemporaneous gain
/// and equal negative expected-return news. After full reversal only
/// interest news remains. The scenario assigns a flow multiplier
/// 1+0.20(1−φ) and a cumulative rate loading 1/(0.15+φ).
#[inline]
pub fn evaluate_froot_ramadorai_institutional_cross_border_fx_flow<S: Real>(
    spec: &FrootRamadoraiInstitutionalFxFlowSpec<S>,
) -> FrootRamadoraiInstitutionalFxFlowMetrics<S> {
    let decay = nonnegative_or_nan(spec.expected_return_decay_speed);
    let flow = spec.standardized_institutional_flow;
    let short_app_bps =
        spec.flow_price_pressure_lambda_bps * flow * ((S::one() - decay) * 0.20 + 1.);
    let perm_news_bps = -spec.real_interest_rate_differential_shock * 10_000. / (decay + 0.15);
    let trans_news_bps = -short_app_bps;
    let long_ret_bps = perm_news_bps;

    FrootRamadoraiInstitutionalFxFlowMetrics {
        short_horizon_flow_appreciation_bps: short_app_bps,
        permanent_intrinsic_value_news_bps: perm_news_bps,
        transitory_expected_return_news_bps: trans_news_bps,
        long_horizon_post_reversal_return_bps: long_ret_bps,
    }
}

/// Configuration for the Mark (1995, *American Economic Review*, 85(1), 201–218)
/// monetary-fundamental error-correction and long-horizon exchange rate predictability model
/// (`evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkLongHorizonFxPredictabilitySpec<S> {
    /// Log monetary fundamental value $f_t = (m_t - m_t^*) - \lambda_y (y_t - y_t^*)$ (e.g., 0.14).
    pub log_monetary_fundamental: S,
    /// Current log spot exchange rate $s_t$ (e.g., 0.05).
    pub log_spot_exchange_rate: S,
    /// Nonnegative quarterly monetary mean-reversion speed (e.g., 0.075).
    pub quarterly_mean_reversion_speed: S,
    /// Forecast horizon $k$ (quarters, e.g., 16.0).
    pub forecast_horizon_quarters: S,
    /// Single-quarter innovation volatility $\sigma_\varepsilon$ (e.g., 0.048).
    pub quarterly_exchange_rate_volatility: S,
}

/// Output metrics for [`evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkLongHorizonFxPredictabilityMetrics<S> {
    /// Current fundamental deviation $z_t = f_t - s_t$.
    pub monetary_fundamental_deviation: S,
    /// Horizon-$k$ slope coefficient $\beta_k = 1 - e^{-\phi_{\text{Mark}} k}$.
    pub long_horizon_slope_beta_k: S,
    /// Expected $k$-quarter cumulative log currency appreciation $\mathbb{E}_t[\Delta_k s_{t+k}]$.
    pub expected_cumulative_fx_return: S,
    /// Model-implied conditional RMSE reduction versus unchanged spot.
    /// NaN if the benchmark forecast has zero RMSE.
    pub random_walk_rmse_reduction_share: S,
}

/// Error-correction scenario for [Mark (1995)](https://users.ssc.wisc.edu/~cengel/IMF/Mark1995.pdf)
/// equation (4). Assume a fixed fundamental and an AR(1) gap with quarterly
/// persistence exp(−φ) and independent innovations. The forecast variance is
/// the innovation variance times the sum of squared persistence weights.
#[inline]
pub fn evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability<S: Real>(
    spec: &MarkLongHorizonFxPredictabilitySpec<S>,
) -> MarkLongHorizonFxPredictabilityMetrics<S> {
    use ql_math::ou_moments::decay_ratio;

    let phi = nonnegative_or_nan(spec.quarterly_mean_reversion_speed);
    let k = nonnegative_or_nan(spec.forecast_horizon_quarters);
    let z_dev = spec.log_monetary_fundamental - spec.log_spot_exchange_rate;
    let beta_k = -(-phi * k).exp_m1();
    let exp_ret = beta_k * z_dev;
    let weights = k * decay_ratio(phi * k * 2.) / decay_ratio(phi * 2.);
    let noise = nonnegative_or_nan(spec.quarterly_exchange_rate_volatility) * weights.sqrt();
    let benchmark = hypot(exp_ret, noise);
    // Rationalize 1 - noise / benchmark for weak signals.
    let signal = exp_ret / benchmark;
    let theil_red = signal * signal / (S::one() + noise / benchmark);

    MarkLongHorizonFxPredictabilityMetrics {
        monetary_fundamental_deviation: z_dev,
        long_horizon_slope_beta_k: beta_k,
        expected_cumulative_fx_return: exp_ret,
        random_walk_rmse_reduction_share: theil_red,
    }
}

/// Input specification for [`evaluate_bekaert_hodrick_predictable_fx_forward_excess_return`].
///
/// Reference: Bekaert, G., & Hodrick, R. J. (1992), "Characterizing Predictable Components
/// in Excess Returns on Equity and Foreign Exchange Markets",
/// *Journal of Finance*, 47(2), 467–509.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickPredictableFxSpec<S: Real> {
    /// Annualized log forward premium (U.S. minus Japanese rate), decimal.
    pub forward_interest_differential: S,
    /// U.S. minus Japanese annual dividend yield, decimal.
    pub dividend_yield_differential: S,
    /// Last month's log excess return on yen, decimal.
    pub lagged_fx_excess_return: S,
    /// Compatibility input. The published VAR already specifies cross-market covariances.
    pub cross_market_covariance_beta: S,
    /// Discrete forecast horizon in whole months, from 0 to u32::MAX.
    pub var_forecast_horizon_months: S,
}

/// Output metrics for [`evaluate_bekaert_hodrick_predictable_fx_forward_excess_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickPredictableFxMetrics<S: Real> {
    /// One-month expected log excess return on yen.
    pub one_step_expected_fx_excess_return: S,
    /// Univariate Fama slope of monthly log dollar depreciation on the log forward premium.
    pub implied_fama_forward_bias_slope: S,
    /// Sum of the H monthly expected log excess returns, NaN for an invalid horizon.
    pub multi_step_cumulative_fx_excess_return: S,
    /// Conditional monthly maximum Sharpe ratio on dollar-denominated equity and FX.
    pub conditional_sharpe_ratio_bound: S,
}

/// U.S.–Japan VAR(1) from [Bekaert & Hodrick (1992)](https://business.columbia.edu/sites/default/files-efs/pubfiles/1565/character.pdf#page=13),
/// tables III A and V A (1981–89, rounded coefficients). Linearly project the
/// six centered state variables on the three observed predictors, then advance
/// the full VAR. The Sharpe calculation additionally assumes conditionally
/// Gaussian log returns with constant projection-error covariance.
pub fn evaluate_bekaert_hodrick_predictable_fx_forward_excess_return<S: Real>(
    spec: &BekaertHodrickPredictableFxSpec<S>,
) -> BekaertHodrickPredictableFxMetrics<S> {
    use nalgebra::{Matrix3, Matrix6x3, RowVector3, SMatrix, Vector3, matrix, vector};
    use std::sync::LazyLock;

    struct Projection {
        mean: Vector3<f64>,
        predictor_mean: Vector3<f64>,
        slope: f64,
        loading: Matrix6x3<f64>,
        transition: SMatrix<f64, 7, 7>,
        log_variance: Vector3<f64>,
        precision: Matrix3<f64>,
    }

    static VAR: LazyLock<Projection> = LazyLock::new(|| {
        // State order r_US, r_JP, rx, dy_US, dy_JP, fp. Table III entries
        // marked “a” have been divided by 100. Units are annual percent.
        let a = matrix![
            0.13, -0.15, -0.02, 31.17, -35.62, -6.97;
            0.19, -0.12, 0.05, -28.60, 49.02, -1.08;
            -0.11, 0.08, -0.04, -16.71, 31.46, -5.48;
            -0.0003, 0.0006, 0.0002, 0.85, 0.15, 0.03;
            -0.0001, 0.0001, 0.0002, 0.04, 0.92, 0.004;
            0.0008, 0.002, -0.001, -0.08, 0.19, 0.89
        ];
        let mu = vector![6.436, 13.499, 1.415, 3.281, 0.371, 2.937];
        let sd = vector![55.677, 56.935, 41.839, 0.661, 0.304, 2.125];
        let corr = matrix![
            1., 0.402, -0.028, -0.208, 0.019, -0.207;
            0.402, 1., 0.132, -0.259, -0.152, -0.128;
            -0.028, 0.132, 1., -0.216, -0.097, -0.382;
            -0.208, -0.259, -0.216, 1., 0.811, 0.533;
            0.019, -0.152, -0.097, 0.811, 1., 0.222;
            -0.207, -0.128, -0.382, 0.533, 0.222, 1.
        ];
        let cov = (sd * sd.transpose()).component_mul(&corr);
        let x = matrix![0.,0.,1.,0.,0.,0.; 0.,0.,0.,1.,-1.,0.; 0.,0.,0.,0.,0.,1.];
        let lag = a * cov;
        let xx = x * cov * x.transpose();
        let loading = lag * x.transpose() * xx.try_inverse().expect("fixed predictor covariance");
        // Equation (1) converts Japanese equity excess into dollars by adding rx.
        let usd = matrix![1.,0.,0.,0.,0.,0.; 0.,1.,1.,0.,0.,0.; 0.,0.,1.,0.,0.,0.];
        let residual = cov - loading * xx * loading.transpose();
        let log_cov = usd * residual * usd.transpose() / (1200. * 1200.);
        // The extra row accumulates successive forecasts of centered rx.
        let mut transition = SMatrix::<f64, 7, 7>::zeros();
        transition.fixed_view_mut::<6, 6>(0, 0).copy_from(&a);
        transition[(6, 2)] = 1.;
        transition[(6, 6)] = 1.;
        Projection {
            mean: usd * mu,
            predictor_mean: x * mu,
            slope: 1. + lag[(2, 5)] / cov[(5, 5)],
            loading,
            transition,
            log_variance: log_cov.diagonal(),
            precision: log_cov
                .map(f64::exp_m1)
                .try_inverse()
                .expect("fixed return covariance"),
        }
    });

    let centered = [
        spec.lagged_fx_excess_return * 1200. - VAR.predictor_mean[0],
        spec.dividend_yield_differential * 100. - VAR.predictor_mean[1],
        spec.forward_interest_differential * 100. - VAR.predictor_mean[2],
    ];
    let forecast = |intercept: f64, row: RowVector3<f64>| {
        (0..3).fold(S::from_f64(intercept), |sum, j| sum + centered[j] * row[j]) / 1200.
    };
    let row = |i| VAR.loading.row(i).into_owned();
    let one_step = forecast(VAR.mean[2], row(2));
    let h = spec.var_forecast_horizon_months.val();
    let cumulative = if h == f64::from(h as u32) {
        let sum = VAR.transition.pow(h as u32).fixed_view::<1, 6>(6, 0) * VAR.loading;
        forecast(h * VAR.mean[2], sum)
    } else {
        S::from_f64(f64::NAN)
    };

    // Divide each simple excess return by its expected gross return. This
    // leaves the maximum Sharpe unchanged and maps covariance to expm1(log_cov).
    let mut m = [
        forecast(VAR.mean[0], row(0)),
        forecast(VAR.mean[1], row(1) + row(2)),
        one_step,
    ];
    for (i, y) in m.iter_mut().enumerate() {
        *y = -(-*y - 0.5 * VAR.log_variance[i]).exp_m1();
    }
    let mut squared = S::zero();
    for i in 0..3 {
        for j in 0..3 {
            squared += m[i] * m[j] * VAR.precision[(i, j)];
        }
    }

    BekaertHodrickPredictableFxMetrics {
        one_step_expected_fx_excess_return: one_step,
        implied_fama_forward_bias_slope: S::from_f64(VAR.slope),
        multi_step_cumulative_fx_excess_return: cumulative,
        conditional_sharpe_ratio_bound: squared.sqrt(),
    }
}

/// Input specification for [`evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime`].
///
/// Reference: Flood, R. P., & Rose, A. K. (1995), "Fixing Exchange Rates: A Virtual Quest
/// for Fundamentals", *Journal of Monetary Economics*, 36(1), 3–37.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloodRoseVirtualFundamentalsFxSpec<S: Real> {
    /// Money-output fundamental volatility.
    pub traditional_fundamental_volatility: S,
    /// Interest-rate semi-elasticity of money demand.
    pub money_demand_interest_elasticity: S,
    /// Volatility of portfolio shifts in the floating regime.
    pub floating_regime_portfolio_shift_vol: S,
    /// Fraction of the floating move suppressed, one for a hard peg.
    pub peg_commitment_intensity: S,
    /// Volatility of the interest-rate differential.
    pub interest_differential_volatility: S,
}

/// Output metrics for [`evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloodRoseVirtualFundamentalsFxMetrics<S: Real> {
    /// Flood–Rose "virtual fundamental" volatility $\sigma_{\text{VF}} = \sigma(s_t - \alpha(i_t - i_t^*))$.
    pub virtual_fundamental_volatility: S,
    /// Traditional macroeconomic fundamental volatility $\sigma_{\text{TF}}$.
    pub traditional_macro_fundamental_volatility: S,
    /// Virtual over traditional volatility, NaN at zero traditional volatility.
    pub exchange_rate_disconnect_ratio: S,
    /// Implied exchange rate volatility under the current commitment regime.
    pub realized_regime_fx_volatility: S,
}

/// [Flood and Rose](https://users.ssc.wisc.edu/~cengel/Econ872_2008/FloodRoseExchangeRates.pdf#page=4),
/// equations (3)–(5). Assume mutually uncorrelated monetary, portfolio
/// and rate shocks. Peg commitment scales the entire floating currency
/// move by 1−θ, leaving the measured traditional fundamental unchanged.
#[inline]
pub fn evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime<S: Real>(
    spec: &FloodRoseVirtualFundamentalsFxSpec<S>,
) -> FloodRoseVirtualFundamentalsFxMetrics<S> {
    let sig_tf = nonnegative_or_nan(spec.traditional_fundamental_volatility);
    let alpha = nonnegative_or_nan(spec.money_demand_interest_elasticity);
    let floating = nonnegative_or_nan(spec.floating_regime_portfolio_shift_vol);
    let peg = fraction_or_nan(spec.peg_commitment_intensity);
    let sig_di = nonnegative_or_nan(spec.interest_differential_volatility);
    let fx_vol = (S::one() - peg) * hypot(sig_tf, floating);
    let vf_vol = hypot(fx_vol, alpha * sig_di);
    let disconnect_ratio = share(vf_vol, sig_tf);

    FloodRoseVirtualFundamentalsFxMetrics {
        virtual_fundamental_volatility: vf_vol,
        traditional_macro_fundamental_volatility: sig_tf,
        exchange_rate_disconnect_ratio: disconnect_ratio,
        realized_regime_fx_volatility: fx_vol,
    }
}

/// Input specification for the Krugman (1991) target-zone exchange rate honeymoon and smooth-pasting
/// band dynamics model (`evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrugmanTargetZoneHoneymoonFxSpec<S: Real> {
    /// Current log macroeconomic fundamental within the intervention boundaries.
    pub current_fundamental: S,
    /// Symmetric fundamental intervention boundary ($\bar{f} > 0$).
    pub upper_fundamental_boundary: S,
    /// Fundamental Brownian diffusion volatility ($\sigma_f > 0$).
    pub fundamental_volatility: S,
    /// Semi-elasticity of money demand / interest rate sensitivity ($\alpha > 0$).
    pub interest_rate_semi_elasticity: S,
    /// Exogenous drift rate of fundamentals ($\mu_f$).
    pub fundamental_drift: S,
}

/// Output metrics for [`evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrugmanTargetZoneHoneymoonFxMetrics<S: Real> {
    /// Positive root of the target-zone ODE, equal to √(2/α)/σ at zero drift.
    pub characteristic_root_lambda: S,
    /// Equilibrium target-zone log exchange rate $s(f_t)$.
    pub target_zone_exchange_rate: S,
    /// Absolute deviation from the free-float log rate f + αμ.
    pub honeymoon_stabilization_wedge: S,
    /// Instantaneous exchange rate volatility $\sigma_s(f_t) = s'(f_t)\sigma_f < \sigma_f$.
    pub conditional_fx_volatility: S,
}

// With x = |root| times the full band width and u + v = 1, return
// B = 0.5 coth(x/2) - 1/x, R = (1 - exp(-xu))/(1 - exp(-x)) - u
// and R/x - uv/2. The centered terms keep narrow bands in scale.
fn zone_loading<S: Real>(x: S, u: S, v: S) -> (S, S, S) {
    if x.val() > 0.5 {
        let span = -(-x).exp_m1();
        let b = S::one() / span - 0.5 - S::one() / x;
        let r = if u.val() <= 0.5 {
            -(-x * u).exp_m1() / span - u
        } else {
            v + (-x * u).exp() * (-x * v).exp_m1() / span
        };
        return (b, r, r / x - u * v * 0.5);
    }
    use ql_math::ou_moments::exponential_moments;
    // Integrate the exponential remainders against 1, t and t².
    let [m0, m1, m2, ..] = exponential_moments(x);
    let [n0, n1, n2, ..] = exponential_moments(x * u);
    let b = x * 0.5 * (m1 - m2) / m0;
    let centered =
        x * u * 0.5 / m0 * (u * u * (n0 - n1 * 2. + n2) - (m0 - m1 * 2. + m2) + v * (m0 - m1));
    (b, x * (centered + u * v * 0.5), centered)
}

/// Solve the Krugman smooth-pasting problem at both intervention boundaries.
/// See [Bertola & Caballero (1992)](https://economics.mit.edu/sites/default/files/publications/Target%20Zonesa%20nd%20Realignments.pdf#page=3),
/// equation (6), for the two characteristic roots with drift. Invalid band
/// inputs or nonpositive volatility or semi-elasticity give NaN fields.
pub fn evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band<S: Real>(
    spec: &KrugmanTargetZoneHoneymoonFxSpec<S>,
) -> KrugmanTargetZoneHoneymoonFxMetrics<S> {
    let f = spec.current_fundamental;
    let b = spec.upper_fundamental_boundary;
    let sigma = spec.fundamental_volatility;
    let alpha = spec.interest_rate_semi_elasticity;
    let mu = spec.fundamental_drift;
    if !(b.val() > 0. && f.val().abs() <= b.val() && sigma.val() > 0. && alpha.val() > 0.) {
        let nan = S::from_f64(f64::NAN);
        return KrugmanTargetZoneHoneymoonFxMetrics {
            characteristic_root_lambda: nan,
            target_zone_exchange_rate: nan,
            honeymoon_stabilization_wedge: nan,
            conditional_fx_volatility: nan,
        };
    }

    // Roots p and -q of (σ²/2) r² + μ r − 1/α = 0.
    let delta = hypot(mu, sigma * (S::from_f64(2.) / alpha).sqrt());
    let root = |drift: S| {
        if drift.val() > delta.val() * 0.5 {
            S::from_f64(2.) / alpha / (delta + drift)
        } else {
            (delta - drift) / sigma / sigma
        }
    };
    let (p, q) = (root(mu), root(-mu));
    let width = b * 2.;
    let (u, v) = ((b - f) / width, (b + f) / width);
    let (x, y) = (p * width, q * width);
    let (bx, rx, cx) = zone_loading(x, u, v);
    let (by, ry, cy) = zone_loading(y, v, u);
    let norm = S::one() / (bx + by + S::one() / x + S::one() / y);
    let slope = norm * (rx + ry);
    let (rate, wedge) = if x.val().min(y.val()) > 0.5 {
        // Anchor each exponential at its intervention edge.
        let upper = (-x * u).exp() / (-(-x).exp_m1()) / p;
        let lower = (-y * v).exp() / (-(-y).exp_m1()) / q;
        let wedge = norm * (upper - lower);
        (f + (alpha * mu - wedge), wedge)
    } else {
        // Eliminate αμ = 1/p - 1/q before evaluating a narrow zone.
        let rate = norm * (f * (bx + by) + width * ((by / x - bx / y) + (cx - cy)));
        (rate, f + alpha * mu - rate)
    };

    KrugmanTargetZoneHoneymoonFxMetrics {
        characteristic_root_lambda: p,
        target_zone_exchange_rate: rate,
        honeymoon_stabilization_wedge: wedge.abs(),
        conditional_fx_volatility: sigma * slope,
    }
}

/// Input specification for the Svensson (1992) target-zone drift-adjustment and realignment
/// devaluation expectation model (`evaluate_svensson_target_zone_realignment_expected_depreciation_drift`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvenssonTargetZoneRealignmentDriftSpec<S: Real> {
    /// Annual continuously compounded domestic minus foreign rate.
    pub interest_rate_differential: S,
    /// Current log exchange rate deviation from central parity.
    pub band_deviation_from_parity: S,
    /// Mean-reversion speed of exchange rate within the band ($\kappa_{\text{band}} > 0$).
    pub within_band_mean_reversion: S,
    /// Half-width of the log exchange rate band.
    pub band_half_width: S,
    /// Forecast horizon in years ($\tau > 0$).
    pub forecast_horizon_years: S,
}

/// Output metrics for [`evaluate_svensson_target_zone_realignment_expected_depreciation_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvenssonTargetZoneRealignmentDriftMetrics<S: Real> {
    /// Expected annualized rate of depreciation within the band $\mathbb{E}_t[\Delta x_{t+\tau}]/\tau$.
    pub expected_within_band_depreciation_rate: S,
    /// Drift-adjusted expected central-parity realignment / devaluation rate $g_t^{\text{realign}}$.
    pub expected_realignment_devaluation_rate: S,
    /// Upper bound for the rate differential if the band remains credible.
    pub simplest_test_upper_credible_rate_bound: S,
    /// Excess realignment credibility gap above the "simplest test" ceiling.
    pub realignment_credibility_breach: S,
}

/// Drift adjustment under uncovered parity. Assume within-band deviations
/// revert exponentially toward zero. [Svensson's simplest test](https://www.nber.org/papers/w3394)
/// separately bounds the log forward premium by the distance to the band edge.
#[inline]
pub fn evaluate_svensson_target_zone_realignment_expected_depreciation_drift<S: Real>(
    spec: &SvenssonTargetZoneRealignmentDriftSpec<S>,
) -> SvenssonTargetZoneRealignmentDriftMetrics<S> {
    let di = spec.interest_rate_differential;
    let x = spec.band_deviation_from_parity;
    let kap = nonnegative_or_nan(spec.within_band_mean_reversion);
    let b = spec.band_half_width;
    let tau = spec.forecast_horizon_years;
    let tau = if tau.val() > 0.
        && tau.all_lanes_finite()
        && b.val() > 0.
        && b.all_lanes_finite()
        && x.val().abs() <= b.val()
    {
        tau
    } else {
        S::from_f64(f64::NAN)
    };
    let expected_within_band_depreciation_rate =
        -x * kap * ql_math::ou_moments::decay_ratio(kap * tau);
    let expected_realignment_devaluation_rate = di - expected_within_band_depreciation_rate;
    let simplest_test_upper_credible_rate_bound = (b - x) / tau;
    let raw_gap = di - simplest_test_upper_credible_rate_bound;
    let realignment_credibility_breach = if raw_gap.val() <= 0. {
        S::zero()
    } else {
        raw_gap
    };

    SvenssonTargetZoneRealignmentDriftMetrics {
        expected_within_band_depreciation_rate,
        expected_realignment_devaluation_rate,
        simplest_test_upper_credible_rate_bound,
        realignment_credibility_breach,
    }
}

/// FX forecast with annual continuously compounded rates and signed log
/// adjustments. Quotes are domestic currency per unit of foreign currency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickFxPredictabilitySpec<S: Real = f64> {
    pub spot_fx: S,
    pub domestic_rate: S,
    pub foreign_rate: S,
    /// Annual carry adjustment in addition to the covered rate differential.
    pub carry: S,
    /// Annual risk premium relative to the covered forward, excluding carry.
    pub risk_premium: S,
    /// Years to forecast.
    pub horizon: S,
}
impl<S: Real> BekaertHodrickFxPredictabilitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_fx,
            self.domestic_rate,
            self.foreign_rate,
            self.carry,
            self.risk_premium,
            self.horizon,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.spot_fx.val() <= 0. || self.horizon.val() < 0. {
            return Err("FX spot must be positive and horizon non-negative");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickFxPredictabilityMetrics<S: Real = f64> {
    /// Scenario spot forecast at the horizon.
    pub predicted_forward: S,
    /// Simple excess return relative to the covered forward.
    pub excess_return: S,
    /// Log carry adjustment over the horizon.
    pub carry_component: S,
    /// Log risk premium over the horizon.
    pub risk_premium_component: S,
}
/// Forecast conditional on caller-supplied log adjustments. Covered parity
/// gives F = S exp((rd − rf) h), so the simple excess return is forecast/F − 1.
/// See [Bekaert & Hodrick (1993)](https://business.columbia.edu/sites/default/files-efs/imce-uploads/rhodrick/biasesinmeasurement.pdf#page=4),
/// equations (4)–(6), for the log-return decomposition.
#[inline]
pub fn evaluate_bekaert_hodrick_fx_predictability<S: Real>(
    spec: &BekaertHodrickFxPredictabilitySpec<S>,
) -> BekaertHodrickFxPredictabilityMetrics<S> {
    let h = spec.horizon;
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let growth = [
        (one, [spec.carry, h]),
        (one, [spec.risk_premium, h]),
        (one, [spec.domestic_rate, h]),
        (-one, [spec.foreign_rate, h]),
    ];
    BekaertHodrickFxPredictabilityMetrics {
        predicted_forward: forward_level(spec.spot_fx, S::sum_products(&growth)),
        excess_return: S::sum_products(&growth[..2]).exp_m1(),
        carry_component: spec.carry * h,
        risk_premium_component: spec.risk_premium * h,
    }
}
