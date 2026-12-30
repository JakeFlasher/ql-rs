use ql_ad::Real;
use ql_curves::{YieldTermStructure, discount_growth};
use ql_math::ou_moments::decay_ratio;
use ql_mc::PhiloxRng;
use ql_models::HullWhite1F;
use ql_vol::bachelier_price;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CheyetteError {
    #[error("invalid Cheyette calibration input: {0}")]
    InvalidInput(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PiterbargQuasiGaussianAmortizingSwaptionSpec<T: Real = f64> {
    pub option_expiry: f64,
    pub second_exercise_time: Option<f64>,
    pub swap_times: Vec<f64>,
    pub period_notionals: Vec<T>,
    pub strike: T,
    pub mean_reversion: T,
    pub sigma0: T,
    pub local_vol_skew_b: T,
    pub cms_pay_delay: f64,
    pub is_payer: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PiterbargQuasiGaussianSwaptionValuation<T: Real = f64> {
    pub european_amortizing_npv: T,
    pub bermudan_amortizing_npv: T,
    pub amortizing_forward_swap_rate: T,
    pub amortizing_annuity: T,
    pub effective_normal_vol: T,
    pub multi_curve_cms_rate: T,
    pub cms_convexity_adjustment: T,
}

#[derive(Copy, Clone)]
struct SwapProjection<T: Real> {
    rate: T,
    annuity: T,
    slope: T,
    curvature: T,
    duration: T,
    tail_annuity: T,
    tail_pv: T,
}

impl<T: Real> SwapProjection<T> {
    fn bond_skew(self) -> T {
        if self.slope.val() == 0. {
            T::zero()
        } else {
            self.curvature / self.slope / self.slope
        }
    }
}

// Under a frozen multiplicative basis a floating coupon at expiry has
// value N D1 [(1 + interest) exp(-G0 x) - exp(-G1 x)]. Differentiate
// the sum and divide by the state-dependent fixed annuity.
fn project_swap<T: Real>(
    mu: T,
    expiry: f64,
    start: f64,
    payments: impl IntoIterator<Item = (f64, T)>,
    discount: &impl YieldTermStructure<T>,
    projection: &impl YieldTermStructure<T>,
    second: Option<f64>,
) -> SwapProjection<T> {
    let z = T::zero();
    let (mut annuity, mut pv, mut a1, mut a2, mut p1, mut p2) = (z, z, z, z, z, z);
    let (mut tail_annuity, mut tail_pv) = (z, z);
    let curve = Cheyette1F { mu };
    let mut t = start;
    let mut g0 = curve.g_fn(expiry, start);
    let mut d0 = projection.discount_factor(t);
    for (end, notional) in payments {
        let tau = end - t;
        let df = discount.discount_factor(end);
        let d1 = projection.discount_factor(end);
        let interest = if [df, d0, d1]
            .iter()
            .all(|d| d.all_lanes_finite() && d.val() > 0.)
        {
            discount_growth(projection, t, d0, end, d1)
        } else {
            T::from_f64(f64::NAN)
        };
        let g1 = curve.g_fn(expiry, end);
        let w = notional * df;
        let ann = w * tau;
        let floating = w * interest;
        annuity += ann;
        pv += floating;
        a1 += ann * g1;
        a2 += ann * g1 * g1;
        p1 += w * (g1 - g0) - floating * g0;
        p2 += floating * g0 * g0 - w * (g1 - g0) * (g1 + g0);
        if second.is_some_and(|t2| end > t2) {
            tail_annuity += ann;
            tail_pv += floating;
        }
        (t, d0, g0) = (end, d1, g1);
    }
    if annuity.val() == 0. {
        return SwapProjection {
            rate: z,
            annuity,
            slope: z,
            curvature: z,
            duration: z,
            tail_annuity,
            tail_pv,
        };
    }
    let rate = pv / annuity;
    let duration = a1 / annuity;
    let slope = p1 / annuity + rate * duration;
    let curvature = (p2 - rate * a2) / annuity + slope * duration * 2.;
    SwapProjection {
        rate,
        annuity,
        slope,
        curvature,
        duration,
        tail_annuity,
        tail_pv,
    }
}

// The two exercise opportunities retain the same frozen normal volatility.
// Integrate the continuation value on one side of the exercise boundary
// and the immediate payoff on the other using truncated Gaussian moments.
fn two_date_value<T: Real>(
    p: SwapProjection<T>,
    spec: &PiterbargQuasiGaussianAmortizingSwaptionSpec<T>,
    vol: T,
    t2: f64,
    european: T,
) -> T {
    let (t1, a1, a2) = (spec.option_expiry, p.annuity, p.tail_annuity);
    if t2 <= t1 || a2.val() <= 0. {
        return european;
    }
    let s2 = p.tail_pv / a2;
    let later = bachelier_price(s2, spec.strike, vol, T::from_f64(t2), a2, spec.is_payer);
    let lower = european.max_val(later);
    if t1 <= 0. {
        return lower;
    }
    let sign = if spec.is_payer { 1. } else { -1. };
    let (d1, d2) = if vol.val() == 0. {
        if p.rate.val() != spec.strike.val()
            || s2.val() != spec.strike.val()
            || !vol.has_nonzero_derivative_lanes()
        {
            return lower;
        }
        // Fixed-ATM right vega. At both strikes the decision is homogeneous in vol.
        (T::zero(), T::zero())
    } else {
        (
            (p.rate - spec.strike) * sign / (vol * t1.sqrt()),
            (s2 - spec.strike) * sign / (vol * t2.sqrt()),
        )
    };
    if !d1.val().is_finite() || !d2.val().is_finite() {
        return lower;
    }
    let dt = t2 - t1;
    let kdt = spec.mean_reversion.max_val(T::zero()) * dt;
    let rho = (-kdt).exp() * (t1 / t2).sqrt();
    let h = ((T::from_f64(dt) - (-kdt * 2.).exp_m1() * t1) / t2).sqrt();
    let ratio = (a2 / a1) * (t2 / t1).sqrt();
    // With nonnegative amortizing notionals the exercise advantage is
    // monotone. Outside the normal support only one date matters.
    let Ok(z) = ql_math::brent_solve_ad_analytic(
        |z| d1 + z - ratio * bachelier_price(d2 + rho * z, T::zero(), h, T::one(), T::one(), true),
        |z| {
            let d = (d2 + rho * z) / h;
            (
                T::one() - ratio * rho * d.norm_cdf(),
                -ratio.val() * rho.val().powi(2) * d.val().norm_pdf() / h.val(),
            )
        },
        -40.,
        40.,
        1e-14,
        96,
    ) else {
        return lower;
    };
    let immediate = d1 * (-z).norm_cdf() + z.norm_pdf();
    let mass = ql_math::scaled_bivariate_normal_cdf(T::zero(), z, d2, -rho, h.val());
    let continuation = d2 * mass + d2.norm_pdf() * ((z + rho * d2) / h).norm_cdf()
        - rho * z.norm_pdf() * ((d2 + rho * z) / h).norm_cdf();
    let value = vol * (a1 * t1.sqrt() * immediate + a2 * t2.sqrt() * continuation);
    value.max_val(lower)
}

/// Approximate swaption prices under a frozen normal swap-rate projection.
/// A second exercise uses the same annual volatility on the remaining leg.
pub fn price_piterbarg_quasi_gaussian_amortizing_swaption<
    T: Real,
    D: YieldTermStructure<T>,
    F: YieldTermStructure<T>,
>(
    spec: &PiterbargQuasiGaussianAmortizingSwaptionSpec<T>,
    ois_discount: &D,
    projection_fwd: &F,
) -> PiterbargQuasiGaussianSwaptionValuation<T> {
    let te = spec.option_expiry.max(0.);
    let mu = spec.mean_reversion.max_val(T::zero());
    let start = spec.swap_times.first().copied().unwrap_or(te);
    let payments = spec
        .swap_times
        .iter()
        .skip(1)
        .copied()
        .zip(spec.period_notionals.iter().copied());
    let p = project_swap(
        mu,
        te,
        start,
        payments,
        ois_discount,
        projection_fwd,
        spec.second_exercise_time,
    );
    let atm = p.slope.abs() * spec.sigma0 * decay_ratio(mu * (2. * te)).sqrt();
    let smile = spec.local_vol_skew_b + p.bond_skew();
    let vol = (atm * (T::one() + smile * (spec.strike - p.rate) * 0.5)).max_val(T::zero());
    let npv = bachelier_price(
        p.rate,
        spec.strike,
        vol,
        T::from_f64(te),
        p.annuity,
        spec.is_payer,
    );
    let berm = spec
        .second_exercise_time
        .map_or(npv, |t2| two_date_value(p, spec, vol, t2, npv));
    let gpay = Cheyette1F { mu }.g_fn(te, start + spec.cms_pay_delay);
    let cms_adj = if p.slope.val() == 0. {
        T::zero()
    } else {
        (p.duration - gpay) / p.slope * atm * atm * te
    };
    PiterbargQuasiGaussianSwaptionValuation {
        european_amortizing_npv: npv,
        bermudan_amortizing_npv: berm,
        amortizing_forward_swap_rate: p.rate,
        amortizing_annuity: p.annuity,
        effective_normal_vol: vol,
        multi_curve_cms_rate: p.rate + cms_adj,
        cms_convexity_adjustment: cms_adj,
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cheyette1F<T: Real> {
    pub mu: T,
}
impl<T: Real> Cheyette1F<T> {
    pub fn g_fn(&self, t: f64, big_t: f64) -> T {
        let tau = (big_t - t).max(0.);
        Self::g(self.mu, tau)
    }
    fn g(mu: T, tau: f64) -> T {
        decay_ratio(mu * tau) * tau
    }
    pub fn discount_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        big_t: f64,
        x: T,
        y: T,
    ) -> T {
        if big_t == t {
            return T::one();
        }
        let g = self.g_fn(t, big_t);
        let p_u = curve.discount_factor(big_t);
        let p_t = curve.discount_factor(t);
        crate::sv_cheyette::affine_bond_value(p_t, p_u, -g * x - T::from_f64(0.5) * g * g * y)
    }
    pub fn explicit_local_variance_first_order(
        mu: T,
        k: T,
        w: T,
        dw_dt: T,
        dw_dk: T,
        d2w_dk2: T,
    ) -> T {
        if w.val() == 0. && dw_dk.val() == 0. && d2w_dk2.val() == 0. {
            return dw_dt + mu * 2. * w;
        }
        let (num, den) = Self::local_variance_parts(mu, k, w, dw_dt, dw_dk, d2w_dk2);
        num / den
    }

    // Gairat et al., Eqs. 12 and 24. The skew term w w_k is outside
    // the mean-reversion adjustment.
    pub(crate) fn local_variance_parts(
        mu: T,
        k: T,
        w: T,
        dw_dt: T,
        dw_dk: T,
        d2w_dk2: T,
    ) -> (T, T) {
        let twice_w = w * 2.;
        let alpha = T::one() - k * dw_dk / twice_w;
        let den = alpha * alpha + (d2w_dk2 - dw_dk * dw_dk / twice_w) * 0.5;
        let num = dw_dt + mu * (twice_w - k * dw_dk) + w * dw_dk;
        (num, den)
    }

    pub fn explicit_local_variance_third_order(
        mu: T,
        k: T,
        w: T,
        dw_dt: T,
        dw_dk: T,
        d2w_dk2: T,
    ) -> T {
        let base = Self::explicit_local_variance_first_order(mu, k, w, dw_dt, dw_dk, d2w_dk2);
        base + dw_dk * dw_dk * dw_dk
    }
    pub fn simulate_short_rate_call(
        &self,
        expiry: f64,
        strike: f64,
        n_paths: usize,
        n_steps: usize,
        seed: u64,
        total_var_fn: impl Fn(f64, f64) -> (f64, f64, f64, f64),
    ) -> f64 {
        let rng = PhiloxRng::new(seed);
        let dt = expiry / n_steps.max(1) as f64;
        let mu_val = self.mu.val();
        let sqrt_dt = dt.sqrt();
        let mut sum = 0.;
        for p in 0..n_paths.max(1) {
            let sign = if p % 2 == 0 { 1. } else { -1. };
            let id = (p / 2) as u64;
            let mut x = 0.;
            let mut y = 0.;
            let mut int_x = 0.;
            for j in 0..n_steps.max(1) {
                let t = (j + 1) as f64 * dt;
                let (wv, dwv, dkv, d2v) = total_var_fn(t, x);
                let var =
                    Cheyette1F::explicit_local_variance_third_order(mu_val, x, wv, dwv, dkv, d2v)
                        .max(0.);
                let z = rng.normal4(id, j as u32)[0] * sign;
                int_x += x * dt;
                x += (y - mu_val * x) * dt + var.sqrt() * sqrt_dt * z;
                y += (var - 2. * mu_val * y) * dt;
            }
            sum += (-int_x).exp() * (x - strike).max(0.);
        }
        sum / n_paths.max(1) as f64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedCoterminalCascade<T: Real = f64> {
    pub mu: T,
    pub exercise_times: Vec<f64>,
    pub piecewise_sigmas: Vec<T>,
    pub model_normal_vols: Vec<T>,
}
pub fn calibrate_cheyette_coterminal_ad<T: Real, C: YieldTermStructure<T>>(
    curve: &C,
    mu: T,
    swaptions: &[crate::EuropeanSwaption],
    market_normal_vols: &[T],
) -> Result<CalibratedCoterminalCascade<T>, String> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if swaptions.len() != market_normal_vols.len() {
            return Err("dimension mismatch".into());
        }
        if !mu.all_lanes_finite()
            || swaptions.windows(2).any(|w| w[1].expiry <= w[0].expiry)
            || swaptions.iter().any(|s| {
                !s.expiry.is_finite()
                    || s.expiry <= 0.0
                    || s.swap_times.len() < 2
                    || s.swap_times[0] < s.expiry
                    || s.swap_times.iter().any(|u| !u.is_finite())
                    || s.swap_times.windows(2).any(|w| w[1] <= w[0])
            })
            || market_normal_vols
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        {
            return Err("invalid coterminal inputs".into());
        }
        let mut piecewise_sigmas = Vec::with_capacity(swaptions.len());
        let mut model_normal_vols = Vec::with_capacity(swaptions.len());
        let mut previous_sd = T::zero();
        let mut prev_t = 0.;
        for (s, &market) in swaptions.iter().zip(market_normal_vols) {
            let t = s.expiry;
            let p = project_swap(
                mu,
                t,
                s.swap_times[0],
                s.swap_times.iter().skip(1).map(|&u| (u, T::one())),
                curve,
                curve,
                None,
            );
            let loading = p.slope.abs();
            if !loading.all_lanes_finite()
                || loading.val() == 0.
                || !p.annuity.all_lanes_finite()
                || p.annuity.val() <= 0.
            {
                return Err("singular swap-rate loading".into());
            }
            let dt = t - prev_t;
            let segment = decay_ratio(mu * (2. * dt)) * dt;
            let carry = previous_sd * (-mu * dt).exp();
            let target = market * t.sqrt() / loading;
            if !segment.all_lanes_finite()
                || segment.val() <= 0.
                || !target.all_lanes_finite()
                || !carry.all_lanes_finite()
            {
                return Err("invalid Cheyette variance interval".into());
            }
            // Work in standard deviations to retain the first quote's
            // right derivative at zero and avoid squaring extreme levels.
            let inc = if carry.val() == 0. && !carry.has_nonzero_derivative_lanes() {
                target
            } else if target.val() > carry.val() {
                target * (((target - carry) / target) * (T::one() + carry / target)).sqrt()
            } else {
                if carry.val() - target.val() > 64. * f64::EPSILON * carry.val() {
                    return Err("negative Cheyette forward variance".into());
                }
                if (target - carry).has_nonzero_derivative_lanes() {
                    return Err("unidentified zero Cheyette variance derivative".into());
                }
                T::zero()
            };
            let sigma = inc / segment.sqrt();
            piecewise_sigmas.push(sigma);
            previous_sd = if carry.val() == 0. && !carry.has_nonzero_derivative_lanes() {
                inc
            } else {
                ql_math::correlated_difference_std_dev(carry, inc, T::zero())
            };
            model_normal_vols.push(loading * previous_sd / t.sqrt());
            prev_t = t;
        }
        if piecewise_sigmas
            .iter()
            .chain(&model_normal_vols)
            .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite Cheyette calibration output".into());
        }
        Ok(CalibratedCoterminalCascade {
            mu,
            exercise_times: swaptions.iter().map(|s| s.expiry).collect(),
            piecewise_sigmas,
            model_normal_vols,
        })
    })
}
pub fn price_callable_range_accrual_hw1f<
    T: Real,
    D: YieldTermStructure<T>,
    F: YieldTermStructure<T>,
>(
    model: &HullWhite1F<T>,
    ois: &D,
    fwd: &F,
    spec: &crate::CallableRangeAccrualSpec<T>,
    steps: usize,
) -> (T, T, T) {
    if spec.call_period_indices.is_empty() {
        return (T::zero(), T::zero(), T::zero());
    }
    let sub = steps.max(1);
    let dt_sub = 1.0 / sub as f64;
    let eps = spec.smoothing_eps.max(1e-6);
    let mut non = T::zero();
    let mut callable = T::zero();
    for &period_idx in &spec.call_period_indices {
        let start = period_idx as f64;
        let end = start + 1.0;
        let t = start + 0.5;
        let std_x = model.sigma.abs() * (decay_ratio(model.a * (2. * t)) * t).sqrt();
        let df_end = ois.discount_factor(end);
        let call_strike = spec.notional * spec.coupon_rate * df_end * 0.5;
        let mut node_non = T::zero();
        let mut node_callable = T::zero();
        let fwd_rates: Vec<T> = (0..sub)
            .map(|q| {
                let t = start + (q as f64 + 0.5) * dt_sub;
                discount_growth(
                    fwd,
                    t - 0.5,
                    fwd.discount_factor(t - 0.5),
                    t,
                    fwd.discount_factor(t),
                ) * 2.
            })
            .collect();
        // Normalize the state discount weights under the actual three-point
        // rule. A coupon with no range restriction must reprice at its OIS PV.
        let z = 3_f64.sqrt();
        let e = (-std_x * z).exp();
        let norm = T::from_f64(6.) / (T::one() + e * 4. + e * e);
        for (z, w, weight) in [
            (-z, 1. / 6., T::one()),
            (0., 4. / 6., e),
            (z, 1. / 6., e * e),
        ] {
            let mut accrual_gate = T::zero();
            for &fwd_rate in &fwd_rates {
                let f = fwd_rate + std_x * z;
                let gate = (f - spec.lower_bound).smooth_heaviside_c2(T::zero(), eps)
                    * (T::one() - (f - spec.upper_bound).smooth_heaviside_c2(T::zero(), eps));
                accrual_gate += gate * dt_sub;
            }
            let state_df = norm * weight;
            let cpn = spec.notional * spec.coupon_rate * accrual_gate * df_end * state_df;
            node_non += cpn * w;
            node_callable += cpn.min_val(call_strike) * w;
        }
        non += node_non;
        callable += node_callable;
    }
    let embedded = (non - callable).max_val(T::zero());
    (callable, non, embedded)
}

pub fn calibrate_cheyette_coterminal_ad_typed<T: Real, C: YieldTermStructure<T>>(
    curve: &C,
    mu: T,
    swaptions: &[crate::EuropeanSwaption],
    market_normal_vols: &[T],
) -> Result<CalibratedCoterminalCascade<T>, CheyetteError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        calibrate_cheyette_coterminal_ad(curve, mu, swaptions, market_normal_vols)
            .map_err(CheyetteError::InvalidInput)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike: T,
    pub option_expiry: f64,
    pub payment_times: Vec<f64>,
    pub mean_reversion: T,
    pub sigma0: T,
    pub skew_b: T,
    pub is_payer: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheyetteSwaptionValuation<T: Real> {
    pub npv: T,
    pub forward_swap_rate: T,
    pub annuity: T,
    pub effective_normal_vol: T,
    pub effective_skew: T,
    pub implied_normal_vol: T,
}

pub fn price_cheyette_swaption_markov_projection<T: Real, C: YieldTermStructure<T>>(
    s: &CheyetteSwaptionSpec<T>,
    curve: &C,
) -> CheyetteSwaptionValuation<T> {
    let te = s.option_expiry;
    let empty = CheyetteSwaptionValuation {
        npv: T::zero(),
        forward_swap_rate: T::zero(),
        annuity: T::zero(),
        effective_normal_vol: T::zero(),
        effective_skew: T::zero(),
        implied_normal_vol: T::zero(),
    };
    if te < 0. || !s.payment_times.iter().any(|&u| u > te) {
        return empty;
    }
    let payments = s
        .payment_times
        .iter()
        .filter(|&&u| u > te)
        .map(|&u| (u, T::one()));
    let p = project_swap(s.mean_reversion, te, te, payments, curve, curve, None);
    if p.annuity.val() <= 0. || p.slope.val() == 0. {
        return empty;
    }
    let (s0, ann, q0) = (p.rate, p.annuity, p.slope);
    let eff_vol = s.sigma0.abs() * q0.abs() * decay_ratio(s.mean_reversion * (te * 2.)).sqrt();
    let kt = s.mean_reversion * te;
    let time_weight = if kt.val() >= 0.0 {
        let e = (-kt).exp();
        (T::one() + e * 2.0) * 2.0 / ((T::one() + e) * (T::one() + e) * 3.0)
    } else {
        let e = kt.exp();
        (e * e + e * 2.0) * 2.0 / ((T::one() + e) * (T::one() + e) * 3.0)
    };
    let eff_skew = -s.skew_b * time_weight / q0 + p.bond_skew();
    let dk = s.strike - s0;
    let imp_vol = eff_vol * (T::one() + eff_skew * dk * 0.5 + eff_skew * eff_skew * dk * dk / 12.);
    let unit = bachelier_price(s0, s.strike, imp_vol, T::from_f64(te), T::one(), s.is_payer);
    CheyetteSwaptionValuation {
        npv: T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [s.notional, ann, unit])]),
        forward_swap_rate: s0,
        annuity: ann,
        effective_normal_vol: eff_vol,
        effective_skew: eff_skew,
        implied_normal_vol: imp_vol,
    }
}
