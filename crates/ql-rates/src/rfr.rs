//! Backward-looking risk-free-rate (RFR) caplets and Willems effective SABR.
#![allow(clippy::excessive_precision)]
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_vol::black76_price;

#[derive(Clone, Debug, PartialEq)]
pub struct LyashenkoMercurioFmmSpec<T: Real = f64> {
    pub notional: T,
    pub exercise_time_t0: T,
    pub period_accruals: Vec<T>,
    pub forward_rates: Vec<T>,
    pub discount_factors: Vec<T>,
    pub fmm_volatilities: Vec<T>,
    pub displacement_shift: T,
    pub inter_period_correlation_decay: T,
    pub strike: T,
    pub is_payer_or_caplet: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LyashenkoMercurioFmmReport<T: Real = f64> {
    pub forward_looking_caplet_npv: T,
    pub backward_looking_rfr_caplet_npv: T,
    pub backward_vs_forward_caplet_pickup: T,
    pub in_arrears_convexity_adjusted_forward: T,
    pub fmm_par_swap_rate: T,
    pub fmm_swaption_effective_black_vol: T,
    pub fmm_rfr_swaption_npv: T,
}
pub fn price_lyashenko_mercurio_fmm_caplet_and_swaption<T: Real>(
    s: &LyashenkoMercurioFmmSpec<T>,
) -> LyashenkoMercurioFmmReport<T> {
    let n = s
        .period_accruals
        .len()
        .min(s.forward_rates.len())
        .min(s.discount_factors.len())
        .min(s.fmm_volatilities.len());
    if n == 0 {
        return LyashenkoMercurioFmmReport {
            forward_looking_caplet_npv: T::zero(),
            backward_looking_rfr_caplet_npv: T::zero(),
            backward_vs_forward_caplet_pickup: T::zero(),
            in_arrears_convexity_adjusted_forward: T::zero(),
            fmm_par_swap_rate: T::zero(),
            fmm_swaption_effective_black_vol: T::zero(),
            fmm_rfr_swaption_npv: T::zero(),
        };
    }
    let tau = s.period_accruals[0];
    let f = s.forward_rates[0];
    let d = s.discount_factors[0];
    let sh = s.displacement_shift;
    let vf = s.fmm_volatilities[0] * s.fmm_volatilities[0] * s.exercise_time_t0.max_val(T::zero());
    let vb = s.fmm_volatilities[0]
        * s.fmm_volatilities[0]
        * (s.exercise_time_t0.max_val(T::zero()) + tau / T::from_f64(3.0));
    let c1 = s.notional
        * tau
        * d
        * black76_price(
            f + sh,
            s.strike + sh,
            vf.sqrt(),
            T::one(),
            T::one(),
            s.is_payer_or_caplet,
        );
    let c2 = s.notional
        * tau
        * d
        * black76_price(
            f + sh,
            s.strike + sh,
            vb.sqrt(),
            T::one(),
            T::one(),
            s.is_payer_or_caplet,
        );
    let conv = f + tau * (f + sh) * (f + sh) / (T::one() + tau * f) * (vf.exp() - T::one());
    let mut ann = T::zero();
    let mut num = T::zero();
    for i in 0..n {
        ann += s.period_accruals[i] * s.discount_factors[i];
        num += s.period_accruals[i] * s.discount_factors[i] * s.forward_rates[i];
    }
    let par = num / ann.max_val(T::from_f64(1e-14));
    let mut t_vec = vec![T::zero(); n];
    let mut t_running = s.exercise_time_t0;
    for i in 0..n {
        t_vec[i] = t_running;
        t_running += s.period_accruals[i];
    }
    let ann_safe = ann.max_val(T::from_f64(1e-14));
    let par_safe = (par + sh).max_val(T::from_f64(1e-12));
    let w_vec: Vec<T> = (0..n)
        .map(|i| {
            s.period_accruals[i] * s.discount_factors[i] / ann_safe * (s.forward_rates[i] + sh)
                / par_safe
        })
        .collect();
    let mut var = T::zero();
    let decay = s.inter_period_correlation_decay.abs();
    let two = T::from_f64(2.0);
    for i in 0..n {
        let wi = w_vec[i];
        let sig_i = s.fmm_volatilities[i];
        var += wi * wi * sig_i * sig_i;
        for j in (i + 1)..n {
            let rho = (-decay * (t_vec[i] - t_vec[j]).abs()).exp();
            var += two * wi * w_vec[j] * sig_i * s.fmm_volatilities[j] * rho;
        }
    }
    let sv = var.max_val(T::zero()).sqrt();
    let sw = s.notional
        * ann
        * black76_price(
            par + sh,
            s.strike + sh,
            sv,
            s.exercise_time_t0.max_val(T::zero()),
            T::one(),
            s.is_payer_or_caplet,
        );
    LyashenkoMercurioFmmReport {
        forward_looking_caplet_npv: c1,
        backward_looking_rfr_caplet_npv: c2,
        backward_vs_forward_caplet_pickup: c2 - c1,
        in_arrears_convexity_adjusted_forward: conv,
        fmm_par_swap_rate: par,
        fmm_swaption_effective_black_vol: sv,
        fmm_rfr_swaption_npv: sw,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurfusWillemsRfrInArrearsSmileSpec<T: Real = f64> {
    pub accrual_start_t1: T,
    pub accrual_end_t2: T,
    pub forward_rfr_rate: T,
    pub strike_rate: T,
    pub discount_factor_t2: T,
    pub sabr_alpha: T,
    pub sabr_beta: T,
    pub sabr_rho: T,
    pub sabr_nu: T,
    pub hull_white_mean_reversion: T,
    pub notional: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurfusWillemsRfrInArrearsSmileReport<T: Real = f64> {
    pub accrual_fraction: T,
    pub willems_effective_maturity: T,
    pub willems_effective_vol_of_vol: T,
    pub turfus_mean_reversion_damping: T,
    pub forward_looking_implied_vol: T,
    pub in_arrears_implied_vol: T,
    pub in_arrears_atm_skew: T,
    pub in_arrears_smile_curvature: T,
    pub forward_looking_caplet_pv: T,
    pub in_arrears_caplet_pv: T,
    pub in_arrears_volatility_ratio: T,
}

fn sabr_hagan_vol<T: Real>(f: T, k: T, t_exp: T, alpha: T, beta: T, rho: T, nu: T) -> T {
    let fk = (f * k).max_val(T::from_f64(1e-12));
    let log_fk = (f / k).ln();
    let one_minus_b = T::one() - beta;
    let one_minus_b2 = one_minus_b * one_minus_b;
    let log_fk2 = log_fk * log_fk;
    let fk_pow = fk.pow(one_minus_b * T::from_f64(0.5));
    let z = (nu / alpha.max_val(T::from_f64(1e-12))) * fk_pow * log_fk;
    let z_over_chi = if z.abs().val() < 1e-5 {
        T::one() - T::from_f64(0.5) * rho * z
            + (T::from_f64(2.0) - T::from_f64(3.0) * rho * rho) * z * z / T::from_f64(12.0)
    } else {
        let sq = (T::one() - T::from_f64(2.0) * rho * z + z * z)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let chi = ((sq + z - rho) / (T::one() - rho).max_val(T::from_f64(1e-12))).ln();
        z / chi
    };
    let denom = fk_pow
        * (T::one()
            + one_minus_b2 * log_fk2 / T::from_f64(24.0)
            + (one_minus_b2 * one_minus_b2) * (log_fk2 * log_fk2) / T::from_f64(1920.0));
    let corr = T::one()
        + (one_minus_b2 * alpha * alpha / (T::from_f64(24.0) * fk_pow * fk_pow)
            + T::from_f64(0.25) * rho * beta * nu * alpha / fk_pow
            + (T::from_f64(2.0) - T::from_f64(3.0) * rho * rho) * nu * nu / T::from_f64(24.0))
            * t_exp;
    (alpha / denom) * z_over_chi * corr
}

pub fn evaluate_turfus_willems_rfr_in_arrears_caplet_smile<T: Real>(
    s: &TurfusWillemsRfrInArrearsSmileSpec<T>,
) -> TurfusWillemsRfrInArrearsSmileReport<T> {
    let dt = (s.accrual_end_t2 - s.accrual_start_t1).max_val(T::from_f64(1e-10));
    let t1 = s.accrual_start_t1.max_val(T::zero());
    let t2 = s.accrual_end_t2.max_val(T::from_f64(1e-10));
    let teff = t1 + (t2 - t1) / T::from_f64(3.0);
    let alpha_hat = s.sabr_alpha * (teff / t2).max_val(T::from_f64(1e-12)).sqrt();
    let nu_hat = s.sabr_nu
        * ((T::from_f64(3.0) * t2 * t2)
            / (T::from_f64(5.0) * teff * teff).max_val(T::from_f64(1e-12))
            * (T::one() - T::from_f64(0.2) * (dt / t2)))
            .max_val(T::from_f64(1e-12))
            .sqrt();
    let kappa_dt = s.hull_white_mean_reversion * dt;
    let g2 = if kappa_dt.abs().val() < 1e-4 {
        T::one() - kappa_dt / T::from_f64(3.0) + kappa_dt * kappa_dt / T::from_f64(12.0)
    } else {
        T::from_f64(2.0) * (kappa_dt - T::one() + (-kappa_dt).exp()) / (kappa_dt * kappa_dt)
    };
    let f = s.forward_rfr_rate.max_val(T::from_f64(1e-8));
    let k = s.strike_rate.max_val(T::from_f64(1e-8));
    let fwd_vol = sabr_hagan_vol(
        f,
        k,
        t1.max_val(T::from_f64(1e-6)),
        s.sabr_alpha,
        s.sabr_beta,
        s.sabr_rho,
        s.sabr_nu,
    );
    let damping = g2.max_val(T::zero());
    let alpha_arrears = alpha_hat * damping.sqrt();
    let nu_arrears = nu_hat * damping.sqrt();
    let in_vol = sabr_hagan_vol(f, k, t2, alpha_arrears, s.sabr_beta, s.sabr_rho, nu_arrears)
        .max_val(T::from_f64(1e-8));
    let atm_skew = s.sabr_rho * s.sabr_nu * damping / f.max_val(T::from_f64(1e-8));
    let curvature = s.sabr_nu * s.sabr_nu * (T::one() - s.sabr_rho * s.sabr_rho) * damping;
    let pv_fwd = s.notional
        * dt
        * s.discount_factor_t2
        * black76_price(f, k, fwd_vol, t1.max_val(T::from_f64(1e-6)), T::one(), true);
    let pv_arrears =
        s.notional * dt * s.discount_factor_t2 * black76_price(f, k, in_vol, t2, T::one(), true);
    TurfusWillemsRfrInArrearsSmileReport {
        accrual_fraction: dt,
        willems_effective_maturity: teff,
        willems_effective_vol_of_vol: nu_hat,
        turfus_mean_reversion_damping: damping,
        forward_looking_implied_vol: fwd_vol,
        in_arrears_implied_vol: in_vol,
        in_arrears_atm_skew: atm_skew,
        in_arrears_smile_curvature: curvature,
        forward_looking_caplet_pv: pv_fwd,
        in_arrears_caplet_pv: pv_arrears,
        in_arrears_volatility_ratio: in_vol / fwd_vol.max_val(T::from_f64(1e-12)),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RfrRateType {
    ForwardLooking,
    BackwardLooking,
}

impl RfrRateType {
    /// Alias used by compounded-in-arrears APIs.
    #[allow(non_upper_case_globals)]
    pub const BackwardCompounded: Self = Self::BackwardLooking;
}

/// Internal adapter allowing legacy and compounded-call argument ordering.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HwRfrArg {
    Bool(bool),
    Rate(RfrRateType),
}
impl From<bool> for HwRfrArg {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<RfrRateType> for HwRfrArg {
    fn from(v: RfrRateType) -> Self {
        Self::Rate(v)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RfrCapletSpec<T: Real> {
    pub notional: T,
    pub forward_rate: T,
    pub strike: T,
    pub tau_0: T,
    pub tau_1: T,
    pub accrual_fraction: T,
    pub discount_tau_1: T,
    pub is_caplet: bool,
    pub rate_type: RfrRateType,
}

pub fn rfr_effective_variance_time<T: Real>(
    tau_0: T,
    tau_1: T,
    q_decay: T,
    rate_type: RfrRateType,
) -> T {
    if rate_type == RfrRateType::ForwardLooking {
        return tau_0.max_val(T::zero());
    }
    let start = tau_0.max_val(T::zero());
    let delta = (tau_1 - tau_0).max_val(T::from_f64(1e-14));
    let q = q_decay.max_val(T::zero());
    start
        + (tau_1 - start).max_val(T::zero()).pow(q * 2.0 + 1.0)
            / ((q * 2.0 + 1.0) * delta.pow(q * 2.0))
}

fn bachelier_unit<T: Real>(f: T, k: T, sigma: T, expiry: T, is_call: bool) -> T {
    let st = sigma.abs() * expiry.max_val(T::zero()).sqrt();
    let sign = if is_call { 1.0 } else { -1.0 };
    if st.val() <= 1e-14 {
        return (T::from_f64(sign) * (f - k)).max_val(T::zero());
    }
    let d = (f - k) / st;
    T::from_f64(sign) * (f - k) * (T::from_f64(sign) * d).norm_cdf() + st * d.norm_pdf()
}

pub fn price_rfr_caplet_black<T: Real>(
    spec: &RfrCapletSpec<T>,
    sigma: T,
    shift: T,
    q_decay: T,
) -> T {
    let te = rfr_effective_variance_time(spec.tau_0, spec.tau_1, q_decay, spec.rate_type);
    let unit = black76_price(
        spec.forward_rate + shift,
        spec.strike + shift,
        sigma,
        te,
        spec.discount_tau_1,
        spec.is_caplet,
    );
    spec.notional * spec.accrual_fraction * unit
}

pub fn price_rfr_caplet_bachelier<T: Real>(
    spec: &RfrCapletSpec<T>,
    normal_sigma: T,
    q_decay: T,
) -> T {
    let te = rfr_effective_variance_time(spec.tau_0, spec.tau_1, q_decay, spec.rate_type);
    spec.notional
        * spec.accrual_fraction
        * spec.discount_tau_1
        * bachelier_unit(
            spec.forward_rate,
            spec.strike,
            normal_sigma,
            te,
            spec.is_caplet,
        )
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EffectiveSabrParams<T: Real> {
    pub alpha_hat: T,
    pub beta: T,
    pub rho_hat: T,
    pub nu_hat: T,
    pub exercise_time: T,
}

pub fn willems_backward_sabr_params<T: Real>(
    tau_0: T,
    tau_1: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    q: T,
) -> EffectiveSabrParams<T> {
    let q = q.max_val(T::zero());
    // The two closed forms meet at the accrual boundary.  Treat an
    // infinitesimal negative time as the boundary itself to avoid numerical
    // branch noise when a date is represented by an AD perturbation.
    if tau_0.val() >= 0.0 {
        let tau = q * tau_0 * 2.0 + tau_1;
        let gamma = tau
            * (tau.powf(3.0) * 2.0
                + tau_1.powf(3.0)
                + (q * q * 4.0 - q * 2.0) * tau_0.powf(3.0)
                + q * 6.0 * tau_0 * tau_0 * tau_1)
            / ((q * 4.0 + 3.0) * (q * 2.0 + 1.0))
            + q * rho
                * rho
                * 3.0
                * (tau_1 - tau_0).powf(2.0)
                * (tau * tau * 3.0 - tau_1 * tau_1 + q * 5.0 * tau_0 * tau_0 + tau_0 * tau_1 * 4.0)
                / ((q * 4.0 + 3.0) * (q * 3.0 + 2.0).powf(2.0));
        let rho_hat = rho * (tau * tau * 3.0 + q * 2.0 * tau_0 * tau_0 + tau_1 * tau_1)
            / (gamma.sqrt() * (q * 6.0 + 4.0));
        let nu_hat_sq = nu * nu * gamma * (q * 2.0 + 1.0) / (tau.powf(3.0) * tau_1);
        let h = nu * nu * (tau * tau + q * 2.0 * tau_0 * tau_0 + tau_1 * tau_1)
            / (tau_1 * tau * (q + 1.0) * 2.0)
            - nu_hat_sq;
        let alpha_hat = alpha * (tau / ((q * 2.0 + 1.0) * tau_1)).sqrt() * (h * tau_1 * 0.25).exp();
        EffectiveSabrParams {
            alpha_hat,
            beta,
            rho_hat,
            nu_hat: nu_hat_sq.max_val(T::zero()).sqrt(),
            exercise_time: tau_1,
        }
    } else {
        let zeta = T::from_f64(3.0) / (q * 4.0 + 3.0)
            * (T::one() / (q * 2.0 + 1.0) + rho * rho * q * 2.0 / (q * 3.0 + 2.0).powf(2.0));
        let rho_hat = rho * 2.0 / (zeta.sqrt() * (q * 3.0 + 2.0));
        let nu_hat = nu * (zeta * (q * 2.0 + 1.0)).sqrt();
        let alpha_hat = alpha / (q * 2.0 + 1.0).sqrt()
            * (tau_1 / (tau_1 - tau_0)).pow(q)
            * ((nu * nu / (q + 1.0) - nu_hat * nu_hat) * tau_1 * 0.25).exp();
        EffectiveSabrParams {
            alpha_hat,
            beta,
            rho_hat,
            nu_hat,
            exercise_time: tau_1,
        }
    }
}

fn hagan_black_vol<T: Real>(f: T, k: T, expiry: T, alpha: T, beta: T, rho: T, nu: T) -> T {
    let one_minus = T::one() - beta;
    let fk = f * k;
    let log_fk = (f / k).ln();
    let fk_pow_half = fk.pow(one_minus * 0.5);
    let fk_pow = fk_pow_half * fk_pow_half;
    let z = nu / alpha * fk_pow_half * log_fk;
    let z_over_x = if z.val().abs() < 1e-8 {
        T::one() - rho * z * 0.5 + (T::from_f64(2.0) - rho * rho * 3.0) * z * z / 12.0
    } else {
        let x = ((T::one() - rho * z * 2.0 + z * z).sqrt() + z - rho) / (T::one() - rho);
        z / x.ln()
    };
    let corr = T::one()
        + expiry
            * (one_minus * one_minus * alpha * alpha / (fk_pow * 24.0)
                + rho * beta * nu * alpha / (fk_pow_half * 4.0)
                + (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0);
    alpha * z_over_x * corr / fk_pow_half
}

#[allow(clippy::too_many_arguments)]
pub fn willems_backward_sabr_implied_vol<T: Real>(
    forward: T,
    strike: T,
    tau_0: T,
    tau_1: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    q: T,
) -> T {
    let p = willems_backward_sabr_params(tau_0, tau_1, alpha, beta, rho, nu, q);
    hagan_black_vol(
        forward,
        strike,
        p.exercise_time,
        p.alpha_hat,
        p.beta,
        p.rho_hat,
        p.nu_hat,
    )
}

pub fn willems_backward_sabr_caplet_price<T: Real>(
    spec: &RfrCapletSpec<T>,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    q: T,
) -> T {
    if spec.rate_type == RfrRateType::BackwardLooking {
        let p = willems_backward_sabr_params(spec.tau_0, spec.tau_1, alpha, beta, rho, nu, q);
        let vol = hagan_black_vol(
            spec.forward_rate,
            spec.strike,
            p.exercise_time,
            p.alpha_hat,
            p.beta,
            p.rho_hat,
            p.nu_hat,
        );
        spec.notional
            * spec.accrual_fraction
            * black76_price(
                spec.forward_rate,
                spec.strike,
                vol,
                p.exercise_time,
                spec.discount_tau_1,
                spec.is_caplet,
            )
    } else {
        let t0 = spec.tau_0.max_val(T::zero());
        let vol = hagan_black_vol(spec.forward_rate, spec.strike, t0, alpha, beta, rho, nu);
        spec.notional
            * spec.accrual_fraction
            * black76_price(
                spec.forward_rate,
                spec.strike,
                vol,
                t0,
                spec.discount_tau_1,
                spec.is_caplet,
            )
    }
}

pub fn willems_backward_sabr_caplet_strip<T: Real>(
    spec: &RfrCapletSpec<T>,
    strikes: &[T],
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    q: T,
) -> Vec<T> {
    let notional_accrual = spec.notional * spec.accrual_fraction;
    if spec.rate_type == RfrRateType::BackwardLooking {
        let p = willems_backward_sabr_params(spec.tau_0, spec.tau_1, alpha, beta, rho, nu, q);
        strikes
            .iter()
            .map(|&k| {
                let vol = hagan_black_vol(
                    spec.forward_rate,
                    k,
                    p.exercise_time,
                    p.alpha_hat,
                    p.beta,
                    p.rho_hat,
                    p.nu_hat,
                );
                notional_accrual
                    * black76_price(
                        spec.forward_rate,
                        k,
                        vol,
                        p.exercise_time,
                        spec.discount_tau_1,
                        spec.is_caplet,
                    )
            })
            .collect()
    } else {
        let t0 = spec.tau_0.max_val(T::zero());
        strikes
            .iter()
            .map(|&k| {
                let vol = hagan_black_vol(spec.forward_rate, k, t0, alpha, beta, rho, nu);
                notional_accrual
                    * black76_price(
                        spec.forward_rate,
                        k,
                        vol,
                        t0,
                        spec.discount_tau_1,
                        spec.is_caplet,
                    )
            })
            .collect()
    }
}

fn hw_b<T: Real>(a: T, dt: T, e_adt: T) -> T {
    if a.val().abs() < 1e-10 {
        dt
    } else {
        (T::one() - e_adt) / a
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hw1f_rfr_caplet_price<T: Real>(
    curve: &impl YieldTermStructure<T>,
    a: T,
    sigma: T,
    tau_0: f64,
    tau_1: f64,
    strike: T,
    notional: T,
    arg7: impl Into<HwRfrArg>,
    arg8: impl Into<HwRfrArg>,
) -> T {
    let (is_caplet, rate_type) = match (arg7.into(), arg8.into()) {
        (HwRfrArg::Bool(b), HwRfrArg::Rate(r)) => (b, r),
        (HwRfrArg::Rate(r), HwRfrArg::Bool(b)) => (b, r),
        _ => (true, RfrRateType::BackwardLooking),
    };
    let t0 = T::from_f64(tau_0.max(0.0));
    let t1 = T::from_f64(tau_1);
    let dt = t1 - T::from_f64(tau_0);
    let small_a = a.val().abs() < 1e-10;
    let e_adt = if small_a { T::one() } else { (-a * dt).exp() };
    let b = hw_b(a, dt, e_adt);
    let srr = if small_a {
        sigma * sigma * t0
    } else {
        sigma * sigma / (a * 2.0) * (T::one() - (-a * t0 * 2.0).exp())
    };
    let szz = if small_a {
        sigma * sigma * dt.powf(3.0) / 3.0
    } else {
        sigma * sigma / (a * a)
            * (dt - (T::one() - e_adt) * 2.0 / a + (T::one() - e_adt * e_adt) / (a * 2.0))
    };
    let variance = match rate_type {
        RfrRateType::ForwardLooking => b * b * srr,
        RfrRateType::BackwardLooking => b * b * srr + szz,
    };
    let p0 = curve.discount_factor(tau_0.max(0.0));
    let p1 = curve.discount_factor(tau_1);
    let k_inv = T::one() + dt * strike;
    let st = variance.max_val(T::zero()).sqrt();
    if st.val() < 1e-14 {
        return notional
            * (if is_caplet {
                (p0 - k_inv * p1).max_val(T::zero())
            } else {
                (k_inv * p1 - p0).max_val(T::zero())
            });
    }
    let d1 = ((p0 / (k_inv * p1)).ln() + variance * 0.5) / st;
    let d2 = d1 - st;
    notional
        * if is_caplet {
            p0 * d1.norm_cdf() - k_inv * p1 * d2.norm_cdf()
        } else {
            k_inv * p1 * (-d2).norm_cdf() - p0 * (-d1).norm_cdf()
        }
}

pub fn hw1f_sofr_futures_rate_3m<T: Real>(
    curve: &impl YieldTermStructure<T>,
    a: T,
    sigma: T,
    tau_0: f64,
    tau_1: f64,
) -> T {
    let t0 = T::from_f64(tau_0.max(0.0));
    let dt = T::from_f64(tau_1 - tau_0);
    let small_a = a.val().abs() < 1e-10;
    let e_adt = if small_a { T::one() } else { (-a * dt).exp() };
    let b = hw_b(a, dt, e_adt);
    let e_at0 = if small_a { T::one() } else { (-a * t0).exp() };
    let srr = if small_a {
        sigma * sigma * t0
    } else {
        sigma * sigma / (a * 2.0) * (T::one() - e_at0 * e_at0)
    };
    let srz = if small_a {
        sigma * sigma * t0 * t0 * 0.5
    } else {
        sigma * sigma / (a * a) * (T::one() - e_at0).powf(2.0) * 0.5
    };
    let szz = if small_a {
        sigma * sigma * dt.powf(3.0) / 3.0
    } else {
        sigma * sigma / (a * a)
            * (dt - (T::one() - e_adt) * 2.0 / a + (T::one() - e_adt * e_adt) / (a * 2.0))
    };
    let conv = b * srz + b * b * srr * 0.5 + szz;
    ((curve.discount_factor(tau_0.max(0.0)) / curve.discount_factor(tau_1)) * conv.exp() - T::one())
        / dt
}

#[derive(Clone, Debug, PartialEq)]
pub struct TenorBasisSwapSpec<T: Real = f64> {
    pub notional: T,
    pub short_leg_times: Vec<f64>,
    pub long_leg_times: Vec<f64>,
    pub short_leg_basis_spread: T,
    pub pay_short_leg: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TenorBasisValuation<T: Real> {
    pub npv: T,
    pub fair_short_basis_spread: T,
    pub short_leg_bpv: T,
    pub long_leg_pv: T,
}
pub fn price_tenor_basis_swap<T: Real>(
    s: &TenorBasisSwapSpec<T>,
    d: &impl YieldTermStructure<T>,
    sh: &impl YieldTermStructure<T>,
    lo: &impl YieldTermStructure<T>,
) -> TenorBasisValuation<T> {
    let mut sf = T::zero();
    let mut bpv = T::zero();
    let mut prev = 0.0;
    for &t in &s.short_leg_times {
        if t <= prev + 1e-8 {
            continue;
        }
        let tau = t - prev;
        let p0 = if prev <= 1e-12 {
            T::one()
        } else {
            sh.discount_factor(prev)
        };
        let p1 = sh.discount_factor(t).max_val(T::from_f64(1e-12));
        let df = d.discount_factor(t);
        sf += s.notional * (p0 / p1 - T::one()) * df;
        bpv += s.notional * df * tau;
        prev = t;
    }
    let mut lp = T::zero();
    prev = 0.0;
    for &t in &s.long_leg_times {
        if t <= prev + 1e-8 {
            continue;
        }
        let p0 = if prev <= 1e-12 {
            T::one()
        } else {
            lo.discount_factor(prev)
        };
        let p1 = lo.discount_factor(t).max_val(T::from_f64(1e-12));
        lp += s.notional * (p0 / p1 - T::one()) * d.discount_factor(t);
        prev = t;
    }
    let fair = (lp - sf) / bpv.max_val(T::from_f64(1e-12));
    let st = sf + s.short_leg_basis_spread * bpv;
    let npv = if s.pay_short_leg { lp - st } else { st - lp };
    TenorBasisValuation {
        npv,
        fair_short_basis_spread: fair,
        short_leg_bpv: bpv,
        long_leg_pv: lp,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinhOuRfrCapletSpec<T: Real = f64> {
    pub notional: T,
    pub start_time: f64,
    pub end_time: f64,
    pub strike: T,
    pub alpha_mean_reversion: T,
    pub sigma_short_rate: T,
    pub gamma_smile: T,
    pub y_star_skew: T,
    pub is_caplet: bool,
    pub is_backward_compounded: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SinhOuRfrCapletValuation<T: Real = f64> {
    pub npv: T,
    pub base_variance: T,
    pub effective_variance: T,
    pub smile_skew_variance_adj: T,
    pub implied_hw_short_rate_vol: T,
    pub c1_shift: T,
    pub c2_skew: T,
    pub c3_smile: T,
}

fn sinh_ou_phi_r<T: Real>(alpha: T, t: f64, v: f64) -> T {
    let tau = (v - t).max(0.0);
    (-alpha * tau).exp()
}

fn sinh_ou_sigma_rr<T: Real>(alpha: T, sigma: T, t: f64, v: f64) -> T {
    let tau = (v - t).max(0.0);
    let s2 = sigma * sigma;
    if alpha.val().abs() < 1e-8 {
        s2 * tau * (T::one() - alpha * tau)
    } else {
        s2 * (T::one() - (-alpha * (2.0 * tau)).exp()) / (alpha * 2.0)
    }
}

fn sinh_ou_psi_r<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, v: f64) -> T {
    (gamma * gamma * sinh_ou_sigma_rr(alpha, sigma, t, v) * 0.5).exp()
}

const GL4_NODES: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];
const GL4_WEIGHTS: [f64; 4] = [
    0.347_854_845_137_453_8,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_8,
];

fn sinh_ou_sigma_rz<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, v: f64) -> T {
    if v <= t + 1e-12 {
        return T::zero();
    }
    let mid = 0.5 * (t + v);
    let half = 0.5 * (v - t);
    let mut sum = T::zero();
    for m in 0..4 {
        let u = mid + half * GL4_NODES[m];
        let integrand = sinh_ou_psi_r(alpha, sigma, gamma, t, u)
            * sinh_ou_phi_r(alpha, u, v)
            * sinh_ou_sigma_rr(alpha, sigma, t, u);
        sum += integrand * (half * GL4_WEIGHTS[m]);
    }
    sum
}

fn sinh_ou_sigma_zz<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, v: f64) -> T {
    if v <= t + 1e-12 {
        return T::zero();
    }
    let mid = 0.5 * (t + v);
    let half = 0.5 * (v - t);
    let mut sum = T::zero();
    for m in 0..4 {
        let u = mid + half * GL4_NODES[m];
        let integrand =
            sinh_ou_psi_r(alpha, sigma, gamma, t, u) * sinh_ou_sigma_rz(alpha, sigma, gamma, t, u);
        sum += integrand * (half * GL4_WEIGHTS[m]);
    }
    sum * 2.0
}

fn sinh_ou_b_star<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, v: f64) -> T {
    if v <= t + 1e-12 {
        return T::zero();
    }
    let mid = 0.5 * (t + v);
    let half = 0.5 * (v - t);
    let mut sum = T::zero();
    for m in 0..4 {
        let u = mid + half * GL4_NODES[m];
        let integrand = sinh_ou_psi_r(alpha, sigma, gamma, t, u) * sinh_ou_phi_r(alpha, t, u);
        sum += integrand * (half * GL4_WEIGHTS[m]);
    }
    sum
}

fn sinh_ou_b_plus<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, t1: f64, v: f64) -> T {
    if v <= t1 + 1e-12 {
        return T::zero();
    }
    let mid = 0.5 * (t1 + v);
    let half = 0.5 * (v - t1);
    let mut sum = T::zero();
    for m in 0..4 {
        let u = mid + half * GL4_NODES[m];
        let integrand = sinh_ou_psi_r(alpha, sigma, gamma, t, u) * sinh_ou_phi_r(alpha, t1, u);
        sum += integrand * (half * GL4_WEIGHTS[m]);
    }
    sum
}

/// Turfus & Romero-Bermudez (2023) analytic backward-looking compounded RFR & forward-looking
/// term caplet/floorlet pricing with explicit smile ($\gamma$) and skew ($y^*$).
pub fn price_sinh_ou_rfr_caplet<T: Real>(
    spec: &SinhOuRfrCapletSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> SinhOuRfrCapletValuation<T> {
    let t1 = spec.start_time.max(0.0);
    let t2 = spec.end_time.max(t1 + 1e-8);
    let delta = t2 - t1;
    let alpha = spec.alpha_mean_reversion;
    let sigma = spec.sigma_short_rate;
    let gamma = spec.gamma_smile;
    let y_star = spec.y_star_skew;

    let d1_df = curve.discount_factor(t1).max_val(T::from_f64(1e-12));
    let d2_df = curve.discount_factor(t2).max_val(T::from_f64(1e-12));
    let k_inv = T::one() + spec.strike * delta;

    let mid = 0.5 * (t1 + t2);
    let half = 0.5 * delta;
    let mut u_nodes = [0.0_f64; 4];
    let mut w_nodes = [0.0_f64; 4];
    let mut phi_1u = [T::zero(); 4];
    let mut sig_rr_1u = [T::zero(); 4];
    let mut psi_1u = [T::zero(); 4];
    let mut sig_rz_1u = [T::zero(); 4];
    for m in 0..4 {
        let u = mid + half * GL4_NODES[m];
        u_nodes[m] = u;
        w_nodes[m] = half * GL4_WEIGHTS[m];
        phi_1u[m] = sinh_ou_phi_r(alpha, t1, u);
        sig_rr_1u[m] = sinh_ou_sigma_rr(alpha, sigma, t1, u);
        psi_1u[m] = (gamma * gamma * sig_rr_1u[m] * 0.5).exp();
        sig_rz_1u[m] = sinh_ou_sigma_rz(alpha, sigma, gamma, t1, u);
    }
    let mut b_star_12 = T::zero();
    let mut sig_zz_12 = T::zero();
    for m in 0..4 {
        b_star_12 += psi_1u[m] * phi_1u[m] * w_nodes[m];
        sig_zz_12 += psi_1u[m] * sig_rz_1u[m] * w_nodes[m];
    }
    sig_zz_12 = sig_zz_12 * 2.0;
    let sig_rr_01 = sinh_ou_sigma_rr(alpha, sigma, 0.0, t1);
    let v_comp = b_star_12 * b_star_12 * sig_rr_01 + sig_zz_12;
    let v_term = (b_star_12 * b_star_12 * sig_rr_01).max_val(T::from_f64(1e-14));
    let v_base = if spec.is_backward_compounded {
        v_comp.max_val(T::from_f64(1e-14))
    } else {
        v_term
    };
    let sqrt_v = v_base.sqrt();

    let mut c1 = T::zero();
    let mut c2 = T::zero();
    let mut c3 = T::zero();
    for m in 0..4 {
        let u = u_nodes[m];
        let w = w_nodes[m];
        let sig_rr_0u = sinh_ou_sigma_rr(alpha, sigma, 0.0, u);
        let y_st = gamma
            * (y_star
                - sinh_ou_b_plus(alpha, sigma, gamma, 0.0, u, t2) * sig_rr_0u
                - sinh_ou_sigma_rz(alpha, sigma, gamma, 0.0, u));
        let psi_val = if spec.is_backward_compounded {
            (b_star_12 * phi_1u[m] * sig_rr_01
                + sig_rz_1u[m]
                + sinh_ou_b_plus(alpha, sigma, gamma, t1, u, t2) * sig_rr_1u[m])
                / sqrt_v
        } else {
            (b_star_12 * phi_1u[m] * sig_rr_01) / sqrt_v
        };
        let psi0 = (gamma * gamma * sig_rr_0u * 0.5).exp();
        let psi1 = psi_1u[m];
        let ey = y_st.exp();
        let emy = (-y_st).exp();
        let ch = (ey + emy) * 0.5;
        let sh = (ey - emy) * 0.5;
        let psi_val2 = psi_val * psi_val;
        c1 += (psi0 * ch - psi1) * psi_val * w;
        c2 += psi0 * sh * gamma * psi_val2 * (0.5 * w);
        c3 += psi0 * ch * gamma * gamma * psi_val2 * psi_val * (w / 6.0);
    }

    let dz_star = (k_inv * d2_df / d1_df).max_val(T::from_f64(1e-12)).ln();
    let d2_0 = (-dz_star - v_base * 0.5) / sqrt_v;
    let v_adj = sqrt_v * 2.0 * (c1 - c2 * d2_0 + c3 * (d2_0 * d2_0 - T::one()));
    let v_eff = (v_base + v_adj).max_val(T::from_f64(1e-14));
    let st_eff = v_eff.sqrt();
    let d1 = (-dz_star + v_eff * 0.5) / st_eff;
    let d2 = d1 - st_eff;
    let npv = spec.notional
        * if spec.is_caplet {
            d1_df * d1.norm_cdf() - k_inv * d2_df * d2.norm_cdf()
        } else {
            k_inv * d2_df * (-d2).norm_cdf() - d1_df * (-d1).norm_cdf()
        };

    // Baseline Hull-White variance (gamma = 0) for implied HW short-rate volatility
    let b_hw = sinh_ou_b_star(alpha, sigma, T::zero(), t1, t2);
    let v_hw = if spec.is_backward_compounded {
        (b_hw * b_hw * sig_rr_01 + sinh_ou_sigma_zz(alpha, sigma, T::zero(), t1, t2))
            .max_val(T::from_f64(1e-14))
    } else {
        (b_hw * b_hw * sig_rr_01).max_val(T::from_f64(1e-14))
    };
    let implied_hw_vol = sigma * (v_eff / v_hw).sqrt();

    SinhOuRfrCapletValuation {
        npv,
        base_variance: v_base,
        effective_variance: v_eff,
        smile_skew_variance_adj: v_adj,
        implied_hw_short_rate_vol: implied_hw_vol,
        c1_shift: c1,
        c2_skew: c2,
        c3_smile: c3,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CirppSofrFuturesSpec<T: Real = f64> {
    pub start_time: f64,
    pub end_time: f64,
    pub x0: T,
    pub b_drift: T,
    pub beta_mean_reversion: T,
    pub sigma: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirppSofrFuturesValuation<T: Real = f64> {
    pub ois_forward_rate: T,
    pub futures_rate_3m_compounded: T,
    pub convexity_adjustment_3m: T,
    pub futures_rate_1m_arithmetic: T,
    pub convexity_adjustment_1m: T,
    pub shift_integral_l: T,
}

fn cir_bond_phi_psi<T: Real>(b: T, beta: T, sigma: T, tau: f64) -> (T, T) {
    if tau <= 1e-12 {
        return (T::zero(), T::zero());
    }
    let s2 = (sigma * sigma).max_val(T::from_f64(1e-14));
    let th1 = (beta * beta + s2 * 2.0).sqrt();
    let e_th = (th1 * tau).exp();
    let denom = th1 * 2.0 + (beta + th1) * (e_th - T::one());
    let num = th1 * 2.0 * ((th1 + beta) * (0.5 * tau)).exp();
    let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
    let psi = -(e_th - T::one()) * 2.0 / denom;
    (phi, psi)
}

fn cir_compounded_phi_psi<T: Real>(b: T, beta: T, sigma: T, tau: f64) -> (T, T) {
    if tau <= 1e-12 {
        return (T::zero(), T::zero());
    }
    let s2 = (sigma * sigma).max_val(T::from_f64(1e-14));
    let disc = beta * beta - s2 * 2.0;
    if disc.val() > 1e-10 {
        let th = disc.sqrt();
        let e_th = (th * tau).exp();
        let denom = th * 2.0 + (beta + th) * (e_th - T::one());
        let num = th * 2.0 * ((th + beta) * (0.5 * tau)).exp();
        let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
        let psi = (e_th - T::one()) * 2.0 / denom;
        (phi, psi)
    } else if disc.val() < -1e-10 {
        let om = (-disc).sqrt();
        let half_om = om * (0.5 * tau);
        let denom = om * half_om.cos() + beta * half_om.sin();
        let num = om * (beta * (0.5 * tau)).exp();
        let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
        let psi = half_om.sin() * 2.0 / denom;
        (phi, psi)
    } else {
        let denom = T::from_f64(2.0) + beta * tau;
        let phi = (b * 2.0 / s2)
            * (T::from_f64(2.0) * (beta * (0.5 * tau)).exp() / denom)
                .max_val(T::from_f64(1e-14))
                .ln();
        let psi = T::from_f64(2.0 * tau) / denom;
        (phi, psi)
    }
}

/// Fontana (2023) CIR++ exact affine 1M (arithmetic average) & 3M (compounded in-arrears)
/// SOFR futures rates and futures-forward convexity adjustments (Proposition 2.5, Eq. 6.1, Prop. 6.2-6.3).
pub fn price_cirpp_sofr_futures<T: Real>(
    spec: &CirppSofrFuturesSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> CirppSofrFuturesValuation<T> {
    let s = spec.start_time.max(0.0);
    let t = spec.end_time.max(s + 1e-8);
    let dt = t - s;
    let b = spec.b_drift;
    let beta = spec.beta_mean_reversion.max_val(T::from_f64(1e-8));
    let sigma = spec.sigma;
    let x0 = spec.x0;

    let ps = curve.discount_factor(s).max_val(T::from_f64(1e-12));
    let pt = curve.discount_factor(t).max_val(T::from_f64(1e-12));
    let ois_fwd = (ps / pt - T::one()) / dt;
    let log_bond_ratio = (ps / pt).ln();

    if sigma.val().abs() < 1e-10 {
        let cont_fwd = log_bond_ratio / dt;
        return CirppSofrFuturesValuation {
            ois_forward_rate: ois_fwd,
            futures_rate_3m_compounded: ois_fwd,
            convexity_adjustment_3m: T::zero(),
            futures_rate_1m_arithmetic: cont_fwd,
            convexity_adjustment_1m: T::zero(),
            shift_integral_l: log_bond_ratio,
        };
    }

    let (phi_s_neg, psi_s_neg) = cir_bond_phi_psi(b, beta, sigma, s);
    let (phi_t_neg, psi_t_neg) = cir_bond_phi_psi(b, beta, sigma, t);
    let l_st = log_bond_ratio + (phi_t_neg - phi_s_neg) + (psi_t_neg - psi_s_neg) * x0;

    let (phi_tau_pos, u_s) = cir_compounded_phi_psi(b, beta, sigma, dt);
    let s2 = sigma * sigma;
    let e_bs = (-beta * s).exp();
    let one_minus_eb = T::one() - e_bs;
    let denom_s = (T::one() - u_s * s2 * one_minus_eb / (beta * 2.0)).max_val(T::from_f64(1e-12));
    let phi_s_u = -(b * 2.0 / s2) * denom_s.ln();
    let psi_s_u = u_s * e_bs / denom_s;

    let log_mgf_3m = l_st + phi_tau_pos + phi_s_u + psi_s_u * x0;
    let fut_3m = (log_mgf_3m.exp() - T::one()) / dt;
    let conv_3m = fut_3m - ois_fwd;

    let ey_st = (b / beta) * dt + (x0 - b / beta) * (e_bs - (-beta * t).exp()) / beta;
    let fut_1m = (l_st + ey_st) / dt;
    let cont_fwd = log_bond_ratio / dt;
    let conv_1m = fut_1m - cont_fwd;

    CirppSofrFuturesValuation {
        ois_forward_rate: ois_fwd,
        futures_rate_3m_compounded: fut_3m,
        convexity_adjustment_3m: conv_3m,
        futures_rate_1m_arithmetic: fut_1m,
        convexity_adjustment_1m: conv_1m,
        shift_integral_l: l_st,
    }
}
