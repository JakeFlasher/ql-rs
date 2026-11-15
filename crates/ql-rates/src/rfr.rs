//! Backward-looking risk-free-rate (RFR) caplets and Willems effective SABR.
use ql_ad::{Dual, RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff};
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
    if alpha.val() == 0.0 {
        return T::zero();
    }
    let rho = if rho.val() >= 1.0 {
        T::from_f64(1.0 - 1e-14)
    } else if rho.val() <= -1.0 {
        T::from_f64(-1.0 + 1e-14)
    } else {
        rho
    };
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
    #[expect(
        non_upper_case_globals,
        reason = "Preserve the public compatibility alias."
    )]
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
    if alpha.val() == 0.0 {
        return T::zero();
    }
    let rho = if rho.val() >= 1.0 {
        T::from_f64(1.0 - 1e-14)
    } else if rho.val() <= -1.0 {
        T::from_f64(-1.0 + 1e-14)
    } else {
        rho
    };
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

#[expect(
    clippy::too_many_arguments,
    reason = "Preserve the public pricing API."
)]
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

#[expect(
    clippy::too_many_arguments,
    reason = "Preserve the public pricing API."
)]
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
    let x = -alpha * (2.0 * tau);
    if x.val().abs() <= 0.25 {
        // expm1(x)/x through x^13, retaining the alpha Hessian at zero.
        let mut series = T::one();
        for k in (2..=14).rev() {
            series = T::one() + x * series / k as f64;
        }
        s2 * tau * series
    } else {
        -s2 * x.exp_m1() / (alpha * 2.0)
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

// GL14 nodes, weights and integrated cardinal polynomials on [0, 1].
// Rounded from 180-digit values into non-overlapping double-double limbs.
const GL14_NODES: [Dd; 14] = [
    Dd(0.006858095651593831, -2.1182491835070574e-19),
    Dd(0.03578255816821324, 3.529322942000409e-19),
    Dd(0.0863993424651175, -6.367467435679204e-19),
    Dd(0.15635354759415726, 4.367500601219548e-18),
    Dd(0.24237568182092295, 3.801452748645133e-18),
    Dd(0.3404438155360551, -7.908509228549346e-18),
    Dd(0.44597252564632817, 2.7845915069944284e-18),
    Dd(0.5540274743536718, -2.7845915069944284e-18),
    Dd(0.6595561844639449, -4.760264200270848e-17),
    Dd(0.757624318179077, -3.801452748645133e-18),
    Dd(0.8436464524058427, 5.1143650630038276e-17),
    Dd(0.9136006575348825, -1.3241041064246537e-17),
    Dd(0.9642174418317867, 5.5158218937057785e-17),
    Dd(0.9931419043484062, -4.315626198106947e-17),
];
const GL14_WEIGHTS: [Dd; 14] = [
    Dd(0.01755973016587593, 1.3802059904253361e-18),
    Dd(0.040079043579880104, 9.381866714365479e-19),
    Dd(0.06075928534395159, -2.392590544240379e-19),
    Dd(0.07860158357909677, -5.8951829009380775e-18),
    Dd(0.09276919873896891, -4.129099689068892e-18),
    Dd(0.1025992318606478, -1.1184825522324093e-19),
    Dd(0.1076319267315789, -2.351343618068479e-18),
    Dd(0.1076319267315789, -2.351343618068479e-18),
    Dd(0.1025992318606478, -1.1184825522324093e-19),
    Dd(0.09276919873896891, -4.129099689068892e-18),
    Dd(0.07860158357909677, -5.8951829009380775e-18),
    Dd(0.06075928534395159, -2.392590544240379e-19),
    Dd(0.040079043579880104, 9.381866714365479e-19),
    Dd(0.01755973016587593, 1.3802059904253361e-18),
];
const GL14_INTEGRALS: [[Dd; 14]; 14] = [
    [
        Dd(0.008779865082937965, 6.9010299521266805e-19),
        Dd(-0.003283116230429341, 9.060402820798932e-20),
        Dd(0.0024376997719052365, -6.311199801539145e-20),
        Dd(-0.0019580992967758045, 2.1174733883430335e-20),
        Dd(0.0016111677584794634, 7.766522071450607e-20),
        Dd(-0.0013305215627029152, 1.0243797438424732e-19),
        Dd(0.0010896388846622098, -3.7691714761185185e-20),
        Dd(-0.0008763020057404519, 5.415154064634174e-20),
        Dd(0.0006846936910399255, -2.230183596321917e-20),
        Dd(-0.000512348412842921, -3.167760026556682e-20),
        Dd(0.00035884823129834445, 9.388475550725208e-21),
        Dd(-0.0002253310483926721, 1.7488956687533503e-21),
        Dd(0.00011462820860099229, 1.0425296050683137e-21),
        Dd(-3.272742044620176e-05, -8.27199999465126e-22),
    ],
    [
        Dd(0.018998153590193568, 1.3120920697779763e-18),
        Dd(0.020039521789940052, 4.690933357182739e-19),
        Dd(-0.005288286928779058, -4.4002607598720506e-20),
        Dd(0.003551411738969722, 1.4624309490395477e-19),
        Dd(-0.002718226486889443, 6.074742288225443e-20),
        Dd(0.0021638604352249803, 2.74870560986582e-20),
        Dd(-0.0017350699641636412, 9.489674225924854e-20),
        Dd(0.0013771125761774935, 5.883574074070383e-20),
        Dd(-0.001066736477463803, -7.744550873339695e-20),
        Dd(0.0007935680261387297, 1.2487913691119589e-20),
        Dd(-0.0005535932193364374, 4.2367323047962636e-20),
        Dd(0.0003466812812695393, -8.409300809040758e-21),
        Dd(-0.00017605996067176051, 4.969744632121219e-21),
        Dd(5.0221767603297296e-05, 1.8452707218014956e-21),
    ],
    [
        Dd(0.016855223027950315, -7.669181285340294e-19),
        Dd(0.043567390769640876, -3.1488720497033523e-18),
        Dd(0.030379642671975796, -1.1962952721201894e-19),
        Dd(-0.006939231755190351, -2.694411729421769e-19),
        Dd(0.004334404705500905, 2.7365350176684087e-19),
        Dd(-0.0031635153229594357, -1.400991798764524e-19),
        Dd(0.002422772890543591, 2.1314152559375485e-19),
        Dd(-0.0018712135505188842, -3.6316531600629066e-20),
        Dd(0.0014245300638396421, 8.023914713890632e-20),
        Dd(-0.0010476043031229828, -7.909620990764074e-20),
        Dd(0.0007251532526258533, -2.222746990146405e-21),
        Dd(-0.00045177184598141877, 1.5840704893198846e-20),
        Dd(0.0002286836341420811, 4.48143361351071e-21),
        Dd(-6.512177332848002e-05, 4.570809799388092e-21),
    ],
    [
        Dd(0.017997172946590066, 4.807796475114235e-19),
        Dd(0.03826817439156367, -1.2283801969490024e-18),
        Dd(0.06612333455368719, 5.308333832302151e-18),
        Dd(0.03930079178954839, -2.9475914504690388e-18),
        Dd(-0.008233735364913359, 6.498716029375572e-19),
        Dd(0.0048594874272578584, 1.876768829414172e-20),
        Dd(-0.0033912837807224447, -1.1802127460883246e-19),
        Dd(0.0024911995991294665, -2.073297671997544e-19),
        Dd(-0.001840210378751692, 5.337697718906768e-20),
        Dd(0.0013274581994761573, 9.182451638882694e-20),
        Dd(-0.0009072771211823127, 1.3452038184488708e-20),
        Dd(0.000560545874372257, -4.0417987332800217e-22),
        Dd(-0.00028227785946556577, 2.6626728270064696e-20),
        Dd(8.016731756758802e-05, 3.579985646499348e-21),
    ],
    [
        Dd(0.01725476179840663, 4.847409510465771e-19),
        Dd(0.04125339799178539, 3.25662546482699e-18),
        Dd(0.057920462373854405, 6.773217927239586e-20),
        Dd(0.08557787147691973, 5.463864900490094e-18),
        Dd(0.046384599369484455, -2.064549844534446e-18),
        Dd(-0.009128120003068821, -2.4855298136958625e-19),
        Dd(0.005129823906586827, 1.121125792730671e-19),
        Dd(-0.0034239950868932335, -2.0090018714066096e-19),
        Dd(0.0024010077122040086, -1.7093681348279955e-19),
        Dd(-0.0016785938592608716, -8.651892902273283e-20),
        Dd(0.0011247301694118543, 1.0048985855249225e-19),
        Dd(-0.0006861295521167755, -2.598831139587617e-20),
        Dd(0.00034284490903825485, -7.962615388388374e-21),
        Dd(-9.697938542889791e-05, -5.5677453954076654e-21),
    ],
    [
        Dd(0.017787447266649898, 7.463926749356678e-19),
        Dd(0.03923375989586625, -1.8207582575077513e-18),
        Dd(0.06263271974216154, -4.57155711063083e-18),
        Dd(0.07487871548117603, 2.9871099868694744e-18),
        Dd(0.10102275350074334, -8.397102287320132e-19),
        Dd(0.0512996159303239, -5.592412761162046e-20),
        Dd(-0.009586369759531609, -1.2862881502123162e-19),
        Dd(0.005142894256540038, -2.763390088799544e-20),
        Dd(-0.0032729820028594503, 1.6430507484905303e-19),
        Dd(0.002170967146516065, 4.411035547495147e-20),
        Dd(-0.001409790768073487, 3.0833575154525714e-20),
        Dd(0.0008436069847718634, 2.794621145626738e-20),
        Dd(-0.00041670660679593135, -2.145059019887882e-20),
        Dd(0.0001171844685666714, 1.6848304916028798e-21),
    ],
    [
        Dd(0.01738195982045945, -1.136678815726172e-18),
        Dd(0.04072513388802148, -6.685323505727547e-19),
        Dd(0.059391606125988296, 1.999651839829707e-18),
        Dd(0.08107817471358106, -4.933584261263582e-18),
        Dd(0.08834774436258411, 3.432942978662278e-18),
        Dd(0.1117373584697993, -7.795639692008253e-19),
        Dd(0.05381596336578945, -1.1756718090342396e-18),
        Dd(-0.009589445027467062, 3.287521903961639e-19),
        Dd(0.004902420836314289, -3.8233020862859205e-19),
        Dd(-0.0029511808470121578, 9.508559014982706e-21),
        Dd(0.0018192764865347, -4.222517933925016e-20),
        Dd(-0.001056318524697452, 2.7957997964249415e-20),
        Dd(0.0005127972399180805, 4.2564025380284643e-20),
        Dd(-0.0001429652634853698, -9.731656406646768e-21),
    ],
    [
        Dd(0.0177026954293613, 4.141556915950288e-19),
        Dd(0.03956624633996202, 1.2208832978019147e-18),
        Dd(0.061815603868649045, -9.1773835587959e-19),
        Dd(0.07678230709256206, 4.121702265267814e-18),
        Dd(0.09572037958598106, 1.0655621798465472e-18),
        Dd(0.09769681102433352, -2.3316032605598596e-18),
        Dd(0.11722137175904596, 7.893511434889712e-19),
        Dd(0.05381596336578945, -1.1756718090342396e-18),
        Dd(-0.009138126609151503, 6.677157139775844e-19),
        Dd(0.004421454376384796, 2.4421297416446257e-19),
        Dd(-0.002476591134484286, -9.42369016860922e-20),
        Dd(0.0013676792179632947, -7.050654928273615e-20),
        Dd(-0.0006460903081413738, -1.9584236718953974e-20),
        Dd(0.00017777034541648337, -3.88524487728971e-21),
    ],
    [
        Dd(0.01744254569730926, 8.90630182315256e-19),
        Dd(0.04049575018667604, -3.4313815369308664e-18),
        Dd(0.05991567835917973, 1.250677775599401e-18),
        Dd(0.08001137434717026, -6.7933782140810065e-18),
        Dd(0.09059823159245284, 3.633045597351789e-18),
        Dd(0.10587221386350726, -6.347685495991119e-18),
        Dd(0.10248903247503886, -5.793156669134098e-18),
        Dd(0.1172182964911105, 4.716179100859981e-18),
        Dd(0.0512996159303239, -5.592412761162046e-20),
        Dd(-0.008253554761774435, 1.8005749161673604e-19),
        Dd(0.0037228680979207365, -2.0867550792351628e-19),
        Dd(-0.001873434398209947, -4.510633735225595e-21),
        Dd(0.0008452836840138574, 4.843949773053826e-20),
        Dd(-0.00022771710077396722, 1.0397066310503222e-20),
    ],
    [
        Dd(0.017656709551304828, 1.6568242789421199e-18),
        Dd(0.03973619867084185, 2.355612111056092e-18),
        Dd(0.06144541489606837, -1.1890526982651158e-18),
        Dd(0.07747685340968491, 3.54530635838187e-18),
        Dd(0.09444779259822977, 4.631036619837877e-18),
        Dd(0.10019822414844379, 6.130620724178384e-18),
        Dd(0.11105592181847213, 3.487407865996805e-18),
        Dd(0.10250210282499207, -4.1981796733183535e-18),
        Dd(0.11172735186371663, -5.067465701784076e-18),
        Dd(0.046384599369484455, -2.064549844534446e-18),
        Dd(-0.006976287897822964, -8.334520757892554e-20),
        Dd(0.0028388229700971874, 1.2668963529776801e-19),
        Dd(-0.0011743544119052856, 6.680598607766773e-20),
        Dd(0.00030496836746930165, -2.610680723391978e-20),
    ],
    [
        Dd(0.017479562848308344, -7.9177834019217215e-19),
        Dd(0.04036132143934567, 1.074190269039309e-18),
        Dd(0.060198739469579335, 5.200866461891432e-19),
        Dd(0.07950886070027909, -5.3665338528798134e-18),
        Dd(0.09144174053949275, -1.0095595001280144e-19),
        Dd(0.1044394422393995, 2.6845563658189317e-19),
        Dd(0.10514072713244943, -8.429712438861194e-19),
        Dd(0.11102321051230134, 2.537167215476573e-18),
        Dd(0.09773974443338994, 5.073554484413039e-18),
        Dd(0.10100293410388227, -1.3095243400528343e-18),
        Dd(0.03930079178954839, -2.9475914504690388e-18),
        Dd(-0.005364049209735598, -3.434224587957671e-19),
        Dd(0.0018108691883164337, -1.837476585458603e-21),
        Dd(-0.00043744278071413447, -2.2145503698766262e-20),
    ],
    [
        Dd(0.017624851939204413, -1.0367146531542994e-18),
        Dd(0.039850359945738024, -6.925980209052195e-19),
        Dd(0.06121105718993301, -1.9356131266697684e-18),
        Dd(0.07787643032647092, -2.206672767497216e-18),
        Dd(0.09381680304209189, 6.996477628366624e-20),
        Dd(0.10117470179680815, 6.746806501545081e-18),
        Dd(0.10950314028209777, 4.840707251936479e-18),
        Dd(0.10520915384103531, -6.46761296461005e-18),
        Dd(0.10576274718360724, -6.9106429792540165e-18),
        Dd(0.088434794033468, -1.8006679768705214e-18),
        Dd(0.08554081533428712, 4.457904379229245e-19),
        Dd(0.030379642671975796, -1.1962952721201894e-19),
        Dd(-0.0034883471897607684, 1.839309001920843e-19),
        Dd(0.0007045071379256176, -2.1280226011643416e-20),
    ],
    [
        Dd(0.017509508398272634, 5.78761617495475e-19),
        Dd(0.04025510354055187, -2.156759264779261e-18),
        Dd(0.060412604062682056, -2.6160945330831068e-18),
        Dd(0.0791551767984332, 2.4108065041523445e-18),
        Dd(0.09197563071283017, 4.640449994372575e-18),
        Dd(0.1036659683381116, -2.5124318098694483e-19),
        Dd(0.1062548141554014, -1.5428176208207794e-18),
        Dd(0.10936699669574254, -4.831485139795837e-18),
        Dd(0.10043537142542282, 4.197473378620119e-18),
        Dd(0.09548742522585835, 3.1827276609502845e-18),
        Dd(0.07505017184012705, -5.174064257853628e-18),
        Dd(0.06604757227273066, -6.266788612744142e-18),
        Dd(0.020039521789940052, 4.690933357182739e-19),
        Dd(-0.0014384234243176378, 6.811392064735971e-20),
    ],
    [
        Dd(0.017592457586322132, 1.22517912813001e-18),
        Dd(0.039964415371279115, -2.1392795225961393e-18),
        Dd(0.06098461639234427, -2.192571860566699e-18),
        Dd(0.07824273534779842, 5.854057218147197e-20),
        Dd(0.09328154715181183, -5.3984646957859296e-18),
        Dd(0.10191453816960788, -5.7273977161846445e-18),
        Dd(0.10850822873731934, 4.208138093446756e-18),
        Dd(0.10654228784691669, -3.6146945102898994e-18),
        Dd(0.10392975342335072, 1.7372776808664197e-18),
        Dd(0.09115803098048944, 2.732128994123831e-18),
        Dd(0.08055968287587258, -4.615315027838902e-18),
        Dd(0.05832158557204636, -1.04350879439705e-18),
        Dd(0.04336215981030945, -3.0555451777192574e-18),
        Dd(0.008779865082937965, 6.9010299521266805e-19),
    ],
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

// Third GL14 limbs, rounded from 180-digit nodes and cardinal integrals.
const GL14_NODES_LOW: [f64; 14] = [
    4.544445139531946e-36,
    -1.882021330377822e-35,
    1.6071351448806583e-35,
    2.125136356436263e-34,
    -2.249174747657562e-34,
    -7.482039873655218e-35,
    2.4603006423512004e-35,
    -2.4603006423512004e-35,
    7.482039873655218e-35,
    2.249174747657562e-34,
    2.868974275375951e-33,
    4.6541113464800235e-34,
    1.1743781799361198e-33,
    -1.9786226381364488e-33,
];
const GL14_WEIGHTS_LOW: [f64; 14] = [
    -4.2354184182466133e-35,
    3.7454162378759217e-35,
    -1.7930713105463432e-35,
    3.3703865540879115e-34,
    3.777161087252485e-34,
    1.1756100828959907e-35,
    1.8543599091384232e-35,
    1.8543599091384232e-35,
    1.1756100828959907e-35,
    3.777161087252485e-34,
    3.3703865540879115e-34,
    -1.7930713105463432e-35,
    3.7454162378759217e-35,
    -4.2354184182466133e-35,
];
const GL14_INTEGRALS_LOW: [[f64; 14]; 14] = [
    [
        -2.1177092091233066e-35,
        1.4038958951971209e-36,
        -5.678066189151108e-36,
        -9.981355901871861e-37,
        -4.044238590578196e-36,
        -5.2227641967342546e-36,
        -2.8565957765125333e-36,
        -2.730631728667792e-36,
        1.0601461926830244e-36,
        -1.0970529247433149e-36,
        -3.4953390009145064e-37,
        -1.290586675084219e-37,
        -1.412477872708491e-38,
        1.6200289355190023e-38,
    ],
    [
        8.152652125341613e-35,
        1.8727081189379609e-35,
        -1.8488370484867783e-36,
        1.6925083494665808e-36,
        3.666242525590942e-36,
        -2.138741962728831e-36,
        3.055510203052312e-36,
        -1.2917862065612815e-36,
        -1.5671944253882424e-36,
        -1.8551779033389998e-37,
        4.900057880143515e-37,
        2.2925502344478212e-37,
        -1.3357052736891554e-37,
        8.124823345352762e-38,
    ],
    [
        2.3914902860110722e-36,
        -2.2528929155672566e-35,
        -8.965356552731716e-36,
        8.77414828770558e-37,
        -1.3915596617367782e-36,
        6.446657306629153e-36,
        5.844912138597678e-36,
        9.227898283590552e-37,
        -9.160414716460212e-37,
        2.4667987007332973e-36,
        6.299865576389319e-39,
        4.466546889532711e-37,
        -2.21876786134645e-37,
        -1.528743324789886e-37,
    ],
    [
        4.728461594369819e-35,
        3.8619618502679296e-35,
        -3.0227246784896214e-34,
        1.6851932770439558e-34,
        2.729686455013793e-35,
        -1.3710969759775573e-36,
        -1.0089526215459569e-35,
        -3.9312952596035636e-36,
        1.547253947782323e-36,
        2.0265491359362697e-36,
        -5.164708955513643e-37,
        1.5890696459136558e-38,
        5.0780378490226955e-37,
        -2.4145901094379735e-39,
    ],
    [
        -4.479204448076852e-35,
        1.1900609827219888e-34,
        3.87540384678961e-36,
        3.6909513339598822e-34,
        1.8885805436262424e-34,
        1.3577045948761552e-35,
        -8.748995692699473e-36,
        -9.731525697505448e-36,
        6.488921283895068e-36,
        -5.5264214234852776e-36,
        2.01453606579934e-38,
        8.25768955799512e-37,
        5.658459300824985e-37,
        -3.791008362783309e-38,
    ],
    [
        2.0126937067817785e-35,
        -1.0217796013788466e-34,
        -5.171835373629139e-35,
        1.6358845792259232e-34,
        -2.2422204360311965e-35,
        5.878050414479954e-36,
        7.783659509652338e-36,
        -2.4444768071481546e-36,
        -4.309554317362444e-36,
        -1.8296610763917284e-36,
        -5.712982274086317e-37,
        -1.9205055789368807e-37,
        -1.172832884376479e-36,
        2.8798097705540515e-38,
    ],
    [
        -6.295048644312401e-35,
        -3.0644822460291417e-35,
        1.170313849076451e-34,
        3.3048781776752642e-34,
        -1.9898940509034743e-35,
        -3.184409699017914e-35,
        9.271799545692116e-36,
        -2.2501313389722286e-35,
        1.82179003851329e-35,
        3.3403821230091616e-38,
        -5.582511843261304e-37,
        -1.3546924348001706e-36,
        1.5636827882435515e-36,
        6.20581201395001e-37,
    ],
    [
        2.3229076454450098e-35,
        -8.448014193368657e-35,
        6.166488332006819e-35,
        1.2596228477771242e-35,
        4.666349571246224e-35,
        4.1686449053507904e-35,
        -7.103336128574381e-36,
        9.271799545692116e-36,
        4.360019781913905e-35,
        1.2429060356836066e-35,
        -5.486224511155468e-36,
        -2.554414336486064e-36,
        -1.1141225373656543e-36,
        2.837598784487425e-37,
    ],
    [
        8.814391043513513e-35,
        1.2589569586818232e-34,
        -8.996103546209109e-35,
        7.279458628295486e-35,
        1.7491571321049642e-34,
        1.6051040097536503e-34,
        3.0987756755661774e-34,
        -3.0220367638119393e-34,
        5.878050414479954e-36,
        -9.121800096727159e-36,
        4.9313273523157185e-36,
        -6.659667285391942e-38,
        1.2059077638112998e-36,
        7.134550499222572e-37,
    ],
    [
        -4.758248879052215e-35,
        4.290684752488683e-35,
        6.851221854378368e-35,
        -1.8057516250593648e-34,
        -1.2231408025291563e-34,
        -3.0769643641786097e-34,
        1.9679399492277282e-34,
        1.9581146491796684e-34,
        1.4262380070924105e-34,
        1.8885805436262424e-34,
        4.054708470063606e-36,
        -9.769054799832817e-36,
        2.7074991735019134e-36,
        -5.714052398026698e-37,
    ],
    [
        -1.1506797826779871e-35,
        -4.129454539687451e-35,
        2.8320853846442666e-35,
        -2.913813711596142e-34,
        2.5406328642852775e-36,
        4.190315804967472e-36,
        -1.5992299538526535e-36,
        -1.6395986913187979e-34,
        -6.5113706185794e-35,
        -3.476674470233661e-35,
        1.6851932770439558e-34,
        -4.547736914586672e-36,
        -3.6981547130682287e-38,
        6.391660169873586e-37,
    ],
    [
        -4.1448993465460883e-35,
        3.015287531963122e-35,
        -1.899055034664049e-34,
        1.293930334139659e-34,
        2.10038329948825e-36,
        -9.566141707117608e-35,
        -1.5691659194706807e-34,
        -3.4841317761982017e-34,
        -3.798765453551164e-34,
        -1.5052306631950458e-34,
        -8.764996877456696e-37,
        -8.965356552731716e-36,
        1.1834842924750887e-35,
        3.933086030986344e-37,
    ],
    [
        1.5492929192602668e-35,
        1.6698615104464553e-34,
        -1.2197962919353265e-34,
        -1.629894297046625e-34,
        -6.596504035491337e-35,
        -2.2787891202912524e-35,
        7.798323145525288e-36,
        -2.613643406173332e-34,
        -1.9073521379945507e-34,
        -8.335849559231096e-35,
        -2.4243283625684618e-34,
        -2.2100407133186765e-35,
        1.8727081189379609e-35,
        -3.5100839116800215e-36,
    ],
    [
        -8.384182516883163e-35,
        8.373574480585154e-35,
        -1.0206108950489658e-34,
        -5.668082035093773e-36,
        -2.711881945807003e-34,
        -2.902305991742287e-34,
        -2.1946701222835248e-34,
        1.41770816392099e-34,
        1.6978865025694163e-35,
        2.0648482743219967e-35,
        -1.0432524310246488e-34,
        -2.1558476389209912e-37,
        6.012439078840254e-35,
        -2.1177092091233066e-35,
    ],
];
#[inline(always)]
fn sinh_ou_gl<R: SinhOuFloat>(hi: Dd, lo: f64) -> R {
    // Dd must not double-round its existing two-limb quadrature constants.
    if R::PARTS == 1 {
        R::from(hi)
    } else {
        R::from(hi) + R::from(lo)
    }
}

// Double-double scales and local jets keep cancellation inside the kernel.
// No physical parameter is normalized in the caller's AD.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Default for Dd {
    #[inline(always)]
    fn default() -> Self {
        Self(0.0, 0.0)
    }
}

impl From<f64> for Dd {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self(x, 0.0)
    }
}
impl std::ops::Add for Dd {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let s = self.0 + rhs.0;
        let v = s - self.0;
        let e = (self.0 - (s - v)) + (rhs.0 - v) + self.1 + rhs.1;
        let h = s + e;
        Self(h, e - (h - s))
    }
}
impl std::ops::Neg for Dd {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl std::ops::Sub for Dd {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}
impl std::ops::Mul for Dd {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let p = self.0 * rhs.0;
        let e = self.0.mul_add(rhs.0, -p) + self.0 * rhs.1 + self.1 * rhs.0;
        let h = p + e;
        Self(h, e - (h - p) + self.1 * rhs.1)
    }
}
impl std::ops::Div for Dd {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q = Self::from(self.0 / rhs.0);
        let r = self - rhs * q;
        let q1 = Self::from(r.0 / rhs.0);
        let r = r - rhs * q1;
        q + q1 + Self::from((r.0 + r.1) / rhs.0)
    }
}

// Symmetric local Hessian in bounded coordinates, without rounding its low limbs.
#[derive(Clone, Copy, Default)]
struct SinhOuLocalJet<R = Dd> {
    val: R,
    d1: [R; 3],
    d2: [R; 6],
}
impl<R: SinhOuFloat> From<f64> for SinhOuLocalJet<R> {
    #[inline(always)]
    fn from(val: f64) -> Self {
        Self {
            val: R::from(val),
            ..Self::default()
        }
    }
}
impl<R: SinhOuFloat> std::ops::Mul for SinhOuLocalJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        Self {
            val: self.val * r.val,
            d1: [
                self.d1[0] * r.val + self.val * r.d1[0],
                self.d1[1] * r.val + self.val * r.d1[1],
                self.d1[2] * r.val + self.val * r.d1[2],
            ],
            d2: [
                self.d2[0] * r.val
                    + self.d1[0] * r.d1[0]
                    + self.d1[0] * r.d1[0]
                    + self.val * r.d2[0],
                self.d2[1] * r.val
                    + self.d1[0] * r.d1[1]
                    + self.d1[1] * r.d1[0]
                    + self.val * r.d2[1],
                self.d2[2] * r.val
                    + self.d1[0] * r.d1[2]
                    + self.d1[2] * r.d1[0]
                    + self.val * r.d2[2],
                self.d2[3] * r.val
                    + self.d1[1] * r.d1[1]
                    + self.d1[1] * r.d1[1]
                    + self.val * r.d2[3],
                self.d2[4] * r.val
                    + self.d1[1] * r.d1[2]
                    + self.d1[2] * r.d1[1]
                    + self.val * r.d2[4],
                self.d2[5] * r.val
                    + self.d1[2] * r.d1[2]
                    + self.d1[2] * r.d1[2]
                    + self.val * r.d2[5],
            ],
        }
    }
}
impl<R: SinhOuFloat> SinhOuLocalJet<R> {
    #[inline(always)]
    fn relative(value: R, axis: usize) -> Self {
        let mut out = Self::from(1.0);
        out.d1[axis] = R::from(1.0) / value;
        out
    }
    #[inline(always)]
    fn lanes(self) -> [R; 10] {
        [
            self.val, self.d1[0], self.d1[1], self.d1[2], self.d2[0], self.d2[1], self.d2[2],
            self.d2[3], self.d2[4], self.d2[5],
        ]
    }
}

// Panel functions depend only on alpha and q = s_n^2 g_n^2, with q = 1.
#[derive(Clone, Copy, Default)]
struct SinhOuQuadJet<R = Dd> {
    v: R,
    da: R,
    dq: R,
    haa: R,
    haq: R,
    hqq: R,
}
impl<R: SinhOuFloat> std::ops::Add for SinhOuQuadJet<R> {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            da: self.da + r.da,
            dq: self.dq + r.dq,
            haa: self.haa + r.haa,
            haq: self.haq + r.haq,
            hqq: self.hqq + r.hqq,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Neg for SinhOuQuadJet<R> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            da: -self.da,
            dq: -self.dq,
            haa: -self.haa,
            haq: -self.haq,
            hqq: -self.hqq,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Mul for SinhOuQuadJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            da: self.da * r.v + self.v * r.da,
            dq: self.dq * r.v + self.v * r.dq,
            haa: self.haa * r.v + (self.da * r.da).mul_f64(2.0) + self.v * r.haa,
            haq: self.haq * r.v + self.da * r.dq + self.dq * r.da + self.v * r.haq,
            hqq: self.hqq * r.v + (self.dq * r.dq).mul_f64(2.0) + self.v * r.hqq,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Mul<R> for SinhOuQuadJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: R) -> Self {
        self.mul_wide(r)
    }
}
impl<R: SinhOuFloat> std::ops::Add<f64> for SinhOuQuadJet<R> {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            ..self
        }
    }
}
impl<R: SinhOuFloat> SinhOuQuadJet<R> {
    #[inline(always)]
    fn from_alpha_times_q(r: SinhOuAlphaJet<R>) -> Self {
        Self {
            v: r.v,
            da: r.d,
            dq: r.v,
            haa: r.h,
            haq: r.d,
            hqq: R::default(),
        }
    }
    #[inline(always)]
    fn mul_alpha(self, f: SinhOuAlphaJet<R>) -> Self {
        Self {
            v: self.v * f.v,
            da: self.da * f.v + self.v * f.d,
            dq: self.dq * f.v,
            haa: self.haa * f.v + (self.da * f.d).mul_f64(2.0) + self.v * f.h,
            haq: self.haq * f.v + self.dq * f.d,
            hqq: self.hqq * f.v,
        }
    }
    #[inline(always)]
    fn mul_wide(self, r: R) -> Self {
        Self {
            v: self.v * r,
            da: self.da * r,
            dq: self.dq * r,
            haa: self.haa * r,
            haq: self.haq * r,
            hqq: self.hqq * r,
        }
    }
    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        Self {
            v: self.v.mul_f64(r),
            da: self.da.mul_f64(r),
            dq: self.dq.mul_f64(r),
            haa: self.haa.mul_f64(r),
            haq: self.haq.mul_f64(r),
            hqq: self.hqq.mul_f64(r),
        }
    }
    #[inline(always)]
    fn add_mul(&mut self, x: &Self, r: R) {
        self.v = self.v.add_product(x.v, r);
        self.da = self.da.add_product(x.da, r);
        self.dq = self.dq.add_product(x.dq, r);
        self.haa = self.haa.add_product(x.haa, r);
        self.haq = self.haq.add_product(x.haq, r);
        self.hqq = self.hqq.add_product(x.hqq, r);
    }
    #[inline(always)]
    fn map(self, f: SinhOuAlphaJet<R>) -> Self {
        Self {
            v: f.v,
            da: f.d * self.da,
            dq: f.d * self.dq,
            haa: f.d * self.haa + f.h * self.da * self.da,
            haq: f.d * self.haq + f.h * self.da * self.dq,
            hqq: f.d * self.hqq + f.h * self.dq * self.dq,
        }
    }
    #[inline(always)]
    fn exp(self) -> Self {
        self.shifted_exp(R::default())
    }
    #[inline(always)]
    fn shifted_exp(self, shift: R) -> Self {
        let e = (self.v - shift).exp();
        self.map(SinhOuAlphaJet { v: e, d: e, h: e })
    }
    #[inline(always)]
    fn lift_s2g2(self, s_m: R, g_m: R) -> SinhOuLocalJet<R> {
        // f_ij = f_q q_ij + f_qq q_i q_j; s_n^2 is applied after lifting.
        let inv_s = R::from(1.0) / s_m;
        let inv_g = R::from(1.0) / g_m;
        let qs = inv_s.mul_f64(2.0);
        let qg = inv_g.mul_f64(2.0);
        let qss = inv_s * qs;
        let qsg = qs * qg;
        let qgg = inv_g * qg;
        SinhOuLocalJet {
            val: self.v,
            d1: [self.da, self.dq * qs, self.dq * qg],
            d2: [
                self.haa,
                self.haq * qs,
                self.haq * qg,
                self.dq * qss + self.hqq * (qs * qs),
                self.dq * qsg + self.hqq * (qs * qg),
                self.dq * qgg + self.hqq * (qg * qg),
            ],
        }
    }
}

// Derivatives in the selected bounded alpha coordinate, not physical alpha.
#[derive(Clone, Copy, Default)]
struct SinhOuAlphaJet<R = Dd> {
    v: R,
    d: R,
    h: R,
}
impl<R: SinhOuFloat> From<f64> for SinhOuAlphaJet<R> {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self {
            v: R::from(x),
            d: R::default(),
            h: R::default(),
        }
    }
}
impl<R: SinhOuFloat> std::ops::Add for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            d: self.d + r.d,
            h: self.h + r.h,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Neg for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
            h: -self.h,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Sub for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        self + -r
    }
}
impl<R: SinhOuFloat> std::ops::Mul for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            d: self.d * r.v + self.v * r.d,
            h: self.h * r.v + (self.d * r.d).mul_f64(2.0) + self.v * r.h,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Mul<R> for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: R) -> Self {
        Self {
            v: self.v * r,
            d: self.d * r,
            h: self.h * r,
        }
    }
}
impl<R: SinhOuFloat> SinhOuAlphaJet<R> {
    #[inline(always)]
    fn inv(self) -> Self {
        let v = R::from(1.0) / self.v;
        let d = -self.d * v * v;
        Self {
            v,
            d,
            h: ((self.d * self.d * v).mul_f64(2.0) - self.h) * v * v,
        }
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let v = self.v.exp();
        Self {
            v,
            d: v * self.d,
            h: v * (self.h + self.d * self.d),
        }
    }
    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        Self {
            v: self.v.mul_f64(r),
            d: self.d.mul_f64(r),
            h: self.h.mul_f64(r),
        }
    }
}
macro_rules! sinh_ou_scalar_ops {
    ($t:ty) => {
        impl std::ops::Add<f64> for $t {
            type Output = Self;
            #[inline(always)]
            fn add(self, r: f64) -> Self {
                self + Self::from(r)
            }
        }
        impl std::ops::Sub<f64> for $t {
            type Output = Self;
            #[inline(always)]
            fn sub(self, r: f64) -> Self {
                self - Self::from(r)
            }
        }
        impl std::ops::Mul<f64> for $t {
            type Output = Self;
            #[inline(always)]
            fn mul(self, r: f64) -> Self {
                self.mul_f64(r)
            }
        }
    };
}
impl std::ops::Div<f64> for Dd {
    type Output = Self;
    #[inline(always)]
    fn div(self, r: f64) -> Self {
        let q = self.0 / r;
        Self::from(q) + Self::from(((-q).mul_add(r, self.0) + self.1) / r)
    }
}
impl<R: SinhOuFloat> std::ops::Div<f64> for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn div(self, r: f64) -> Self {
        Self {
            v: self.v / r,
            d: self.d / r,
            h: self.h / r,
        }
    }
}
impl<R: SinhOuFloat> std::ops::Add<f64> for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            ..self
        }
    }
}
impl<R: SinhOuFloat> std::ops::Sub<f64> for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: f64) -> Self {
        self + -r
    }
}
impl<R: SinhOuFloat> std::ops::Mul<f64> for SinhOuAlphaJet<R> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: f64) -> Self {
        self.mul_f64(r)
    }
}
sinh_ou_scalar_ops!(Dd);
sinh_ou_scalar_ops!(Td);

impl Dd {
    #[inline(always)]
    fn add_product(self, x: Self, r: Self) -> Self {
        let p = x.0 * r.0;
        let lo = x.0.mul_add(r.0, -p) + x.0 * r.1 + x.1 * r.0;
        let s = self.0 + p;
        let v = s - self.0;
        let e = (self.0 - (s - v)) + (p - v) + self.1 + lo + x.1 * r.1;
        let h = s + e;
        Self(h, e - (h - s))
    }

    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        let p = self.0 * r;
        let e = self.0.mul_add(r, -p) + self.1 * r;
        let h = p + e;
        Self(h, e - (h - p))
    }
    #[inline(always)]
    fn scale(self, exponent: i64) -> Self {
        Self(
            sinh_ou_ldexp(self.0, exponent),
            sinh_ou_ldexp(self.1, exponent),
        )
    }
    #[inline(always)]
    fn exp_split(self) -> (Self, i64) {
        if self.0 == 0.0 && self.1 == 0.0 {
            return (Self::from(1.0), 0);
        }
        const LN2_HI: f64 = std::f64::consts::LN_2;
        const LN2_MID: f64 = 2.319_046_813_846_299_6e-17;
        const LN2_LO: f64 = 5.707_708_438_416_212e-34;
        let k = (self.0 * std::f64::consts::LOG2_E).round() as i64;
        // Subtract each product separately: a two-limb ln(2) loses low bits
        // when its error is magnified by the range-reduction integer.
        let kd = Self::from(k as f64);
        let r = ((self - kd * LN2_HI) - kd * LN2_MID) - kd * LN2_LO;
        // |r| <= ln(2)/2; the degree-24 Taylor tail is below 3e-37.
        const COEFFICIENTS: [Dd; 25] = [
            Dd(1.0, 0.0),
            Dd(1.0, 0.0),
            Dd(0.5, 0.0),
            Dd(0.16666666666666666, 9.25185853854297e-18),
            Dd(0.041666666666666664, 2.3129646346357427e-18),
            Dd(0.008333333333333333, 1.1564823173178714e-19),
            Dd(0.001388888888888889, -5.300543954373577e-20),
            Dd(0.0001984126984126984, 1.7209558293420705e-22),
            Dd(2.48015873015873e-05, 2.1511947866775882e-23),
            Dd(2.7557319223985893e-06, -1.858393274046472e-22),
            Dd(2.755731922398589e-07, 2.3767714622250297e-23),
            Dd(2.505210838544172e-08, -1.448814070935912e-24),
            Dd(2.08767569878681e-09, -1.20734505911326e-25),
            Dd(1.6059043836821613e-10, 1.2585294588752098e-26),
            Dd(1.1470745597729725e-11, 2.0655512752830745e-28),
            Dd(7.647163731819816e-13, 7.03872877733453e-30),
            Dd(4.779477332387385e-14, 4.399205485834081e-31),
            Dd(2.8114572543455206e-15, 1.6508842730861433e-31),
            Dd(1.5619206968586225e-16, 1.1910679660273754e-32),
            Dd(8.22063524662433e-18, 2.2141894119604265e-34),
            Dd(4.110317623312165e-19, 1.4412973378659527e-36),
            Dd(1.9572941063391263e-20, -1.3643503830087908e-36),
            Dd(8.896791392450574e-22, -7.911402614872376e-38),
            Dd(3.868170170630684e-23, -8.843177655482344e-40),
            Dd(1.6117375710961184e-24, -3.6846573564509766e-41),
        ];
        let mut sum = COEFFICIENTS[24];
        for coefficient in COEFFICIENTS[..24].iter().rev() {
            sum = sum * r + *coefficient;
        }
        (sum, k)
    }
}

// Exact binary decomposition, including subnormals.
#[inline(always)]
fn sinh_ou_frexp(value: f64) -> (f64, i64) {
    if value == 0.0 || !value.is_finite() {
        return (value, 0);
    }
    let (value, offset) = if value.abs() < f64::MIN_POSITIVE {
        (value * 18_014_398_509_481_984.0, -54)
    } else {
        (value, 0)
    };
    let bits = value.to_bits();
    (
        f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000),
        ((bits >> 52) & 0x7ff) as i64 - 1022 + offset,
    )
}
#[inline(always)]
fn sinh_ou_ldexp(mut value: f64, mut exponent: i64) -> f64 {
    if value == 0.0 || exponent == 0 {
        return value;
    }
    // A normal result is exact in one multiplication. Retain the original
    // 256-bit steps when underflow could introduce intermediate rounding.
    if matches!(exponent, -1022..=1023) {
        let scaled = value * f64::from_bits(((exponent + 1023) as u64) << 52);
        let bits = scaled.to_bits() & 0x7ff0_0000_0000_0000;
        if matches!(bits, 0x0010_0000_0000_0000..=0x7fe0_0000_0000_0000) {
            return scaled;
        }
    }
    exponent = exponent.clamp(-4096, 4096);
    while exponent > 256 {
        value *= f64::from_bits(1279_u64 << 52);
        exponent -= 256;
    }
    while exponent < -256 {
        value *= f64::from_bits(767_u64 << 52);
        exponent += 256;
    }
    value * f64::from_bits(((exponent + 1023) as u64) << 52)
}

#[derive(Clone, Copy, Default)]
struct SinhOuScale<R = Dd> {
    m: R,
    e: i64,
}
impl<R: SinhOuFloat> SinhOuScale<R> {
    #[inline(always)]
    fn new(m: R, e: i64) -> Self {
        let (m, shift) = m.normalized();
        Self {
            m,
            e: e.saturating_add(shift),
        }
    }
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self::new(R::from(x), 0)
    }
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        Self::new(self.m * r.m, self.e.saturating_add(r.e))
    }
    #[inline(always)]
    fn div(self, r: Self) -> Self {
        Self::new(self.m / r.m, self.e.saturating_sub(r.e))
    }
    #[inline(always)]
    fn times(self, r: R) -> Self {
        Self::new(self.m * r, self.e)
    }
    #[inline(always)]
    fn shift(self, e: i64) -> Self {
        Self {
            e: self.e.saturating_add(e),
            ..self
        }
    }
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        if self.m.leading() == 0.0 {
            return r;
        }
        if r.m.leading() == 0.0 {
            return self;
        }
        let e = self.e.max(r.e);
        Self::new(
            self.m.scale(self.e.saturating_sub(e).max(-1075))
                + r.m.scale(r.e.saturating_sub(e).max(-1075)),
            e,
        )
    }
    #[inline(always)]
    fn wide(self) -> R {
        self.m.scale(self.e.clamp(-16384, 16384))
    }
    #[inline(always)]
    fn coeff(self) -> ScaledJetCoeff {
        let m = self.m.part(0);
        ScaledJetCoeff::from_dd_exp2(m.0, m.1, self.e)
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.coeff().to_f64()
    }
    #[inline(always)]
    fn exponential(self, power: R) -> Self {
        let (m, e) = power.exp_split();
        self.times(m).shift(e)
    }
}

// The quadrature uses the same bounded-coordinate algebra at either precision.
trait SinhOuFloat:
    Copy
    + Default
    + From<f64>
    + From<Dd>
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Add<f64, Output = Self>
    + std::ops::Sub<f64, Output = Self>
    + std::ops::Mul<f64, Output = Self>
    + std::ops::Div<f64, Output = Self>
{
    const PARTS: usize;
    fn leading(self) -> f64;
    #[inline(always)]
    fn normalized(self) -> (Self, i64) {
        let (_, e) = sinh_ou_frexp(self.leading());
        (self.scale(-e), e)
    }
    fn part(self, index: usize) -> Dd;
    fn mul_f64(self, r: f64) -> Self;
    fn scale(self, exponent: i64) -> Self;
    fn exp_split(self) -> (Self, i64);
    #[inline(always)]
    fn exp(self) -> Self {
        if self.leading() < -745.0 {
            return Self::default();
        }
        let (m, e) = self.exp_split();
        m.scale(e)
    }
    #[inline(always)]
    fn add_product(self, x: Self, r: Self) -> Self {
        self + x * r
    }
}
impl SinhOuFloat for Dd {
    const PARTS: usize = 1;
    #[inline(always)]
    fn normalized(self) -> (Self, i64) {
        let (hi, e) = sinh_ou_frexp(self.0);
        (Self(hi, sinh_ou_ldexp(self.1, -e)), e)
    }
    #[inline(always)]
    fn leading(self) -> f64 {
        self.0
    }
    #[inline(always)]
    fn part(self, _: usize) -> Dd {
        self
    }
    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        self.mul_f64(r)
    }
    #[inline(always)]
    fn scale(self, e: i64) -> Self {
        self.scale(e)
    }
    #[inline(always)]
    fn exp_split(self) -> (Self, i64) {
        self.exp_split()
    }
    #[inline(always)]
    fn add_product(self, x: Self, r: Self) -> Self {
        self.add_product(x, r)
    }
}
impl SinhOuFloat for Td {
    const PARTS: usize = 2;
    #[inline(always)]
    fn leading(self) -> f64 {
        self.0
    }
    #[inline(always)]
    fn part(self, index: usize) -> Dd {
        if index == 0 {
            Dd(self.0, self.1)
        } else {
            Dd(self.2, 0.0)
        }
    }
    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        self.mul_f64(r)
    }
    #[inline(always)]
    fn scale(self, e: i64) -> Self {
        self.scale(e)
    }
    #[inline(always)]
    fn exp_split(self) -> (Self, i64) {
        self.exp_split()
    }
}
impl std::ops::Div for Td {
    type Output = Self;
    #[inline(always)]
    fn div(self, r: Self) -> Self {
        std::ops::Mul::mul(self, r.inv())
    }
}
impl std::ops::Div<f64> for Td {
    type Output = Self;
    #[inline(always)]
    fn div(self, r: f64) -> Self {
        self.div_f64(r)
    }
}

// Three non-overlapping limbs for cancellation-prone analytic coefficients.
// All arithmetic is on bounded mantissas; SinhOuTdScale carries the exponent.
#[derive(Clone, Copy, Default)]
struct Td(f64, f64, f64);

impl From<f64> for Td {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self(x, 0.0, 0.0)
    }
}
impl From<Dd> for Td {
    #[inline(always)]
    fn from(x: Dd) -> Self {
        Self::renorm(x.0, x.1, 0.0)
    }
}
impl Td {
    #[inline(always)]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    }
    #[inline(always)]
    fn renorm(a: f64, b: f64, c: f64) -> Self {
        let (b, c) = Self::two_sum(b, c);
        let (a, b) = Self::two_sum(a, b);
        let (b, c) = Self::two_sum(b, c);
        let (a, b) = Self::two_sum(a, b);
        let (b, c) = Self::two_sum(b, c);
        Self(a, b, c)
    }
    #[inline(always)]
    fn mul_f64(self, r: f64) -> Self {
        let p = self.0 * r;
        let q = self.1 * r;
        let (q, t) = Self::two_sum(self.0.mul_add(r, -p), q);
        let t = t + self.1.mul_add(r, -(self.1 * r)) + self.2 * r;
        Self::renorm(p, q, t)
    }
    #[inline(always)]
    fn div_f64(self, r: f64) -> Self {
        let mut remainder = self;
        let mut q = Self::default();
        for _ in 0..4 {
            let next = remainder.0 / r;
            q = q + Self::from(next);
            remainder = remainder - Self::from(next).mul_f64(r);
        }
        q
    }
    #[inline(always)]
    fn inv(self) -> Self {
        let mut q = Self::from(1.0 / self.0);
        for _ in 0..2 {
            q = q + q * (Self::from(1.0) - self * q);
        }
        q
    }
    #[inline(always)]
    fn scale(self, e: i64) -> Self {
        Self(
            sinh_ou_ldexp(self.0, e),
            sinh_ou_ldexp(self.1, e),
            sinh_ou_ldexp(self.2, e),
        )
    }
    // Exponent-separated exp: no transient underflows before AD composition.
    fn exp_split(self) -> (Self, i64) {
        const LN2_TD: Td = Td(
            std::f64::consts::LN_2,
            2.3190468138462996e-17,
            5.707708438416212e-34,
        );
        const COEFFICIENTS: [Td; 33] = [
            Td(1.0, 0.0, 0.0),
            Td(1.0, 0.0, 0.0),
            Td(0.5, 0.0, 0.0),
            Td(
                0.16666666666666666,
                9.25185853854297e-18,
                5.135813185032629e-34,
            ),
            Td(
                0.041666666666666664,
                2.3129646346357427e-18,
                1.2839532962581572e-34,
            ),
            Td(
                0.008333333333333333,
                1.1564823173178714e-19,
                1.6049416203226965e-36,
            ),
            Td(
                0.001388888888888889,
                -5.300543954373577e-20,
                -1.7386867553495878e-36,
            ),
            Td(
                0.0001984126984126984,
                1.7209558293420705e-22,
                1.4926912391394127e-40,
            ),
            Td(
                2.48015873015873e-05,
                2.1511947866775882e-23,
                1.865864048924266e-41,
            ),
            Td(
                2.7557319223985893e-06,
                -1.858393274046472e-22,
                8.491754604881993e-39,
            ),
            Td(
                2.755731922398589e-07,
                2.3767714622250297e-23,
                -3.263188903340883e-40,
            ),
            Td(
                2.505210838544172e-08,
                -1.448814070935912e-24,
                2.0426735146714455e-41,
            ),
            Td(
                2.08767569878681e-09,
                -1.20734505911326e-25,
                1.702227928892871e-42,
            ),
            Td(
                1.6059043836821613e-10,
                1.2585294588752098e-26,
                -5.31334602762985e-43,
            ),
            Td(
                1.1470745597729725e-11,
                2.0655512752830745e-28,
                6.889079232466646e-45,
            ),
            Td(
                7.647163731819816e-13,
                7.03872877733453e-30,
                -7.827539277162583e-48,
            ),
            Td(
                4.779477332387385e-14,
                4.399205485834081e-31,
                -4.892212048226615e-49,
            ),
            Td(
                2.8114572543455206e-15,
                1.6508842730861433e-31,
                -2.877771793074479e-50,
            ),
            Td(
                1.5619206968586225e-16,
                1.1910679660273754e-32,
                -4.577506059629983e-49,
            ),
            Td(
                8.22063524662433e-18,
                2.2141894119604265e-34,
                -1.508914023774199e-50,
            ),
            Td(
                4.110317623312165e-19,
                1.4412973378659527e-36,
                -5.285627548789812e-53,
            ),
            Td(
                1.9572941063391263e-20,
                -1.3643503830087908e-36,
                1.3392348251125064e-53,
            ),
            Td(
                8.896791392450574e-22,
                -7.911402614872376e-38,
                -3.1877976790570933e-54,
            ),
            Td(
                3.868170170630684e-23,
                -8.843177655482344e-40,
                3.8718157106173247e-56,
            ),
            Td(
                1.6117375710961184e-24,
                -3.6846573564509766e-41,
                1.613256546090552e-57,
            ),
            Td(
                6.446950284384474e-26,
                -1.9330404233703465e-42,
                -1.5213023807039144e-58,
            ),
            Td(
                2.4795962632247976e-27,
                -1.2953730964765229e-43,
                6.403390159849962e-60,
            ),
            Td(
                9.183689863795546e-29,
                1.4303150396787322e-45,
                -8.551226774650505e-62,
            ),
            Td(
                3.279889237069838e-30,
                1.5117542744029879e-46,
                8.058517719519716e-63,
            ),
            Td(
                1.1309962886447716e-31,
                1.0498015412959506e-47,
                -4.346150929397795e-64,
            ),
            Td(
                3.7699876288159054e-33,
                2.5870347832750324e-49,
                3.23789002742564e-66,
            ),
            Td(
                1.216125041553518e-34,
                5.586290567888806e-51,
                6.615948578082792e-68,
            ),
            Td(
                3.8003907548547434e-36,
                1.7457158024652518e-52,
                2.0674839306508725e-69,
            ),
        ];
        let k = (self.0 * std::f64::consts::LOG2_E).round() as i64;
        // Subtract exact two-factor products before rounding the reduced value.
        let r = ((self - Td::from(LN2_TD.0).mul_f64(k as f64))
            - Td::from(LN2_TD.1).mul_f64(k as f64))
            - Td::from(LN2_TD.2).mul_f64(k as f64);
        // |r| <= ln(2)/2; the degree-32 tail is below 8e-53.
        let mut p = COEFFICIENTS[32];
        for &c in COEFFICIENTS[..32].iter().rev() {
            p = p * r + c;
        }
        (p, k)
    }
}
impl std::ops::Add for Td {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        let (s0, t0) = Self::two_sum(self.0, r.0);
        let (s1, t1) = Self::two_sum(self.1, r.1);
        let (s2, t2) = Self::two_sum(self.2, r.2);
        let (s1, t0) = Self::two_sum(s1, t0);
        let (s2, t1) = Self::two_sum(s2, t1);
        let (s2, t0) = Self::two_sum(s2, t0);
        Self::renorm(s0, s1, s2 + (t0 + t1 + t2))
    }
}
impl std::ops::Neg for Td {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0, -self.1, -self.2)
    }
}
impl std::ops::Sub for Td {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        self + -r
    }
}
impl std::ops::Mul for Td {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        let p = self.0 * r.0;
        let q = self.0 * r.1;
        let t = self.1 * r.0;
        let (q, e) = Self::two_sum(q, t);
        let (q, f) = Self::two_sum(q, self.0.mul_add(r.0, -p));
        let low = self.0.mul_add(r.1, -(self.0 * r.1))
            + self.1.mul_add(r.0, -t)
            + e
            + f
            + self.0 * r.2
            + self.1 * r.1
            + self.2 * r.0;
        Self::renorm(p, q, low)
    }
}

type Td1 = SinhOuAlphaJet<Td>;
type SinhOuTdScale = SinhOuScale<Td>;

impl SinhOuTdScale {
    #[inline(always)]
    fn inv(self) -> Self {
        Self::new(self.m.inv(), -self.e)
    }
}
impl SinhOuTdScale {
    #[inline(always)]
    fn from_dd(x: SinhOuScale) -> Self {
        Self {
            m: Td::from(x.m),
            e: x.e,
        }
    }
}

// Error-free scaled products for the low-order Taylor coefficients. Keeping
// the dyadic numerator exact also preserves two-limb interval differences.
struct SinhOuExpansion {
    limbs: [SinhOuScale; 128],
    len: usize,
}
impl SinhOuExpansion {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            limbs: [SinhOuScale::default(); 128],
            len: 0,
        }
    }
    fn add(&mut self, mut q: SinhOuScale) {
        // Even a zero addend can compress the existing expansion.
        let mut len = 0;
        // A disjoint low prefix is already in place; leave it untouched.
        if q.m.0 != 0.0 {
            while len < self.len && q.e - self.limbs[len].e > 54 {
                len += 1;
            }
        }
        let mut i = len;
        while i < self.len {
            let r = self.limbs[i];
            let (hi, lo) = if q.e >= r.e { (q, r) } else { (r, q) };
            // Each expansion limb is a single binary64. Beyond 54 bits the
            // smaller limb cannot round the larger, even below a binade edge.
            let gap = hi.e - lo.e;
            let (sum, error) = if gap > 900 || (gap > 54 && hi.m.0 != 0.0 && lo.m.0 != 0.0) {
                (hi, lo)
            } else {
                let d = hi.m + lo.m.scale(lo.e - hi.e);
                (
                    SinhOuScale::new(Dd::from(d.0), hi.e),
                    SinhOuScale::new(Dd::from(d.1), hi.e),
                )
            };
            if error.m.0 != 0.0 {
                self.limbs[len] = error;
                len += 1;
            }
            q = sum;
            i += 1;
        }
        if q.m.0 != 0.0 {
            self.limbs[len] = q;
            len += 1;
        }
        self.len = len;
    }
    #[inline(always)]
    fn copy_from(&mut self, r: &Self) {
        self.limbs[..r.len].copy_from_slice(&r.limbs[..r.len]);
        self.len = r.len;
    }
    fn product(&mut self, r: SinhOuScale, scratch: &mut Self) {
        if r.m.1 == 0.0 && r.m.0.abs() == 0.5 {
            for a in &mut self.limbs[..self.len] {
                a.e += r.e - 1;
                a.m.0 *= r.m.0.signum();
            }
            return;
        }
        scratch.len = 0;
        let factors = [
            SinhOuScale::new(Dd::from(r.m.0), r.e),
            SinhOuScale::new(Dd::from(r.m.1), r.e),
        ];
        for &a in &self.limbs[..self.len] {
            for r in factors {
                if r.m.0 == 0.0 {
                    continue;
                }
                let hi = a.m.0 * r.m.0;
                let lo = a.m.0.mul_add(r.m.0, -hi);
                scratch.add(SinhOuScale::new(Dd::from(lo), a.e + r.e));
                scratch.add(SinhOuScale::new(Dd::from(hi), a.e + r.e));
            }
        }
        self.copy_from(scratch);
    }
    fn pop_coeff(&mut self, denominator: u64) -> Option<RationalJetCoeff> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let hi = self.limbs[self.len];
        let mut lo = 0.0;
        if self.len != 0 && hi.e - self.limbs[self.len - 1].e < 850 {
            self.len -= 1;
            let next = self.limbs[self.len];
            lo = sinh_ou_ldexp(next.m.0, next.e - hi.e);
        }
        Some(RationalJetCoeff::new(
            ScaledJetCoeff::from_dd_exp2(hi.m.0, lo, hi.e),
            denominator,
        ))
    }
}

// Keep separate dyadic scales and exact integer denominators until composition
// with the caller's seeds, rounding only after the rational contraction.
struct SinhOuJet {
    terms: Vec<RationalJet2Term<3>>,
    primal_terms: Vec<RationalJetCoeff>,
    coords: [i64; 3],
}
impl SinhOuJet {
    fn push(&mut self, primal: SinhOuScale, term: RationalJet2Term<3>) {
        self.primal_terms
            .push(RationalJetCoeff::from(primal.coeff()));
        self.terms.push(term);
    }
    fn add<R: SinhOuFloat>(&mut self, values: [R; 10], scale: SinhOuScale<R>) {
        let values = values.map(|v| SinhOuScale::new(v * scale.m, scale.e));
        // Keep every limb's dyadic exponent through the backend contraction.
        for part in 0..R::PARTS {
            let coefficient = |lane: usize, shift: i64| {
                let c = values[lane].shift(shift);
                let m = c.m.part(part);
                RationalJetCoeff::from(ScaledJetCoeff::from_dd_exp2(m.0, m.1, c.e))
            };
            let mut term = RationalJet2Term::zero();
            for (i, grad) in term.grad.iter_mut().enumerate() {
                *grad = coefficient(1 + i, -self.coords[i]);
            }
            for (k, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                .into_iter()
                .enumerate()
            {
                let c = coefficient(4 + k, -self.coords[i] - self.coords[j]);
                term.hess[i][j] = c;
                term.hess[j][i] = c;
            }
            self.primal_terms.push(coefficient(0, 0));
            self.terms.push(term);
        }
    }
    fn monomial(&mut self, f: Td1, s: Dd, g: Dd, powers: [usize; 2], scale: SinhOuTdScale) {
        let power = |x: Dd, n: usize| {
            let x = Td::from(x);
            let mut p = [Td::default(); 3];
            let mut v = Td::from(1.0);
            for k in 0..=n {
                if n - k <= 2 {
                    p[n - k] = v;
                }
                v = v * x;
            }
            p[1] = p[1].mul_f64(n as f64);
            p[2] = p[2].mul_f64((n * n.saturating_sub(1)) as f64);
            p
        };
        let sp = power(s, powers[0]);
        let gp = power(g, powers[1]);
        let b00 = sp[0] * gp[0];
        let b10 = sp[1] * gp[0];
        let b01 = sp[0] * gp[1];
        self.add(
            [
                f.v * b00,
                f.d * b00,
                f.v * b10,
                f.v * b01,
                f.h * b00,
                f.d * b10,
                f.d * b01,
                f.v * (sp[2] * gp[0]),
                f.v * (sp[1] * gp[1]),
                f.v * (sp[0] * gp[2]),
            ],
            scale,
        );
    }
    fn rational_monomial(
        &mut self,
        factors: [SinhOuScale; 4],
        powers: [usize; 4],
        numerator: f64,
        denominator: u64,
    ) {
        let mut numerator_expansion = SinhOuExpansion::zero();
        numerator_expansion.add(SinhOuScale::from(numerator));
        self.polynomial_expansion(
            factors,
            powers,
            [powers[0] as i32, powers[1] as i32, powers[2] as i32],
            &mut numerator_expansion,
            denominator,
        );
    }
    fn polynomial_expansion<const N: usize>(
        &mut self,
        factors: [SinhOuScale; N],
        powers: [usize; N],
        degrees: [i32; 3],
        common: &mut SinhOuExpansion,
        denominator: u64,
    ) {
        let start = self.terms.len();
        // Every second-order lane shares all but at most two powers of each
        // parameter. Form that exact product once, not ten times per monomial.
        let common_powers: [usize; N] = std::array::from_fn(|k| {
            if k < 3 {
                powers[k].saturating_sub(2)
            } else {
                powers[k]
            }
        });
        let mut scratch = SinhOuExpansion::zero();
        let mut product = SinhOuExpansion::zero();
        for k in 0..N {
            for _ in 0..common_powers[k] {
                common.product(factors[k], &mut scratch);
            }
        }
        for (lane, derivatives) in [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2],
        ]
        .into_iter()
        .enumerate()
        {
            let mut coefficient = 1.0;
            for k in 0..3 {
                for d in 0..derivatives[k] {
                    coefficient *= f64::from(degrees[k] - d as i32);
                }
            }
            if coefficient == 0.0 {
                continue;
            }
            product.copy_from(common);
            product.product(SinhOuScale::from(coefficient), &mut scratch);
            for k in 0..N {
                let d = if k < 3 { derivatives[k] } else { 0 };
                for _ in 0..powers[k] - common_powers[k] - d {
                    product.product(factors[k], &mut scratch);
                }
            }
            let mut i = 0;
            while let Some(c) = product.pop_coeff(denominator) {
                if self.terms.len() <= start + i {
                    self.push(SinhOuScale::default(), RationalJet2Term::zero());
                }
                if lane == 0 {
                    self.primal_terms[start + i] = c;
                } else if lane < 4 {
                    self.terms[start + i].grad[lane - 1] = c;
                } else {
                    let (j, k) = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)][lane - 4];
                    self.terms[start + i].hess[j][k] = c;
                    self.terms[start + i].hess[k][j] = c;
                }
                i += 1;
            }
        }
    }
    fn lift<T: Real>(&self, parameters: [T; 3]) -> T {
        // A unit tangent reuses the AD backend's exact wide sum for the primal,
        // including both limbs and subnormal final rounding, without tape ops.
        let sum_terms: Vec<RationalJet2Term<1>> = self
            .primal_terms
            .iter()
            .map(|&c| RationalJet2Term {
                grad: [c],
                hess: [[RationalJetCoeff::ZERO]],
            })
            .collect();
        let v =
            Dual::<1>::lift_jet2_rational_terms(&[Dual::variable(0.0, 0)], 0.0, &sum_terms).d[0];
        if !v.is_finite() {
            return T::from_f64(v);
        }
        T::lift_jet2_rational_terms(&parameters, v, &self.terms)
    }
}

fn sinh_ou_series(order: usize, x: Td1, first: usize) -> Td1 {
    let mut p = Td1::default();
    for &c in SINH_OU_SERIES_TD[order][first..].iter().rev() {
        // Differentiate Horner with respect to -x, then apply the alpha jet.
        p.h = p.h * -x.v + p.d.mul_f64(2.0);
        p.d = p.d * -x.v + p.v;
        p.v = p.v * -x.v + c;
    }
    Td1 {
        v: p.v,
        d: -p.d * x.d,
        h: p.h * x.d * x.d - p.d * x.h,
    }
}

// Share the same reciprocal expansion across bulk and endpoint, so exact
// polynomial cancellations still expose arbitrarily small finite transients.
fn sinh_ou_stationary_monomial(
    jet: &mut SinhOuJet,
    factors: [SinhOuScale; 4],
    reciprocal: SinhOuTdScale,
    inverse_alpha: i32,
    powers: [usize; 2],
    bulk: bool,
    coefficient: (f64, u64),
) {
    let [ns, ng] = powers;
    let mut common = SinhOuExpansion::zero();
    for limb in [reciprocal.m.0, reciprocal.m.1, reciprocal.m.2] {
        common.add(SinhOuScale::new(Dd::from(limb), reciprocal.e));
    }
    common.product(
        SinhOuScale::from(coefficient.0),
        &mut SinhOuExpansion::zero(),
    );
    jet.polynomial_expansion(
        factors,
        [2 + usize::from(bulk), ns, ng, usize::from(bulk)],
        [-inverse_alpha, ns as i32, ng as i32],
        &mut common,
        coefficient.1,
    );
}

fn sinh_ou_leading(
    jet: &mut SinhOuJet,
    a: SinhOuScale,
    s: SinhOuScale,
    g: SinhOuScale,
    length: SinhOuScale,
) {
    for order in 0..=usize::from(s.m.0 != 0.0) {
        sinh_ou_smile_order(jet, a, s, g, length, order);
    }
}

// In smile order n, V_n = sigma^(2n+2) gamma^(2n) alpha^(-n-3)
// * [x/(2^n n!) + sum_m E[n][m] exp(-m*x)]. Integrating
// (1-W)*(2-U-W)^n e^(-u+w)/(4^n n!), U=e^-2u, W=e^-2w,
// gives these exact rational coefficients (m=0 is the endpoint).
const SINH_OU_EXPONENTIALS: [&[(f64, u64)]; 9] = [
    &[(-3.0, 2), (2.0, 1), (-1.0, 2)],
    &[(-5.0, 6), (7.0, 6), (-1.0, 4), (-1.0, 6), (1.0, 12)],
    &[
        (-323.0, 1440),
        (79.0, 240),
        (-1.0, 16),
        (-7.0, 72),
        (5.0, 96),
        (1.0, 80),
        (-7.0, 720),
    ],
    &[
        (-797.0, 20160),
        (407.0, 6720),
        (-1.0, 96),
        (-79.0, 2880),
        (1.0, 64),
        (7.0, 960),
        (-1.0, 160),
        (-1.0, 1344),
        (1.0, 1120),
    ],
    &[
        (-3571.0, 691200),
        (7963.0, 967680),
        (-1.0, 768),
        (-407.0, 80640),
        (7.0, 2304),
        (79.0, 38400),
        (-11.0, 5760),
        (-1.0, 2304),
        (61.0, 107520),
        (1.0, 27648),
        (-83.0, 1209600),
    ],
    &[
        (-171133.0, 319334400),
        (37649.0, 42577920),
        (-1.0, 7680),
        (-7963.0, 11612160),
        (1.0, 2304),
        (407.0, 1075200),
        (-13.0, 34560),
        (-79.0, 645120),
        (37.0, 215040),
        (7.0, 331776),
        (-103.0, 2419200),
        (-1.0, 675840),
        (73.0, 15966720),
    ],
    &[
        (-1070843.0, 23247544320),
        (115849.0, 1476034560),
        (-1.0, 92160),
        (-37649.0, 510935040),
        (1.0, 20480),
        (7963.0, 154828800),
        (-1.0, 18432),
        (-407.0, 18063360),
        (29.0, 860160),
        (79.0, 13271040),
        (-41.0, 3225600),
        (-7.0, 8110080),
        (353.0, 127733760),
        (1.0, 19169280),
        (-523.0, 1937295360),
    ],
    &[
        (-785581.0, 232475443200),
        (63023.0, 10627448832),
        (-1.0, 1290240),
        (-115849.0, 17712414720),
        (1.0, 221184),
        (37649.0, 6812467200),
        (-17.0, 2764800),
        (-7963.0, 2601123840),
        (5.0, 1032192),
        (407.0, 371589120),
        (-143.0, 58060800),
        (-79.0, 324403200),
        (23.0, 28385280),
        (7.0, 230031360),
        (-617.0, 3874590720),
        (-1.0, 619315200),
        (17.0, 1186099200),
    ],
    &[
        (-22370693.0, 103472706355200),
        (11270071.0, 28906660823040),
        (-1.0, 20643840),
        (-63023.0, 127529385984),
        (11.0, 30965760),
        (115849.0, 236165529600),
        (-19.0, 33177600),
        (-37649.0, 114449448960),
        (113.0, 206438400),
        (7963.0, 53508833280),
        (-163.0, 464486400),
        (-37.0, 825753600),
        (95.0, 613122048),
        (79.0, 9201254400),
        (-79.0, 1722040320),
        (-1.0, 1061683200),
        (8797.0, 1062744883200),
        (1.0, 22460497920),
        (-14051.0, 20324995891200),
    ],
];

// Coefficients of (-x)^k in g_n(x), rounded successively from exact
// sum_m E[n][m] (-m)^(n+3) m^k / (n+3+k)!. At |x|<=2 the
// omitted value and first two derivative tails are each below 1e-47.
#[rustfmt::skip]
const SINH_OU_SERIES_TD: [&[Td]; 9] = [
    &[
        Td(0.3333333333333333, 1.850371707708594e-17, 1.0271626370065257e-33),
        Td(0.25, 0.0, 0.0),
        Td(0.11666666666666667, -1.8503717077085942e-18, -2.5679065925163144e-35),
        Td(0.041666666666666664, 2.3129646346357427e-18, 1.2839532962581572e-34),
        Td(0.012301587301587301, 3.359305778875722e-19, -1.0241056053487682e-35),
        Td(0.003125, -1.7347234759768072e-19, 9.62964972193618e-36),
        Td(0.0006999559082892416, 1.7171314830546438e-20, -8.5235986846503e-37),
        Td(0.00014054232804232804, 2.3806555639231975e-21, 5.692129258584961e-38),
        Td(2.5603254769921436e-05, 3.986663712239769e-22, -2.2837572851261646e-38),
        Td(4.2713844797178134e-06, -3.727542522026332e-22, 3.758264830988788e-39),
        Td(6.574572546794769e-07, -1.5115542052452204e-23, -1.251189183621874e-39),
        Td(9.394540644540644e-08, 4.4931145846266625e-24, -2.4482397975279003e-40),
        Td(1.2527583625467223e-08, 5.226383609629742e-25, -6.436876434828803e-42),
        Td(1.5660435427300506e-09, 3.9872555828176445e-26, -1.8452498048652276e-42),
        Td(1.8424603970627936e-10, 1.6728516601103203e-27, 3.822624957442446e-44),
        Td(2.0472094573725967e-11, -2.4033902162966032e-29, -4.722932114599432e-46),
        Td(2.1549737648205952e-12, -1.9544923594119048e-28, -3.1826621387495823e-45),
        Td(2.1549819854558418e-13, -1.191898924442923e-29, -7.664979299664749e-47),
        Td(2.052367710260443e-14, -2.3106890971362243e-31, 2.0053581912483798e-47),
        Td(1.865790606867772e-15, 3.204039721525396e-32, -9.382611086560298e-49),
        Td(1.622427388301662e-16, 3.825799506209356e-33, -1.5296481705149383e-49),
        Td(1.3520231459322325e-17, 4.8625818708056065e-36, -5.250644453382319e-53),
        Td(1.0816186456847918e-18, -6.609519363904379e-35, 4.9760082317151946e-51),
        Td(8.320143924263804e-20, 2.692024606739369e-36, 9.321870644141594e-53),
        Td(6.163069757202541e-21, -2.284601684612336e-37, -9.63509727109401e-55),
        Td(4.402192749313886e-22, -3.159963341116225e-38, 5.0638690799836015e-55),
        Td(3.0359950221467433e-23, 4.207129657154918e-40, -2.9620907866876173e-56),
        Td(2.0239966889711374e-24, 1.3244788298174116e-40, -4.876233617488276e-57),
        Td(1.3058043178975e-25, 6.061497062749749e-43, 1.5573927985915285e-60),
        Td(8.161276994460157e-27, -5.11077828420747e-43, -1.7645036397411911e-59),
        Td(4.946228483794271e-28, 4.026093658016681e-45, -1.172916832437783e-61),
        Td(2.909546167615238e-29, -6.520993870033632e-46, -2.063279305901544e-62),
        Td(1.662597810259402e-30, 9.395493358388594e-47, -8.500383839242042e-63),
        Td(9.236654501978767e-32, 4.1380542277256167e-48, -6.98277772438317e-65),
        Td(4.9927862174311293e-33, 2.170465548957006e-49, -1.9091816024700633e-66),
        Td(2.6277822197388337e-34, 4.922544937969209e-51, 1.520557432108822e-67),
        Td(1.347580625516899e-35, 6.448273098958632e-52, -1.7462898825732664e-68),
        Td(6.737903127609008e-37, 2.4489658399636264e-53, -1.6710994099875677e-69),
        Td(3.2867820134737875e-38, 8.882575532790554e-56, 4.68496543011291e-72),
        Td(1.5651342921317984e-39, 8.362499753961597e-56, -1.1111543315246106e-72),
        Td(7.279694382011675e-41, 3.3309481687842096e-57, 2.44683076841607e-74),
        Td(3.3089519918242415e-42, -2.3042768242417335e-58, 5.992974556585253e-76),
        Td(1.47064532969983e-43, -7.035816202991766e-61, -2.803037539794593e-77),
        Td(6.394110129130059e-45, 4.4130299060856924e-61, -2.1400873442095203e-78),
        Td(2.720897927289464e-46, -4.3899458019158255e-63, -1.5801248622353779e-80),
        Td(1.1337074697039594e-47, 4.894943742540263e-64, -1.9187804202827427e-80),
        Td(4.627377427363133e-49, -3.2960770885023115e-65, 5.59848087686258e-82),
        Td(1.8509509709452596e-50, 1.0101649555867811e-66, -7.544381859227804e-84),
        Td(7.258631258608875e-52, -7.030996265469145e-68, 3.1737954029561822e-84),
        Td(2.7917812533111083e-53, -2.1607324702244544e-69, -4.7233613313936976e-86),
        Td(1.0535023597400412e-54, 3.5813686815514567e-72, -6.515480200737472e-89),
        Td(3.9018605916297833e-56, -5.945603803529896e-73, 3.92237311936075e-89),
        Td(1.418858396956285e-57, -1.1106851715520371e-73, 1.728475264555296e-90),
        Td(5.067351417701018e-59, 1.372908524903942e-75, -9.162167301274179e-92),
        Td(1.778018041298603e-60, -5.277749206923694e-77, 3.4185424618158694e-93),
        Td(6.1310966941331135e-62, -3.7345509873931574e-79, -2.014154900393229e-95),
        Td(2.0783378624180045e-63, 1.2069215835659873e-79, 3.746193691296694e-96),
        Td(6.927792874726682e-65, 3.7011774869775276e-81, 7.807641181340422e-98),
        Td(2.2714074999103874e-66, 9.07257620334232e-83, -2.2525777945067503e-99),
        Td(7.327120967452863e-68, -3.6518196641450254e-84, 1.8474246237567055e-101),
    ],
    &[
        Td(0.20833333333333334, -9.25185853854297e-18, -5.135813185032629e-34),
        Td(0.31666666666666665, 1.4802973661668754e-17, 2.0543252740130515e-34),
        Td(0.2847222222222222, 1.2335811384723961e-17, 6.847750913376838e-34),
        Td(0.19246031746031747, -1.013298792316611e-17, -5.624938250273831e-34),
        Td(0.10677083333333333, 4.625929269271485e-18, 2.5679065925163143e-34),
        Td(0.05081018518518519, -2.21016620642971e-18, 1.0842272279513328e-34),
        Td(0.021297674162257495, 8.78681802999187e-19, -6.677915821279199e-35),
        Td(0.008003898108064775, -2.091569751378161e-20, 3.162213618204351e-37),
        Td(0.0027317340902410347, 3.46740730060032e-21, -3.592189109419351e-37),
        Td(0.0008550859505720617, -3.08181513466648e-20, -1.7786524363169235e-36),
        Td(0.0002474052278739779, -2.6184603694322837e-20, -1.951173614894476e-37),
        Td(6.659059176420288e-05, -1.8559088975756624e-21, -8.432971720259182e-38),
        Td(1.6762731302920208e-05, 3.489362323329733e-22, 2.033477768440203e-38),
        Td(3.964434856605093e-06, -3.9486965905845575e-22, -1.9436518845072146e-38),
        Td(8.843575375699172e-07, 3.979221698022081e-23, 1.751872217743276e-39),
        Td(1.8671241877943285e-07, 7.077172692662941e-24, 5.583142990607344e-41),
        Td(3.742221256713671e-08, 9.405751564670404e-25, -5.94263547271429e-41),
        Td(7.139425188364961e-09, -1.6587323183550936e-25, 1.4356779154609928e-42),
        Td(1.299629299540834e-09, 1.3100349378541622e-27, -5.782858722582898e-44),
        Td(2.2622488012911004e-10, -4.724792332683441e-27, 1.8607508737761363e-43),
        Td(3.7729442464693023e-11, -7.700258315000606e-28, -4.4047029176540026e-44),
        Td(6.039746017127603e-12, 1.198171119455512e-28, 2.8522154558082912e-46),
        Td(9.295418921550629e-13, 3.1277166537556666e-29, -1.5823948285303407e-45),
        Td(1.3774881920950412e-13, -1.1914895828913138e-29, -8.212661922264977e-47),
        Td(1.9682571483510708e-14, 9.580087117967899e-31, -7.705063063352985e-47),
        Td(2.7152686873041628e-15, 2.175461717098986e-32, -8.12412725403801e-49),
        Td(3.620789485981578e-16, 2.1390004981423958e-32, 2.0170605606135894e-49),
        Td(4.672403755656262e-17, -3.482378198341484e-35, -2.2038047629273285e-51),
        Td(5.8408959320284255e-18, -9.240411280992477e-35, 3.881681319363106e-51),
        Td(7.080229526184047e-19, 3.722117116110087e-35, 1.417086528101549e-51),
        Td(8.329995620530224e-20, 1.4547481382054176e-36, 4.230034739594281e-53),
        Td(9.520263987349962e-21, -6.183799236452704e-37, -2.671827018407664e-54),
        Td(1.0578295257206493e-21, 8.491970741408688e-38, -4.349659002719742e-55),
        Td(1.1436176624004617e-22, 1.8380348765204237e-39, -6.992442038902381e-56),
        Td(1.2038224144688336e-23, -6.548980116261638e-40, -6.262616178047987e-57),
        Td(1.2347006933883606e-24, 1.904616199743601e-41, 1.0092112266186208e-57),
        Td(1.2347089715288438e-25, 5.1064126440860733e-42, -1.831072341887786e-58),
        Td(1.2046001757398673e-26, 3.0347194737516242e-43, -5.622266040534791e-60),
        Td(1.1472425891626787e-27, 4.3479952140966393e-44, -1.0857416684804798e-60),
        Td(1.0672054270487852e-28, 1.9609843014392844e-45, 6.2886392791464135e-62),
        Td(9.701888099479242e-30, -2.253576949382208e-46, 1.3244379018342226e-64),
        Td(8.62391425343935e-31, 3.5768025795883886e-47, -2.4293789002309398e-63),
        Td(7.499064820752914e-32, -3.227370917719544e-48, -1.184742101333968e-64),
        Td(6.382188537787704e-33, 4.16116753505117e-49, 1.5959391500511394e-65),
        Td(5.318494017915774e-34, -3.4065088891719833e-50, -1.25908602735597e-66),
        Td(4.341629955294102e-35, -2.235871005184985e-51, 1.1563890348686433e-67),
        Td(3.4733052755754406e-36, 7.942711335841973e-53, -1.450345264256952e-69),
        Td(2.7241617718278883e-37, 1.0641265592328488e-53, -6.872786319843026e-70),
        Td(2.095509500277161e-38, -6.743196955279552e-55, 3.303123195886178e-72),
        Td(1.5815168558836717e-39, -3.0833950585642616e-56, -3.747974195261706e-73),
        Td(1.1714941072661874e-40, 5.035555353578164e-57, -7.103145345498364e-74),
        Td(8.519957907090177e-42, -5.135592627350924e-58, -2.9352186048919834e-74),
        Td(6.085684628280172e-43, 1.6689260988160451e-59, 4.0485721772912715e-76),
        Td(4.2706560947211976e-44, 7.953683541086772e-62, 8.589873290887397e-78),
        Td(2.9452801766489325e-45, 2.826792449514387e-61, 1.4932525405857828e-78),
        Td(1.9968001763673963e-46, -2.5170646743067777e-63, 3.384696999256075e-80),
        Td(1.331200145880968e-47, 9.721284922106387e-64, 5.539840549559187e-81),
        Td(8.72918142365899e-49, 1.5131765698328523e-65, -1.0007868305551995e-81),
        Td(5.631730018099491e-50, -1.1131814633959691e-66, -1.250386256032562e-83),
        Td(3.575701630865591e-51, 1.173198737529014e-67, 5.249167218787686e-84),
        Td(2.2348135343248685e-52, -1.03676008094472e-68, -8.114624078104922e-85),
        Td(1.3752698742155531e-53, -7.778492892531539e-70, -1.027720226363151e-87),
        Td(8.33496896617931e-55, 8.763601154486542e-72, -8.555808143990832e-89),
        Td(4.976100889453139e-56, 1.2616395813660872e-73, -4.509012712196362e-90),
        Td(2.9271181764969376e-57, -8.81245604188855e-74, 2.084816383962132e-90),
        Td(1.6968801050259284e-58, 5.664266081837437e-75, -3.2388867528532196e-92),
        Td(9.696457754614719e-60, 4.324437542547708e-76, 2.284161323396417e-92),
        Td(5.462793106096777e-61, -1.2022309331306836e-77, -1.3599777985443318e-94),
        Td(3.0348850609865647e-62, 2.1273552591097336e-78, 1.172705797228906e-94),
        Td(1.662950719188766e-63, -5.445965642488065e-80, -3.354186438953938e-96),
        Td(8.988922809831019e-65, 3.1495915602567426e-81, 2.3359806582889476e-97),
        Td(4.794092166605313e-66, -3.656855238223082e-83, -2.0233565530031706e-99),
        Td(2.5232064040141527e-67, 3.803076293934908e-84, 4.082381253793725e-101),
        Td(1.3107565737233283e-68, -1.0007509584777124e-84, 5.131409592057223e-102),
        Td(6.721828584002258e-70, -4.774238093134346e-86, -1.8805657180321295e-102),
        Td(3.4034575111931818e-71, 1.924116558303402e-87, 5.1202191171860815e-104),
        Td(1.701728755711327e-72, 2.039106044842439e-89, -1.0244431621787092e-105),
        Td(8.403598794061132e-74, -6.765839524773339e-90, 8.784832111470736e-107),
    ],
    &[
        Td(0.07083333333333333, 1.8503717077085942e-18, 2.5679065925163144e-35),
        Td(0.16597222222222222, 6.784696261598179e-18, 2.2255190468474723e-34),
        Td(0.22063492063492063, 6.696583323135865e-18, -9.048813706962251e-35),
        Td(0.2154513888888889, -1.1719020815487763e-17, -3.4238754566884194e-35),
        Td(0.17045717592592594, -9.663052251367103e-18, 7.989042732272978e-35),
        Td(0.11491030092592593, -2.261565420532726e-19, -2.025792978540648e-35),
        Td(0.0680349877745711, 1.1044378316958127e-18, -1.6428920436296055e-35),
        Td(0.036094898221634336, -3.398548670913104e-18, -4.4854580056934e-35),
        Td(0.017404862771616243, 6.051802461482151e-19, 2.976904332255041e-36),
        Td(0.007709085418503821, 2.0441385862715533e-19, -2.7762376388227526e-36),
        Td(0.0031622904808668697, 1.0246058777278735e-19, 2.0226021374163895e-36),
        Td(0.001209236527080494, 8.748806345680475e-21, 3.113012906675459e-37),
        Td(0.00043337427160314496, 2.0529841591733976e-21, 9.298509023497039e-38),
        Td(0.00014622128255383537, 1.1468783140900963e-20, 2.1479918513399512e-37),
        Td(4.662504844215828e-05, 7.98558044949378e-22, -4.0993698136473103e-38),
        Td(1.4097141870498995e-05, -3.209418758901374e-22, 2.2748094276998636e-38),
        Td(4.053309410845175e-06, -1.6706784434703757e-22, -1.0861028947565701e-40),
        Td(1.1111557957906768e-06, -1.1623016035703406e-23, 3.332742111822569e-40),
        Td(2.9109006476267785e-07, 1.1185240899799381e-23, 4.025163573190263e-40),
        Td(7.302445370633718e-08, -5.110139846482211e-24, 2.9092588863781963e-40),
        Td(1.7575787367068944e-08, -1.4048650429441787e-24, -3.0245384737832774e-41),
        Td(4.065478344097621e-09, 1.1401013638936487e-25, 2.2286033055088794e-42),
        Td(9.051932424535323e-10, 4.3097180609019467e-26, -9.661157381632587e-44),
        Td(1.9428159143125456e-10, -9.200029130370305e-28, -1.3578227326236614e-44),
        Td(4.024970562046616e-11, 1.3582600048592764e-27, -2.0722022900815326e-44),
        Td(8.0588319251892e-12, -7.480938039317021e-29, 8.7363741253066e-46),
        Td(1.5612042747563389e-12, -4.349416197825441e-29, -9.154075219084546e-46),
        Td(2.929488383353117e-13, -1.0780878424827327e-29, -4.549692579957536e-46),
        Td(5.3297163328088554e-14, -3.7097968198645544e-33, -2.5936813287134915e-49),
        Td(9.41033675539903e-15, 1.389118900885118e-31, 6.914923594286694e-48),
        Td(1.6139076990655174e-15, -8.83645415803172e-32, 3.951934010623653e-48),
        Td(2.690827439480088e-16, 1.1340123746671916e-32, 4.36885510372421e-49),
        Td(4.364829109078955e-17, -1.5225414295165953e-33, -5.018790221644183e-50),
        Td(6.893578117621254e-18, -1.9637675001402392e-34, -3.181276187899539e-51),
        Td(1.0607738039824952e-18, 8.459561715412202e-35, -2.2345138869631302e-51),
        Td(1.5914397649553925e-19, 6.54561511127097e-36, -6.76199317018359e-53),
        Td(2.3292764631256737e-20, -5.452391469714797e-37, 4.9080526926219214e-54),
        Td(3.3279427407070714e-21, 2.3316709120833318e-38, -3.743676629278956e-55),
        Td(4.644111806267284e-22, 3.38244596411872e-38, -7.404742571727787e-55),
        Td(6.333414629027821e-23, 2.546084734985082e-40, -1.5655083250367945e-56),
        Td(8.445147097118263e-24, 1.6488240410845276e-40, -9.697943944409191e-57),
        Td(1.1016055131584408e-24, 6.720910534256819e-41, -1.80731478933556e-57),
        Td(1.4063736154793856e-25, -5.485780028384467e-42, 1.7607691582944056e-58),
        Td(1.7580385829695612e-26, 1.0142351587249805e-42, 7.805796938151838e-61),
        Td(2.1527733263875126e-27, 5.121603713009965e-44, -4.4300682615493034e-60),
        Td(2.5834010096620067e-28, -1.938266868747023e-44, -3.372776706220335e-61),
        Td(3.0393668896280297e-29, -2.2958526590439497e-45, -6.455106862840465e-62),
        Td(3.507030624994571e-30, 1.8948760809438995e-46, -1.5923835140624881e-62),
        Td(3.970288281088412e-31, -4.3546329658776e-47, -2.013726974786402e-63),
        Td(4.4114915447737044e-32, -1.0550028902324769e-48, -2.8264175449635277e-65),
        Td(4.81259088576218e-33, 2.5422873014594043e-49, -1.027424224479464e-65),
        Td(5.156396176323282e-34, 2.5462785832728053e-50, 2.0103334469587997e-66),
        Td(5.427828254323272e-35, 9.953679536769525e-52, 1.419029295130873e-69),
        Td(5.6150316469680454e-36, 1.782013334724963e-52, -5.853805162064814e-69),
        Td(5.7102329468592874e-37, 3.4074096995024216e-53, 6.6558231569825935e-71),
        Td(5.710259006735729e-38, 2.9638319590699235e-54, -1.2292319652246911e-70),
        Td(5.616669563832882e-39, -1.0893759746379764e-55, 2.0923325233345885e-72),
        Td(5.435503900831584e-40, 6.99639562694869e-57, -3.9182583082161794e-73),
        Td(5.176684053267702e-41, -3.537238103147224e-57, 4.4867160222366075e-74),
        Td(4.8531519807986173e-42, 7.212986052910616e-59, -2.338308443003013e-76),
        Td(4.479840813695785e-43, -3.2714218429748586e-60, 1.9509427407374542e-76),
        Td(4.072588782168082e-44, 1.554892012047054e-60, 1.0848922392572864e-78),
        Td(3.647099076760681e-45, 6.697711967976566e-62, -4.289819740785265e-78),
        Td(3.218032012557409e-46, 7.929901071041515e-63, 1.361054258615354e-79),
        Td(2.7982911815091973e-47, 2.252256284854944e-63, 1.2781911257590999e-79),
        Td(2.3985370662482246e-48, -1.5165694974334198e-64, -5.87297800633896e-81),
        Td(2.026933976978192e-49, 1.0689646935777652e-65, 2.137966901237834e-82),
        Td(1.6891125120214778e-50, -6.703250927833275e-67, -1.792707034981267e-83),
        Td(1.3883122458665992e-51, -1.0810752951510307e-67, 3.8851376399978414e-84),
        Td(1.1256589778311695e-52, 3.43672825263393e-69, 7.28430959092843e-86),
        Td(9.00527448999228e-54, 2.4789419970479287e-70, 1.487886038869027e-86),
        Td(7.109428983771946e-55, 5.920441858764418e-71, 1.35001742267574e-87),
        Td(5.539815932049904e-56, -3.014085070097753e-72, 1.204457233044479e-88),
        Td(4.2613976012564984e-57, -3.559939611392068e-74, 1.1041441909169367e-90),
        Td(3.236504969592808e-58, -1.6794128044778662e-75, -3.9757090011840735e-92),
        Td(2.427379016137962e-59, -1.9251360083970124e-75, -1.4372611537260814e-93),
        Td(1.798058708832654e-60, 1.2066650317926987e-76, -1.1552794592694774e-93),
        Td(1.31565282253614e-61, -2.4960508744228256e-78, 5.66447673079937e-95),
        Td(9.510743950599486e-63, -3.381553050108061e-79, 1.784095631941714e-95),
        Td(6.79338892611719e-64, 2.2790096468636224e-80, 1.7911542313360382e-96),
        Td(4.795333589009014e-65, 2.5832680811926957e-81, 8.024474271679144e-98),
        Td(3.3455817070974963e-66, -2.56990222011858e-82, -8.01340915186278e-100),
        Td(2.3072978056823397e-67, -7.006984836162652e-84, -2.0536128277122768e-100),
        Td(1.573157638334313e-68, -7.780030740978797e-85, -3.2493737626146714e-101),
        Td(1.0605557357034128e-69, 2.7761955431022562e-86, -1.8693345394497468e-104),
        Td(7.0703717072827366e-71, 1.6595276275691117e-88, -9.325443691981423e-105),
        Td(4.661783617948315e-72, 4.149700675642213e-88, 1.3012837482655731e-104),
        Td(3.0402937044689956e-73, -2.2686182427010057e-89, 5.07817389578921e-106),
        Td(1.961479831157233e-74, 1.4805798448504947e-90, -2.8228268269711636e-107),
        Td(1.2520084144739772e-75, -1.04592254095101e-91, -1.6292188721336377e-108),
        Td(7.90742162619174e-77, -7.268022038773513e-93, 3.3971882916206113e-109),
        Td(4.942138548189075e-78, 1.3448642941634486e-94, -5.986044119301749e-111),
    ],
    &[
        Td(0.017013888888888887, 1.4648776019359704e-18, 4.279844320860524e-36),
        Td(0.054464285714285715, -7.930164461608261e-19, -2.4761956427835887e-35),
        Td(0.0962921626984127, -4.84621161542727e-18, -2.690187858826615e-34),
        Td(0.12295800264550265, -2.6287026641257015e-18, 1.6222647997166559e-34),
        Td(0.12581865906084655, 1.1466430391895796e-17, 2.6673620224486924e-34),
        Td(0.10891583243145743, 2.0273986113465162e-18, -1.7879744430317058e-34),
        Td(0.08242336768812464, -5.4173139943496765e-18, 2.128599820957086e-34),
        Td(0.05573126526251526, 9.326415640318775e-19, 8.089376078989123e-37),
        Td(0.03419416288409654, 6.494016805877264e-19, 3.403139400681831e-35),
        Td(0.019257437359588896, 1.6561083197304904e-18, 3.4191265440179557e-35),
        Td(0.01004343456357229, -3.249032160904758e-20, -2.352798684905071e-36),
        Td(0.004884861260173788, -2.579300220394128e-19, -2.3676040450030667e-35),
        Td(0.00222836039608305, -1.2191918581473397e-19, -1.3224719940126692e-36),
        Td(0.0009579325107498127, -2.1335707795369227e-22, 2.1708619993618644e-38),
        Td(0.00038961143239011584, -1.1383325002776538e-20, 7.350144815171875e-37),
        Td(0.0001504377877165408, -9.990022896795798e-21, -3.517649942498424e-37),
        Td(5.5308824373809e-05, 6.328244579162183e-22, -2.8177665975361485e-38),
        Td(1.9411962746536214e-05, 1.0856295678736968e-21, -5.733737300583286e-38),
        Td(6.518958223107036e-06, 3.250342872384691e-22, 4.1007687850492863e-39),
        Td(2.0989897960073607e-06, 6.325704629591809e-23, -3.931614344087263e-39),
        Td(6.491820583290186e-07, -5.0060414080713584e-23, -1.494755417311628e-39),
        Td(1.9318449751682406e-07, 7.905101868073185e-24, -1.7344437140198756e-40),
        Td(5.5397358196884885e-08, 1.905212108174575e-25, -1.0837827391110303e-41),
        Td(1.53293274627077e-08, 1.3029349613207653e-24, 1.4419221945531064e-41),
        Td(4.098573571273193e-09, 4.062901618984908e-26, 3.1117796470975505e-43),
        Td(1.060069469413969e-09, -7.879398950531067e-26, -2.2675986645267305e-43),
        Td(2.65526128665295e-10, 9.762505270234733e-28, -2.2622378800900787e-44),
        Td(6.447600374197893e-11, 1.0295738478871727e-27, -2.0430016679002883e-44),
        Td(1.5192321262116792e-11, 9.166608294400472e-28, 4.1172288241459844e-44),
        Td(3.476772673368864e-12, -3.805891024977709e-29, -2.2164382229026538e-45),
        Td(7.734314432752789e-13, 4.887137846474571e-29, -4.160907263052112e-46),
        Td(1.6738111294698795e-13, 5.63857017285973e-30, -4.061756734958996e-47),
        Td(3.5266011367650054e-14, -1.084713655167977e-30, 8.503781003500623e-47),
        Td(7.239020365574186e-15, -5.528461984158134e-31, 3.4817120102136567e-47),
        Td(1.4486675854938303e-15, 4.341425698179372e-32, 6.548380731783604e-49),
        Td(2.82813444781795e-16, 3.908711492813299e-34, -2.8538012091110324e-50),
        Td(5.389354207211087e-17, 9.176101061054923e-34, -1.664193338410035e-50),
        Td(1.0030647113760931e-17, 1.7999940434913296e-34, -5.399283478694095e-51),
        Td(1.8243788361707087e-18, 1.0045109764330401e-34, -8.790425354685507e-51),
        Td(3.2443090753685055e-19, -4.583098188666587e-36, 1.260735431916094e-52),
        Td(5.643747168666597e-20, -4.4156150703595305e-36, 1.495962670085443e-52),
        Td(9.608563270243835e-21, 5.98136319353519e-38, 1.7256819587259726e-54),
        Td(1.6017452462028318e-21, -8.778968559420521e-40, -5.845683500396859e-57),
        Td(2.615547846041551e-22, -6.664369726848693e-39, -1.8769086497501214e-55),
        Td(4.185510624541398e-23, -2.3659584265983035e-39, 2.168611162426623e-56),
        Td(6.566376070268523e-24, -9.345809749667562e-41, -8.492781431979199e-57),
        Td(1.0103285867049447e-24, -3.011215136418921e-41, 1.5895534450864993e-57),
        Td(1.5251785146051165e-25, 5.523625141000076e-42, 6.44728506594329e-59),
        Td(2.2597234992086822e-26, -3.6562516467399884e-44, -9.712028205395459e-61),
        Td(3.2871246301036775e-27, 2.9274018866882998e-43, 1.2005615894257118e-59),
        Td(4.696209751838153e-28, 1.2307376840517411e-44, -7.755162558375182e-61),
        Td(6.591561205563507e-29, 3.533145773380988e-45, 1.8374316692742547e-61),
        Td(9.092278594786187e-30, -3.3748810978508114e-46, -6.162651265360655e-63),
        Td(1.2329070814046738e-30, 3.318550891824103e-47, -2.169235261803489e-63),
        Td(1.643941125751955e-31, 2.5090301090703226e-48, -1.3721270445991656e-64),
        Td(2.156062951499345e-32, -1.192234862438606e-48, 1.323972412653565e-65),
        Td(2.782100906555613e-33, 1.171645508205932e-49, -6.738498041438834e-66),
        Td(3.5329200794569664e-34, -5.53796355226567e-51, 2.9670349039993254e-67),
        Td(4.4162523820123406e-35, -2.5725996412241618e-51, 4.9647926069033296e-68),
        Td(5.4354976816835585e-36, -3.4296051318635734e-53, -2.1375914429096263e-69),
        Td(6.588598833274849e-37, 1.8605232500011118e-53, -9.659799255498752e-70),
        Td(7.867105692988701e-38, 5.0766428145406713e-54, 2.8563950971050664e-70),
        Td(9.255544050885891e-39, 5.300493750885578e-55, 2.7660597966042967e-71),
        Td(1.0731192964920847e-39, -5.808489088265876e-56, 5.4004341537143307e-73),
        Td(1.2264347921448333e-40, -3.565849599557829e-57, 1.2795627816271652e-73),
        Td(1.3819109162107244e-41, -6.098979611880011e-58, -3.2161677025097343e-74),
        Td(1.5354687829713096e-42, -1.3547699209631834e-58, -7.514897712217007e-75),
        Td(1.6827172227366898e-43, 6.660131270499082e-61, -6.067290907639523e-77),
        Td(1.8191648282405987e-44, -4.3581149384365817e-61, -2.1452159580553317e-77),
        Td(1.9404528188036424e-45, 3.5515547940198326e-62, -9.05815496406476e-79),
        Td(2.042591433674799e-46, -1.7163547465156477e-62, 2.6421245846316875e-79),
        Td(2.1221815716736999e-47, 8.569001202750162e-64, -5.770774557080269e-80),
        Td(2.1766042496400753e-48, 7.858500107851456e-65, -3.8569820952110425e-81),
        Td(2.2041630832041385e-49, 8.025270514332434e-67, -3.827658587884456e-83),
        Td(2.2041691040247985e-50, -7.017160981182374e-67, 4.555091099512875e-83),
        Td(2.1769623428917104e-51, 1.2814169229118672e-67, -2.7875649327721454e-84),
        Td(2.1238701420179646e-52, -7.622135845715147e-69, -2.4393972984379635e-85),
        Td(2.0471074972665598e-53, -9.997860000524367e-71, 1.0089857434764587e-87),
        Td(1.9496293094519382e-54, -1.0361885607526088e-70, 3.5599182166384327e-87),
        Td(1.8349478031203647e-55, 1.023757901032985e-71, -5.620228171429821e-88),
        Td(1.7069302813634e-56, 1.0063171012051556e-72, -4.1066677384374246e-89),
        Td(1.5695927468661003e-57, 2.027374328541952e-74, 1.4493781192205832e-90),
        Td(1.4269038363276588e-58, -2.4445118404476175e-75, -2.0593792416978105e-91),
        Td(1.2826112432386707e-59, -9.173959481729813e-76, -4.484981687122808e-92),
        Td(1.1400997020950234e-60, -6.189687189212193e-77, -5.959773069582745e-94),
        Td(1.002286082555876e-61, -2.310302982679602e-78, -7.108873028746267e-95),
        Td(8.71553594737994e-63, 3.168452093933073e-79, -1.0860363302262408e-95),
        Td(7.497238832474776e-64, -4.4652146556890784e-80, -3.3278108869836578e-96),
        Td(6.380631481086292e-65, 9.368665309751266e-82, -4.188769829925026e-98),
        Td(5.373165332747229e-66, 2.629959240410425e-82, -6.4661302892308465e-99),
        Td(4.4776392212224434e-67, 1.0848235084377613e-83, -3.1818338752862256e-100),
        Td(3.692899368793872e-68, -1.8704438328854645e-84, -9.658877722730934e-101),
        Td(3.014612473921607e-69, 1.4833750070116357e-85, -1.1963411935223059e-101),
        Td(2.4360510102451056e-70, -1.4311292330952022e-86, -1.139296351694613e-103),
        Td(1.9488411765834756e-71, 7.410677571781217e-88, -7.818104133305364e-105),
        Td(1.5436368308295136e-72, -5.865151708903054e-89, -3.8686699574252093e-106),
        Td(1.2106957288098224e-73, 4.489379524644209e-91, 2.2459323934625046e-107),
        Td(9.403463162140194e-75, -2.2691934839966442e-91, -1.0756826022430776e-107),
        Td(7.233434003147207e-76, 4.11114611688053e-92, 2.338457679830058e-108),
        Td(5.511188346255455e-77, -2.744469186978133e-93, -6.336356999923106e-110),
        Td(4.159387783998025e-78, 1.7484306917794686e-94, 6.418059517165032e-111),
        Td(3.1098228730856523e-79, -2.577303461880917e-96, -1.185600836743143e-113),
        Td(2.3035726482031366e-80, -9.41879969904915e-97, 2.1370351952510596e-113),
        Td(1.6906956177039562e-81, 6.823260135625826e-98, -1.096345931216931e-114),
    ],
    &[
        Td(0.003199404761904762, 9.086646778926133e-20, -2.178135056152231e-36),
        Td(0.01306733630952381, -4.130293990420969e-19, -2.2927737433181378e-35),
        Td(0.02894655257936508, -1.2445952557801854e-18, 7.948282310169545e-36),
        Td(0.04574229083994709, 9.486826374442475e-19, 4.495874558008722e-35),
        Td(0.057422588985088986, -1.0908648790538906e-18, 4.5195897126870833e-35),
        Td(0.06060414255401234, 2.9982874893426294e-18, 1.6643839025568704e-34),
        Td(0.05566574641118912, -1.3292250973161045e-20, 1.5565222887775522e-37),
        Td(0.045537071237638574, 5.300762488447144e-20, 2.5298150075744152e-36),
        Td(0.03372552413857132, 2.7265546464212307e-18, 1.7131048997961874e-34),
        Td(0.02289126955472703, 1.1475544719657375e-18, -8.633704392334268e-35),
        Td(0.014374194308506604, -2.294619489933693e-19, 1.6551053102306777e-35),
        Td(0.008412724429903755, -6.456014893055759e-19, -2.9602478424725474e-35),
        Td(0.00461693576701961, -6.50650973744296e-20, 4.948448761117865e-36),
        Td(0.002387832573732984, 1.9296765038339273e-19, 5.194491482702218e-36),
        Td(0.0011687144273545976, -7.792006661195087e-20, -1.5436335902903156e-36),
        Td(0.0005432740529593154, 1.2283381898130998e-20, 3.869633343827779e-37),
        Td(0.00024058761380570673, -6.4187010273145065e-21, -2.7470953635757105e-37),
        Td(0.00010177407308423191, 3.771349185258032e-21, -6.442667847732664e-38),
        Td(4.1222701938551615e-05, -2.358702831714399e-21, -1.6842872079932296e-37),
        Td(1.6020701134975886e-05, -1.4042294693860776e-21, -5.173369486336694e-38),
        Td(5.98530761782892e-06, 1.4016922758466552e-22, -8.939127304143922e-39),
        Td(2.1532004315459538e-06, -1.506244220486254e-22, 1.6080987127027034e-39),
        Td(7.470330463076802e-07, 1.001907003676638e-23, 6.759833694564244e-41),
        Td(2.502983550595859e-07, -1.1977232674744244e-23, 2.7757023268931167e-40),
        Td(8.109491713636197e-08, -4.426904981762704e-24, -8.046821013389044e-41),
        Td(2.543649086550632e-08, -3.2833662644117353e-25, -1.5635874449081472e-41),
        Td(7.73251037326091e-09, 6.071929551580283e-25, -2.988058457262043e-41),
        Td(2.280454365736634e-09, -1.5353150031835527e-25, 3.8392738544068454e-42),
        Td(6.530816865863083e-10, -2.2161842064978488e-26, -6.683154904479181e-43),
        Td(1.8177733353250132e-10, -4.51343582585757e-28, -6.307062508541025e-45),
        Td(4.921470663092369e-11, 2.930535810629103e-27, 2.4876684440612425e-44),
        Td(1.2970845005949857e-11, 2.853655295474277e-29, -1.1634396187834005e-45),
        Td(3.3302402753097306e-12, 1.3895295152712806e-28, 5.331281724773035e-45),
        Td(8.335176916046723e-13, 3.549580632318742e-29, 2.5017544671672447e-45),
        Td(2.035016444166888e-13, 4.0648016110023285e-30, 1.9685218967557288e-46),
        Td(4.84955638377709e-14, 2.065102073827451e-30, 1.3654266899119006e-46),
        Td(1.1286796667689763e-14, 4.771823599435624e-31, 9.900710684557268e-48),
        Td(2.5669365834042942e-15, 1.7432710900369523e-31, 1.074887183806235e-47),
        Td(5.707750490007254e-16, -2.3088298503958708e-34, 1.567499573935923e-50),
        Td(1.2414785775039761e-16, -1.7559291429338542e-33, 1.4577916481933475e-49),
        Td(2.6426948410205708e-17, -8.938104837621773e-34, 6.73042116054994e-50),
        Td(5.5079282968231035e-18, -2.6111320094629255e-34, -3.386933733824667e-52),
        Td(1.1244868506568405e-18, 4.076899948602108e-35, -8.076344255882952e-52),
        Td(2.2497211454169334e-19, -1.1594867105506192e-35, 3.2375255624979516e-52),
        Td(4.412523943797048e-20, 2.000122600642926e-36, 1.4264128302660948e-52),
        Td(8.487863353790495e-21, 6.594101446314922e-37, -1.2492849557268027e-53),
        Td(1.6018610714319789e-21, 4.4495202741985525e-38, 7.610638466835943e-55),
        Td(2.967033944616208e-22, 1.9789166230187727e-38, -7.918545966203821e-55),
        Td(5.395622649963861e-23, -4.973878245748812e-39, 2.640186059775818e-56),
        Td(9.636663150763145e-24, -6.531625399033557e-40, 3.1726746428937384e-56),
        Td(1.690897567046704e-24, -9.918158752560635e-41, -8.823665214121992e-57),
        Td(2.9157343775780105e-25, -1.3223789473067067e-41, -8.396904616672689e-58),
        Td(4.942520855284515e-26, -1.934874403096032e-42, -1.3466425370415051e-58),
        Td(8.238428768952257e-27, -3.2295366292721437e-43, -1.6843495054545626e-59),
        Td(1.3506935685516234e-27, 5.151978957157387e-44, 2.437657521894883e-60),
        Td(2.1787283128753605e-28, -7.801028167654013e-45, -2.6402168699552666e-61),
        Td(3.458570063971676e-29, 1.8142959565440035e-45, 8.26765194483358e-62),
        Td(5.404396159620278e-30, 2.812594010576012e-46, -1.4582027745873575e-62),
        Td(8.314981306957559e-31, -2.524893161064775e-47, 9.213123632598734e-64),
        Td(1.2599172049794353e-31, -1.0084074625436658e-47, 3.572588656223586e-64),
        Td(1.8805693992742935e-32, 9.038778713158928e-49, 3.923823395092074e-65),
        Td(2.7656700550544147e-33, 3.8385099668862244e-50, -1.4729853645929957e-66),
        Td(4.008382676523168e-34, -3.155739456351343e-50, -7.896268186307425e-67),
        Td(5.726473129958493e-35, 3.6844400166409715e-51, 1.7764303066361223e-67),
        Td(8.065723777903908e-36, -3.8488539251922115e-52, 6.999609461466889e-69),
        Td(1.1202729662735093e-36, 9.058835985370945e-54, -4.926972383339863e-72),
        Td(1.5346618346479907e-37, -7.532737982678304e-54, -4.7178626124656174e-70),
        Td(2.0739175777476125e-38, 3.8573578843279026e-55, 3.8682998271321394e-72),
        Td(2.7652836788238683e-39, 2.4126805539620817e-56, 1.9906026553055667e-72),
        Td(3.6386024547970803e-40, 1.3672725277092902e-56, 7.670545538530902e-73),
        Td(4.725541027216667e-41, 3.9542066392363406e-57, 1.8432686114362093e-73),
        Td(6.058481997243032e-42, -6.222892453404188e-59, 1.8403049803437626e-76),
        Td(7.669073950748347e-43, 1.027198178169366e-59, -5.087802186217376e-76),
        Td(9.586465466605602e-44, -4.512713259675752e-60, -6.298638896018381e-77),
        Td(1.183527920610623e-44, -7.20721215599391e-61, 6.885716385470801e-77),
        Td(1.4433417269259362e-45, 7.6656700279538e-62, 6.428050470816058e-79),
        Td(1.738982191058732e-46, -2.1197430716387959e-63, -5.062624148400186e-80),
        Td(2.0702343063213741e-47, -1.1299311721157618e-63, 1.9932656275788824e-80),
        Td(2.4355882049503925e-48, -1.0099456202182113e-64, -4.442323856710063e-81),
        Td(2.8320985948400026e-49, 6.640791519123719e-66, 4.135807597113933e-82),
        Td(3.2553056898975385e-50, 1.64231399927929e-66, 5.287489945806419e-83),
        Td(3.699231410495608e-51, 2.275639703258867e-67, -1.0550723173674342e-84),
        Td(4.156460412980347e-52, 1.3272372116997193e-68, 1.8535212939164157e-85),
        Td(4.618309971398731e-53, 3.105942106517994e-69, -3.423847227073836e-86),
        Td(5.075086297655127e-54, -2.1094523089493432e-70, 1.1786056975565255e-86),
        Td(5.516418099543708e-55, 1.3135480315643841e-71, -1.7104868158048304e-88),
        Td(5.931651669984875e-56, -1.5622560329690172e-72, -9.333357905363156e-89),
        Td(6.310286216159167e-57, 4.008124700382973e-73, -1.4657093097012432e-89),
        Td(6.642424051647389e-58, -5.909095004648067e-74, -1.5645712735959592e-90),
        Td(6.919208133628747e-59, -1.060600062244284e-76, 9.889172930314222e-94),
        Td(7.133219489447325e-60, 1.025831567375609e-76, -4.8482456927700366e-93),
        Td(7.278809381671066e-61, 4.112735013398762e-77, -4.711712498198609e-94),
        Td(7.352345421252968e-62, -3.032859718736977e-78, 1.1666671984952395e-94),
        Td(7.352356862110875e-63, 4.4675685952411885e-79, 1.2466361430600173e-95),
        Td(7.27957144413209e-64, 2.769694841926756e-80, 1.438468297032258e-96),
        Td(7.136843744071083e-65, -1.7529810204842037e-81, 4.628181722387252e-98),
        Td(6.928982368260715e-66, -2.819721670352205e-82, -1.628596153424267e-98),
        Td(6.662489847711338e-67, -3.461630736321285e-83, -3.2622059911046093e-99),
        Td(6.345234255973862e-68, 1.7218609943419696e-84, -4.0954795383832775e-101),
        Td(5.986075002368128e-69, 3.877613895871853e-85, 2.7668393959637415e-101),
        Td(5.5944667821573766e-70, 1.3439048646454243e-86, 5.416549754582395e-103),
        Td(5.180065304553282e-71, 1.21680464729058e-88, -2.5743509997389486e-106),
        Td(4.752356354877824e-72, 4.785966622502245e-89, 7.53755778009761e-106),
        Td(4.320326302606126e-73, 1.8273101758844046e-89, 7.3857080550905e-106),
        Td(3.89218775842365e-74, 1.2289073830835685e-90, -7.419256674744883e-107),
        Td(3.475169168399564e-75, -1.1086826435758728e-91, -3.286104399692676e-108),
        Td(3.07537216163221e-76, 1.81739621755132e-92, -1.0678586430304683e-108),
        Td(2.6976958387336616e-77, 1.227768748446311e-93, -8.213809675664672e-111),
        Td(2.345823219849296e-78, 1.5304641061918314e-94, 3.8949449322946026e-111),
        Td(2.02226197939012e-79, -5.396168265597511e-96, -3.7313243129436352e-112),
        Td(1.7284294906488928e-80, 1.1206603203775554e-96, -9.195556880722846e-113),
        Td(1.4647710968125914e-81, -5.105496006823276e-98, 2.9344060467077306e-114),
        Td(1.2309003400288528e-82, 1.9956523500953063e-99, 3.0248774838119693e-117),
        Td(1.0257504773620555e-83, -3.35166506278949e-100, -5.333766520671523e-117),
        Td(8.477278115419569e-85, 4.038071059003276e-102, 3.2512474929812296e-118),
        Td(6.948589683706209e-86, 2.511644842966177e-103, 5.915828408551354e-120),
    ],
    &[
        Td(0.0004975818452380952, 3.304235192336776e-20, -2.9806058663135794e-36),
        Td(0.0024811921296296296, -3.2124508814385318e-21, 1.2259970710798377e-37),
        Td(0.006624348958333333, 1.1564823173178714e-19, 1.6049416203226965e-36),
        Td(0.01249948330026455, 4.607572407091837e-19, -3.2200733461712516e-35),
        Td(0.01860754510005812, -2.599109177217904e-19, -1.4603038800708157e-35),
        Td(0.023167725045980254, -1.3662982567390595e-19, 5.502181920768852e-37),
        Td(0.025004865868774907, 1.6530711993984994e-18, -5.330616241319169e-35),
        Td(0.02396300476866883, 1.6382998853640702e-18, 7.063410601233188e-35),
        Td(0.020742870586673144, 5.734134893285383e-19, 4.1378786527243126e-35),
        Td(0.016426724731543392, -4.2979102013718764e-19, 2.6576481990471663e-36),
        Td(0.012018920760857756, -2.405322284759992e-19, -4.535000511366273e-36),
        Td(0.008188505232092847, 4.728910920658249e-19, 9.87800846721511e-36),
        Td(0.0052278006825248495, -9.878166946453606e-20, -1.4578231465690981e-36),
        Td(0.003143985719072295, 3.7593171188148564e-20, 2.3966288015720697e-36),
        Td(0.0017889389423265479, 5.760830422265933e-20, -2.3426033843990355e-36),
        Td(0.0009666851784867145, 3.472220532887796e-20, -1.06704620502744e-36),
        Td(0.0004976731615911475, -1.391693625347034e-20, 1.1879450517337152e-36),
        Td(0.00024478562289284263, 9.613337528442904e-21, 4.522228445826204e-37),
        Td(0.00011531197249112672, 1.683898889391171e-21, -3.7764260166168885e-38),
        Td(5.213762943920258e-05, 2.434826763068748e-21, -4.34344497088418e-39),
        Td(2.267022082397001e-05, -1.1195885854927323e-21, 3.772372410238181e-38),
        Td(9.496002085197575e-06, 7.251663218793479e-22, -4.2279239413962284e-38),
        Td(3.837834155062584e-06, 3.229711834054425e-23, -1.9591854171739653e-39),
        Td(1.4986804929182143e-06, 5.43403708811329e-23, 5.804608514719976e-39),
        Td(5.662033370367733e-07, 3.543822167395756e-23, -2.491679567138656e-39),
        Td(2.0720131331499718e-07, 2.4995200287089436e-24, -1.400698967517365e-40),
        Td(7.352661157519289e-08, -1.8469960183015337e-24, 1.1919821712586173e-40),
        Td(2.5326075199900006e-08, -1.2756611432333747e-24, 6.410356719650047e-41),
        Td(8.475593516473484e-09, -5.252409225758958e-25, 4.159704052498996e-41),
        Td(2.7582313196347782e-09, 3.738761060821764e-26, 1.9071562612840962e-42),
        Td(8.735825399617405e-10, 1.1004759041563193e-26, 2.0059301040137026e-43),
        Td(2.694770511057561e-10, -1.0461679476405806e-26, 3.820654428672177e-43),
        Td(8.102068066718877e-11, 2.1875548303126153e-27, -5.971970056720634e-44),
        Td(2.3758536306919943e-11, 9.69885595561514e-30, -2.5967009662529406e-46),
        Td(6.799391711680282e-12, -3.944557029756841e-29, 1.0008625550109658e-45),
        Td(1.900241828310129e-12, 7.312667034394686e-29, 1.3796946325108017e-45),
        Td(5.189006655535389e-13, 2.022817910622543e-29, 3.613967130599277e-46),
        Td(1.385261144859249e-13, -5.138794382077402e-30, -4.60737531180676e-47),
        Td(3.617221630339394e-14, -1.3879529090739711e-30, 9.321710962930698e-48),
        Td(9.24331909386709e-15, -3.8606305189248983e-31, -8.034128255453476e-48),
        Td(2.3125631993419035e-15, 3.891808167123955e-32, -8.51308610436236e-49),
        Td(5.667173022001091e-16, 3.325873720923282e-32, -1.3984469636145167e-48),
        Td(1.3609194548721455e-16, 2.2337891122045552e-33, -3.8642878484388806e-50),
        Td(3.2038300416701275e-17, -1.5660478578850088e-33, -1.3592292276766892e-49),
        Td(7.396874755094349e-18, -1.789914764913144e-34, -2.925323318744334e-51),
        Td(1.6754542991998663e-18, 7.70247482770075e-35, 5.206640016769833e-51),
        Td(3.724601096253822e-19, 1.9828722037731495e-35, 1.220388742550266e-51),
        Td(8.129074350909969e-20, 5.907868868985636e-36, 3.225355529520247e-52),
        Td(1.7424574383616137e-20, 6.149286604616209e-37, -2.9039525516874894e-53),
        Td(3.6693004091554285e-21, -4.812963103853157e-39, -9.946755983503083e-56),
        Td(7.593457626151351e-22, -2.540484837084188e-39, -1.1362563780768718e-55),
        Td(1.544761835323012e-22, -1.088585154907124e-38, -5.94716606233113e-55),
        Td(3.090118060482097e-23, -5.748854211842187e-40, 1.4851923664163089e-56),
        Td(6.079975899728776e-24, -2.0553884948595267e-40, -1.4387036706930698e-56),
        Td(1.176954030086412e-24, 2.720420996007759e-42, -6.110531959011121e-59),
        Td(2.2421350604542264e-25, -1.9426497832925511e-41, 7.006659537252814e-58),
        Td(4.2045428645401903e-26, -2.4680355371175557e-43, -3.3065750463635905e-60),
        Td(7.763135890134175e-27, -6.242386831096671e-43, -1.6768800890963113e-59),
        Td(1.4116281761204341e-27, -5.563535740932063e-44, -1.6948513758586652e-60),
        Td(2.5285314406455936e-28, -1.4818547523958593e-44, 3.7180543142796746e-61),
        Td(4.462502623985276e-29, 1.6112082316364175e-45, 3.800165072397507e-62),
        Td(7.761488215003605e-30, 6.043982559283716e-46, 2.210173870751235e-62),
        Td(1.330636626090317e-30, 8.287045176231764e-47, 2.3977071030122397e-64),
        Td(2.249110717370597e-31, 1.2830100838579258e-47, -1.514722308145711e-64),
        Td(3.7487416760986183e-32, -1.4838666775491707e-48, -1.1500461996301675e-64),
        Td(6.162650434373727e-33, 3.151500492745698e-49, -4.901101246838293e-66),
        Td(9.993983112411337e-34, -5.734149980874835e-50, -4.429636598332855e-66),
        Td(1.5991096901492595e-34, 2.2759952533991685e-52, 1.2172375584231057e-68),
        Td(2.5250143638689864e-35, 3.4148892445252715e-52, -1.765723918629761e-68),
        Td(3.935235772396454e-36, 4.774040321832425e-53, -3.3791228735993754e-69),
        Td(6.0544174845392196e-37, 1.8004616668874143e-53, -8.265241565205969e-70),
        Td(9.196873030584981e-38, -1.8532115996785556e-54, 1.4955492552528036e-71),
        Td(1.3795706432500576e-38, -3.709268237629217e-55, 1.0444808254417534e-71),
        Td(2.0438621117201497e-39, -1.1259707384489828e-56, -5.268794072554683e-73),
        Td(2.9910896508656536e-40, -1.5213939644124972e-56, -9.860764087051388e-73),
        Td(4.3245620734913814e-41, 2.2243352373120616e-57, -1.883188274759954e-74),
        Td(6.178070109106918e-42, -3.120592716210904e-58, -1.3843590887139232e-74),
        Td(8.72214187397416e-43, -7.688869301230266e-60, 2.2571152913092136e-76),
        Td(1.2170635516723838e-43, 5.82739150262017e-60, 1.6118858071269008e-76),
        Td(1.6787342256380128e-44, 1.0073725955245021e-60, 2.348564898270744e-79),
        Td(2.2892153371900675e-45, -9.311242550423915e-62, 3.4940950314027686e-78),
        Td(3.0866223496391796e-46, 8.173697715653892e-63, 1.4107543029273162e-79),
        Td(4.115545141970702e-47, -2.4301076941425495e-63, -9.749547221212019e-80),
        Td(5.42715127079323e-48, -1.752733051475323e-64, -5.3979907153637e-81),
        Td(7.078963168969826e-49, -4.749145465788831e-65, -1.9812392293219028e-81),
        Td(9.13422899148813e-50, 2.318249729986809e-66, 8.156844810550245e-83),
        Td(1.1660814872226314e-50, -9.91427412988266e-67, -8.96882759072375e-84),
        Td(1.4729562610731496e-51, 2.39801023187756e-68, 7.867018099610512e-85),
        Td(1.8412081792549312e-52, -5.481275887050482e-69, 3.450972341085754e-85),
        Td(2.277797881159448e-53, 1.326921641092404e-69, 3.6136378965016234e-86),
        Td(2.789156603896556e-54, -1.1555175045856373e-70, -2.7130873370588346e-87),
        Td(3.380814031334372e-55, 9.00653890479441e-72, -4.8847214110223954e-88),
        Td(4.0569967910832887e-56, 1.5425123151654896e-72, -5.370422822384631e-89),
        Td(4.820215929709363e-57, 2.2093802850148453e-73, -5.993713864340748e-90),
        Td(5.6708656875957415e-58, 1.2335060080110327e-74, 1.0051836772676342e-91),
        Td(6.606858811012538e-59, -1.912774713651559e-75, -9.810972653200687e-92),
        Td(7.623325062365516e-60, 4.892275641132772e-76, -1.513652121680183e-92),
        Td(8.712399185021345e-61, -8.380805297542042e-78, 3.3286102942628893e-94),
        Td(9.863122139475558e-62, -2.7015997010345063e-78, 1.1513025726675257e-94),
        Td(1.1061474910896796e-62, -2.8242772021432e-79, -1.2773976395510362e-95),
        Td(1.229055773985884e-63, -5.7340099779365185e-80, 3.0071663229553575e-96),
        Td(1.3530919585867435e-64, -8.070454165875004e-81, -2.940726603104816e-97),
        Td(1.4761033510198319e-65, 2.919104434077805e-82, -1.968530963134691e-98),
        Td(1.595790411266117e-66, 1.0632243009744518e-82, 4.570129525251571e-100),
        Td(1.709778391312811e-67, 1.4542418368574236e-83, -8.289090238167348e-100),
        Td(1.8156967388333787e-68, 3.9102150455434636e-85, -1.9930751031188026e-101),
        Td(1.9112624959352492e-69, 3.679427518433253e-86, -2.579544568709085e-102),
        Td(1.9943635154084845e-70, 1.3861658132058809e-86, -5.908478230485756e-103),
        Td(2.063137183872669e-71, 4.7590199010177813e-88, 1.713423227781763e-105),
        Td(2.1160404995151596e-72, -3.6734233670974704e-89, -1.1071862782065319e-106),
        Td(2.1519077946055463e-73, -8.660844829207352e-90, -2.4097973499734266e-106),
        Td(2.1699930885806515e-74, 5.317620348624356e-91, -1.964918952494777e-107),
        Td(2.1699949540505253e-75, 6.8499630993117e-92, -1.3104503852787116e-108),
        Td(2.1520628072315704e-76, -6.06063384101515e-93, -1.300151754168462e-109),
        Td(2.116784617972819e-77, -1.8505340335226444e-93, 3.3168481997141357e-110),
        Td(2.065157092083738e-78, 9.228160334453583e-95, -1.4528583462539835e-111),
        Td(1.9985403341821036e-79, 1.2560707245896855e-95, 4.287898208364392e-112),
        Td(1.9185997880430455e-80, 2.194026598631366e-97, 1.2981057473141742e-113),
        Td(1.8272388250456143e-81, 1.1155853282852921e-97, -4.3992280124077664e-114),
        Td(1.7265256809899645e-82, -3.253053874576114e-100, -2.481923561257876e-116),
        Td(1.618618519362438e-83, -2.079144642478182e-101, -6.072047294426678e-118),
        Td(1.5056922372020347e-84, -8.266545800423112e-101, -4.374267638536045e-117),
        Td(1.3898702577208925e-85, -4.5099034905694406e-102, -2.1985467520372386e-118),
        Td(1.273164014951066e-86, -3.003514763554024e-103, 2.3095785208608157e-120),
        Td(1.1574221818429423e-87, 6.757486135324592e-104, -2.0314229367172836e-120),
        Td(1.0442909799098398e-88, -3.0878181117470097e-105, -1.439413265381659e-121),
    ],
    &[
        Td(6.622368276014109e-05, 6.386658300002795e-21, 2.0406747784857036e-37),
        Td(0.0003909608548280423, 8.421210524913865e-21, 2.2672984795034918e-37),
        Td(0.0012239912142255893, -9.34531165509391e-20, -4.093411708398797e-36),
        Td(0.0026887919059143017, 2.767436040719774e-21, 4.4195722829954003e-38),
        Td(0.0046342095585259644, 3.376622846764076e-19, -1.751194575436485e-35),
        Td(0.006651354806407355, -1.308153522351247e-19, -6.979843931311522e-36),
        Td(0.008247186741523712, 9.818618083381806e-20, 6.716247388541267e-37),
        Td(0.009055158099543737, 3.473723495670192e-19, -2.370117764051219e-35),
        Td(0.008960970203030596, 1.1923340687383288e-19, -4.262311182164446e-36),
        Td(0.00809874016140671, 3.2498870802374476e-19, 2.1662174838613986e-35),
        Td(0.006753297504884999, -4.191002557658718e-19, 1.7350386346462934e-35),
        Td(0.005238047522205196, 3.7594204379062003e-19, -2.0023262241011805e-35),
        Td(0.003803940535088978, 1.547034987277516e-19, -6.82028540280996e-36),
        Td(0.002600568625036943, 2.5616722915500792e-20, 4.033007363226273e-37),
        Td(0.0016813305781737495, 6.014217443778505e-20, 2.8640141340189283e-36),
        Td(0.0010319803025753474, -1.0503683808925442e-19, -5.6298988795702044e-36),
        Td(0.0006033521328736414, -4.447971862958752e-20, 2.3333464571215152e-36),
        Td(0.00033698378046521807, -1.4104966527846483e-20, 1.2081591310262371e-36),
        Td(0.00018025530252580043, -6.636109875130604e-21, 1.8797209327420018e-38),
        Td(9.255114026955967e-05, 4.9199414997120436e-21, 3.147593350625177e-37),
        Td(4.5704257556999404e-05, -2.8076187213788715e-21, 1.3365703406735105e-37),
        Td(2.1746468733685124e-05, 3.6209757962156738e-22, 2.159732563858647e-38),
        Td(9.985669493074811e-06, 9.270911361201084e-23, -1.7964662055519495e-40),
        Td(4.431546222525503e-06, -4.069819159626212e-22, -2.1936791288989193e-38),
        Td(1.903266162606314e-06, 3.5604530132931533e-23, 9.936810562692351e-40),
        Td(7.920217483527115e-07, 2.5101342388880922e-23, 8.688119188295722e-40),
        Td(3.197070180984151e-07, -2.0990652126007694e-23, -3.1329899766870463e-43),
        Td(1.2531154130170944e-07, -2.889581896549032e-24, -9.358842703744488e-41),
        Td(4.77382869649288e-08, 2.7140796329975972e-24, 1.0007483208961448e-40),
        Td(1.7691428875945458e-08, 1.2332997361546268e-24, -2.0027773646326022e-41),
        Td(6.3831707213390204e-09, 8.515362271671554e-26, 3.3290886674239084e-42),
        Td(2.2439909259787483e-09, -1.9130230629601354e-26, -8.259881485012233e-43),
        Td(7.691823581913943e-10, -3.111802102140159e-26, 8.34428890373891e-43),
        Td(2.5724952181022676e-10, -1.526637073840047e-26, -1.3906301770687151e-42),
        Td(8.399880918280392e-11, -4.06938418734475e-27, 1.842940978529976e-43),
        Td(2.6794496773485003e-11, 1.4217994720576394e-27, 3.1154094847596213e-44),
        Td(8.35446062562317e-12, -1.1848391627876036e-28, -6.680753774463862e-45),
        Td(2.5475633635529767e-12, 1.2253888270777442e-28, -1.090630968454058e-44),
        Td(7.601282619064118e-13, -3.204794570187992e-29, 1.2339358355631103e-45),
        Td(2.2203155127829137e-13, -7.95003970648627e-30, 1.0768755257376938e-46),
        Td(6.351978185494857e-14, -3.238860216047606e-30, 3.4550379107186315e-46),
        Td(1.7805782848663842e-14, 2.309538253855308e-31, -9.492231996621704e-48),
        Td(4.8927564867023e-15, -2.414365177972422e-31, -7.453315197128616e-48),
        Td(1.3184428057052186e-15, -1.2402694023120808e-32, 7.78071373308995e-49),
        Td(3.4853905460085607e-16, 1.9401310044294943e-32, -9.623654936084982e-49),
        Td(9.042415323643947e-17, 2.3286142219539493e-33, 2.83812737461255e-50),
        Td(2.3031076351485805e-17, 7.523568643925314e-34, 5.954923159259018e-51),
        Td(5.760878306734392e-18, -1.8246736175583383e-34, 2.2857069410108314e-51),
        Td(1.4156310824762754e-18, -7.841900385150718e-35, -8.551405281747822e-52),
        Td(3.4184979818495824e-19, -1.5798076520396377e-35, -5.187412354067941e-52),
        Td(8.114772435358329e-20, -1.4204247806997613e-37, 2.979649645916102e-54),
        Td(1.89408891829286e-20, -1.1491415866656109e-36, -2.7657861747349966e-53),
        Td(4.348406734003554e-21, -4.061905923186522e-38, 8.873132933132988e-55),
        Td(9.821646851449531e-22, 9.092390028655877e-38, 4.3277333201644207e-54),
        Td(2.1831191285029578e-22, -1.0302031820057329e-38, -4.7695541314736516e-55),
        Td(4.776616382113424e-23, -7.66073707318312e-40, 2.358261075677934e-56),
        Td(1.0290118421970581e-23, 5.653881235780588e-40, 1.9435249775531747e-56),
        Td(2.1831387676636255e-24, 1.4451886119488334e-40, -4.5627720023218296e-57),
        Td(4.562511007848622e-25, -1.5148203569390814e-41, -8.139062799992746e-59),
        Td(9.394760373719746e-26, 1.93178513139349e-42, -5.8763482664980535e-59),
        Td(1.9064321189823257e-26, -4.283355463427597e-43, -3.4152044802763184e-59),
        Td(3.8133152468698625e-27, 3.962012745247122e-44, -8.675260138666574e-61),
        Td(7.52002010453577e-28, 1.3007643749118083e-44, -1.1519751599946514e-60),
        Td(1.4623686870431314e-28, -6.118417111251467e-45, 2.0008986057338238e-61),
        Td(2.804791387383232e-29, 3.8433341983231247e-47, 3.65106329484753e-64),
        Td(5.3067906103292285e-30, 2.962023879130758e-46, 1.8404256942178887e-62),
        Td(9.906738509089162e-31, -8.054461632040781e-47, -4.7973630735554227e-63),
        Td(1.8250481579814388e-31, -5.946465047335533e-48, -4.683773981014055e-64),
        Td(3.3184731376146384e-32, 2.5746238485047266e-48, -8.73409196477987e-66),
        Td(5.9565683577146525e-33, -2.6456968258350678e-49, 1.7602837339617017e-65),
        Td(1.0556486688135065e-33, -7.909867598728927e-52, -3.258652662272267e-68),
        Td(1.8474722121357993e-34, -8.204266789321924e-51, -2.603265164590763e-67),
        Td(3.193299830055431e-35, -5.724385206537562e-54, -1.7829883833355187e-70),
        Td(5.452191561969025e-36, 2.300155682382167e-52, 2.689877921439994e-69),
        Td(9.196802759330433e-37, 1.5626843837264045e-54, 7.577749244541784e-71),
        Td(1.5328517967188918e-37, 3.487205316825411e-54, -2.8315668267101683e-70),
        Td(2.5247748602227407e-38, 1.788348822334719e-54, -1.1745481184623466e-71),
        Td(4.1102151677471724e-39, 2.3121914183722647e-55, 8.007572283555544e-72),
        Td(6.6143121089024366e-40, 1.914119219921251e-56, -9.75217602180523e-73),
        Td(1.052302255448117e-40, -5.120773931002191e-57, -1.3648430761598593e-73),
        Td(1.655343657107115e-41, 9.609000875366301e-58, 5.431336715346598e-74),
        Td(2.5750317433825693e-42, -6.033433489144108e-59, -9.153515010871727e-76),
        Td(3.961662158048167e-43, 2.0147756606654934e-59, 3.617173190986977e-76),
        Td(6.028721514524648e-44, -2.2188983841268017e-60, 1.213038674293786e-76),
        Td(9.075641022076089e-45, 1.7196612389983397e-61, -6.392509938988436e-78),
        Td(1.3517113468766252e-45, -5.006012687057064e-62, 3.737322121192437e-79),
        Td(1.9920230928911176e-46, 1.2270108199592144e-63, -5.990304114872469e-80),
        Td(2.9050706589983917e-47, -1.7484234754436148e-63, -1.0531545978680491e-79),
        Td(4.192934859346958e-48, 2.1914488774606315e-64, -1.556360293023434e-80),
        Td(5.989972201452214e-49, -1.1711795116536945e-67, 4.077453427882693e-85),
        Td(8.47075317017498e-50, -3.897618884867246e-66, -3.480411014810028e-83),
        Td(1.185916513140754e-50, 3.2994178176734674e-67, 2.5930983368744996e-83),
        Td(1.6438588788534173e-51, 3.6733211343134716e-68, 3.663735970691141e-85),
        Td(2.2562949521228036e-52, 5.738790403594916e-69, 4.4650564216938517e-85),
        Td(3.0668314109714978e-53, -1.5189676304207122e-70, -1.4988908468151972e-86),
        Td(4.128455258120607e-54, 1.3594913222911521e-70, -2.4707205563979782e-89),
        Td(5.504642048507546e-55, -2.4898932095516173e-71, -8.764159826184357e-88),
        Td(7.270324838802649e-56, 1.7136444837928194e-72, 2.298189724127941e-89),
        Td(9.512626569433841e-57, 1.6249946374038033e-73, -2.7814036383778943e-90),
        Td(1.2331245096266084e-57, 5.8533667501268774e-74, -1.0966388292031085e-91),
        Td(1.5838370889081818e-58, 8.038188700329681e-76, 3.492298146416248e-92),
        Td(2.0158014431017537e-59, -6.931910903160026e-76, -5.315952038396716e-92),
        Td(2.5424625453255504e-60, -2.201861281330511e-76, 1.3263414800526294e-92),
        Td(3.178090093349076e-61, 1.6179209144833333e-77, 1.7292886135898438e-94),
        Td(3.937470441296054e-62, 1.9218469363066386e-78, 6.265817102833296e-95),
        Td(4.8355056092455403e-63, -1.1081035440363464e-79, 7.185549104538921e-96),
        Td(5.886720091647326e-64, -2.0920531317913173e-80, -1.212600603168883e-96),
        Td(7.1046818985258106e-65, -8.692547483778357e-82, 4.160138068222101e-99),
        Td(8.501350659648858e-66, -4.960877526640852e-83, -1.190525883013617e-99),
        Td(1.0086372340701905e-66, 1.4256395308260933e-83, -3.8358816655502306e-100),
        Td(1.1866346710821138e-67, -4.425472615896373e-84, 2.943650847214517e-100),
        Td(1.3844099646902593e-68, -6.425685376683845e-85, 1.7368908065541573e-101),
        Td(1.6017997118482992e-69, 1.0281448396679951e-85, 1.6509658308665999e-102),
        Td(1.8381340741422933e-70, -5.696199862544008e-87, -3.3766743832952963e-103),
        Td(2.092188565946431e-71, -1.270460598303857e-87, 4.0456962378108986e-104),
        Td(2.3621519866313745e-72, -1.3374891843861367e-88, 5.83502405981483e-105),
        Td(2.645613973369545e-73, 8.648866214017184e-90, 3.990332072340892e-106),
        Td(2.939574947325143e-74, -2.0739324908192256e-91, -6.230727798777188e-108),
        Td(3.240480275558173e-75, -1.3882893296583468e-91, -7.727740288062904e-108),
        Td(3.544279317512476e-76, -3.777430201560276e-93, -8.23461845449663e-110),
        Td(3.8465087316618574e-77, -1.570682147385001e-94, 2.538763659224013e-111),
        Td(4.1423980635353645e-78, -9.835624069682534e-95, 5.921272202016769e-111),
        Td(4.4269943097852766e-79, -1.2823215292569845e-95, -2.7057538564391303e-112),
        Td(4.695300946331224e-80, -8.966067109794317e-98, -3.3177461247152705e-114),
        Td(4.942425909874776e-81, -2.6873165042795644e-97, -1.5819613590334565e-114),
        Td(5.1637323076188355e-82, 1.6287873411055928e-99, -5.693974393953915e-116),
        Td(5.354985258004651e-83, 2.471774549043112e-99, -1.7060669782032185e-115),
        Td(5.512488270386781e-84, 1.3480682757096175e-100, 4.949321498998854e-117),
        Td(5.633202961725453e-85, -1.873783556927503e-101, -8.848992485713025e-118),
        Td(5.7148466637214684e-86, -1.6339062701691048e-102, -2.677570774527538e-119),
        Td(5.755963548070687e-87, -2.3291750218184297e-103, 2.1639612484419737e-119),
        Td(5.755966221614001e-88, 2.2009721846465224e-104, -1.359800624780735e-120),
        Td(5.715146230815208e-89, 3.850375042981102e-106, -6.0373764940412035e-124),
        Td(5.634653469621544e-90, 2.2582245130147946e-107, -9.175586239134704e-124),
        Td(5.516446007101347e-91, -4.266182636471259e-107, -1.4650224310009428e-125),
        Td(5.3632132470608274e-92, 4.163574367628004e-109, 2.1127772011700382e-125),
    ],
    &[
        Td(7.720355213844797e-06, -3.168231877490159e-22, -1.3825637966073495e-38),
        Td(5.2751128597482764e-05, 3.163342798429528e-22, 3.539638336367359e-39),
        Td(0.000189737492526121, -7.139127404374382e-21, -2.0297866764639138e-37),
        Td(0.0004761262400151289, -1.7155117074825563e-20, -8.49045312967157e-37),
        Td(0.0009331739993574226, 1.1382955958854754e-20, 6.328229509314326e-37),
        Td(0.0015175391895136542, 5.342296425828962e-20, -1.2720742091132176e-36),
        Td(0.002125682391002296, 4.444845585350843e-20, 2.6532172062294458e-36),
        Td(0.002630305595130187, 1.4666390235256421e-19, 1.0927824948680714e-35),
        Td(0.0029276935341804506, 3.596107701089069e-20, -6.007515522200563e-37),
        Td(0.0029712815033994056, -1.9490162161106527e-19, 3.765352575913842e-36),
        Td(0.0027785536725904118, 2.6211322015796832e-20, 3.771121292253858e-37),
        Td(0.002414204639210803, 1.1048511188278372e-19, -1.0450502107184759e-35),
        Td(0.0019622433041786296, 1.0087663844156201e-19, -5.08482709609029e-36),
        Td(0.0015003369734795042, 5.549525159288448e-20, 5.767954004166903e-36),
        Td(0.0010842388369935016, -5.568308268113017e-20, 2.0623022374171316e-36),
        Td(0.0007435303254169038, 3.9148878748850395e-20, -1.3948647869614982e-37),
        Td(0.0004855166953161516, -1.0018954701521078e-20, -4.716672897982576e-37),
        Td(0.0003027883366483688, 4.2206835859538036e-21, 2.2831790465625348e-37),
        Td(0.00018081755963392178, 9.358991531036586e-21, 4.817518739868836e-37),
        Td(0.00010363644370650257, -2.952109107296697e-21, 4.04412929786968e-39),
        Td(5.712780392048865e-05, 1.7602791962649996e-21, 1.251132159642943e-37),
        Td(3.0342019929295205e-05, 7.68771456192864e-22, 1.9007034607126507e-38),
        Td(1.5553290797159595e-05, 1.6607663557876627e-22, -3.8174147095763966e-39),
        Td(7.706041750841224e-06, 8.112469232260083e-22, -1.0367802272840995e-38),
        Td(3.695413046810332e-06, 1.622464726742767e-22, 9.931552584120785e-39),
        Td(1.717343361157669e-06, -7.039409205865014e-23, -4.083821687537463e-39),
        Td(7.742993559410506e-07, -1.1635998132987633e-24, -7.825005514731448e-41),
        Td(3.3905798668387356e-07, -1.2566279180134961e-23, 8.309834876045165e-41),
        Td(1.4433555128325424e-07, -2.5292002242034164e-24, 4.658938672077059e-41),
        Td(5.978565900691336e-08, 2.5998339601382665e-25, -2.917347621095333e-42),
        Td(2.411613813407035e-08, 8.75759238474817e-25, 8.202440320769248e-41),
        Td(9.480771352551116e-09, 2.982238224704772e-26, 1.1893726993628577e-42),
        Td(3.6351376794478966e-09, 1.7972941349166292e-25, -1.0242233666353987e-41),
        Td(1.3603028914870112e-09, -9.974268167873288e-26, -5.51803340962002e-42),
        Td(4.971258078776318e-10, -2.0988906095647083e-26, -1.0662589651984674e-42),
        Td(1.7753134878896583e-10, -3.0911371145765008e-27, 4.4631066761470465e-44),
        Td(6.198822524146857e-11, 6.019670220360094e-27, 2.4854880793391665e-43),
        Td(2.1173987010739018e-11, 7.408993093979e-29, -2.252454622702e-45),
        Td(7.079081916159472e-12, -8.233161659073133e-29, 7.544457988701687e-46),
        Td(2.3176206951804826e-12, 4.738550784304471e-30, 2.326196184282615e-46),
        Td(7.433593332798259e-13, 2.3415310425901167e-29, 1.1238629097704695e-45),
        Td(2.336880876970765e-13, -2.41200874704334e-29, -2.580982445177389e-47),
        Td(7.203394060177625e-14, -2.0756299724602606e-30, 4.836978681216282e-47),
        Td(2.178080359817056e-14, 1.0281079822400769e-30, -7.009421389862376e-47),
        Td(6.462677222721264e-15, -3.588906961730651e-31, -6.003721586311774e-48),
        Td(1.8823983447818865e-15, -1.689605482885401e-31, 3.546339238228591e-48),
        Td(5.384224801953124e-16, -3.3977723202167306e-32, 1.8175311619621203e-48),
        Td(1.5128413009785377e-16, 7.219395205495836e-33, 2.901589541792703e-49),
        Td(4.1769791844522075e-17, 2.429741263350551e-33, -9.701281891011077e-50),
        Td(1.133613061250907e-17, -5.012682503397656e-34, -1.875388492159484e-50),
        Td(3.025037491376089e-18, 1.2789935838665843e-34, 3.8357793593525934e-51),
        Td(7.939353369514596e-19, 4.129751543725455e-35, -1.1094002234790298e-51),
        Td(2.0499749406045255e-19, 9.9002743247004e-36, -3.3285570668662553e-52),
        Td(5.208796790146297e-20, -3.2344282938439485e-38, 1.3818264865603816e-54),
        Td(1.3027591807857691e-20, 4.6718456968686936e-38, 1.9097929607016813e-54),
        Td(3.2080224851278853e-21, -9.767416188486437e-38, 8.620340111772943e-54),
        Td(7.779690370058829e-22, 3.6833799034332755e-39, 3.0784324325979017e-57),
        Td(1.85840606527809e-22, 9.07178414075514e-39, 5.120850745320068e-56),
        Td(4.373920208927774e-23, 8.952124438738792e-40, 4.199285445327021e-56),
        Td(1.0144918152178453e-23, 4.837452951926345e-41, 1.2049276801287001e-57),
        Td(2.319350088899553e-24, 9.353295389896972e-41, -7.033512810291279e-57),
        Td(5.227740257640109e-25, -3.5125623562597563e-41, 2.4164035493430063e-57),
        Td(1.1619270777027043e-25, -1.5106011245785195e-42, -1.2260221271782526e-58),
        Td(2.547098030201874e-26, 1.2070345955534307e-42, 8.789328158674065e-60),
        Td(5.508035247562722e-27, -3.4914677389594147e-43, 1.2027220162845219e-59),
        Td(1.1752008218734537e-27, 6.32311125868469e-44, -3.4282563463488584e-60),
        Td(2.47439860026381e-28, 1.6440558543060098e-44, -1.2376947010775201e-60),
        Td(5.142155608044692e-29, 4.7359375110786556e-45, -7.208488017512496e-62),
        Td(1.0549029800162063e-29, -2.194362607863561e-46, -9.021993092028592e-63),
        Td(2.1366993676487108e-30, 1.0959730572168118e-46, -5.494324243137051e-63),
        Td(4.2737382615239945e-31, -1.0556049012364361e-47, -1.2694799715256347e-64),
        Td(8.442561677887879e-32, -4.520093839423256e-48, -2.9883059634775225e-64),
        Td(1.647437334282642e-32, 5.792083674106299e-49, 2.991949453095901e-65),
        Td(3.175972873412117e-33, 2.5873703973824845e-49, 1.160380958005782e-65),
        Td(6.049802316295256e-34, -3.933629731816619e-51, 3.5351945927575985e-68),
        Td(1.1388430665381443e-34, -4.8565188745769686e-51, -2.7125916477867455e-67),
        Td(2.118874305759859e-35, 1.2712002034999466e-51, -3.0361650563278134e-68),
        Td(3.8969427467391486e-36, -2.6762200378101744e-52, -1.7367020376577996e-68),
        Td(7.085620961985627e-37, -1.7215516921280128e-53, 1.047398444488574e-69),
        Td(1.273864095243017e-37, -3.8453640666520326e-54, 1.6883642013545792e-70),
        Td(2.2647200589148195e-38, 4.172765538972684e-55, 1.4354067227704502e-71),
        Td(3.982042959688283e-39, -4.243324372078188e-56, -2.9297045601784937e-72),
        Td(6.9254801858102e-40, -1.542615209974829e-56, -5.4358116555422414e-73),
        Td(1.1915102518873082e-40, -9.776452242895794e-57, 5.073773035365149e-73),
        Td(2.0281492801128808e-41, 1.1830998298347051e-57, -5.295496521861612e-74),
        Td(3.4159029422878525e-42, -2.3701673624676826e-58, -1.5836383796889183e-74),
        Td(5.6932832222560555e-43, -1.3588641584792414e-59, 1.095770280623658e-75),
        Td(9.391152769214373e-44, 4.2473437434712396e-61, -1.4382443839045663e-77),
        Td(1.5332751122967535e-44, -2.5102644191723167e-61, 9.0002624808644e-78),
        Td(2.4780587837943056e-45, -4.60252900297006e-62, 2.7578953738367484e-78),
        Td(3.9649509408974264e-46, -2.2760125862421383e-62, 2.0870837420634122e-78),
        Td(6.281193897629404e-47, 3.529545750943501e-63, -1.06511750113396e-79),
        Td(9.852974603559605e-48, 3.543088286281527e-64, 1.9439087504325398e-80),
        Td(1.530576661265198e-48, 4.4022424700538715e-65, 3.38715747283056e-81),
        Td(2.3547583163149905e-49, -1.1263268858429543e-65, -9.526032158583339e-82),
        Td(3.5882385192550868e-50, 1.3310260693518815e-66, -1.0617639600227578e-82),
        Td(5.416258700859322e-51, -2.3557028435549248e-67, -1.4539204542357792e-83),
        Td(8.099147412727369e-52, -5.468736744623764e-68, -2.862889379430866e-84),
        Td(1.199883197332845e-52, 2.690120090353917e-69, -8.104495270056144e-87),
        Td(1.761309423554007e-53, 1.511700360458207e-70, -7.295902361910126e-87),
        Td(2.5619222044479835e-54, 9.811348125795597e-71, 5.335941624417992e-87),
        Td(3.692884450294726e-55, 4.0106003001969846e-73, 1.2808231447325894e-89),
        Td(5.275580650743757e-56, -1.3720314780808172e-72, 6.35356121125168e-89),
        Td(7.469890201298351e-57, 1.524498254866974e-73, -8.80413597505317e-90),
        Td(1.048411072695948e-57, -6.564105875235263e-74, -1.2752546079702235e-91),
        Td(1.458665931463283e-58, -5.2488007101366004e-76, 1.0257202377879195e-92),
        Td(2.011962079576446e-59, -4.489895634929206e-76, 1.7140072785595952e-92),
        Td(2.751412712350988e-60, 1.9619478707597796e-76, -1.4341384514733374e-92),
        Td(3.730743758440714e-61, 1.8296046936005055e-77, 2.687461082013975e-94),
        Td(5.0161444654943386e-62, -3.2717036056686433e-78, 1.2447441405260445e-94),
        Td(6.688215541992955e-63, -1.030332415795784e-79, -1.4214336057005174e-96),
        Td(8.843949696311402e-64, -6.388196511749844e-81, 2.423120844148533e-97),
        Td(1.1598657259698018e-64, 7.281263920285208e-81, 2.897456574575718e-97),
        Td(1.5087726440137441e-65, 6.51152888078351e-82, 2.118758037421975e-98),
        Td(1.946808502237608e-66, -9.08121216182892e-83, 3.228166956389311e-99),
        Td(2.491920975669154e-67, 4.601761900043163e-84, -9.439967672154272e-101),
        Td(3.1643513317344298e-68, -1.7555032068444653e-84, 6.343089369128511e-102),
        Td(3.9865928814764884e-69, 2.3554244401402754e-85, 1.399213436138768e-101),
        Td(4.983251072546969e-70, -1.152698759380433e-86, -5.097353754941e-103),
        Td(6.180788094776524e-71, 1.482565169379065e-87, -6.0578855344877e-104),
        Td(7.607137134816217e-72, -3.5198853407509744e-88, -5.1272207193321724e-105),
        Td(9.291175091290902e-73, 3.998707173515046e-89, -9.07524560244168e-106),
        Td(1.1262047694486147e-73, -5.588436779884874e-90, 5.461712114523642e-107),
        Td(1.3548347513393524e-74, -2.4067616537633725e-91, 1.2221264003235229e-107),
        Td(1.617715311163952e-75, 1.0566792827364565e-91, -1.7890632459170333e-108),
        Td(1.9172946343449353e-76, 1.0978570082734838e-92, 5.986232213101957e-109),
        Td(2.255643405146166e-77, 3.9112672584821703e-94, -2.2435089280473637e-111),
        Td(2.6343309721720966e-78, -1.829862649033083e-94, 1.7478501902020587e-111),
        Td(3.0542999365074257e-79, -2.53787654474712e-95, -2.8717661312175553e-112),
        Td(3.515744337670817e-80, 3.3626699018226316e-96, -2.0434907225423898e-112),
        Td(4.0179971719752484e-81, 1.2316708557861974e-97, -7.474911634326445e-114),
        Td(4.559433287321281e-82, -1.6152588878278957e-98, -1.3804793570326504e-114),
        Td(5.1373937065978934e-83, 1.7529648473463256e-99, -2.93669693199685e-116),
        Td(5.748137102398595e-84, -3.1418468540044226e-100, -5.967330596687524e-117),
        Td(6.386823461757338e-85, -5.402399912821612e-101, 2.9761501425279627e-117),
        Td(7.047533946848783e-86, 4.514091800659035e-102, 3.8788302413739156e-118),
        Td(7.72332960630164e-87, 3.3327824726623403e-103, -1.9477836068689102e-119),
        Td(8.406349976505084e-88, 3.53726293556927e-104, 1.089530570417925e-121),
        Td(9.087950809869393e-89, -4.804515418573133e-105, 2.7951198552966143e-121),
        Td(9.758878272487588e-90, -3.4274949176229935e-106, 2.3124242350613523e-122),
        Td(1.0409475074566553e-90, 5.719949889896604e-107, -1.2757040017266681e-123),
        Td(1.1029912246271807e-91, 4.407776854110538e-108, -3.628661416683182e-124),
        Td(1.1610438759676962e-92, -8.301741711785112e-109, -2.384548860186895e-125),
        Td(1.2141640024189283e-93, -5.564564733270405e-110, -9.37148832529692e-127),
        Td(1.2614695529901073e-94, 3.1255047875936135e-111, -1.0832119987869071e-128),
    ],
    &[
        Td(8.018631879308963e-07, -1.400992766374116e-23, -9.378322734795098e-41),
        Td(6.231695650912231e-06, -7.964128712765461e-23, -2.953392647514104e-39),
        Td(2.5346183352639516e-05, -2.454094824433939e-22, 1.469850472910882e-38),
        Td(7.158973008107666e-05, -5.250120973748267e-21, -1.7913643356345348e-37),
        Td(0.0001573358357201221, 2.404151075702572e-21, 7.429835371333033e-38),
        Td(0.0002860243522872686, -2.592635839678426e-20, -1.1522391883505159e-36),
        Td(0.00044673754340117486, -1.8292125493131647e-21, -1.2979218095978535e-37),
        Td(0.000615076469548836, 9.760796150071021e-21, 3.848029793572791e-37),
        Td(0.0007604057870232095, 3.94428489986944e-20, -8.218025974405815e-37),
        Td(0.0008558787307382447, 4.8573382996628786e-20, 2.676121903738397e-36),
        Td(0.0008865242093719777, -7.084822452122917e-22, 4.2607265978442844e-38),
        Td(0.0008522964116678743, -2.1444915576366687e-20, 2.1505507077378565e-37),
        Td(0.0007658243036964097, 2.9393708805270105e-20, 1.0291868842309584e-36),
        Td(0.0006468485961669651, -3.136710391123214e-20, 5.21478367124182e-38),
        Td(0.0005160696189162635, -2.9233560971989e-20, -2.8511577323148476e-36),
        Td(0.000390508377346323, -7.392650115614318e-21, 5.504921414376623e-37),
        Td(0.00028125727656018044, -8.211061314375833e-21, 4.275072869741897e-37),
        Td(0.00019340240443598374, -7.445795356817124e-21, -8.974231874273832e-38),
        Td(0.0001273130311449118, -5.162960275744274e-21, -2.865957284791489e-37),
        Td(8.042074682683568e-05, -8.60373310704646e-22, 5.087530411472745e-39),
        Td(4.884998533751441e-05, 1.8725323995444244e-21, 1.2201980953023706e-37),
        Td(2.8587880854307252e-05, -1.2504547091603352e-22, 7.662267940725585e-39),
        Td(1.614575619257012e-05, -4.202747472720651e-22, -1.3928203270808162e-38),
        Td(8.813750311131217e-06, -6.205934575577994e-22, -3.566536990981952e-38),
        Td(4.656879366489581e-06, -2.3745229083262687e-22, -1.034012954626627e-38),
        Td(2.3845916582637284e-06, 1.0060604421408582e-22, -3.156807433470448e-39),
        Td(1.1847435292214537e-06, -9.074019136211929e-23, 2.015442432064776e-39),
        Td(5.717309513918983e-07, 3.572621880666589e-23, -1.3867139093305341e-39),
        Td(2.6825377525916346e-07, -2.3583313007945378e-23, -1.5791629732871691e-41),
        Td(1.2248547248235688e-07, -5.2019059882873785e-24, 1.5254674580759498e-40),
        Td(5.447249953783726e-08, 2.6332588483453438e-24, 1.6714739307204631e-40),
        Td(2.3613913171909785e-08, 1.4512194566128731e-24, 7.39698283338607e-42),
        Td(9.985680944365068e-09, -4.965534510110611e-25, 3.39154260454509e-41),
        Td(4.1219910860217595e-09, -4.068598042828e-25, 4.953632613559863e-42),
        Td(1.6620269017034006e-09, -7.427286217218235e-26, -7.632095348975458e-43),
        Td(6.54991782909334e-10, -2.1603258942846272e-26, 9.601096137340001e-43),
        Td(2.52435433612601e-10, 1.2413917643912885e-26, -6.893820898099918e-43),
        Td(9.519570369659781e-11, -1.5430224056373224e-27, 5.801268155459734e-44),
        Td(3.5144721599084414e-11, 2.5929934355361935e-27, -1.031167988770655e-43),
        Td(1.270837623474511e-11, -2.3774660644265405e-28, -1.9290895582133006e-44),
        Td(4.503062311359054e-12, -2.801357310957353e-28, 1.9511959247428355e-44),
        Td(1.5642445236088559e-12, 6.489164256853063e-29, -5.449227215360622e-45),
        Td(5.329198081452974e-13, -1.0665730331847847e-29, 1.8483775558079606e-46),
        Td(1.7813650339229416e-13, -9.98338676635171e-30, 2.0768829880794867e-46),
        Td(5.844445589533164e-14, 4.442814499848639e-30, -2.634377855814678e-46),
        Td(1.8827440926804415e-14, -8.883004455215753e-31, 3.54155646625927e-47),
        Td(5.957284471079121e-15, -7.446883690782146e-32, 9.898879773860432e-49),
        Td(1.8520796580944978e-15, -1.7912424979978898e-33, -1.514439115630613e-49),
        Td(5.659324515818462e-16, -1.271221709797495e-32, -3.0161308576203102e-49),
        Td(1.7001881821093983e-16, 1.1696613189118157e-32, -3.5423352333331517e-50),
        Td(5.023258768201508e-17, -6.414470805357877e-34, 1.1768714150528912e-50),
        Td(1.4600043521884517e-17, 9.501837518496484e-34, 9.549437731980989e-51),
        Td(4.17563122617983e-18, -2.2865709298535335e-34, -9.65001386086107e-51),
        Td(1.1754511598508527e-18, -2.1320365323564565e-35, -1.2168884044522652e-51),
        Td(3.257711083233989e-19, 2.19475041250729e-35, 6.322225152450532e-53),
        Td(8.891055689198826e-20, 5.419655443676395e-36, -1.5582664599962289e-53),
        Td(2.3901797503128104e-20, -8.124309475866704e-37, 7.340558135776288e-53),
        Td(6.330595259465197e-21, 3.541982463893471e-37, 1.0368516935393895e-53),
        Td(1.6523131487504214e-21, 4.430872195548056e-38, -2.9660622102353794e-55),
        Td(4.250774025589164e-22, -3.946983084333454e-39, -1.7676541114774398e-55),
        Td(1.0781089573706008e-22, -1.1981676753167802e-39, 4.4485492842566565e-56),
        Td(2.696277848016085e-23, -2.8540646637576937e-39, -8.416870999705022e-56),
        Td(6.650583384863655e-24, 4.655757150858337e-40, 1.3322545754669064e-56),
        Td(1.618196337701798e-24, -2.421082666001701e-41, -2.3072556141253748e-57),
        Td(3.8847219402254413e-25, -2.0694998379738304e-41, 9.053639524069567e-58),
        Td(9.202896268464361e-26, 2.3906283122589693e-42, 4.791995618005592e-59),
        Td(2.1517976031201837e-26, 1.2094579604600985e-42, -2.501681003289694e-59),
        Td(4.9666662912584e-27, 4.4149441606622614e-46, -7.108671808151278e-63),
        Td(1.1318466494142478e-27, -3.990518455703118e-44, -1.282462251949972e-60),
        Td(2.5470631992217644e-28, -2.6319144554311907e-45, 8.706474596565967e-62),
        Td(5.660959227008253e-29, 3.612830845089931e-45, -1.177523538402362e-61),
        Td(1.2428119157049413e-29, 2.0178374712168883e-46, -1.7388959220837862e-62),
        Td(2.6955729344489997e-30, -1.8213573558584095e-47, -5.6545349189680085e-64),
        Td(5.776844395873655e-31, -3.335061074794022e-47, 1.7066493609486566e-63),
        Td(1.2234499596473432e-31, -7.827626028027885e-48, 2.4262249579577943e-64),
        Td(2.5609333324634e-32, 2.711116874590075e-48, 2.239962340560618e-65),
        Td(5.29890312173875e-33, 8.8876024673387e-50, -2.082688930039193e-66),
        Td(1.0839445612926173e-33, 2.1216591777993388e-50, -1.4436108975954902e-67),
        Td(2.192390700899872e-34, -1.1997770307227572e-50, 5.675860198199868e-67),
        Td(4.385041821718789e-35, -2.1814853642494042e-51, 1.2572610703377434e-67),
        Td(8.674177646750182e-36, 5.152570573812944e-52, 3.2406087277964737e-68),
        Td(1.6972051711467335e-36, 1.1251776638432804e-52, -5.931516600611736e-69),
        Td(3.2850604197697317e-37, -9.384040613187528e-54, 5.4019209587364165e-70),
        Td(6.290798271432593e-38, -4.5105274659201e-54, 7.1866379907528265e-71),
        Td(1.1919851819464277e-38, -1.0262275802547928e-54, -5.6862029528271685e-71),
        Td(2.2350483746589612e-39, -9.894648464581998e-56, 2.6460200329824366e-72),
        Td(4.147641686780246e-40, 1.288915437463507e-56, 2.8694599645509793e-73),
        Td(7.61833465968056e-41, 1.414287504071021e-57, 1.4074563852996234e-73),
        Td(1.385187948778089e-41, -9.585615755773063e-58, -4.5925718298188614e-74),
        Td(2.493398046892394e-42, -9.729176356457417e-59, -4.899573730965203e-75),
        Td(4.44377740569305e-43, 2.867868755553574e-59, 1.8225248236807595e-76),
        Td(7.842118547520505e-44, -4.734458720103033e-60, -2.3656523106626826e-76),
        Td(1.3704927756227424e-44, -8.121811059026079e-61, 5.198090676127146e-77),
        Td(2.372047276777216e-45, 6.470489998421628e-62, -2.2990163334579657e-78),
        Td(4.066430793689744e-46, 2.2758093119481297e-62, -2.019720442238452e-78),
        Td(6.905360090545943e-47, -9.767569864436878e-64, -2.0784264261133285e-81),
        Td(1.161664923622823e-47, 1.477129441217891e-64, -3.344693215092383e-81),
        Td(1.9361321614818212e-48, 2.8208288634344004e-65, -1.994538377274627e-81),
        Td(3.1973190357084422e-49, -6.849630472097225e-66, -1.2979319930938079e-82),
        Td(5.232031961185067e-50, -2.1578116331544728e-66, 4.107801706074412e-83),
        Td(8.484459268872564e-51, 4.127816517292417e-67, 2.643033270638009e-84),
        Td(1.3635861888461083e-51, -2.610362084215522e-68, 1.5023479443771317e-84),
        Td(2.1721024790829266e-52, -7.079204487671711e-69, 1.3841037946150237e-86),
        Td(3.4296622866354345e-53, -1.5555992925909453e-69, 1.1067306179837109e-86),
        Td(5.368206006863408e-54, -1.3163785215862732e-70, -2.613405769797981e-87),
        Td(8.330031011782353e-55, 2.847796474398385e-71, -8.960675374700657e-89),
        Td(1.2815512704254364e-55, 6.282814430406311e-72, -3.641496835068653e-88),
        Td(1.9549201292352373e-56, 2.7194295943890407e-73, -4.581731419666112e-90),
        Td(2.9570381202621416e-57, -6.200785434590441e-74, 2.8791920455414855e-90),
        Td(4.435579653050106e-58, 4.515698025968032e-75, 1.3692950152159488e-91),
        Td(6.5984141291130745e-59, -9.927233086073176e-76, 4.8416087721537e-92),
        Td(9.735408024660876e-60, -9.805875815708258e-77, -6.719248864964141e-93),
        Td(1.424699720696814e-60, 1.3511618930832745e-76, -5.165543324333227e-93),
        Td(2.0681204485267895e-61, 1.1213905690735184e-78, 5.150902169306866e-95),
        Td(2.9781041464612777e-62, -2.134736543017718e-78, 4.304253247689482e-95),
        Td(4.2544487894755333e-63, 2.5853238657628303e-79, -4.863540310232873e-97),
        Td(6.029946372705107e-64, 2.76910813039889e-80, 1.441878330258416e-97),
        Td(8.479637035802082e-65, -6.340206303617764e-81, 2.7119912695110807e-97),
        Td(1.183208427777766e-65, -5.0091147981060946e-82, -1.7974653076736942e-98),
        Td(1.6382928210522803e-66, -8.678311669485314e-83, 4.9021381668801685e-99),
        Td(2.2510948182029343e-67, -1.5326828847930925e-83, -8.793692624537447e-100),
        Td(3.069681714768372e-68, -1.2427461115404911e-84, -3.007899082834384e-101),
        Td(4.1544652946085495e-69, 1.7151147617209585e-85, 1.3796353101726073e-101),
        Td(5.580636162682776e-70, -1.9823857079984488e-86, -8.068535750771206e-103),
        Td(7.44086215864796e-71, 3.492747212636101e-87, -8.391453039241496e-106),
        Td(9.84821724125965e-72, 2.6183060619009845e-88, 2.281955708458994e-105),
        Td(1.293928490848055e-72, 1.101522332635868e-88, -1.588009059678809e-105),
        Td(1.6877354341149245e-73, 1.3673995100250327e-89, 4.531519826342887e-106),
        Td(2.1855598656827908e-74, 7.365155749191543e-92, 6.23468941846123e-108),
        Td(2.8100093951063513e-75, -2.9742801855535426e-92, 6.022106596708402e-110),
        Td(3.587250661815462e-76, -2.2162793461430233e-92, 1.420489714327558e-108),
        Td(4.547224663182765e-77, -2.4000656070663127e-93, 1.8280833840906748e-109),
        Td(5.723785825962677e-78, -4.136577642819607e-94, 1.815664933301065e-110),
        Td(7.154739962249884e-79, -9.845781186120418e-96, 4.0468881645464116e-113),
        Td(8.881755132136118e-80, -7.27316199495365e-98, -6.04491924818063e-114),
        Td(1.0950119479138187e-80, 3.936384999227662e-97, 2.3312191301719982e-113),
        Td(1.3408321569591557e-81, 1.3430690054564005e-99, -7.366872537314062e-116),
        Td(1.6307431871749234e-82, 6.704351134035367e-99, 6.760536138306306e-116),
        Td(1.9700268907860276e-83, -1.1315131278785385e-99, -9.946785120788433e-116),
        Td(2.3640340367771076e-84, -7.853715735812794e-101, 4.761946412688757e-118),
        Td(2.818055803974645e-85, 1.1094825552668688e-101, -3.716547635726741e-118),
        Td(3.337173561974804e-86, -3.5949023338747616e-104, -2.9939574314713828e-120),
        Td(3.926088999313472e-87, 1.0924708816994673e-103, 7.922644785974857e-121),
        Td(4.588937899274282e-88, 7.7678115253817e-105, 1.0963665960699644e-122),
        Td(5.329092134547506e-89, 9.636972882796889e-106, -7.307040911595065e-122),
        Td(6.148955683858662e-90, -1.4581216169618672e-106, 1.2097380906111145e-122),
        Td(7.049761590361022e-91, 7.550201088999117e-108, -5.533102709523414e-124),
        Td(8.031377703378185e-92, -3.0557437172683646e-108, -2.499414344737658e-125),
        Td(9.0921296940751e-93, 9.941131358758631e-110, 1.4971850287114426e-126),
        Td(1.022865014122268e-93, -2.8256008114617477e-110, 1.6004266501553246e-126),
        Td(1.1435762387793816e-94, 4.631926276694329e-111, -2.174197943352005e-127),
        Td(1.2706407333431646e-95, 1.1359441239926205e-112, 4.356323647952583e-129),
        Td(1.4031620335525074e-96, 3.22345878641427e-113, 2.769553252434905e-129),
        Td(1.540056395262061e-97, -4.654936768496354e-114, -2.137931499307752e-130),
    ],
];

// Coefficients of x^0, x^1, x^2 in g_n(x), where
// V_n = sigma^(2n+2) gamma^(2n) L^(n+3) g_n(alpha*L), n=2..8.
const SINH_OU_TAYLOR: [[(f64, u64); 3]; 7] = [
    [(17.0, 240), (-239.0, 1440), (139.0, 630)],
    [(49.0, 2880), (-61.0, 1120), (1553.0, 16128)],
    [(43.0, 13440), (-281.0, 21504), (9337.0, 322560)],
    [(107.0, 215040), (-343.0, 138240), (407.0, 61440)],
    [(769.0, 11612160), (-15133.0, 38707200), (1489.0, 1216512)],
    [
        (1793.0, 232243200),
        (-67381.0, 1277337600),
        (1454153.0, 7664025600),
    ],
    [
        (4097.0, 5109350400),
        (-382079.0, 61312204800),
        (4040479.0, 159411732480),
    ],
];

fn sinh_ou_exponential_smile(
    jet: &mut SinhOuJet,
    a: SinhOuScale,
    s: SinhOuScale,
    g: SinhOuScale,
    length: SinhOuScale,
    order: usize,
) {
    let coefficients = SINH_OU_EXPONENTIALS[order];
    let powers = [2 * order + 2, 2 * order];
    let degree = order as i32 + 3;
    let one = SinhOuTdScale::from_dd(SinhOuScale::from(1.0));
    let factorial = (1..=order).fold(1_u64, |f, k| f * (2 * k) as u64);
    let a_td = SinhOuTdScale::from_dd(a);
    let inv_a = a_td.inv();
    let mut scale = one;
    for _ in 0..degree {
        scale = scale.mul(inv_a);
    }
    let reciprocal = scale.mul(inv_a).mul(inv_a);
    let factors = [a, s, g, length];
    sinh_ou_stationary_monomial(
        jet,
        factors,
        reciprocal,
        degree - 1,
        powers,
        true,
        (1.0, factorial),
    );
    sinh_ou_stationary_monomial(
        jet,
        factors,
        reciprocal,
        degree,
        powers,
        false,
        coefficients[0],
    );

    let x = a_td.mul(SinhOuTdScale::from_dd(length));
    let inv = a_td.m.inv();
    let inverse = Td1 {
        v: Td::from(1.0),
        d: inv.mul_f64(-f64::from(degree)),
        h: (inv * inv).mul_f64(f64::from(degree * (degree + 1))),
    };
    let x0 = a.mul(length).value();
    if -x0 * std::f64::consts::LOG2_E < -1_000_000.0 {
        return;
    }
    let decay = one.exponential(-x.wide());
    let mut transient = scale;
    for (m, &(num, den)) in coefficients.iter().enumerate().skip(1) {
        // Even wide upstream seeds cannot recover a million-bit exponent gap.
        if -(m as f64) * x0 * std::f64::consts::LOG2_E < -1_000_000.0 {
            continue;
        }
        transient = transient.mul(decay);
        let power = x.wide().mul_f64(-(m as f64));
        let slope = power * inv;
        jet.monomial(
            inverse
                * Td1 {
                    v: Td::from(1.0),
                    d: slope,
                    h: slope * slope,
                }
                * Td::from(num).div_f64(den as f64),
            s.m,
            g.m,
            powers,
            transient.shift(powers[0] as i64 * s.e + powers[1] as i64 * g.e),
        );
    }
}

fn sinh_ou_smile_order(
    jet: &mut SinhOuJet,
    a: SinhOuScale,
    s: SinhOuScale,
    g: SinhOuScale,
    length: SinhOuScale,
    order: usize,
) {
    let x0 = a.mul(length).value();
    if x0.abs() > 2.0 {
        let coord = jet.coords[0];
        jet.coords[0] = a.e;
        sinh_ou_exponential_smile(jet, a, s, g, length, order);
        jet.coords[0] = coord;
        return;
    }
    let powers = [2 * order + 2, 2 * order];
    let tiny = x0.abs() <= 2.0_f64.powi(-20);
    if tiny {
        let coefficients = match order {
            0 => [(1.0, 3), (-1.0, 4), (7.0, 60)],
            1 => [(5.0, 24), (-19.0, 60), (41.0, 144)],
            _ => SINH_OU_TAYLOR[order - 2],
        };
        for (k, (num, den)) in coefficients.into_iter().enumerate() {
            jet.rational_monomial(
                [a, s, g, length],
                [k, powers[0], powers[1], order + 3 + k],
                num,
                den,
            );
        }
        if a.m.0 == 0.0 {
            return;
        }
    }
    let coord = jet.coords[0];
    if tiny {
        jet.coords[0] = a.e;
    }
    let length_td = SinhOuTdScale::from_dd(length);
    let x = SinhOuTdScale::from_dd(a).mul(length_td);
    let mut f = sinh_ou_series(
        order,
        Td1 {
            v: x.wide(),
            d: length_td.shift(jet.coords[0]).wide(),
            h: Td::default(),
        },
        if tiny { 3 } else { 0 },
    );
    let mut scale = SinhOuTdScale::from_dd(SinhOuScale::from(1.0));
    for _ in 0..order + 3 {
        scale = scale.mul(length_td);
    }
    if tiny {
        // Keep alpha^3 outside the remainder: physical alpha may be subnormal.
        let an = Td1 {
            v: Td::from(a.m),
            d: Td::from(1.0),
            h: Td::default(),
        };
        f = f * an * an * an * Td::from(-1.0);
        scale = scale
            .mul(length_td)
            .mul(length_td)
            .mul(length_td)
            .shift(3 * a.e);
    }
    jet.monomial(
        f,
        s.m,
        g.m,
        powers,
        scale.shift(powers[0] as i64 * s.e + powers[1] as i64 * g.e),
    );
    jet.coords[0] = coord;
}

fn sinh_ou_phi1<R: SinhOuFloat>(z: SinhOuAlphaJet<R>) -> SinhOuAlphaJet<R> {
    if z.v.leading().abs() <= 2.0 {
        let mut p = SinhOuAlphaJet::from(1.0);
        for k in (2..=44).rev() {
            p = SinhOuAlphaJet::from(1.0) + z * p / f64::from(k);
        }
        p
    } else {
        (z.exp() - 1.0) * z.inv()
    }
}

fn sinh_ou_covariance_scale<R: SinhOuFloat>(
    a: SinhOuScale<R>,
    s: SinhOuScale<R>,
    g: SinhOuScale<R>,
    span: SinhOuScale<R>,
    fraction: f64,
) -> SinhOuScale<R> {
    if fraction == 0.0 || s.m.leading() == 0.0 || g.m.leading() == 0.0 {
        return SinhOuScale::default();
    }
    let z_scale = a.mul(span).times(R::from(-2.0 * fraction));
    let base = s.mul(s).mul(g).mul(g);
    // R::exp is zero here; do not materialize an overflowing negative
    // argument when the interval itself exceeds the binary64 exponent range.
    if z_scale.value() < -745.0 {
        return base.div(a).times(R::from(0.5));
    }
    let z = z_scale.wide();
    if z.leading().abs() <= 2.0 {
        base.mul(span).times(
            sinh_ou_phi1(SinhOuAlphaJet {
                v: z,
                ..SinhOuAlphaJet::from(0.0)
            })
            .v * fraction,
        )
    } else if z.leading() > 0.0 {
        base.div(a).times(((-z).exp() - 1.0) * 0.5).exponential(z)
    } else {
        base.div(a).times((R::from(1.0) - z.exp()) * 0.5)
    }
}

fn sinh_ou_scaled_remainder<R: SinhOuFloat>(z: SinhOuQuadJet<R>, shift: R) -> SinhOuQuadJet<R> {
    let zz = z.v;
    let e = (zz - shift).exp();
    let scale = (-shift).exp();
    let value = if zz.leading().abs() <= 0.5 {
        let mut p = R::from(1.0);
        for k in (3..=28).rev() {
            p = R::from(1.0) + zz * p / f64::from(k);
        }
        zz * zz * p * 0.5 * scale
    } else {
        e - (zz + 1.0) * scale
    };
    let slope = if zz.leading().abs() <= 0.5 {
        zz * sinh_ou_phi1(SinhOuAlphaJet {
            v: zz,
            ..SinhOuAlphaJet::from(0.0)
        })
        .v * scale
    } else {
        e - scale
    };
    z.map(SinhOuAlphaJet {
        v: value,
        d: slope,
        h: e,
    })
}

// E9(c*z)/c^9. The positive series leaves all powers of c outside the jet,
// so even the first retained remainder has ordinary-sized derivative lanes.
fn sinh_ou_e9<R: SinhOuFloat>(z: SinhOuQuadJet<R>, c: R) -> SinhOuQuadJet<R> {
    let cz = c * z.v;
    let mut p = [R::from(1.0); 3];
    // Bound the slowest (second-derivative) Horner tail below 3e-36.
    let mut k = if cz.leading().abs() <= 1.0 / 1024.0 {
        9
    } else if cz.leading().abs() <= 1.0 / 32.0 {
        14
    } else {
        22
    };
    while k > 0 {
        p[0] = R::from(1.0) + cz * p[0] / f64::from(9 + k);
        p[1] = R::from(1.0) + cz * p[1] / f64::from(8 + k);
        p[2] = R::from(1.0) + cz * p[2] / f64::from(7 + k);
        k -= 1;
    }
    let mut powers = [R::from(1.0); 10];
    for k in 1..=9 {
        powers[k] = powers[k - 1] * z.v / k as f64;
    }
    z.map(SinhOuAlphaJet {
        v: powers[9] * p[0],
        d: powers[8] * p[1],
        h: powers[7] * p[2],
    })
}

// Separable E9(c*(u+w))/c^9: E9(u)*exp(c*w), P8(c*u)*E9(w),
// and the eight positive cross-polynomials of total degree at least nine.
fn sinh_ou_e9_channels<R: SinhOuFloat>(
    z: SinhOuQuadJet<R>,
    c: R,
) -> ([SinhOuQuadJet<R>; 10], [SinhOuQuadJet<R>; 10]) {
    let mut coefficients = [R::from(1.0); 9];
    for k in 1..=8 {
        coefficients[k] = coefficients[k - 1] * z.v / k as f64;
    }
    let mut powers = [SinhOuAlphaJet::from(0.0); 9];
    powers[0].v = coefficients[0];
    powers[1] = SinhOuAlphaJet {
        v: coefficients[1],
        d: coefficients[0],
        h: R::default(),
    };
    let mut k = 2;
    while k <= 8 {
        powers[k] = SinhOuAlphaJet {
            v: coefficients[k],
            d: coefficients[k - 1],
            h: coefficients[k - 2],
        };
        k += 1;
    }
    let mut outer = [SinhOuQuadJet::default(); 10];
    let mut inner = outer;
    outer[0] = sinh_ou_e9(z, c);
    inner[0] = (z * c).exp();
    inner[1] = outer[0];
    // Each cross-polynomial is a suffix of the same reverse Horner pass.
    let mut polynomial = powers[8];
    for k in (1..=8).rev() {
        outer[k + 1] = z.map(powers[k]);
        inner[10 - k] = z.map(polynomial);
        polynomial = polynomial * c + powers[k - 1];
    }
    outer[1] = z.map(polynomial);
    (outer, inner)
}

fn sinh_ou_remainder_channels<R: SinhOuFloat>(
    z: SinhOuQuadJet<R>,
    c: R,
    shift: R,
    retained_smile: bool,
) -> ([SinhOuQuadJet<R>; 10], [SinhOuQuadJet<R>; 10]) {
    if retained_smile {
        return sinh_ou_e9_channels(z, c);
    }
    let z = z * c;
    let e = z.shifted_exp(shift * 0.5);
    let half_scale = (-shift * 0.5).exp();
    let mut outer = [SinhOuQuadJet::default(); 10];
    let mut inner = outer;
    if half_scale.leading() == 0.0 {
        outer[1] = e;
        inner[1] = e;
    } else {
        let e2 = sinh_ou_scaled_remainder(z, shift * 0.5);
        outer[..3].copy_from_slice(&[z * half_scale, e2, (z + 1.0) * half_scale]);
        inner[..3].copy_from_slice(&[z * half_scale, e, e2]);
    }
    (outer, inner)
}

fn sinh_ou_tail_phi<R: SinhOuFloat>(
    y: SinhOuAlphaJet<R>,
) -> (SinhOuAlphaJet<R>, SinhOuAlphaJet<R>) {
    let phi1 = sinh_ou_phi1(-y);
    let phi2 = if y.v.leading() <= 2.0 {
        let mut p = SinhOuAlphaJet::from(1.0);
        for k in (3..=44).rev() {
            p = SinhOuAlphaJet::from(1.0) - y * p / f64::from(k);
        }
        p * 0.5
    } else {
        (y + (-y).exp() - 1.0) * y.inv() * y.inv()
    };
    (phi1, phi2)
}

/// Integrated sinh-OU variance Sigma_ZZ on `[t, v]`.
///
/// `alpha`, `sigma`, and `gamma` are the mean reversion, volatility, and smile
/// parameters. Every positive interval is evaluated; `v <= t` gives zero.
pub fn sinh_ou_sigma_zz<T: Real>(alpha: T, sigma: T, gamma: T, t: f64, v: f64) -> T {
    let parameters = [alpha, sigma, gamma];
    let [a0, s0, g0] = parameters.map(Real::val);
    if ![a0, s0, g0, t, v].into_iter().all(f64::is_finite) {
        return T::from_f64(f64::NAN);
    }
    if v <= t {
        return T::zero();
    }
    // Subtract after exponent alignment: neither opposite-sign endpoints nor
    // adjacent subnormal endpoints overflow or lose their positive difference.
    let length = SinhOuScale::from(v).add(SinhOuScale::from(-t));
    let [a, s, g] = [a0, s0, g0].map(SinhOuScale::from);
    let x = a.mul(length).value();
    let ae = if x.abs() <= 2.0 { -length.e } else { a.e };
    let mut jet = SinhOuJet {
        terms: Vec::new(),
        primal_terms: Vec::new(),
        coords: [ae, s.e, g.e],
    };
    if x < -8192.0 {
        // Even the smallest nonzero sigma and interval cannot offset exp(16384).
        if s0 != 0.0 {
            return T::from_f64(f64::INFINITY);
        }
        let mut term = RationalJet2Term::zero();
        term.hess[1][1] = RationalJetCoeff::from(ScaledJetCoeff::from_dd_exp2(0.5, 0.0, 65536));
        jet.push(SinhOuScale::default(), term);
        return jet.lift(parameters);
    }
    sinh_ou_leading(&mut jet, a, s, g, length);
    if s0 == 0.0 || g0 == 0.0 {
        return jet.lift(parameters);
    }
    // Small/moderate panels need a third limb before length-scaled Hessians
    // and near-null contractions. Large-smile/stationary panels retain Dd speed.
    let c = sinh_ou_covariance_scale(a, s, g, length, 1.0).value();
    if x.abs() <= 4.0 && c <= 1.0 {
        sinh_ou_remainder::<Td>(&mut jet, a, s, g, length);
    } else {
        sinh_ou_remainder::<Dd>(&mut jet, a, s, g, length);
    }
    jet.lift(parameters)
}

fn sinh_ou_remainder<R: SinhOuFloat>(
    jet: &mut SinhOuJet,
    a_input: SinhOuScale,
    s_input: SinhOuScale,
    g_input: SinhOuScale,
    length_input: SinhOuScale,
) {
    let widen = |s: SinhOuScale| SinhOuScale {
        m: R::from(s.m),
        e: s.e,
    };
    let [a, s, g, length] = [a_input, s_input, g_input, length_input].map(widen);
    let x = a.mul(length).value();
    let ae = jet.coords[0];
    let a0 = a.m.leading();
    let stationary = x > 54.0;
    let span = if stationary {
        SinhOuScale::from(54.0).div(a)
    } else {
        length
    };
    let theta_dd = a.mul(span).wide();
    let theta0 = theta_dd.leading();
    let theta_d = span.shift(ae).wide();
    let theta_jet = SinhOuAlphaJet {
        v: theta_dd,
        d: theta_d,
        h: R::default(),
    };
    let one = SinhOuScale::from(1.0);
    let r_scale = sinh_ou_covariance_scale(a, s, one, span, 1.0);
    let c_span_scale = sinh_ou_covariance_scale(a, s, g, span, 1.0);
    let c_inf_scale = if stationary {
        s.mul(s).mul(g).mul(g).div(a).times(R::from(0.5))
    } else {
        c_span_scale
    };
    // A composed three-parameter Hessian has six smile-order functionals.
    // Keep orders through eight, including the next-order halfway tie breaker.
    let max_c_exp = c_span_scale.e.max(c_inf_scale.e);
    let retained_smile = max_c_exp <= -1;
    if retained_smile {
        for order in 2..=8 {
            sinh_ou_smile_order(jet, a_input, s_input, g_input, length_input, order);
        }
        if max_c_exp <= -64 {
            return;
        }
    }
    if max_c_exp >= 15 {
        jet.push(SinhOuScale::from(f64::INFINITY), RationalJet2Term::zero());
        return;
    }
    // A positive lower bound on the final h-by-h triangle; no physical square
    // or interval is converted to binary64 before taking its logarithm.
    let half_length = length.times(R::from(0.5));
    let h = if x.abs() > 0.5 {
        SinhOuScale::from(0.25).div(a.times(R::from(a0.signum())))
    } else {
        half_length
    };
    let end = length.add(h.times(R::from(-1.0)));
    let r_end = sinh_ou_covariance_scale(a, s, one, end, 1.0);
    let c_end = r_end.mul(g).mul(g).value();
    let log = |r: SinhOuScale<R>| r.m.leading().ln() + r.e as f64 * std::f64::consts::LN_2;
    let log_bound =
        log(r_end) + 2.0 * log(h) + c_end - if a0 > 0.0 { a.mul(h).value() } else { 0.0 };
    if log_bound > f64::MAX.ln() + 4.0 {
        jet.push(SinhOuScale::from(f64::INFINITY), RationalJet2Term::zero());
        return;
    }
    let c_span_dd = c_span_scale.wide();
    let c_span = c_span_dd.leading();
    let shift = if c_span > 32.0 {
        c_span_dd - 32.0
    } else {
        R::default()
    };
    let half_scale = (-shift * 0.5).exp();
    let (ch_start, ch_end) = if retained_smile {
        (0, 10)
    } else if half_scale.leading() == 0.0 {
        (1, 2)
    } else {
        (0, 3)
    };
    let sn = SinhOuLocalJet::relative(s.m, 1);
    let s2n = sn * sn;
    // Knot selection only needs a scalar bound. The integrand still uses the
    // expanded covariance and its complete bounded-coordinate derivatives.
    let phi = |z: f64| {
        let mut p = 1.0;
        for k in (2..=18).rev() {
            p = 1.0 + z * p / f64::from(k);
        }
        p
    };
    let smile_bound = |fraction: f64| {
        c_span
            * if theta0.abs() <= 0.125 {
                fraction * phi(-2.0 * theta0 * fraction) / phi(-2.0 * theta0)
            } else if theta0 < -20.0 {
                (2.0 * theta0 * (1.0 - fraction)).exp() * -(2.0 * theta0 * fraction).exp_m1()
                    / -(2.0 * theta0).exp_m1()
            } else {
                (-2.0 * theta0 * fraction).exp_m1() / (-2.0 * theta0).exp_m1()
            }
    };
    let norm = if theta0.abs() <= 1.0 {
        sinh_ou_phi1(SinhOuAlphaJet {
            v: -theta_dd * 2.0,
            ..SinhOuAlphaJet::from(0.0)
        })
        .inv()
    } else {
        SinhOuAlphaJet::from(1.0)
    };
    let an = if theta0.abs() > 1.0 {
        SinhOuAlphaJet {
            v: R::from(1.0),
            d: theta_d / theta_dd,
            h: R::default(),
        }
    } else {
        SinhOuAlphaJet::from(1.0)
    };
    let exp_span = if theta0 < 0.0 {
        (theta_dd * 2.0).exp()
    } else {
        (-theta_dd * 2.0).exp()
    };
    let an_inv = an.inv();
    let inv_exp_span_m1 = if theta0.abs() <= 1.0 {
        R::from(1.0)
    } else {
        R::from(1.0)
            / if theta0 < -20.0 {
                R::from(1.0) - exp_span
            } else if theta0 > 0.0 {
                exp_span - 1.0
            } else {
                (-theta_dd * 2.0).exp() - 1.0
            }
    };
    let covariance_factor = an_inv * inv_exp_span_m1;
    let covariance = |fraction: R| {
        let z = -theta_jet * (fraction * 2.0);
        if theta0.abs() <= 1.0 {
            sinh_ou_phi1(z) * norm * fraction
        } else if theta0 < -20.0 {
            let dz = SinhOuAlphaJet {
                v: R::default(),
                ..z
            };
            let norm = ((theta_dd * ((R::from(1.0) - fraction) * 2.0)).exp()) * inv_exp_span_m1;
            an_inv
                * dz.exp()
                * (SinhOuAlphaJet::from(1.0) - (-z).exp())
                * SinhOuAlphaJet {
                    v: norm,
                    ..SinhOuAlphaJet::from(0.0)
                }
        } else {
            covariance_factor * (z.exp() - 1.0)
        }
    };
    let mut history = [SinhOuQuadJet::default(); 10];
    let mut sum_2var = SinhOuQuadJet::default();
    let mut start = 0.0;
    // Degree-26 triangular collocation; narrower three-limb panels also bound
    // the E9 truncation error after a long-interval Hessian rescaling.
    let panel_bound = if R::PARTS == 1 { 0.5 } else { 0.375 };
    while start < 1.0 {
        let mut end = 1.0_f64.min(start + (panel_bound / theta0.abs()).min(panel_bound));
        let c_start = smile_bound(start);
        let variation =
            |end: f64| theta0.abs() * (end - start) + 0.5 * (smile_bound(end) - c_start).abs();
        if variation(end) > panel_bound {
            let (mut low, mut high) = (start, end);
            loop {
                let mid = low + 0.5 * (high - low);
                if mid == low || mid == high {
                    break;
                }
                if variation(mid) <= panel_bound {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            end = low;
        }
        if end <= start {
            jet.push(SinhOuScale::from(f64::NAN), RationalJet2Term::zero());
            return;
        }
        let h = R::from(end) - R::from(start);
        let mut outer = [[SinhOuQuadJet::default(); 14]; 10];
        let mut inner_h = outer;
        for (m, node) in GL14_NODES.iter().enumerate() {
            let du = h * sinh_ou_gl::<R>(*node, GL14_NODES_LOW[m]);
            let r_u = covariance(R::from(start) + du);
            let z = SinhOuQuadJet::from_alpha_times_q(r_u.mul_f64(0.5));
            let (out, inside) = sinh_ou_remainder_channels(z, c_span_dd, shift, retained_smile);
            // The panel bounds |theta*du| by 0.5, so reciprocation is safe.
            let exp_neg = (-theta_dd * du).exp();
            let exp_pos = R::from(1.0) / exp_neg;
            let slope = theta_d * du;
            let curvature = slope * slope;
            let forward = SinhOuAlphaJet {
                v: exp_neg,
                d: -exp_neg * slope,
                h: exp_neg * curvature,
            };
            let backward = SinhOuAlphaJet {
                v: exp_pos,
                d: exp_pos * slope,
                h: exp_pos * curvature,
            } * r_u
                * h;
            let mut ch = ch_start;
            while ch < ch_end {
                outer[ch][m] = out[ch].mul_alpha(forward);
                inner_h[ch][m] = inside[ch].mul_alpha(backward);
                ch += 1;
            }
        }
        let mut panel_history = [SinhOuQuadJet::default(); 10];
        for (m, row) in GL14_INTEGRALS.iter().enumerate() {
            let mut integrand = SinhOuQuadJet::default();
            let mut ch = ch_start;
            while ch < ch_end {
                let mut local = history[ch];
                let inner = &inner_h[ch];
                let mut n = 0;
                while n < 14 {
                    local.add_mul(&inner[n], sinh_ou_gl::<R>(row[n], GL14_INTEGRALS_LOW[m][n]));
                    n += 1;
                }
                integrand = integrand + outer[ch][m] * local;
                panel_history[ch].add_mul(
                    &inner_h[ch][m],
                    sinh_ou_gl::<R>(GL14_WEIGHTS[m], GL14_WEIGHTS_LOW[m]),
                );
                ch += 1;
            }
            sum_2var.add_mul(
                &integrand,
                (h * sinh_ou_gl::<R>(GL14_WEIGHTS[m], GL14_WEIGHTS_LOW[m])).mul_f64(2.0),
            );
        }
        let panel_decay = (-theta_jet * h).exp();
        let mut ch = ch_start;
        while ch < ch_end {
            history[ch] = (history[ch] + panel_history[ch]).mul_alpha(panel_decay);
            ch += 1;
        }
        start = end;
    }
    if stationary {
        let rem_len = length.add(span.times(R::from(-1.0)));
        let y_scale = a.mul(rem_len);
        let y0 = y_scale.value();
        let inv_1d = SinhOuAlphaJet {
            v: R::from(1.0),
            d: R::from(1.0) / a.m,
            h: R::default(),
        }
        .inv();
        let c_inf_dd = c_inf_scale.wide();
        let a_inf = SinhOuQuadJet::from_alpha_times_q(inv_1d * (c_inf_dd / c_span_dd * 0.5));
        let (outer, _) = sinh_ou_remainder_channels(a_inf, c_span_dd, shift, retained_smile);
        let (decay, triangle_1d) = if y0 <= 80.0 {
            let y = SinhOuAlphaJet {
                v: y_scale.wide(),
                d: rem_len.shift(ae).wide(),
                h: R::default(),
            };
            let (phi1, phi2) = sinh_ou_tail_phi(y);
            (phi1 * rem_len.div(span).wide(), phi2 * y_scale.wide())
        } else {
            (theta_jet.inv(), inv_1d)
        };
        let mut strip = SinhOuQuadJet::default();
        let mut ch = ch_start;
        while ch < ch_end {
            strip = strip + outer[ch] * history[ch];
            ch += 1;
        }
        sum_2var = sum_2var + strip.mul_alpha(decay).mul_f64(2.0);
        let shift_tail = if c_inf_dd.leading() > 32.0 {
            c_inf_dd - 32.0
        } else {
            R::default()
        };
        let remainder = if retained_smile {
            sinh_ou_e9(SinhOuQuadJet::from_alpha_times_q(inv_1d), c_inf_dd)
        } else {
            sinh_ou_scaled_remainder(
                SinhOuQuadJet::from_alpha_times_q(inv_1d * c_inf_dd),
                shift_tail,
            )
        };
        let mut scale = s.mul(s).mul(rem_len).div(a).div(a).exponential(shift_tail);
        if retained_smile {
            for _ in 0..9 {
                scale = scale.mul(c_inf_scale);
            }
        }
        jet.add(
            (s2n * remainder
                .mul_alpha(inv_1d * triangle_1d)
                .lift_s2g2(s.m, g.m))
            .lanes(),
            scale,
        );
        if y0 > 80.0 {
            jet.add(
                (s2n * (-remainder)
                    .mul_alpha(inv_1d * inv_1d * inv_1d)
                    .lift_s2g2(s.m, g.m))
                .lanes(),
                scale.div(y_scale),
            );
        }
    }
    let mut scale = r_scale.mul(span).mul(span).exponential(shift);
    if retained_smile {
        for _ in 0..9 {
            scale = scale.mul(c_span_scale);
        }
    }
    jet.add((s2n * sum_2var.lift_s2g2(s.m, g.m)).lanes(), scale);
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

#[cfg(test)]
mod sinh_ou_precision_tests {
    use super::*;

    fn close(actual: Td, expected: Td, tolerance: f64) {
        assert!((actual - expected).0.abs() <= tolerance);
        assert_eq!(actual.0 + actual.1, actual.0);
        assert_eq!(actual.1 + actual.2, actual.1);
    }

    #[test]
    fn three_limb_arithmetic_retains_cancellation() {
        let lo = 2.0_f64.powi(-110);
        let a = Td(0.75, 2.0_f64.powi(-55), lo);
        let b = Td(-0.75, -2.0_f64.powi(-55), lo);
        close(a + b, Td::from(2.0 * lo), 0.0);
        close(a * a.inv(), Td::from(1.0), 4e-48);
        close(a.div_f64(7.0).mul_f64(7.0), a, 4e-48);
        close((a - b) * 0.5, Td(0.75, 2.0_f64.powi(-55), 0.0), 0.0);
    }

    #[test]
    fn three_limb_exponential_keeps_wide_exponents() {
        // Independently rounded 180-digit exp(z) / 2^k.
        for (z, exponent, expected) in [
            (
                -1000.0,
                -1443,
                Td(
                    1.2353836233019893,
                    1.3180881881253474e-17,
                    -2.4642875561829836e-34,
                ),
            ),
            (
                -2.5,
                -4,
                Td(
                    1.3133599779823808,
                    -7.687575465769485e-17,
                    -4.5740822223792075e-33,
                ),
            ),
            (
                -0.5,
                -1,
                Td(
                    1.2130613194252668,
                    -1.3186356830982827e-18,
                    -6.107934584147102e-35,
                ),
            ),
            (0.0, 0, Td(1.0, 0.0, 0.0)),
            (
                0.5,
                1,
                Td(
                    0.8243606353500641,
                    -2.3657842397179166e-17,
                    -1.1579295820450838e-33,
                ),
            ),
            (
                2.0,
                3,
                Td(
                    0.9236320123663313,
                    -2.2463924372298935e-17,
                    1.0335538193924946e-33,
                ),
            ),
            (
                1000.0,
                1443,
                Td(
                    0.809465158140234,
                    -1.7338111268345786e-17,
                    -1.348335382071674e-33,
                ),
            ),
        ] {
            let (value, e) = Td::from(z).exp_split();
            assert_eq!(e, exponent);
            close(value, expected, 2e-46);
        }
    }

    #[test]
    fn high_order_series_retains_value_and_curvature() {
        let f = sinh_ou_series(
            8,
            Td1 {
                v: Td::from(2.0),
                d: Td::from(1.0),
                h: Td::default(),
            },
            0,
        );
        for (actual, expected) in [f.v, f.d, f.h].into_iter().zip([
            Td(
                1.3844337437755296e-11,
                7.839591717454066e-29,
                -3.576346437452843e-45,
            ),
            Td(
                -5.221769700368186e-11,
                3.001719875328402e-27,
                -6.156552432201068e-44,
            ),
            Td(
                2.1345963411167115e-10,
                -8.152096689561566e-27,
                -6.572912327610096e-43,
            ),
        ]) {
            close(actual, expected, 2e-42);
        }
    }

    #[test]
    fn three_limb_lifting_preserves_subnormal_residuals() {
        let mut jet = SinhOuJet {
            terms: Vec::new(),
            primal_terms: Vec::new(),
            coords: [0; 3],
        };
        let mut lanes = [Td::default(); 10];
        lanes[1] = Td(0.5, 2.0_f64.powi(-55), 2.0_f64.powi(-110));
        lanes[2] = Td(-0.5, -2.0_f64.powi(-55), 0.0);
        jet.add(lanes, SinhOuTdScale::new(Td::from(1.0), -1000));
        let a = Dual::<1> {
            val: 0.0,
            d: [2.0_f64.powi(1000)],
        };
        let result = jet.lift([a, a, Dual::from_f64(0.0)]);
        assert_eq!(result.d[0], 2.0_f64.powi(-110));
    }
}
