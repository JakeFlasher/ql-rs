//! Backward-looking risk-free-rate (RFR) caplets, Lyashenko--Mercurio FMM,
//! and Willems effective SABR.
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
    let z_over_chi = ql_vol::normal_sabr::sabr_z_over_chi(z, rho);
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
    let t2 = s.accrual_end_t2.max_val(t1 + T::from_f64(1e-10));
    let teff = t1 + (t2 - t1) / T::from_f64(3.0);
    // Exact Willems (2020) effective SABR parameters under linear volatility decay (q = 1)
    // across [t1, t2], giving nu_hat = sqrt(3/7) * nu at t1 = 0, rho = 0.
    let eff = willems_backward_sabr_params(
        t1,
        t2,
        s.sabr_alpha,
        s.sabr_beta,
        s.sabr_rho,
        s.sabr_nu,
        T::one(),
    );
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
    let sqrt_damping = damping.sqrt();
    let alpha_arrears = eff.alpha_hat * sqrt_damping;
    let nu_arrears = eff.nu_hat * sqrt_damping;
    let rho_arrears = eff.rho_hat;
    let in_vol = sabr_hagan_vol(
        f,
        k,
        t2,
        alpha_arrears,
        s.sabr_beta,
        rho_arrears,
        nu_arrears,
    )
    .max_val(T::from_f64(1e-8));
    // Leading-order Hagan SABR ATM strike skew d(sigma_Black)/dK|_{K=F},
    // incorporating Willems rho_hat/nu_hat shrinkage, Turfus damping, and CEV backbone.
    let cev_backbone = (T::one() - s.sabr_beta) * alpha_arrears / f.pow(T::one() - s.sabr_beta);
    let atm_skew = (rho_arrears * nu_arrears - cev_backbone) / (f * T::from_f64(2.0));
    let curvature = nu_arrears * nu_arrears * (T::one() - rho_arrears * rho_arrears);
    let pv_fwd = s.notional
        * dt
        * s.discount_factor_t2
        * black76_price(f, k, fwd_vol, t1.max_val(T::from_f64(1e-6)), T::one(), true);
    let pv_arrears =
        s.notional * dt * s.discount_factor_t2 * black76_price(f, k, in_vol, t2, T::one(), true);
    TurfusWillemsRfrInArrearsSmileReport {
        accrual_fraction: dt,
        willems_effective_maturity: teff,
        willems_effective_vol_of_vol: eff.nu_hat,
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
        let nu_factor = (gamma * (q * 2.0 + 1.0) / (tau.powf(3.0) * tau_1)).max_val(T::zero());
        let nu_hat_sq = nu * nu * nu_factor;
        let h = nu * nu * (tau * tau + q * 2.0 * tau_0 * tau_0 + tau_1 * tau_1)
            / (tau_1 * tau * (q + 1.0) * 2.0)
            - nu_hat_sq;
        let alpha_hat = alpha * (tau / ((q * 2.0 + 1.0) * tau_1)).sqrt() * (h * tau_1 * 0.25).exp();
        EffectiveSabrParams {
            alpha_hat,
            beta,
            rho_hat,
            nu_hat: nu * nu_factor.sqrt(),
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
    let z_over_x = ql_vol::normal_sabr::sabr_z_over_chi(z, rho);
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
    let b = dt * crate::g2::decay_ratio(a * dt);
    let srr = sigma * sigma * t0 * crate::g2::decay_ratio(a * t0 * 2.0);
    let szz = sigma * sigma * dt * dt * dt * crate::g2::integrated_decay_square(a * dt);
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
    let b = dt * crate::g2::decay_ratio(a * dt);
    let srr = sigma * sigma * t0 * crate::g2::decay_ratio(a * t0 * 2.0);
    let szz = sigma * sigma * dt * dt * dt * crate::g2::integrated_decay_square(a * dt);
    let b0 = t0 * crate::g2::decay_ratio(a * t0);
    let srz = sigma * sigma * b0 * b0 * 0.5;
    let conv = b * srz + b * b * srr + szz;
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
