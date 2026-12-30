//! Backward-looking risk-free-rate (RFR) caplets, Lyashenko--Mercurio FMM,
//! and Willems effective SABR.
use ql_ad::Real;
use ql_curves::{
    YieldTermStructure, hull_white_compounded_log_convexity_per_year, log_discount_ratio,
};
use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_vol::{AdSabrSmile, bachelier_price, black76_price, black76_with_difference};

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
    let t0 = s.exercise_time_t0;
    let expiry = t0.max_val(T::zero());
    let backward_time =
        rfr_effective_variance_time(t0, t0 + tau, T::one(), RfrRateType::BackwardLooking);
    let sigma = s.fmm_volatilities[0].abs();
    let unit = |forward: T, vol, time| {
        black76_with_difference(
            forward + sh,
            s.strike + sh,
            forward - s.strike,
            vol,
            time,
            s.is_payer_or_caplet,
        )
    };
    let scale = s.notional * tau * d;
    let c1 = scale * unit(f, sigma, expiry);
    let c2 = scale * unit(f, sigma, backward_time);
    let conv =
        f + tau * (f + sh) * (f + sh) / (T::one() + tau * f) * (sigma * sigma * expiry).exp_m1();
    // A one-period swaption is the forward-looking caplet, including the ATM right vega.
    let (par, sv, sw) = if n == 1 {
        (f, sigma, c1)
    } else {
        let mut ann = T::zero();
        let mut num = T::zero();
        for i in 0..n {
            ann += s.period_accruals[i] * s.discount_factors[i];
            num += s.period_accruals[i] * s.discount_factors[i] * s.forward_rates[i];
        }
        let par = if ann.val() == 0. {
            T::zero()
        } else {
            num / ann
        };
        let mut t_vec = vec![T::zero(); n];
        let mut t_running = s.exercise_time_t0;
        for i in 0..n {
            t_vec[i] = t_running;
            t_running += s.period_accruals[i];
        }
        let shifted_par = par + sh;
        let w_vec: Vec<T> = (0..n)
            .map(|i| {
                if ann.val() == 0. || shifted_par.val() == 0. {
                    T::zero()
                } else {
                    s.period_accruals[i] * s.discount_factors[i] / ann * (s.forward_rates[i] + sh)
                        / shifted_par
                }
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
        let sv = if var.val() <= 0. {
            T::zero()
        } else {
            var.sqrt()
        };
        let sw = s.notional * ann * unit(par, sv, expiry);
        (par, sv, sw)
    };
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
        // At fixed ATM the Hagan z/chi factor is one. Keep the right alpha jet.
        if f.val() == k.val() && f.val() > 0.0 {
            let backbone = alpha / f.pow(T::one() - beta);
            return backbone
                * (T::one()
                    + t_exp
                        * (rho * beta * nu * backbone / 4.
                            + (T::from_f64(2.) - rho * rho * 3.) * nu * nu / 24.));
        }
        return T::zero();
    }
    let rho = if rho.val() >= 1.0 {
        T::from_f64(1.0 - 1e-14)
    } else if rho.val() <= -1.0 {
        T::from_f64(-1.0 + 1e-14)
    } else {
        rho
    };
    AdSabrSmile {
        forward: f,
        expiry: t_exp,
        alpha,
        beta,
        rho,
        nu,
    }
    .vol(k)
}

pub fn evaluate_turfus_willems_rfr_in_arrears_caplet_smile<T: Real>(
    s: &TurfusWillemsRfrInArrearsSmileSpec<T>,
) -> TurfusWillemsRfrInArrearsSmileReport<T> {
    let dt = (s.accrual_end_t2 - s.accrual_start_t1).max_val(T::from_f64(1e-10));
    let t1 = s.accrual_start_t1.max_val(T::zero());
    let t2 = s.accrual_end_t2.max_val(t1);
    let teff = rfr_effective_variance_time(
        s.accrual_start_t1,
        t2,
        T::one(),
        RfrRateType::BackwardLooking,
    );
    // Exact Willems (2020) effective SABR parameters under linear volatility decay (q = 1)
    // across [t1, t2], giving nu_hat = sqrt(3/7) * nu at t1 = 0, rho = 0.
    let eff = willems_backward_sabr_params(
        s.accrual_start_t1,
        t2,
        s.sabr_alpha,
        s.sabr_beta,
        s.sabr_rho,
        s.sabr_nu,
        T::one(),
    );
    let kappa_dt = s.hull_white_mean_reversion * dt;
    let g2 = ql_math::ou_moments::decay_moment2(kappa_dt) * 2.0;
    let f = s.forward_rfr_rate.max_val(T::from_f64(1e-8));
    let k = s.strike_rate.max_val(T::from_f64(1e-8));
    let fwd_vol = sabr_hagan_vol(f, k, t1, s.sabr_alpha, s.sabr_beta, s.sabr_rho, s.sabr_nu);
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
    .max_val(T::zero());
    // Leading-order Hagan SABR ATM strike skew d(sigma_Black)/dK|_{K=F},
    // incorporating Willems rho_hat/nu_hat shrinkage, Turfus damping, and CEV backbone.
    let cev_backbone = (T::one() - s.sabr_beta) * alpha_arrears / f.pow(T::one() - s.sabr_beta);
    let atm_skew = (rho_arrears * nu_arrears - cev_backbone) / (f * T::from_f64(2.0));
    let curvature = nu_arrears * nu_arrears * (T::one() - rho_arrears * rho_arrears);
    let pv_fwd =
        s.notional * dt * s.discount_factor_t2 * black76_price(f, k, fwd_vol, t1, T::one(), true);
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
    let remaining = (tau_1 - start).max_val(T::zero());
    let power = q_decay.max_val(T::zero()) * 2.0;
    // Integrate the squared decay as a power of the remaining fraction.
    // Separate powers of two dates can both overflow or underflow.
    let scale = if tau_0.val() < 0. && remaining.val() > 0. {
        (remaining / (tau_1 - tau_0)).pow(power)
    } else {
        T::one()
    };
    start + remaining * scale / (power + 1.)
}

pub fn price_rfr_caplet_black<T: Real>(
    spec: &RfrCapletSpec<T>,
    sigma: T,
    shift: T,
    q_decay: T,
) -> T {
    let te = rfr_effective_variance_time(spec.tau_0, spec.tau_1, q_decay, spec.rate_type);
    let unit = spec.discount_tau_1
        * black76_with_difference(
            spec.forward_rate + shift,
            spec.strike + shift,
            spec.forward_rate - spec.strike,
            sigma,
            te,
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
        * bachelier_price(
            spec.forward_rate,
            spec.strike,
            normal_sigma.abs(),
            te,
            spec.discount_tau_1,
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
    if tau_1.val() <= 0. {
        return EffectiveSabrParams {
            alpha_hat: T::zero(),
            beta,
            rho_hat: rho,
            nu_hat: T::zero(),
            exercise_time: T::zero(),
        };
    }
    let q = q.max_val(T::zero());
    // Willems (2020), Theorems 4.1 and 4.2, meet at the accrual boundary.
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

impl<T: Real> EffectiveSabrParams<T> {
    fn implied_vol(self, forward: T, strike: T) -> T {
        sabr_hagan_vol(
            forward,
            strike,
            self.exercise_time,
            self.alpha_hat,
            self.beta,
            self.rho_hat,
            self.nu_hat,
        )
    }

    fn price(self, spec: &RfrCapletSpec<T>, strike: T, scale: T) -> T {
        // Zero-strike and fixed payoffs have no log-moneyness or smile lookup.
        let vol = if self.exercise_time.val() <= 0.
            || spec.forward_rate.val() <= 0.
            || strike.val() <= 0.
        {
            T::zero()
        } else {
            self.implied_vol(spec.forward_rate, strike)
        };
        scale
            * black76_price(
                spec.forward_rate,
                strike,
                vol,
                self.exercise_time,
                spec.discount_tau_1,
                spec.is_caplet,
            )
    }
}

impl<T: Real> RfrCapletSpec<T> {
    fn sabr_params(&self, alpha: T, beta: T, rho: T, nu: T, q: T) -> EffectiveSabrParams<T> {
        match self.rate_type {
            RfrRateType::BackwardLooking => {
                willems_backward_sabr_params(self.tau_0, self.tau_1, alpha, beta, rho, nu, q)
            }
            RfrRateType::ForwardLooking => EffectiveSabrParams {
                alpha_hat: alpha,
                beta,
                rho_hat: rho,
                nu_hat: nu,
                exercise_time: self.tau_0.max_val(T::zero()),
            },
        }
    }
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
    willems_backward_sabr_params(tau_0, tau_1, alpha, beta, rho, nu, q).implied_vol(forward, strike)
}

pub fn willems_backward_sabr_caplet_price<T: Real>(
    spec: &RfrCapletSpec<T>,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    q: T,
) -> T {
    spec.sabr_params(alpha, beta, rho, nu, q).price(
        spec,
        spec.strike,
        spec.notional * spec.accrual_fraction,
    )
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
    let params = spec.sabr_params(alpha, beta, rho, nu, q);
    let scale = spec.notional * spec.accrual_fraction;
    strikes
        .iter()
        .map(|&k| params.price(spec, k, scale))
        .collect()
}

// Standard deviation of the log accrual factor. Keep sigma outside
// the square root to preserve tiny widths and the right vega at zero.
pub(crate) fn hw_accrual_deviation<T: Real>(
    a: T,
    sigma: T,
    start: f64,
    span: f64,
    rate_type: RfrRateType,
) -> T {
    let b = decay_ratio(a * span);
    let mut time = b * b * decay_ratio(a * (2. * start)) * start;
    if rate_type == RfrRateType::BackwardLooking {
        time += integrated_decay_square(a * span) * span;
    }
    if time.val() <= 0. {
        T::zero()
    } else {
        sigma.abs() * span * time.sqrt()
    }
}

// Supply log(D0/D1) when a curve can recover carry below the precision of
// the two discounts. A raw discount pair retains its own difference.
pub(crate) fn hw_optionlet_pv<T: Real>(
    p0: T,
    p1: T,
    accrual: T,
    log_growth: Option<T>,
    deviation: T,
    notional: T,
    cap: bool,
) -> T {
    let carry = match log_growth {
        Some(g) if g.val().abs() <= f64::EPSILON.sqrt() => p1 * g.exp_m1(),
        _ => p0 - p1,
    };
    ql_vol::black76_price_with_difference(
        p0,
        p1 * (T::one() + accrual),
        carry - p1 * accrual,
        deviation,
        T::one(),
        notional,
        cap,
    )
}

/// Hull–White 1F caplet or floorlet before fixing, with times in years
/// satisfying 0 ≤ tau_0 < tau_1. This API has no realized-growth input.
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
    let start = tau_0.max(0.);
    let span = tau_1 - tau_0;
    let deviation = hw_accrual_deviation(a, sigma, start, span, rate_type);
    let p0 = curve.discount_factor(start);
    let p1 = curve.discount_factor(tau_1);
    let growth = log_discount_ratio(curve, start, p0, tau_1, p1);
    hw_optionlet_pv(
        p0,
        p1,
        strike * span,
        Some(growth),
        deviation,
        notional,
        is_caplet,
    )
}

pub(crate) fn hw_futures_bias<T: Real>(a: T, sigma: T, start: f64, span: f64, gross: T) -> T {
    let log_rate = hull_white_compounded_log_convexity_per_year(
        a,
        sigma,
        T::from_f64(start),
        T::from_f64(span),
    );
    gross * log_rate * decay_ratio(-log_rate * span)
}

/// Annualized three-month SOFR futures rate under Hull–White for compounded
/// accrual in arrears. Model and accrual times are in years, 0 ≤ tau_0 < tau_1.
pub fn hw1f_sofr_futures_rate_3m<T: Real>(
    curve: &impl YieldTermStructure<T>,
    a: T,
    sigma: T,
    tau_0: f64,
    tau_1: f64,
) -> T {
    let start = tau_0.max(0.);
    let span = tau_1 - tau_0;
    let p0 = curve.discount_factor(start);
    let p1 = curve.discount_factor(tau_1);
    let carry = if (p0.val() - p1.val()).abs() <= f64::EPSILON.sqrt() * p1.val() {
        ql_curves::discount_growth(curve, start, p0, tau_1, p1)
    } else {
        (p0 - p1) / p1
    };
    carry / span + hw_futures_bias(a, sigma, start, span, p0 / p1)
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
    let leg = |times: &[f64], projection: &dyn YieldTermStructure<T>, with_spread: bool| {
        let (mut value, mut annuity) = (T::zero(), T::zero());
        let (mut prev, mut p0) = (0., T::one());
        for &t in times {
            if t <= prev {
                continue;
            }
            let p1 = projection.discount_factor(t);
            let df = d.discount_factor(t);
            value += s.notional * ((p0 - p1) / p1) * df;
            if with_spread {
                annuity += s.notional * df * (t - prev);
            }
            prev = t;
            p0 = p1;
        }
        (value, annuity)
    };
    let (sf, bpv) = leg(&s.short_leg_times, sh, true);
    let (lp, _) = leg(&s.long_leg_times, lo, false);
    let fair = if bpv.val() == 0. {
        T::zero()
    } else {
        (lp - sf) / bpv
    };
    let st = sf + s.short_leg_basis_spread * bpv;
    let npv = if s.pay_short_leg { lp - st } else { st - lp };
    TenorBasisValuation {
        npv,
        fair_short_basis_spread: fair,
        short_leg_bpv: bpv,
        long_leg_pv: lp,
    }
}
