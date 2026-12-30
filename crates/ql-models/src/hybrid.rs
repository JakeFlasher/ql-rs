//! Hybrid equity/FX--stochastic-rate approximations.

use crate::cev_gjr_clv::ln_gamma_real;
use crate::cos::{CosMarket, gaussian_at_variance, passive_zero, zero_variance};
use crate::dated_heston_hw_and_bates::hw_exp_b_integral;
use crate::{
    Complex, CosHestonEngine, HestonParams, ModelsError, hw_b_integral_ratio, hw_b_squared_ratio,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AnalyticBsmHullWhiteEngine;
impl AnalyticBsmHullWhiteEngine {
    pub fn effective_variance<T: Real>(vol_s: T, kappa_r: T, eta_r: T, rho_sr: T, expiry: T) -> T {
        let t = expiry.max_val(T::zero());
        let x = kappa_r * t;
        if x.val() > 2. {
            return Self::long_slab(vol_s, kappa_r, eta_r, rho_sr, t, T::one());
        }
        let rate_vol = eta_r * t;
        if [vol_s, eta_r, t]
            .iter()
            .any(|u| u.val() != 0. && !(1e-45..=1e45).contains(&u.val().abs()))
        {
            let one = T::one();
            let w = ScaledJetCoeff::from_f64;
            return T::sum_products(&[
                (w(1.), [vol_s, vol_s, t, one, one, one]),
                (w(2.), [vol_s, rho_sr, eta_r, t, t, hw_b_integral_ratio(x)]),
                (w(1.), [eta_r, eta_r, t, t, t, hw_b_squared_ratio(x)]),
            ]);
        }
        let rate_var = rate_vol * rate_vol * hw_b_squared_ratio(x);
        let cross = rho_sr * vol_s * rate_vol * hw_b_integral_ratio(x) * 2.;
        (vol_s * vol_s + rate_var + cross) * t
    }

    // The projected rate loading is rho*s + eta/k. In a nearly
    // perfect hedge, dividing eta first can lose the entire residual.
    pub(crate) fn long_loading<T: Real>(s: T, k: T, eta: T, rho: T) -> T {
        let b = eta / k;
        let level = rho.mul_add(s, b);
        if level.val().abs() < 0.5 * b.val().abs() {
            let one = T::one();
            let unit = ScaledJetCoeff::from_f64(1.);
            T::sum_products(&[(unit, [rho, s, k]), (unit, [eta, one, one])]) / k
        } else {
            level
        }
    }

    // Integrate the long-run loading and exponential transient separately.
    // The last term is spot variance orthogonal to the rate shock.
    pub(crate) fn long_slab<T: Real>(s: T, k: T, eta: T, rho: T, t: T, delay_decay: T) -> T {
        let level = Self::long_loading(s, k, eta, rho);
        let b = (eta / k) * delay_decay;
        let x = k * t;
        let first = -(-x).exp_m1() / k;
        let second = -(-x * 2.).exp_m1() * 0.5 / k;
        let one = T::one();
        let w = ScaledJetCoeff::from_f64;
        T::sum_products(&[
            (w(1.), [level, level, t, one, one]),
            (w(-2.), [level, b, first, one, one]),
            (w(1.), [b, b, second, one, one]),
            (w(1.), [s, s, one - rho, one + rho, t]),
        ])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol_s: T,
        kappa_r: T,
        eta_r: T,
        rho_sr: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let vol = if expiry.val() <= 0. || passive_zero(eta_r) {
            vol_s
        } else {
            let var = Self::effective_variance(vol_s, kappa_r, eta_r, rho_sr, expiry);
            (var / expiry).max_val(T::zero()).sqrt()
        };
        ql_vol::black_scholes_price(spot, strike, vol, expiry, rate, div, is_call)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonHullWhiteParams<T: Real> {
    pub v0: T,
    pub kappa_v: T,
    pub theta_v: T,
    pub xi_v: T,
    pub kappa_r: T,
    pub eta_r: T,
    pub rho_sv: T,
    pub rho_sr: T,
}

// Grzelak–Oosterlee (3.12–3.14), E[sqrt(V_t)] ≈ a + b exp(−c t).
// For low Feller ratios match the stationary and t=1/kappa CIR half moments.
pub(crate) fn grzelak_oosterlee_sqrt_v_params<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
) -> (T, T, T) {
    go_sqrt_v_fit(v0, kappa, theta, sigma_v, None).0
}

// Dated H1–HW can integrate the CIR half moment when the two-point fit
// has no real decay. Other users require a bounded exponential curve.
pub(crate) fn go_sqrt_v_fit<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    horizon: Option<f64>,
) -> ((T, T, T), T) {
    use crate::cross_asset_model::heston_sv::smooth_quintic;
    let fit = |a, b, c| ((a, b, c), T::zero());
    if passive_zero(v0) && passive_zero(theta) {
        return fit(T::zero(), T::zero(), T::one());
    }
    let initial = v0.sqrt();
    let q = if kappa.val() > 0. {
        sigma_v * sigma_v / kappa
    } else {
        T::zero()
    };
    let checked = |a: T, b: T, level: T, rate: Option<T>| {
        if let Some(c) = rate
            && c.val() >= 0.
        {
            return fit(a, b, c);
        }
        let Some(t) = horizon else {
            return fit(a, b, kappa);
        };
        // At b = 0 the fit loses rank. Use the same law on both sides.
        if b.val() == 0. {
            return ((a, b, kappa), T::one());
        }
        if let Some(c) = rate {
            // The fitted ratio is exp(-c) or exp(-c/kappa). Blend over
            // its log, bounding the growing exponent until the fit drops
            // out. The adjusted rate equals c + O(c³) at the join.
            let excess = if theta.val() * 8. > q.val() {
                -c
            } else {
                -c / kappa
            };
            let weight = smooth_quintic(excess, 0., 0.4);
            let decay = if weight.val() == 1. {
                kappa
            } else {
                let growth = c * (5. * t) * (T::one() + b.abs() / initial);
                c / (T::one() + growth * growth).sqrt()
            };
            ((a, b, decay), weight)
        } else {
            // At a zero fit ratio the positive-time limit is the stationary level.
            let weight = smooth_quintic((level - a).abs() / b.abs(), 0., 0.05);
            ((a, T::zero(), kappa), weight)
        }
    };
    if q.val() == 0. && theta.val() == 0. {
        let c = if initial.val() > 0. {
            kappa * (T::from_f64(0.5) + q * (1_f64.exp_m1() / 8.) / v0)
        } else {
            kappa * 0.5
        };
        return fit(T::zero(), initial, c);
    }
    if theta.val() * 8. > q.val() {
        let a = (theta - q / 8.).sqrt();
        let m = v0 * (-kappa).exp();
        let reach = -(-kappa).exp_m1();
        let mean = m + theta * reach;
        let var = q * reach * (m + theta * reach * 0.5);
        let b = initial - a;
        if mean.val() == 0. {
            return fit(a, b, kappa);
        }
        let level = (mean - var / (mean * 4.)).max_val(T::zero()).sqrt();
        // Rationalize (level-a)/b before the two differences lose the σv²
        // terms. At v0=θ this ratio tends to exp(-2*kappa) as σv→0.
        let gap = v0 - theta;
        let delta = gap + q / 8.;
        let factor = if q.val() == 0. && gap.val() == 0. {
            T::one()
        } else if delta.val() == 0. {
            return checked(a, b, level, None);
        } else {
            (m + reach * (gap / delta) * a * a) / mean
        };
        let c = (factor.val() > 0.)
            .then(|| kappa + (level + a).ln() - (initial + a).ln() - factor.ln());
        return checked(a, b, level, c);
    }

    let half_d = theta / q * 2.;
    let r = (ln_gamma_real(half_d + 0.5) - ln_gamma_real(half_d + 1.)).exp();
    let scale = (q * 0.5).sqrt();
    let a = scale * half_d * r;
    let decay = (-1_f64).exp();
    let z = v0 / q * (2. * decay / (1. - decay));
    let level = if z.val() > 64. {
        // DLMF 13.7.1 for exp(-z) Γ(d/2+1/2) M(d/2+1/2,d/2,z)
        // after factoring out sqrt(z). No exp(+z) and no large Poisson sum.
        let inv_z = q / v0 * ((1. - decay) / (2. * decay));
        let (mut sum, mut term) = (T::one(), T::one());
        for n in 1..=24 {
            let j = n as f64;
            term *= (T::from_f64(j - 0.5) - half_d) * ((j - 1.5) / j) * inv_z;
            sum += term;
        }
        initial * decay.sqrt() * sum
    } else {
        // Factor Γ(d/2+1) for d=0. Keep k=1,2,3 at z=0 for nested AD.
        let w = (-z).exp() * r;
        let mut sum = w * half_d;
        let mut term = w * z * (half_d + 0.5);
        for k in 1..=256 {
            sum += term;
            let n = k as f64;
            if k >= 3 && n > z.val() && term.val().abs() <= f64::EPSILON.powi(2) * sum.val().abs() {
                break;
            }
            term = term * z * (half_d + (n + 0.5)) / ((half_d + n) * (n + 1.));
        }
        scale * (1. - decay).sqrt() * sum
    };
    let b = initial - a;
    let c = (b.val().abs() > 1e-10 * initial.val().max(a.val()) && ((level - a) / b).val() > 1e-11)
        .then(|| -kappa * ((level - a) / b).ln());
    checked(a, b, level, c)
}

fn heston_hw_cross_covariance<T: Real>(p: &HestonHullWhiteParams<T>, t: T, base: T) -> T {
    // The undated model fixes c at kappa instead of matching a third time.
    let (a_go, b_go, _) = grzelak_oosterlee_sqrt_v_params(p.v0, p.kappa_v, p.theta_v, p.xi_v);
    let int0 = hw_exp_b_integral(p.kappa_r, T::zero(), t);
    let int1 = hw_exp_b_integral(p.kappa_r, p.kappa_v, t);
    p.rho_sr * p.eta_r * 2.0 * ((a_go - base) * int0 + b_go * int1)
}

fn heston_hw_hybrid_setup<T: Real>(
    p: &HestonHullWhiteParams<T>,
    expiry: T,
) -> Result<(HestonParams<T>, HybridVariance<T>), ModelsError> {
    let h = HestonParams {
        v0: p.v0,
        kappa: p.kappa_v,
        theta: p.theta_v,
        sigma_v: p.xi_v,
        rho: p.rho_sv,
    };
    if !h.is_valid()
        || ![p.kappa_r, p.eta_r, expiry]
            .iter()
            .all(|v| v.all_lanes_finite() && v.val() >= 0.)
        || !p.rho_sr.all_lanes_finite()
        || !ql_math::is_psd_correlation3(p.rho_sv.val(), p.rho_sr.val(), 0.)
    {
        return Err(ModelsError::InvalidInput(
            "invalid Heston-Hull-White parameters or correlation",
        ));
    }
    let t = expiry;
    let base = gaussian_base(&h, p.rho_sr);
    let rate_var =
        AnalyticBsmHullWhiteEngine::effective_variance(base, p.kappa_r, p.eta_r, p.rho_sr, t);
    let cross = if passive_zero(p.rho_sr) || passive_zero(p.eta_r) || zero_variance(&h) {
        T::zero()
    } else {
        heston_hw_cross_covariance(p, t, base)
    };
    Ok((h, HybridVariance::new(&h, rate_var + cross, t, base)?))
}

// A negative rate correction can almost cancel a flat spot variance.
// Integrate the common volatility with the rate factor and keep the
// remaining mean reversion and cross sensitivities separate.
pub(crate) fn gaussian_base<T: Real>(h: &HestonParams<T>, rho: T) -> T {
    if rho.val() < 0. && h.sigma_v.val() == 0. && h.v0.val() > 0. && h.v0.val() == h.theta.val() {
        h.v0.sqrt()
    } else {
        T::zero()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HybridVariance<T> {
    Gaussian(T),
    Fourier(T),
}

impl<T: Real> HybridVariance<T> {
    pub(crate) fn new(
        h: &HestonParams<T>,
        adjustment: T,
        t: T,
        base: T,
    ) -> Result<Self, ModelsError> {
        if h.sigma_v.val() == 0. || zero_variance(h) {
            let remaining = if base.val() == 0. {
                h.average_variance(t)
            } else {
                (h.theta - h.v0) * ql_math::ou_moments::mean_reverting_weights(h.kappa * t).1
            };
            let total = remaining * t + adjustment;
            if total.val() < 0. || !total.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "invalid total BSM-Hull-White variance",
                ));
            }
            return Ok(Self::Gaussian(total));
        }
        // The quadratic exponent of a negative adjustment would overwhelm
        // the Heston transform's linear-in-|u| decay.
        if adjustment.val() < 0. || !adjustment.all_lanes_finite() {
            return Err(ModelsError::InvalidInput(
                "H1-HW Fourier variance adjustment must be finite and nonnegative",
            ));
        }
        Ok(Self::Fourier(adjustment))
    }
    pub(crate) fn transform(
        self,
        h: &HestonParams<T>,
        u: Complex<T>,
        t: T,
        carry: T,
    ) -> Complex<T> {
        let iu = Complex::i() * u;
        let decay = |v: T| (u * v) * (u + Complex::i()) * T::from_f64(0.5);
        let drift = iu * carry;
        match self {
            Self::Fourier(addon) => h.log_char_func(u, t, drift - decay(addon)).exp(),
            Self::Gaussian(total) => {
                let mut exponent = drift - decay(total);
                if h.sigma_v.has_nonzero_derivative_lanes() && !zero_variance(h) {
                    // Retain the Riccati derivatives of active xi at zero.
                    let correction = h.log_char_func(u, t, decay(h.average_variance(t) * t));
                    exponent = exponent
                        + (correction
                            - Complex::from_f64(correction.re.val(), correction.im.val()));
                }
                exponent.exp()
            }
        }
    }
}

/// Checked H1–HW characteristic function. The undated exponential
/// approximation uses the variance mean-reversion speed for its decay.
pub fn try_h1_hw_char_func_unit_spot<T: Real>(
    u: f64,
    expiry: T,
    rate: T,
    div: T,
    p: &HestonHullWhiteParams<T>,
) -> Result<(T, T), ModelsError> {
    TapeScope::rollback_on_err(|| {
        if !u.is_finite() || !rate.all_lanes_finite() || !div.all_lanes_finite() {
            return Err(ModelsError::InvalidInput(
                "invalid H1-HW frequency or carry",
            ));
        }
        let (h, addon) = heston_hw_hybrid_setup(p, expiry)?;
        let out = addon.transform(&h, Complex::from_f64(u, 0.), expiry, (rate - div) * expiry);
        (out.re.all_lanes_finite() && out.im.all_lanes_finite())
            .then_some((out.re, out.im))
            .ok_or(ModelsError::InvalidInput("non-finite H1-HW transform"))
    })
}

/// Returns two NaNs when [`try_h1_hw_char_func_unit_spot`] fails.
pub fn h1_hw_char_func_unit_spot<T: Real>(
    u: f64,
    expiry: T,
    rate: T,
    div: T,
    p: &HestonHullWhiteParams<T>,
) -> (T, T) {
    try_h1_hw_char_func_unit_spot(u, expiry, rate, div, p)
        .unwrap_or_else(|_| (T::from_f64(f64::NAN), T::from_f64(f64::NAN)))
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CosHestonHullWhiteEngine {
    pub n_terms: usize,
    pub l_trunc: f64,
}
impl Default for CosHestonHullWhiteEngine {
    fn default() -> Self {
        Self {
            n_terms: 160,
            l_trunc: 12.0,
        }
    }
}
impl CosHestonHullWhiteEngine {
    /// Checked single-strike H1–HW price. For a negative Fourier variance
    /// adjustment and stochastic volatility, use a full HHW model instead.
    #[allow(clippy::too_many_arguments)]
    pub fn try_price<T: Real>(
        &self,
        p: &HestonHullWhiteParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        self.try_price_strip(p, spot, &[strike], rate, div, expiry, is_call)
            .map(|row| row[0])
    }

    /// Returns NaN on a failed [`Self::try_price`].
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        &self,
        p: &HestonHullWhiteParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        self.try_price(p, spot, strike, rate, div, expiry, is_call)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_strip<T: Real>(
        &self,
        p: &HestonHullWhiteParams<T>,
        spot: T,
        strikes: &[T],
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Vec<T> {
        self.try_price_strip(p, spot, strikes, rate, div, expiry, is_call)
            .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); strikes.len()])
    }

    /// Price a complete strike strip or restore the caller's tape on error.
    #[allow(clippy::too_many_arguments)]
    pub fn try_price_strip<T: Real>(
        &self,
        p: &HestonHullWhiteParams<T>,
        spot: T,
        strikes: &[T],
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Result<Vec<T>, ModelsError> {
        TapeScope::rollback_on_err(|| {
            if ![spot, rate, div].iter().all(Real::all_lanes_finite)
                || spot.val() < 0.
                || strikes
                    .iter()
                    .any(|k| !k.all_lanes_finite() || k.val() < 0.)
            {
                return Err(ModelsError::InvalidInput(
                    "invalid H1-HW spot, strikes or carry",
                ));
            }
            let (h, variance) = heston_hw_hybrid_setup(p, expiry)?;
            let market = CosMarket::new(spot, rate, div, expiry, is_call);
            let prices = match variance {
                HybridVariance::Gaussian(total) => {
                    let price = gaussian_at_variance(h, total, market);
                    strikes.iter().copied().map(price).collect()
                }
                HybridVariance::Fourier(hyb) => {
                    if !(1..=65_536).contains(&self.n_terms)
                        || !self.l_trunc.is_finite()
                        || self.l_trunc <= 0.
                    {
                        return Err(ModelsError::InvalidInput("invalid H1-HW COS expansion"));
                    }
                    CosHestonEngine {
                        n_terms: self.n_terms,
                        l_trunc: self.l_trunc,
                    }
                    .expansion(market, &h, (-hyb * 0.5, hyb, T::zero()))
                    .strip(
                        strikes,
                        |u| variance.transform(&h, u, expiry, T::zero()),
                        crate::cos::CosStripTermLimit::STANDARD,
                    )
                }
            };
            prices
                .iter()
                .all(Real::all_lanes_finite)
                .then_some(prices)
                .ok_or(ModelsError::InvalidInput(
                    "unrepresentable H1-HW COS price or sensitivity",
                ))
        })
    }
}
