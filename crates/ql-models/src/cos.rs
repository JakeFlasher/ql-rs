use crate::DoubleHestonParams;
use crate::{BatesParams, Complex, HestonParams};
use ql_ad::Real;
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CosHestonEngine {
    pub n_terms: usize,
    pub l_trunc: f64,
}
impl Default for CosHestonEngine {
    fn default() -> Self {
        Self {
            n_terms: 160,
            l_trunc: 12.,
        }
    }
}

/// Integrated variance mean and log-return variance for every Heston-family COS path.
/// Keeping this in one helper prevents the single-strike, strip, and double
/// Heston implementations from drifting apart at the small-kappa boundary.
/// COS widths still use the c4=c2²/4 proxy, not an exact fourth cumulant.
fn cir_cumulants_params<T: Real>(v0: T, theta: T, sigma_v: T, kappa: T, rho: T, t: T) -> (T, T) {
    let x = kappa * t;
    let [g1, h1, _, _, g11, h11] = crate::heston::cir_riccati_integrals(x);
    let decay = crate::short_rate::decay_integral_ratio(x);
    let mean_var = t * if x.val().abs() < 1.0 {
        v0 + (theta - v0) * x * (decay - g1)
    } else {
        theta + (v0 - theta) * decay
    };
    // Only the sigma and sigma² Riccati coefficients contribute to u².
    // In particular c2(0)=v0*T-rho*sigma*v0*T²/2+sigma²*v0*T³/12.
    let c2 = mean_var - rho * sigma_v * t * t * (v0 * g1 + x * theta * h1)
        + sigma_v * sigma_v * t * t * t * (v0 * g11 + x * theta * h11) * 0.25;
    (mean_var, c2)
}

fn double_heston_cos_window<T: Real>(
    params: &DoubleHestonParams<T>,
    rate: T,
    div: T,
    expiry: T,
    l_trunc: f64,
) -> (T, T) {
    let t = expiry.max_val(T::from_f64(1e-8));
    let (mv1, c2_1) = cir_cumulants_params(
        params.factor1.v0,
        params.factor1.theta,
        params.factor1.sigma_v,
        params.factor1.kappa,
        params.factor1.rho,
        t,
    );
    let (mv2, c2_2) = cir_cumulants_params(
        params.factor2.v0,
        params.factor2.theta,
        params.factor2.sigma_v,
        params.factor2.kappa,
        params.factor2.rho,
        t,
    );
    let mean_var = mv1 + mv2;
    let c2 = c2_1 + c2_2;
    let c4 = (c2 * c2 * 0.25).max_val(T::zero());
    let var = c2.max_val(T::from_f64(1e-12));
    let c1 = (rate - div) * t - mean_var * 0.5;
    let w = T::from_f64(l_trunc) * (var + c4.sqrt()).sqrt();
    (c1 - w, c1 + w)
}

fn bates_jump_cumulants<T: Real>(p: &BatesParams<T>, expiry: T) -> (T, T) {
    (
        p.lambda * (p.mu_j * p.mu_j + p.sigma_j * p.sigma_j) * expiry,
        p.lambda * (p.mu_j + T::one() - (p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp()) * expiry,
    )
}

pub(crate) fn cos_put_vk<T: Real>(a: T, b: T, a_exp: T, width: T, n: usize, om: T) -> T {
    if a.val() >= 0.0 {
        return T::zero();
    }
    let upper = b.min_val(T::zero());
    let angle = om * (upper - a);
    let sin = angle.sin();
    let psi = if n == 0 { upper - a } else { sin / om };
    let chi = (upper.exp() * (angle.cos() + om * sin) - a_exp) / (T::one() + om * om);
    T::from_f64(2.0) / width * (-chi + psi)
}

#[derive(Clone, Copy)]
pub(crate) enum CosStripTermLimit {
    RejectOver { max_terms: usize, max_work: usize },
    Clamp(usize),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_single_kernel<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
    mut cf: F,
    n_terms: usize,
    spot: T,
    strike: T,
    window: (T, T),
    df_r: T,
    df_q: T,
    is_call: bool,
) -> T {
    let x0 = (spot / strike).ln();
    let (a, b) = (window.0 + x0, window.1 + x0);
    let width = b - a;
    let a_exp = a.exp();
    let mut put = T::zero();
    for n in 0..n_terms {
        let om = T::from_f64(n as f64 * std::f64::consts::PI) / width;
        let ph_n = cf(Complex::from_real(om));
        let vk = cos_put_vk(a, b, a_exp, width, n, om);
        let phase = Complex::new(T::zero(), om * (x0 - a)).exp();
        let term = (ph_n * phase).re * vk;
        put += if n == 0 { term * 0.5 } else { term };
    }
    let put = strike * df_r * put;
    if is_call {
        put + spot * df_q - strike * df_r
    } else {
        put
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_strip_kernel<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
    mut cf: F,
    n_terms: usize,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    window: (T, T),
    is_call: bool,
    limit: CosStripTermLimit,
) -> Vec<T> {
    let Some(&first) = strikes.first() else {
        return Vec::new();
    };
    let mut min_x0 = (spot / first).ln();
    let mut max_x0 = min_x0;
    for &strike in &strikes[1..] {
        let x0 = (spot / strike).ln();
        min_x0 = min_x0.min_val(x0);
        max_x0 = max_x0.max_val(x0);
    }
    // Endpoints remain in T; only the discrete work count uses primal values.
    let (a, b) = (window.0 + min_x0, window.1 + max_x0);
    let width = b - a;
    let required = (n_terms as f64 * (width / (window.1 - window.0)).val()).ceil();
    let n_terms = match limit {
        CosStripTermLimit::RejectOver {
            max_terms,
            max_work,
        } => {
            // Do not silently undersample an excessively wide union.
            if !required.is_finite() || required > max_terms as f64 {
                return vec![T::from_f64(f64::NAN); strikes.len()];
            }
            let n_terms = (required as usize).max(n_terms);
            if n_terms
                .checked_mul(strikes.len())
                .is_none_or(|work| work > max_work)
            {
                return vec![T::from_f64(f64::NAN); strikes.len()];
            }
            n_terms
        }
        CosStripTermLimit::Clamp(max_terms) => (required as usize).max(n_terms).min(max_terms),
    };
    let a_exp = a.exp();
    let mut terms = Vec::with_capacity(n_terms);
    for n in 0..n_terms {
        let om = T::from_f64(n as f64 * std::f64::consts::PI) / width;
        let ph_n = cf(Complex::from_real(om));
        let vk = cos_put_vk(a, b, a_exp, width, n, om);
        terms.push((om, ph_n, vk));
    }
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let spot_df_q = spot * df_q;
    strikes
        .iter()
        .map(|&strike| {
            let x0 = (spot / strike).ln();
            let mut put = T::zero();
            for (n, (om, ph_n, vk)) in terms.iter().enumerate() {
                let phase = Complex::new(T::zero(), *om * (x0 - a)).exp();
                let term = (*ph_n * phase).re * *vk;
                put += if n == 0 { term * 0.5 } else { term };
            }
            let put = strike * df_r * put;
            if is_call {
                put + spot_df_q - strike * df_r
            } else {
                put
            }
        })
        .collect()
}

/// Convenience entry point for callers that want a configured COS Heston
/// price without constructing an engine object.
#[allow(clippy::too_many_arguments)]
pub fn heston_cos_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    params: &HestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> T {
    CosHestonEngine { n_terms, l_trunc }.price(params, spot, strike, rate, div, expiry, is_call)
}

impl CosHestonEngine {
    #[allow(clippy::too_many_arguments)]
    fn heston_cos_window<T: Real>(
        &self,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        rate: T,
        div: T,
        expiry: T,
        jump_variance: T,
        jump_drift: T,
    ) -> (T, T) {
        let t = expiry.max_val(T::from_f64(1e-8));
        let (mean_var, c2) = cir_cumulants_params(v0, theta, sigma_v, kappa, rho, t);
        let c4 = (c2 * c2 * 0.25).max_val(T::zero());
        let var = (c2 + jump_variance).max_val(T::from_f64(1e-12));
        let c1 = (rate - div) * t - mean_var * 0.5 + jump_drift;
        let w = T::from_f64(self.l_trunc) * (var + c4.sqrt()).sqrt();
        (c1 - w, c1 + w)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        self.price_single_impl_extra(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.v0,
            p.theta,
            p.sigma_v,
            p.kappa,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            T::zero(),
            T::zero(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_bates<T: Real>(
        &self,
        p: &BatesParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let (jump_variance, jump_drift) = bates_jump_cumulants(p, expiry);
        self.price_single_impl_extra(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.heston.v0,
            p.heston.theta,
            p.heston.sigma_v,
            p.heston.kappa,
            p.heston.rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            jump_variance,
            jump_drift,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_strikes<T: Real>(
        &self,
        p: &HestonParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        self.price_impl(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.v0,
            p.theta,
            p.sigma_v,
            p.kappa,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_bates_strikes<T: Real>(
        &self,
        p: &BatesParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        let (jump_variance, jump_drift) = bates_jump_cumulants(p, expiry);
        self.price_impl_extra(
            |u| p.char_func_unit_spot(u, rate, div, expiry),
            p.heston.v0,
            p.heston.theta,
            p.heston.sigma_v,
            p.heston.kappa,
            p.heston.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            jump_variance,
            jump_drift,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_impl<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
    ) -> Vec<T> {
        self.price_impl_extra(
            cf,
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            T::zero(),
            T::zero(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_impl_extra<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        mut cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strikes: &[T],
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
    ) -> Vec<T> {
        if strikes.len() == 1 {
            return vec![self.price_single_impl_extra(
                cf,
                v0,
                theta,
                sigma_v,
                kappa,
                rho,
                spot,
                rate,
                div,
                expiry,
                strikes[0],
                is_call,
                jump_variance,
                jump_drift,
            )];
        }
        let window = self.heston_cos_window(
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            rate,
            div,
            expiry,
            jump_variance,
            jump_drift,
        );
        cos_price_strip_kernel(
            &mut cf,
            self.n_terms,
            spot,
            strikes,
            rate,
            div,
            expiry,
            window,
            is_call,
            CosStripTermLimit::RejectOver {
                max_terms: 65_536,
                max_work: 16_777_216,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_single_impl_extra<T: Real, F: FnMut(Complex<T>) -> Complex<T>>(
        &self,
        mut cf: F,
        v0: T,
        theta: T,
        sigma_v: T,
        kappa: T,
        rho: T,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strike: T,
        is_call: bool,
        jump_variance: T,
        jump_drift: T,
    ) -> T {
        let window = self.heston_cos_window(
            v0,
            theta,
            sigma_v,
            kappa,
            rho,
            rate,
            div,
            expiry,
            jump_variance,
            jump_drift,
        );
        let df_r = (-rate * expiry).exp();
        let df_q = (-div * expiry).exp();
        cos_price_single_kernel(
            &mut cf,
            self.n_terms,
            spot,
            strike,
            window,
            df_r,
            df_q,
            is_call,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn double_heston_cos_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    params: &DoubleHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> T {
    let window = double_heston_cos_window(params, rate, div, expiry, l_trunc);
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    cos_price_single_kernel(
        |u| params.char_func_unit_spot(u, rate, div, expiry),
        n_terms,
        spot,
        strike,
        window,
        df_r,
        df_q,
        is_call,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn double_heston_cos_strip_prices<T: Real>(
    spot: T,
    strikes: &[T],
    expiry: T,
    rate: T,
    div: T,
    params: &DoubleHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    is_call: bool,
) -> Vec<T> {
    let window = double_heston_cos_window(params, rate, div, expiry, l_trunc);
    cos_price_strip_kernel(
        |u| params.char_func_unit_spot(u, rate, div, expiry),
        n_terms,
        spot,
        strikes,
        rate,
        div,
        expiry,
        window,
        is_call,
        CosStripTermLimit::RejectOver {
            max_terms: 65_536,
            max_work: 16_777_216,
        },
    )
}
