use crate::quadrature::gauss_legendre;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LinearTsrCmsPricer<T: Real> {
    pub mean_reversion: T,
}
impl<T: Real> LinearTsrCmsPricer<T> {
    fn g(&self, t: f64, tt: f64) -> T {
        let tau = (tt - t).max(0.);
        if (self.mean_reversion.val() * tau).abs() < 1e-6 {
            T::from_f64(tau) - self.mean_reversion * (tau * tau * 0.5)
                + self.mean_reversion * self.mean_reversion * (tau * tau * tau / 6.0)
        } else {
            (T::one() - (-self.mean_reversion * tau).exp()) / self.mean_reversion
        }
    }
    fn params<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
    ) -> (T, T, T, T, T) {
        if times.len() < 2 {
            return (
                T::zero(),
                T::zero(),
                T::zero(),
                T::zero(),
                curve.discount_factor(tpay),
            );
        }
        let mut a = T::zero();
        let mut gx = T::zero();
        let mut df_last = T::zero();
        let mut g_last = T::zero();
        for w in times.windows(2) {
            let tau = w[1] - w[0];
            let df2 = curve.discount_factor(w[1]);
            let g2 = self.g(tfix, w[1]);
            a += T::from_f64(tau) * df2;
            gx += T::from_f64(tau) * df2 * g2;
            df_last = df2;
            g_last = g2;
        }
        let df_pay = curve.discount_factor(tpay);
        let s = (curve.discount_factor(times[0]) - df_last) / a;
        let gamma = gx / a;
        let aa = df_pay * (gamma - self.g(tfix, tpay)) / (df_last * g_last + s * a * gamma);
        let bb = df_pay / a - aa * s;
        (s, a, aa, bb, df_pay)
    }
    fn psi(&self, s: T, k: T, tf: f64, vol: T, call: bool) -> T {
        let st = vol * tf.sqrt();
        let om = if call { 1. } else { -1. };
        let d = if st.val() > 1e-12 {
            (s - k) / st
        } else {
            T::zero()
        };
        T::from_f64(om) * (s - k) * (T::from_f64(om) * d).norm_cdf() + st * d.norm_pdf()
    }
    fn otm_psi(&self, s: T, k: T, tf: f64, vol: T) -> T {
        self.psi(s, k, tf, vol, k.val() >= s.val())
    }
    fn integrate_otm_psi<F: Fn(T) -> T>(&self, s: T, tfix: f64, lo: T, hi: T, smile: &F) -> T {
        let half_span = (hi - lo) * 0.5;
        let mut integral = T::zero();
        let rule = gauss_legendre(32);
        let nodes = rule.nodes();
        let weights = rule.weights();
        for q in 0..32 {
            let z = 0.5 * (nodes[q] + 1.0);
            let k = lo + (hi - lo) * z;
            integral += self.otm_psi(s, k, tfix, smile(k)) * half_span * weights[q];
        }
        integral
    }
    pub fn cms_caplet_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        strike: T,
        smile: impl Fn(T) -> T,
    ) -> T {
        let params = self.params(curve, tfix, tpay, times);
        self.cms_caplet_price_with_params(params, tfix, strike, smile)
    }
    fn cms_caplet_price_with_params<F: Fn(T) -> T>(
        &self,
        params: (T, T, T, T, T),
        tfix: f64,
        strike: T,
        smile: F,
    ) -> T {
        let (s, a, aa, bb, _) = params;
        let vol = smile(s);
        let width = vol * tfix.sqrt() * 6.;
        let lo = strike;
        let hi = (s + width).max_val(strike);
        let integral = self.integrate_otm_psi(s, tfix, lo, hi, &smile);
        let singular = (s - strike).max_val(T::zero()) * (aa * s + bb)
            + (aa * strike + bb) * self.otm_psi(s, strike, tfix, vol);
        a * (singular + T::from_f64(2.) * aa * integral)
    }
    pub fn cms_floorlet_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        strike: T,
        smile: impl Fn(T) -> T,
    ) -> T {
        let params = self.params(curve, tfix, tpay, times);
        self.cms_floorlet_price_with_params(params, tfix, strike, smile)
    }
    fn cms_floorlet_price_with_params<F: Fn(T) -> T>(
        &self,
        params: (T, T, T, T, T),
        tfix: f64,
        strike: T,
        smile: F,
    ) -> T {
        let (s, a, aa, bb, _) = params;
        let vol = smile(s);
        let width = vol * tfix.sqrt() * 6.;
        let lo = (s - width).min_val(strike);
        let hi = strike;
        let integral = self.integrate_otm_psi(s, tfix, lo, hi, &smile);
        let singular = (strike - s).max_val(T::zero()) * (aa * s + bb)
            + (aa * strike + bb) * self.otm_psi(s, strike, tfix, vol);
        a * (singular - T::from_f64(2.) * aa * integral)
    }
    pub fn cms_swaplet_rate<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        smile: impl Fn(T) -> T,
    ) -> T {
        let params = self.params(curve, tfix, tpay, times);
        let s = params.0;
        let df_pay = params.4;
        let cap = self.cms_caplet_price_with_params(params, tfix, s, &smile);
        let floor = self.cms_floorlet_price_with_params(params, tfix, s, &smile);
        s + (cap - floor) / df_pay
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkovFunctionalSwaptionSpec<T: Real = f64> {
    pub expiry: f64,
    pub payment_times: Vec<f64>,
    pub mean_reversion: T,
    pub atm_normal_vol: T,
    pub sabr_rho: T,
    pub sabr_nu: T,
    pub strike: T,
    pub notional: T,
    pub is_payer: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MarkovFunctionalValuation<T: Real> {
    pub swaption_npv: T,
    pub digital_call_pv: T,
    pub cms_swaplet_rate: T,
    pub forward_swap_rate: T,
    pub annuity: T,
}

pub fn price_markov_functional_1f<T: Real>(
    spec: &MarkovFunctionalSwaptionSpec<T>,
    curve: &impl YieldTermStructure<T>,
    n_gauss_hermite: usize,
) -> MarkovFunctionalValuation<T> {
    let te = spec.expiry.max(1e-6);
    let mut ann0 = T::zero();
    let mut prev_t = te;
    let mut last_t = te;
    let mut active_pairs: Vec<(f64, T)> = Vec::with_capacity(spec.payment_times.len());
    let mut active_times: Vec<f64> = Vec::with_capacity(spec.payment_times.len());
    for &t in &spec.payment_times {
        if t <= te {
            continue;
        }
        let tau = (t - prev_t).max(0.0);
        let df_t = curve.discount_factor(t);
        ann0 += df_t * tau;
        active_pairs.push((tau, df_t));
        active_times.push(t);
        prev_t = t;
        last_t = t;
    }
    if ann0.val() <= 1e-14 || last_t <= te {
        return MarkovFunctionalValuation {
            swaption_npv: T::zero(),
            digital_call_pv: T::zero(),
            cms_swaplet_rate: T::zero(),
            forward_swap_rate: T::zero(),
            annuity: T::zero(),
        };
    }
    let p_te = curve.discount_factor(te);
    let p_tn = active_pairs
        .last()
        .map(|(_, df)| *df)
        .unwrap_or_else(T::zero);
    let s0 = (p_te - p_tn) / ann0;

    let n_q = n_gauss_hermite.clamp(8, 32);
    let rule = gauss_legendre(n_q);
    let gl_x = rule.nodes();
    let gl_w = rule.weights();
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let mut z_nodes = Vec::with_capacity(n_q);
    let mut n_weights = Vec::with_capacity(n_q);
    let mut w_norm = 0.0;
    for (&x, &w) in gl_x.iter().zip(gl_w.iter()) {
        let z = 4.5 * x;
        let pdf = (-0.5 * z * z).exp() * inv_sqrt_2pi;
        let nw = 4.5 * w * pdf;
        z_nodes.push(z);
        n_weights.push(nw);
        w_norm += nw;
    }
    for nw in &mut n_weights {
        *nw /= w_norm.max(1e-14);
    }

    let g_hw = |t1: f64, t2: f64| -> T {
        let tau = (t2 - t1).max(0.0);
        let kt = spec.mean_reversion * tau;
        if kt.val().abs() < 1e-5 {
            let t = T::from_f64(tau);
            t - spec.mean_reversion * (t * t * 0.5)
                + spec.mean_reversion * spec.mean_reversion * (t * t * t / 6.0)
        } else {
            -(-kt).exp_m1() / spec.mean_reversion
        }
    };
    let g_tn = g_hw(te, last_t);
    let sig_x = spec.atm_normal_vol * te.sqrt();

    let mut defl_ann = [T::zero(); 32];
    let mut raw_bond = [T::zero(); 32];
    for (idx, &(tau, df_t)) in active_pairs.iter().enumerate() {
        let t = active_times[idx];
        let p0_ratio = df_t / p_tn.max_val(T::from_f64(1e-12));
        let dg = g_hw(te, t) - g_tn;
        let neg_dg_sig_x = -dg * sig_x;
        let mut mean_bond = T::zero();
        for q in 0..n_q {
            let b_q = (neg_dg_sig_x * z_nodes[q]).exp();
            raw_bond[q] = b_q;
            mean_bond += b_q * n_weights[q];
        }
        let scale = p0_ratio / mean_bond.max_val(T::from_f64(1e-12));
        for q in 0..n_q {
            defl_ann[q] += raw_bond[q] * scale * tau;
        }
    }

    let mut sum_ann_w = T::zero();
    for q in 0..n_q {
        sum_ann_w += defl_ann[q] * n_weights[q];
    }
    let mut w_ann = [T::zero(); 32];
    let inv_sum_ann_w = T::one() / sum_ann_w.max_val(T::from_f64(1e-12));
    for q in 0..n_q {
        w_ann[q] = defl_ann[q] * n_weights[q] * inv_sum_ann_w;
    }

    let mut s_raw = [T::zero(); 32];
    let mut mean_s_ann = T::zero();
    let c2_coef = spec.sabr_rho * spec.sabr_nu * sig_x * (te.sqrt() * 0.5);
    let c3_coef = spec.sabr_nu * spec.sabr_nu * sig_x * (te / 6.0);
    for q in 0..n_q {
        let z = z_nodes[q];
        let sr = s0 + sig_x * z + c2_coef * (z * z - 1.0) + c3_coef * (z * z * z - 3.0 * z);
        s_raw[q] = sr;
        mean_s_ann += w_ann[q] * sr;
    }
    let shift = s0 - mean_s_ann;

    let mut raw_cms_w = [T::zero(); 32];
    let mut sum_cms_w = T::zero();
    let g_tn_sig_x = g_tn * sig_x;
    for q in 0..n_q {
        let cw = (g_tn_sig_x * z_nodes[q]).exp() * n_weights[q];
        raw_cms_w[q] = cw;
        sum_cms_w += cw;
    }
    let inv_sum_cms_w = T::one() / sum_cms_w.max_val(T::from_f64(1e-12));

    let eps = T::from_f64(1e-6);
    let mut unit_swaption = T::zero();
    let mut unit_digital = T::zero();
    let mut cms_rate = T::zero();
    let eps_sq = eps * eps;
    for q in 0..n_q {
        let s_q = s_raw[q] + shift;
        let diff = if spec.is_payer {
            s_q - spec.strike
        } else {
            spec.strike - s_q
        };
        let payoff = (diff + (diff * diff + eps_sq).sqrt()) * 0.5;
        unit_swaption += w_ann[q] * payoff;
        let dig_diff = s_q - spec.strike;
        let dig = T::from_f64(0.5) * (T::one() + dig_diff / (dig_diff * dig_diff + eps_sq).sqrt());
        unit_digital += w_ann[q] * dig;
        let w_cms_q = raw_cms_w[q] * inv_sum_cms_w;
        cms_rate += w_cms_q * s_q;
    }

    MarkovFunctionalValuation {
        swaption_npv: spec.notional * ann0 * unit_swaption,
        digital_call_pv: spec.notional * ann0 * unit_digital,
        cms_swaplet_rate: cms_rate,
        forward_swap_rate: s0,
        annuity: ann0,
    }
}
