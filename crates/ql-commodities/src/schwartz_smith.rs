use ql_ad::{Jet2Term, Real, ScaledJetCoeff};

#[inline]
fn lift_maclaurin<T: Real>(x: T, coefficients: &[f64]) -> T {
    let x0 = x.val();
    let (mut f0, mut f1, mut f2) = (0.0, 0.0, 0.0);
    for &coefficient in coefficients.iter().rev() {
        f2 = f2 * x0 + 2.0 * f1;
        f1 = f1 * x0 + f0;
        f0 = f0 * x0 + coefficient;
    }
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return T::from_f64(f0);
        }
        return T::from_f64(f0) + (x - x0) * f1;
    }
    T::lift_jet2::<1>(
        &[x],
        f0,
        &Jet2Term {
            grad: [ScaledJetCoeff::from_f64(f1)],
            hess: [[ScaledJetCoeff::from_f64(f2)]],
        },
    )
}

// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
pub(crate) fn decay_ratio<T: Real>(x: T) -> T {
    const COEFFICIENTS: [f64; 25] = {
        let mut c = [0.0; 25];
        c[0] = 1.0;
        let mut n = 1;
        while n < c.len() {
            c[n] = -c[n - 1] / (n + 1) as f64;
            n += 1;
        }
        c
    };
    if x.val().abs() <= 0.5 {
        lift_maclaurin(x, &COEFFICIENTS)
    } else {
        -(-x).exp_m1() / x
    }
}
pub(crate) fn log_ratio<T: Real>(r: T) -> T {
    const COEFFICIENTS: [f64; 45] = {
        let mut c = [0.0; 45];
        let mut sign = 1.0;
        let mut n = 0;
        while n < c.len() {
            c[n] = sign / (n + 1) as f64;
            sign = -sign;
            n += 1;
        }
        c
    };
    if r.val().abs() <= 0.25 {
        lift_maclaurin(r, &COEFFICIENTS)
    } else {
        // Normalize the denominator to reduce reverse-Hessian cancellation.
        let scale = r.val();
        (r.ln_1p() / scale) / (r / scale)
    }
}
pub(crate) fn annuity<T: Real>(r: T, n: usize) -> T {
    if n == 0 {
        return T::zero();
    }
    let n = n as f64;
    decay_ratio(r.ln_1p() * n) * log_ratio(r) * n
}

use ql_instruments::OptionType;
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SchwartzSmithError {
    #[error("invalid Schwartz-Smith calibration input: {0}")]
    InvalidInput(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmith2F<T: Real> {
    pub chi0: T,
    pub xi0: T,
    pub kappa: T,
    pub sigma_chi: T,
    pub mu_xi: T,
    pub sigma_xi: T,
    pub rho: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSchwartzSmith2F {
    pub model: SchwartzSmith2F<f64>,
    pub market_times: Vec<f64>,
    pub market_futures: Vec<f64>,
    pub option_times: Vec<f64>,
    pub option_maturities: Vec<f64>,
    pub market_variances: Vec<f64>,
    pub sensitivity: ql_ad::IftSystemSensitivity,
}
impl CalibratedSchwartzSmith2F {
    fn unpack(p: &[f64; 6], mu_xi: f64) -> SchwartzSmith2F<f64> {
        SchwartzSmith2F {
            chi0: p[0],
            xi0: p[1],
            kappa: p[2].max(1e-4),
            sigma_chi: p[3].max(1e-4),
            mu_xi,
            sigma_xi: p[4].max(1e-4),
            rho: p[5].clamp(-0.995, 0.995),
        }
    }
    pub fn calibrate(
        market_times: &[f64],
        market_futures: &[f64],
        option_times: &[f64],
        option_maturities: &[f64],
        market_variances: &[f64],
        initial: SchwartzSmith2F<f64>,
    ) -> Result<Self, String> {
        if market_times.len() != market_futures.len()
            || option_times.len() != option_maturities.len()
            || option_times.len() != market_variances.len()
            || market_times.is_empty()
            || market_times.len() + market_variances.len() < 6
            || market_times
                .iter()
                .zip(market_futures)
                .any(|(&t, &f)| !t.is_finite() || t < 0.0 || !f.is_finite() || f <= 0.0)
            || market_times.windows(2).any(|w| w[1] <= w[0])
            || option_times
                .iter()
                .zip(option_maturities)
                .zip(market_variances)
                .any(|((&t, &m), &v)| {
                    !t.is_finite()
                        || !m.is_finite()
                        || !v.is_finite()
                        || t < 0.0
                        || m < t
                        || v < 0.0
                })
            || ![
                initial.chi0,
                initial.xi0,
                initial.kappa,
                initial.sigma_chi,
                initial.mu_xi,
                initial.sigma_xi,
                initial.rho,
            ]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err("invalid Schwartz-Smith calibration input".into());
        }
        let m_fut = market_futures.len();
        let m_opt = market_variances.len();
        let m_tot = m_fut + m_opt;
        let mu_xi = initial.mu_xi;
        let mut p = [
            initial.chi0,
            initial.xi0,
            initial.kappa.max(0.05),
            initial.sigma_chi.max(0.02),
            initial.sigma_xi.max(0.02),
            initial.rho.clamp(-0.95, 0.95),
        ];
        let eval_res = |params: &[f64; 6]| -> Vec<f64> {
            let mdl = Self::unpack(params, mu_xi);
            let mut r = Vec::with_capacity(m_tot);
            for (k, &t) in market_times.iter().enumerate() {
                r.push(mdl.futures_price(t) - market_futures[k]);
            }
            for k in 0..m_opt {
                r.push(
                    mdl.log_futures_variance(option_times[k], option_maturities[k])
                        - market_variances[k],
                );
            }
            r
        };
        let eval_jac = |params: &[f64; 6]| -> nalgebra::DMatrix<f64> {
            type D = ql_ad::Dual<6>;
            let mdl = SchwartzSmith2F {
                chi0: D::variable(params[0], 0),
                xi0: D::variable(params[1], 1),
                kappa: D::variable(params[2].max(1e-4), 2),
                sigma_chi: D::variable(params[3].max(1e-4), 3),
                mu_xi: D::from_value(mu_xi),
                sigma_xi: D::variable(params[4].max(1e-4), 4),
                rho: D::variable(params[5].clamp(-0.995, 0.995), 5),
            };
            let mut jac = nalgebra::DMatrix::zeros(m_tot, 6);
            for (k, &t) in market_times.iter().enumerate() {
                let v = mdl.futures_price(D::from_f64(t));
                for j in 0..6 {
                    jac[(k, j)] = v.d[j];
                }
            }
            for k in 0..m_opt {
                let v = mdl.log_futures_variance(
                    D::from_f64(option_times[k]),
                    D::from_f64(option_maturities[k]),
                );
                for j in 0..6 {
                    jac[(m_fut + k, j)] = v.d[j];
                }
            }
            jac
        };
        let mut damp = 1e-3_f64;
        let mut r_vec = nalgebra::DVector::from_vec(eval_res(&p));
        let mut loss = r_vec.dot(&r_vec);
        let mut jac = eval_jac(&p);
        for _ in 0..40 {
            if loss < 1e-22 {
                break;
            }
            let jtj = jac.transpose() * &jac + nalgebra::DMatrix::identity(6, 6) * damp;
            let jtr = jac.transpose() * &r_vec;
            if let Some(step) = jtj.lu().solve(&jtr) {
                let mut cand = p;
                for j in 0..6 {
                    cand[j] -= step[j];
                }
                cand[2] = cand[2].max(1e-4);
                cand[3] = cand[3].max(1e-4);
                cand[4] = cand[4].max(1e-4);
                cand[5] = cand[5].clamp(-0.995, 0.995);
                let cand_r = nalgebra::DVector::from_vec(eval_res(&cand));
                let cand_loss = cand_r.dot(&cand_r);
                if cand_loss < loss {
                    p = cand;
                    r_vec = cand_r;
                    loss = cand_loss;
                    jac = eval_jac(&p);
                    damp = (damp * 0.5).max(1e-8);
                } else {
                    damp *= 4.0;
                }
            } else {
                damp *= 10.0;
            }
        }
        if !loss.is_finite() {
            return Err("Schwartz-Smith calibration produced a non-finite residual".into());
        }
        let quote_scale = market_futures
            .iter()
            .chain(market_variances)
            .map(|x| x.abs())
            .fold(1.0_f64, f64::max);
        if loss.sqrt() > 1e-8 * quote_scale * (m_tot as f64).sqrt() {
            return Err("Schwartz-Smith calibration did not converge".into());
        }
        if jac.iter().any(|x| !x.is_finite()) {
            return Err("Schwartz-Smith calibration Jacobian is non-finite".into());
        }
        let model = Self::unpack(&p, mu_xi);
        let j_theta = jac.transpose() * &jac + nalgebra::DMatrix::identity(6, 6) * 1e-8;
        let j_q = -jac.transpose();
        let sensitivity = ql_ad::IftSystemSensitivity::new(j_theta, j_q);
        Ok(Self {
            model,
            market_times: market_times.to_vec(),
            market_futures: market_futures.to_vec(),
            option_times: option_times.to_vec(),
            option_maturities: option_maturities.to_vec(),
            market_variances: market_variances.to_vec(),
            sensitivity,
        })
    }

    pub fn calibrate_typed(
        market_times: &[f64],
        market_futures: &[f64],
        option_times: &[f64],
        option_maturities: &[f64],
        market_variances: &[f64],
        initial: SchwartzSmith2F<f64>,
    ) -> Result<Self, SchwartzSmithError> {
        Self::calibrate(
            market_times,
            market_futures,
            option_times,
            option_maturities,
            market_variances,
            initial,
        )
        .map_err(SchwartzSmithError::InvalidInput)
    }
    pub fn futures_price<T: Real>(&self, t: T) -> T {
        let m = SchwartzSmith2F {
            chi0: T::from_f64(self.model.chi0),
            xi0: T::from_f64(self.model.xi0),
            kappa: T::from_f64(self.model.kappa),
            sigma_chi: T::from_f64(self.model.sigma_chi),
            mu_xi: T::from_f64(self.model.mu_xi),
            sigma_xi: T::from_f64(self.model.sigma_xi),
            rho: T::from_f64(self.model.rho),
        };
        m.futures_price(t)
    }
    pub fn futures_price_and_quote_delta(&self, t: f64) -> (f64, Vec<f64>) {
        type D = ql_ad::Dual<6>;
        let m = SchwartzSmith2F {
            chi0: D::variable(self.model.chi0, 0),
            xi0: D::variable(self.model.xi0, 1),
            kappa: D::variable(self.model.kappa, 2),
            sigma_chi: D::variable(self.model.sigma_chi, 3),
            mu_xi: D::from_value(self.model.mu_xi),
            sigma_xi: D::variable(self.model.sigma_xi, 4),
            rho: D::variable(self.model.rho, 5),
        };
        let v = m.futures_price(D::from_f64(t));
        (v.val, self.sensitivity.vjp(&v.d))
    }
}
impl<T: Real> SchwartzSmith2F<T> {
    fn b(z: T, t: T) -> T {
        t * decay_ratio(z * t)
    }
    pub fn a_term(&self, t: T) -> T {
        let chi = self.sigma_chi * self.sigma_chi * Self::b(self.kappa * 2.0, t);
        let cross = self.rho * self.sigma_chi * self.sigma_xi * Self::b(self.kappa, t) * 2.0;
        self.mu_xi * t + (chi + self.sigma_xi * self.sigma_xi * t + cross) * 0.5
    }
    pub fn futures_price(&self, t: T) -> T {
        (self.chi0 * (-self.kappa * t).exp() + self.xi0 + self.a_term(t)).exp()
    }
    pub fn log_futures_variance(&self, t_opt: T, t_fut: T) -> T {
        let dt = t_fut - t_opt;
        let e = (-self.kappa * dt).exp();
        e * e * self.sigma_chi * self.sigma_chi * Self::b(self.kappa * 2.0, t_opt)
            + self.sigma_xi * self.sigma_xi * t_opt
            + e * self.rho * self.sigma_chi * self.sigma_xi * Self::b(self.kappa, t_opt) * 2.0
    }
    pub fn price_futures_option(
        &self,
        t_opt: T,
        t_fut: T,
        strike: T,
        rate: T,
        option_type: OptionType,
    ) -> T {
        let f = self.futures_price(t_fut);
        let var = self.log_futures_variance(t_opt, t_fut).max_val(T::zero());
        let vol = if t_opt.val() > 0.0 {
            (var / t_opt).sqrt()
        } else {
            T::zero()
        };
        black76_price(
            f,
            strike,
            vol,
            t_opt,
            (-rate * t_opt).exp(),
            option_type.is_call(),
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GibsonSchwartz2F<T: Real = f64> {
    pub spot: T,
    pub convenience_yield0: T,
    pub rate: T,
    pub kappa: T,
    pub alpha_rn: T,
    pub sigma_spot: T,
    pub sigma_cy: T,
    pub rho: T,
}
impl<T: Real> GibsonSchwartz2F<T> {
    fn b(&self, t: T) -> T {
        t * decay_ratio(self.kappa * t)
    }
    fn int_b(kappa: T, t: T) -> T {
        let x = kappa * t;
        if x.val().abs() <= 0.5 {
            // sum (-x)^n/(n+2)! avoids cancellation in the full second-order jet.
            let mut p = T::one();
            for n in (3..=18).rev() {
                p = T::one() - x * p / n as f64;
            }
            t * t * p * 0.5
        } else {
            (x + (-x).exp_m1()) / (kappa * kappa)
        }
    }
    fn int_b2(kappa: T, t: T) -> T {
        let x = kappa * t;
        if x.val().abs() <= 0.5 {
            // Coefficient of (-x)^n is (2^(n+2)-2)/(n+3)!.
            let (mut power, mut sum) = (T::one(), T::from_f64(1.0 / 3.0));
            let (mut pow2, mut factorial) = (4.0, 6.0);
            for n in 1..=16 {
                power = -power * x;
                pow2 *= 2.0;
                factorial *= (n + 3) as f64;
                sum += power * ((pow2 - 2.0) / factorial);
            }
            t * t * t * sum
        } else {
            (t + T::from_f64(2.0) * (-x).exp_m1() / kappa
                - (-T::from_f64(2.0) * x).exp_m1() / (T::from_f64(2.0) * kappa))
                / (kappa * kappa)
        }
    }
    pub fn futures_price(&self, maturity: T) -> T {
        let t = maturity.max_val(T::zero());
        let b = self.b(t);
        let sigma_cy2 = self.sigma_cy * self.sigma_cy;
        let rho_sigma_spot_cy = self.rho * self.sigma_spot * self.sigma_cy;
        let var = sigma_cy2 * Self::int_b2(self.kappa, t)
            - T::from_f64(2.0) * rho_sigma_spot_cy * Self::int_b(self.kappa, t);
        self.spot
            * (-b * self.convenience_yield0
                + (self.rate - self.alpha_rn) * t
                + b * self.alpha_rn
                + var * 0.5)
                .exp()
    }
    pub fn log_futures_variance(&self, t_opt: T, t_fut: T) -> T {
        let t = t_opt.max_val(T::zero());
        let sigma_spot2 = self.sigma_spot * self.sigma_spot;
        let rho_sigma_spot_cy = self.rho * self.sigma_spot * self.sigma_cy;
        let sigma_cy2 = self.sigma_cy * self.sigma_cy;
        let lo = (t_fut - t).max_val(T::zero());
        let int_b = Self::int_b(self.kappa, t_fut) - Self::int_b(self.kappa, lo);
        let int_b2 = Self::int_b2(self.kappa, t_fut) - Self::int_b2(self.kappa, lo);
        let v = sigma_spot2 * t - T::from_f64(2.0) * rho_sigma_spot_cy * int_b + sigma_cy2 * int_b2;
        v.max_val(T::zero())
    }
    pub fn price_futures_option(
        &self,
        t_opt: T,
        t_fut: T,
        strike: T,
        option_type: ql_instruments::OptionType,
    ) -> T {
        let var = self.log_futures_variance(t_opt, t_fut);
        let vol = if t_opt.val() > 1e-14 {
            (var / t_opt).sqrt()
        } else {
            T::zero()
        };
        ql_vol::black76_price(
            self.futures_price(t_fut),
            strike,
            vol,
            t_opt,
            (-self.rate * t_opt).exp(),
            option_type.is_call(),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClewlowStricklandSwaptionSpec<T: Real = f64> {
    pub option_expiry: T,
    pub delivery_times: Vec<f64>,
    pub forward_prices: Vec<T>,
    pub delivery_weights: Vec<f64>,
    pub strike: T,
    pub rate: T,
    pub sigma_short: T,
    pub alpha_short: T,
    pub sigma_long: T,
    pub rho_factors: T,
    pub seasonal_vol_amp: T,
    pub is_payer_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClewlowStricklandValuation<T: Real> {
    pub npv: T,
    pub forward_swap_price: T,
    pub effective_strip_vol: T,
    pub first_contract_samuelson_vol: T,
    pub last_contract_samuelson_vol: T,
}

pub fn price_clewlow_strickland_strip_swaption<T: Real>(
    spec: &ClewlowStricklandSwaptionSpec<T>,
) -> ClewlowStricklandValuation<T> {
    let m = spec
        .delivery_times
        .len()
        .min(spec.forward_prices.len())
        .min(spec.delivery_weights.len());
    let te = spec.option_expiry.max_val(T::from_f64(1e-8));
    if m == 0 {
        return ClewlowStricklandValuation {
            npv: T::zero(),
            forward_swap_price: T::zero(),
            effective_strip_vol: T::zero(),
            first_contract_samuelson_vol: T::zero(),
            last_contract_samuelson_vol: T::zero(),
        };
    }

    let w_sum: f64 = spec.delivery_weights[..m].iter().sum::<f64>().max(1e-12);
    let mut w_norm = vec![0.0; m];
    let mut f_strip = T::zero();
    for i in 0..m {
        w_norm[i] = spec.delivery_weights[i] / w_sum;
        f_strip += spec.forward_prices[i] * w_norm[i];
    }

    let a = spec.alpha_short;
    let int_ss = te * decay_ratio(a * te * 2.0);
    let int_sl = te * decay_ratio(a * te);
    let sig_s2_int = spec.sigma_short * spec.sigma_short * int_ss;
    let rho_sl_int = spec.rho_factors * spec.sigma_short * spec.sigma_long * int_sl;
    let sig_l2_te = spec.sigma_long * spec.sigma_long * te;

    let s_vec: Vec<T> = (0..m)
        .map(|i| {
            let t_i = T::from_f64(spec.delivery_times[i]).max_val(te);
            T::one() + spec.seasonal_vol_amp * (t_i * std::f64::consts::TAU).cos()
        })
        .collect();
    let e_vec: Vec<T> = (0..m)
        .map(|i| {
            let t_i = T::from_f64(spec.delivery_times[i]).max_val(te);
            (-a * (t_i - te)).exp()
        })
        .collect();
    let contract_cov = |i: usize, j: usize| -> T {
        let s_i = s_vec[i];
        let s_j = s_vec[j];
        let e_i = e_vec[i];
        let e_j = e_vec[j];
        s_i * s_j * (sig_s2_int * e_i * e_j + rho_sl_int * (e_i + e_j) + sig_l2_te)
    };

    let mut m2 = T::zero();
    let mut cov_mat = vec![T::zero(); m * m];
    let mut cov_00 = T::zero();
    let mut cov_last = T::zero();
    for i in 0..m {
        for j in 0..m {
            let cov_exp = if j >= i {
                let cov_ij = contract_cov(i, j);
                if i == 0 && j == 0 {
                    cov_00 = cov_ij;
                }
                if i + 1 == m && j + 1 == m {
                    cov_last = cov_ij;
                }
                let value = cov_ij.exp_m1();
                cov_mat[i * m + j] = value;
                value
            } else {
                cov_mat[j * m + i]
            };
            m2 += (spec.forward_prices[i] * w_norm[i] / f_strip)
                * (spec.forward_prices[j] * w_norm[j] / f_strip)
                * cov_exp;
        }
    }
    let strip_var = m2.ln_1p().max_val(T::zero());
    let eff_vol = (strip_var / te).sqrt();
    let v_first = (cov_00 / te).max_val(T::zero()).sqrt();
    let v_last = (cov_last / te).max_val(T::zero()).sqrt();

    let df = (-spec.rate * te).exp();
    let npv = black76_price(f_strip, spec.strike, eff_vol, te, df, spec.is_payer_call);

    ClewlowStricklandValuation {
        npv,
        forward_swap_price: f_strip,
        effective_strip_vol: eff_vol,
        first_contract_samuelson_vol: v_first,
        last_contract_samuelson_vol: v_last,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HikspoorsJaimungalMrjdSpec<T: Real = f64> {
    pub x0: T,
    pub y0: T,
    pub j0_spike: T,
    pub seasonal_phi: T,
    pub kappa_x: T,
    pub sigma_x: T,
    pub mu_y_rn: T,
    pub sigma_y: T,
    pub rho_xy: T,
    pub kappa_j_spike: T,
    pub jump_intensity: T,
    pub mean_jump_size: T,
    pub option_expiry: T,
    pub futures_maturity: T,
    pub strike: T,
    pub risk_free_rate: T,
    pub is_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HikspoorsJaimungalMrjdValuation<T: Real = f64> {
    pub futures_price: T,
    pub no_spike_futures_price: T,
    pub spike_premium_in_futures: T,
    pub futures_option_price: T,
    pub spot_option_price: T,
    pub spike_option_surcharge: T,
    pub implied_black76_vol: T,
}

/// Hikspoors & Jaimungal (2007) / Deng 3-Factor Mean-Reverting Jump-Diffusion (`MRJD`)
/// Commodity Spot/Spike, Futures & European Option Engine.
pub fn price_hikspoors_jaimungal_mrjd_commodity<T: Real>(
    spec: &HikspoorsJaimungalMrjdSpec<T>,
) -> HikspoorsJaimungalMrjdValuation<T> {
    let te = spec.option_expiry.max_val(T::from_f64(1e-6));
    let tm = spec.futures_maturity.max_val(te);
    let tau_rem = (tm - te).max_val(T::zero());
    let kx = spec.kappa_x;
    let kj = spec.kappa_j_spike;
    let e_kx_tm = (-kx * tm).exp();
    let e_kj_tm = (-kj * tm).exp();
    let mu_j = spec
        .mean_jump_size
        .max_val(T::from_f64(1e-8))
        .min_val(T::from_f64(0.85));
    let lam_j = spec.jump_intensity.max_val(T::zero());

    // Diffusive log-futures variance over [0, T_m] and [0, T_e]
    let var_x_tm = spec.sigma_x * spec.sigma_x * tm * decay_ratio(kx * tm * 2.0);
    let var_y_tm = spec.sigma_y * spec.sigma_y * tm;
    let cov_xy_tm = spec.rho_xy * spec.sigma_x * spec.sigma_y * tm * decay_ratio(kx * tm) * 2.0;
    let sig2_diff_tm = (var_x_tm + var_y_tm + cov_xy_tm).max_val(T::from_f64(1e-14));

    let no_spike_futures_price =
        (spec.seasonal_phi + spec.x0 * e_kx_tm + spec.y0 + spec.mu_y_rn * tm + sig2_diff_tm * 0.5)
            .exp();

    // Closed-form affine jump compensator int_0^T [\psi_J(e^{-\kappa_J u}) - 1] du for Exp(1/\mu_J) jumps
    let jump_loading = mu_j / (T::one() - mu_j);
    let jump_y = -jump_loading * (-kj * tm).exp_m1();
    let jump_comp_tm = lam_j * tm * jump_loading * decay_ratio(kj * tm) * log_ratio(jump_y);
    let futures_price = no_spike_futures_price * (spec.j0_spike * e_kj_tm + jump_comp_tm).exp();
    let spike_premium_in_futures = futures_price - no_spike_futures_price;

    // Diffusive variance of F(T_e, T_m) over [0, T_e]
    let e_kx_rem = (-kx * tau_rem).exp();
    let var_f_diff = e_kx_rem
        * e_kx_rem
        * spec.sigma_x
        * spec.sigma_x
        * te
        * decay_ratio(kx * te * 2.0)
        + spec.sigma_y * spec.sigma_y * te
        + e_kx_rem * spec.rho_xy * spec.sigma_x * spec.sigma_y * te * decay_ratio(kx * te) * 2.0;
    let var_s_diff = spec.sigma_x * spec.sigma_x * te * decay_ratio(kx * te * 2.0)
        + spec.sigma_y * spec.sigma_y * te
        + spec.rho_xy * spec.sigma_x * spec.sigma_y * te * decay_ratio(kx * te) * 2.0;

    // Spike attenuation in futures at option expiry vs spot at option expiry
    let atten_f = (-kj * tau_rem).exp();
    let jump_mean_unit = mu_j * decay_ratio(kj * te);
    let jump_second_moment_unit = mu_j * mu_j * decay_ratio(kj * te * 2.0);
    let jump_var_unit =
        (jump_second_moment_unit - jump_mean_unit * jump_mean_unit).max_val(T::zero());

    let df = (-spec.risk_free_rate * te).exp();
    let lam_te = lam_j * te;
    let e_neg_lam = (-lam_te).exp();

    // Normalized jump-compensator so E[F(T_e, T_m)] == F(0, T_m)
    let mut mgf_f_norm = T::zero();
    let mut mgf_s_norm = T::zero();
    let mut norm_w_sum = T::zero();
    let mut jump_terms = [(T::zero(), T::zero(), T::zero()); 9];
    let mut pois_w = e_neg_lam;
    for (n_jumps, jump_term) in jump_terms.iter_mut().enumerate() {
        let nf = n_jumps as f64;
        if n_jumps > 0 {
            pois_w = pois_w * lam_te / nf;
        }
        norm_w_sum += pois_w;
        let m_f = atten_f * jump_mean_unit * nf;
        let exp_f_n = (m_f + atten_f * atten_f * jump_var_unit * nf * 0.5).exp();
        let m_s = jump_mean_unit * nf;
        let exp_s_n = (m_s + jump_var_unit * nf * 0.5).exp();
        *jump_term = (pois_w, exp_f_n, exp_s_n);
        mgf_f_norm += pois_w * exp_f_n;
        mgf_s_norm += pois_w * exp_s_n;
    }
    let norm_w_sum = norm_w_sum.max_val(T::from_f64(1e-12));

    let spot_forward_te = (spec.seasonal_phi
        + spec.x0 * (-kx * te).exp()
        + spec.y0
        + spec.mu_y_rn * te
        + spec.j0_spike * (-kj * te).exp()
        + var_s_diff * 0.5
        + lam_j
            * te
            * jump_loading
            * decay_ratio(kj * te)
            * log_ratio(-jump_loading * (-kj * te).exp_m1()))
    .exp();

    let mut fut_opt_undisc = T::zero();
    let mut spot_opt_undisc = T::zero();
    for (n_jumps, &(pw, exp_f_n, exp_s_n)) in jump_terms.iter().enumerate() {
        let nf = n_jumps as f64;
        let w_n = pw / norm_w_sum;

        let v_f = (var_f_diff + atten_f * atten_f * jump_var_unit * nf).max_val(T::from_f64(1e-12));
        let fwd_n = futures_price * exp_f_n / mgf_f_norm.max_val(T::from_f64(1e-12)) * norm_w_sum;
        let vol_f_n = (v_f / te).sqrt();
        fut_opt_undisc += w_n
            * ql_vol::black_scholes_price(
                fwd_n,
                spec.strike,
                vol_f_n,
                te,
                T::zero(),
                T::zero(),
                spec.is_call,
            );

        let v_s = (var_s_diff + jump_var_unit * nf).max_val(T::from_f64(1e-12));
        let spot_fwd_n =
            spot_forward_te * exp_s_n / mgf_s_norm.max_val(T::from_f64(1e-12)) * norm_w_sum;
        let vol_s_n = (v_s / te).sqrt();
        spot_opt_undisc += w_n
            * ql_vol::black_scholes_price(
                spot_fwd_n,
                spec.strike,
                vol_s_n,
                te,
                T::zero(),
                T::zero(),
                spec.is_call,
            );
    }

    let no_spike_vol = (var_f_diff.max_val(T::from_f64(1e-12)) / te).sqrt();
    let no_spike_opt = df
        * ql_vol::black_scholes_price(
            no_spike_futures_price,
            spec.strike,
            no_spike_vol,
            te,
            T::zero(),
            T::zero(),
            spec.is_call,
        );
    let futures_option_price = df * fut_opt_undisc;
    let spot_option_price = df * spot_opt_undisc;
    let spike_option_surcharge = futures_option_price - no_spike_opt;

    // Effective Black-76 implied volatility of the futures option
    let tot_var_f =
        var_f_diff + lam_te * atten_f * atten_f * (jump_mean_unit * jump_mean_unit + jump_var_unit);
    let implied_black76_vol = (tot_var_f.max_val(T::from_f64(1e-12)) / te).sqrt();

    HikspoorsJaimungalMrjdValuation {
        futures_price,
        no_spike_futures_price,
        spike_premium_in_futures,
        futures_option_price,
        spot_option_price,
        spike_option_surcharge,
        implied_black76_vol,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmithTwoFactorKalmanSpec<T: Real = f64> {
    pub prior_short_term_chi0: T,
    pub prior_equilibrium_xi0: T,
    pub mean_reversion_kappa: T,
    pub equilibrium_drift_mu: T,
    pub short_term_vol_sigma_chi: T,
    pub equilibrium_vol_sigma_xi: T,
    pub factor_correlation_rho: T,
    pub maturity_years: T,
    pub prior_var_p11: T,
    pub prior_var_p22: T,
    pub observed_log_futures: T,
    pub measurement_noise_var_r: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmithTwoFactorKalmanReport<T: Real = f64> {
    pub prior_model_log_futures: T,
    pub prior_model_futures_price: T,
    pub integrated_log_variance: T,
    pub kalman_innovation_residual: T,
    pub kalman_gain_chi: T,
    pub kalman_gain_xi: T,
    pub posterior_short_term_chi: T,
    pub posterior_equilibrium_xi: T,
    pub posterior_fitted_log_futures: T,
    pub state_variance_trace_reduction: T,
}

pub fn evaluate_schwartz_smith_two_factor_and_kalman_update<T: Real>(
    spec: &SchwartzSmithTwoFactorKalmanSpec<T>,
) -> SchwartzSmithTwoFactorKalmanReport<T> {
    let kappa = spec.mean_reversion_kappa;
    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
    let two = T::from_f64(2.0);
    let h0 = (-kappa * mat).exp();
    let var_chi = mat
        * decay_ratio(kappa * mat * 2.0)
        * spec.short_term_vol_sigma_chi
        * spec.short_term_vol_sigma_chi;
    let var_xi = spec.equilibrium_vol_sigma_xi * spec.equilibrium_vol_sigma_xi * mat;
    let cov_term = two
        * spec.factor_correlation_rho
        * spec.short_term_vol_sigma_chi
        * spec.equilibrium_vol_sigma_xi
        * mat
        * decay_ratio(kappa * mat);
    let int_var = var_chi + var_xi + cov_term;
    let a_ss = spec.equilibrium_drift_mu * mat + T::from_f64(0.5) * int_var;

    let prior_log_f = h0 * spec.prior_short_term_chi0 + spec.prior_equilibrium_xi0 + a_ss;
    let prior_f = prior_log_f.exp();

    let v_inn = spec.observed_log_futures - prior_log_f;
    let h0_p11 = h0 * spec.prior_var_p11;
    let s_inn = (h0 * h0_p11 + spec.prior_var_p22 + spec.measurement_noise_var_r)
        .max_val(T::from_f64(1e-12));
    let k1 = h0_p11 / s_inn;
    let k2 = spec.prior_var_p22 / s_inn;
    let post_chi = spec.prior_short_term_chi0 + k1 * v_inn;
    let post_xi = spec.prior_equilibrium_xi0 + k2 * v_inn;
    let post_log_f = h0 * post_chi + post_xi + a_ss;
    let trace_red = (h0 * h0 * h0_p11 * h0_p11 + spec.prior_var_p22 * spec.prior_var_p22) / s_inn;

    SchwartzSmithTwoFactorKalmanReport {
        prior_model_log_futures: prior_log_f,
        prior_model_futures_price: prior_f,
        integrated_log_variance: int_var,
        kalman_innovation_residual: v_inn,
        kalman_gain_chi: k1,
        kalman_gain_xi: k2,
        posterior_short_term_chi: post_chi,
        posterior_equilibrium_xi: post_xi,
        posterior_fitted_log_futures: post_log_f,
        state_variance_trace_reduction: trace_red,
    }
}
// Geman (2005) & Eydeland–Wolyniec (2003) Gibson–Schwartz (1990) Two-Factor Spot &
// Stochastic Convenience-Yield Commodity Futures & Samuelson Volatility Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanGibsonSchwartzSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub convenience_yield_delta0: T,
    pub long_run_convenience_alpha: T,
    pub mean_reversion_kappa: T,
    pub spot_volatility_sigma1: T,
    pub convenience_volatility_sigma2: T,
    pub spot_convenience_corr_rho: T,
    pub risk_free_rate: T,
    pub maturity_years_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanGibsonSchwartzReport<T: Real = f64> {
    pub convenience_loading_b_tau: T,
    pub affine_convexity_a_tau: T,
    pub gibson_schwartz_futures_price: T,
    pub instantaneous_futures_vol: T,
    pub samuelson_vol_attenuation_ratio: T,
    pub annualized_roll_yield: T,
}

pub fn evaluate_geman_gibson_schwartz_commodity_futures<T: Real>(
    spec: &GemanGibsonSchwartzSpec<T>,
) -> GemanGibsonSchwartzReport<T> {
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.05));
    let k = spec.mean_reversion_kappa;
    let s1 = spec.spot_volatility_sigma1;
    let s2 = spec.convenience_volatility_sigma2;
    let rho = spec.spot_convenience_corr_rho;
    let s2_sq = s2 * s2;
    let rho_s1_s2 = rho * s1 * s2;

    let b_tau = tau * decay_ratio(k * tau);
    let a_tau = (spec.risk_free_rate - spec.long_run_convenience_alpha) * tau
        + spec.long_run_convenience_alpha * b_tau
        + s2_sq * GibsonSchwartz2F::int_b2(k, tau) * 0.5
        - rho_s1_s2 * GibsonSchwartz2F::int_b(k, tau);

    let fut_price = spec.spot_price_s0 * (-spec.convenience_yield_delta0 * b_tau + a_tau).exp();

    // Instantaneous futures volatility sigma_F(tau) = sqrt(sigma_1^2 + sigma_2^2 B(tau)^2 - 2 rho sigma_1 sigma_2 B(tau))
    let var_f = (s1 * s1 + s2_sq * b_tau * b_tau - T::from_f64(2.0) * rho_s1_s2 * b_tau)
        .max_val(T::from_f64(1e-8));
    let sig_f = var_f.sqrt();
    let samuelson_ratio = sig_f / s1.max_val(T::from_f64(1e-6));
    let roll_yield = (spec.spot_price_s0 / fut_price).ln() / tau;

    GemanGibsonSchwartzReport {
        convenience_loading_b_tau: b_tau,
        affine_convexity_a_tau: a_tau,
        gibson_schwartz_futures_price: fut_price,
        instantaneous_futures_vol: sig_f,
        samuelson_vol_attenuation_ratio: samuelson_ratio,
        annualized_roll_yield: roll_yield,
    }
}

#[cfg(test)]
mod scalar_jet_tests {
    use super::*;
    use ql_ad::{Dual2, TapeScope};

    #[test]
    fn local_ratio_jets_match_generic_series() {
        type D = Dual2<2>;
        for x0 in [-0.5, -0.25, -1e-12, 0.0, 1e-12, 0.25, 0.5] {
            let x = D {
                val: x0,
                d1: [0.4, -0.7],
                d2: [[0.1, 0.2], [0.2, -0.3]],
            };
            let mut decay = D::one();
            for n in (2..=25).rev() {
                decay = D::one() - x * decay / n as f64;
            }
            let r = x / 2.0;
            let mut log = D::from_value(1.0 / 45.0);
            for n in (0..44).rev() {
                log = D::from_value(1.0 / (n + 1) as f64) - r * log;
            }
            for (got, expected) in [(decay_ratio(x), decay), (log_ratio(r), log)] {
                assert!((got.val - expected.val).abs() < 3e-15);
                for i in 0..2 {
                    assert!((got.d1[i] - expected.d1[i]).abs() < 3e-15);
                    for j in 0..2 {
                        assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 3e-15);
                    }
                }
            }
        }
        for reverse in [false, true] {
            let jet = |r: f64| {
                if reverse {
                    let guard = TapeScope::guard_with_hessian();
                    let input = TapeScope::with_active(|t| t.input(r));
                    let output = log_ratio(input);
                    let tape = guard.stop().unwrap();
                    let (value, grad, hess) = tape.value_grad_and_hessian(&output, &[input]);
                    [value, grad[0], hess[0][0]]
                } else {
                    let output = log_ratio(Dual2::<1>::variable(r, 0));
                    [output.val, output.d1[0], output.d2[0][0]]
                }
            };
            for cutoff in [-0.25_f64, -1.0 / 32.0, 1.0 / 32.0, 0.25] {
                let below = jet(cutoff.next_down());
                let above = jet(cutoff.next_up());
                for (order, (left, right)) in below.into_iter().zip(above).enumerate() {
                    assert!(
                        (left - right).abs() < 1e-14,
                        "log_ratio order {order}, cutoff {cutoff}, reverse={reverse}: {left} vs {right}"
                    );
                }
            }
        }
    }
}
