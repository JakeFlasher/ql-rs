use ql_ad::{Dual2, Real};

/// Dupire's total-variance quotient. All five inputs retain their parameter
/// tangents; `w_y` and `w_yy` are derivatives in log-forward-moneyness `y`.
pub fn dupire_local_vol_from_total_variance_derivatives<T: Real>(
    w: T,
    w_t: T,
    y: T,
    w_y: T,
    w_yy: T,
) -> Result<T, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [w, w_t, y, w_y, w_yy].iter().any(|x| !x.all_lanes_finite()) {
            return Err("Dupire inputs must be finite");
        }
        if w.val() <= 0.0 || w_t.val() < 0.0 {
            return Err("Dupire requires positive total variance and nonnegative time slope");
        }
        // Form the relative slope before squaring to avoid underflow in w².
        let relative = w_y / w;
        let level = T::one() - y * relative * 0.5;
        let denom = level * level - w_y * (relative + w_y * 0.25) * 0.25 + w_yy * 0.5;
        if !denom.all_lanes_finite() || denom.val() <= 0.0 {
            return Err("Dupire denominator must be finite and positive");
        }
        let variance = w_t / denom;
        if !variance.all_lanes_finite() {
            return Err("Dupire local variance must be finite");
        }
        let lv = variance.sqrt();
        if !lv.all_lanes_finite() {
            return Err("Dupire local volatility must be finite");
        }
        Ok(lv)
    })
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DupireLocalVol;
impl DupireLocalVol {
    /// Coordinate-jet Dupire evaluation: lane zero is expiry, lane one is
    /// log-moneyness (the historical `strike` argument). The primal is exact,
    /// but a second-order jet cannot supply derivatives of `w_yy`. For full
    /// Greeks use [`dupire_local_vol_from_total_variance_derivatives`].
    pub fn dupire_local_vol_ad<F>(&self, strike: Dual2<2>, expiry: Dual2<2>, f: F) -> Dual2<2>
    where
        F: Fn(Dual2<2>, Dual2<2>) -> Dual2<2>,
    {
        let w = f(expiry, strike);
        let mut wt = Dual2::from_value(w.d1[0]);
        wt.d1 = [w.d2[0][0], w.d2[0][1]];
        let mut wy = Dual2::from_value(w.d1[1]);
        wy.d1 = [w.d2[0][1], w.d2[1][1]];
        let wyy = Dual2::from_value(w.d2[1][1]);
        dupire_local_vol_from_total_variance_derivatives(w, wt, strike, wy, wyy)
            .unwrap_or_else(|_| Dual2::from_value(f64::NAN))
    }

    pub fn dupire_local_vol<T: Real, F: Fn(T, T) -> T>(f: F, expiry: T, log_moneyness: T) -> T {
        let h = 1e-5;
        let w = f(expiry, log_moneyness);
        let w_up = f(expiry, log_moneyness + T::from_f64(h));
        let w_dn = f(expiry, log_moneyness - T::from_f64(h));
        let wt = if expiry.val() <= h {
            (-w * 3.0 + f(expiry + T::from_f64(h), log_moneyness) * 4.0
                - f(expiry + T::from_f64(2.0 * h), log_moneyness))
                / (2.0 * h)
        } else {
            (f(expiry + T::from_f64(h), log_moneyness) - f(expiry - T::from_f64(h), log_moneyness))
                / (2.0 * h)
        };
        let wy = (w_up - w_dn) / (2. * h);
        let wyy = (w_up - T::from_f64(2.) * w + w_dn) / (h * h);
        dupire_local_vol_from_total_variance_derivatives(w, wt, log_moneyness, wy, wyy)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AndreasenHugeGridSpec<T: Real = f64> {
    pub forward: T,
    pub rate: T,
    pub dt: T,
    pub strike_min: T,
    pub strike_max: T,
    pub n_grid: usize,
    pub local_vol_atm: T,
    pub local_vol_skew: T,
    pub local_vol_smile: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AndreasenHugeSliceResult<T: Real> {
    pub strikes: Vec<T>,
    pub local_vols: Vec<T>,
    pub undiscounted_calls: Vec<T>,
    pub call_prices: Vec<T>,
    pub implied_densities: Vec<T>,
}

pub fn solve_andreasen_huge_step<T: Real>(
    spec: &AndreasenHugeGridSpec<T>,
    prior_undiscounted_calls: Option<&[T]>,
) -> AndreasenHugeSliceResult<T> {
    let g = spec.n_grid.max(5);
    assert!(
        spec.dt.all_lanes_finite() && spec.dt.val() >= 0.0,
        "Andreasen-Huge dt must be finite and nonnegative"
    );
    if let Some(prior) = prior_undiscounted_calls {
        assert_eq!(
            prior.len(),
            g,
            "Andreasen-Huge prior must match the effective grid"
        );
    }
    let dk = (spec.strike_max - spec.strike_min) / (g as f64 - 1.0);
    let dk_safe = dk.max_val(T::from_f64(1e-8));
    let fwd_safe = spec.forward.max_val(T::from_f64(1e-8));
    let dt_safe = spec.dt;
    let eps = T::from_f64(1e-8);
    let dt_over_2dk2 = dt_safe / (dk_safe * dk_safe * 2.0);
    let inv_dk2 = T::one() / (dk_safe * dk_safe);

    let mut strikes = Vec::with_capacity(g);
    let mut local_vols = Vec::with_capacity(g);
    let mut rhs = Vec::with_capacity(g);
    for i in 0..g {
        let k_i = spec.strike_min + dk * (i as f64);
        strikes.push(k_i);
        let m_i = (k_i - spec.forward) / fwd_safe;
        let lv = (spec.local_vol_atm
            + spec.local_vol_skew * m_i
            + spec.local_vol_smile * m_i * m_i * 0.5)
            .max_val(T::from_f64(0.01));
        local_vols.push(lv);
        if let Some(prev) = prior_undiscounted_calls {
            rhs.push(prev[i]);
        } else {
            let diff = spec.forward - k_i;
            let intrinsic = (diff + (diff * diff + eps * eps).sqrt()) * 0.5;
            rhs.push(intrinsic);
        }
    }

    let mut c_prime = vec![T::zero(); g];
    let mut d_prime = vec![T::zero(); g];
    c_prime[0] = T::zero();
    d_prime[0] = rhs[0];
    for i in 1..g {
        let (a_i, b_i, c_i) = if i + 1 < g {
            let alpha = dt_over_2dk2 * local_vols[i] * local_vols[i] * strikes[i] * strikes[i];
            (-alpha, T::one() + alpha * 2.0, -alpha)
        } else {
            (T::zero(), T::one(), T::zero())
        };
        let denom = (b_i - a_i * c_prime[i - 1]).max_val(T::from_f64(1e-14));
        c_prime[i] = c_i / denom;
        d_prime[i] = (rhs[i] - a_i * d_prime[i - 1]) / denom;
    }
    let mut u_calls = vec![T::zero(); g];
    u_calls[g - 1] = d_prime[g - 1];
    for i in (0..(g - 1)).rev() {
        u_calls[i] = d_prime[i] - c_prime[i] * u_calls[i + 1];
    }

    let df = (-spec.rate * dt_safe).exp();
    let call_prices: Vec<T> = u_calls.iter().map(|&c_val| c_val * df).collect();
    let mut densities = vec![T::zero(); g];
    for i in 1..(g - 1) {
        densities[i] =
            ((u_calls[i + 1] - u_calls[i] * 2.0 + u_calls[i - 1]) * inv_dk2).max_val(T::zero());
    }

    AndreasenHugeSliceResult {
        strikes,
        local_vols,
        undiscounted_calls: u_calls,
        call_prices,
        implied_densities: densities,
    }
}

pub fn interpolate_andreasen_huge_call<T: Real>(
    slice: &AndreasenHugeSliceResult<T>,
    target_strike: T,
) -> T {
    let g = slice.strikes.len().min(slice.call_prices.len());
    if g == 0 {
        return T::zero();
    }
    if target_strike.val() <= slice.strikes[0].val() || g == 1 {
        return slice.call_prices[0];
    }
    if target_strike.val() >= slice.strikes[g - 1].val() {
        return slice.call_prices[g - 1];
    }
    let idx = slice.strikes[..g].partition_point(|x| x.val() < target_strike.val());
    let i = idx.saturating_sub(1).min(g - 2);
    let dk = (slice.strikes[i + 1] - slice.strikes[i]).max_val(T::from_f64(1e-12));
    let w = (target_strike - slice.strikes[i]) / dk;
    slice.call_prices[i] * (T::one() - w) + slice.call_prices[i + 1] * w
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ZabrParams<T: Real> {
    pub alpha: T,
    pub beta: T,
    pub nu: T,
    pub rho: T,
    pub gamma: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ZabrSmileQuote<T: Real> {
    pub normal_vol: T,
    pub black_vol: T,
    pub call_price: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheckedZabrSmileQuote<T: Real> {
    pub normal_vol: T,
    /// None at zero time/volatility, rounded intrinsic, the Black upper bound,
    /// or unrepresentable vega: no differentiable finite Black IV is available.
    pub black_vol: Option<T>,
    pub call_price: T,
}

fn pow_real<T: Real>(base: T, exp: T) -> T {
    (base.max_val(T::from_f64(1e-12)).ln() * exp).exp()
}

fn sinhc<T: Real>(x: T) -> T {
    if x.val().abs() < 1e-2 {
        let x2 = x * x;
        T::one()
            + x2 * (T::from_f64(1.0 / 6.0)
                + x2 * (T::from_f64(1.0 / 120.0)
                    + x2 * (T::from_f64(1.0 / 5040.0) + x2 / 362880.0)))
    } else {
        (x.exp() - (-x).exp()) / (x * 2.0)
    }
}

/// Undiscounted normal-model quote with an exactly repricing Black IV.
/// Compatibility API: unavailable Black IV is NaN; invalid checked inputs
/// produce an all-NaN quote. No financial input is silently floored.
pub fn evaluate_zabr_smile<T: Real>(
    p: &ZabrParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> ZabrSmileQuote<T> {
    let nan = T::from_f64(f64::NAN);
    match try_evaluate_zabr_smile(p, forward, strike, expiry) {
        Ok(q) => ZabrSmileQuote {
            normal_vol: q.normal_vol,
            black_vol: q.black_vol.unwrap_or(nan),
            call_price: q.call_price,
        },
        Err(_) => ZabrSmileQuote {
            normal_vol: nan,
            black_vol: nan,
            call_price: nan,
        },
    }
}

/// Checked CEV normal-volatility expansion, without input floors. A valid
/// normal call may exceed F; its price is retained and Black IV is unavailable.
pub fn try_evaluate_zabr_smile<T: Real>(
    p: &ZabrParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> Result<CheckedZabrSmileQuote<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            forward, strike, expiry, p.alpha, p.beta, p.nu, p.rho, p.gamma,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || forward.val() <= 0.0
            || strike.val() <= 0.0
            || expiry.val() < 0.0
            || p.alpha.val() < 0.0
            || p.nu.val() < 0.0
            || p.rho.val().abs() >= 1.0
        {
            return Err("invalid ZABR inputs");
        }
        let (f, k, t, alpha) = (forward, strike, expiry, p.alpha);
        let beta = p.beta;
        let one_m_beta = T::one() - beta;
        let f_mid = ((f.ln() + k.ln()) * 0.5).exp();
        let log_fk = f.ln() - k.ln();
        let f_mid_beta = (f_mid.ln() * beta).exp();
        let f_mid_one_m_beta = f_mid / f_mid_beta;

        // Exact CEV distance and divided difference, smooth at beta=1 and F=K.
        let u = one_m_beta * log_fk * 0.5;
        let sinh_over_u = sinhc(u);
        let log_sinhc = sinhc(log_fk * 0.5);
        let i_cev = f_mid_one_m_beta * log_fk * sinh_over_u;
        let f_m_over_i = f_mid_beta * log_sinhc / sinh_over_u;
        if alpha.val() == 0.0 {
            if p.nu.val() != 0.0 {
                return Err("ZABR zero-alpha stochastic-volatility expansion is singular");
            }
            // Right alpha derivative of the deterministic CEV limit, including
            // mixed derivatives of its smooth divided-difference factor.
            let normal_vol = alpha * f_m_over_i;
            if !normal_vol.all_lanes_finite() {
                return Err("invalid ZABR normal-volatility expansion");
            }
            let call_price = ql_vol::bachelier_price(f, k, normal_vol, t, T::one(), true);
            if !call_price.all_lanes_finite() {
                return Err("non-finite ZABR normal call price");
            }
            return Ok(CheckedZabrSmileQuote {
                normal_vol,
                black_vol: None,
                call_price,
            });
        }
        let alpha_gm1 = (alpha.ln() * (p.gamma - T::one())).exp();
        let alpha_gm2 = alpha_gm1 / alpha;

        let y = alpha_gm2 * i_cev;
        let nu_tilde = (T::from_f64(2.0) - p.gamma) * p.nu * alpha_gm1;
        let z = nu_tilde * y;
        let y_over_x = ql_vol::normal_sabr::sabr_z_over_chi(z, p.rho);
        let sig_atm_n = alpha * f_mid_beta;
        let time_corr = T::one()
            + (beta * (beta - T::from_f64(2.0)) * sig_atm_n * sig_atm_n / (f_mid * f_mid * 24.0)
                + p.rho * beta * alpha * nu_tilde / (f_mid_one_m_beta * 4.0)
                + (T::from_f64(2.0) - p.rho * p.rho * 3.0) * nu_tilde * nu_tilde / 24.0)
                * t;
        let normal_vol = alpha * f_m_over_i * y_over_x * time_corr;
        if !normal_vol.all_lanes_finite() || normal_vol.val() < 0.0 {
            return Err("invalid ZABR normal-volatility expansion");
        }
        let call_price = ql_vol::bachelier_price(forward, k, normal_vol, t, T::one(), true);
        if !call_price.all_lanes_finite() {
            return Err("non-finite ZABR normal call price");
        }
        let intrinsic = (f.val() - k.val()).max(0.0);
        let black_vol =
            if t.val() > 0.0 && call_price.val() > intrinsic && call_price.val() < f.val() {
                // Check the scalar inversion/vega before the generic IFT primitive,
                // whose legacy singular-Jacobian behavior would drop parameter jets.
                let sigma =
                    ql_vol::implied_black_vol(f.val(), k.val(), t.val(), call_price.val(), true)
                        .map_err(|_| "ZABR equivalent Black IV inversion failed")?;
                let st = sigma * t.val().sqrt();
                let d1 = (log_fk.val() + 0.5 * st * st) / st;
                let vega = f.val() * d1.norm_pdf() * t.val().sqrt();
                if sigma.is_finite() && sigma > 0.0 && vega.is_finite() && vega > 1e-14 {
                    let iv0 = sigma;
                    let (_, _, _, vega_t, _, _, _, volga_t) =
                        ql_vol::black76_greeks(f, k, T::from_f64(iv0), t, T::one(), true);
                    let iv = ql_ad::ift_lift_1d(
                        iv0,
                        |v| ql_vol::black76_undiscounted(f, k, v, t, true) - call_price,
                        vega_t,
                        volga_t.val(),
                    );
                    if !iv.all_lanes_finite() || iv.val() <= 0.0 {
                        return Err("non-finite ZABR equivalent Black IV");
                    }
                    Some(iv)
                } else {
                    None
                }
            } else {
                None
            };

        Ok(CheckedZabrSmileQuote {
            normal_vol,
            black_vol,
            call_price,
        })
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FeldmanSabrCalibrationResult<T: Real> {
    pub alpha: T,
    pub nu: T,
    pub rho: T,
}

pub fn feldman_analytic_sabr_calibration<T: Real>(
    forward: T,
    shift: T,
    beta: T,
    expiry: T,
    h: T,
    c: [T; 5],
) -> FeldmanSabrCalibrationResult<T> {
    let f_s = (forward + shift).max_val(T::from_f64(1e-6));
    let t = expiry.max_val(T::from_f64(1e-8));
    let h_s = h.max_val(T::from_f64(1e-6));
    let atm = c[2].max_val(T::from_f64(1e-8));
    let denom_atm = (c[1] + c[3] - atm * 2.0).max_val(T::from_f64(1e-10));
    let f_s_beta = pow_real(f_s, beta);
    // Feldman (2020) Theorem 1 Eq. (2) / Eq. (32)
    let alpha = (h_s / (f_s_beta * t.sqrt())) * (atm / denom_atm).sqrt();

    // Adjacent second-difference curvature ratios z_- and z_+ (Feldman Eq. 5)
    let z_minus = (c[1] - h_s).max_val(T::from_f64(1e-10))
        / (c[0] + atm - c[1] * 2.0).max_val(T::from_f64(1e-10));
    let z_plus =
        c[3].max_val(T::from_f64(1e-10)) / (c[4] + atm - c[3] * 2.0).max_val(T::from_f64(1e-10));

    let sig_sqrt_t = atm * (2.0 * std::f64::consts::PI).sqrt();
    let xi = h_s / sig_sqrt_t.max_val(T::from_f64(1e-8));
    let mills = (-xi).norm_cdf() / xi.norm_pdf().max_val(T::from_f64(1e-12));
    let kappa_h = (T::one() - xi * mills).max_val(T::from_f64(1e-6));

    let one_m_beta = T::one() - beta;
    let cev_dist = |k_sh: T| -> T {
        let ks = k_sh.max_val(T::from_f64(1e-6));
        let log_fk = f_s.ln() - ks.ln();
        pow_real(ks, one_m_beta)
            * log_fk
            * crate::short_rate::decay_integral_ratio(-one_m_beta * log_fk)
            / alpha
    };
    let y_minus = cev_dist(f_s - h_s);
    let y_plus = cev_dist(f_s + h_s);

    let lv_m2 = pow_real((f_s - h_s).max_val(T::from_f64(1e-6)), beta * 2.0);
    let lv_p2 = pow_real(f_s + h_s, beta * 2.0);
    let hs2 = h_s * h_s;
    let two_t_kh_a2 = t * kappa_h * alpha * alpha * 2.0;
    let r_minus = ((z_minus * hs2) / (two_t_kh_a2 * lv_m2) - T::one()) / y_minus;
    let r_plus = ((z_plus * hs2) / (two_t_kh_a2 * lv_p2) - T::one()) / y_plus;

    let nu2 = ((r_minus - r_plus) / (y_minus - y_plus)).max_val(T::from_f64(1e-10));
    let nu = nu2.sqrt();
    let rho = ((nu2 * y_minus - r_minus) / (nu * 2.0))
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));

    FeldmanSabrCalibrationResult { alpha, nu, rho }
}
