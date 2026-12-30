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
        // A very large relative slope can overflow its square even
        // when local volatility is representable. Divide the denominator
        // by (w_y/w)^2 in that regime before taking its square root.
        let (scale, denom) = if (w_y.val() / w.val()).abs() > 1e150 {
            let z = w / w_y;
            let level = z - y * 0.5;
            (
                z.abs(),
                level * level - w * 0.25 - w * w * 0.0625 + w_yy * z * z * 0.5,
            )
        } else {
            let relative = w_y / w;
            let level = T::one() - y * relative * 0.5;
            (
                T::one(),
                level * level - w_y * (relative + w_y * 0.25) * 0.25 + w_yy * 0.5,
            )
        };
        if !denom.all_lanes_finite() || denom.val() <= 0.0 {
            return Err("Dupire denominator must be finite and positive");
        }
        let lv = scale * (w_t.sqrt() / denom.sqrt());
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

/// Solve one implicit forward Dupire step on an equally spaced strike grid.
/// The forward and strike spacing must be finite and positive, the time step
/// finite and nonnegative, and an optional prior must cover the effective grid.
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
    assert!(
        dk.all_lanes_finite()
            && dk.val() > 0.
            && spec.forward.all_lanes_finite()
            && spec.forward.val() > 0.,
        "Andreasen-Huge forward and strike spacing must be finite and positive"
    );

    let mut strikes = Vec::with_capacity(g);
    let mut local_vols = Vec::with_capacity(g);
    let mut rhs = Vec::with_capacity(g);
    for i in 0..g {
        let k_i = spec.strike_min + dk * (i as f64);
        strikes.push(k_i);
        let m_i = (k_i - spec.forward) / spec.forward;
        let lv =
            spec.local_vol_atm + spec.local_vol_skew * m_i + spec.local_vol_smile * m_i * m_i * 0.5;
        // Retain the right jet of the zero-diffusion limit.
        local_vols.push(if lv.val() < 0. { T::zero() } else { lv });
        if let Some(prev) = prior_undiscounted_calls {
            rhs.push(prev[i]);
        } else {
            let diff = spec.forward - k_i;
            // Exact payoff with the symmetric first derivative at the kink.
            rhs.push(if diff.val() == 0.0 {
                diff * 0.5
            } else {
                diff.max_val(T::zero())
            });
        }
    }

    let mut c_prime = vec![T::zero(); g];
    let mut u_calls = rhs;
    // Both endpoints are fixed. The interior stencil depends on K/dK only.
    for i in 1..g - 1 {
        let scaled_vol = local_vols[i] * (strikes[i] / dk);
        let alpha = spec.dt * 0.5 * scaled_vol * scaled_vol;
        let denom = T::one() + alpha * (c_prime[i - 1] + 2.0);
        c_prime[i] = -alpha / denom;
        u_calls[i] = u_calls[i] / denom - c_prime[i] * u_calls[i - 1];
    }
    for i in (1..g - 1).rev() {
        u_calls[i] = u_calls[i] - c_prime[i] * u_calls[i + 1];
    }

    let df = (-spec.rate * spec.dt).exp();
    let call_prices: Vec<T> = u_calls.iter().map(|&c_val| c_val * df).collect();
    let mut densities = vec![T::zero(); g];
    for i in 1..(g - 1) {
        let difference = (u_calls[i + 1] - u_calls[i]) - (u_calls[i] - u_calls[i - 1]);
        densities[i] = (difference / dk / dk).max_val(T::zero());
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
    let dk = slice.strikes[i + 1] - slice.strikes[i];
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
        let normal_vol = if alpha.val() == 0. {
            if p.nu.val() != 0. {
                return Err("ZABR zero-alpha stochastic-volatility expansion is singular");
            }
            // The right alpha derivative is the reciprocal CEV chord.
            alpha * ql_vol::normal_sabr_vol(f, k, T::zero(), T::one(), beta, p.rho, T::zero())
        } else if (p.gamma.val() == 1. && !p.gamma.has_nonzero_derivative_lanes())
            || crate::cos::passive_zero(p.nu)
        {
            ql_vol::normal_sabr_vol(f, k, t, alpha, beta, p.rho, p.nu)
        } else {
            // In this expansion the leading CEV chord and the time
            // correction use different effective volatilities of volatility.
            let power = (alpha.ln() * (p.gamma - T::one())).exp();
            let nu = (T::from_f64(2.) - p.gamma) * p.nu * power;
            let leading = ql_vol::normal_sabr_vol(f, k, T::zero(), alpha, beta, p.rho, nu * power);
            let log_mid = (f.ln() + k.ln()) * 0.5;
            let a = alpha / ((T::one() - beta) * log_mid).exp();
            let correction = beta * a * ((beta - T::from_f64(2.)) * a / 24. + p.rho * nu * 0.25)
                + (T::from_f64(2.) - p.rho * p.rho * 3.) * nu * nu / 24.;
            leading * (T::one() + correction * t)
        };
        if !normal_vol.all_lanes_finite() || normal_vol.val() < 0.0 {
            return Err("invalid ZABR normal-volatility expansion");
        }
        let call_price = ql_vol::bachelier_price(forward, k, normal_vol, t, T::one(), true);
        if !call_price.all_lanes_finite() {
            return Err("non-finite ZABR normal call price");
        }
        let intrinsic = (f.val() - k.val()).max(0.0);
        let black_vol =
            if t.val() > 0. && call_price.val() > intrinsic && call_price.val() < f.val() {
                Some(
                    ql_vol::implied_black_vol(f, k, t, call_price, true)
                        .map_err(|_| "ZABR equivalent Black IV inversion failed")?,
                )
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

/// Feldman (2020), equations (2)–(5). The five undiscounted calls are
/// ordered by strike from F−2h to F+2h. Nonpositive inputs or butterflies
/// and infeasible inferred parameters retain compatibility fallbacks.
pub fn feldman_analytic_sabr_calibration<T: Real>(
    forward: T,
    shift: T,
    beta: T,
    expiry: T,
    h: T,
    c: [T; 5],
) -> FeldmanSabrCalibrationResult<T> {
    let positive = |x: T, floor: f64| if x.val() > 0. { x } else { T::from_f64(floor) };
    let f = positive(forward + shift, 1e-6);
    let t = positive(expiry, 1e-8);
    let norm = |x| ql_math::scaled_math::mul_ratio(T::one(), x, f);
    let h = norm(positive(h, 1e-6));
    let c = c.map(norm);
    let atm = positive(c[2], 1e-8);
    let butterfly = |i: usize| positive((c[i - 1] - c[i]) + (c[i + 1] - c[i]), 1e-10);
    let z0 = atm / butterfly(2);
    let z_minus = positive(c[1] - h, 1e-10) / butterfly(1);
    let z_plus = positive(c[3], 1e-10) / butterfly(3);
    let alpha_rel = h * z0.sqrt() / t.sqrt();
    let alpha = alpha_rel * ((T::one() - beta) * f.ln()).exp();

    // On the uniform mesh z_± are half the tridiagonal coefficients,
    // just as κ_h = κ(F±h)/2. These factors cancel in (30) and (31).
    let xi = h / (atm * std::f64::consts::TAU.sqrt());
    let kh = positive(T::one() - xi * ql_math::normal_mills_ratio_ad(xi), 1e-6);
    let equation = |offset: T, z: T| {
        let log_k = if offset.val() > -1. {
            offset.ln_1p()
        } else {
            T::from_f64(1e-6f64.ln())
        };
        let y = -log_k * crate::short_rate::decay_integral_ratio(-(T::one() - beta) * log_k)
            / alpha_rel;
        let r = (z / (z0 * kh * (beta * log_k * 2.).exp()) - T::one()) / y;
        (y, r)
    };
    let (ym, rm) = equation(-h, z_minus);
    let (yp, rp) = equation(h, z_plus);
    let nu2 = positive((rm - rp) / (ym - yp), 1e-10);
    let nu = nu2.sqrt();
    let rho = (nu2 * ym - rm) / (nu * 2.);
    let rho = if rho.val().abs() > 1. {
        T::from_f64(0.999_f64.copysign(rho.val()))
    } else {
        rho
    };
    FeldmanSabrCalibrationResult { alpha, nu, rho }
}
