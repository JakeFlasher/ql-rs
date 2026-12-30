use crate::cev_gjr_clv::{ln_gamma_real, log_gamma_pdf_real, log_quadratic};
use crate::cross_asset_model::heston_sv::smooth_sqrt_pos;
use crate::{BatesParams, ModelsError};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::{decay_ratio, log_ratio};
use ql_math::quadrature::gauss_legendre;
use ql_math::quadrature_ode::gauss_laguerre;
pub fn replicate_cboe_vix_index<T: Real>(expiry: T, rate: T, forward: T, quotes: &[(T, T)]) -> T {
    // CBOE's strip replication requires a positive expiry, forward and strike
    // grid.  Returning a zero quote for an unusable strip is preferable to
    // propagating NaNs through a larger calibration graph.
    if quotes.len() < 2
        || !expiry.all_lanes_finite()
        || expiry.val() <= 0.0
        || !forward.all_lanes_finite()
        || forward.val() <= 0.0
        || !rate.all_lanes_finite()
    {
        return T::zero();
    }
    let mut q = quotes.to_vec();
    q.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
    if q.iter()
        .any(|(k, p)| !k.all_lanes_finite() || k.val() <= 0.0 || !p.all_lanes_finite())
    {
        return T::zero();
    }
    // Duplicate strikes do not define a finite integration cell.  Keep the
    // first occurrence to avoid double-counting their option quote.
    q.dedup_by(|a, b| a.0.val() == b.0.val());
    if q.len() < 2 {
        return T::zero();
    }
    let mut sum = T::zero();
    for i in 0..q.len() {
        let k = q[i].0;
        let dk = if i == 0 {
            q[1].0 - k
        } else if i + 1 == q.len() {
            k - q[i - 1].0
        } else {
            (q[i + 1].0 - q[i - 1].0) * 0.5
        };
        if dk.val() <= 0.0 {
            return T::zero();
        }
        sum += (dk / k) * (q[i].1.max_val(T::zero()) / k);
    }
    let k0 = q
        .iter()
        .filter(|(k, _)| k.val() <= forward.val())
        .map(|(k, _)| *k)
        .last()
        .unwrap_or(q[0].0);
    let fk_m1 = (forward - k0) / k0;
    let var = (sum * T::from_f64(2.0) / expiry) * (rate * expiry).exp() - fk_m1 * fk_m1 / expiry;
    T::from_f64(100.0) * var.max_val(T::zero()).sqrt()
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VixOptionValuation<T: Real> {
    pub vix_future: T,
    pub call_price: T,
    pub put_price: T,
}

fn integrate_legendre<T: Real>(lo: T, hi: T, panels: usize, order: usize, f: impl Fn(T) -> T) -> T {
    let rule = gauss_legendre(order);
    let width = (hi - lo) / (panels as f64);
    let mut sum = T::zero();
    for panel in 0..panels {
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let z = lo + width * (panel as f64 + (node + 1.) * 0.5);
            sum += f(z) * weight;
        }
    }
    sum * width * 0.5
}

// VIX² = a v_T + b. The CIR transition equals a Poisson mixture of
// gamma laws with scale sigma_v² * decay_time / 2.
struct CirVix<T> {
    a: T,
    b: T,
    initial: T,
    target: T,
    mean_v: T,
    mean_vix2: T,
    decay_time: T,
    sigma: T,
}

impl<T: Real> CirVix<T> {
    fn new(p: &BatesParams<T>, expiry: T, window: f64) -> Self {
        let h = p.heston;
        let kt = h.kappa * expiry;
        let e = (-kt).exp();
        let change = -(-kt).exp_m1();
        let initial = h.v0 * e;
        let target = h.theta * change;
        let mean_v = if change.val() <= 0.5 {
            h.v0 + (h.theta - h.v0) * change
        } else {
            h.theta + (h.v0 - h.theta) * e
        };
        let (a, weight) = crate::heston::mean_reverting_weights(h.kappa * window);
        let jump = if crate::cos::passive_zero(p.lambda) {
            T::zero()
        } else {
            -crate::heston::merton_jump_drift(p.mu_j, p.sigma_j, p.lambda) * 2.
        };
        let b = h.theta * weight + jump;
        let mean_vix2 = if weight.val() <= 0.5 {
            mean_v + (h.theta - mean_v) * weight + jump
        } else {
            h.theta + (mean_v - h.theta) * a + jump
        };
        Self {
            a,
            b,
            initial,
            target,
            mean_v,
            mean_vix2,
            decay_time: expiry * decay_ratio(kt),
            sigma: h.sigma_v,
        }
    }

    fn unit_variance(&self) -> T {
        self.decay_time * (self.initial + self.target * 0.5)
    }

    fn variance(&self) -> T {
        self.sigma * self.sigma * self.unit_variance()
    }
}

/// Lognormal moment approximation to the VIX future and its options, in decimal volatility units.
pub fn heston_bates_vix_future_and_option_price<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> VixOptionValuation<T> {
    if validate_bates_vix_inputs(p, expiry, vix_window, strike, discount_factor).is_err() {
        return VixOptionValuation {
            vix_future: T::zero(),
            call_price: T::zero(),
            put_price: T::zero(),
        };
    }
    let law = CirVix::new(p, expiry, vix_window);
    let rel_std = if law.mean_vix2.val() > 0. && law.unit_variance().val() > 0. {
        law.sigma * law.a * law.unit_variance().sqrt() / law.mean_vix2
    } else {
        T::zero()
    };
    let rel_var = rel_std * rel_std;
    let f = law.mean_vix2.sqrt() * (rel_var.ln_1p() * -0.125).exp();
    let total_std = rel_std * log_ratio(rel_var).sqrt() * 0.5;
    let price = |is_call| {
        ql_vol::black76_undiscounted(f, strike, total_std, T::one(), is_call) * discount_factor
    };
    VixOptionValuation {
        vix_future: f,
        call_price: price(true),
        put_price: price(false),
    }
}

/// Exact density of $Y = \tfrac{1}{2}\chi'^2(2\alpha, 2\mu)$ on $y > 0$ (continuous part;
/// when $\alpha = 0$ the atom $e^{-\mu}$ at $y = 0$ is handled separately).
///
/// Evaluates the continuous CIR non-central chi-squared transition density `f_Y(y)`
/// (or its smooth `n >= 1` Poisson-Gamma tail when `include_n0 == false`).
///
/// Evaluates $f_Y(y) = e^{-\mu - y} (y/\mu)^{(\alpha-1)/2} I_{\alpha-1}(2\sqrt{\mu y})$
/// using Hankel's asymptotic expansion of $e^{-z} I_\nu(z)$ for large $z = 2\sqrt{\mu y}$
/// and a mode-centered Poisson–Gamma Bessel series otherwise.
fn cir_half_nc_chi2_density_inner<T: Real>(alpha: T, mu: T, y: T, include_n0: bool) -> T {
    if y.val() <= 0.0 {
        return T::zero();
    }
    if y.val().sqrt() - (alpha.val() + mu.val()).sqrt() > 40. {
        return T::zero();
    }
    // At vanishing noncentrality the n=1 and n=2 Poisson terms still
    // contribute to the first and second derivatives. Avoid log(mu).
    if mu.val() * y.val() <= 0.01 * (alpha.val() + 1.) {
        let prefactor = (log_gamma_pdf_real(alpha + T::one(), y) - mu).exp();
        let central = if include_n0 { alpha / y } else { T::zero() };
        let mut tail = T::one();
        for n in (2..=10).rev() {
            tail = T::one() + tail * mu * y / ((alpha + (n - 1) as f64) * n as f64);
        }
        return prefactor * (central + mu * tail);
    }

    let sqrt_y = y.sqrt();
    let sqrt_mu = mu.sqrt();
    let z = sqrt_mu * sqrt_y * 2.0;
    let nu = alpha - T::one();
    let z_val = z.val();
    let nu_val = nu.val();

    // Hankel asymptotic expansion for exponentially scaled Bessel e^{-z} I_nu(z) when z >> nu^2.
    if z_val > 40.0 + 2.0 * nu_val * nu_val {
        let diff = sqrt_y - sqrt_mu;
        let log_pref = -(diff * diff) + nu * (sqrt_y / sqrt_mu).ln();
        if log_pref.val() < -730.0 {
            return T::zero();
        }
        let four_nu2 = nu * nu * 4.0;
        let inv_z = T::one() / z;
        let mut sum = T::one();
        let mut term = T::one();
        for m in 1..=20 {
            let odd = (2 * m - 1) as f64;
            let factor = -(four_nu2 - odd * odd) / (8.0 * m as f64) * inv_z;
            let next = term * factor;
            if next.val().abs() > term.val().abs() && m > 4 {
                break;
            }
            term = next;
            sum += term;
            if term.val().abs() <= 1e-17 * sum.val().abs() {
                break;
            }
        }
        let scaled_i = sum / (z * std::f64::consts::TAU).sqrt();
        let full = log_pref.exp() * scaled_i;
        if !include_n0 {
            let n0 = (log_gamma_pdf_real(alpha + T::one(), y) - mu).exp() * (alpha / y);
            return (full - n0).max_val(T::zero());
        }
        return full;
    }

    // Exact mode-centered Poisson–Gamma series (identical to Bessel I_{alpha-1} power series).
    let a_val = alpha.val();
    let m_val = mu.val();
    let y_val = y.val();
    let n_min = usize::from(!include_n0);
    let disc = ((a_val - 1.0) * (a_val - 1.0) + 4.0 * m_val * y_val).sqrt();
    let n_star = (((1.0 - a_val + disc) * 0.5).floor().max(n_min as f64)) as usize;
    let n_star_t = T::from_f64(n_star as f64);

    // term_n = (mu^n e^{-mu} / n!) * (y^{alpha + n - 1} e^{-y} / Gamma(alpha + n))
    // Note gamma_pdf(n + 1, mu) = mu^n e^{-mu} / Gamma(n + 1).
    let log_peak =
        log_gamma_pdf_real(n_star_t + T::one(), mu) + log_gamma_pdf_real(alpha + n_star_t, y);
    if log_peak.val() < -730.0 {
        return T::zero();
    }
    let peak = log_peak.exp();
    let mu_y = mu * y;
    let mut sum = peak;

    // Forward recurrence from n_star + 1 upward.
    let mut term = peak;
    for step in 1..=20_000 {
        let n = n_star + step;
        term *= mu_y / (T::from_f64(n as f64) * (alpha + T::from_f64((n - 1) as f64)));
        sum += term;
        if term.val() <= 1e-17 * sum.val() {
            break;
        }
    }

    // Backward recurrence from n_star - 1 downward to n_min.
    let mut term_b = peak;
    for n in (n_min..n_star).rev() {
        term_b *= (T::from_f64((n + 1) as f64) * (alpha + T::from_f64(n as f64))) / mu_y;
        sum += term_b;
        if term_b.val() <= 1e-17 * sum.val() {
            break;
        }
    }

    sum
}

pub(crate) fn cir_half_nc_chi2_density<T: Real>(alpha: T, mu: T, y: T) -> T {
    cir_half_nc_chi2_density_inner(alpha, mu, y, true)
}

/// Integrates `g(r)` under the CIR law, including its possible atom at the origin.
/// Near zero, separate the singular n=0 Gamma component from the smooth n>=1 tail.
fn integrate_cir_r_interval<T: Real>(
    alpha: T,
    mu: T,
    r_a: T,
    r_b: T,
    panels: usize,
    gl_order: usize,
    mut integrand_g: impl FnMut(T) -> T,
) -> T {
    if r_b.val() <= r_a.val() {
        return T::zero();
    }
    let rule = gauss_legendre(gl_order);
    let nodes = rule.nodes();
    let weights = rule.weights();

    let mut total = T::zero();
    let mut start = r_a;
    if r_a.val() == 0.0 && alpha.val() < 1.5 {
        let r_split = r_b.min_val(T::one());
        let y_split = r_split * r_split;

        // y = y_split exp(-s). Integrate the constant g(0) term analytically,
        // which also captures the atom and its derivative at alpha = 0.
        // The remainder decays at least as exp(-s/2) for Lipschitz g.
        let log_pref0 = -mu + alpha * y_split.ln() - ln_gamma_real(alpha + T::one());
        if log_pref0.val() > -730.0 {
            let g0 = integrand_g(T::zero());
            let mut residual = T::zero();
            for win in [0., 2., 8., 20., 40., 80.].windows(2) {
                let s_mid = 0.5 * (win[0] + win[1]);
                let s_half = 0.5 * (win[1] - win[0]);
                let mut panel = T::zero();
                for (&x, &w) in nodes.iter().zip(weights.iter()) {
                    let s = s_mid + s_half * x;
                    let r = r_split * (-0.5 * s).exp();
                    panel += (integrand_g(r) * (-(r * r)).exp() - g0) * (-alpha * s).exp() * w;
                }
                residual += panel * s_half;
            }
            total += log_pref0.exp() * (g0 + alpha * residual);
        }

        // Smooth n >= 1 component on [0, r_split] using quadratic map r = r_split * t^2
        //    so r^{2*alpha + 1} dr = 2 r_split^{2*alpha + 2} t^{4*alpha + 3} dt is >= C^3 smooth.
        let mut sub_rest = T::zero();
        for (&x, &w) in nodes.iter().zip(weights.iter()) {
            let t = 0.5 * (x + 1.0);
            let wt = 0.5 * w;
            let r = r_split * (t * t);
            let dr_dt = r_split * (2.0 * t);
            let y = r * r;
            let dens = cir_half_nc_chi2_density_inner(alpha, mu, y, false);
            sub_rest += integrand_g(r) * (r * 2.0 * dens) * dr_dt * wt;
        }
        total += sub_rest;

        start = r_split;
        if r_b.val() <= start.val() {
            return total;
        }
    }

    let n_pan = panels.max(1);
    let inv_n = 1.0 / (n_pan as f64);
    let span = r_b - start;
    for p in 0..n_pan {
        let a = start + span * (p as f64 * inv_n);
        let b = start + span * ((p + 1) as f64 * inv_n);
        let mid = (a + b) * 0.5;
        let half = (b - a) * 0.5;
        let mut sub = T::zero();
        for (&x, &w) in nodes.iter().zip(weights.iter()) {
            let r = mid + half * x;
            let y = r * r;
            let dens = cir_half_nc_chi2_density(alpha, mu, y);
            sub += integrand_g(r) * (r * 2.0 * dens) * w;
        }
        total += sub * half;
    }
    total
}

/// Integrates `g(r) * 2 r f_Y(r^2) dr` on `[r_tail, +inf)` via Gauss–Laguerre quadrature
/// with shift `r = r_tail + u` (`u >= 0`).
fn integrate_cir_r_tail<T: Real>(
    alpha: T,
    mu: T,
    r_tail: T,
    mut integrand_g: impl FnMut(T) -> T,
) -> Result<T, ModelsError> {
    let lag = gauss_laguerre(24, 0.0)?;
    let mut sum = T::zero();
    for (&u, &w) in lag.nodes().iter().zip(lag.weights().iter()) {
        let r = r_tail + u;
        let y = r * r;
        let dens = cir_half_nc_chi2_density(alpha, mu, y);
        if dens.val() == 0.0 && !dens.has_nonzero_derivative_lanes() {
            continue;
        }
        sum += integrand_g(r) * (r * 2.0 * dens) * (w * u.exp());
    }
    Ok(sum)
}

/// Exact CIR moments `(E[v_T], Var[v_T], E[VIX_T²])` from the affine transition law.
pub fn try_heston_bates_cir_vix_exact_moments<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
) -> Result<(T, T, T), ModelsError> {
    TapeScope::rollback_on_err(|| {
        validate_bates_vix_inputs(p, expiry, vix_window, T::one(), T::one())?;
        let law = CirVix::new(p, expiry, vix_window);
        let variance = law.variance();
        if ![law.mean_v, variance, law.mean_vix2]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput("non-finite exact CIR moments"));
        }
        Ok((law.mean_v, variance, law.mean_vix2))
    })
}

fn validate_bates_vix_inputs<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> Result<(), ModelsError> {
    if !p.heston.is_valid()
        || ![expiry, strike, discount_factor, p.lambda, p.mu_j, p.sigma_j]
            .iter()
            .all(Real::all_lanes_finite)
        || !vix_window.is_finite()
        || vix_window <= 0.0
        || expiry.val() < 0.0
        || strike.val() <= 0.0
        || discount_factor.val() < 0.0
        || p.lambda.val() < 0.0
        || p.sigma_j.val() < 0.0
    {
        return Err(ModelsError::InvalidInput(
            "invalid Heston/Bates exact chi2 VIX inputs",
        ));
    }
    Ok(())
}

// At a point mass with positive mean m, the central second, third and
// fourth moments contribute to the two expiry derivatives of E[sqrt(W)].
// For CIR and Gaussian quadratics the fourth cumulant is O(t³), leaving
// just 3 variance² in the fourth moment through second order.
pub(super) fn deterministic_vix_future<T: Real>(mean: T, variance: T, third: T) -> T {
    let root = mean.sqrt();
    if mean.val() <= 0.
        || (!variance.has_nonzero_derivative_lanes() && !third.has_nonzero_derivative_lanes())
    {
        return root;
    }
    let v = variance / mean / mean;
    let skew = third / mean / mean / mean;
    root * (T::one() - v * 0.125 + skew / 16. - v * v * (15. / 128.))
}

fn checked_vix_price<T: Real>(
    f: T,
    call: T,
    put: T,
    discount: T,
) -> Result<VixOptionValuation<T>, ModelsError> {
    let call_price = call * discount;
    let put_price = put * discount;
    if ![f, call_price, put_price]
        .iter()
        .all(Real::all_lanes_finite)
    {
        return Err(ModelsError::InvalidInput("non-finite VIX valuation"));
    }
    Ok(VixOptionValuation {
        vix_future: f,
        call_price,
        put_price,
    })
}

// Large noncentrality or shape makes the Poisson sum expensive and its
// integration limits almost coincident. Work in standard deviations instead.
fn concentrated_vix_price<T: Real>(
    law: &CirVix<T>,
    strike: T,
    discount: T,
) -> Result<VixOptionValuation<T>, ModelsError> {
    let d = law.initial * 2. + law.target;
    let x = law.initial / d;
    let y = law.target / d;
    let eps = law.sigma * (law.decay_time * 0.5 / d).sqrt();
    let eps2 = eps * eps;
    let nu = y - eps2;
    let root = law.mean_vix2.sqrt();
    let sd = law.a * d * eps;
    // DLMF 10.41.3, uniform Bessel expansion through U2. Complete
    // the square in the exponent before dividing by the tiny scale.
    let density = |z: T| {
        let h = (nu * nu + x * 4. * (x + y + eps * z)).sqrt();
        let w = (z + eps) * 2. / (nu + x * 2. + h);
        let exponent = -w * w * (x + nu * log_quadratic(eps * w));
        let p2 = (nu / h) * (nu / h);
        let r = eps2 / h;
        let u1 = (T::from_f64(3.) - p2 * 5.) / 24.;
        let u2 = (T::from_f64(81.) + p2 * (p2 * 385. - 462.)) / 1152.;
        exponent.exp() * (T::one() + r * (u1 + r * u2)) / (h * std::f64::consts::TAU).sqrt()
    };
    let integrate = |lo: T, hi: T, payoff: &dyn Fn(T) -> T| {
        integrate_legendre(lo, hi, 8, 32, |z| {
            let displacement = sd * z;
            let diff = displacement / ((law.mean_vix2 + displacement).sqrt() + root);
            payoff(diff) * density(z)
        })
    };
    let limit = T::from_f64(14.);
    // E[VIX²] is known, hence E[VIX] = root - E[(VIX-root)²]/(2 root).
    let future = root - integrate(-limit, limit, &|diff| diff * diff) / (root * 2.);
    let gap = strike - root;
    let cutoff = if sd.val() > 0. {
        (gap * (strike + root) / sd).min_val(limit).max_val(-limit)
    } else if gap.val() != 0. {
        limit * gap.val().signum()
    } else {
        T::zero()
    };
    let parity = future - strike;
    let (call, put) = if strike >= future {
        let call = integrate(cutoff, limit, &|diff| diff - gap);
        (call, call - parity)
    } else {
        let put = integrate(-limit, cutoff, &|diff| gap - diff);
        (put + parity, put)
    };
    checked_vix_price(future, call, put, discount)
}

/// Exact CIR non-central $\chi^2$ VIX future and European call/put pricer under Heston/Bates.
///
/// Directly integrates $\mathrm{VIX}_T = \sqrt{a v_T + b}$ and $(\mathrm{VIX}_T - K)_+$ against
/// the exact CIR transition density $v_T \stackrel{d}{=} \frac{1}{2 c_T} \chi'^2(\delta, \lambda_T)$
/// using Bessel $I_\nu$ / mode-centered Poisson–Gamma weights, strike-split composite Gauss–Legendre,
/// and Gauss–Laguerre tail quadrature in generic `<T: Real>` with [`TapeScope::rollback_on_err`].
pub fn try_price_heston_bates_vix_exact_chi2<T: Real>(
    p: &BatesParams<T>,
    expiry: T,
    vix_window: f64,
    strike: T,
    discount_factor: T,
) -> Result<VixOptionValuation<T>, ModelsError> {
    TapeScope::rollback_on_err(|| {
        validate_bates_vix_inputs(p, expiry, vix_window, strike, discount_factor)?;

        let law = CirVix::new(p, expiry, vix_window);
        let b = law.b;
        if !law.mean_vix2.all_lanes_finite() || !b.all_lanes_finite() {
            return Err(ModelsError::InvalidInput("non-finite VIX variance"));
        }
        if expiry.val() == 0.
            || crate::cos::passive_zero(law.sigma)
            || crate::cos::zero_variance(&p.heston)
        {
            let root = if expiry.val() == 0. && expiry.has_nonzero_derivative_lanes() {
                let scale = law.sigma * law.sigma * law.decay_time * 0.5;
                let variance = law.a * law.a * law.variance();
                let third =
                    law.a * law.a * law.a * scale * scale * (law.target + law.initial * 3.) * 2.;
                deterministic_vix_future(law.mean_vix2, variance, third)
            } else {
                law.mean_vix2.sqrt()
            };
            let gap = root - strike;
            return checked_vix_price(
                root,
                gap.max_val(T::zero()),
                (-gap).max_val(T::zero()),
                discount_factor,
            );
        }
        let scale = law.sigma * law.sigma * law.decay_time * 0.5;
        let d = law.initial * 2. + law.target;
        if d.val() > 0. && scale.val() <= 1e-5 * d.val() {
            return concentrated_vix_price(&law, strike, discount_factor);
        }
        if scale.val() <= 0. || !scale.all_lanes_finite() {
            return Err(ModelsError::InvalidInput("invalid VIX transition scale"));
        }
        let alpha = p.heston.feller_ratio();
        let mu = law.initial / scale;
        let beta_t = law.a * scale;

        let r_center = (alpha.val() + mu.val()).max(0.0).sqrt();
        let r_lo = (r_center - 9.5).max(0.0);
        let r_hi = r_center + 9.5 + 2.0 * (alpha.val() / (alpha.val() + mu.val() + 1.0)).sqrt();

        let vix_of_r = |r: T| -> T { (beta_t * (r * r) + b).sqrt() };

        // 1. Exact VIX future E[sqrt(a v_T + b)].
        let vix_future = integrate_cir_r_interval(
            alpha,
            mu,
            T::from_f64(r_lo),
            T::from_f64(r_hi),
            6,
            32,
            vix_of_r,
        ) + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), vix_of_r)?;

        // 2. Strike-split exact OTM option evaluation + exact put-call parity.
        let k2_minus_b = strike * strike - b;
        let (call_undisc, put_undisc) = if k2_minus_b.val() <= 0.0 {
            // VIX_T >= sqrt(b) >= K almost surely => Put == 0 identically.
            ((vix_future - strike).max_val(T::zero()), T::zero())
        } else {
            let r_k = (k2_minus_b / beta_t).sqrt();
            if r_k.val() <= r_center {
                // OTM/ATM put: integrate (K - sqrt(beta_t * r^2 + b)) on [r_lo, r_k].
                let put_u = if r_k.val() <= r_lo {
                    T::zero()
                } else {
                    integrate_cir_r_interval(alpha, mu, T::from_f64(r_lo), r_k, 6, 32, |r| {
                        strike - vix_of_r(r)
                    })
                };
                let put_u = put_u.max_val(T::zero());
                let call_u = put_u + (vix_future - strike);
                (call_u, put_u)
            } else {
                // OTM call: integrate (sqrt(beta_t * r^2 + b) - K) on [r_k, +inf).
                let call_u = if r_k.val() >= r_hi {
                    integrate_cir_r_tail(alpha, mu, r_k, |r| vix_of_r(r) - strike)?
                } else {
                    integrate_cir_r_interval(alpha, mu, r_k, T::from_f64(r_hi), 6, 32, |r| {
                        vix_of_r(r) - strike
                    }) + integrate_cir_r_tail(alpha, mu, T::from_f64(r_hi), |r| {
                        vix_of_r(r) - strike
                    })?
                };
                let call_u = call_u.max_val(T::zero());
                let put_u = call_u - (vix_future - strike);
                (call_u, put_u)
            }
        };

        checked_vix_price(vix_future, call_undisc, put_undisc, discount_factor)
    })
}

// The quadrature weights are probabilities. The width is in the same units
// as the nodes, either decimal volatility (QRH) or VIX points (quintic OU).
pub(crate) struct VixQuadrature<T: Real, const N: usize> {
    levels: [T; N],
    weights: [f64; N],
    expiry: T,
    width: f64,
    scale: T,
    pub(crate) forward: T,
}

impl<T: Real, const N: usize> VixQuadrature<T, N> {
    pub(crate) fn new(levels: [T; N], weights: [f64; N], expiry: T, width: f64) -> Self {
        let low = levels.iter().copied().fold(levels[0], T::min_val);
        let high = levels.iter().copied().fold(levels[0], T::max_val);
        // Centering also reproduces a constant level exactly.
        let mut forward = low;
        for (x, w) in levels.into_iter().zip(weights) {
            forward += (x - low) * w;
        }
        Self {
            levels,
            weights,
            expiry,
            width,
            scale: ((high - low) / width).min_val(T::one()),
            forward,
        }
    }

    // Reflect the smooth positive part at zero. The difference
    // s(y−k)−s(−y−k) preserves convexity, parity and both Black bounds.
    fn premium_and_digital(&self, strike: T, call: bool) -> (T, T) {
        let scale = self.scale;
        if scale.val() == 0. || strike.val() < 0. {
            let gap = self.forward - strike;
            let x = if call { gap } else { -gap };
            return if x.val() == 0. {
                (x * 0.5, T::from_f64(0.5))
            } else {
                ql_ad::smooth_positive_part(x, 0.)
            };
        }
        let smooth = |x: T| {
            if scale.val() == 1. {
                ql_ad::smooth_positive_part(x, self.width)
            } else if (x.val() / scale.val()).is_finite() {
                let (p, d) = ql_ad::smooth_positive_part(x / scale, self.width);
                (scale * p, d)
            } else {
                ql_ad::smooth_positive_part(x, 0.)
            }
        };
        let mut premium = T::zero();
        let mut digital = T::zero();
        for (level, w) in self.levels.into_iter().zip(self.weights) {
            let (y, k) = if call {
                (level, strike)
            } else {
                (strike, level)
            };
            let (price, slope) = smooth(y - k);
            let (image, image_slope) = smooth(-y - k);
            // Rationalize the difference when y is small relative to k.
            let sum = price + image;
            premium += (y / (k + sum)) * sum * w;
            digital += (if call {
                slope - image_slope
            } else {
                slope + image_slope
            }) * w;
        }
        (premium, digital)
    }

    pub(crate) fn option(&self, strike: T) -> (T, T, T) {
        let gap = self.forward - strike;
        let call = gap.val() <= 0.;
        let (otm, _) = self.premium_and_digital(strike, call);
        let iv = vix_implied_vol(self.forward, strike, self.expiry, otm, call);
        if call {
            (otm, otm - gap, iv)
        } else {
            (otm + gap, otm, iv)
        }
    }

    pub(crate) fn atm_skew(&self) -> T {
        let (price, digital) = self.premium_and_digital(self.forward, true);
        if price.val() == 0. || self.expiry.val() <= 0. {
            return T::zero();
        }
        let vol = vix_implied_vol(self.forward, self.forward, self.expiry, price, true);
        let root_t = self.expiry.sqrt();
        let d1 = vol * root_t * 0.5;
        // Differentiate the Black equation in log strike at K=F.
        ((-d1).norm_cdf() - digital) / (d1.norm_pdf() * root_t)
    }
}

fn vix_implied_vol<T: Real>(forward: T, strike: T, expiry: T, otm: T, call: bool) -> T {
    if expiry.val() <= 0. || otm.val() == 0. {
        T::zero()
    } else {
        ql_vol::implied_black_vol(forward, strike, expiry, otm, call)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuinticOuParams<T: Real = f64> {
    pub xi0: T,
    pub kappa: T,
    pub nu: T,
    pub rho: T,
    pub alpha0: T,
    pub alpha1: T,
    pub alpha3: T,
    pub alpha5: T,
}

/// VIX futures and discounted premiums are in index points (20 for 20%).
/// Volatilities are annualized decimals. The SPX skew is a local approximation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuinticOuVixSpxReport<T: Real> {
    pub vix_future: T,
    pub vix_call_price: T,
    pub vix_put_price: T,
    pub vix_implied_vol: T,
    pub spx_atm_vol: T,
    pub spx_atm_skew: T,
}

/// Standardized quintic OU with eight-node Gaussian quadrature. The polynomial
/// acts on the unit-variance factor. Its positive diffusion scale cancels from
/// VIX, while zero diffusion selects deterministic VIX. Supply the strike in
/// VIX points. Black volatility is zero for no time value and NaN on failure.
pub fn evaluate_quintic_ou_spx_vix<T: Real>(
    p: &QuinticOuParams<T>,
    expiry: T,
    vix_window: f64,
    vix_strike: T,
    discount_factor: T,
) -> QuinticOuVixSpxReport<T> {
    // 8-point Gauss-Hermite nodes for standard normal Z ~ N(0, 1)
    const GH_Z: [f64; 8] = [
        -4.1445471861258945,
        -2.8024858612875416,
        -1.636519042435108,
        -0.5390798113513751,
        0.5390798113513751,
        1.636519042435108,
        2.8024858612875416,
        4.1445471861258945,
    ];
    const GH_W: [f64; 8] = [
        0.00011261453837536777,
        0.009635220120788266,
        0.11723990766175901,
        0.37301225767907736,
        0.37301225767907736,
        0.11723990766175901,
        0.009635220120788266,
        0.00011261453837536777,
    ];

    let t_exp = expiry.max_val(T::zero());
    let delta = vix_window.max(1e-4);
    // The common polynomial scale cancels before either square is taken.
    let coeffs = [p.alpha0, p.alpha1, p.alpha3, p.alpha5];
    let scale = coeffs.iter().map(|x| x.val().abs()).fold(0., f64::max);
    let [a0, a1, a3, a5] = if scale == 0. {
        [T::one(), T::zero(), T::zero(), T::zero()]
    } else {
        coeffs.map(|x| x / scale)
    };
    let poly_sq_exp = |m_z: T, s_z: T| -> T {
        let mut s = T::zero();
        for (&z_i, &w_i) in GH_Z.iter().zip(GH_W.iter()) {
            let x = m_z + s_z * z_i;
            let x2 = x * x;
            let p_x = a0 + x * (a1 + x2 * (a3 + x2 * a5));
            s += p_x * p_x * w_i;
        }
        s
    };

    // Unconditional normalization E[P(Z)^2] so E[sigma_u^2] == xi0 identically
    let norm_denom = poly_sq_exp(T::zero(), T::one());

    // 4-point Gauss-Legendre over u in [T, T + delta] for conditional VIX_T^2(Z)
    const GL_X: [f64; 4] = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    const GL_W: [f64; 4] = [
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ];

    let variance = |dt: T| dt * crate::short_rate::decay_integral_ratio(p.kappa * dt * 2.);
    let var_x_t = if p.nu.val() == 0. {
        T::zero()
    } else {
        variance(t_exp)
    };
    let mut rho_u = [T::zero(); 4];
    let mut s_cond = [T::zero(); 4];
    for (i, &gx) in GL_X.iter().enumerate() {
        let tau = 0.5 * delta * (gx + 1.0);
        let decay = (-p.kappa * (2.0 * tau)).exp();
        let carried = var_x_t * decay;
        let var_inc = variance(T::from_f64(tau));
        let var_u = carried + var_inc;
        rho_u[i] = smooth_sqrt_pos(carried / var_u);
        s_cond[i] = smooth_sqrt_pos(var_inc / var_u);
    }

    let levels = GH_Z.map(|z_node| {
        let mut vix2_z = T::zero();
        for (i, &gw) in GL_W.iter().enumerate() {
            let m_cond = rho_u[i] * z_node;
            let cond_exp = p.xi0 * poly_sq_exp(m_cond, s_cond[i]) / norm_denom;
            vix2_z += cond_exp * (0.5 * gw);
        }
        smooth_sqrt_pos(vix2_z) * 100.
    });
    let quotes = VixQuadrature::new(levels, GH_W, t_exp, 1e-4);
    let (call, put, vix_iv) = quotes.option(vix_strike);
    let atm_poly_deriv = a1 + a3 * 3.0 + a5 * 15.0;
    let eff_vvol = p.nu * atm_poly_deriv.abs() / norm_denom.sqrt();

    let spx_atm_vol = smooth_sqrt_pos(p.xi0);
    let spx_atm_skew = p.rho * eff_vvol * decay_ratio(p.kappa * t_exp);

    QuinticOuVixSpxReport {
        vix_future: quotes.forward,
        vix_call_price: discount_factor * call,
        vix_put_price: discount_factor * put,
        vix_implied_vol: vix_iv,
        spx_atm_vol,
        spx_atm_skew,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixedRoughBergomiVixSpec<T: Real = f64> {
    pub xi0: T,
    pub hurst: T,
    pub mixing_weight_lambda: T,
    pub nu1: T,
    pub nu2: T,
    pub expiry: T,
    pub vix_window: f64,
    pub strike: T,
    pub discount_factor: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixedRoughBergomiVixReport<T: Real = f64> {
    pub vix_future: T,
    pub vix_call_price: T,
    pub vix_put_price: T,
    pub vix_implied_vol: T,
    pub proxy_sigma1: T,
    pub proxy_sigma2: T,
    pub vix_atm_skew_proxy: T,
}

// Kernel moments in the weak expansion. The two singular corners occur at
// u=T and t=T. A sixth-power change of variables resolves both endpoints.
fn mixed_kernel_moments<T: Real>(h: T, expiry: T, window: f64) -> [T; 5] {
    if window == 0. {
        let v = expiry.pow(h * 2.);
        return [v, v, T::zero(), T::zero(), T::zero()];
    }
    const N: usize = 24;
    let rule = gauss_legendre(N);
    let mut u = [0.; N];
    let mut weights = [0.; N];
    for i in 0..N {
        let x = 0.5 * (1. + rule.nodes()[i]);
        u[i] = x.powi(6);
        weights[i] = rule.weights()[i] * 3. * x.powi(5);
    }
    let h2 = h * 2.;
    let root_h2 = h2.sqrt();
    let mut variance = [T::zero(); N];
    let mut covariance = [T::zero(); N];
    for i in 0..N {
        let tau = T::from_f64(u[i] * window);
        variance[i] = -(expiry + tau).pow(h2) * (-h2 * (expiry / tau).ln_1p()).exp_m1();
        let mut kernel = [T::zero(); N];
        let mut mean = T::zero();
        let remaining = expiry * u[i];
        for j in 0..N {
            kernel[j] = root_h2 * (remaining + u[j] * window).pow(h - 0.5);
            mean += kernel[j] * weights[j];
        }
        let factor = mean * expiry * weights[i];
        for j in 0..N {
            covariance[j] += kernel[j] * factor;
        }
    }
    let average = |a: &[T; N]| {
        a.iter()
            .zip(weights)
            .fold(T::zero(), |sum, (&x, w)| sum + x * w)
    };
    let v = average(&variance);
    let c = average(&covariance);
    let mut vv = T::zero();
    let mut vc = T::zero();
    let mut cc = T::zero();
    for i in 0..N {
        let dv = variance[i] - v;
        let dc = covariance[i] - c;
        vv += dv * dv * weights[i];
        vc += dc * dv * weights[i];
        cc += dc * dc * weights[i];
    }
    [v, c, vv, vc, cc]
}

/// Bourgey, De Marco & Gobet (2022), Theorem 3.1, with a normalized kernel
/// `nu sqrt(2H) (u-t)^(H-1/2)`. Futures, strikes and premiums use VIX points.
/// This is a weak expansion, with the option integrated on its exercise region.
/// Black vol is annualized in decimals. Outside the quadrature range zero time
/// value gives zero vol, except when the exact lognormal law is available.
pub fn evaluate_mixed_rough_bergomi_vix<T: Real>(
    spec: &MixedRoughBergomiVixSpec<T>,
) -> MixedRoughBergomiVixReport<T> {
    let t = spec.expiry;
    let level = smooth_sqrt_pos(spec.xi0) * 100.;
    let gap = spec.strike - level;
    let lam = spec
        .mixing_weight_lambda
        .max_val(T::zero())
        .min_val(T::one());
    let other = T::one() - lam;
    let n1 = spec.nu1.max_val(T::zero());
    let n2 = spec.nu2.max_val(T::zero());
    let absent = |x: T| crate::cos::passive_zero(x);
    if t.val() <= 0.
        || level.val() == 0.
        || ((absent(lam) || absent(n1)) && (absent(other) || absent(n2)))
    {
        return MixedRoughBergomiVixReport {
            vix_future: level,
            vix_call_price: (-gap).max_val(T::zero()) * spec.discount_factor,
            vix_put_price: gap.max_val(T::zero()) * spec.discount_factor,
            vix_implied_vol: T::zero(),
            proxy_sigma1: T::zero(),
            proxy_sigma2: T::zero(),
            vix_atm_skew_proxy: T::zero(),
        };
    }
    let h = if spec.hurst.val() > 0. {
        spec.hurst.min_val(T::from_f64(0.5))
    } else {
        T::from_f64(0.02)
    };
    let window = spec.vix_window.max(0.);
    // With no kernel variation across the window, a single leg is exactly
    // lognormal, even in the wings beyond the Gaussian integration limits.
    if (window == 0. || absent(h - 0.5)) && (absent(lam) || absent(other) || absent(n1 - n2)) {
        let th = t.pow(h);
        let sigma = (if absent(lam) { n2 } else { n1 }) * th * 0.5;
        let shift = -sigma * sigma * 0.5;
        let future = level * shift.exp();
        let parity = if shift.val() > -0.5 {
            level * shift.exp_m1() - gap
        } else {
            future - spec.strike
        };
        let vol = sigma / t.sqrt();
        let premium = |call| {
            spec.discount_factor
                * ql_vol::black76_with_difference(future, spec.strike, parity, vol, t, call)
        };
        return MixedRoughBergomiVixReport {
            vix_future: future,
            vix_call_price: premium(true),
            vix_put_price: premium(false),
            vix_implied_vol: vol,
            proxy_sigma1: n1 * th,
            proxy_sigma2: n2 * th,
            vix_atm_skew_proxy: T::zero(),
        };
    }
    let [v, c, vv, vc, cc] = if h.has_nonzero_derivative_lanes() || t.has_nonzero_derivative_lanes()
    {
        mixed_kernel_moments(h, t, window)
    } else {
        mixed_kernel_moments(h.val(), t.val(), window).map(T::from_f64)
    };
    let sqrt_c = c.sqrt();
    // Cancel powers of nu before dividing the likelihood-ratio corrections
    // by sigma and sigma². A zero-amplitude leg then has zero correction.
    let leg = |n: T| {
        let n2 = n * n;
        [
            -n2 * v * 0.5,
            n * sqrt_c,
            n2 * ((v - c) * 0.5 + n2 * vv * 0.125),
            -n2 * n * vc * 0.5 / sqrt_c,
            n2 * cc * 0.5 / c,
        ]
    };
    let [m1, s1, a1, b1, d1] = leg(n1);
    let [m2, s2, a2, b2, d2] = leg(n2);
    let displacement = |z: T| lam * (m1 + s1 * z).exp_m1() + other * (m2 + s2 * z).exp_m1();
    let amounts = |z: T| (lam * (m1 + s1 * z).exp(), other * (m2 + s2 * z).exp());
    let corrected_gap = |z: T| {
        let (x, y) = amounts(z);
        let root = (x + y).sqrt();
        let change = if root.val() < 0.5 {
            root - T::one()
        } else {
            displacement(z) / (root + T::one())
        };
        let z2 = z * z - T::one();
        let corr = x * (a1 + b1 * z + d1 * z2) + y * (a2 + b2 * z + d2 * z2);
        level * (change + corr * 0.5 / root)
    };

    // The proxy is monotone. Split the call/put integral where its value
    // crosses the strike, including the moving boundary in the AD graph.
    const LIMIT: f64 = 12.;
    let limit = T::from_f64(LIMIT);
    let threshold = (gap / level) * (spec.strike / level + T::one());
    let residual = |z: T| displacement(z) - threshold;
    let cutoff = if lam.val() * s1.val() + other.val() * s2.val() == 0. && gap.val() == 0. {
        T::zero()
    } else if spec.strike.val() <= 0. || residual(-limit).val() >= 0. {
        -limit
    } else if residual(limit).val() <= 0. {
        limit
    } else {
        ql_math::solvers::brent_solve_ad_analytic(
            residual,
            |z| {
                let (x, y) = amounts(T::from_f64(z));
                let (p, q) = (x * s1, y * s2);
                (p + q, p.val() * s1.val() + q.val() * s2.val())
            },
            -LIMIT,
            LIMIT,
            1e-13,
            100,
        )
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let integrate = |lo: T, hi: T, k: T| {
        integrate_legendre(lo, hi, 4, 24, |z| (corrected_gap(z) - k) * z.norm_pdf())
    };
    let mean_change = integrate(-limit, limit, T::zero());
    let future = level + mean_change;
    let parity = mean_change - gap;
    let is_call = parity.val() <= 0.;
    let otm = if is_call {
        integrate(cutoff, limit, gap)
    } else {
        -integrate(-limit, cutoff, gap)
    }
    .max_val(T::zero());
    let call = if is_call { otm } else { otm + parity };
    let put = if is_call { otm - parity } else { otm };
    let eff = (lam * s1 + other * s2) * 0.5 / t.sqrt();
    let iv = vix_implied_vol(future, spec.strike, t, otm, is_call);
    let skew = if eff.val() > 0. {
        lam * other * (s2 - s1) * (s2 - s1) / (eff * t)
    } else {
        T::zero()
    };
    MixedRoughBergomiVixReport {
        vix_future: future,
        vix_call_price: spec.discount_factor * call,
        vix_put_price: spec.discount_factor * put,
        vix_implied_vol: iv,
        proxy_sigma1: s1,
        proxy_sigma2: s2,
        vix_atm_skew_proxy: skew,
    }
}
