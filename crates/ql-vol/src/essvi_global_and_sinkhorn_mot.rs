//! Global eSSVI projection and finite maximum-entropy martingale transport.
use ql_ad::Real;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum GlobalEssviMotError {
    InvalidInput(&'static str),
    NonFinite,
    NotConverged,
}
impl fmt::Display for GlobalEssviMotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for GlobalEssviMotError {}

/// Positive homogeneous smooth approximation to `min(x,y)`.  Inputs are required
/// to be positive. The result can round to the smaller input.
pub fn positive_smooth_min(x: f64, y: f64, q: f64) -> Result<f64, GlobalEssviMotError> {
    if !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 || !q.is_finite() || q <= 0.0 {
        return Err(GlobalEssviMotError::InvalidInput(
            "positive smooth minimum requires x,y,q > 0",
        ));
    }
    // At small orders a tiny ratio can still have a material q-th power.
    // Keep the scale in the exponent if the multiplier alone underflows.
    let m = if q < 1. {
        let lo = x.min(y);
        let log_ratio = ql_math::scaled_math::log_ratio(lo, x.max(y));
        let adjustment = -(q * log_ratio).exp().ln_1p() / q;
        if adjustment < f64::MIN_POSITIVE.ln() {
            (lo.ln() + adjustment).exp()
        } else {
            lo * adjustment.exp()
        }
    } else {
        smooth_min(x, y, q)
    };
    if m > 0.0 {
        Ok(m)
    } else {
        Err(GlobalEssviMotError::NonFinite)
    }
}

fn smooth_min<T: Real>(a: T, b: T, q: f64) -> T {
    let (lo, hi) = if a.val() < b.val() { (a, b) } else { (b, a) };
    lo * (T::one() + (lo / hi).powf(q)).powf(-1.0 / q)
}

#[derive(Clone, Debug, PartialEq)]
pub struct EssviSlice<T = f64> {
    pub expiry: T,
    pub theta: T,
    pub rho: T,
    pub psi: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalEssviSpec<T = f64> {
    pub expiries: Vec<T>,
    pub theta: Vec<T>,
    pub rho: Vec<T>,
    pub psi: Vec<T>,
    /// Order of the homogeneous smooth minimum for repairs, at least two.
    pub smooth_order: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalEssviReport<T = f64> {
    pub slices: Vec<EssviSlice<T>>,
    /// Upper ψ caps in expiry order before applying the forward φ constraint.
    pub suffix_bounds: Vec<T>,
    /// Minimum distance in ψ to the Gatheral–Jacquier caps.
    pub min_butterfly: T,
    /// Least increment of θ, ψ(1±ρ) and −ψ/θ, or zero for a single tenor.
    pub min_calendar: T,
}

/// Project target levels into the strict sufficient region in Mingone (2022),
/// equations (5)–(6). Already interior surfaces pass through unchanged.
/// Otherwise raise deficient ATM variances and use smooth suffix caps before
/// clipping ψ. This is a deterministic projection, not a fit to option quotes.
pub fn calibrate_global_essvi<T: Real>(
    spec: &GlobalEssviSpec<T>,
) -> Result<GlobalEssviReport<T>, GlobalEssviMotError> {
    ql_ad::TapeScope::rollback_on_err(|| project_levels(spec))
}

fn project_levels<T: Real>(
    spec: &GlobalEssviSpec<T>,
) -> Result<GlobalEssviReport<T>, GlobalEssviMotError> {
    let n = spec.expiries.len();
    if n == 0 || spec.theta.len() != n || spec.rho.len() != n || spec.psi.len() != n {
        return Err(GlobalEssviMotError::InvalidInput(
            "inconsistent eSSVI vectors",
        ));
    }
    let q = spec.smooth_order;
    if !q.is_finite() || q < 2.0 {
        return Err(GlobalEssviMotError::InvalidInput(
            "smooth order must be at least two",
        ));
    }
    let mut slices = Vec::with_capacity(n);
    let mut factors = vec![T::one(); n];
    let mut interior = true;
    for (i, factor) in factors.iter_mut().enumerate() {
        let expiry = spec.expiries[i];
        let theta = spec.theta[i];
        let rho = spec.rho[i];
        let psi = spec.psi[i];
        if ![expiry, theta, rho, psi].iter().all(Real::all_lanes_finite) {
            return Err(GlobalEssviMotError::NonFinite);
        }
        if expiry.val() <= 0.0
            || (i > 0 && expiry.val() <= spec.expiries[i - 1].val())
            || theta.val() <= 0.0
            || rho.val().abs() >= 1.0
            || psi.val() <= 0.0
        {
            return Err(GlobalEssviMotError::InvalidInput(
                "require increasing positive expiries, positive theta and psi, and |rho| < 1",
            ));
        }
        let s = EssviSlice {
            expiry,
            theta,
            rho,
            psi,
        };
        if i > 0 {
            let prev = spec.rho[i - 1];
            *factor = ((T::one() + prev) / (T::one() + rho))
                .max_val((T::one() - prev) / (T::one() - rho));
            interior &= calendar_slack(&slices[i - 1], &s).val() > 0.0;
        }
        let (a, b) = butterfly_caps(&s);
        interior &= psi.val() < a.val().min(b.val());
        slices.push(s);
    }

    // Reserve room in *each* recursion step, including long chains with
    // alternating skew. This avoids repeatedly bisecting a narrow ψ interval.
    const PAD: f64 = 1e-10;
    if !interior {
        for i in 1..n {
            factors[i] = factors[i] * (1.0 + PAD);
            let floor = slices[i - 1].theta * factors[i] * (1.0 + 2.0 * PAD);
            slices[i].theta = slices[i].theta.max_val(floor);
            if !slices[i].theta.all_lanes_finite() {
                return Err(GlobalEssviMotError::NonFinite);
            }
        }
    }
    let mut suffix = vec![T::zero(); n];
    let bound = |a: T, b: T| {
        if interior {
            a.min_val(b)
        } else {
            smooth_min(a, b, q)
        }
    };
    for i in (0..n).rev() {
        let (a, b) = butterfly_caps(&slices[i]);
        let cap = bound(a, b);
        suffix[i] = if i + 1 == n {
            cap
        } else {
            bound(cap, suffix[i + 1] / factors[i + 1])
        };
        if !suffix[i].all_lanes_finite() || suffix[i].val() <= 0.0 {
            return Err(GlobalEssviMotError::NonFinite);
        }
    }
    let mut min_b = T::from_f64(f64::MAX);
    let mut min_c = if n == 1 { T::zero() } else { min_b };
    for i in 0..n {
        if !interior {
            let mut hi = suffix[i] * (1.0 - PAD);
            let mut lo = T::zero();
            if i > 0 {
                let prev = &slices[i - 1];
                lo = prev.psi * factors[i];
                let cap = ql_math::scaled_math::mul_ratio(prev.psi, slices[i].theta, prev.theta);
                hi = hi.min_val(cap * (1.0 - PAD));
            }
            slices[i].psi = slices[i].psi.max_val(lo).min_val(hi);
        }
        let s = &slices[i];
        let (a, b) = butterfly_caps(s);
        min_b = min_b.min_val(a.min_val(b) - s.psi);
        if i > 0 {
            min_c = min_c.min_val(calendar_slack(&slices[i - 1], s));
        }
        let phi = s.psi.val() / s.theta.val();
        if !phi.is_finite()
            || phi == 0.0
            || ![s.theta, s.psi, min_b, min_c]
                .iter()
                .all(Real::all_lanes_finite)
        {
            return Err(GlobalEssviMotError::NonFinite);
        }
        if s.psi.val() <= 0.0 || min_b.val() <= 0.0 || (i > 0 && min_c.val() <= 0.0) {
            return Err(GlobalEssviMotError::NotConverged);
        }
    }
    Ok(GlobalEssviReport {
        slices,
        suffix_bounds: suffix,
        min_butterfly: min_b,
        min_calendar: min_c,
    })
}

fn butterfly_caps<T: Real>(s: &EssviSlice<T>) -> (T, T) {
    let d = T::one() + s.rho.abs();
    let root = if s.theta.val() < 2. * f64::MIN_POSITIVE {
        s.theta.sqrt() / d.sqrt()
    } else {
        (s.theta / d).sqrt()
    };
    (T::from_f64(4.0) / d, root * 2.)
}

// Gatheral–Jacquier Theorem 4.2 for supplied marginals. The curvature
// bound is inclusive, with rounding measured relative to the ATM variance.
pub(crate) fn essvi_within_caps(theta: f64, rho: f64, psi: f64) -> bool {
    let d = 1. + rho.abs();
    psi * d < 4. && (psi / theta.sqrt()).powi(2) * d <= 4. * (1. + 4. * f64::EPSILON)
}

// Both wing slopes and ATM variance must increase while φ = ψ/θ decreases.
fn calendar_slack<T: Real>(a: &EssviSlice<T>, b: &EssviSlice<T>) -> T {
    (b.theta - a.theta)
        .min_val(b.psi * (T::one() + b.rho) - a.psi * (T::one() + a.rho))
        .min_val(b.psi * (T::one() - b.rho) - a.psi * (T::one() - a.rho))
        .min_val(a.psi / a.theta - b.psi / b.theta)
}

#[inline]
fn essvi_total_variance<T: Real>(s: &EssviSlice<T>, k: T) -> T {
    if k.val() == 0. && s.theta.val() > 0. && !T::has_nested_derivatives() {
        // The quadratic coefficient's sensitivities first enter at third
        // order. Evaluating it directly keeps w(0) exactly linear in θ.
        let (p, r) = (s.psi.val(), s.rho.val());
        let c = (p / s.theta.val()) * p * (1. - r) * (1. + r) * 0.25;
        return s.theta + k * (s.rho * s.psi + k * c);
    }
    essvi_geometry(s.theta, s.rho, s.psi, k).0
}

fn essvi_geometry<T: Real>(theta: T, rho: T, psi: T, k: T) -> (T, T, T, f64) {
    // Scale only where ψk or a+r could overflow. Normalizing tiny θ to
    // one before differentiating would square its reciprocal in the Hessian.
    let large = theta.val().max((psi.val() * k.val()).abs()) > f64::MAX / 4.;
    let scale = if large { 0.25 } else { 1. };
    let x = psi * (k * scale);
    let a = theta * scale + rho * x;
    let b = x * ((T::one() - rho) * (T::one() + rho)).sqrt();
    let r = ql_math::scaled_math::hypot(a, b);
    // Rationalize only the cancelling wing. At the money dividing by
    // r+a would introduce unnecessary mixed derivatives of 1/θ.
    let w = if a.val() >= 0. {
        (a + r) * 0.5
    } else {
        b * (b / (r - a)) * 0.5
    };
    (w / scale, x, r, scale)
}

/// Total variance, log-strike slope and Gatheral–Jacquier density factor.
pub(crate) fn essvi_density_terms<T: Real>(theta: T, rho: T, psi: T, k: T) -> (T, T, T) {
    let (w, x, r, scale) = essvi_geometry(theta, rho, psi, k);
    let t = theta * scale;
    let d = (T::one() - rho) * (T::one() + rho);
    let u = (x + rho * t) / r;
    // When ρ and u nearly cancel, use (u² - ρ²) / (u - ρ).
    let slope = if rho.val() * u.val() < 0. {
        d * (x / r) * (u + rho * (t / r)) / (u - rho)
    } else {
        rho + u
    };
    let wp = psi * slope * 0.5;
    let wpp = (psi / r) * psi * d * (t / r) * (t / r) * (0.5 * scale);
    let g = crate::surface::durrleman_terms(k, w, wp, wpp).1;
    (w, wp, g)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinkhornMotSpec<T = f64> {
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub source: Vec<T>,
    pub target: Vec<T>,
    pub epsilon: T,
    pub iterations: usize,
    pub gauge_penalty: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SinkhornMotReport<T = f64> {
    pub coupling: Vec<Vec<T>>,
    pub dual_source: Vec<T>,
    pub dual_target: Vec<T>,
    pub marginal_error: T,
    pub martingale_error: T,
}

/// Maximum-entropy martingale coupling. For fixed marginals the squared
/// transport cost is `E[Y²] − E[X²]` for every martingale, so every positive
/// epsilon gives the same solution. The log dual is solved by damped Newton.
/// Its affine gauge is fixed at the contact strikes, with no penalty bias.
/// AD directions must preserve the support face, total mass and equal means.
pub fn solve_sinkhorn_mot<T: Real>(
    spec: &SinkhornMotSpec<T>,
) -> Result<SinkhornMotReport<T>, GlobalEssviMotError> {
    use ql_ad::TransportError;
    if !spec.epsilon.all_lanes_finite()
        || spec.epsilon.val() <= 0.
        || !spec.gauge_penalty.all_lanes_finite()
        || spec.gauge_penalty.val() < 0.
    {
        return Err(GlobalEssviMotError::InvalidInput(
            "expected positive epsilon and nonnegative gauge penalty",
        ));
    }
    let law = ql_ad::try_entropy_martingale(
        &spec.source,
        &spec.target,
        &spec.x,
        &spec.y,
        spec.iterations,
    )
    .map_err(|err| match err {
        TransportError::InvalidInput(msg) => GlobalEssviMotError::InvalidInput(msg),
        TransportError::Infeasible => {
            GlobalEssviMotError::InvalidInput("marginals fail convex order")
        }
        TransportError::Numerical => GlobalEssviMotError::NonFinite,
        TransportError::NotConverged => GlobalEssviMotError::NotConverged,
    })?;
    Ok(SinkhornMotReport {
        coupling: law.coupling,
        dual_source: law.log_source,
        dual_target: law.log_target,
        marginal_error: T::from_f64(law.marginal_error),
        martingale_error: T::from_f64(law.martingale_error),
    })
}

pub fn evaluate_essvi_slice<T: Real>(slice: &EssviSlice<T>, log_moneyness: T) -> T {
    essvi_total_variance(slice, log_moneyness)
}
