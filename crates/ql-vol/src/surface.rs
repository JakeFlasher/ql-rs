use crate::black::VolError;
use crate::piecewise_variance_surface::{linear_segment, sqrt_ratio};
use crate::{
    EssviSlice, GlobalEssviMotError, GlobalEssviSpec, calibrate_global_essvi, evaluate_essvi_slice,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real};
use ql_math::scaled_math::{log_ratio, mul_ratio};
use ql_math::{MathError, levenberg_marquardt};
use std::borrow::Cow;

// Annualize a linear interpolation of total variances. Propagate the
// weighted norm itself: either volatility can be too small to square.
pub(crate) fn variance_blend<T: Real>(t: T, t0: T, t1: T, v0: T, v1: T) -> T {
    use ql_ad::{Jet2Term, ScaledJetCoeff as W};
    let inputs = [v0, v1, t, t0, t1];
    let active = inputs.iter().any(Real::has_nonzero_derivative_lanes);
    if !active && (1e-60..=1e60).contains(&t0.val()) && t1.val() <= 1e60 {
        let dt = t1.val() - t0.val();
        let a = ((t1.val() - t.val()) / dt) * (t0.val() / t.val());
        let b = ((t.val() - t0.val()) / t.val()) * (t1.val() / dt);
        return T::from_f64((v0.val() * a.sqrt()).hypot(v1.val() * b.sqrt()));
    }

    // Differentiate the two time weights before rounding them. A weight
    // can be smaller than MIN_SUBNORMAL while its variance term is large.
    let [u, v, t, l, r] = inputs.map(|x| W::from_f64(x.val()));
    let dt = r - l;
    let a = l * (r - t) / dt / t;
    let b = r * (t - l) / dt / t;
    let q = ql_math::scaled_math::scaled_sqrt(a * u * u + b * v * v);
    if !active || q.is_zero() || !q.to_f64().is_finite() {
        return T::from_f64(q.to_f64());
    }
    if T::derivative_order() > 2 {
        // Work in units of the blended variance. Keep the two annual
        // volatilities and both time gaps active in the ratio.
        let [v0, v1, time, t0, t1] = inputs;
        let inv = W::from_f64(1.) / dt / t;
        let scale = inv / q / q;
        let norm = T::sum_products(&[
            (scale, [v0, v0, t0, t1 - time]),
            (scale, [v1, v1, t1, time - t0]),
        ]);
        let clock = T::sum_products(&[(inv, [time, t1 - t0])]);
        let ratio = (norm / clock).sqrt();
        return T::from_f64(q.to_f64()) + T::sum_products(&[(q, [ratio - ratio.val()])]);
    }
    let da = [
        -l * r / dt / t / t,
        r * (r - t) / dt / dt / t,
        l * (t - l) / dt / dt / t,
    ];
    let dl = -r * r / dt / dt / t / t;
    let dr = l * l / dt / dt / t / t;
    let lr = (r * (t - l) - l * (r - t)) / dt / dt / dt / t;
    let dda = [
        [-da[0] * 2. / t, dl, dr],
        [dl, da[1] * 2. / dt, lr],
        [dr, lr, -da[2] * 2. / dt],
    ];
    let (du, dv, dw) = (a * u / q, b * v / q, (u - v) * (u + v) * 0.5 / q);
    // In the two volatilities the Hessian is rank one.
    let h = a * b / q / q / q;
    let mut jet = Jet2Term::zero();
    jet.grad[0] = du;
    jet.grad[1] = dv;
    jet.hess[0][0] = h * v * v;
    jet.hess[1][1] = h * u * u;
    jet.hess[0][1] = -h * u * v;
    jet.hess[1][0] = jet.hess[0][1];
    for i in 0..3 {
        jet.grad[i + 2] = dw * da[i];
        jet.hess[0][i + 2] = (u - du * dw) * da[i] / q;
        jet.hess[1][i + 2] = (-v - dv * dw) * da[i] / q;
        jet.hess[i + 2][0] = jet.hess[0][i + 2];
        jet.hess[i + 2][1] = jet.hess[1][i + 2];
        for j in 0..3 {
            jet.hess[i + 2][j + 2] = dw * (dda[i][j] - dw * da[i] * da[j] / q);
        }
    }
    T::lift_jet2(&inputs, q.to_f64(), &jet)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BourgeyGatheralBergomiGuyonSmileSpec<T: Real = f64> {
    pub forward_price: T,
    pub strike_price: T,
    pub maturity: T,
    pub initial_instantaneous_vol: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_corr_rho: T,
    pub hurst_exponent: T,
    pub mean_reversion_lambda: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BourgeyGatheralBergomiGuyonSmileReport<T: Real = f64> {
    /// Quoted ATM volatility squared times maturity.
    pub total_variance_w: T,
    pub spot_variance_functional_c_x_xi: T,
    pub variance_autocorr_functional_c_xi_xi: T,
    pub cross_derivative_functional_c_mu: T,
    pub atm_implied_vol_second_order: T,
    pub atm_skew_st: T,
    pub atm_curvature_kt: T,
    pub strike_implied_vol: T,
    pub first_order_ssr: T,
    pub second_order_ssr: T,
}

#[doc(hidden)]
pub fn gamma_real<T: Real>(z: T) -> T {
    // Lanczos approximation with Euler reflection, evaluated entirely in the scalar/AD domain.
    const COEFF: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z.val() < 0.5 {
        if z.val() < 0.0 && z.val() == z.val().trunc() {
            return T::from_f64(f64::NAN);
        }
        let pi = T::from_f64(std::f64::consts::PI);
        pi / ((pi * z).sin() * gamma_real(T::one() - z))
    } else {
        let zz = z - 1.0;
        let mut x = T::from_f64(COEFF[0]);
        for (i, &c) in COEFF.iter().enumerate().skip(1) {
            x += T::from_f64(c) / (zz + i as f64);
        }
        let q = zz + 7.5;
        T::from_f64((2.0 * std::f64::consts::PI).sqrt()) * q.pow(zz + 0.5) * (-q).exp() * x
    }
}

// Shared by the fractional, exponential-sum and two-factor Bergomi engines.
#[doc(hidden)]
pub mod bergomi_bg {
    use super::{BourgeyGatheralBergomiGuyonSmileReport, gamma_real};
    use ql_ad::Real;

    pub fn positive_or<T: Real>(v: T, fallback: f64) -> T {
        if v.val().is_finite() && v.val() <= 0. {
            T::from_f64(fallback)
        } else {
            v
        }
    }

    pub fn hurst<T: Real>(h: T, fallback: f64) -> T {
        if h.val().is_finite() && h.val() > 0.5 {
            T::from_f64(0.5)
        } else {
            positive_or(h, fallback)
        }
    }

    // Flat forward variance. Time in the loading integrals runs from zero to one.
    // Expand the square root of the total variance polynomial through order two
    // in omega (Bourgey and Gatheral, arXiv:2609.17869, equations 2.5–2.7).
    pub fn smile_moments<T: Real>(
        s0: T,
        w0: T,
        expiry: T,
        omega: T,
        leverage: T,
        cxx: T,
        cmu: T,
    ) -> (T, T, T) {
        let leverage2 = leverage * leverage;
        let omega2 = omega * omega;
        let atm = s0
            * (T::one()
                + omega * s0 * expiry * leverage * 0.25
                + omega2 * expiry * (leverage2 * 12. - (w0 + 4.) * cxx + (w0 - 4.) * cmu * 4.)
                    / 32.);
        let skew = omega * leverage * 0.5 + s0 * omega2 * expiry * (cmu * 4. - leverage2 * 3.) / 8.;
        let curv = omega2 * (cmu * 4. + cxx - leverage2 * 6.) / (s0 * 4.);
        (atm, skew, curv)
    }

    /// For a scalar loading g on `[0,1]` with primitive G starting at zero.
    /// The five entries are G(1) and the integrals of G(u), G(u)^2,
    /// G(u)G(1-u) and g(u)G(1-u), respectively.
    #[derive(Default)]
    pub struct KernelMoments<T: Real> {
        pub mass: T,
        pub area: T,
        pub square: T,
        pub cross: T,
        pub convolution: T,
    }

    impl<T: Real> KernelMoments<T> {
        pub fn expansion(
            self,
            sigma: T,
            t: T,
            omega: T,
            rho: T,
            k: T,
        ) -> BourgeyGatheralBergomiGuyonSmileReport<T> {
            let w0 = sigma * sigma * t;
            let q = omega * sigma * t;
            let leverage = rho * self.area;
            let pair = self.square + self.cross;
            let cmu = rho * rho * pair * 0.5;
            let (atm, skew, curvature) =
                smile_moments(sigma, w0, t, omega, leverage, self.square, cmu);

            // Bourgey, Delemotte and De Marco, expansion of beta / ATM skew.
            // Cancel the common rho * omega before dividing, also at zero.
            let ssr = self.mass / self.area;
            let correction = (self.convolution / self.mass + self.mass) * 0.25
                + (self.area - pair / self.area) * 0.5;
            BourgeyGatheralBergomiGuyonSmileReport {
                total_variance_w: atm * atm * t,
                spot_variance_functional_c_x_xi: leverage * q * w0,
                variance_autocorr_functional_c_xi_xi: self.square * q * q * w0,
                cross_derivative_functional_c_mu: cmu * q * q * w0,
                atm_implied_vol_second_order: atm,
                atm_skew_st: skew,
                atm_curvature_kt: curvature,
                strike_implied_vol: atm + skew * k + curvature * k * k * 0.5,
                first_order_ssr: ssr,
                second_order_ssr: ssr * (T::one() + rho * q * correction),
            }
        }
    }

    // g(u) = u^(a-1) exp(-xu) / Gamma(a). For large x absorb x^-a
    // into the caller's amplitude so both normalizing integrals stay O(1).
    pub(super) fn fractional_kernel<T: Real>(a: T, x: T) -> (KernelMoments<T>, T) {
        let aa = a * 2.;
        let (gamma, gamma2) = (gamma_real(a), gamma_real(aa));
        if x.val() <= 1. {
            // Integrate exp(-xu) term by term. For G² split at the diagonal
            // and use A_n = integral_0^1 v^(a-1) (1+v)^n dv.
            let mut moments = KernelMoments::<T>::default();
            let (mut coeff, mut inner, mut two_n) = (T::one(), T::zero(), 1.);
            let terms = T::derivative_order() + if x.val() == 0. { 0 } else { 24 };
            for n in 0..=terms {
                let n = n as f64;
                inner = (inner * n + two_n) / (a + n);
                let one = coeff / (a + n);
                let two = coeff / (aa + n);
                let triangle = two / (aa + (n + 1.));
                moments.mass += one;
                moments.area += one / (a + (n + 1.));
                moments.square += inner * triangle * 2.;
                moments.cross += triangle;
                moments.convolution += two;
                coeff = -x * coeff / (n + 1.);
                two_n *= 2.;
            }
            let normalized = KernelMoments {
                mass: moments.mass / gamma,
                area: moments.area / gamma,
                square: moments.square / (gamma * gamma),
                cross: moments.cross / gamma2,
                convolution: moments.convolution / gamma2,
            };
            return (normalized, T::one());
        }

        // Convolution doubles the gamma shape. Integration by parts gives
        // the two areas and reduces the square to a single gamma integral.
        use ql_math::incomplete_gamma_p;
        let mass = incomplete_gamma_p(a, x);
        let convolution = incomplete_gamma_p(aa, x);
        let log_x = x.ln();
        let boundary = |p: T| (p * log_x - x).exp();
        let edge = boundary(a) / gamma;
        let overlap = gamma2 / (gamma * gamma)
            * (-aa * std::f64::consts::LN_2).exp()
            * incomplete_gamma_p(aa, x * 2.);
        let moments = KernelMoments {
            mass,
            area: mass + (edge - a * mass) / x,
            square: mass * mass * (T::one() - a / x) + (edge * mass - overlap) * 2. / x,
            cross: convolution + (boundary(aa) / gamma2 - aa * convolution) / x,
            convolution,
        };
        (moments, (-a * log_x).exp())
    }
}

/// Flat forward variance with volatility-of-variance loading
/// `eta * u^(H-1/2) * exp(-lambda*u) / Gamma(H+1/2)` at lag u.
/// For `0 < H <= 1/2` and `lambda >= 0`. The untempered leading SSR
/// is H + 3/2. At zero leverage both ratios use their continuous limits.
/// A finite nonpositive ATM or strike quote is reported at 1e-6.
/// This guard signals a breakdown of the local smile expansion.
pub fn evaluate_bourgey_gatheral_bergomi_guyon_expansion<T: Real>(
    s: &BourgeyGatheralBergomiGuyonSmileSpec<T>,
) -> BourgeyGatheralBergomiGuyonSmileReport<T> {
    use bergomi_bg::{fractional_kernel, hurst, positive_or};
    let t = positive_or(s.maturity, 1e-8);
    let h = hurst(s.hurst_exponent, 0.01);
    let sigma = positive_or(s.initial_instantaneous_vol, 1e-6);
    let k = log_ratio(s.strike_price, positive_or(s.forward_price, 1e-12));
    let lambda = s.mean_reversion_lambda;
    let x = if lambda.val().is_finite() && lambda.val() < 0. {
        T::zero()
    } else {
        lambda * t
    };
    let (moments, scale) = fractional_kernel(h + 0.5, x);
    let omega = s.vol_of_vol_eta * t.pow(h - 0.5) * scale;
    let mut report = moments.expansion(sigma, t, omega, s.spot_vol_corr_rho, k);
    if report.atm_implied_vol_second_order.val().is_finite()
        && report.atm_implied_vol_second_order.val() <= 0.
    {
        report.atm_implied_vol_second_order = T::from_f64(1e-6);
        report.total_variance_w = t * 1e-12;
    }
    report.strike_implied_vol = positive_or(report.strike_implied_vol, 1e-6);
    report
}

#[derive(Clone, Debug, PartialEq)]
pub struct MingoneGlobalArbitrageFreeEssviSpec<T: Real = f64> {
    pub expiries: Vec<T>,
    pub raw_theta_increments: Vec<T>,
    pub raw_rho_params: Vec<T>,
    pub raw_psi_fractions: Vec<T>,
    pub test_log_moneyness_grid: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MingoneGlobalArbitrageFreeEssviReport<T: Real = f64> {
    pub calibrated_thetas: Vec<T>,
    pub calibrated_rhos: Vec<T>,
    pub calibrated_psis: Vec<T>,
    pub slice0_implied_vols: Vec<T>,
    pub slice1_implied_vols: Vec<T>,
    pub min_durrleman_butterfly_g: T,
    pub min_calendar_variance_spread: T,
    pub atm_skew_slice0: T,
    pub atm_total_var_error: T,
}

/// Compatibility entry point. Invalid inputs return empty vectors and NaN diagnostics.
pub fn evaluate_mingone_global_arbitrage_free_essvi<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> MingoneGlobalArbitrageFreeEssviReport<T> {
    try_evaluate_mingone_global_arbitrage_free_essvi(s).unwrap_or_else(|_| {
        let missing = T::from_f64(f64::NAN);
        MingoneGlobalArbitrageFreeEssviReport {
            calibrated_thetas: Vec::new(),
            calibrated_rhos: Vec::new(),
            calibrated_psis: Vec::new(),
            slice0_implied_vols: Vec::new(),
            slice1_implied_vols: Vec::new(),
            min_durrleman_butterfly_g: missing,
            min_calendar_variance_spread: missing,
            atm_skew_slice0: missing,
            atm_total_var_error: missing,
        }
    })
}

/// Map latent coordinates to target levels, then enforce the global bounds.
/// The reported Durrleman and calendar minima are evaluated on the supplied grid.
pub fn try_evaluate_mingone_global_arbitrage_free_essvi<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> Result<MingoneGlobalArbitrageFreeEssviReport<T>, GlobalEssviMotError> {
    ql_ad::TapeScope::rollback_on_err(|| evaluate_latent_slices(s))
}

fn evaluate_latent_slices<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> Result<MingoneGlobalArbitrageFreeEssviReport<T>, GlobalEssviMotError> {
    use GlobalEssviMotError::{InvalidInput, NonFinite};
    let n = s.expiries.len();
    let grid = &s.test_log_moneyness_grid;
    if n == 0
        || grid.is_empty()
        || s.raw_theta_increments.len() != n
        || s.raw_psi_fractions.len() != n
        || s.raw_rho_params.len() != n
    {
        return Err(InvalidInput(
            "expected one latent triple per expiry and a nonempty grid",
        ));
    }
    if !s
        .raw_theta_increments
        .iter()
        .chain(&s.raw_rho_params)
        .chain(&s.raw_psi_fractions)
        .chain(grid)
        .all(Real::all_lanes_finite)
    {
        return Err(NonFinite);
    }
    let mut spec = GlobalEssviSpec {
        expiries: s.expiries.clone(),
        theta: Vec::with_capacity(n),
        rho: Vec::with_capacity(n),
        psi: Vec::with_capacity(n),
        smooth_order: 16.,
    };
    let mut theta = T::zero();
    for i in 0..n {
        let u = s.raw_theta_increments[i];
        let inc = if u.val() > 0. {
            u + (-u).exp().ln_1p()
        } else {
            u.exp().ln_1p()
        };
        theta += inc + 1e-4;
        let rho = s.raw_rho_params[i].tanh() * 0.95;
        let d = T::one() + rho.abs();
        let cap = (T::from_f64(3.95) / d).min_val((theta / d * 3.95).sqrt());
        let floor = if i == 0 {
            T::zero()
        } else {
            spec.psi[i - 1] * (T::one() + spec.rho[i - 1].abs()) / (T::one() - rho.abs() * 0.2)
        };
        let v = s.raw_psi_fractions[i];
        let fraction = if v.val() >= 0. {
            T::one() / (T::one() + (-v).exp())
        } else {
            let e = v.exp();
            e / (T::one() + e)
        };
        spec.theta.push(theta);
        spec.rho.push(rho);
        spec.psi.push(
            (floor + fraction * (cap - floor).max_val(T::from_f64(1e-4)))
                .max_val(T::from_f64(f64::MIN_POSITIVE)),
        );
    }
    let slices = calibrate_global_essvi(&spec)?.slices;
    let first = &slices[0];
    let mut vols = [
        Vec::with_capacity(grid.len()),
        Vec::with_capacity(grid.len()),
    ];
    let mut gmin = T::from_f64(f64::MAX);
    let mut cmin = if n > 1 { gmin } else { T::one() };
    for &k in grid {
        let mut previous = T::zero();
        for (i, slice) in slices.iter().enumerate() {
            let w = evaluate_essvi_slice(slice, k);
            if !w.all_lanes_finite() || w.val() <= 0. {
                return Err(NonFinite);
            }
            if i < 2 {
                let v = (w / slice.expiry).sqrt();
                if !v.all_lanes_finite() {
                    return Err(NonFinite);
                }
                vols[i].push(v);
            }
            if i > 0 {
                cmin = cmin.min_val(w - previous);
            }
            previous = w;
            let phi = slice.psi / slice.theta;
            let u = phi * k + slice.rho;
            let d = T::one() - slice.rho * slice.rho;
            let q = (u * u + d).sqrt();
            let wp = slice.psi * 0.5 * (slice.rho + u / q);
            let wpp = slice.psi * phi * d / (q * q * q * 2.);
            let (_, g) = durrleman_terms(k, w, wp, wpp);
            if !g.all_lanes_finite() {
                return Err(NonFinite);
            }
            gmin = gmin.min_val(g);
        }
    }
    if n == 1 {
        vols[1] = vols[0].clone();
    }
    let [slice0_implied_vols, slice1_implied_vols] = vols;
    let skew = first.rho * first.psi * 0.5 / first.theta.sqrt() / first.expiry.sqrt();
    if !skew.all_lanes_finite() || !cmin.all_lanes_finite() {
        return Err(NonFinite);
    }
    Ok(MingoneGlobalArbitrageFreeEssviReport {
        calibrated_thetas: slices.iter().map(|s| s.theta).collect(),
        calibrated_rhos: spec.rho,
        calibrated_psis: slices.iter().map(|s| s.psi).collect(),
        slice0_implied_vols,
        slice1_implied_vols,
        min_durrleman_butterfly_g: gmin,
        min_calendar_variance_spread: cmin,
        atm_skew_slice0: skew,
        atm_total_var_error: (evaluate_essvi_slice(first, T::zero()) - first.theta).abs(),
    })
}

pub use volsurf::smile::{SabrSmile, SviSmile};
pub use volsurf::surface::{EssviSurface, SsviSurface};
pub use volsurf::{
    DupireLocalVol as DupireTotalVarianceFormula, SmileSection, Strike, Tenor, Vol, VolSurface,
};
pub type DupireLocalVol = DupireTotalVarianceFormula;
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BergomiForwardStartNapoleonVolSpec<T: Real = f64> {
    pub initial_forward_variance: T,
    pub vol_of_vol_omega: T,
    pub kappa_short_k1: T,
    pub kappa_long_k2: T,
    pub long_factor_weight_theta: T,
    pub factor_corr_rho12: T,
    pub spot_vol_corr_rho_s1: T,
    pub spot_vol_corr_rho_s2: T,
    pub forward_start_t1: T,
    pub forward_end_t2: T,
    pub forward_moneyness_k: T,
    pub napoleon_base_coupon: T,
    pub napoleon_global_floor: T,
    pub napoleon_subperiods_m: usize,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BergomiForwardStartNapoleonVolReport<T: Real = f64> {
    pub forward_variance_log_vol: T,
    pub forward_atm_implied_vol: T,
    pub forward_start_atm_skew: T,
    pub forward_start_smile_vol_at_k: T,
    pub forward_start_call_price_pct: T,
    pub constant_vol_napoleon_coupon: T,
    pub bergomi_stoch_vol_napoleon_coupon: T,
    pub napoleon_vol_of_vol_convexity_value: T,
}
pub fn evaluate_bergomi_forward_start_smile_and_napoleon_convexity<T: Real>(
    s: &BergomiForwardStartNapoleonVolSpec<T>,
) -> BergomiForwardStartNapoleonVolReport<T> {
    const Z_GH9: [f64; 9] = [
        -4.512745863399783,
        -3.20542900285647,
        -2.07684797867783,
        -1.0232556637891326,
        0.0,
        1.0232556637891326,
        2.07684797867783,
        3.20542900285647,
        4.512745863399783,
    ];
    const W_GH9: [f64; 9] = [
        2.2345844007746583e-05,
        0.002789141321231769,
        0.04991640676521787,
        0.24409750289493945,
        0.40634920634920635,
        0.24409750289493945,
        0.04991640676521787,
        0.002789141321231769,
        2.2345844007746583e-05,
    ];
    let t1 = s.forward_start_t1.max_val(T::from_f64(1e-8));
    let dt = (s.forward_end_t2 - t1).max_val(T::from_f64(1e-8));
    let k1 = s.kappa_short_k1;
    let k2 = s.kappa_long_k2;
    let a = dt * crate::normal_sabr::decay_ratio(k1 * dt);
    let b = dt * crate::normal_sabr::decay_ratio(k2 * dt);
    let theta = s.long_factor_weight_theta;
    let rho = s.factor_corr_rho12;
    let v1 = t1 * crate::normal_sabr::decay_ratio(k1 * t1 * 2.0);
    let v2 = t1 * crate::normal_sabr::decay_ratio(k2 * t1 * 2.0);
    let v12 = t1 * crate::normal_sabr::decay_ratio((k1 + k2) * t1);
    let ker_t1 =
        (a * a * v1 + theta * theta * b * b * v2 + T::from_f64(2.0) * theta * rho * a * b * v12)
            .max_val(T::from_f64(1e-12))
            .sqrt();
    let logvol = (s.vol_of_vol_omega.abs() * ker_t1 / dt).abs();
    let iv = (s.initial_forward_variance.abs()
        + s.vol_of_vol_omega
            * s.vol_of_vol_omega
            * (a * a + theta * theta * b * b + T::from_f64(2.0) * theta * rho * a * b)
            / dt)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let atm = iv;
    let skew = (s.spot_vol_corr_rho_s1 * a + s.spot_vol_corr_rho_s2 * theta * b)
        * s.vol_of_vol_omega
        / (dt.sqrt() * atm.max_val(T::from_f64(1e-8)));
    let smile = (atm + skew * (s.forward_moneyness_k - T::one())).max_val(T::from_f64(1e-8));
    let d1 = ((T::one() / s.forward_moneyness_k.max_val(T::from_f64(1e-8))).ln()
        + T::from_f64(0.5) * smile * smile * dt)
        / (smile * dt.sqrt());
    let call = (d1.norm_cdf() - s.forward_moneyness_k * (d1 - smile * dt.sqrt()).norm_cdf())
        .max_val(T::zero());
    let m = s.napoleon_subperiods_m.max(1);
    let dtau = dt / T::from_f64(m as f64);
    let c_m = (m as f64 / (m as f64 + 1.0)).sqrt();
    let nap_eval = |sig_sub: T| {
        let raw = s.napoleon_base_coupon
            - T::from_f64(c_m) * sig_sub * dtau.sqrt()
            - T::from_f64(0.5) * sig_sub * sig_sub * dtau;
        let diff = raw - s.napoleon_global_floor;
        s.napoleon_global_floor
            + T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-12)).sqrt())
    };
    let const_coupon = nap_eval(atm);
    let mut stoch = T::zero();
    for j in 0..9 {
        let sig_z = atm
            * (T::from_f64(0.5) * logvol * T::from_f64(Z_GH9[j])
                - T::from_f64(0.125) * logvol * logvol)
                .exp();
        stoch += T::from_f64(W_GH9[j]) * nap_eval(sig_z);
    }
    BergomiForwardStartNapoleonVolReport {
        forward_variance_log_vol: logvol,
        forward_atm_implied_vol: atm,
        forward_start_atm_skew: skew,
        forward_start_smile_vol_at_k: smile,
        forward_start_call_price_pct: call,
        constant_vol_napoleon_coupon: const_coupon,
        bergomi_stoch_vol_napoleon_coupon: stoch,
        napoleon_vol_of_vol_convexity_value: (stoch - const_coupon).max_val(T::zero()),
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GuyonMarkovianProjectionLsvSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub forward_start_t1: T,
    pub atm_vol: T,
    pub market_atm_skew: T,
    pub market_atm_curvature: T,
    pub sv_v0: T,
    pub sv_kappa: T,
    pub sv_eta: T,
    pub sv_rho: T,
    pub sv_mixing_weight_eta: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GuyonMarkovianProjectionLsvReport<T: Real = f64> {
    pub dupire_local_vol_at_strike: T,
    pub conditional_expected_sv_at_strike: T,
    pub calibrated_lsv_leverage_at_strike: T,
    pub lsv_reconstructed_implied_vol: T,
    pub calibration_implied_vol_error: T,
    pub lsv_skew_stickiness_ratio_ssr: T,
    pub lsv_forward_start_atm_skew: T,
}
pub fn evaluate_guyon_markovian_projection_lsv_smile<T: Real>(
    s: &GuyonMarkovianProjectionLsvSpec<T>,
) -> GuyonMarkovianProjectionLsvReport<T> {
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let x = (s.strike / s.forward).ln();
    let eta = s.sv_mixing_weight_eta.max_val(T::zero()).min_val(T::one());
    let k = s.sv_kappa;
    let i1 = t * crate::normal_sabr::decay_ratio(k * t);
    let i2 = t * t * crate::normal_sabr::decay_moment2(k * t);
    let isv2 = t * t * crate::normal_sabr::decay_moment2(k * t * 2.0);
    let m_c1 = s.sv_rho * s.sv_eta / s.atm_vol.max_val(T::from_f64(1e-8)) * i2 / (t * t);
    let m_c2 =
        T::from_f64(0.5) * s.sv_eta * s.sv_eta * (T::one() - s.sv_rho * s.sv_rho) * isv2 / (t * t);
    let d_c0 = s.atm_vol * s.atm_vol;
    let d_c1 = T::from_f64(4.0) * s.atm_vol * s.market_atm_skew;
    let d_c2 = T::from_f64(3.0) * s.atm_vol * s.market_atm_curvature
        + T::from_f64(6.0) * s.market_atm_skew * s.market_atm_skew;
    let m = (T::one() + eta * (m_c1 * x + m_c2 * x * x)).max_val(T::from_f64(1e-6));
    let dup2 = (d_c0 + d_c1 * x + d_c2 * x * x).max_val(T::from_f64(1e-8));
    let dup = dup2.sqrt();
    let cond = s.sv_v0 * m;
    let lev = dup / cond.sqrt();
    let gl = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525532409916329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525532409916329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    let gw = [
        0.10122853629037626,
        0.22238103445337448,
        0.31370664587788727,
        0.362683783378362,
        0.362683783378362,
        0.31370664587788727,
        0.22238103445337448,
        0.10122853629037626,
    ];
    let mut integ = T::zero();
    for j in 0..8 {
        let u = T::from_f64(0.5) * (T::one() + T::from_f64(gl[j]));
        let y = u * x;
        let d = (d_c0 + d_c1 * y + d_c2 * y * y)
            .max_val(T::from_f64(1e-8))
            .sqrt();
        let my = (T::one() + eta * (m_c1 * y + m_c2 * y * y)).max_val(T::from_f64(1e-6));
        let cond_y = (s.sv_v0 * my).max_val(T::from_f64(1e-12));
        let sqrt_cond_y = cond_y.sqrt();
        let lev_y = d / sqrt_cond_y;
        let eff_vol_y = (lev_y * sqrt_cond_y).max_val(T::from_f64(1e-12));
        integ += T::from_f64(0.5 * gw[j]) / eff_vol_y;
    }
    let rec = T::one() / integ.max_val(T::from_f64(1e-12));
    let mkt = s.atm_vol + s.market_atm_skew * x + T::from_f64(0.5) * s.market_atm_curvature * x * x;
    let rem = t - s.forward_start_t1;
    let i2r = crate::normal_sabr::decay_moment2(k * rem);
    let i2t = i2 / (t * t);
    let ssr = (T::one() - eta) * T::from_f64(2.0)
        + eta * (T::from_f64(0.5) * t * i1 / i2.max_val(T::from_f64(1e-12)));
    GuyonMarkovianProjectionLsvReport {
        dupire_local_vol_at_strike: dup,
        conditional_expected_sv_at_strike: cond,
        calibrated_lsv_leverage_at_strike: lev,
        lsv_reconstructed_implied_vol: rec,
        calibration_implied_vol_error: (rec - mkt).abs(),
        lsv_skew_stickiness_ratio_ssr: ssr,
        lsv_forward_start_atm_skew: s.market_atm_skew
            * ((T::one() - eta) * (rem / t).max_val(T::zero()).sqrt()
                + eta * i2r / i2t.max_val(T::from_f64(1e-12))),
    }
}
mod svi;
use svi::svi_durrleman_g_and_grad;
pub use svi::*;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdSabrSmile<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
}
impl<T: Real> AdSabrSmile<T> {
    pub fn try_new(
        forward: T,
        expiry: T,
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
    ) -> Result<Self, VolError> {
        if !forward.all_lanes_finite()
            || !expiry.all_lanes_finite()
            || !alpha.all_lanes_finite()
            || !beta.all_lanes_finite()
            || !rho.all_lanes_finite()
            || !nu.all_lanes_finite()
            || forward.val() <= 0.0
            || expiry.val() <= 0.0
            || alpha.val() <= 0.0
            || !(0.0..=1.0).contains(&beta.val())
            || nu.val() < 0.0
            || rho.val().abs() >= 1.0
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self {
            forward,
            expiry,
            alpha,
            beta,
            rho,
            nu,
        })
    }
    pub fn new(forward: T, expiry: T, alpha: T, beta: T, rho: T, nu: T) -> Self {
        Self::try_new(forward, expiry, alpha, beta, rho, nu).expect("valid SABR parameters")
    }
    pub fn from_sabr(s: &SabrSmile) -> Self {
        Self::new(
            T::from_f64(s.forward()),
            T::from_f64(s.expiry()),
            T::from_f64(s.alpha()),
            T::from_f64(s.beta()),
            T::from_f64(s.rho()),
            T::from_f64(s.nu()),
        )
    }
    pub fn vol(&self, strike: T) -> T {
        self.vol_with_difference(strike, self.forward - strike)
    }

    /// Hagan lognormal volatility with a forward-minus-strike gap
    /// evaluated before applying a common displacement to both levels.
    pub fn vol_with_difference(&self, strike: T, gap: T) -> T {
        self.hagan::<false>(strike, gap).0
    }

    // HKLW (2.17), parameterized by the dimensionless local volatility
    // a = alpha/(FK)^((1−beta)/2). Use the same price and z/χ in calibration.
    fn hagan<const RISK: bool>(&self, k: T, gap: T) -> (T, [T; 4]) {
        let Self {
            forward: f,
            expiry: t,
            alpha,
            beta,
            rho,
            nu,
        } = *self;
        let one = T::one();
        let b = one - beta;
        let log = crate::sabr::sabr_log(f, k, gap);
        let mid = crate::sabr::sabr_mid(f, k, b);
        let a = alpha / mid;
        let w = b * log;
        let w2 = w * w;
        let denom = one + w2 / 24. + w2 * w2 / 1920.;
        let q = nu * log;
        let log_scale = q.val().abs() > 1e17 * a.val();
        let (leading, da, slope, drho) = if log_scale {
            // χ = sign(q) log(2|q| / (a(1−sign(q)ρ))) to machine precision.
            // Work in logs before q/a or its derivatives overflow.
            let sign = q.val().signum();
            let (chi, den) = crate::sabr::wing_chi(a, q, rho);
            let v = q / chi;
            if RISK {
                (
                    v,
                    (v / chi) * sign,
                    (one - T::from_f64(sign) / chi) / chi,
                    -(v / chi) / den,
                )
            } else {
                (v, T::zero(), T::zero(), T::zero())
            }
        } else {
            let z = q / a;
            let offset = crate::sabr::chi_offset(z, rho, || {
                crate::sabr::sabr_z_wide(
                    f.val(),
                    k.val(),
                    gap.val(),
                    alpha.val(),
                    beta.val(),
                    nu.val(),
                )
            });
            let (ratio, slope) = crate::sabr::z_over_chi::<_, RISK>(z, rho, offset);
            let leading = a * ratio;
            if RISK {
                // For L=a z/χ(z), z=q/a, L_a=R²/D, L_q=R', R=z/χ.
                let d = crate::sabr::chi_denominator(z, rho, offset);
                let da = ratio * (ratio / d);
                let cross = (one - rho) * (one + rho);
                let h = offset.map_or_else(|| (-rho).mul_add(z, one), |dz| cross - rho * dz);
                let drho = if h.val() >= 0. {
                    -da * (q / (d + h))
                } else {
                    -leading * (ratio / z) * (one - h / d) / cross
                };
                (leading, da, slope, drho)
            } else {
                (leading, T::zero(), T::zero(), T::zero())
            }
        };
        let ba = b * a;
        let rho_term = T::from_f64(2.) - rho * rho * 3.;
        let corr =
            one + t * (ba * ba / 24. + rho * beta * nu * a * 0.25 + rho_term * nu * nu / 24.);
        let vol = leading * corr / denom;
        if !RISK {
            return (vol, [T::zero(); 4]);
        }

        let c_a = ba * b / 12. + rho * beta * nu * 0.25;
        let c_b = -ba * a / 12. + rho * nu * a * 0.25;
        let c_r = nu * (beta * a - rho * nu) * 0.25;
        let c_n = rho * beta * a * 0.25 + rho_term * nu / 12.;
        let d_b = -w * log * (T::from_f64(1. / 12.) + w2 / 480.);
        // Differentiate in log(a) only in the far wing. At the money,
        // dividing a nearly linear function by alpha loses its curvature.
        let (scale, divisor) = if log_scale {
            ((da * corr + leading * t * (a * c_a)) / denom, alpha)
        } else {
            ((da * corr + leading * t * c_a) / denom, mid)
        };
        let log_slope = if log_scale { scale } else { scale * a };
        let log_mid = (f.ln() + k.ln()) * 0.5;
        (
            vol,
            [
                ql_math::scaled_math::mul_ratio(scale, one, divisor),
                log_slope * log_mid + (leading * t * c_b - vol * d_b) / denom,
                (drho * corr + leading * t * c_r) / denom,
                (slope * log * corr + leading * t * c_n) / denom,
            ],
        )
    }
    pub fn eval(&self, strike: T) -> T {
        self.vol(strike)
    }
    pub fn variance(&self, strike: T) -> T {
        let v = self.vol(strike);
        v * v * self.expiry
    }
}
fn sabr_vol_and_sensitivities<T: Real>(smile: &AdSabrSmile<T>, strike: T) -> (T, [T; 4]) {
    smile.hagan::<true>(strike, smile.forward - strike)
}
pub fn sabr_quote_sensitivities<T: Real>(smile: &AdSabrSmile<T>, strike: T) -> [T; 4] {
    sabr_vol_and_sensitivities(smile, strike).1
}

// Gatheral and Jacquier (2.1). The first term is also used in calibration.
pub(super) fn durrleman_terms<T: Real>(k: T, w: T, wp: T, wpp: T) -> (T, T) {
    if !T::has_nested_derivatives() && needs_scaled_durrleman(k.val(), w.val(), wp.val()) {
        return scaled_durrleman_terms(k, w, wp, wpp);
    }
    let relative = wp / w;
    let u = T::one() - k * relative * 0.5;
    let g = u * u - wp * (relative + wp * 0.25) * 0.25 + wpp * 0.5;
    (u, g)
}

fn needs_scaled_durrleman(k: f64, w: f64, wp: f64) -> bool {
    w > 0.
        && w.is_finite()
        && (!(1e-40..=1e40).contains(&w)
            || (k != 0. && wp.abs() < 1e-40)
            || (k != 0. && k.abs() < 1e-30))
}

// Scale the partials before applying the seeds. In either wing w'/w
// or its derivatives can underflow even if the final density is ordinary.
#[cold]
fn scaled_durrleman_terms<T: Real>(k: T, w: T, wp: T, wpp: T) -> (T, T) {
    use ql_ad::ScaledJetCoeff as W;
    let args = [k, w, wp, wpp];
    let [(u, du), (g, dg)] = durrleman_jets(args.map(|x| W::from_f64(x.val())));
    (
        T::lift_jet2(&args, u.to_f64(), &du),
        T::lift_jet2(&args, g.to_f64(), &dg),
    )
}

pub(crate) fn durrleman_jets(
    [x, v, p, q]: [ql_ad::ScaledJetCoeff; 4],
) -> [(ql_ad::ScaledJetCoeff, ql_ad::Jet2Term<4>); 2] {
    use ql_ad::{Jet2Term, ScaledJetCoeff as W};
    let c = W::from_f64;
    let z = W::ZERO;
    let r = p / v;
    let u = c(1.) - x * r * 0.5;
    let first = [r * (-0.5), x * r * 0.5 / v, x * (-0.5) / v, z];
    let mut second = [[z; 4]; 4];
    second[0][1] = r * 0.5 / v;
    second[0][2] = c(-0.5) / v;
    second[1][1] = -x * r / v / v;
    second[1][2] = x * 0.5 / v / v;
    for i in 0..3 {
        for j in i + 1..3 {
            second[j][i] = second[i][j];
        }
    }
    let g = u * u - p * (r + p * 0.25) * 0.25 + q * 0.5;
    let mut grad = first.map(|d| d * u * 2.);
    grad[1] = grad[1] + r * r * 0.25;
    grad[2] = grad[2] - r * 0.5 - p * 0.125;
    grad[3] = c(0.5);
    let mut hess = std::array::from_fn(|i| {
        std::array::from_fn(|j| (first[i] * first[j] + u * second[i][j]) * 2.)
    });
    hess[1][1] = hess[1][1] - r * r * 0.5 / v;
    hess[1][2] = hess[1][2] + r * 0.5 / v;
    hess[2][1] = hess[1][2];
    hess[2][2] = hess[2][2] - c(0.5) / v - c(0.125);
    [
        (
            u,
            Jet2Term {
                grad: first,
                hess: second,
            },
        ),
        (g, Jet2Term { grad, hess }),
    ]
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SmileStrikeQuote {
    pub strike: f64,
    pub market_vol: f64,
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSabrSmile {
    pub smile: AdSabrSmile<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub rmse: f64,
    /// Jacobians of the quote residuals at exact square interior fits,
    /// or of the weighted stationarity equations for least-squares fits.
    pub sensitivity: IftSystemSensitivity,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSviSmile {
    pub smile: AdSviSmile<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub rmse: f64,
    pub min_durrleman_g: f64,
    /// Jacobians of the quote residuals at exact square interior fits,
    /// or of the penalized stationarity equations for least-squares fits.
    pub sensitivity: IftSystemSensitivity,
}

fn valid_smile_quotes(quotes: &[SmileStrikeQuote], min_len: usize) -> bool {
    quotes.len() >= min_len
        && quotes.iter().all(|q| {
            q.strike.is_finite()
                && q.strike > 0.0
                && q.market_vol.is_finite()
                && q.market_vol > 0.0
                && q.weight.is_finite()
                && q.weight >= 0.0
        })
}

fn require_distinct_strikes(quotes: &[SmileStrikeQuote], count: usize) -> Result<(), MathError> {
    let mut strikes = Vec::with_capacity(count);
    for q in quotes {
        if q.weight > 0. && !strikes.contains(&q.strike) {
            strikes.push(q.strike);
            if strikes.len() == count {
                return Ok(());
            }
        }
    }
    Err(MathError::Singular)
}

// Keep the optimizer stopping test in relative weight units.
fn relative_weights(quotes: &[SmileStrikeQuote]) -> (Cow<'_, [SmileStrikeQuote]>, f64) {
    let scale = quotes.iter().map(|q| q.weight).fold(0., f64::max);
    let mut normalized = Cow::Borrowed(quotes);
    if scale != 1. {
        for q in normalized.to_mut() {
            q.weight /= scale;
        }
    }
    (normalized, scale)
}

fn fit_smile(
    x0: DVector<f64>,
    residual: impl Fn(&DVector<f64>) -> (DVector<f64>, DMatrix<f64>),
) -> Result<DVector<f64>, MathError> {
    let mut sol = levenberg_marquardt(x0, &residual, 1e-13, 200)?;
    for _ in 0..4 {
        let (r, j) = residual(&sol);
        let cost = r.norm_squared();
        if cost <= 1e-30 {
            break;
        }
        let Ok(step) = j.svd(true, true).solve(&(-&r), 1e-14) else {
            break;
        };
        let cand = &sol + &step;
        if !cand.iter().all(|v| v.is_finite()) {
            break;
        }
        if residual(&cand).0.norm_squared() < cost {
            sol = cand;
        } else {
            break;
        }
    }
    Ok(sol)
}

// A negative direction rules out an interior minimum. Flat directions can
// still give a usable primal fit, but cannot identify its quote sensitivity.
pub(crate) fn check_loss_curvature(
    h: &DMatrix<f64>,
    params_per_expiry: usize,
) -> Result<bool, MathError> {
    if !h.iter().all(|x| x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let mut identified = true;
    for i in (0..h.nrows()).step_by(params_per_expiry) {
        let block = h.view((i, i), (params_per_expiry, params_per_expiry));
        let ev = block.symmetric_eigenvalues();
        let tolerance = 64. * f64::EPSILON * ev.amax();
        if !ev.iter().all(|v| v.is_finite()) || ev.min() < -tolerance {
            return Err(MathError::Singular);
        }
        identified &= ev.min() > tolerance;
    }
    Ok(identified)
}

pub(crate) fn smile_sensitivity(
    h: DMatrix<f64>,
    jq: DMatrix<f64>,
    params_per_expiry: usize,
) -> Result<IftSystemSensitivity, MathError> {
    if !jq.iter().all(|x| x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !check_loss_curvature(&h, params_per_expiry)? {
        return Err(MathError::Singular);
    }
    Ok(IftSystemSensitivity::new(h, jq))
}

fn fill_weighted_quote_residuals<const N: usize>(
    r: &mut DVector<f64>,
    j: &mut DMatrix<f64>,
    quotes: &[SmileStrikeQuote],
    mut eval_vol: impl FnMut(Dual<N>) -> Dual<N>,
) {
    for (i, q) in quotes.iter().enumerate().filter(|(_, q)| q.weight > 0.) {
        let d = q.weight.sqrt();
        let y = eval_vol(Dual::from_value(q.strike));
        r[i] = d * (y.val - q.market_vol);
        for a in 0..N {
            j[(i, a)] = d * y.d[a];
        }
    }
}

fn accumulate_weighted_quote_ift<const N: usize>(
    h: &mut DMatrix<f64>,
    jq: &mut DMatrix<f64>,
    param_offset: usize,
    quote_offset: usize,
    quotes: &[SmileStrikeQuote],
    mut eval_vol: impl FnMut(Dual2<N>) -> Dual2<N>,
) -> f64 {
    let mut rss = 0.0;
    for (i, q) in quotes.iter().enumerate().filter(|(_, q)| q.weight > 0.) {
        let d = q.weight.sqrt();
        let y = eval_vol(Dual2::from_value(q.strike));
        let rv = d * (y.val - q.market_vol);
        rss += rv * rv;
        for a in 0..N {
            jq[(param_offset + a, quote_offset + i)] = -d * d * y.d1[a];
            for b in 0..N {
                h[(param_offset + a, param_offset + b)] +=
                    d * d * y.d1[a] * y.d1[b] + d * rv * y.d2[a][b];
            }
        }
    }
    rss
}

fn accumulate_penalty_hessian<const N: usize>(h: &mut DMatrix<f64>, p: Dual2<N>) {
    for a in 0..N {
        for b in 0..N {
            h[(a, b)] += p.d1[a] * p.d1[b] + p.val * p.d2[a][b];
        }
    }
}

fn perturb_calibrated_params<const N: usize, T: Real>(
    sensitivity: &IftSystemSensitivity,
    base: [f64; N],
    calibrated_quotes: &[SmileStrikeQuote],
    quotes: &[T],
    interpolates: bool,
    vol: impl Fn([T; N], T) -> T,
) -> [T; N] {
    assert_eq!(
        quotes.len(),
        calibrated_quotes.len(),
        "quote vector length ({}) must match calibrated quotes ({})",
        quotes.len(),
        calibrated_quotes.len()
    );
    let j = sensitivity.jacobian_dtheta_dq();
    let mut p = base.map(T::from_f64);
    for a in 0..N {
        for q in 0..calibrated_quotes.len() {
            p[a] += T::from_f64(j[(a, q)]) * (quotes[q] - calibrated_quotes[q].market_vol);
        }
    }
    // A square fit has dθ/dq = J⁻¹. Leave the final correction to
    // interpolated_vol so a pillar still reproduces its exact quote.
    if interpolates {
        for _ in 2..T::derivative_order() {
            let r = std::array::from_fn(|i| {
                let v = vol(p, T::from_f64(calibrated_quotes[i].strike)) - quotes[i];
                v - v.val()
            });
            correct_parameters(&mut p, &j, r);
        }
    }
    p
}

fn correct_parameters<const N: usize, T: Real>(
    params: &mut [T; N],
    inverse: &DMatrix<f64>,
    residual: [T; N],
) {
    for (a, pa) in params.iter_mut().enumerate() {
        let mut delta = T::zero();
        for (b, &r) in residual.iter().enumerate() {
            delta += T::from_f64(inverse[(a, b)]) * r;
        }
        *pa -= delta;
    }
}

// A square, exactly repricing smile solves sigma_i(theta)-q_i = 0.
// Use these equations directly instead of squaring their condition number.
fn exact_quotes(size: usize, quotes: &[SmileStrikeQuote], rmse: f64) -> bool {
    quotes.len() == size
        && quotes.iter().all(|q| {
            let scale = q.market_vol * q.weight.sqrt();
            q.weight > 0.
                && scale.is_normal()
                && rmse * (size as f64).sqrt() <= 64. * f64::EPSILON * scale
        })
}

fn exact_svi_quotes(
    smile: &AdSviSmile<f64>,
    quotes: &[SmileStrikeQuote],
    rmse: f64,
    min_g: f64,
) -> bool {
    exact_quotes(5, quotes, rmse)
        && min_g > 0.
        && smile.b * (1. + smile.rho.abs()) < 2.
        && smile.a + smile.b * smile.sigma * (1. - smile.rho * smile.rho).sqrt() > 0.
}

fn fitted_smile_system(
    h: DMatrix<f64>,
    jq: DMatrix<f64>,
    scaled: &[SmileStrikeQuote],
    interpolates: bool,
) -> Result<IftSystemSensitivity, MathError> {
    let n = h.nrows();
    if !interpolates {
        return smile_sensitivity(h, jq, n);
    }
    // Require the original identifiability check even for an exact fit.
    if !check_loss_curvature(&h, n)? {
        return Err(MathError::Singular);
    }
    let mut jac = jq.transpose();
    for (mut row, q) in jac.row_iter_mut().zip(scaled) {
        let weight = q.weight.sqrt();
        row.unscale_mut(-weight * weight);
    }
    if !jac.iter().all(|v| v.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let system = IftSystemSensitivity::new(jac, -DMatrix::<f64>::identity(n, n));
    if !system.lu.is_invertible() {
        return Err(MathError::Singular);
    }
    Ok(system)
}

// Project the highest-order residuals directly onto the requested volatility.
fn interpolated_vol<T: Real>(
    strike: T,
    base: &[SmileStrikeQuote],
    quotes: &[T],
    eval: impl Fn(T) -> T,
    primal: impl Fn(f64) -> f64,
    vega: impl Fn(f64) -> Vec<f64>,
) -> T {
    if let Some(i) = base.iter().position(|q| q.strike == strike.val()) {
        // This equation identifies the entire pure quote jet. For an
        // active strike also retain its slope, curvature and mixed terms.
        let mut v = quotes[i] + (primal(strike.val()) - base[i].market_vol);
        if strike.has_nonzero_derivative_lanes() {
            v += eval(strike) - eval(T::from_f64(strike.val()));
        }
        return v;
    }
    let mut v = eval(strike);
    if T::needs_second_order() {
        for ((q, &x), weight) in base.iter().zip(quotes).zip(vega(strike.val())) {
            let residual = (eval(T::from_f64(q.strike)) - primal(q.strike)) - (x - q.market_vol);
            v -= residual * weight;
        }
    }
    v
}

fn lift_stationarity<const N: usize, T: Real>(
    sensitivity: &IftSystemSensitivity,
    params: &mut [T; N],
    base_gradient: [f64; N],
    gradient: impl Fn([T; N]) -> [T; N],
) {
    let eye = DMatrix::<f64>::identity(N, N);
    let h_inv = sensitivity.lu.solve(&eye).unwrap_or_else(|| {
        sensitivity
            .j_theta
            .clone()
            .svd(true, true)
            .solve(&eye, 1e-12)
            .expect("SVD IFT Hessian solve failed")
    });
    // The initial perturbation already has the first-order response.
    for _ in 1..T::derivative_order() {
        let g = gradient(*params);
        let r = std::array::from_fn(|a| g[a] - base_gradient[a]);
        correct_parameters(params, &h_inv, r);
    }
}

fn sabr_stationarity_grad<T: Real>(
    forward: f64,
    expiry: f64,
    beta: f64,
    params: [T; 3],
    calibrated_quotes: &[SmileStrikeQuote],
    quotes: &[T],
) -> [T; 3] {
    let smile = AdSabrSmile::new(
        T::from_f64(forward),
        T::from_f64(expiry),
        params[0],
        T::from_f64(beta),
        params[1],
        params[2],
    );
    let mut grad = [T::zero(); 3];
    for (q_spec, &q_val) in calibrated_quotes.iter().zip(quotes.iter()) {
        let w = q_spec.weight.max(0.0);
        if w == 0.0 {
            continue;
        }
        let (v, dv) = sabr_vol_and_sensitivities(&smile, T::from_f64(q_spec.strike));
        let resid = (v - q_val) * w;
        grad[0] += resid * dv[0];
        grad[1] += resid * dv[2];
        grad[2] += resid * dv[3];
    }
    grad
}

fn svi_stationarity_grad<T: Real>(
    forward: f64,
    expiry: f64,
    params: [T; 5],
    calibrated_quotes: &[SmileStrikeQuote],
    penalty_weight: f64,
    quotes: &[T],
) -> [T; 5] {
    let smile = AdSviSmile::new(
        T::from_f64(forward),
        T::from_f64(expiry),
        params[0],
        params[1],
        params[2],
        params[3],
        params[4],
    );
    let mut grad = [T::zero(); 5];
    for (q_spec, &q_val) in calibrated_quotes.iter().zip(quotes.iter()) {
        let w = q_spec.weight.max(0.0);
        if w == 0.0 {
            continue;
        }
        let k_strike = T::from_f64(q_spec.strike);
        let vol = smile.vol(k_strike);
        let dw = svi_quote_sensitivities(&smile, k_strike);
        let scale = (vol - q_val) * w / (vol * (2.0 * expiry));
        for a in 0..5 {
            grad[a] += scale * dw[a];
        }
    }
    for i in 0..21 {
        let grid_strike = forward * (-1.0 + 2.0 * i as f64 / 20.0).exp();
        let (g, dg) = svi_durrleman_g_and_grad(&smile, T::from_f64(grid_strike));
        if g.val() < 0.0 {
            for a in 0..5 {
                grad[a] += g * dg[a] * penalty_weight;
            }
        }
    }
    let s = (T::one() - smile.rho * smile.rho).sqrt();
    let floor = smile.a + smile.b * smile.sigma * s;
    if floor.val() < 0.0 {
        let df = [
            T::one(),
            smile.sigma * s,
            -smile.b * smile.sigma * smile.rho / s,
            T::zero(),
            smile.b * s,
        ];
        for a in 0..5 {
            grad[a] += floor * df[a] * penalty_weight;
        }
    }
    let wing = smile.b * (T::one() + smile.rho.abs()) - 2.0;
    if wing.val() > 0.0 {
        let rho_sgn = if smile.rho.val() >= 0.0 {
            T::one()
        } else {
            -T::one()
        };
        let dw = [
            T::zero(),
            T::one() + smile.rho.abs(),
            smile.b * rho_sgn,
            T::zero(),
            T::zero(),
        ];
        for a in 0..5 {
            grad[a] += wing * dw[a] * penalty_weight;
        }
    }
    grad
}

impl CalibratedSabrSmile {
    pub fn calibrate(
        forward: f64,
        expiry: f64,
        beta: f64,
        initial: (f64, f64, f64),
        quotes: &[SmileStrikeQuote],
    ) -> Result<Self, MathError> {
        if !forward.is_finite()
            || forward <= 0.0
            || !expiry.is_finite()
            || expiry <= 0.0
            || !(0.0..=1.0).contains(&beta)
            || !initial.0.is_finite()
            || !initial.1.is_finite()
            || !initial.2.is_finite()
            || !valid_smile_quotes(quotes, 3)
        {
            return Err(MathError::NotBracketed);
        }
        require_distinct_strikes(quotes, 3)?;
        let (scaled, scale) = relative_weights(quotes);
        let x0 = DVector::from_vec(vec![initial.0, initial.1, initial.2]);
        let residual = |x: &DVector<f64>| {
            let mut r = DVector::zeros(quotes.len());
            let mut j = DMatrix::zeros(quotes.len(), 3);
            let alpha = if x[0].is_finite() {
                x[0].max(1e-8)
            } else {
                1e-8
            };
            let rho = if x[1].is_finite() {
                x[1].clamp(-0.999, 0.999)
            } else {
                0.0
            };
            let nu = if x[2].is_finite() {
                x[2].max(1e-8)
            } else {
                1e-8
            };
            let ad = AdSabrSmile::new(
                Dual::<3>::from_value(forward),
                Dual::<3>::from_value(expiry),
                Dual::<3>::variable(alpha, 0),
                Dual::<3>::from_value(beta),
                Dual::<3>::variable(rho, 1),
                Dual::<3>::variable(nu, 2),
            );
            fill_weighted_quote_residuals(&mut r, &mut j, &scaled, |k| ad.vol(k));
            (r, j)
        };
        let sol = fit_smile(x0, residual)?;
        if sol[0] <= 1e-8 || sol[1].abs() >= 0.999 || sol[2] <= 1e-8 {
            return Err(MathError::Singular);
        }
        let smile = AdSabrSmile::try_new(forward, expiry, sol[0], beta, sol[1], sol[2])
            .map_err(|_| MathError::Singular)?;
        let mut h = DMatrix::zeros(3, 3);
        let mut jq = DMatrix::zeros(3, quotes.len());
        let p = AdSabrSmile::new(
            Dual2::from_value(forward),
            Dual2::from_value(expiry),
            Dual2::<3>::variable(smile.alpha, 0),
            Dual2::from_value(beta),
            Dual2::<3>::variable(smile.rho, 1),
            Dual2::<3>::variable(smile.nu, 2),
        );
        let rss = accumulate_weighted_quote_ift(&mut h, &mut jq, 0, 0, &scaled, |k| p.vol(k));
        let rmse = (rss / quotes.len() as f64).sqrt() * scale.sqrt();
        if !rmse.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        Ok(Self {
            smile,
            quotes: quotes.to_vec(),
            rmse,
            sensitivity: fitted_smile_system(h, jq, &scaled, exact_quotes(3, quotes, rmse))?,
        })
    }
    pub fn vol_and_quote_vega(&self, strike: f64) -> (f64, Vec<f64>) {
        let d = sabr_quote_sensitivities(&self.smile, strike);
        let g = [d[0], d[2], d[3]];
        (self.smile.vol(strike), self.sensitivity.vjp(&g))
    }
    /// Seed the fitted quotes in calibration order to differentiate the
    /// volatility at a possibly moving strike. A length mismatch panics.
    pub fn implied_vol_ad<T: Real>(&self, strike: T, quotes: &[T]) -> T {
        let base = [self.smile.alpha, self.smile.rho, self.smile.nu];
        let model = |p: [T; 3]| {
            AdSabrSmile::new(
                T::from_f64(self.smile.forward),
                T::from_f64(self.smile.expiry),
                p[0],
                T::from_f64(self.smile.beta),
                p[1],
                p[2],
            )
        };
        let exact = exact_quotes(3, &self.quotes, self.rmse);
        let mut p = perturb_calibrated_params(
            &self.sensitivity,
            base,
            &self.quotes,
            quotes,
            exact,
            |p, k| model(p).vol(k),
        );
        if exact {
            let direct = model(p);
            return interpolated_vol(
                strike,
                &self.quotes,
                quotes,
                |k| direct.vol(k),
                |k| self.smile.vol(k),
                |k| self.vol_and_quote_vega(k).1,
            );
        }
        if T::needs_second_order() {
            let (scaled, _) = relative_weights(&self.quotes);
            let q0: Vec<f64> = self.quotes.iter().map(|q| q.market_vol).collect();
            let g0 = sabr_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                self.smile.beta,
                base,
                &scaled,
                &q0,
            );
            lift_stationarity(&self.sensitivity, &mut p, g0, |p| {
                sabr_stationarity_grad(
                    self.smile.forward,
                    self.smile.expiry,
                    self.smile.beta,
                    p,
                    &scaled,
                    quotes,
                )
            });
        }
        model(p).vol(strike)
    }
    pub fn value_and_quote_vega<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&AdSabrSmile<Dual<3>>) -> Dual<3>,
    {
        let p = AdSabrSmile::new(
            Dual::from_value(self.smile.forward),
            Dual::from_value(self.smile.expiry),
            Dual::variable(self.smile.alpha, 0),
            Dual::from_value(self.smile.beta),
            Dual::variable(self.smile.rho, 1),
            Dual::variable(self.smile.nu, 2),
        );
        let out = pricer(&p);
        (out.val, self.sensitivity.vjp(&out.d))
    }
}

impl CalibratedSviSmile {
    pub fn calibrate(
        forward: f64,
        expiry: f64,
        initial: (f64, f64, f64, f64, f64),
        quotes: &[SmileStrikeQuote],
    ) -> Result<Self, MathError> {
        if !forward.is_finite()
            || forward <= 0.0
            || !expiry.is_finite()
            || expiry <= 0.0
            || !initial.0.is_finite()
            || !initial.1.is_finite()
            || !initial.2.is_finite()
            || !initial.3.is_finite()
            || !initial.4.is_finite()
            || !valid_smile_quotes(quotes, 1)
        {
            return Err(MathError::NotBracketed);
        }
        require_distinct_strikes(quotes, 5)?;
        let (scaled, scale) = relative_weights(quotes);
        // Keep all penalty-to-quote ratios unchanged when scaling the objective.
        let penalty = 10. / scale.sqrt();
        let grid_strikes: [f64; 21] =
            std::array::from_fn(|i| forward * (-1.0 + 2.0 * i as f64 / 20.0).exp());
        let x0 = DVector::from_vec(vec![initial.0, initial.1, initial.2, initial.3, initial.4]);
        let residual = |x: &DVector<f64>| {
            let rows = quotes.len() + 23;
            let mut r = DVector::zeros(rows);
            let mut j = DMatrix::zeros(rows, 5);
            let a = if x[0].is_finite() { x[0] } else { 0.0 };
            let b = if x[1].is_finite() {
                x[1].max(1e-8)
            } else {
                1e-8
            };
            let rho = if x[2].is_finite() {
                x[2].clamp(-0.999, 0.999)
            } else {
                0.0
            };
            let m = if x[3].is_finite() { x[3] } else { 0.0 };
            let sigma = if x[4].is_finite() && x[4].abs() > 1e-8 {
                Dual::variable(x[4], 4).abs()
            } else {
                Dual::variable(1e-8, 4)
            };
            // Trial steps may violate the variance floor penalized below.
            let ad = AdSviSmile {
                forward: Dual::<5>::from_value(forward),
                expiry: Dual::from_value(expiry),
                a: Dual::variable(a, 0),
                b: Dual::variable(b, 1),
                rho: Dual::variable(rho, 2),
                m: Dual::variable(m, 3),
                sigma,
            };
            fill_weighted_quote_residuals(&mut r, &mut j, &scaled, |k| ad.vol(k));
            for (ngrid, &grid_strike) in grid_strikes.iter().enumerate() {
                let strike = Dual::<5>::from_value(grid_strike);
                let g = svi_durrleman_g(&ad, strike).min_val(Dual::<5>::zero());
                let i = quotes.len() + ngrid;
                r[i] = penalty * g.val;
                for a in 0..5 {
                    j[(i, a)] = penalty * g.d[a];
                }
            }
            let floor = ad.a + ad.b * ad.sigma * (Dual::<5>::one() - ad.rho * ad.rho).sqrt();
            let wing = ad.b * (Dual::<5>::one() + ad.rho.abs()) - 2.0;
            for (offset, p) in [
                (-floor).max_val(Dual::<5>::zero()),
                wing.max_val(Dual::<5>::zero()),
            ]
            .into_iter()
            .enumerate()
            {
                let i = quotes.len() + 21 + offset;
                r[i] = penalty * p.val;
                for a in 0..5 {
                    j[(i, a)] = penalty * p.d[a];
                }
            }
            (r, j)
        };
        let sol = fit_smile(x0, residual)?;
        if sol[1] <= 1e-8 || sol[2].abs() >= 0.999 || sol[4].abs() <= 1e-8 {
            return Err(MathError::Singular);
        }
        let smile = AdSviSmile::try_new(
            forward,
            expiry,
            sol[0],
            sol[1],
            sol[2],
            sol[3],
            sol[4].abs(),
        )
        .map_err(|_| MathError::Singular)?;
        let min_g = grid_strikes
            .iter()
            .map(|&strike| svi_durrleman_g(&smile, strike).val())
            .fold(f64::INFINITY, f64::min);
        let mut h = DMatrix::zeros(5, 5);
        let mut jq = DMatrix::zeros(5, quotes.len());
        let p2 = AdSviSmile::new(
            Dual2::<5>::from_value(forward),
            Dual2::<5>::from_value(expiry),
            Dual2::<5>::variable(smile.a, 0),
            Dual2::<5>::variable(smile.b, 1),
            Dual2::<5>::variable(smile.rho, 2),
            Dual2::<5>::variable(smile.m, 3),
            Dual2::<5>::variable(smile.sigma, 4),
        );
        let rss = accumulate_weighted_quote_ift(&mut h, &mut jq, 0, 0, &scaled, |k| p2.vol(k));
        let rmse = (rss / quotes.len() as f64).sqrt() * scale.sqrt();
        if !rmse.is_finite() || !min_g.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        for &grid_strike in &grid_strikes {
            let strike = Dual2::<5>::from_value(grid_strike);
            let p = svi_durrleman_g(&p2, strike).min_val(Dual2::<5>::zero()) * penalty;
            accumulate_penalty_hessian(&mut h, p);
        }
        let floor = p2.a + p2.b * p2.sigma * (Dual2::<5>::one() - p2.rho * p2.rho).sqrt();
        let wing = p2.b * (Dual2::<5>::one() + p2.rho.abs()) - 2.0;
        for p in [
            (-floor).max_val(Dual2::<5>::zero()),
            wing.max_val(Dual2::<5>::zero()),
        ] {
            accumulate_penalty_hessian(&mut h, p * penalty);
        }
        Ok(Self {
            smile,
            quotes: quotes.to_vec(),
            rmse,
            min_durrleman_g: min_g,
            sensitivity: fitted_smile_system(
                h,
                jq,
                &scaled,
                exact_svi_quotes(&smile, quotes, rmse, min_g),
            )?,
        })
    }
    pub fn vol_and_quote_vega(&self, strike: f64) -> (f64, Vec<f64>) {
        let p = AdSviSmile::new(
            Dual::<5>::from_value(self.smile.forward),
            Dual::<5>::from_value(self.smile.expiry),
            Dual::<5>::variable(self.smile.a, 0),
            Dual::<5>::variable(self.smile.b, 1),
            Dual::<5>::variable(self.smile.rho, 2),
            Dual::<5>::variable(self.smile.m, 3),
            Dual::<5>::variable(self.smile.sigma, 4),
        );
        let y = p.vol(Dual::<5>::from_value(strike));
        (y.val, self.sensitivity.vjp(&y.d))
    }
    /// Seed the fitted quotes in calibration order to differentiate the
    /// volatility at a possibly moving strike. A length mismatch panics.
    pub fn implied_vol_ad<T: Real>(&self, strike: T, quotes: &[T]) -> T {
        let base = [
            self.smile.a,
            self.smile.b,
            self.smile.rho,
            self.smile.m,
            self.smile.sigma,
        ];
        let model = |p: [T; 5]| {
            AdSviSmile::new(
                T::from_f64(self.smile.forward),
                T::from_f64(self.smile.expiry),
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
            )
        };
        let exact = exact_svi_quotes(&self.smile, &self.quotes, self.rmse, self.min_durrleman_g);
        let mut p = perturb_calibrated_params(
            &self.sensitivity,
            base,
            &self.quotes,
            quotes,
            exact,
            |p, k| model(p).vol(k),
        );
        if exact {
            let direct = model(p);
            return interpolated_vol(
                strike,
                &self.quotes,
                quotes,
                |k| direct.vol(k),
                |k| self.smile.vol(k),
                |k| self.vol_and_quote_vega(k).1,
            );
        }
        if T::needs_second_order() {
            let (scaled, scale) = relative_weights(&self.quotes);
            let q0: Vec<f64> = self.quotes.iter().map(|q| q.market_vol).collect();
            let g0 = svi_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                base,
                &scaled,
                100. / scale,
                &q0,
            );
            lift_stationarity(&self.sensitivity, &mut p, g0, |p| {
                svi_stationarity_grad(
                    self.smile.forward,
                    self.smile.expiry,
                    p,
                    &scaled,
                    100. / scale,
                    quotes,
                )
            });
        }
        model(p).vol(strike)
    }
    pub fn value_and_quote_vega<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&AdSviSmile<Dual<5>>) -> Dual<5>,
    {
        let p = AdSviSmile::new(
            Dual::from_value(self.smile.forward),
            Dual::from_value(self.smile.expiry),
            Dual::variable(self.smile.a, 0),
            Dual::variable(self.smile.b, 1),
            Dual::variable(self.smile.rho, 2),
            Dual::variable(self.smile.m, 3),
            Dual::variable(self.smile.sigma, 4),
        );
        let out = pricer(&p);
        (out.val, self.sensitivity.vjp(&out.d))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdEssviSlice<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub theta: T,
    pub rho: T,
    pub psi: T,
}
impl<T: Real> AdEssviSlice<T> {
    pub fn total_variance(&self, strike: T) -> T {
        if self.theta.val() == 0. {
            return T::zero();
        }
        let slice = EssviSlice {
            expiry: self.expiry,
            theta: self.theta,
            rho: self.rho,
            psi: self.psi,
        };
        evaluate_essvi_slice(&slice, log_ratio(strike, self.forward))
    }
    // Keep the first annualized smile before the first tenor (Mingone §5.2.1).
    fn interpolate(&self, other: &Self, t: f64) -> Self {
        if t < self.expiry.val() {
            return *self;
        }
        let expiry = T::from_f64(t);
        if self.expiry.val() == other.expiry.val() {
            return Self { expiry, ..*self };
        }
        // Mingone §5.1 interpolates θ, ψ and ρψ at the same time weight.
        // Form the smaller clock weight directly. Subtracting a rounded
        // weight close to one can move the smile off its forward.
        let dt = other.expiry - self.expiry;
        let (left, right) = if t <= self.expiry.val().midpoint(other.expiry.val()) {
            let a = (expiry - self.expiry) / dt;
            (T::one() - a, a)
        } else {
            let b = (other.expiry - expiry) / dt;
            (b, T::one() - b)
        };
        let lerp = |x: T, y: T| {
            if right.val() < f64::MIN_POSITIVE {
                linear_segment(expiry, self.expiry, other.expiry, x, y)
            } else {
                x * left + y * right
            }
        };
        let psi = lerp(self.psi, other.psi);
        let rp = lerp(self.rho * self.psi, other.rho * other.psi);
        Self {
            forward: lerp(self.forward, other.forward),
            expiry,
            theta: lerp(self.theta, other.theta),
            rho: if psi.val() == 0. { T::zero() } else { rp / psi },
            psi,
        }
    }
    pub fn implied_vol(&self, strike: T) -> T {
        if self.expiry.val() <= 0. {
            return T::zero();
        }
        sqrt_ratio(self.total_variance(strike).max_val(T::zero()), self.expiry)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct AdEssviSurface<T: Real> {
    pub slices: Vec<AdEssviSlice<T>>,
}
impl<T: Real> AdEssviSurface<T> {
    pub fn try_new(slices: Vec<AdEssviSlice<T>>) -> Result<Self, VolError> {
        if slices.is_empty()
            || slices.iter().any(|s| {
                !s.forward.all_lanes_finite()
                    || s.forward.val() <= 0.0
                    || !s.expiry.all_lanes_finite()
                    || s.expiry.val() <= 0.0
                    || !s.theta.all_lanes_finite()
                    || s.theta.val() < 0.0
                    || !s.psi.all_lanes_finite()
                    || s.psi.val() < 0.0
                    || !s.rho.all_lanes_finite()
                    || s.rho.val().abs() >= 1.0
            })
            || slices
                .windows(2)
                .any(|w| w[1].expiry.val() <= w[0].expiry.val())
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self { slices })
    }
    fn bracket(&self, expiry: f64) -> Option<(usize, usize)> {
        if expiry <= 0. || !expiry.is_finite() || self.slices.is_empty() {
            return None;
        }
        let i = self.slices.partition_point(|s| s.expiry.val() < expiry);
        Some((i.saturating_sub(1), i.min(self.slices.len() - 1)))
    }
    fn slice_at(&self, expiry: f64) -> Option<AdEssviSlice<T>> {
        let (lo, hi) = self.bracket(expiry)?;
        Some(self.slices[lo].interpolate(&self.slices[hi], expiry))
    }
    /// Flat volatility before the first expiry and flat total variance after the last.
    pub fn total_variance(&self, expiry: f64, strike: T) -> T {
        let Some(slice) = self.slice_at(expiry) else {
            return T::zero();
        };
        let w = slice.total_variance(strike);
        if expiry < slice.expiry.val() {
            mul_ratio(w, T::from_f64(expiry), slice.expiry)
        } else {
            w
        }
    }
    pub fn implied_vol(&self, expiry: f64, strike: T) -> T {
        self.slice_at(expiry)
            .map_or_else(T::zero, |slice| slice.implied_vol(strike))
    }
    /// Conservative eSSVI test: Gatheral–Jacquier bounds, ordered wings and
    /// nonincreasing ψ/θ, plus actual variance spreads at common log(K/F).
    pub fn is_arbitrage_free(&self, k_grid: &[f64]) -> bool {
        if self.slices.is_empty() || k_grid.iter().any(|k| !k.is_finite()) {
            return false;
        }
        let mut previous: Option<EssviSlice> = None;
        for s in &self.slices {
            let b = EssviSlice {
                expiry: s.expiry.val(),
                theta: s.theta.val(),
                rho: s.rho.val(),
                psi: s.psi.val(),
            };
            if ![s.forward.val(), b.expiry, b.theta, b.psi, b.rho]
                .iter()
                .all(|x| x.is_finite())
                || s.forward.val() <= 0.
                || b.expiry <= 0.
                || b.theta <= 0.
                || b.psi < 0.
                || b.rho.abs() >= 1.
                || !crate::essvi_global_and_sinkhorn_mot::essvi_within_caps(b.theta, b.rho, b.psi)
            {
                return false;
            }
            if let Some(a) = &previous {
                // Both ψ are capped at four. A common binary shift keeps
                // ψ(1±ρ) normal even for the smallest positive slope.
                let scale = 2_f64.powi(128);
                let (p, q) = (a.psi * scale, b.psi * scale);
                let phi = p / a.theta;
                let steepens = if phi < f64::MIN_POSITIVE {
                    q > mul_ratio(p, b.theta, a.theta)
                } else {
                    q / b.theta > phi
                };
                if b.expiry <= a.expiry
                    || b.theta < a.theta
                    || steepens
                    || [-1., 1.]
                        .iter()
                        .any(|sign| q * (1. + sign * b.rho) < p * (1. + sign * a.rho))
                {
                    return false;
                }
            }
            for &k in k_grid {
                let w = evaluate_essvi_slice(&b, k);
                if !w.is_finite()
                    || w <= 0.
                    || previous
                        .as_ref()
                        .is_some_and(|a| w < evaluate_essvi_slice(a, k))
                {
                    return false;
                }
            }
            previous = Some(b);
        }
        true
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedEssviSurface {
    pub surface: AdEssviSurface<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub sensitivity: ql_ad::IftSystemSensitivity,
}
fn project_quote_levels<T: Real>(
    slices: &[AdEssviSlice<f64>],
    seed: impl Fn(usize, usize, f64) -> T,
) -> Result<Vec<EssviSlice<T>>, MathError> {
    let spec = GlobalEssviSpec {
        expiries: slices.iter().map(|s| T::from_f64(s.expiry)).collect(),
        theta: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 0, s.theta))
            .collect(),
        rho: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 1, s.rho))
            .collect(),
        psi: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 2, s.psi))
            .collect(),
        smooth_order: 16.,
    };
    calibrate_global_essvi(&spec)
        .map(|r| r.slices)
        .map_err(|e| match e {
            GlobalEssviMotError::NonFinite => MathError::NonFiniteEvaluation,
            _ => MathError::MaxIterations,
        })
}

impl CalibratedEssviSurface {
    /// Fit independent smiles in volatility space, then project the fitted
    /// levels. Inconsistent quotes can move materially under projection.
    /// Quote vegas follow the selected projection branches at the fitted levels.
    pub fn calibrate(slices: &[(f64, f64, Vec<SmileStrikeQuote>)]) -> Result<Self, MathError> {
        if slices.is_empty() || slices.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err(MathError::MaxIterations);
        }
        let mut fitted = Vec::with_capacity(slices.len());
        let n = 3 * slices.len();
        let mut h = DMatrix::zeros(n, n);
        let mut jq = DMatrix::zeros(n, slices.iter().map(|(_, _, qs)| qs.len()).sum());
        let mut quotes = Vec::with_capacity(jq.ncols());
        for (i, (t, f, qs)) in slices.iter().enumerate() {
            if !t.is_finite()
                || *t <= 0.
                || !f.is_finite()
                || *f <= 0.
                || !valid_smile_quotes(qs, 3)
            {
                return Err(MathError::MaxIterations);
            }
            require_distinct_strikes(qs, 3)?;
            let quote_offset = quotes.len();
            quotes.extend_from_slice(qs);
            let (scaled, _) = relative_weights(qs);
            let qs = scaled.as_ref();
            let atm = qs.iter().map(|q| q.weight * q.market_vol).sum::<f64>()
                / qs.iter().map(|q| q.weight).sum::<f64>();
            let x0 = DVector::from_vec(vec![
                (atm * atm * t).max(1e-8),
                -0.2,
                (0.5 * atm * t.sqrt()).max(1e-8),
            ]);
            let residual = |x: &DVector<f64>| {
                let ad = AdEssviSlice {
                    forward: Dual::<3>::from_value(*f),
                    expiry: Dual::from_value(*t),
                    theta: Dual::variable(x[0].max(1e-10), 0),
                    rho: Dual::variable(x[1].clamp(-0.999, 0.999), 1),
                    psi: Dual::variable(x[2].max(1e-10), 2),
                };
                let mut r = DVector::zeros(qs.len());
                let mut j = DMatrix::zeros(qs.len(), 3);
                fill_weighted_quote_residuals(&mut r, &mut j, qs, |k| ad.implied_vol(k));
                (r, j)
            };
            let x = levenberg_marquardt(x0, residual, 1e-11, 200)?;
            // A fit on a numerical safeguard has no interior IFT derivative.
            if x[0] <= 1e-10 || x[1].abs() >= 0.999 || x[2] <= 1e-10 {
                return Err(MathError::Singular);
            }
            let s = AdEssviSlice {
                forward: *f,
                expiry: *t,
                theta: x[0],
                rho: x[1],
                psi: x[2],
            };
            let ad = AdEssviSlice {
                forward: Dual2::<3>::from_value(*f),
                expiry: Dual2::from_value(*t),
                theta: Dual2::variable(s.theta, 0),
                rho: Dual2::variable(s.rho, 1),
                psi: Dual2::variable(s.psi, 2),
            };
            let off = 3 * i;
            accumulate_weighted_quote_ift(&mut h, &mut jq, off, quote_offset, qs, |k| {
                ad.implied_vol(k)
            });
            fitted.push(s);
        }
        let mut sensitivity = smile_sensitivity(h, jq, 3)?;
        let projected = project_quote_levels(&fitted, |_, _, x| x)?;
        if fitted
            .iter()
            .zip(&projected)
            .any(|(s, p)| s.theta != p.theta || s.psi != p.psi)
        {
            // Differentiate the projection one source smile at a time.
            let mut dp = DMatrix::zeros(n, n);
            for source in 0..fitted.len() {
                let lifted = project_quote_levels(&fitted, |i, j, x| {
                    if i == source {
                        Dual::<3>::variable(x, j)
                    } else {
                        Dual::from_value(x)
                    }
                })?;
                for (i, s) in lifted.iter().enumerate() {
                    for (j, p) in [s.theta, s.rho, s.psi].iter().enumerate() {
                        for k in 0..3 {
                            dp[(3 * i + j, 3 * source + k)] = p.d[k];
                        }
                    }
                }
            }
            let dv = dp * sensitivity.jacobian_dtheta_dq();
            if !dv.iter().all(|x| x.is_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }
            sensitivity = IftSystemSensitivity::new(DMatrix::identity(n, n), -dv);
            for (s, p) in fitted.iter_mut().zip(projected) {
                s.theta = p.theta;
                s.psi = p.psi;
            }
        }
        Ok(Self {
            surface: AdEssviSurface { slices: fitted },
            quotes,
            sensitivity,
        })
    }
    pub fn vol_and_quote_vega(&self, expiry: f64, strike: f64) -> (f64, Vec<f64>) {
        let n = self.surface.slices.len() * 3;
        if n == 0 {
            return (0.0, Vec::new());
        }
        if self.quotes.is_empty() {
            return (self.surface.implied_vol(expiry, strike).val(), Vec::new());
        }
        let Some((lo, hi)) = self.surface.bracket(expiry) else {
            return (0., vec![0.; self.quotes.len()]);
        };
        let seed = |i: usize| {
            let s = self.surface.slices[i];
            let j = 3 * (i - lo);
            AdEssviSlice {
                forward: Dual::<6>::from_value(s.forward),
                expiry: Dual::from_value(s.expiry),
                theta: Dual::variable(s.theta, j),
                rho: Dual::variable(s.rho, j + 1),
                psi: Dual::variable(s.psi, j + 2),
            }
        };
        let y = seed(lo)
            .interpolate(&seed(hi), expiry)
            .implied_vol(Dual::from_value(strike));
        let mut g = vec![0.; n];
        let active = &mut g[3 * lo..3 * (hi + 1)];
        active.copy_from_slice(&y.d[..active.len()]);
        (y.val, self.sensitivity.vjp(&g))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralLsvGyongyLeverageSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub svi_a: T,
    pub svi_b: T,
    pub svi_rho: T,
    pub svi_m: T,
    pub svi_sigma: T,
    pub dw_dt_atm: T,
    pub heston_v0: T,
    pub heston_theta: T,
    pub heston_kappa: T,
    pub heston_eta: T,
    pub heston_rho: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralLsvGyongyLeverageReport<T: Real = f64> {
    pub implied_vol: T,
    pub dupire_local_vol: T,
    pub conditional_stochastic_vol: T,
    pub gyongy_leverage_ratio: T,
    pub geodesic_implied_vol: T,
    pub local_to_implied_atm_skew_ratio: T,
    pub durrleman_g: T,
}

/// Uses a proportional SVI calendar slope and an exponential approximation
/// to the conditional Heston variance. The skew multiplier of two applies
/// to the harmonic-mean estimate, including its limit for flat smiles.
///
/// As in [`crate::evaluate_gatheral_total_variance_dupire_local_vol`], a
/// flat variance clock gives zero local volatility at positive density.
/// Negative calendar slopes, nonpositive density or nonpositive total
/// variance at ATM or the evaluation point give NaN for the local volatility.
/// Leverage is undefined (NaN) at zero conditional volatility, as is the
/// annualized implied volatility at nonpositive expiry.
pub fn evaluate_gatheral_gyongy_lsv_leverage<T: Real>(
    s: &GatheralLsvGyongyLeverageSpec<T>,
) -> GatheralLsvGyongyLeverageReport<T> {
    let y = log_ratio(s.strike, s.forward);
    let slice = |k| raw_svi_terms(k, s.svi_a, s.svi_b, s.svi_rho, s.svi_m, s.svi_sigma);
    let w0 = slice(T::zero()).w;
    let local = |v: &SviDurrlemanTerms<T>| {
        if v.g.val() <= 0. || w0.val() <= 0. || v.w.val() <= 0. || s.dw_dt_atm.val() < 0. {
            return T::from_f64(f64::NAN);
        }
        let dw = mul_ratio(s.dw_dt_atm, v.w, w0);
        sqrt_ratio(dw, v.g)
    };
    let point = slice(y);
    let (w, g, loc) = (point.w, point.g, local(&point));

    let t = s.expiry;
    let x = s.heston_kappa * t;
    let bv = s.heston_v0 * (-x).exp() - s.heston_theta * (-x).exp_m1();
    let eta = s.heston_eta;
    let base_vol = if bv.val() < f64::MIN_POSITIVE && x.val() > 600. && s.heston_v0.val() > 0. {
        // The volatility can survive underflow of the variance.
        ql_math::scaled_math::hypot(s.heston_v0.sqrt() * (-x * 0.5).exp(), s.heston_theta.sqrt())
    } else {
        bv.sqrt()
    };
    let absorbed =
        s.heston_v0.val() == 0. && (s.heston_theta.val() == 0. || s.heston_kappa.val() == 0.);
    let csv = if absorbed || (eta.val() == 0. && !eta.has_nonzero_derivative_lanes()) {
        base_vol
    } else {
        let mean = ql_math::ou_moments::mean_reverting_average(s.heston_v0, s.heston_theta, x);
        let first = crate::normal_sabr::decay_moment2(x);
        let second = crate::normal_sabr::integrated_decay_square(x);
        // Divide out the common maturity before applying the exponential tilt.
        let linear = s.heston_rho * eta * first * (y / mean + t * 0.5);
        let quadratic =
            eta * eta * (T::one() - s.heston_rho * s.heston_rho) * second * (y * y / mean - t)
                / (mean * 2.);
        base_vol * ((linear + quadratic) * 0.5).exp()
    };
    let imp = if t.val() > 0. {
        sqrt_ratio(w, t)
    } else {
        T::from_f64(f64::NAN)
    };
    let nodes = [
        -0.8611363115940526,
        -0.33998104358485626,
        0.33998104358485626,
        0.8611363115940526,
    ];
    let weights = [
        0.34785484513745385,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    ];
    let geodesic = if loc.val() == 0. || !loc.val().is_finite() {
        loc
    } else {
        let mut inv = T::zero();
        for (&node, &weight) in nodes.iter().zip(weights.iter()) {
            let at = slice(y * (0.5 * (node + 1.)));
            inv += T::from_f64(0.5 * weight) / local(&at);
        }
        T::one() / inv
    };
    // The harmonic chord's ATM derivative is exactly half the local slope.
    let skew_ratio = T::from_f64(2.0);
    GatheralLsvGyongyLeverageReport {
        implied_vol: imp,
        dupire_local_vol: loc,
        conditional_stochastic_vol: csv,
        gyongy_leverage_ratio: if csv.val() > 0. {
            loc / csv
        } else {
            T::from_f64(f64::NAN)
        },
        geodesic_implied_vol: geodesic,
        local_to_implied_atm_skew_ratio: skew_ratio,
        durrleman_g: g,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HestonNandiTsayDccGarchSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub daily_risk_free_rate: T,
    pub days_to_maturity: usize,
    pub initial_daily_variance: T,
    pub omega: T,
    pub alpha: T,
    pub beta: T,
    pub gamma_asymmetry: T,
    pub asset1_returns: Vec<T>,
    pub asset2_returns: Vec<T>,
    pub dcc_a: T,
    pub dcc_b: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonNandiTsayDccGarchReport<T: Real = f64> {
    pub garch_persistence: T,
    pub long_run_annualized_vol: T,
    pub martingale_mgf_error: T,
    pub heston_nandi_call_price: T,
    pub heston_nandi_put_price: T,
    pub symmetric_garch_call_price: T,
    pub leverage_skew_impact: T,
    pub terminal_dcc_correlation: T,
    pub max_dcc_correlation: T,
    pub min_dcc_correlation: T,
}
type C<T> = (T, T);
fn c_add<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 + b.0, a.1 + b.1)
}
fn c_sub<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 - b.0, a.1 - b.1)
}
fn c_mul<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn c_scale<T: Real>(a: C<T>, x: T) -> C<T> {
    (a.0 * x, a.1 * x)
}
fn c_div<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    let scale = b.0.val().abs().max(b.1.val().abs());
    let (x, y) = (b.0 / scale, b.1 / scale);
    let den = x * x + y * y;
    let (re, im) = (a.0 / scale, a.1 / scale);
    ((re * x + im * y) / den, (im * x - re * y) / den)
}
fn c_ln<T: Real>(z: C<T>) -> C<T> {
    let scale = z.0.val().abs().max(z.1.val().abs());
    let x = z.0 / scale;
    let y = z.1 / scale;
    let mag = (x * x + y * y).ln() * 0.5 + scale.ln();
    let arg = if z.0.val().abs() >= z.1.val().abs() {
        let a = (z.1 / z.0).atan();
        if z.0.val().is_sign_negative() {
            a + std::f64::consts::PI.copysign(z.1.val())
        } else {
            a
        }
    } else {
        T::from_f64(std::f64::consts::FRAC_PI_2.copysign(z.1.val())) - (z.0 / z.1).atan()
    };
    (mag, arg)
}
fn c_exp<T: Real>(z: C<T>) -> C<T> {
    let e = z.0.exp();
    (e * z.1.cos(), e * z.1.sin())
}

fn heston_nandi_ab<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
    gamma_star: T,
    phi: C<T>,
) -> (C<T>, C<T>) {
    let mut a = (T::zero(), T::zero());
    let mut b = (T::zero(), T::zero());
    let one = (T::one(), T::zero());
    let phi_minus_gamma = c_sub(phi, (gamma_star, T::zero()));
    let half_pmg_sq = c_scale(c_mul(phi_minus_gamma, phi_minus_gamma), T::from_f64(0.5));
    let first = c_sub(
        c_scale(phi, gamma_star - T::from_f64(0.5)),
        (T::from_f64(0.5) * gamma_star * gamma_star, T::zero()),
    );
    let phi_r = c_scale(phi, s.daily_risk_free_rate);
    for _ in 0..s.days_to_maturity.max(1) {
        let den = c_sub(one, c_scale(b, T::from_f64(2.0) * s.alpha));
        let term = c_div(half_pmg_sq, den);
        let b_next = c_add(c_add(first, c_scale(b, s.beta)), term);
        let a_next = c_add(
            a,
            c_sub(
                c_add(phi_r, c_scale(b_next, s.omega)),
                c_scale(c_ln(den), T::from_f64(0.5)),
            ),
        );
        b = b_next;
        a = a_next;
    }
    (a, b)
}

fn hn_characteristic<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
    gamma: T,
    phi: C<T>,
    spot_ln: T,
) -> C<T> {
    let (a, b) = heston_nandi_ab(s, gamma, phi);
    c_exp(c_add(
        c_scale(phi, spot_ln),
        c_add(a, c_scale(b, s.initial_daily_variance)),
    ))
}

fn hn_call<T: Real>(s: &HestonNandiTsayDccGarchSpec<T>, gamma: T) -> (T, (C<T>, C<T>)) {
    const NODES: [f64; 24] = [
        -0.9951872199970213,
        -0.9747285559713095,
        -0.9382745520027328,
        -0.8864155270044011,
        -0.820001985973903,
        -0.7401241915785544,
        -0.6480936519369755,
        -0.5454214713888396,
        -0.4337935076260452,
        -0.3150426796961634,
        -0.1911188674736163,
        -0.06405689286260563,
        0.06405689286260563,
        0.1911188674736163,
        0.3150426796961634,
        0.4337935076260452,
        0.5454214713888396,
        0.6480936519369755,
        0.7401241915785544,
        0.820001985973903,
        0.8864155270044011,
        0.9382745520027328,
        0.9747285559713095,
        0.9951872199970213,
    ];
    const WEIGHTS: [f64; 24] = [
        0.012341229799987334,
        0.028531388628933813,
        0.044277438817419676,
        0.05929858491543666,
        0.07334648141108027,
        0.08619016153195322,
        0.0976186521041139,
        0.10744427011596562,
        0.11550566805372561,
        0.12167047292780335,
        0.12583745634682839,
        0.12793819534675224,
        0.12793819534675224,
        0.12583745634682839,
        0.12167047292780335,
        0.11550566805372561,
        0.10744427011596562,
        0.0976186521041139,
        0.08619016153195322,
        0.07334648141108027,
        0.05929858491543666,
        0.044277438817419676,
        0.028531388628933813,
        0.012341229799987334,
    ];
    let klog = s.strike.ln();
    let spot_ln = s.spot.ln();
    let (a1, b1) = heston_nandi_ab(s, gamma, (T::one(), T::zero()));
    let m1 = c_exp(c_add(
        c_scale((T::one(), T::zero()), spot_ln),
        c_add(a1, c_scale(b1, s.initial_daily_variance)),
    ));
    let mut p1 = T::from_f64(0.5);
    let mut p2 = T::from_f64(0.5);
    for j in 0..24 {
        let u = T::from_f64(20.0 * (NODES[j] + 1.0));
        let wt = T::from_f64(20.0 * WEIGHTS[j]);
        let phase = c_exp((T::zero(), -u * klog));
        let den = (T::zero(), u);
        let c2 = c_div(
            c_mul(phase, hn_characteristic(s, gamma, (T::zero(), u), spot_ln)),
            den,
        );
        let c1 = c_div(
            c_mul(
                phase,
                c_div(hn_characteristic(s, gamma, (T::one(), u), spot_ln), m1),
            ),
            den,
        );
        p1 += wt * c1.0 / T::from_f64(std::f64::consts::PI);
        p2 += wt * c2.0 / T::from_f64(std::f64::consts::PI);
    }
    let price = s.spot * p1
        - s.strike
            * (-T::from_f64(s.days_to_maturity.max(1) as f64) * s.daily_risk_free_rate).exp()
            * p2;
    (price, (a1, b1))
}

pub fn evaluate_heston_nandi_and_tsay_dcc_garch<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
) -> HestonNandiTsayDccGarchReport<T> {
    let n = s.days_to_maturity.max(1);
    let pers = s.beta + s.alpha * s.gamma_asymmetry * s.gamma_asymmetry;
    let lr = (T::from_f64(252.0) * (s.omega + s.alpha)
        / (T::one() - pers).max_val(T::from_f64(1e-8)))
    .sqrt();
    let (call, (a1, b1)) = hn_call(s, s.gamma_asymmetry);
    let (sym, _) = hn_call(s, T::zero());
    let n_t = T::from_f64(n as f64);
    let put = call - s.spot + s.strike * (-n_t * s.daily_risk_free_rate).exp();
    let martingale_mgf_error = b1.0.abs() + (a1.0 - n_t * s.daily_risk_free_rate).abs();
    let m = s.asset1_returns.len().min(s.asset2_returns.len());
    let mut h1 = s.initial_daily_variance;
    let mut h2 = s.initial_daily_variance;
    let mut es = Vec::with_capacity(m);
    let mut cross = T::zero();
    let mut ss1 = T::zero();
    let mut ss2 = T::zero();
    for i in 0..m {
        let e1 = s.asset1_returns[i] / h1.max_val(T::from_f64(1e-12)).sqrt();
        let e2 = s.asset2_returns[i] / h2.max_val(T::from_f64(1e-12)).sqrt();
        es.push((e1, e2));
        cross += e1 * e2;
        ss1 += e1 * e1;
        ss2 += e2 * e2;
        h1 = s.omega
            + s.alpha * (s.asset1_returns[i] - s.gamma_asymmetry * h1.sqrt()).powf(2.0)
            + s.beta * h1;
        h2 = s.omega
            + s.alpha * (s.asset2_returns[i] - s.gamma_asymmetry * h2.sqrt()).powf(2.0)
            + s.beta * h2;
    }
    let rho_bar = if m > 0 {
        cross / (ss1 * ss2).max_val(T::from_f64(1e-12)).sqrt()
    } else {
        T::zero()
    };
    let a = s.dcc_a.max_val(T::zero());
    let b = s.dcc_b.max_val(T::zero());
    let mut q11 = T::one();
    let mut q22 = T::one();
    let mut q12 = rho_bar;
    let mut max = T::from_f64(-1.);
    let mut min = T::from_f64(1.);
    for &(e1, e2) in &es {
        q11 = (T::one() - a - b) + a * e1 * e1 + b * q11;
        q22 = (T::one() - a - b) + a * e2 * e2 + b * q22;
        q12 = (T::one() - a - b) * rho_bar + a * e1 * e2 + b * q12;
        let rr = (q12 / (q11 * q22).max_val(T::from_f64(1e-12)).sqrt())
            .max_val(T::from_f64(-0.999999))
            .min_val(T::from_f64(0.999999));
        max = max.max_val(rr);
        min = min.min_val(rr);
    }
    let term = if m > 0 {
        q12 / (q11 * q22).max_val(T::from_f64(1e-12)).sqrt()
    } else {
        rho_bar
    };
    HestonNandiTsayDccGarchReport {
        garch_persistence: pers,
        long_run_annualized_vol: lr,
        martingale_mgf_error,
        heston_nandi_call_price: call,
        heston_nandi_put_price: put,
        symmetric_garch_call_price: sym,
        leverage_skew_impact: call - sym,
        terminal_dcc_correlation: term,
        max_dcc_correlation: max,
        min_dcc_correlation: min,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralDemeterfiCorridorVarianceSkewSpec<T: Real = f64> {
    pub forward: T,
    pub maturity: T,
    pub atm_vol: T,
    pub atm_skew: T,
    pub smile_curvature: T,
    pub corridor_lower_strike: T,
    pub corridor_upper_strike: T,
    pub sampling_steps_n: usize,
    pub vol_of_vol_eta: T,
    pub lsv_mixing_weight: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralDemeterfiCorridorVarianceSkewReport<T: Real = f64> {
    pub full_variance_swap_strike_var: T,
    pub full_variance_swap_fair_vol: T,
    pub smile_convexity_uplift_var: T,
    pub corridor_variance_swap_strike_var: T,
    pub corridor_occupancy_probability: T,
    pub discrete_sampling_convexity_correction: T,
    pub gatheral_dupire_atm_local_vol_skew: T,
    pub lsv_effective_forward_skew: T,
}
/// Static replication in log strike. Implied volatility follows the supplied
/// quadratic from 0.25 F through 2.5 F and is flat outside that range. The
/// occupancy diagnostic is the terminal probability including smile slope.
/// The two skew outputs and sampling adjustment remain approximations.
pub fn evaluate_gatheral_demeterfi_corridor_variance_and_skew<T: Real>(
    s: &GatheralDemeterfiCorridorVarianceSkewSpec<T>,
) -> GatheralDemeterfiCorridorVarianceSkewReport<T> {
    let f = s.forward;
    let t = s.maturity;
    let vol = s.atm_vol;
    let strip = crate::forward_and_varswap::VarianceStrip {
        atm: vol,
        skew: s.atm_skew,
        curvature: s.smile_curvature,
        t,
        flat_wings: true,
    };
    let (lo, hi) = (s.corridor_lower_strike, s.corridor_upper_strike);
    let full_var = strip.full();
    let corridor_var = strip.variance(f, lo, hi);
    let occ = strip.terminal_probability(f, lo, hi);
    let uplift = full_var - vol * vol;
    let corr = (vol * vol * t) / (s.sampling_steps_n.max(1) as f64) * 0.5;
    GatheralDemeterfiCorridorVarianceSkewReport {
        full_variance_swap_strike_var: full_var,
        full_variance_swap_fair_vol: if full_var.val() == 0. {
            vol
        } else {
            full_var.sqrt()
        },
        smile_convexity_uplift_var: uplift,
        corridor_variance_swap_strike_var: corridor_var,
        corridor_occupancy_probability: occ,
        discrete_sampling_convexity_correction: corr,
        gatheral_dupire_atm_local_vol_skew: s.atm_skew * 2.0,
        lsv_effective_forward_skew: s.atm_skew * (T::one() - s.lsv_mixing_weight)
            + s.vol_of_vol_eta * s.lsv_mixing_weight,
    }
}
