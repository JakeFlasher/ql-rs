//! Analytical Grzelak–Oosterlee (2011, 2012) hybrid affine-Riccati pricing engines
//! (`AnalyticCcLgmFxHestonEngine`, `AnalyticCrossAssetLgmEqHestonEngine`) and state-conditional
//! implied smiles (`CamImpliedFxHestonSmile`, `CamImpliedEqHestonSmile`).

use super::{
    CamFxComponent, CamResult, CrossAssetHestonModel, EqHestonComponent, FxHestonComponent,
    bounded_quanto_lin_and_const, cfin, cir_mean_variance, cnneg, cpos, cwin, decay_ratio_exact,
    eval_go_sqrt_v_exact, grzelak_oosterlee_sqrt_v_params, passive_zero, req, smooth_quintic,
    smooth_sqrt_pos, sqrt_v_pair_covariance,
};
use crate::contour_and_certified_cos::{
    CertifiedCosConfig, CertifiedCosDiagnostics, ComplexUnitLogCharFunc, OptimalContourConfig,
    try_certified_cos_by_side, try_price_optimal_contour_strip,
};
use crate::cross_asset_model::implied_ts_and_lgm_eq::CrossAssetLgmEqPayoffMode;
use crate::cross_asset_model::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use crate::cross_asset_model::{
    CamForward, CrossAssetCurveProvider, CrossAssetError, HwMoments, HwProjection, IntegrationNode,
    conditional_fx_forward, fx_residual, integrate_piecewise_1d, validate_correlation_matrix,
};
use crate::ptd_heston_and_asian::{PtdHestonPiece, ptd_riccati_forcing_step};
use crate::{Complex, HestonParams, ModelsError};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};
use ql_vol::implied_black_with_difference;
use std::sync::LazyLock;

pub(super) const DEFAULT_SLABS: usize = 16;
static LEWIS_RULE: LazyLock<GaussLegendreRule> = LazyLock::new(|| gauss_legendre(144));
static SLOW_RULE: LazyLock<GaussLegendreRule> = LazyLock::new(|| gauss_legendre(256));

/// 4-point Gauss–Legendre nodes and half-weights on $[-1, 1]$ shared across slab assembly
/// in both analytic pricing and smile calibration.
pub(super) const GL4_X: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_26,
    0.339_981_043_584_856_26,
    0.861_136_311_594_052_6,
];
pub(super) const GL4_W_HALF: [f64; 4] = [
    0.173_927_422_568_726_93,
    0.326_072_577_431_273_07,
    0.326_072_577_431_273_07,
    0.173_927_422_568_726_93,
];

/// Applies the $\mathbb{Q}^T$ variance Girsanov shift consistently to `(v_bar_0, lam_0)`.
#[inline]
pub(super) fn shift_cir_mean_and_sqrt_v<T: Real>(
    v_bar_0: T,
    lam_0: T,
    kappa_base: T,
    sigma_v: T,
    muv: T,
    u_rel: f64,
) -> (T, T) {
    if (muv.val() != 0.0 || muv.has_nonzero_derivative_lanes())
        && (sigma_v.val() != 0.0 || sigma_v.has_nonzero_derivative_lanes())
        && u_rel > 0.0
    {
        let shift_v = -sigma_v * muv * lam_0 * (decay_ratio_exact(kappa_base * u_rel) * u_rel);
        let vb_raw = v_bar_0 + shift_v;
        let vb = if vb_raw.val() > 1e-18 {
            vb_raw
        } else {
            v_bar_0
        };
        let lam2_raw = lam_0 * lam_0 + shift_v;
        let lm = if lam2_raw.val() > 1e-18 {
            lam2_raw.sqrt()
        } else {
            lam_0
        };
        (vb, lm)
    } else {
        (v_bar_0, lam_0)
    }
}

// Allocate the nonnegative total between the two tangent contributions.
// Shrink a near-zero leg smoothly and give the remainder to the other.
fn split_variance<T: Real>(total: T, sv: T, gauss: T) -> (T, T) {
    if total.val() <= 0. {
        return (T::zero(), T::zero());
    }
    let width = 0.05 * total.val();
    let shrink = |x: T| x * smooth_quintic(x, 0., width);
    if sv.val() < gauss.val() {
        let small = shrink(sv).min_val(total);
        (small, total - small)
    } else {
        let small = shrink(gauss).min_val(total);
        (total - small, small)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SingleSvSlabAvg<T: Real> {
    dt: f64,
    u_rel: f64,
    eta: T,
    residual: T,
    bgx: T,
    bgx_low: f64,
    bgv: T,
    muv: T,
    qs: T,
}

impl<T: Real> SingleSvSlabAvg<T> {
    // All the volatility scale knots delimit slabs. Keep the exact level
    // and integrate the spot projection around a local reference.
    pub(super) fn new(
        dt: f64,
        u_rel: f64,
        hw: Option<HwMoments<T>>,
        pts: [(T, T, T, T, T, T); 4],
    ) -> Self {
        let (eta, _, base, _, _, _) = pts[0];
        let (mut residual, mut bgx, mut bgv, mut muv, mut qs) =
            (T::zero(), T::zero(), T::zero(), T::zero(), T::zero());
        let mut bgx_low = 0.;
        if let Some(h) = hw {
            (bgx, bgv, muv, residual, bgx_low) = (h.spot, h.var, h.drift, h.residual, h.spot_low);
        } else {
            for ((_, r, x, v, m, q), w) in pts.into_iter().zip(GL4_W_HALF) {
                let delta = x - base;
                residual += (r + delta * delta) * w;
                bgx += delta * w;
                bgv += v * w;
                muv += m * w;
                qs += q * w;
            }
            residual -= bgx * bgx;
            bgx += base;
        }
        Self {
            dt,
            u_rel,
            eta,
            residual,
            bgx,
            bgx_low,
            bgv,
            muv,
            qs,
        }
    }

    pub(super) fn map<U: Real>(&self, f: impl Fn(T) -> U) -> SingleSvSlabAvg<U> {
        SingleSvSlabAvg {
            dt: self.dt,
            u_rel: self.u_rel,
            eta: f(self.eta),
            residual: f(self.residual),
            bgx: f(self.bgx),
            bgx_low: self.bgx_low,
            bgv: f(self.bgv),
            muv: f(self.muv),
            qs: f(self.qs),
        }
    }
}

// Zero vol-of-vol. Integrate the initial level and the reverting target
// separately so a slowly rising variance survives a short slab.
fn add_deterministic_variance<T: Real>(
    mut total: T,
    mut v: T,
    kappa: T,
    theta: T,
    slabs: &[HybridRiccatiSlab<T>],
) -> T {
    for slab in slabs {
        let avg = ql_math::ou_moments::mean_reverting_average(v, theta, kappa * slab.dt);
        total += slab.eta_eff_sq * (avg * slab.dt);
        v = cir_mean_variance(v, kappa, theta, slab.dt);
    }
    total
}

/// Shared single-SV Grzelak–Oosterlee hybrid Riccati slab assembly used by both
/// `build_single_sv_hybrid_cf` (`analytic.rs`) and `eval_group_prices_and_targets` (`calibration.rs`).
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_single_sv_slabs<T: Real>(
    tau: f64,
    v_start: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho_yv: T,
    has_quanto_drift: bool,
    compute_passive_var: bool,
    slab_avgs: impl IntoIterator<Item = SingleSvSlabAvg<T>>,
) -> (CamHybridHestonCharFunc<T>, T) {
    let go_abc = grzelak_oosterlee_sqrt_v_params(v_start, kappa, theta, sigma_v);
    let iter = slab_avgs.into_iter();
    let mut slabs = Vec::with_capacity(iter.size_hint().0);
    let mut total_gauss_var = T::zero();
    let mut total_eta_eff_sq_dt = T::zero();
    let mut total_rho_eta_dt = T::zero();
    let mut quanto_const_integral = T::zero();

    for avg in iter {
        let dt = avg.dt;
        let v_bar_0 = cir_mean_variance(v_start, kappa, theta, avg.u_rel);
        let lam_0 = eval_go_sqrt_v_exact(v_start, kappa, theta, sigma_v, go_abc, avg.u_rel);
        let (v_bar, lam) =
            shift_cir_mean_and_sqrt_v(v_bar_0, lam_0, kappa, sigma_v, avg.muv, avg.u_rel);

        let eta_sq = avg.eta * avg.eta;
        let s_sv = eta_sq * v_bar;
        let cross = avg.eta * avg.bgx * lam;
        let root = smooth_sqrt_pos(v_bar);
        let projected = avg.eta * root + avg.bgx + avg.bgx_low;
        let v_tot = projected * projected + avg.residual + avg.eta * avg.bgx * (lam - root) * 2.;
        let vg = avg.bgx * avg.bgx + avg.residual;
        let (eta_eff_sq, v_gauss) = if v_bar.val() <= 0. {
            (eta_sq, vg)
        } else {
            let (s, g) = split_variance(v_tot, s_sv + cross, vg + cross);
            (s / v_bar, g)
        };

        let eta_eff = smooth_sqrt_pos(eta_eff_sq);
        let rho_eta_eff = if v_bar.val() > 1e-18 && eta_eff.val() > 1e-14 {
            let raw = rho_yv * avg.eta + avg.bgv * (lam / v_bar);
            let cap = eta_eff * 0.999;
            raw.max_val(-cap).min_val(cap)
        } else {
            rho_yv * eta_eff
        };

        let kappa_eff = if v_bar.val() > 1e-16 {
            kappa + sigma_v * avg.muv * (lam / v_bar)
        } else {
            kappa
        };

        let quanto_lin = if has_quanto_drift {
            let (q_lin, c0_rate) =
                bounded_quanto_lin_and_const(avg.eta, avg.qs, lam, kappa_eff, rho_eta_eff, sigma_v);
            quanto_const_integral += c0_rate * dt;
            q_lin
        } else {
            T::zero()
        };

        total_gauss_var += v_gauss * dt;
        total_eta_eff_sq_dt += eta_eff_sq * dt;
        total_rho_eta_dt += rho_eta_eff * dt;

        slabs.push(HybridRiccatiSlab {
            dt,
            kappa_eff,
            kappa_theta: kappa * theta,
            eta_eff_sq,
            rho_eta_eff,
            quanto_lin,
        });
    }

    // Exact passive-Gaussian total variance matched to the exact slab Riccati limit as sigma_v -> 0+.
    let passive_gaussian_var = if compute_passive_var && passive_zero(sigma_v) {
        let tot = add_deterministic_variance(total_gauss_var, v_start, kappa, theta, &slabs);
        Some(tot.max_val(T::zero()))
    } else {
        None
    };

    let avg_eta2 = (total_eta_eff_sq_dt / tau).max_val(T::zero());
    let avg_eta = smooth_sqrt_pos(avg_eta2);
    let avg_rho = if avg_eta.val() > 1e-12 {
        (total_rho_eta_dt / (avg_eta * tau))
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999))
    } else {
        rho_yv
    };
    let cumulant_heston = HestonParams {
        v0: v_start * avg_eta2,
        kappa,
        theta: theta * avg_eta2,
        sigma_v: sigma_v * avg_eta,
        rho: avg_rho,
    };

    let factor = HybridSvFactor {
        v_start,
        kappa,
        theta,
        sigma_v,
        cumulant_heston,
        pure_single_heston: None,
        slabs,
    };

    let mut cf = CamHybridHestonCharFunc {
        tau,
        factors: vec![factor],
        gauss_var_addon: total_gauss_var.max_val(T::zero()),
        quanto_log_shift: T::zero(),
        passive_gaussian_var,
    };

    let quanto_log_total = if has_quanto_drift {
        let ln_neg_i = cf.ln_cf_raw(Complex::new(T::zero(), -T::one()), T::from_f64(tau), |x| x);
        cf.quanto_log_shift = ln_neg_i.re;
        ln_neg_i.re - quanto_const_integral
    } else {
        T::zero()
    };

    (cf, quanto_log_total)
}

/// Default certified COS configuration for hybrid cross-asset Heston engines
/// (tight $10^{-13}$ tolerances for $< 10^{-11}$ limiting-case parity and smooth `Dual2` FD).
pub fn default_cam_heston_cos_config() -> CertifiedCosConfig {
    CertifiedCosConfig {
        eps_trunc: 1e-13,
        eps_series: 1e-13,
        moment_order: 8,
        smoothness_order_s: 12,
        max_terms: 4096,
    }
}

/// Evaluates exact CIR mean variance and Grzelak–Oosterlee $\mathbb{E}[\sqrt{v_\tau}]$
/// for general (possibly measure-shifted, zero, or negative) mean reversion `kappa_base`
/// and unshifted constant drift `kappa_theta >= 0`.
fn cir_mean_and_go_sqrt_v_general<T: Real>(
    v_start: T,
    kappa_base: T,
    kappa_theta: T,
    sigma_v: T,
    unshifted_go: Option<((T, T, T), T)>,
    u_rel: f64,
) -> (T, T) {
    if u_rel <= 0.0 {
        let v0 = v_start.max_val(T::zero());
        return (v0, v0.sqrt());
    }
    let k_tau = kappa_base * u_rel;
    let e = (-k_tau).exp();
    let d_dt = decay_ratio_exact(k_tau) * u_rel;
    let v_bar = (v_start * e + kappa_theta * d_dt).max_val(T::zero());
    if let Some((abc, orig_theta)) = unshifted_go {
        let lam = eval_go_sqrt_v_exact(v_start, kappa_base, orig_theta, sigma_v, abc, u_rel);
        return (v_bar, lam);
    }
    if kappa_base.val() > 1e-8 {
        let theta_eff = kappa_theta / kappa_base;
        let abc = grzelak_oosterlee_sqrt_v_params(v_start, kappa_base, theta_eff, sigma_v);
        let lam = eval_go_sqrt_v_exact(v_start, kappa_base, theta_eff, sigma_v, abc, u_rel);
        return (v_bar, lam);
    }
    if v_bar.val() <= 1e-18 {
        return (v_bar, T::zero());
    }
    let var_tau = (sigma_v * sigma_v) * d_dt * (v_start * e + kappa_theta * (d_dt * 0.5));
    let lam = (v_bar / (T::one() + var_tau / (v_bar * v_bar * 4.0))).sqrt();
    (v_bar, lam)
}

// =============================================================================
// 1. Small-Sigma-Safe General Affine Riccati Step & Hybrid Characteristic Function
// =============================================================================

/// Exact $O(\sigma_v^2)$ perturbation Riccati step for
/// $D'(s) = -\tfrac{1}{2}\psi_{\mathrm{eff}} - (\kappa_{\mathrm{eff}} - j_1\sigma_v) D + \tfrac{1}{2}\sigma_v^2 D^2$,
/// $C'(s) = \kappa\theta D$, smooth ($C^\infty$) across both $\sigma_v = 0$ and $\kappa_{\mathrm{eff}} = 0$.
#[allow(clippy::too_many_arguments)]
fn general_small_sigma_riccati_step<T: Real>(
    kappa_eff: T,
    kappa_theta: T,
    sigma_v: T,
    j1: Complex<T>,
    psi_eff: Complex<T>,
    tau: T,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let kt = kappa_eff * tau;
    let half = T::from_f64(0.5);
    let b0 = -psi_eff * half;
    let sig2 = sigma_v * sigma_v;

    if kt.val().abs() < 0.5 {
        const TERMS: usize = 25;
        let mut a = [Complex::zero(); TERMS];
        let mut c = [Complex::zero(); TERMS];
        let mut e = [Complex::zero(); TERMS];

        a[0] = d_prev;
        a[1] = (b0 - a[0] * kappa_eff) * tau;
        for n in 1..(TERMS - 1) {
            a[n + 1] = -a[n] * (kt / T::from_f64((n + 1) as f64));
        }

        for n in 0..(TERMS - 1) {
            let scale = tau / T::from_f64((n + 1) as f64);
            c[n + 1] = (j1 * a[n] - c[n] * kappa_eff) * scale;
            let mut sq = Complex::zero();
            for m in 0..=n {
                sq = sq + a[m] * a[n - m];
            }
            e[n + 1] = (j1 * c[n] + sq * half - e[n] * kappa_eff) * scale;
        }

        let mut d_new = Complex::zero();
        let mut integral = Complex::zero();
        for n in 0..TERMS {
            let coeff = a[n] + c[n] * sigma_v + e[n] * sig2;
            d_new = d_new + coeff;
            integral = integral + coeff / T::from_f64((n + 1) as f64);
        }
        return (d_new, integral * (kappa_theta * tau));
    }

    let k = kappa_eff;
    let inv_k = T::one() / k;
    let inv_k2 = inv_k * inv_k;
    let inv_k3 = inv_k2 * inv_k;
    let e_m = (-kt).exp();
    let e_m2 = e_m * e_m;
    let one_m_e = -(-kt).exp_m1();
    let int_e = one_m_e * inv_k;
    let int_se = (T::one() - (T::one() + kt) * e_m) * inv_k2;
    let int_s2e = (T::one() - (T::one() + kt + kt * kt * 0.5) * e_m) * (inv_k3 * 2.0);
    let int_e_m_e2 = (T::from_f64(0.5) - e_m + e_m2 * 0.5) * inv_k;

    let c0 = b0 * inv_k;
    let a0 = d_prev - c0;

    let d0_tau = c0 + a0 * e_m;
    let int_d0 = c0 * tau + a0 * int_e;

    let d1_tau = j1 * (c0 * int_e + a0 * (tau * e_m));
    let int_d1 = j1 * (c0 * (tau - int_e) * inv_k + a0 * int_se);

    let j1_sq = j1 * j1;
    let p0 = j1_sq * c0 * inv_k + c0 * c0 * half;
    let p1 = -j1_sq * c0 * inv_k + c0 * a0;
    let p2 = j1_sq * a0;
    let p3 = a0 * a0 * half;

    let d2_tau =
        p0 * int_e + p1 * (tau * e_m) + p2 * (tau * tau * e_m * 0.5) + p3 * ((e_m - e_m2) * inv_k);
    let int_d2 = p0 * ((tau - int_e) * inv_k)
        + p1 * int_se
        + p2 * (int_s2e * 0.5)
        + p3 * (int_e_m_e2 * inv_k);

    let d_new = d0_tau + d1_tau * sigma_v + d2_tau * sig2;
    let c_inc = (int_d0 + int_d1 * sigma_v + int_d2 * sig2) * kappa_theta;
    (d_new, c_inc)
}

/// Single piecewise-constant Riccati slab for one stochastic variance factor over duration `dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct HybridRiccatiSlab<T: Real> {
    pub(super) dt: f64,
    /// Effective mean reversion $\kappa_{\mathrm{eff}}(u) = \kappa + \sigma_v \mu_v(u)\bar{\Lambda}(u)/\bar{v}(u)$.
    pub(super) kappa_eff: T,
    /// Unshifted constant variance drift $\kappa \theta \ge 0$.
    pub(super) kappa_theta: T,
    /// Effective squared volatility scale $\eta_{\mathrm{eff}}(u)^2 \ge 0$.
    pub(super) eta_eff_sq: T,
    /// Effective spot-variance coupling $\rho_{\mathrm{eff}}(u)\,\eta_{\mathrm{eff}}(u)$ with $|\rho_{\mathrm{eff}}| \le 1$.
    pub(super) rho_eta_eff: T,
    /// Optional quanto linear tangent coefficient $q_{\mathrm{lin}}(u) = \eta_k(u) \bar{q}_{s_k}(u) / \bar{\Lambda}_k(u)$
    /// entering $\psi_{\mathrm{eff}} = \eta_{\mathrm{eff}}^2 (z^2 + i z) + i z \, q_{\mathrm{lin}}$ (`Quanto` mode).
    pub(super) quanto_lin: T,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct HybridSvFactor<T: Real> {
    pub(super) v_start: T,
    pub(super) kappa: T,
    pub(super) theta: T,
    pub(super) sigma_v: T,
    /// Effective time-averaged parameters for certified COS Markov cumulant bounds.
    pub(super) cumulant_heston: HestonParams<T>,
    /// Fast exact single-slab pure Heston flag (when `slabs.len() == 1` and `quanto_lin == 0`).
    pub(super) pure_single_heston: Option<HestonParams<T>>,
    pub(super) slabs: Vec<HybridRiccatiSlab<T>>,
}

impl<T: Real> HybridSvFactor<T> {
    fn ln_cf<U: Real>(
        &self,
        z: Complex<U>,
        expiry: U,
        time_scale: Option<U>,
        lift: impl Fn(T) -> U,
    ) -> Complex<U> {
        if let Some(h) = self.pure_single_heston {
            return HestonParams {
                v0: lift(h.v0),
                theta: lift(h.theta),
                kappa: lift(h.kappa),
                sigma_v: lift(h.sigma_v),
                rho: lift(h.rho),
            }
            .ln_char_func_unit_forward(z, expiry);
        }
        let i = Complex::i();
        let psi_base = z * z + i * z;
        let iz = i * z;
        let sigma_v = lift(self.sigma_v);
        let sig_abs = sigma_v.val().abs();
        let z_norm = z.re.val().hypot(z.im.val());

        let mut d: Complex<U> = Complex::zero();
        let mut c: Complex<U> = Complex::zero();
        for slab in self.slabs.iter().rev() {
            let tau_t = match time_scale {
                Some(s) => s * slab.dt,
                None => U::from_f64(slab.dt),
            };
            let kappa_eff = lift(slab.kappa_eff);
            let kappa_theta = lift(slab.kappa_theta);
            let rho_eta_eff = lift(slab.rho_eta_eff);
            let psi_eff = psi_base * lift(slab.eta_eff_sq) + iz * lift(slab.quanto_lin);
            let d_norm = d.re.val().hypot(d.im.val());
            let (d_new, c_inc) = if sig_abs == 0.0
                || (sig_abs < 1e-11 && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
                || (!self.sigma_v.has_nonzero_derivative_lanes()
                    && sig_abs <= 1e-6
                    && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
            {
                general_small_sigma_riccati_step(
                    kappa_eff,
                    kappa_theta,
                    sigma_v,
                    iz * rho_eta_eff,
                    psi_eff,
                    tau_t,
                    d,
                )
            } else {
                // ptd_riccati_forcing_step uses piece.kappa * piece.theta as the constant drift
                // multiplying int D; pass kappa = 1.0, theta = kappa_theta to avoid any
                // division by kappa_eff (preserving smoothness at kappa_eff == 0).
                let xi = Complex::from_real(kappa_eff) - iz * (rho_eta_eff * sigma_v);
                let piece = PtdHestonPiece {
                    kappa: U::one(),
                    theta: kappa_theta,
                    sigma_v,
                    rho: U::zero(),
                };
                ptd_riccati_forcing_step(&piece, tau_t, psi_eff, xi, d)
            };
            d = d_new;
            c = c + c_inc;
        }
        d * lift(self.v_start) + c
    }
}

/// Branch-cut-free unit-forward Grzelak–Oosterlee hybrid affine-Riccati characteristic function
/// $\Phi(z) = \mathbb{E}[\exp(i z \ln(F_T / F_{\mathrm{eff}}))]$ implementing
/// [`ComplexUnitLogCharFunc`], satisfying $\Phi(0) = \Phi(-i) = 1$ identically.
#[derive(Clone, Debug, PartialEq)]
pub struct CamHybridHestonCharFunc<T: Real = f64> {
    pub(super) tau: f64,
    pub(super) factors: Vec<HybridSvFactor<T>>,
    pub(super) gauss_var_addon: T,
    /// Log martingale shift $\ln\widetilde{\Phi}(-i)$ subtracted as $-i z \cdot \mathrm{quanto\_log\_shift}$
    /// in `Quanto` mode so $\Phi(0) = \Phi(-i) = 1$ holds identically.
    pub(super) quanto_log_shift: T,
    /// Passive Gaussian total variance when every SV factor has `passive_zero(sigma_v)`.
    pub(super) passive_gaussian_var: Option<T>,
}

impl<T: Real> CamHybridHestonCharFunc<T> {
    #[inline]
    pub fn tau(&self) -> f64 {
        self.tau
    }

    #[inline]
    pub fn gauss_var_addon(&self) -> T {
        self.gauss_var_addon
    }

    #[inline]
    fn expiry_scale<U: Real>(&self, expiry: U) -> Option<U> {
        (self.tau > 0. && (expiry.val() != self.tau || expiry.has_nonzero_derivative_lanes()))
            .then(|| expiry / self.tau)
    }

    // Grid selection and active pricing share the Riccati solver. The
    // scalar projection discards derivative lanes before frequency probes.
    fn ln_cf_raw<U: Real>(
        &self,
        z: Complex<U>,
        expiry: U,
        lift: impl Copy + Fn(T) -> U,
    ) -> Complex<U> {
        let scale = self.expiry_scale(expiry);
        let psi = z * z + Complex::i() * z;
        let g = lift(self.gauss_var_addon);
        let gvar = scale.map_or(g, |s| g * s);
        let mut acc = -psi * (gvar * 0.5);
        for f in &self.factors {
            acc = acc + f.ln_cf(z, expiry, scale, lift);
        }
        acc
    }

    fn centered_ln_cf<U: Real>(
        &self,
        z: Complex<U>,
        expiry: U,
        lift: impl Copy + Fn(T) -> U,
    ) -> Complex<U> {
        if expiry.val() <= 0. {
            return Complex::zero();
        }
        let raw = self.ln_cf_raw(z, expiry, lift);
        if passive_zero(self.quanto_log_shift) {
            return raw;
        }
        let shift = if self.expiry_scale(expiry).is_some() {
            self.ln_cf_raw(Complex::new(U::zero(), -U::one()), expiry, lift)
                .re
        } else {
            lift(self.quanto_log_shift)
        };
        raw - Complex::i() * z * shift
    }

    /// Evaluates the exact primal log-CF at complex frequency `z` for `expiry = self.tau`.
    pub fn eval_ln_char_func(&self, z: Complex<T>) -> Complex<T> {
        self.ln_char_func_unit_forward(z, T::from_f64(self.tau))
    }

    /// Evaluates the unit-forward characteristic function $\Phi(z)$ at `expiry = self.tau`.
    pub fn eval_char_func(&self, z: Complex<T>) -> Complex<T> {
        self.eval_ln_char_func(z).exp()
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for CamHybridHestonCharFunc<T> {
    fn has_valid_parameters(&self) -> bool {
        self.tau.is_finite()
            && self.tau >= 0.0
            && self.gauss_var_addon.all_lanes_finite()
            && self.gauss_var_addon.val() >= -1e-14
            && self.quanto_log_shift.all_lanes_finite()
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        self.passive_gaussian_var
            .or_else(|| {
                self.factors
                    .iter()
                    .all(|h| crate::cos::zero_variance(&h.cumulant_heston))
                    .then_some(self.gauss_var_addon)
            })
            .map(|v| {
                // A stretched slab changes the mean-reversion clock as well
                // as the Gaussian variance. The real log-CF at z=1 is -V/2.
                if self.expiry_scale(expiry).is_some() {
                    self.ln_cf_raw(Complex::one(), expiry, |x| x).re * (-2.)
                } else {
                    v
                }
            })
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.centered_ln_cf(z, expiry, |x| x)
    }

    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        self.centered_ln_cf(z, expiry, Real::val)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let mut c = [T::zero(); 8];
        if let Some(var) = self.gaussian_total_variance(expiry) {
            c[0] = var * (-0.5);
            c[1] = var;
            return c;
        }
        for f in &self.factors {
            let fc = f.cumulant_heston.log_return_cumulants_8(expiry);
            for k in 0..8 {
                c[k] += fc[k];
            }
        }
        let g = self
            .expiry_scale(expiry)
            .map_or(self.gauss_var_addon, |s| self.gauss_var_addon * s);
        c[0] -= g * 0.5;
        c[1] += g;
        c
    }

    fn control_variate_variance(&self, expiry: T) -> T {
        let tau = expiry.max_val(T::from_f64(1e-12));
        let mut tot = self
            .expiry_scale(tau)
            .map_or(self.gauss_var_addon, |s| self.gauss_var_addon * s);
        for f in &self.factors {
            tot += f.cumulant_heston.average_variance(tau) * tau;
        }
        (tot / tau).max_val(T::from_f64(1e-8))
    }
}

impl<T: Real> CamHybridHestonCharFunc<T> {
    // At positive maturity this is also the exact Black smile. Inverting
    // rounded wing prices can lose every bit of an otherwise known vol.
    fn passive_vol(&self) -> CamResult<Option<T>> {
        self.gaussian_total_variance(T::from_f64(self.tau))
            .map(|var| {
                cnneg(var, "passive Gaussian variance")?;
                if var.val() > 0. {
                    cfin((var / self.tau()).sqrt(), "passive Gaussian volatility")
                } else {
                    Ok(T::zero())
                }
            })
            .transpose()
    }
}

// Crossing a pole and evaluating the complex log on another branch can
// produce a finite, spurious moment. Propagate the real Riccati denominator
// through the same backward slabs as ln_cf, stopping at its first zero.
impl<T: Real> HybridSvFactor<T> {
    fn admits_moment(&self, p: f64, tau: f64) -> bool {
        let mut d = 0.;
        let sigma = self.sigma_v.val();
        let mut step = |dt: f64, kappa: f64, rho_eta: f64, eta2: f64, quanto: f64| {
            let psi = p * (quanto - (p - 1.) * eta2);
            let xi = kappa - p * rho_eta * sigma;
            // Isolate the vanishing quadratic at perfect correlation.
            let discr = kappa * kappa
                + p * sigma
                    * (sigma * (eta2 + quanto - p * (eta2 - rho_eta * rho_eta))
                        - 2. * kappa * rho_eta);
            let root = discr.abs().sqrt();
            let x = root * (dt * 0.5);
            // Common exp(-x) or 1/cosh(x) factors cancel.
            let (ch, sh) = if root == 0. {
                (1., dt * 0.5)
            } else if discr > 0. {
                (1., x.tanh() / root)
            } else if x < std::f64::consts::PI {
                (x.cos(), x.sin() / root)
            } else {
                return false;
            };
            let den = ch + (xi - sigma * sigma * d) * sh;
            if den <= 0. {
                return false;
            }
            d = (d * (ch - xi * sh) - psi * sh) / den;
            d.is_finite()
        };
        if let Some(h) = self.pure_single_heston {
            step(tau, h.kappa.val(), h.rho.val(), 1., 0.)
        } else {
            self.slabs.iter().rev().all(|s| {
                step(
                    s.dt,
                    s.kappa_eff.val(),
                    s.rho_eta_eff.val(),
                    s.eta_eff_sq.val(),
                    s.quanto_lin.val(),
                )
            })
        }
    }
}

impl<T: Real> CamHybridHestonCharFunc<T> {
    // Minimise the absolute integrand at u=0 (Andersen–Lake), holding
    // both the contour and quadrature fixed during differentiation.
    fn wing_shift(&self, lf: f64, sd: f64) -> Option<(f64, f64)> {
        let power = |q: f64| if lf <= 0. { 1. + q } else { -q };
        let score = |q: f64| {
            let p = power(q);
            if !self.factors.iter().all(|h| h.admits_moment(p, self.tau)) {
                return f64::INFINITY;
            }
            let m = self
                .primal_ln_char_func_unit_forward(Complex::new(0., -p), self.tau)
                .re;
            m + p * lf - (q * (q + 1.)).ln()
        };
        let mut q = 0_f64;
        let mut best = f64::INFINITY;
        let mut step = sd.recip();
        for _ in 0..64 {
            if step < q / 256. || step < 1e-4 || best + 2. * q.ln_1p() < -1e4 {
                break;
            }
            let up = score(q + step);
            if up < best {
                q += step;
                best = up;
                step *= 2.;
                continue;
            }
            step *= 0.5;
            if q > step {
                let down = score(q - step);
                if down < best {
                    q -= step;
                    best = down;
                }
            }
        }
        // A narrow moment strip pins the contour against a payoff pole.
        (q >= 0.1 && q * sd >= 0.04 && best.is_finite())
            .then(|| (power(q), best + (q * (q + 1.)).ln()))
    }

    fn contour_premium(
        &self,
        fwd: CamForward<T>,
        df: T,
        k: T,
        sd: f64,
        decay: f64,
        pivot: f64,
    ) -> CamResult<T> {
        let lf = ql_math::scaled_math::forward_log_ratio(fwd.spot, k, fwd.growth);
        let phase = lf.val() - pivot;
        let tilt = (std::f64::consts::PI / 12.).tan().copysign(phase);
        let otm_call = lf.val() <= 0.;
        // At perfect correlation X=log(S/F) is affine in terminal and
        // integrated variance. Both terms have the same sign here.
        if let [factor] = self.factors.as_slice()
            && let Some(h) = factor.pure_single_heston
            && h.sigma_v.val() > 0.
            && h.rho.val().abs() == 1.
        {
            let bound = (h.v0.val() + self.tau * h.kappa.val() * h.theta.val()) / h.sigma_v.val();
            let edge = super::super::apply_log_growth(
                fwd.spot.val(),
                fwd.growth.val() - h.rho.val() * bound,
            );
            if h.rho.val() == -1. && k.val() >= edge
                || h.rho.val() == 1. && 2. * h.kappa.val() >= h.sigma_v.val() && k.val() <= edge
            {
                return Ok(T::zero());
            }
        }
        let premium = if let Some((p, shift)) = self.wing_shift(lf.val(), sd) {
            // Markov bounds the entire OTM premium by D K exp(shift).
            // At this depth even the largest cash scales round to zero.
            if shift < -1e4 {
                return Ok(T::zero());
            }
            // Evaluate the OTM payoff directly, without cancelling a Black
            // control variate against a potentially much smaller premium.
            // The asymptotic phase on the tilted ray contributes damping.
            // Widen the frequency grid when even this tail decays slowly.
            let rate = decay + tilt * phase;
            let (rule, scale, tilt) = if rate < sd {
                let q = if otm_call { p - 1. } else { -p };
                let scale = (sd * rate.max(0.001 * sd)).sqrt().recip().max(q);
                (&*SLOW_RULE, scale, 0.5_f64.copysign(phase))
            } else {
                (&*LEWIS_RULE, sd.recip(), tilt)
            };
            let slope = Complex::from_f64(scale, tilt * scale);
            let mut sum = T::zero();
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = slope * T::from_f64((1. + x) / (1. - x)) - Complex::from_f64(0., p);
                let exponent = self.eval_ln_char_func(z) + Complex::i() * z * lf
                    - Complex::from_f64(shift, 0.);
                let kernel = exponent.exp() * slope / (z * (z + Complex::i()));
                sum += kernel.re * (2. * w / ((1. - x) * (1. - x)));
            }
            let weight = ScaledJetCoeff::from_log_product(-std::f64::consts::FRAC_1_PI, shift);
            T::sum_products(&[(weight, [k, df, sum])])
        } else {
            let config = OptimalContourConfig {
                tan_gamma_override: Some(tilt),
                ..Default::default()
            };
            df * try_price_optimal_contour_strip(
                self,
                fwd.level,
                &[k],
                T::zero(),
                T::zero(),
                T::from_f64(self.tau),
                otm_call,
                &config,
            )
            .map_err(|_| CrossAssetError::NonFiniteInput("hybrid contour quadrature"))?[0]
        };
        cnneg(premium, "hybrid contour premium")?;
        req(
            premium.val() <= df.val() * k.val().min(fwd.level.val()),
            CrossAssetError::NonFiniteInput("hybrid premium exceeds payoff bound"),
        )?;
        Ok(premium)
    }
}

fn from_otm<T: Real>(premium: T, gap: T, df: T, call: bool) -> T {
    if call == (gap.val() <= 0.) {
        premium
    } else if call {
        gap.mul_add(df, premium)
    } else {
        (-gap).mul_add(df, premium)
    }
}

// COS uses a fixed cash error budget. The common Lewis grid is also
// inaccurate once the strike phase oscillates faster than the CF decays.
pub(super) fn price_hybrid_strip<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    forward: impl Into<CamForward<T>>,
    df: T,
    strikes: &[T],
    is_call: impl Fn(usize) -> bool,
    config: &CertifiedCosConfig,
) -> CamResult<Vec<T>> {
    if strikes.is_empty() {
        return Ok(Vec::new());
    }
    let fwd = forward.into();
    let mut pivot = 0.;
    let mut variance = cf.gauss_var_addon.val();
    let mut decay = cf.gauss_var_addon.val().sqrt();
    for h in &cf.factors {
        let p = h.cumulant_heston;
        variance += ql_math::ou_moments::mean_reverting_average(
            p.v0.val(),
            p.theta.val(),
            p.kappa.val() * cf.tau,
        ) * cf.tau;
        if let Some((v, s, rho)) = p.primal_contour_angle_params(cf.tau) {
            decay += v / s * (1. - rho * rho).sqrt();
            pivot += v / s * rho;
        } else {
            decay = f64::INFINITY;
        }
    }
    let sd = variance.sqrt();
    let stochastic =
        cf.tau > 0. && sd > 0. && cf.gaussian_total_variance(T::from_f64(cf.tau)).is_none();
    if stochastic {
        config
            .validate()
            .map_err(|_| CrossAssetError::NonFiniteInput("invalid certified COS configuration"))?;
    }
    let mut out = vec![T::zero(); strikes.len()];
    let mut central = Vec::with_capacity(strikes.len());
    for (i, &k) in strikes.iter().enumerate() {
        let call = is_call(i);
        let lf = ql_math::scaled_math::forward_log_ratio(fwd.spot.val(), k.val(), fwd.growth.val());
        if stochastic && (lf.abs() > 2.5 * sd || sd < 1e-4 || decay < 0.6 * sd) {
            let p = cf.contour_premium(fwd, df, k, sd, decay, pivot)?;
            out[i] = cfin(from_otm(p, fwd.gap(k), df, call), "hybrid contour price")?;
        } else {
            central.push(i);
        }
    }
    if central.len() == strikes.len() {
        return Ok(price_strip_from_hybrid_cf(cf, fwd, df, strikes, &is_call, config, false)?.0);
    }
    if !central.is_empty() {
        let ks: Vec<_> = central.iter().map(|&i| strikes[i]).collect();
        let (prices, _) =
            price_strip_from_hybrid_cf(cf, fwd, df, &ks, &|i| is_call(central[i]), config, false)?;
        for (i, price) in central.into_iter().zip(prices) {
            out[i] = price;
        }
    }
    Ok(out)
}

/// Prices a strip of European options using [`crate::try_certified_cos_price_strip`] with smooth
/// passive-Gaussian exact Black76 shortcut and automatic Lewis control-variate fallback if
/// an extreme parameter point exceeds `cos_config.max_terms`.
#[allow(clippy::too_many_arguments)]
fn price_strip_from_hybrid_cf<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    forward: impl Into<CamForward<T>>,
    df: T,
    strikes: &[T],
    is_call: &dyn Fn(usize) -> bool,
    cos_config: &CertifiedCosConfig,
    strict_certified: bool,
) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
    if strikes.is_empty() {
        return Ok((Vec::new(), None));
    }
    let fwd = forward.into();
    let tau = cf.tau();
    let tau_t = T::from_f64(tau);
    let gaussian = if tau <= 0. {
        Some(T::zero())
    } else {
        cf.passive_vol()?
    };
    if let Some(vol) = gaussian {
        let prices = strikes
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                cfin(
                    fwd.black(k, vol, tau_t, df, is_call(i)),
                    "passive-Gaussian hybrid option price",
                )
            })
            .collect::<CamResult<Vec<_>>>()?;
        return Ok((prices, None));
    }

    // Scale certified tolerances by 1 / df_0 because try_certified_cos_price_strip runs undiscounted.
    let df_scale = df.val().max(1e-12);
    let scaled_cfg = CertifiedCosConfig {
        eps_trunc: cos_config.eps_trunc / df_scale,
        eps_series: cos_config.eps_series / df_scale,
        ..*cos_config
    };

    // A fixed cash tolerance can exceed the whole premium for small
    // currencies. Work in units of the largest level, then restore both
    // prices and bounds. Strict mode can still use the original cash budget.
    let unit = strikes
        .iter()
        .fold(fwd.level.val(), |a, k| a.max(k.val()))
        .min(1.);
    let run_cos = |forward, ks: &[T]| {
        try_certified_cos_by_side(
            cf,
            forward,
            ks,
            T::zero(),
            T::zero(),
            tau_t,
            is_call,
            &scaled_cfg,
        )
    };
    let result = if unit < 1. {
        let scaled = TapeScope::rollback_on_err(|| {
            let norm = |x| ql_math::scaled_math::mul_ratio(T::one(), x, T::from_f64(unit));
            let ks: Vec<_> = strikes.iter().copied().map(norm).collect();
            let (mut prices, mut diag) = run_cos(norm(fwd.level), &ks)?;
            for p in &mut prices {
                *p = *p * unit;
            }
            diag.certified_trunc_error *= unit;
            diag.certified_series_error *= unit;
            Ok((prices, diag))
        });
        if strict_certified && matches!(scaled, Err(ModelsError::CertifiedBoundExceeded { .. })) {
            run_cos(fwd.level, strikes)
        } else {
            scaled
        }
    } else {
        run_cos(fwd.level, strikes)
    };
    match result {
        Ok((undisc, diag)) => {
            let out = undisc
                .into_iter()
                .map(|p| cfin(df * p, "certified COS hybrid option price"))
                .collect::<CamResult<Vec<_>>>()?;
            Ok((out, Some(diag)))
        }
        Err(ModelsError::CertifiedBoundExceeded { .. }) if !strict_certified => {
            // Smooth Lewis / Andersen–Piterbarg control-variate quadrature fallback.
            let prices = price_strip_lewis_cv(cf, fwd, df, strikes, is_call)?;
            Ok((prices, None))
        }
        Err(_) => Err(CrossAssetError::NonFiniteInput(
            "certified COS hybrid pricing failed or exceeded max_terms",
        )),
    }
}

/// Andersen–Piterbarg / Lewis control-variate Gauss–Legendre strip pricer along `z = u - i/2`.
fn price_strip_lewis_cv<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    fwd: CamForward<T>,
    df: T,
    strikes: &[T],
    is_call: &dyn Fn(usize) -> bool,
) -> CamResult<Vec<T>> {
    let tau = cf.tau();
    let tau_t = T::from_f64(tau);
    let mean_var = (cf.control_variate_variance(tau_t) * tau_t).max_val(T::from_f64(1e-12));
    let bs_vol = (mean_var / tau_t).sqrt();
    let rule = &*LEWIS_RULE;
    let scale = 12.0 / mean_var.val().sqrt().max(0.05);

    // Precompute frequency evaluations shared across all strikes.
    let mut nodes_eval = Vec::with_capacity(rule.nodes().len());
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        let one_minus = 1.0 - node;
        if one_minus <= 1e-15 {
            continue;
        }
        let u_val = scale * (1.0 + node) / one_minus;
        let jac = 2.0 * scale / (one_minus * one_minus);
        let u = T::from_f64(u_val);
        let z = Complex::new(u, T::from_f64(-0.5));
        let u2_qtr = u_val * u_val + 0.25;
        let phi_bs = (-mean_var * (0.5 * u2_qtr)).exp();
        let phi_hyb = cf.eval_char_func(z);
        let diff = Complex::from_real(phi_bs) - phi_hyb;
        let coeff = diff * T::from_f64(weight * jac / u2_qtr);
        nodes_eval.push((u, coeff));
    }

    let mut out = Vec::with_capacity(strikes.len());
    for (i, &k) in strikes.iter().enumerate() {
        let bs = fwd.black(k, bs_vol, tau_t, df, is_call(i));
        let log_fk = ql_math::scaled_math::forward_log_ratio(fwd.spot, k, fwd.growth);
        let mut integral = T::zero();
        for &(u, coeff) in &nodes_eval {
            let phase = Complex::new(T::zero(), u * log_fk).exp();
            integral += (phase * coeff).re;
        }
        // Both payoff sides have the same characteristic-function correction.
        let price =
            bs + fwd.level.sqrt() * k.sqrt() * df * (integral * std::f64::consts::FRAC_1_PI);
        out.push(cfin(price, "Lewis CV hybrid option price")?);
    }
    Ok(out)
}

fn implied_strip<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    fwd: CamForward<T>,
    df: T,
    strikes: &[T],
    config: &CertifiedCosConfig,
    reason: &'static str,
) -> CamResult<Vec<T>> {
    if let Some(vol) = cf.passive_vol()? {
        return Ok(vec![vol; strikes.len()]);
    }
    let call = |i: usize| {
        ql_math::scaled_math::forward_gap(
            fwd.spot.val(),
            strikes[i].val(),
            fwd.growth.val(),
            fwd.level.val(),
        ) <= 0.
    };
    let prices = price_hybrid_strip(cf, fwd, df, strikes, call, config)?;
    prices
        .into_iter()
        .enumerate()
        .map(|(i, pv)| implied_hybrid_vol(fwd, df, strikes[i], cf.tau(), pv, call(i), reason))
        .collect()
}

fn implied_hybrid_vol<T: Real>(
    fwd: CamForward<T>,
    df: T,
    k: T,
    tau: f64,
    pv: T,
    call: bool,
    reason: &'static str,
) -> CamResult<T> {
    let vol =
        implied_black_with_difference(fwd.level, k, fwd.gap(k), T::from_f64(tau), pv / df, call)
            .map_err(|_| CrossAssetError::CalibrationFailed { step: 0, reason })?;
    cfin(vol, "hybrid smile implied vol")
}

/// Builds subdivision panels on `[t0, expiry]` respecting `knots` with target panel count `n_target`.
pub(super) fn build_slab_panels(
    t0: f64,
    expiry: f64,
    knots: &[f64],
    n_target: usize,
) -> Vec<(f64, f64)> {
    if expiry <= t0 {
        return Vec::new();
    }
    let target_step = (expiry - t0) / n_target.max(1) as f64;
    let mut panels = Vec::with_capacity(n_target + knots.len() + 1);
    super::super::for_each_panel(
        t0,
        expiry,
        knots,
        |span| ((span / target_step).ceil() as usize).clamp(1, 32),
        |a, b| panels.push((a, b)),
    );
    panels
}

/// Builds a single-SV hybrid characteristic function over `[t0, expiry]` from panel callbacks
/// providing `(eta(u), v_g(u), b_gx(u), b_gv(u), mu_v(u), q_s(u))` where:
/// - `eta(u)`: SV volatility scale $\eta(u) \ge 0$,
/// - `v_g(u)`: residual Gaussian variance density $\langle dM_{\mathrm{G}}, dM_{\mathrm{G}}\rangle/dt \ge 0$,
/// - `b_gx(u)`: Gaussian–spot covariance density $\langle dM_{\mathrm{G}}, dW_y\rangle/dt$,
/// - `b_gv(u)`: Gaussian–variance covariance density $\langle dM_{\mathrm{G}}, dW_v\rangle/dt$,
/// - `mu_v(u)`: variance $\mathbb{Q}^T$ Girsanov drift factor entering $-\sigma_v\mu_v(u)\sqrt{v}$,
/// - `q_s(u)`: optional `Quanto` drift factor entering $-\eta(u) q_s(u)\sqrt{v}$ (zero for FX/Native/Composite).
#[allow(clippy::too_many_arguments)]
fn build_single_sv_hybrid_cf<T: Real>(
    t0: f64,
    expiry: f64,
    v_start: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho_yv: T,
    knots: &[f64],
    is_pure_constant_heston: bool,
    has_quanto_drift: bool,
    hw: Option<HwProjection<T>>,
    mut eval_at: impl FnMut(IntegrationNode) -> (T, T, T, T, T, T),
) -> CamResult<(CamHybridHestonCharFunc<T>, T)> {
    let tau = expiry - t0;
    if tau <= 0.0 {
        return Ok((
            CamHybridHestonCharFunc {
                tau: 0.0,
                factors: Vec::new(),
                gauss_var_addon: T::zero(),
                quanto_log_shift: T::zero(),
                passive_gaussian_var: Some(T::zero()),
            },
            T::zero(),
        ));
    }

    if is_pure_constant_heston && !has_quanto_drift {
        let hp = HestonParams {
            v0: v_start,
            kappa,
            theta,
            sigma_v,
            rho: rho_yv,
        };
        let passive_gaussian_var = if passive_zero(sigma_v) {
            let tau_t = T::from_f64(tau);
            Some((hp.average_variance(tau_t) * tau_t).max_val(T::zero()))
        } else {
            None
        };
        let factor = HybridSvFactor {
            v_start,
            kappa,
            theta,
            sigma_v,
            cumulant_heston: hp,
            pure_single_heston: Some(hp),
            slabs: Vec::new(),
        };
        return Ok((
            CamHybridHestonCharFunc {
                tau,
                factors: vec![factor],
                gauss_var_addon: T::zero(),
                quanto_log_shift: T::zero(),
                passive_gaussian_var,
            },
            T::zero(),
        ));
    }

    let panels = build_slab_panels(t0, expiry, knots, DEFAULT_SLABS);
    let slab_avgs = panels.into_iter().map(|(a, b)| {
        let dt = b - a;

        let pts = GL4_X.map(|qx| eval_at(IntegrationNode::new(a, b, qx)));
        SingleSvSlabAvg::new(dt, (a - t0) + dt * 0.5, hw.map(|h| h.moments(a, b)), pts)
    });

    Ok(assemble_single_sv_slabs(
        tau,
        v_start,
        kappa,
        theta,
        sigma_v,
        rho_yv,
        has_quanto_drift,
        true,
        slab_avgs,
    ))
}

// =============================================================================
// 2. Analytic Cross-Currency LGM FX Heston Engine (`AnalyticCcLgmFxHestonEngine`)
// =============================================================================

/// Analytical Grzelak–Oosterlee hybrid European FX option engine under coupled domestic `LGM1F`,
/// foreign `LGM1F`, and Heston stochastic FX volatility (`FxHestonComponent`).
///
/// Reduces to `< 1e-11` vs [`CosHestonEngine`](crate::CosHestonEngine) as $\alpha_0, \alpha_c \to 0$
/// and to `< 1e-11` vs [`AnalyticCcLgmFxOptionEngine`](crate::cross_asset_model::AnalyticCcLgmFxOptionEngine)
/// as $\sigma_v \to 0$ with $v_0 = \theta = \sigma^2$.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCcLgmFxHestonEngine<'a, T: Real = f64> {
    pub ir_dom: &'a IrLgm1fParametrization<T>,
    pub ir_for: &'a IrLgm1fParametrization<T>,
    pub fx: &'a FxHestonComponent<T>,
    pub rho_dom_for: T,
    pub rho_dom_fx: T,
    pub rho_for_fx: T,
    pub rho_fx_var: T,
    pub rho_dom_var: T,
    pub rho_for_var: T,
    pub cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> AnalyticCcLgmFxHestonEngine<'a, T> {
    /// Constructs a validated coupled domestic-LGM / foreign-LGM / FX-Heston option engine
    /// checking PSD correlation over `(z_0, z_c, x_j, v_fx_j)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        ir_dom: &'a IrLgm1fParametrization<T>,
        ir_for: &'a IrLgm1fParametrization<T>,
        fx: &'a FxHestonComponent<T>,
        rho_dom_for: T,
        rho_dom_fx: T,
        rho_for_fx: T,
        rho_fx_var: T,
        rho_dom_var: T,
        rho_for_var: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let o = T::one();
            let corr4 = vec![
                vec![o, rho_dom_for, rho_dom_fx, rho_dom_var],
                vec![rho_dom_for, o, rho_for_fx, rho_for_var],
                vec![rho_dom_fx, rho_for_fx, o, rho_fx_var],
                vec![rho_dom_var, rho_for_var, rho_fx_var, o],
            ];
            validate_correlation_matrix(&corr4, 4)?;
            Ok(Self {
                ir_dom,
                ir_for,
                fx,
                rho_dom_for,
                rho_dom_fx,
                rho_for_fx,
                rho_fx_var,
                rho_dom_var,
                rho_for_var,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    /// Extracts the coupled FX-Heston engine for foreign FX index `fx_idx` from a [`CrossAssetHestonModel`].
    pub fn from_model(model: &'a CrossAssetHestonModel<T>, fx_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            let fx =
                model.fx[fx_idx]
                    .as_heston()
                    .ok_or(CrossAssetError::ComponentCountMismatch(
                        "AnalyticCcLgmFxHestonEngine requires fx[fx_idx] to be FxHestonComponent",
                    ))?;
            let ccy = fx_idx + 1;
            let f0 = model.ir_factor_idx(0);
            let fc = model.ir_factor_idx(ccy);
            let fx_f = model.fx_spot_factor_idx(fx_idx);
            let fv_f = model.fx_var_factor_idx(fx_idx).unwrap();
            Ok(Self {
                ir_dom: &model.ir[0],
                ir_for: &model.ir[ccy],
                fx,
                rho_dom_for: model.corr[f0][fc],
                rho_dom_fx: model.corr[f0][fx_f],
                rho_for_fx: model.corr[fc][fx_f],
                rho_fx_var: model.corr[fx_f][fv_f],
                rho_dom_var: model.corr[f0][fv_f],
                rho_for_var: model.corr[fc][fv_f],
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub(super) fn from_validated_model(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        cos_config: CertifiedCosConfig,
    ) -> Self {
        let fx = model.fx[fx_idx]
            .as_heston()
            .expect("validated FxHestonComponent");
        let ccy = fx_idx + 1;
        let f0 = model.ir_factor_idx(0);
        let fc = model.ir_factor_idx(ccy);
        let fx_f = model.fx_spot_factor_idx(fx_idx);
        let fv_f = model.fx_var_factor_idx(fx_idx).unwrap();
        Self {
            ir_dom: &model.ir[0],
            ir_for: &model.ir[ccy],
            fx,
            rho_dom_for: model.corr[f0][fc],
            rho_dom_fx: model.corr[f0][fx_f],
            rho_for_fx: model.corr[fc][fx_f],
            rho_fx_var: model.corr[fx_f][fv_f],
            rho_dom_var: model.corr[f0][fv_f],
            rho_for_var: model.corr[fc][fv_f],
            cos_config,
        }
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    /// Builds the conditional unit-forward Grzelak–Oosterlee hybrid characteristic function
    /// over `[t0, expiry]` starting from conditional FX variance `v_t0 >= 0`.
    pub fn hybrid_char_func(
        &self,
        t0: f64,
        expiry: f64,
        v_t0: T,
    ) -> CamResult<CamHybridHestonCharFunc<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "FX Heston requires 0 <= t0 <= expiry")?;
            cnneg(v_t0, "conditional FX variance v_t0 >= 0")?;

            let ir_zero = self.ir_dom.is_passive_zero_on(t0, expiry)
                && self.ir_for.is_passive_zero_on(t0, expiry);
            let is_pure = ir_zero && self.fx.has_unit_vol_scale();

            let knots = merge_sorted_knots(
                &merge_sorted_knots(self.ir_dom.knot_times(), self.ir_for.knot_times()),
                self.fx.knot_times(),
            );
            let dom_loading = self.ir_dom.bond_loading(expiry);
            let c_loading = self.ir_for.bond_loading(expiry);

            let (cf, _) = build_single_sv_hybrid_cf(
                t0,
                expiry,
                v_t0,
                self.fx.kappa(),
                self.fx.theta(),
                self.fx.sigma_v(),
                self.rho_fx_var,
                &knots,
                is_pure,
                false,
                HwProjection::fx(
                    (self.ir_dom, self.rho_dom_fx, self.rho_dom_var),
                    (self.ir_for, self.rho_for_fx, self.rho_for_var),
                    self.rho_dom_for,
                    t0,
                    expiry,
                ),
                |node| {
                    let u = node.time;
                    let g0 = dom_loading(node);
                    let gc = c_loading(node);
                    let vg =
                        fx_residual(g0, gc, self.rho_dom_for, self.rho_dom_fx, self.rho_for_fx);
                    let bgx = self.rho_dom_fx * g0 - self.rho_for_fx * gc;
                    let bgv = self.rho_dom_var * g0 - self.rho_for_var * gc;
                    let muv = self.rho_dom_var * g0;
                    (self.fx.vol_scale(u), vg, bgx, bgv, muv, T::zero())
                },
            )?;
            Ok(cf)
        })
    }

    /// Evaluates the unit-forward characteristic function $\Phi(z; t_0, T)$ at complex frequency `z`.
    pub fn char_func_unit_forward(
        &self,
        z: Complex<T>,
        t0: f64,
        expiry: f64,
        v_t0: T,
    ) -> CamResult<Complex<T>> {
        TapeScope::rollback_on_err(|| {
            cfin(z.re, "CF frequency z.re")?;
            cfin(z.im, "CF frequency z.im")?;
            let cf = self.hybrid_char_func(t0, expiry, v_t0)?;
            let out = cf.eval_char_func(z);
            cfin(out.re, "FX Heston CF re")?;
            cfin(out.im, "FX Heston CF im")?;
            Ok(out)
        })
    }

    /// Conditional domestic-currency present value strip for European FX options at horizon `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_strip_conditional(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t0: f64,
        expiry: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "FX Heston option requires 0 <= t0 <= expiry",
            )?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            for &k in strikes {
                cpos(k, "FX option strike > 0")?;
            }
            let (fwd, pd) = conditional_fx_forward(
                (self.ir_dom, dom_curve, z_dom),
                (self.ir_for, for_curve, z_for),
                t0,
                expiry,
                self.fx.spot0(),
                log_fx_spot,
            )?;
            let cf = self.hybrid_char_func(t0, expiry, v_fx)?;
            price_hybrid_strip(&cf, fwd, pd, strikes, |_| is_call, &self.cos_config)
        })
    }

    /// Conditional domestic-currency present value of a single European FX option at horizon `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t0: f64,
        expiry: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.price_strip_conditional(
            dom_curve,
            for_curve,
            t0,
            expiry,
            z_dom,
            z_for,
            log_fx_spot,
            v_fx,
            &[strike],
            is_call,
        )?[0])
    }

    /// Domestic-currency present value strip at $t_0 = 0$.
    pub fn price_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.price_strip_conditional(
                dom_curve,
                for_curve,
                0.0,
                expiry,
                T::zero(),
                T::zero(),
                self.fx.spot0().ln(),
                self.fx.v0(),
                strikes,
                is_call,
            )
        })
    }

    /// Certified COS strip pricing at $t_0 = 0$ returning prices and [`CertifiedCosDiagnostics`].
    pub fn price_strip_certified_cos(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, expiry, false, "FX Heston option requires expiry >= 0")?;
            for &k in strikes {
                cpos(k, "FX option strike > 0")?;
            }
            let (fwd, pd) = conditional_fx_forward(
                (self.ir_dom, dom_curve, T::zero()),
                (self.ir_for, for_curve, T::zero()),
                0.,
                expiry,
                self.fx.spot0(),
                self.fx.spot0().ln(),
            )?;
            let cf = self.hybrid_char_func(0.0, expiry, self.fx.v0())?;
            price_strip_from_hybrid_cf(&cf, fwd, pd, strikes, &|_| is_call, &self.cos_config, true)
        })
    }

    /// Domestic-currency present value of a single European FX option at $t_0 = 0$.
    pub fn price(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.price_strip(dom_curve, for_curve, expiry, &[strike], is_call)?[0])
    }

    /// Black76 implied volatility at $t_0 = 0$ for `strike` and `expiry > 0`.
    pub fn implied_black_vol(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strike: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, expiry, true, "FX implied vol requires expiry > 0")?;
            cpos(strike, "FX strike > 0")?;
            let (fwd, pd) = conditional_fx_forward(
                (self.ir_dom, dom_curve, T::zero()),
                (self.ir_for, for_curve, T::zero()),
                0.,
                expiry,
                self.fx.spot0(),
                self.fx.spot0().ln(),
            )?;
            let cf = self.hybrid_char_func(0., expiry, self.fx.v0())?;
            Ok(implied_strip(
                &cf,
                fwd,
                pd,
                &[strike],
                &self.cos_config,
                "FX Heston implied Black vol inversion failed",
            )?[0])
        })
    }
}

// =============================================================================
// 3. Analytic Cross-Asset LGM Equity Heston Engine (`AnalyticCrossAssetLgmEqHestonEngine`)
// =============================================================================

/// Complete valuation breakdown returned by [`AnalyticCrossAssetLgmEqHestonEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossAssetLgmEqHestonValuation<T: Real = f64> {
    pub price: T,
    pub effective_forward: T,
    pub discount_factor: T,
    pub implied_vol: T,
    pub quanto_adjustment: T,
}

/// Analytical Grzelak–Oosterlee hybrid European equity option engine under
/// [`CrossAssetHestonModel`], supporting `Native`, `Composite`, and `Quanto` settlement modes
/// (including foreign equities quantoed or composited against either [`FxBsComponent`](super::super::FxBsComponent)
/// or [`FxHestonComponent`]).
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCrossAssetLgmEqHestonEngine<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
    cos_config: CertifiedCosConfig,
}

type EquitySetup<T> = (CamHybridHestonCharFunc<T>, CamForward<T>, T, T, T);

impl<'a, T: Real> AnalyticCrossAssetLgmEqHestonEngine<'a, T> {
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            req(
                model.eq[eq_idx].is_heston(),
                CrossAssetError::ComponentCountMismatch(
                    "AnalyticCrossAssetLgmEqHestonEngine requires eq[eq_idx] to be EqHestonComponent",
                ),
            )?;
            req(
                settlement_ccy_idx < model.num_currencies(),
                CrossAssetError::InvalidCurrencyIndex {
                    index: settlement_ccy_idx,
                    count: model.num_currencies(),
                },
            )?;
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_native(model: &'a CrossAssetHestonModel<T>, eq_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            let c = model.eq[eq_idx].currency_idx();
            Self::try_new(model, eq_idx, c)
        })
    }

    pub(super) fn from_validated(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
        cos_config: CertifiedCosConfig,
    ) -> Self {
        Self {
            model,
            eq_idx,
            settlement_ccy_idx,
            cos_config,
        }
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn model(&self) -> &'a CrossAssetHestonModel<T> {
        self.model
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn equity_ccy_idx(&self) -> usize {
        self.model.eq[self.eq_idx].currency_idx()
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }

    pub(super) fn eq_heston(&self) -> &'a EqHestonComponent<T> {
        self.model.eq[self.eq_idx]
            .as_heston()
            .expect("validated EqHestonComponent")
    }

    /// Evaluates the FX volatility proxy $\bar{\sigma}_{\mathrm{FX}, j}(u)$ under $\mathbb{Q}^{T, d}$
    /// (exact $\sigma_{\mathrm{FX}, j}(u)$ for `Bs`; Grzelak–Oosterlee $\eta_j(u)\bar{\Lambda}_j(u)$
    /// for `Heston`), including the exact foreign-settlement $\mathbb{Q}^{B_0}\to\mathbb{Q}^{B_d}\to\mathbb{Q}^{T,d}$
    /// Girsanov variance shift, plus optional `(kappa_eff_fx, sigma_v_fx, f_v_fx, eta_fx(u))` for SV pair covariance.
    pub(super) fn fx_vol_proxy_at(
        &self,
        fx_idx: usize,
        t0: f64,
        gd: T,
        node: IntegrationNode,
        state: &[T],
        go_cache: &[(usize, (T, T, T))],
    ) -> (T, Option<(T, T, usize, T)>) {
        let u = node.time;
        match &self.model.fx[fx_idx] {
            CamFxComponent::Bs(bs) => (bs.sigma(u), None),
            CamFxComponent::Heston(fh) => {
                let v_fx0 = state[self.model.fx_var_state_idx(fx_idx).unwrap()];
                let tau_u = node.since(t0);
                let d = self.settlement_ccy_idx;
                let f_vf = self.model.fx_var_factor_idx(fx_idx).unwrap();
                let eta_f = fh.vol_scale(u);
                let rho_zd_vf = self.model.corr[self.model.ir_factor_idx(d)][f_vf];

                if d > 0 && fx_idx == d - 1 {
                    // Self-FX leg under Q^{B_d}: exact affine reversion shift
                    // kappa_for = kappa - rho_{x,v} * sigma_v * eta_f, constant drift kappa * theta.
                    let f_xd = self.model.fx_spot_factor_idx(fx_idx);
                    let rho_xv = self.model.corr[f_xd][f_vf];
                    let kappa_for = fh.kappa() - rho_xv * fh.sigma_v() * eta_f;
                    let (_, lam0) = cir_mean_and_go_sqrt_v_general(
                        v_fx0,
                        kappa_for,
                        fh.kappa() * fh.theta(),
                        fh.sigma_v(),
                        None,
                        tau_u,
                    );
                    let lam = if tau_u > 0.0
                        && (rho_zd_vf.val() != 0.0 || rho_zd_vf.has_nonzero_derivative_lanes())
                        && (fh.sigma_v().val() != 0.0
                            || fh.sigma_v().has_nonzero_derivative_lanes())
                    {
                        let shift = -fh.sigma_v()
                            * rho_zd_vf
                            * gd
                            * lam0
                            * (decay_ratio_exact(kappa_for * tau_u) * tau_u);
                        let l2 = lam0 * lam0 + shift;
                        if l2.val() > 1e-18 { l2.sqrt() } else { lam0 }
                    } else {
                        lam0
                    };
                    (eta_f * lam, Some((kappa_for, fh.sigma_v(), f_vf, eta_f)))
                } else {
                    let abc = go_cache
                        .iter()
                        .find(|&&(j, _)| j == fx_idx)
                        .map(|&(_, abc)| abc)
                        .unwrap_or_else(|| {
                            grzelak_oosterlee_sqrt_v_params(
                                v_fx0,
                                fh.kappa(),
                                fh.theta(),
                                fh.sigma_v(),
                            )
                        });
                    let lam0 = eval_go_sqrt_v_exact(
                        v_fx0,
                        fh.kappa(),
                        fh.theta(),
                        fh.sigma_v(),
                        abc,
                        tau_u,
                    );
                    let mut muv = rho_zd_vf * gd;
                    if d > 0 {
                        let fx_d = d - 1;
                        let f_xd = self.model.fx_spot_factor_idx(fx_d);
                        let (sig_fx_d, _) =
                            self.fx_vol_proxy_at(fx_d, t0, gd, node, state, go_cache);
                        muv -= self.model.corr[f_xd][f_vf] * sig_fx_d;
                    }
                    let lam = if tau_u > 0.0
                        && (muv.val() != 0.0 || muv.has_nonzero_derivative_lanes())
                        && (fh.sigma_v().val() != 0.0
                            || fh.sigma_v().has_nonzero_derivative_lanes())
                    {
                        let shift = -fh.sigma_v()
                            * muv
                            * lam0
                            * (decay_ratio_exact(fh.kappa() * tau_u) * tau_u);
                        let l2 = lam0 * lam0 + shift;
                        if l2.val() > 1e-18 { l2.sqrt() } else { lam0 }
                    } else {
                        lam0
                    };
                    (eta_f * lam, Some((fh.kappa(), fh.sigma_v(), f_vf, eta_f)))
                }
            }
        }
    }

    /// Builds the conditional unit-forward Grzelak–Oosterlee hybrid characteristic function and
    /// multiplicative quanto forward adjustment $Q_{\mathrm{adj}}$ over `[t0, expiry]`.
    pub fn hybrid_char_func(
        &self,
        t0: f64,
        expiry: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(CamHybridHestonCharFunc<T>, T)> {
        TapeScope::rollback_on_err(|| {
            let (cf, log_q) = self.hybrid_log_quanto(t0, expiry, state, mode)?;
            Ok((cf, cpos(log_q.exp(), "quanto adj > 0")?))
        })
    }

    fn hybrid_log_quanto(
        &self,
        t0: f64,
        expiry: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(CamHybridHestonCharFunc<T>, T)> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "EQ Heston requires 0 <= t0 <= expiry")?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            if let CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } = mode {
                cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
            }

            let eq = self.eq_heston();
            let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
            let f_s = self.model.eq_spot_factor_idx(self.eq_idx);
            let f_v = self.model.eq_var_factor_idx(self.eq_idx).unwrap();
            let v_eq_0 = cnneg(state[f_v], "conditional EQ variance >= 0")?;
            let rho_sv = self.model.corr[f_s][f_v];

            if expiry <= t0 {
                return Ok((
                    CamHybridHestonCharFunc {
                        tau: 0.0,
                        factors: Vec::new(),
                        gauss_var_addon: T::zero(),
                        quanto_log_shift: T::zero(),
                        passive_gaussian_var: Some(T::zero()),
                    },
                    T::zero(),
                ));
            }

            let knots = self.model.collect_all_knots();

            // Precompute GO square-root params for any active Heston FX legs.
            let mut fx_go_cache = Vec::new();
            for &ccy in &[c, d] {
                if ccy > 0 {
                    let fx_idx = ccy - 1;
                    if let CamFxComponent::Heston(fh) = &self.model.fx[fx_idx] {
                        let v_fx0 = cnneg(
                            state[self.model.fx_var_state_idx(fx_idx).unwrap()],
                            "conditional FX variance >= 0",
                        )?;
                        if !fx_go_cache.iter().any(|&(j, _)| j == fx_idx) {
                            fx_go_cache.push((
                                fx_idx,
                                grzelak_oosterlee_sqrt_v_params(
                                    v_fx0,
                                    fh.kappa(),
                                    fh.theta(),
                                    fh.sigma_v(),
                                ),
                            ));
                        }
                    }
                }
            }

            match mode {
                CrossAssetLgmEqPayoffMode::Native => {
                    let ir_c = &self.model.ir[c];
                    let ir_zero = ir_c.is_passive_zero_on(t0, expiry);
                    let is_pure = ir_zero && eq.has_unit_vol_scale();
                    let c_loading = ir_c.bond_loading(expiry);
                    let f_zc = self.model.ir_factor_idx(c);
                    let rho_zc_s = self.model.corr[f_zc][f_s];
                    let rho_zc_v = self.model.corr[f_zc][f_v];

                    let (cf, _) = build_single_sv_hybrid_cf(
                        t0,
                        expiry,
                        v_eq_0,
                        eq.kappa(),
                        eq.theta(),
                        eq.sigma_v(),
                        rho_sv,
                        &knots,
                        is_pure,
                        false,
                        HwProjection::equity(ir_c, rho_zc_s, rho_zc_v, t0, expiry),
                        |node| {
                            let u = node.time;
                            let gc = c_loading(node);
                            (
                                eq.vol_scale(u),
                                gc * gc * (T::one() - rho_zc_s) * (T::one() + rho_zc_s),
                                rho_zc_s * gc,
                                rho_zc_v * gc,
                                rho_zc_v * gc,
                                T::zero(),
                            )
                        },
                    )?;
                    Ok((cf, T::zero()))
                }

                CrossAssetLgmEqPayoffMode::Quanto { .. } => {
                    if c == d {
                        return self.hybrid_log_quanto(
                            t0,
                            expiry,
                            state,
                            CrossAssetLgmEqPayoffMode::Native,
                        );
                    }
                    let ir_c = &self.model.ir[c];
                    let ir_d = &self.model.ir[d];
                    let c_loading = ir_c.bond_loading(expiry);
                    let d_loading = ir_d.bond_loading(expiry);
                    let f_zc = self.model.ir_factor_idx(c);
                    let f_zd = self.model.ir_factor_idx(d);
                    let rho_zc_s = self.model.corr[f_zc][f_s];
                    let rho_zc_v = self.model.corr[f_zc][f_v];
                    let rho_zd_v = self.model.corr[f_zd][f_v];
                    let rho_zd_s = self.model.corr[f_zd][f_s];
                    let rho_zc_zd = self.model.corr[f_zc][f_zd];

                    // Deterministic IR-to-FX quanto drift integral -int g_c(u) * q_{z_c}(u) du
                    // and SV covariance correction for Cov(sqrt(v_eq), sqrt(v_fx)):
                    let rate = self.model.max_rate_scale();
                    let extra_quanto_log =
                        integrate_piecewise_1d(t0, expiry, &knots, rate, |node| {
                            let u = node.time;
                            let gc = c_loading(node);
                            let gd = d_loading(node);
                            let mut q_zc = rho_zc_zd * gd - gc;
                            let mut cov_term = T::zero();
                            let tau_u = node.since(t0);
                            if c > 0 {
                                let fx_c = c - 1;
                                let f_xc = self.model.fx_spot_factor_idx(fx_c);
                                let (sig_fx, sv_info) =
                                    self.fx_vol_proxy_at(fx_c, t0, gd, node, state, &fx_go_cache);
                                q_zc += self.model.corr[f_zc][f_xc] * sig_fx;
                                if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                    let rho_vv = self.model.corr[f_v][f_vf];
                                    cov_term += self.model.corr[f_s][f_xc]
                                        * eq.vol_scale(u)
                                        * eta_f
                                        * sqrt_v_pair_covariance(
                                            eq.kappa(),
                                            eq.sigma_v(),
                                            kf,
                                            svf,
                                            rho_vv,
                                            tau_u,
                                        );
                                }
                            }
                            if d > 0 {
                                let fx_d = d - 1;
                                let f_xd = self.model.fx_spot_factor_idx(fx_d);
                                let (sig_fx, sv_info) =
                                    self.fx_vol_proxy_at(fx_d, t0, gd, node, state, &fx_go_cache);
                                q_zc -= self.model.corr[f_zc][f_xd] * sig_fx;
                                if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                    let rho_vv = self.model.corr[f_v][f_vf];
                                    cov_term -= self.model.corr[f_s][f_xd]
                                        * eq.vol_scale(u)
                                        * eta_f
                                        * sqrt_v_pair_covariance(
                                            eq.kappa(),
                                            eq.sigma_v(),
                                            kf,
                                            svf,
                                            rho_vv,
                                            tau_u,
                                        );
                                }
                            }
                            -(gc * q_zc + cov_term)
                        });

                    let (cf, sv_quanto_log) = build_single_sv_hybrid_cf(
                        t0,
                        expiry,
                        v_eq_0,
                        eq.kappa(),
                        eq.theta(),
                        eq.sigma_v(),
                        rho_sv,
                        &knots,
                        false,
                        true,
                        None,
                        |node| {
                            let u = node.time;
                            let gc = c_loading(node);
                            let gd = d_loading(node);
                            let mut q_s = rho_zd_s * gd - rho_zc_s * gc;
                            let mut mu_v = rho_zd_v * gd;
                            if c > 0 {
                                let fx_c = c - 1;
                                let f_xc = self.model.fx_spot_factor_idx(fx_c);
                                let (sig_fx, _) =
                                    self.fx_vol_proxy_at(fx_c, t0, gd, node, state, &fx_go_cache);
                                q_s += self.model.corr[f_s][f_xc] * sig_fx;
                                mu_v += self.model.corr[f_v][f_xc] * sig_fx;
                            }
                            if d > 0 {
                                let fx_d = d - 1;
                                let f_xd = self.model.fx_spot_factor_idx(fx_d);
                                let (sig_fx, _) =
                                    self.fx_vol_proxy_at(fx_d, t0, gd, node, state, &fx_go_cache);
                                q_s -= self.model.corr[f_s][f_xd] * sig_fx;
                                mu_v -= self.model.corr[f_v][f_xd] * sig_fx;
                            }
                            (
                                eq.vol_scale(u),
                                gc * gc * (T::one() - rho_zc_s) * (T::one() + rho_zc_s),
                                rho_zc_s * gc,
                                rho_zc_v * gc,
                                mu_v,
                                q_s,
                            )
                        },
                    )?;
                    Ok((cf, sv_quanto_log + extra_quanto_log))
                }

                CrossAssetLgmEqPayoffMode::Composite => {
                    if c == d {
                        return self.hybrid_log_quanto(
                            t0,
                            expiry,
                            state,
                            CrossAssetLgmEqPayoffMode::Native,
                        );
                    }
                    let has_heston_fx_c = c > 0 && self.model.fx[c - 1].is_heston();
                    let has_heston_fx_d = d > 0 && self.model.fx[d - 1].is_heston();
                    if !has_heston_fx_c && !has_heston_fx_d {
                        // Single-SV Composite (EqHeston + Bs FX + LGM1F settlement IR):
                        let ir_d = &self.model.ir[d];
                        let d_loading = ir_d.bond_loading(expiry);
                        let (cf, _) = build_single_sv_hybrid_cf(
                            t0,
                            expiry,
                            v_eq_0,
                            eq.kappa(),
                            eq.theta(),
                            eq.sigma_v(),
                            rho_sv,
                            &knots,
                            false,
                            false,
                            None,
                            |node| {
                                let u = node.time;
                                let gd = d_loading(node);
                                let (vg, bgx, bgv) = self.composite_projection(u, gd);
                                (eq.vol_scale(u), vg, bgx, bgv, bgv, T::zero())
                            },
                        )?;
                        Ok((cf, T::zero()))
                    } else {
                        // Multi-SV Composite (EqHeston + 1 or 2 Heston FX legs + settlement IR):
                        let cf = self.build_multi_sv_composite_cf(
                            t0,
                            expiry,
                            state,
                            &knots,
                            &fx_go_cache,
                        )?;
                        Ok((cf, T::zero()))
                    }
                }
            }
        })
    }

    fn gaussian_loadings(&self, u: f64, gd: T) -> ([(usize, T); 4], usize) {
        let (c, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        let mut loads = [(0usize, T::zero()); 4];
        loads[0] = (self.model.ir_factor_idx(d), gd);
        let mut n = 1;
        for (ccy, sign) in [(c, 1.), (d, -1.)] {
            if ccy > 0
                && let CamFxComponent::Bs(bs) = &self.model.fx[ccy - 1]
            {
                loads[n] = (self.model.fx_spot_factor_idx(ccy - 1), bs.sigma(u) * sign);
                n += 1;
            }
        }
        (loads, n)
    }

    pub(super) fn composite_projection(&self, u: f64, gd: T) -> (T, T, T) {
        let (mut loads, n) = self.gaussian_loadings(u, gd);
        let spot = self.model.eq_spot_factor_idx(self.eq_idx);
        let var = self.model.eq_var_factor_idx(self.eq_idx).unwrap();
        let corr = &self.model.corr;
        let x = super::super::sparse_inner(corr, &loads[..n], &[(spot, T::one())]);
        let v = super::super::sparse_inner(corr, &loads[..n], &[(var, T::one())]);
        loads[n] = (spot, -x);
        let residual = super::super::sparse_inner(corr, &loads[..=n], &loads[..=n]);
        (residual, x, v)
    }

    /// Multi-factor Grzelak–Oosterlee affine characteristic function for `Composite` mode when
    /// equity `eq_idx` and one or both FX legs (`c - 1`, `d - 1`) have Heston stochastic volatility.
    fn build_multi_sv_composite_cf(
        &self,
        t0: f64,
        expiry: f64,
        state: &[T],
        knots: &[f64],
        fx_go_cache: &[(usize, (T, T, T))],
    ) -> CamResult<CamHybridHestonCharFunc<T>> {
        let tau = expiry - t0;
        let eq = self.eq_heston();
        let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
        let ir_d = &self.model.ir[d];
        let d_loading = ir_d.bond_loading(expiry);
        let f_zd = self.model.ir_factor_idx(d);

        // Descriptor for each active SV leg (up to 3: EQ, FX_c, FX_d).
        struct SvLeg<'b, U: Real> {
            sign: f64,
            fx_idx: Option<usize>,
            f_spot: usize,
            f_var: usize,
            v_start: U,
            kappa: U,
            theta: U,
            sigma_v: U,
            go_abc: (U, U, U),
            scale_times: &'b [f64],
            vol_scales: &'b [U],
        }
        impl<U: Real> SvLeg<'_, U> {
            #[inline]
            fn eta(&self, u: f64) -> U {
                crate::cross_asset_model::lgm1f::eval_piecewise_at(
                    self.scale_times,
                    self.vol_scales,
                    u.max(0.0),
                )
            }
        }

        let mut legs: Vec<SvLeg<'a, T>> = Vec::with_capacity(3);
        let f_s = self.model.eq_spot_factor_idx(self.eq_idx);
        let f_veq = self.model.eq_var_factor_idx(self.eq_idx).unwrap();
        let v_eq0 = state[f_veq];
        legs.push(SvLeg {
            sign: 1.0,
            fx_idx: None,
            f_spot: f_s,
            f_var: f_veq,
            v_start: v_eq0,
            kappa: eq.kappa(),
            theta: eq.theta(),
            sigma_v: eq.sigma_v(),
            go_abc: grzelak_oosterlee_sqrt_v_params(v_eq0, eq.kappa(), eq.theta(), eq.sigma_v()),
            scale_times: eq.knot_times(),
            vol_scales: eq.vol_scales(),
        });
        for &(ccy, sign) in &[(c, 1.0_f64), (d, -1.0_f64)] {
            if ccy > 0 {
                let fx_idx = ccy - 1;
                if let CamFxComponent::Heston(fh) = &self.model.fx[fx_idx] {
                    let f_vf = self.model.fx_var_factor_idx(fx_idx).unwrap();
                    let abc = fx_go_cache.iter().find(|&&(j, _)| j == fx_idx).unwrap().1;
                    legs.push(SvLeg {
                        sign,
                        fx_idx: Some(fx_idx),
                        f_spot: self.model.fx_spot_factor_idx(fx_idx),
                        f_var: f_vf,
                        v_start: state[f_vf],
                        kappa: fh.kappa(),
                        theta: fh.theta(),
                        sigma_v: fh.sigma_v(),
                        go_abc: abc,
                        scale_times: fh.knot_times(),
                        vol_scales: fh.vol_scales(),
                    });
                }
            }
        }

        let n_sv = legs.len();
        let panels = build_slab_panels(t0, expiry, knots, DEFAULT_SLABS);
        let mut factor_slabs: Vec<Vec<HybridRiccatiSlab<T>>> =
            vec![Vec::with_capacity(panels.len()); n_sv];
        let mut eta_eff_sq_acc = vec![T::zero(); n_sv];
        let mut rho_eta_acc = vec![T::zero(); n_sv];
        let mut kappa_base_acc = vec![T::zero(); n_sv];
        let mut vv_num_acc = T::zero();
        let mut vv_den_acc = T::zero();
        let mut total_gauss_var = T::zero();

        for (a, b) in panels {
            let dt = b - a;

            let u_rel = (a - t0) + dt * 0.5;

            // Four-point Gauss–Legendre averages on the current slab.
            let mut gd_avg = T::zero();
            let mut vg_avg = T::zero();
            let mut sig_fx_c_avg = T::zero();
            let mut sig_fx_d_avg = T::zero();
            let eta_avg: Vec<_> = legs.iter().map(|l| l.eta(a)).collect();
            let mut bgx_avg = vec![T::zero(); n_sv];
            let mut bgv_avg = vec![T::zero(); n_sv];

            for (&qx, &qw) in GL4_X.iter().zip(&GL4_W_HALF) {
                let node = IntegrationNode::new(a, b, qx);
                let u = node.time;
                let gd = d_loading(node);
                gd_avg += gd * qw;
                let (g_loads, g_len) = self.gaussian_loadings(u, gd);
                vg_avg += super::super::sparse_inner(
                    &self.model.corr,
                    &g_loads[..g_len],
                    &g_loads[..g_len],
                ) * qw;
                if c > 0 {
                    let (sf, _) = self.fx_vol_proxy_at(c - 1, t0, gd, node, state, fx_go_cache);
                    sig_fx_c_avg += sf * qw;
                }
                if d > 0 {
                    let (sf, _) = self.fx_vol_proxy_at(d - 1, t0, gd, node, state, fx_go_cache);
                    sig_fx_d_avg += sf * qw;
                }
                for p in 0..n_sv {
                    bgx_avg[p] += super::super::sparse_inner(
                        &self.model.corr,
                        &g_loads[..g_len],
                        &[(legs[p].f_spot, T::one())],
                    ) * qw;
                    bgv_avg[p] += super::super::sparse_inner(
                        &self.model.corr,
                        &g_loads[..g_len],
                        &[(legs[p].f_var, T::one())],
                    ) * qw;
                }
            }

            // Compute Q^{T, d} Girsanov-shifted mean reversion, muv, v_bar, and lam for every SV leg:
            let mut kappa_bases = Vec::with_capacity(n_sv);
            let mut muvs = Vec::with_capacity(n_sv);
            let mut v_bars = Vec::with_capacity(n_sv);
            let mut lams = Vec::with_capacity(n_sv);
            let mut s_sv = T::zero();
            for (p, leg) in legs.iter().enumerate() {
                let (kappa_base_p, muv_p, unshifted_go) = if leg.fx_idx.is_none() {
                    // Equity leg (CIR variance defined under Q^{B_c}):
                    let mut muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    if c > 0 {
                        muv += self.model.corr[self.model.fx_spot_factor_idx(c - 1)][leg.f_var]
                            * sig_fx_c_avg;
                    }
                    if d > 0 {
                        muv -= self.model.corr[self.model.fx_spot_factor_idx(d - 1)][leg.f_var]
                            * sig_fx_d_avg;
                    }
                    (leg.kappa, muv, Some((leg.go_abc, leg.theta)))
                } else if d > 0 && leg.fx_idx == Some(d - 1) {
                    // Settlement currency's own FX Heston leg (defined under Q^{B_0}):
                    // Q^{B_0} -> Q^{B_d} gives exact affine reversion shift kappa - rho_{x,v}*sigma_v*eta.
                    let rho_xv = self.model.corr[leg.f_spot][leg.f_var];
                    let kappa_for = leg.kappa - rho_xv * leg.sigma_v * eta_avg[p];
                    let muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    (kappa_for, muv, None)
                } else {
                    // Cross-currency FX Heston leg (c - 1 != d - 1, defined under Q^{B_0}):
                    let mut muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    if d > 0 {
                        muv -= self.model.corr[self.model.fx_spot_factor_idx(d - 1)][leg.f_var]
                            * sig_fx_d_avg;
                    }
                    (leg.kappa, muv, Some((leg.go_abc, leg.theta)))
                };

                let (vb0, lm0) = cir_mean_and_go_sqrt_v_general(
                    leg.v_start,
                    kappa_base_p,
                    leg.kappa * leg.theta,
                    leg.sigma_v,
                    unshifted_go,
                    u_rel,
                );
                let (vb, lm) =
                    shift_cir_mean_and_sqrt_v(vb0, lm0, kappa_base_p, leg.sigma_v, muv_p, u_rel);

                s_sv += eta_avg[p] * eta_avg[p] * vb;
                kappa_bases.push(kappa_base_p);
                muvs.push(muv_p);
                v_bars.push(vb);
                lams.push(lm);
                kappa_base_acc[p] += kappa_base_p * dt;
            }

            // Separate degree-1 SV-SV cross-variance (100% SV-scaling for both signs) from
            // degree-1/2 SV-Gaussian cross-variance (50/50 SV/Gaussian tangent split):
            let mut pair_moments = [[T::zero(); 3]; 3];
            let mut v_ir_cross = T::zero();
            let mut v_sv_cross = T::zero();
            for p in 0..n_sv {
                v_ir_cross += eta_avg[p] * bgx_avg[p] * lams[p] * (2.0 * legs[p].sign);
                for q in (p + 1)..n_sv {
                    let rho_pq = self.model.corr[legs[p].f_spot][legs[q].f_spot];
                    let rho_vv = self.model.corr[legs[p].f_var][legs[q].f_var];
                    let e_sqrt_prod = lams[p] * lams[q]
                        + sqrt_v_pair_covariance(
                            kappa_bases[p],
                            legs[p].sigma_v,
                            kappa_bases[q],
                            legs[q].sigma_v,
                            rho_vv,
                            u_rel,
                        );
                    pair_moments[p][q] = e_sqrt_prod;
                    pair_moments[q][p] = e_sqrt_prod;
                    v_sv_cross += rho_pq
                        * eta_avg[p]
                        * eta_avg[q]
                        * e_sqrt_prod
                        * (2.0 * legs[p].sign * legs[q].sign);
                }
            }

            let mut tot_var_inst = s_sv + v_sv_cross + v_ir_cross + vg_avg;
            if tot_var_inst.val().abs() < 1e-8 * (s_sv.val() + vg_avg.val()) {
                // Factor the deterministic part of the near-cancellation
                // before adding the GO corrections to the square-root moments.
                let roots: Vec<_> = v_bars.iter().copied().map(smooth_sqrt_pos).collect();
                let mut corrected = T::zero();
                for (&qx, &qw) in GL4_X.iter().zip(&GL4_W_HALF) {
                    let node = IntegrationNode::new(a, b, qx);
                    let (mut loads, n) = self.gaussian_loadings(node.time, d_loading(node));
                    for (p, l) in legs.iter().enumerate() {
                        loads[n + p] = (l.f_spot, roots[p] * eta_avg[p] * l.sign);
                    }
                    let row = &loads[..n + n_sv];
                    corrected += super::super::sparse_inner(&self.model.corr, row, row) * qw;
                }
                for p in 0..n_sv {
                    let cp = eta_avg[p] * (2. * legs[p].sign);
                    corrected += cp * bgx_avg[p] * (lams[p] - roots[p]);
                    for q in p + 1..n_sv {
                        let rho = self.model.corr[legs[p].f_spot][legs[q].f_spot];
                        corrected += cp
                            * eta_avg[q]
                            * legs[q].sign
                            * rho
                            * (pair_moments[p][q] - roots[p] * roots[q]);
                    }
                }
                tot_var_inst = corrected;
            }
            let (lam_scale, v_gauss) = if s_sv.val() <= 0. {
                (T::one(), vg_avg)
            } else {
                let (s, g) = split_variance(
                    tot_var_inst,
                    s_sv + v_sv_cross + v_ir_cross * 0.5,
                    vg_avg + v_ir_cross * 0.5,
                );
                (s / s_sv, g)
            };
            total_gauss_var += v_gauss * dt;

            // Variance-of-variance matching weights for correlated CIR factors (rho_{v_p, v_q} != 0):
            let mut eta_eff_sqs = Vec::with_capacity(n_sv);
            for p in 0..n_sv {
                let e2 = (eta_avg[p] * eta_avg[p] * lam_scale).max_val(T::zero());
                eta_eff_sqs.push(e2);
                let diag = e2 * e2 * legs[p].sigma_v * legs[p].sigma_v * v_bars[p];
                vv_den_acc += diag * dt;
                vv_num_acc += diag * dt;
            }
            for p in 0..n_sv {
                for q in (p + 1)..n_sv {
                    let rho_vv = self.model.corr[legs[p].f_var][legs[q].f_var];
                    let e_sqrt_prod = pair_moments[p][q];
                    let cross = rho_vv
                        * eta_eff_sqs[p]
                        * eta_eff_sqs[q]
                        * legs[p].sigma_v
                        * legs[q].sigma_v
                        * e_sqrt_prod
                        * 2.0;
                    vv_num_acc += cross * dt;
                }
            }

            for p in 0..n_sv {
                let leg = &legs[p];
                let eta_eff_sq = eta_eff_sqs[p];
                let eta_eff = smooth_sqrt_pos(eta_eff_sq);
                // Exact total covariance of composite log-forward with dW_{v_p},
                // matching d<ln F_comp, v_p>/dt = sigma_{v,p} * rho_eta_eff * v_bar_p
                // bounded cleanly by |rho_eff| <= 0.999 for guaranteed Riccati stability:
                let bgv = bgv_avg[p];
                let mut cov_x_vp = T::zero();
                for q in 0..n_sv {
                    let rho_yq_vp = self.model.corr[legs[q].f_spot][leg.f_var];
                    if q == p {
                        cov_x_vp += rho_yq_vp * eta_avg[q] * v_bars[p] * legs[q].sign;
                    } else {
                        let e_prod = pair_moments[q][p];
                        cov_x_vp += rho_yq_vp * eta_avg[q] * e_prod * legs[q].sign;
                    }
                }
                let rho_eta_eff = if v_bars[p].val() > 1e-18 {
                    let raw = (cov_x_vp + bgv * lams[p]) / v_bars[p];
                    let cap = eta_eff * 0.999;
                    raw.max_val(-cap).min_val(cap)
                } else {
                    self.model.corr[leg.f_spot][leg.f_var] * leg.sign * eta_eff
                };

                let kappa_eff = if v_bars[p].val() > 1e-16 {
                    kappa_bases[p] + leg.sigma_v * muvs[p] * (lams[p] / v_bars[p])
                } else {
                    kappa_bases[p]
                };

                eta_eff_sq_acc[p] += eta_eff_sq * dt;
                rho_eta_acc[p] += rho_eta_eff * dt;

                factor_slabs[p].push(HybridRiccatiSlab {
                    dt,
                    kappa_eff,
                    kappa_theta: leg.kappa * leg.theta,
                    eta_eff_sq,
                    rho_eta_eff,
                    quanto_lin: T::zero(),
                });
            }
        }

        // Apply PSD variance-of-variance scaling factor m_vv matching correlated CIR variance dispersion:
        let m_vv = if vv_den_acc.val() > 1e-18 && vv_num_acc.val() > 1e-18 {
            (vv_num_acc / vv_den_acc).sqrt()
        } else {
            T::one()
        };

        let all_passive_zero = legs.iter().all(|l| passive_zero(l.sigma_v));
        let passive_gaussian_var = if all_passive_zero {
            // Exact slab Riccati sigma_v -> 0+ limit matching build_single_sv_hybrid_cf so
            // price::<Dual>().val() == price::<f64>() and FD is smooth at sigma_v = 0, v0 != theta.
            let mut tot = total_gauss_var;
            for (p, leg) in legs.iter().enumerate() {
                tot = add_deterministic_variance(
                    tot,
                    leg.v_start,
                    leg.kappa,
                    leg.theta,
                    &factor_slabs[p],
                );
            }
            Some(tot.max_val(T::zero()))
        } else {
            None
        };

        let mut factors = Vec::with_capacity(n_sv);
        for (p, leg) in legs.iter().enumerate() {
            let avg_eta2 = (eta_eff_sq_acc[p] / tau).max_val(T::zero());
            let avg_eta = smooth_sqrt_pos(avg_eta2);
            let avg_rho = if avg_eta.val() > 1e-12 {
                (rho_eta_acc[p] / (avg_eta * tau))
                    .max_val(T::from_f64(-0.999))
                    .min_val(T::from_f64(0.999))
            } else {
                self.model.corr[leg.f_spot][leg.f_var] * leg.sign
            };
            let sigma_v_eff = leg.sigma_v * m_vv;
            // Preserve exact spot-vol covariance rho_eta * sigma_v under m_vv scaling:
            if (m_vv.val() - 1.0).abs() > 1e-14 || m_vv.has_nonzero_derivative_lanes() {
                for slab in &mut factor_slabs[p] {
                    let cap = smooth_sqrt_pos(slab.eta_eff_sq) * 0.999;
                    slab.rho_eta_eff = (slab.rho_eta_eff / m_vv).max_val(-cap).min_val(cap);
                }
            }
            let avg_k = kappa_base_acc[p] / tau;
            let (cum_kappa, cum_theta) = if avg_k.val() > 1e-6 {
                (avg_k, (leg.kappa * leg.theta / avg_k) * avg_eta2)
            } else {
                (leg.kappa, leg.theta * avg_eta2)
            };
            factors.push(HybridSvFactor {
                v_start: leg.v_start,
                kappa: leg.kappa,
                theta: leg.theta,
                sigma_v: sigma_v_eff,
                cumulant_heston: HestonParams {
                    v0: leg.v_start * avg_eta2,
                    kappa: cum_kappa,
                    theta: cum_theta,
                    sigma_v: sigma_v_eff * avg_eta,
                    rho: (avg_rho / m_vv)
                        .max_val(T::from_f64(-0.999))
                        .min_val(T::from_f64(0.999)),
                },
                pure_single_heston: None,
                slabs: std::mem::take(&mut factor_slabs[p]),
            });
        }

        Ok(CamHybridHestonCharFunc {
            tau,
            factors,
            gauss_var_addon: total_gauss_var.max_val(T::zero()),
            quanto_log_shift: T::zero(),
            passive_gaussian_var,
        })
    }

    pub(super) fn instantaneous_vol_for_mode(
        &self,
        t0: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> T {
        let eq = self.eq_heston();
        let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
        let sig_s =
            eq.instantaneous_vol(t0, state[self.model.eq_var_state_idx(self.eq_idx).unwrap()]);
        if !matches!(mode, CrossAssetLgmEqPayoffMode::Composite) || c == d {
            return sig_s;
        }
        let mut loads = [(0usize, T::zero()); 3];
        loads[0] = (self.model.eq_spot_factor_idx(self.eq_idx), sig_s);
        let mut len = 1;
        if c > 0 {
            let fx_c = c - 1;
            loads[len] = (
                self.model.fx_spot_factor_idx(fx_c),
                self.model.fx_instantaneous_vol(fx_c, t0, state),
            );
            len += 1;
        }
        if d > 0 {
            let fx_d = d - 1;
            loads[len] = (
                self.model.fx_spot_factor_idx(fx_d),
                -self.model.fx_instantaneous_vol(fx_d, t0, state),
            );
            len += 1;
        }
        super::super::sparse_inner(&self.model.corr, &loads[..len], &loads[..len])
            .max_val(T::zero())
            .sqrt()
    }

    pub(super) fn fx_spot_c_to_d(&self, state: &[T]) -> CamResult<T> {
        let (c, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        super::super::cross_fx_spot(c, d, |j| {
            (
                self.model.fx[j].spot0(),
                state[self.model.fx_spot_state_idx(j)],
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_and_df_setup(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<EquitySetup<T>> {
        cwin(
            t0,
            expiry,
            false,
            "EQ Heston option requires 0 <= t0 <= expiry",
        )?;
        req(
            curves.num_ir_curves() == self.model.num_currencies(),
            CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
        )?;
        req(
            state.len() == self.model.state_dim(),
            CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
        )?;
        let eq = self.eq_heston();
        let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
        let spot_eq = super::super::conditional_spot(
            eq.spot0().val(),
            state[self.model.eq_spot_state_idx(self.eq_idx)],
        )?;
        let z_c = cfin(state[self.model.ir_state_idx(c)], "eq-ccy IR state")?;
        let z_d = cfin(state[self.model.ir_state_idx(d)], "settle-ccy IR state")?;
        let fx_spot = self.fx_spot_c_to_d(state)?;

        let cond_df = |ccy: usize, zc: T| {
            super::super::conditional_bond(&self.model.ir[ccy], curves, ccy, t0, expiry, zc)
        };

        let p_c = cond_df(c, z_c)?;
        let p_d = if d == c { p_c } else { cond_df(d, z_d)? };
        let mut q = eq.dividend_curve().log_growth(t0, expiry)?;
        if let Some(repo) = eq.repo_curve() {
            q += repo.log_growth(t0, expiry)?;
        }
        let (cf, log_q) = self.hybrid_log_quanto(t0, expiry, state, mode)?;
        let (eff_fwd, df, q_adj, scale) =
            super::super::equity_forward(spot_eq, fx_spot, p_c, p_d, q, log_q, mode)?;
        Ok((cf, eff_fwd, df, q_adj, scale))
    }

    /// Conditional strip pricing on `[t0, expiry]` given full CAM state vector `state`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_strip_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            for &k in strikes {
                cpos(k, "equity option strike > 0")?;
            }
            let (cf, eff_fwd, df, _, scale) =
                self.forward_and_df_setup(curves, t0, expiry, state, mode)?;
            let raw = price_hybrid_strip(&cf, eff_fwd, df, strikes, |_| is_call, &self.cos_config)?;
            raw.into_iter()
                .map(|p| cfin(scale * p, "equity option price"))
                .collect()
        })
    }

    /// Strip pricing at $t_0 = 0$.
    pub fn price_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.price_strip_conditional(curves, 0.0, expiry, &x0, strikes, is_call, mode)
        })
    }

    /// Certified COS strip pricing at $t_0 = 0$ returning prices and diagnostics.
    pub fn price_strip_certified_cos(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
        TapeScope::rollback_on_err(|| {
            for &k in strikes {
                cpos(k, "equity option strike > 0")?;
            }
            let x0 = self.model.initial_state();
            let (cf, eff_fwd, df, _, scale) =
                self.forward_and_df_setup(curves, 0.0, expiry, &x0, mode)?;
            let (raw, diag) = price_strip_from_hybrid_cf(
                &cf,
                eff_fwd,
                df,
                strikes,
                &|_| is_call,
                &self.cos_config,
                true,
            )?;
            let prices = raw
                .into_iter()
                .map(|p| cfin(scale * p, "equity option price"))
                .collect::<CamResult<_>>()?;
            Ok((prices, diag))
        })
    }

    /// Full conditional valuation breakdown on `[t0, expiry]`.
    #[allow(clippy::too_many_arguments)]
    pub fn valuation_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqHestonValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cpos(strike, "equity option strike > 0")?;
            let (cf, eff_fwd, df, q_adj, scale) =
                self.forward_and_df_setup(curves, t0, expiry, state, mode)?;
            let dt = expiry - t0;
            let known_vol = if dt <= 0. {
                Some(self.instantaneous_vol_for_mode(t0, state, mode))
            } else {
                cf.passive_vol()?
            };
            let (raw, implied_vol) = if let Some(vol) = known_vol {
                (
                    eff_fwd.black(strike, vol, T::from_f64(dt), df, is_call),
                    vol,
                )
            } else {
                let gap = eff_fwd.gap(strike);
                let call = gap.val() <= 0.;
                let otm =
                    price_hybrid_strip(&cf, eff_fwd, df, &[strike], |_| call, &self.cos_config)?[0];
                let vol = implied_hybrid_vol(
                    eff_fwd,
                    df,
                    strike,
                    dt,
                    otm,
                    call,
                    "EQ smile implied Black vol inversion failed",
                )?;
                (from_otm(otm, gap, df, is_call), vol)
            };
            let price = cfin(scale * raw, "equity option price")?;
            Ok(CrossAssetLgmEqHestonValuation {
                price,
                effective_forward: eff_fwd.level,
                discount_factor: df,
                implied_vol: cfin(implied_vol, "equity implied vol")?,
                quanto_adjustment: q_adj,
            })
        })
    }

    pub fn valuation(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqHestonValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.valuation_conditional(curves, 0.0, expiry, &x0, strike, is_call, mode)
        })
    }

    pub fn price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            Ok(
                self.price_strip_conditional(curves, 0.0, expiry, &x0, &[strike], is_call, mode)?
                    [0],
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.price_strip_conditional(curves, t0, expiry, state, &[strike], is_call, mode)?[0])
    }
}

// =============================================================================
// 4. State-Conditional Implied Smiles (`CamImpliedFxHestonSmile`, `CamImpliedEqHestonSmile`)
// =============================================================================

/// State-conditional FX Heston implied volatility smile evaluator at horizon `t >= 0`
/// and conditional state `(z_dom, z_for, log_fx_spot, v_fx)`.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedFxHestonSmile<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    fx_idx: usize,
    horizon: f64,
    z_dom: T,
    z_for: T,
    log_fx_spot: T,
    v_fx: T,
    cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> CamImpliedFxHestonSmile<'a, T> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        horizon: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            req(
                model.fx[fx_idx].is_heston(),
                CrossAssetError::ComponentCountMismatch(
                    "CamImpliedFxHestonSmile requires FxHestonComponent",
                ),
            )?;
            cwin(0.0, horizon, false, "FX smile horizon must be >= 0")?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            Ok(Self {
                model,
                fx_idx,
                horizon,
                z_dom,
                z_for,
                log_fx_spot,
                v_fx,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_from_state(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        horizon: f64,
        state: &[T],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                state.len() == model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            let v_idx =
                model
                    .fx_var_state_idx(fx_idx)
                    .ok_or(CrossAssetError::ComponentCountMismatch(
                        "CamImpliedFxHestonSmile requires FxHestonComponent",
                    ))?;
            Self::try_new(
                model,
                fx_idx,
                horizon,
                state[model.ir_state_idx(0)],
                state[model.ir_state_idx(fx_idx + 1)],
                state[model.fx_spot_state_idx(fx_idx)],
                state[v_idx],
            )
        })
    }

    pub fn move_state(
        &mut self,
        horizon: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
    ) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "FX smile horizon must be >= 0")?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            self.horizon = horizon;
            self.z_dom = z_dom;
            self.z_for = z_for;
            self.log_fx_spot = log_fx_spot;
            self.v_fx = v_fx;
            Ok(())
        })
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn fx_idx(&self) -> usize {
        self.fx_idx
    }
    #[inline]
    pub fn spot(&self) -> T {
        self.log_fx_spot.exp()
    }
    #[inline]
    pub fn variance(&self) -> T {
        self.v_fx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.fx[self.fx_idx]
            .as_heston()
            .unwrap()
            .instantaneous_vol(self.horizon, self.v_fx)
    }

    pub fn conditional_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(conditional_fx_forward(
                (&self.model.ir[0], dom_curve, self.z_dom),
                (&self.model.ir[self.fx_idx + 1], for_curve, self.z_for),
                self.horizon,
                maturity,
                self.model.fx[self.fx_idx].spot0(),
                self.log_fx_spot,
            )?
            .0
            .level)
        })
    }

    pub fn option_price_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let eng = AnalyticCcLgmFxHestonEngine::from_validated_model(
                self.model,
                self.fx_idx,
                self.cos_config,
            );
            eng.price_strip_conditional(
                dom_curve,
                for_curve,
                self.horizon,
                maturity,
                self.z_dom,
                self.z_for,
                self.log_fx_spot,
                self.v_fx,
                strikes,
                is_call,
            )
        })
    }

    pub fn option_price(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.option_price_strip(dom_curve, for_curve, maturity, &[strike], is_call)?[0])
    }

    /// Conditional Black76 implied volatility strip at `maturity >= horizon` (smooth at `maturity == horizon`).
    pub fn implied_vol_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strikes: &[T],
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX smile requires 0 <= t <= T",
            )?;
            cpos(
                dom_curve.discount_factor(self.horizon),
                "domestic P_0(0, t) > 0",
            )?;
            cpos(
                for_curve.discount_factor(self.horizon),
                "foreign P_i(0, t) > 0",
            )?;
            for &k in strikes {
                cpos(k, "FX strike > 0")?;
            }
            if strikes.is_empty() {
                return Ok(Vec::new());
            }
            let dt = maturity - self.horizon;
            if dt <= 0. {
                return Ok(vec![self.spot_vol(); strikes.len()]);
            }
            let (fwd, pd) = conditional_fx_forward(
                (&self.model.ir[0], dom_curve, self.z_dom),
                (&self.model.ir[self.fx_idx + 1], for_curve, self.z_for),
                self.horizon,
                maturity,
                self.model.fx[self.fx_idx].spot0(),
                self.log_fx_spot,
            )?;
            let eng = AnalyticCcLgmFxHestonEngine::from_validated_model(
                self.model,
                self.fx_idx,
                self.cos_config,
            );
            let cf = eng.hybrid_char_func(self.horizon, maturity, self.v_fx)?;
            implied_strip(
                &cf,
                fwd,
                pd,
                strikes,
                &self.cos_config,
                "FX smile implied Black vol inversion failed",
            )
        })
    }

    pub fn implied_vol(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strike: T,
    ) -> CamResult<T> {
        Ok(self.implied_vol_strip(dom_curve, for_curve, maturity, &[strike])?[0])
    }
}

/// State-conditional Equity Heston implied volatility smile evaluator at horizon `t >= 0`
/// and full CAM state vector `state`, across `Native`, `Composite`, and `Quanto` modes.
#[derive(Clone, Debug)]
pub struct CamImpliedEqHestonSmile<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
    horizon: f64,
    state: Vec<T>,
    cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> CamImpliedEqHestonSmile<'a, T> {
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
        horizon: f64,
        state: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            AnalyticCrossAssetLgmEqHestonEngine::try_new(model, eq_idx, settlement_ccy_idx)?;
            cwin(0.0, horizon, false, "EQ smile horizon must be >= 0")?;
            req(
                state.len() == model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            for &x in &state {
                cfin(x, "CAM state entry")?;
            }
            cnneg(
                state[model.eq_var_state_idx(eq_idx).unwrap()],
                "EQ variance >= 0",
            )?;
            for fx_idx in 0..model.fx.len() {
                if let Some(v_idx) = model.fx_var_state_idx(fx_idx) {
                    cnneg(state[v_idx], "FX variance >= 0")?;
                }
            }
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
                horizon,
                state,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_native(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        horizon: f64,
        state: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            let c = model.eq[eq_idx].currency_idx();
            Self::try_new(model, eq_idx, c, horizon, state)
        })
    }

    pub fn move_state(&mut self, horizon: f64, state: Vec<T>) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "EQ smile horizon must be >= 0")?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            for &x in &state {
                cfin(x, "CAM state entry")?;
            }
            cnneg(
                state[self.model.eq_var_state_idx(self.eq_idx).unwrap()],
                "EQ variance >= 0",
            )?;
            for fx_idx in 0..self.model.fx.len() {
                if let Some(v_idx) = self.model.fx_var_state_idx(fx_idx) {
                    cnneg(state[v_idx], "FX variance >= 0")?;
                }
            }
            self.horizon = horizon;
            self.state = state;
            Ok(())
        })
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }
    #[inline]
    pub fn spot(&self) -> T {
        self.model.eq_spot(self.eq_idx, &self.state)
    }
    #[inline]
    pub fn variance(&self) -> T {
        self.state[self.model.eq_var_state_idx(self.eq_idx).unwrap()]
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.eq[self.eq_idx]
            .as_heston()
            .unwrap()
            .instantaneous_vol(self.horizon, self.variance())
    }

    pub fn option_price_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let eng = AnalyticCrossAssetLgmEqHestonEngine::from_validated(
                self.model,
                self.eq_idx,
                self.settlement_ccy_idx,
                self.cos_config,
            );
            eng.price_strip_conditional(
                curves,
                self.horizon,
                maturity,
                &self.state,
                strikes,
                is_call,
                mode,
            )
        })
    }

    pub fn option_price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.option_price_strip(curves, maturity, &[strike], is_call, mode)?[0])
    }

    pub fn implied_vol_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strikes: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ smile requires 0 <= t <= T",
            )?;
            req(
                curves.num_ir_curves() == self.model.num_currencies(),
                CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
            )?;
            let c = self.model.eq[self.eq_idx].currency_idx();
            let d = self.settlement_ccy_idx;
            cpos(
                curves.ir_discount_factor(c, self.horizon),
                "eq-ccy P_c(0, t) > 0",
            )?;
            if d != c {
                cpos(
                    curves.ir_discount_factor(d, self.horizon),
                    "settle-ccy P_d(0, t) > 0",
                )?;
            }
            if let CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } = mode {
                cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
            }
            for &k in strikes {
                cpos(k, "equity strike > 0")?;
            }
            if strikes.is_empty() {
                return Ok(Vec::new());
            }
            let dt = maturity - self.horizon;
            let eng = AnalyticCrossAssetLgmEqHestonEngine::from_validated(
                self.model,
                self.eq_idx,
                self.settlement_ccy_idx,
                self.cos_config,
            );
            if dt <= 0. {
                return Ok(vec![
                    eng.instantaneous_vol_for_mode(
                        self.horizon,
                        &self.state,
                        mode
                    );
                    strikes.len()
                ]);
            }
            let (cf, eff_fwd, df, _, _) =
                eng.forward_and_df_setup(curves, self.horizon, maturity, &self.state, mode)?;
            implied_strip(
                &cf,
                eff_fwd,
                df,
                strikes,
                &self.cos_config,
                "EQ smile implied Black vol inversion failed",
            )
        })
    }

    pub fn implied_vol(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strike: T,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.implied_vol_strip(curves, maturity, &[strike], mode)?[0])
    }
}
