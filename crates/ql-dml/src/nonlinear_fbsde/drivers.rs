//! Institutional nonlinear BSDE drivers, exact analytical derivatives, Fenchel--Legendre
//! conjugates, `<T: Real>` / `TapeVar8` evaluators, and closed-form verification benchmarks.

use super::{
    NonlinearFbsdeError, dot_f64, fbsde_invalid, is_valid_smoothing_eps, smooth_pos_and_d1_real,
    smooth_pos_and_d1_simd8, validate_and_factor_corr_f64,
};
use nalgebra::DMatrix;
use ql_ad::{F64x8, Real, TapeVar8};
use ql_math::{inv_norm_cdf_f64, norm_cdf};

#[inline]
pub(crate) fn smooth_pos_val_d1_d2_f64(u: f64, eps: f64) -> (f64, f64, f64) {
    if u.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if eps <= 0.0 {
        return if u > 0.0 {
            (u, 1.0, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        };
    }
    let r = u.hypot(eps);
    let val = if u >= 0.0 {
        0.5 * (u + r)
    } else {
        0.5 * eps * eps / (r - u)
    };
    (val, 0.5 * (1.0 + u / r), 0.5 * eps * eps / (r * r * r))
}

#[inline]
pub(crate) fn smooth_norm_real<T: Real>(z: &[T], eps: f64) -> (T, T) {
    let nsq = z.iter().fold(T::zero(), |a, &zi| a + zi * zi);
    if eps <= 0.0 {
        if nsq.val() <= 0.0 {
            (T::zero(), T::zero())
        } else {
            let r = nsq.sqrt();
            (r, r)
        }
    } else {
        let r = (nsq + T::from_f64(eps * eps)).sqrt();
        (nsq / (r + T::from_f64(eps)), r)
    }
}

#[inline]
pub(crate) fn smooth_norm_simd8(z: &[TapeVar8], eps: f64) -> (TapeVar8, TapeVar8) {
    let nsq = z.iter().fold(TapeVar8::zero(), |a, &zi| a + zi * zi);
    if eps <= 0.0 {
        let r = nsq.sqrt();
        (r, r)
    } else {
        let ev = F64x8::splat(eps);
        let r = (nsq + ev * ev).sqrt();
        (nsq / (r + ev), r)
    }
}

/// Sign convention for [`FbsdeDriverSpec::EndogenousImXva`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FbsdeXvaSignConvention {
    /// Mark-to-market valuation adjustment (risky price = clean - CVA + DVA - FVA - MVA).
    /// Jointly concave in $(y, z)$ whenever $s_f^+ + \lambda_C(1-R_C) \ge s_f^- + \lambda_B(1-R_B)$.
    #[default]
    ValuationAdjustment,
    /// Seller's cost-inclusive replication price (clean + CVA - DVA + FVA + MVA).
    /// Jointly convex in $(y, z)$ whenever $s_f^+ + \lambda_C(1-R_C) \ge s_f^- + \lambda_B(1-R_B)$.
    ReplicationCost,
}

/// Curvature classification of a BSDE driver in $(y, z)$ for Fenchel--Legendre duality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbsdeDriverCurvature {
    Convex,
    Concave,
    MixedConvexYConcaveZ,
    MixedConcaveYConvexZ,
}

/// Optimal Fenchel--Legendre dual control $(\beta^*, \gamma^*)$ and conjugate value at $(y, z)$.
#[derive(Clone, Debug, PartialEq)]
pub struct FbsdeFenchelDualPoint {
    pub beta: f64,
    pub gamma: Vec<f64>,
    /// Concave conjugate $f^\#$ (for concave drivers) or convex conjugate $f^*$ (for convex drivers).
    pub conjugate_value: f64,
}

/// Lipschitz and curvature metadata needed for non-nested dual certification.
#[derive(Clone, Debug, PartialEq)]
pub struct DriverDualBoundsMeta {
    pub curvature: FbsdeDriverCurvature,
    pub beta_min: f64,
    pub beta_max: f64,
    pub l_z: Option<f64>,
}

/// Four institutional coupled $(Y_t, Z_t)$ nonlinear BSDE drivers (generic over `<T: Real = f64>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FbsdeDriverSpec<T: Real = f64> {
    /// Bergman (1995) asymmetric borrowing/lending ($r_b \ge r_l$):
    /// $B_t = Y_t - \mathbf{1}^\top \Sigma_0^{-\top} Z_t$,
    /// $f = -r_{\mathrm{ref}}\mathbf{1}^\top \Sigma_0^{-\top} Z_t - r_l (B_t)_+ + r_b (B_t)_-$.
    Bergman {
        lending_rate: T,
        borrowing_rate: T,
        ref_rate: T,
        smoothing_eps: f64,
    },
    /// Endogenous dynamic Initial Margin $\mathrm{IM}_t(Z_t) = \Phi^{-1}(\alpha)\sqrt{\delta_{\mathrm{MPoR}}}\|Z_t\|_2$
    /// coupled with asymmetric uncollateralized funding $(s_f^+, s_f^-)$ and bilateral default $(\lambda_C, \lambda_B)$.
    EndogenousImXva {
        risk_free_rate: T,
        funding_spread_pos: T,
        funding_spread_neg: T,
        counterparty_hazard: T,
        counterparty_recovery: T,
        own_hazard: T,
        own_recovery: T,
        collateral_ratio: T,
        collateral_const: T,
        im_confidence: f64,
        mpor: T,
        im_funding_spread: T,
        smoothing_eps: f64,
        convention: FbsdeXvaSignConvention,
    },
    /// Knightian drift ambiguity ($G$-expectation): $f(t, x, y, z) = -r y \pm \kappa \|z\|_2$.
    KnightianAmbiguity {
        rate: T,
        kappa: T,
        upper_expectation: bool,
        smoothing_eps: f64,
    },
    /// Cole--Hopf quadratic-$Z$ entropic driver: $f(t, x, y, z) = -r y + \frac{\gamma}{2}\|z\|_2^2$.
    ColeHopfQuadratic { rate: T, gamma: T },
}

/// Type alias highlighting generic `<T: Real>` usage in Stepwise IFT specifications.
pub type FbsdeDriverReal<T> = FbsdeDriverSpec<T>;

impl<T: Real> FbsdeDriverSpec<T> {
    fn real_fields(&self) -> Vec<T> {
        match *self {
            Self::Bergman {
                lending_rate: a,
                borrowing_rate: b,
                ref_rate: c,
                ..
            } => vec![a, b, c],
            Self::EndogenousImXva {
                risk_free_rate: a,
                funding_spread_pos: b,
                funding_spread_neg: c,
                counterparty_hazard: d,
                counterparty_recovery: e,
                own_hazard: f,
                own_recovery: g,
                collateral_ratio: h,
                collateral_const: i,
                mpor: j,
                im_funding_spread: k,
                ..
            } => vec![a, b, c, d, e, f, g, h, i, j, k],
            Self::KnightianAmbiguity {
                rate: a, kappa: b, ..
            } => vec![a, b],
            Self::ColeHopfQuadratic { rate: a, gamma: b } => vec![a, b],
        }
    }

    pub fn to_primal(&self) -> FbsdeDriverSpec<f64> {
        match *self {
            Self::Bergman {
                lending_rate: rl,
                borrowing_rate: rb,
                ref_rate: rr,
                smoothing_eps,
            } => FbsdeDriverSpec::Bergman {
                lending_rate: rl.val(),
                borrowing_rate: rb.val(),
                ref_rate: rr.val(),
                smoothing_eps,
            },
            Self::EndogenousImXva {
                risk_free_rate: r,
                funding_spread_pos: sfp,
                funding_spread_neg: sfn,
                counterparty_hazard: lc,
                counterparty_recovery: rc,
                own_hazard: lb,
                own_recovery: rb,
                collateral_ratio: cr,
                collateral_const: cc,
                im_confidence,
                mpor,
                im_funding_spread: sim,
                smoothing_eps,
                convention,
            } => FbsdeDriverSpec::EndogenousImXva {
                risk_free_rate: r.val(),
                funding_spread_pos: sfp.val(),
                funding_spread_neg: sfn.val(),
                counterparty_hazard: lc.val(),
                counterparty_recovery: rc.val(),
                own_hazard: lb.val(),
                own_recovery: rb.val(),
                collateral_ratio: cr.val(),
                collateral_const: cc.val(),
                im_confidence,
                mpor: mpor.val(),
                im_funding_spread: sim.val(),
                smoothing_eps,
                convention,
            },
            Self::KnightianAmbiguity {
                rate,
                kappa,
                upper_expectation,
                smoothing_eps,
            } => FbsdeDriverSpec::KnightianAmbiguity {
                rate: rate.val(),
                kappa: kappa.val(),
                upper_expectation,
                smoothing_eps,
            },
            Self::ColeHopfQuadratic { rate, gamma } => FbsdeDriverSpec::ColeHopfQuadratic {
                rate: rate.val(),
                gamma: gamma.val(),
            },
        }
    }

    pub fn all_lanes_finite(&self) -> bool {
        let f64_ok = match *self {
            Self::Bergman {
                smoothing_eps: e, ..
            }
            | Self::KnightianAmbiguity {
                smoothing_eps: e, ..
            } => e.is_finite(),
            Self::EndogenousImXva {
                im_confidence: c,
                smoothing_eps: e,
                ..
            } => c.is_finite() && e.is_finite(),
            Self::ColeHopfQuadratic { .. } => true,
        };
        f64_ok && self.real_fields().into_iter().all(|x| x.all_lanes_finite())
    }

    pub fn has_nonzero_derivative_lanes(&self) -> bool {
        self.real_fields()
            .into_iter()
            .any(|x| x.has_nonzero_derivative_lanes())
    }

    /// Returns `true` when the driver is globally $C^2$-smooth in $(y, z)$
    /// (`ColeHopfQuadratic`, finite strictly positive `smoothing_eps`, or linear parameter
    /// specializations), and `false` for non-finite or out-of-domain parameter configurations.
    pub fn is_smooth_c2(&self) -> bool {
        if !self.all_lanes_finite() || self.to_primal().validate().is_err() {
            return false;
        }
        match *self {
            Self::ColeHopfQuadratic { .. } => true,
            Self::Bergman {
                lending_rate,
                borrowing_rate,
                smoothing_eps,
                ..
            } => {
                smoothing_eps.is_finite()
                    && (smoothing_eps > 0.0
                        || (smoothing_eps >= 0.0
                            && (borrowing_rate.val() - lending_rate.val()).abs() <= 1e-15))
            }
            Self::KnightianAmbiguity {
                kappa,
                smoothing_eps,
                ..
            } => {
                smoothing_eps.is_finite()
                    && (smoothing_eps > 0.0 || (smoothing_eps >= 0.0 && kappa.val().abs() <= 1e-15))
            }
            Self::EndogenousImXva {
                funding_spread_pos,
                funding_spread_neg,
                counterparty_hazard,
                counterparty_recovery,
                own_hazard,
                own_recovery,
                collateral_ratio,
                im_confidence,
                mpor,
                im_funding_spread,
                smoothing_eps,
                ..
            } => {
                if !smoothing_eps.is_finite()
                    || smoothing_eps < 0.0
                    || !(im_confidence > 0.5 && im_confidence < 1.0)
                {
                    return false;
                }
                if smoothing_eps > 0.0 {
                    return true;
                }
                let a_pos = funding_spread_pos.val()
                    + counterparty_hazard.val() * (1.0 - counterparty_recovery.val());
                let a_neg =
                    funding_spread_neg.val() + own_hazard.val() * (1.0 - own_recovery.val());
                let c_im = im_funding_spread.val()
                    * inv_norm_cdf_f64(im_confidence)
                    * mpor.val().max(0.0).sqrt();
                ((a_pos - a_neg).abs() <= 1e-15 || (1.0 - collateral_ratio.val()).abs() <= 1e-15)
                    && c_im.abs() <= 1e-15
            }
        }
    }

    /// Evaluate $(f, \partial_y f, \nabla_z f)$ generically over `<T: Real>`.
    pub fn eval_val_and_grad_real(
        &self,
        y: T,
        z: &[T],
        inv_sigma0_ones: &[T],
        df_dz_out: &mut [T],
    ) -> (T, T) {
        let d = z.len();
        match *self {
            Self::Bergman {
                lending_rate: rl,
                borrowing_rate: rb,
                ref_rate,
                smoothing_eps: eps,
            } => {
                let pi = (0..d).fold(T::zero(), |a, i| a + inv_sigma0_ones[i] * z[i]);
                let neg_b = pi - y;
                let spread = rb - rl;
                let (pos_v, pos_d1) = smooth_pos_and_d1_real(neg_b, eps);
                let val = -rl * y + (rl - ref_rate) * pi + spread * pos_v;
                let r_eff = rl + spread * pos_d1;
                let z_coeff = r_eff - ref_rate;
                for i in 0..d {
                    df_dz_out[i] = z_coeff * inv_sigma0_ones[i];
                }
                (val, -r_eff)
            }
            Self::EndogenousImXva {
                risk_free_rate: r,
                funding_spread_pos: sfp,
                funding_spread_neg: sfn,
                counterparty_hazard: lam_c,
                counterparty_recovery: rec_c,
                own_hazard: lam_b,
                own_recovery: rec_b,
                collateral_ratio: alpha_vm,
                collateral_const: c_const,
                im_confidence,
                mpor,
                im_funding_spread: s_im,
                smoothing_eps: eps,
                convention,
            } => {
                let q = T::one() - alpha_vm;
                let e = q * y - c_const;
                let a_pos = sfp + lam_c * (T::one() - rec_c);
                let a_neg = sfn + lam_b * (T::one() - rec_b);
                let c_im = s_im * mpor.sqrt() * inv_norm_cdf_f64(im_confidence);
                let (norm_val, norm_r) = smooth_norm_real(z, eps);
                let (val, df_dy, z_sign) = match convention {
                    FbsdeXvaSignConvention::ValuationAdjustment => {
                        let (pv, pd1) = smooth_pos_and_d1_real(e, eps);
                        (
                            -r * y - a_neg * e - (a_pos - a_neg) * pv - c_im * norm_val,
                            -r - q * (a_neg + (a_pos - a_neg) * pd1),
                            -c_im,
                        )
                    }
                    FbsdeXvaSignConvention::ReplicationCost => {
                        let (pv, pd1) = smooth_pos_and_d1_real(-e, eps);
                        (
                            -r * y - a_neg * e + (a_pos - a_neg) * pv + c_im * norm_val,
                            -r - q * (a_neg + (a_pos - a_neg) * pd1),
                            c_im,
                        )
                    }
                };
                if norm_r.val() > 0.0 {
                    let inv_r = z_sign / norm_r;
                    for i in 0..d {
                        df_dz_out[i] = inv_r * z[i];
                    }
                } else {
                    for slot in df_dz_out.iter_mut() {
                        *slot = T::zero();
                    }
                }
                (val, df_dy)
            }
            Self::KnightianAmbiguity {
                rate: r,
                kappa,
                upper_expectation,
                smoothing_eps: eps,
            } => {
                let sign = if upper_expectation { 1.0 } else { -1.0 };
                let (norm_val, norm_r) = smooth_norm_real(z, eps);
                if norm_r.val() > 0.0 {
                    let fac = (kappa * sign) / norm_r;
                    for i in 0..d {
                        df_dz_out[i] = fac * z[i];
                    }
                } else {
                    for slot in df_dz_out.iter_mut() {
                        *slot = T::zero();
                    }
                }
                (-r * y + kappa * norm_val * sign, -r)
            }
            Self::ColeHopfQuadratic { rate: r, gamma } => {
                let mut norm_sq = T::zero();
                for i in 0..d {
                    norm_sq += z[i] * z[i];
                    df_dz_out[i] = gamma * z[i];
                }
                (-r * y + gamma * norm_sq * 0.5, -r)
            }
        }
    }
}

impl FbsdeDriverSpec<f64> {
    pub fn validate(&self) -> Result<(), NonlinearFbsdeError> {
        match *self {
            Self::Bergman {
                lending_rate,
                borrowing_rate,
                ref_rate,
                smoothing_eps,
            } => {
                if !lending_rate.is_finite()
                    || !borrowing_rate.is_finite()
                    || !ref_rate.is_finite()
                    || borrowing_rate < lending_rate
                    || !is_valid_smoothing_eps(smoothing_eps)
                {
                    return Err(fbsde_invalid(
                        "Bergman requires finite rates with borrowing_rate >= lending_rate and valid eps",
                    ));
                }
            }
            Self::EndogenousImXva {
                risk_free_rate,
                funding_spread_pos,
                funding_spread_neg,
                counterparty_hazard,
                counterparty_recovery,
                own_hazard,
                own_recovery,
                collateral_ratio,
                collateral_const,
                im_confidence,
                mpor,
                im_funding_spread,
                smoothing_eps,
                ..
            } => {
                let vals = [
                    risk_free_rate,
                    funding_spread_pos,
                    funding_spread_neg,
                    counterparty_hazard,
                    counterparty_recovery,
                    own_hazard,
                    own_recovery,
                    collateral_ratio,
                    collateral_const,
                    im_confidence,
                    mpor,
                    im_funding_spread,
                ];
                if vals.iter().any(|x| !x.is_finite())
                    || funding_spread_pos < 0.0
                    || funding_spread_neg < 0.0
                    || counterparty_hazard < 0.0
                    || own_hazard < 0.0
                    || !(0.0..=1.0).contains(&counterparty_recovery)
                    || !(0.0..=1.0).contains(&own_recovery)
                    || !(0.0..=1.0).contains(&collateral_ratio)
                    || !(0.5..1.0).contains(&im_confidence)
                    || mpor < 0.0
                    || im_funding_spread < 0.0
                    || !is_valid_smoothing_eps(smoothing_eps)
                {
                    return Err(fbsde_invalid(
                        "EndogenousImXva parameters out of valid domain",
                    ));
                }
            }
            Self::KnightianAmbiguity {
                rate,
                kappa,
                smoothing_eps,
                ..
            } => {
                if !rate.is_finite()
                    || !kappa.is_finite()
                    || kappa < 0.0
                    || !is_valid_smoothing_eps(smoothing_eps)
                {
                    return Err(fbsde_invalid(
                        "Knightian requires finite rate, kappa >= 0, valid eps",
                    ));
                }
            }
            Self::ColeHopfQuadratic { rate, gamma } => {
                if !rate.is_finite() || !gamma.is_finite() {
                    return Err(NonlinearFbsdeError::NonFinite("ColeHopf driver parameters"));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn im_coeff(&self) -> f64 {
        match *self {
            Self::EndogenousImXva {
                im_confidence,
                mpor,
                im_funding_spread,
                ..
            } => im_funding_spread * inv_norm_cdf_f64(im_confidence) * mpor.sqrt(),
            _ => 0.0,
        }
    }

    #[inline]
    pub fn eval_val_and_grad_f64(
        &self,
        y: f64,
        z: &[f64],
        inv_sigma0_ones: &[f64],
        df_dz_out: &mut [f64],
    ) -> (f64, f64) {
        self.eval_val_and_grad_real(y, z, inv_sigma0_ones, df_dz_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accum_stationarity_hessian_correction(
        &self,
        y: f64,
        z: &[f64],
        inv_sigma0_ones: &[f64],
        weight_r_dt: f64,
        phi: &[f64],
        psi: &[f64],
        hess: &mut DMatrix<f64>,
    ) {
        let (b_dim, d) = (phi.len(), z.len());
        match *self {
            Self::Bergman {
                lending_rate: rl,
                borrowing_rate: rb,
                smoothing_eps: eps,
                ..
            } if eps > 0.0 && rb != rl => {
                let pi = dot_f64(inv_sigma0_ones, z);
                let d2 = smooth_pos_val_d1_d2_f64(pi - y, eps).2;
                let coeff = -weight_r_dt * (rb - rl) * d2;
                if coeff == 0.0 {
                    return;
                }
                let v: Vec<f64> = (0..b_dim)
                    .map(|b| dot_f64(&psi[b * d..(b + 1) * d], inv_sigma0_ones) - phi[b])
                    .collect();
                for r in 0..b_dim {
                    let vr = coeff * v[r];
                    for c in 0..b_dim {
                        hess[(r, c)] += vr * v[c];
                    }
                }
            }
            Self::EndogenousImXva {
                funding_spread_pos: sfp,
                funding_spread_neg: sfn,
                counterparty_hazard: lam_c,
                counterparty_recovery: rec_c,
                own_hazard: lam_b,
                own_recovery: rec_b,
                collateral_ratio: alpha_vm,
                collateral_const: c_const,
                smoothing_eps: eps,
                convention,
                ..
            } => {
                let q = 1.0 - alpha_vm;
                let e = q * y - c_const;
                let a_pos = sfp + lam_c * (1.0 - rec_c);
                let a_neg = sfn + lam_b * (1.0 - rec_b);
                let c_im = self.im_coeff();
                let (e_arg, e_sign, z_sign) = match convention {
                    FbsdeXvaSignConvention::ValuationAdjustment => (e, -(a_pos - a_neg), -c_im),
                    FbsdeXvaSignConvention::ReplicationCost => (-e, a_pos - a_neg, c_im),
                };
                if eps > 0.0 {
                    let y_coeff =
                        -weight_r_dt * e_sign * q * q * smooth_pos_val_d1_d2_f64(e_arg, eps).2;
                    if y_coeff != 0.0 {
                        for r in 0..b_dim {
                            let pr = y_coeff * phi[r];
                            for c in 0..b_dim {
                                hess[(r, c)] += pr * phi[c];
                            }
                        }
                    }
                }
                if z_sign != 0.0 {
                    accum_smooth_norm_hessian(z, eps, -weight_r_dt * z_sign, psi, b_dim, hess);
                }
            }
            Self::KnightianAmbiguity {
                kappa,
                upper_expectation,
                smoothing_eps: eps,
                ..
            } if kappa != 0.0 => {
                let sign = if upper_expectation { 1.0 } else { -1.0 };
                accum_smooth_norm_hessian(z, eps, -weight_r_dt * sign * kappa, psi, b_dim, hess);
            }
            Self::ColeHopfQuadratic { gamma, .. } if gamma != 0.0 => {
                let coeff = -weight_r_dt * gamma;
                for r in 0..b_dim {
                    let row_r = &psi[r * d..(r + 1) * d];
                    for c in 0..b_dim {
                        hess[(r, c)] += coeff * dot_f64(row_r, &psi[c * d..(c + 1) * d]);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn dual_bounds_meta(&self, inv_sigma0_ones: &[f64]) -> DriverDualBoundsMeta {
        let w_norm = inv_sigma0_ones.iter().map(|&v| v * v).sum::<f64>().sqrt();
        match *self {
            Self::Bergman {
                lending_rate: rl,
                borrowing_rate: rb,
                ref_rate,
                ..
            } => DriverDualBoundsMeta {
                curvature: FbsdeDriverCurvature::Convex,
                beta_min: rl,
                beta_max: rb,
                l_z: Some((rb - ref_rate).abs().max((rl - ref_rate).abs()) * w_norm),
            },
            Self::EndogenousImXva {
                risk_free_rate: r,
                funding_spread_pos: sfp,
                funding_spread_neg: sfn,
                counterparty_hazard: lam_c,
                counterparty_recovery: rec_c,
                own_hazard: lam_b,
                own_recovery: rec_b,
                collateral_ratio: alpha_vm,
                convention,
                ..
            } => {
                let q = 1.0 - alpha_vm;
                let a_pos = sfp + lam_c * (1.0 - rec_c);
                let a_neg = sfn + lam_b * (1.0 - rec_b);
                let curvature = match (convention, a_pos >= a_neg - 1e-15) {
                    (FbsdeXvaSignConvention::ValuationAdjustment, true) => {
                        FbsdeDriverCurvature::Concave
                    }
                    (FbsdeXvaSignConvention::ValuationAdjustment, false) => {
                        FbsdeDriverCurvature::MixedConvexYConcaveZ
                    }
                    (FbsdeXvaSignConvention::ReplicationCost, true) => FbsdeDriverCurvature::Convex,
                    (FbsdeXvaSignConvention::ReplicationCost, false) => {
                        FbsdeDriverCurvature::MixedConcaveYConvexZ
                    }
                };
                DriverDualBoundsMeta {
                    curvature,
                    beta_min: r + q * a_pos.min(a_neg),
                    beta_max: r + q * a_pos.max(a_neg),
                    l_z: Some(self.im_coeff()),
                }
            }
            Self::KnightianAmbiguity {
                rate: r,
                kappa,
                upper_expectation,
                ..
            } => DriverDualBoundsMeta {
                curvature: if upper_expectation {
                    FbsdeDriverCurvature::Convex
                } else {
                    FbsdeDriverCurvature::Concave
                },
                beta_min: r,
                beta_max: r,
                l_z: Some(kappa),
            },
            Self::ColeHopfQuadratic { rate: r, gamma } => DriverDualBoundsMeta {
                curvature: if gamma >= 0.0 {
                    FbsdeDriverCurvature::Convex
                } else {
                    FbsdeDriverCurvature::Concave
                },
                beta_min: r,
                beta_max: r,
                l_z: None,
            },
        }
    }

    pub fn fenchel_dual_point(
        &self,
        y: f64,
        z: &[f64],
        inv_sigma0_ones: &[f64],
    ) -> FbsdeFenchelDualPoint {
        let d = z.len();
        match *self {
            Self::Bergman {
                lending_rate: rl,
                borrowing_rate: rb,
                ref_rate,
                smoothing_eps: eps,
            } => {
                let pi = dot_f64(inv_sigma0_ones, z);
                let s = smooth_pos_val_d1_d2_f64(pi - y, eps).1.clamp(0.0, 1.0);
                let r_star = rl + (rb - rl) * s;
                FbsdeFenchelDualPoint {
                    beta: r_star,
                    gamma: inv_sigma0_ones
                        .iter()
                        .map(|&w| -(r_star - ref_rate) * w)
                        .collect(),
                    conjugate_value: if eps > 0.0 {
                        -(rb - rl) * eps * (s * (1.0 - s)).max(0.0).sqrt()
                    } else {
                        0.0
                    },
                }
            }
            Self::EndogenousImXva {
                risk_free_rate: r,
                funding_spread_pos: sfp,
                funding_spread_neg: sfn,
                counterparty_hazard: lam_c,
                counterparty_recovery: rec_c,
                own_hazard: lam_b,
                own_recovery: rec_b,
                collateral_ratio: alpha_vm,
                collateral_const: c_const,
                smoothing_eps: eps,
                convention,
                ..
            } => {
                let q = 1.0 - alpha_vm;
                let e = q * y - c_const;
                let a_pos = sfp + lam_c * (1.0 - rec_c);
                let a_neg = sfn + lam_b * (1.0 - rec_b);
                let c_im = self.im_coeff();
                let (_, norm_r) = smooth_norm_real(z, eps);
                let is_val = matches!(convention, FbsdeXvaSignConvention::ValuationAdjustment);
                let s = smooth_pos_val_d1_d2_f64(if is_val { e } else { -e }, eps)
                    .1
                    .clamp(0.0, 1.0);
                let a_eff = a_neg + (a_pos - a_neg) * s;
                let z_fac = if norm_r > 0.0 && c_im > 0.0 {
                    (if is_val { c_im } else { -c_im }) / norm_r
                } else {
                    0.0
                };
                let gamma: Vec<f64> = z.iter().map(|&zi| z_fac * zi).collect();
                let g_sq: f64 = gamma.iter().map(|&g| g * g).sum();
                let mut conj = if is_val {
                    a_eff * c_const
                } else {
                    -a_eff * c_const
                };
                if eps > 0.0 {
                    conj -= (a_pos - a_neg) * eps * (s * (1.0 - s)).max(0.0).sqrt();
                    if c_im > 0.0 {
                        let ratio = (g_sq / (c_im * c_im)).clamp(0.0, 1.0);
                        conj += c_im * eps * (1.0 - (1.0 - ratio).sqrt());
                    }
                }
                FbsdeFenchelDualPoint {
                    beta: r + q * a_eff,
                    gamma,
                    conjugate_value: conj,
                }
            }
            Self::KnightianAmbiguity {
                rate: r,
                kappa,
                upper_expectation,
                smoothing_eps: eps,
            } => {
                let (_, norm_r) = smooth_norm_real(z, eps);
                let fac = if norm_r > 0.0 && kappa > 0.0 {
                    (if upper_expectation { -kappa } else { kappa }) / norm_r
                } else {
                    0.0
                };
                let gamma: Vec<f64> = (0..d).map(|i| fac * z[i]).collect();
                let g_sq: f64 = gamma.iter().map(|&g| g * g).sum();
                let conj = if eps > 0.0 && kappa > 0.0 {
                    kappa * eps * (1.0 - (1.0 - (g_sq / (kappa * kappa)).clamp(0.0, 1.0)).sqrt())
                } else {
                    0.0
                };
                FbsdeFenchelDualPoint {
                    beta: r,
                    gamma,
                    conjugate_value: conj,
                }
            }
            Self::ColeHopfQuadratic { rate: r, gamma: g } => FbsdeFenchelDualPoint {
                beta: r,
                gamma: z.iter().map(|&zi| -g * zi).collect(),
                conjugate_value: 0.5 * g.abs() * z.iter().map(|&zi| zi * zi).sum::<f64>(),
            },
        }
    }

    pub(crate) fn with_bergman_ref_rate(&self, new_ref_rate: f64) -> Self {
        match *self {
            Self::Bergman {
                lending_rate,
                borrowing_rate,
                smoothing_eps,
                ..
            } => Self::Bergman {
                lending_rate,
                borrowing_rate,
                ref_rate: new_ref_rate,
                smoothing_eps,
            },
            other => other,
        }
    }
}

fn accum_smooth_norm_hessian(
    z: &[f64],
    eps: f64,
    coeff: f64,
    psi: &[f64],
    b_dim: usize,
    hess: &mut DMatrix<f64>,
) {
    let d = z.len();
    if coeff == 0.0 || (eps <= 0.0 && d <= 1) {
        return;
    }
    let (_, r) = smooth_norm_real(z, eps);
    if r <= 0.0 {
        return;
    }
    let inv_r = coeff / r;
    let u_z: Vec<f64> = z.iter().map(|&zi| zi / r).collect();
    let pu: Vec<f64> = (0..b_dim)
        .map(|b| dot_f64(&psi[b * d..(b + 1) * d], &u_z))
        .collect();
    for row_i in 0..b_dim {
        let psi_r = &psi[row_i * d..(row_i + 1) * d];
        for col_j in 0..b_dim {
            let dot = dot_f64(psi_r, &psi[col_j * d..(col_j + 1) * d]);
            hess[(row_i, col_j)] += inv_r * (dot - pu[row_i] * pu[col_j]);
        }
    }
}

pub(crate) fn svd_guarded_invert_square(
    mat: &DMatrix<f64>,
    rel_tol: f64,
    label: &str,
) -> Result<(DMatrix<f64>, f64), NonlinearFbsdeError> {
    let sj = |m: &str| NonlinearFbsdeError::SingularJacobian(format!("{label}: {m}"));
    let n = mat.nrows();
    if n == 0 || mat.ncols() != n {
        return Err(sj("shape"));
    }
    if mat.iter().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("IFT Jacobian"));
    }
    let scale = mat.abs().max();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(sj("zero"));
    }
    let svd = (mat / scale).svd(true, true);
    let (s_max, s_min) = (svd.singular_values.max(), svd.singular_values.min());
    if !s_max.is_finite()
        || !s_min.is_finite()
        || s_max <= 0.0
        || s_min <= rel_tol * s_max.max(1.0 / scale)
    {
        return Err(sj("singular"));
    }
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
        return Err(sj("SVD"));
    };
    let mut inv = DMatrix::<f64>::zeros(n, n);
    for k in 0..n {
        let is = 1.0 / (svd.singular_values[k] * scale);
        for r in 0..n {
            for c in 0..n {
                inv[(r, c)] += vt[(k, r)] * is * u[(c, k)];
            }
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("inverted IFT Jacobian"));
    }
    Ok((inv, s_max / s_min))
}

#[derive(Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum SimdDriverVars {
    Bergman {
        r_l: TapeVar8,
        r_b: TapeVar8,
        r_ref: TapeVar8,
        eps: f64,
    },
    EndogenousImXva {
        r: TapeVar8,
        s_f_pos: TapeVar8,
        s_f_neg: TapeVar8,
        lambda_c: TapeVar8,
        rec_c: f64,
        lambda_b: TapeVar8,
        rec_b: f64,
        alpha_vm: f64,
        c_const: f64,
        im_mult_const: f64,
        s_im: TapeVar8,
        eps: f64,
        convention: FbsdeXvaSignConvention,
    },
    KnightianAmbiguity {
        r: TapeVar8,
        kappa: TapeVar8,
        upper_expectation: bool,
        eps: f64,
    },
    ColeHopfQuadratic {
        r: TapeVar8,
        gamma: TapeVar8,
    },
}

impl SimdDriverVars {
    pub(crate) fn eval_val_and_dy_simd8(
        &self,
        y: TapeVar8,
        z: &[TapeVar8],
        inv_sigma0_ones: &[TapeVar8],
    ) -> (TapeVar8, TapeVar8) {
        match *self {
            Self::Bergman {
                r_l,
                r_b,
                r_ref,
                eps,
            } => {
                let pi = inv_sigma0_ones
                    .iter()
                    .zip(z)
                    .fold(TapeVar8::zero(), |a, (&w, &zi)| a + w * zi);
                let neg_b = pi - y;
                let spread = r_b - r_l;
                let (pv, pd1) = smooth_pos_and_d1_simd8(neg_b, eps);
                (
                    -r_l * y + (r_l - r_ref) * pi + spread * pv,
                    -(r_l + spread * pd1),
                )
            }
            Self::EndogenousImXva {
                r,
                s_f_pos,
                s_f_neg,
                lambda_c,
                rec_c,
                lambda_b,
                rec_b,
                alpha_vm,
                c_const,
                im_mult_const,
                s_im,
                eps,
                convention,
            } => {
                let q = 1.0 - alpha_vm;
                let e = y * q - c_const;
                let a_pos = s_f_pos + lambda_c * (1.0 - rec_c);
                let a_neg = s_f_neg + lambda_b * (1.0 - rec_b);
                let c_im = s_im * im_mult_const;
                let (norm_val, _) = smooth_norm_simd8(z, eps);
                match convention {
                    FbsdeXvaSignConvention::ValuationAdjustment => {
                        let (pv, pd1) = smooth_pos_and_d1_simd8(e, eps);
                        (
                            -r * y - a_neg * e - (a_pos - a_neg) * pv - c_im * norm_val,
                            -r - (a_neg + (a_pos - a_neg) * pd1) * q,
                        )
                    }
                    FbsdeXvaSignConvention::ReplicationCost => {
                        let (pv, pd1) = smooth_pos_and_d1_simd8(-e, eps);
                        (
                            -r * y - a_neg * e + (a_pos - a_neg) * pv + c_im * norm_val,
                            -r - (a_neg + (a_pos - a_neg) * pd1) * q,
                        )
                    }
                }
            }
            Self::KnightianAmbiguity {
                r,
                kappa,
                upper_expectation,
                eps,
            } => {
                let sign = if upper_expectation { 1.0 } else { -1.0 };
                let (norm_val, _) = smooth_norm_simd8(z, eps);
                (-r * y + kappa * norm_val * sign, -r)
            }
            Self::ColeHopfQuadratic { r, gamma } => {
                let norm_sq = z.iter().fold(TapeVar8::zero(), |a, &zi| a + zi * zi);
                (-r * y + gamma * norm_sq * 0.5, -r)
            }
        }
    }
}

/// Exact Black--Scholes European call/put `(price, delta)` benchmark.
pub fn fbsde_black_scholes_call_put(
    spot: f64,
    strike: f64,
    rate: f64,
    dividend: f64,
    vol: f64,
    maturity: f64,
    is_call: bool,
) -> (f64, f64) {
    if [spot, strike, rate, dividend, vol, maturity]
        .iter()
        .any(|x| x.is_nan())
    {
        return (f64::NAN, f64::NAN);
    }
    if maturity <= 0.0 {
        return if is_call {
            ((spot - strike).max(0.0), f64::from(u8::from(spot > strike)))
        } else {
            (
                (strike - spot).max(0.0),
                -f64::from(u8::from(spot < strike)),
            )
        };
    }
    let (df_r, df_q) = ((-rate * maturity).exp(), (-dividend * maturity).exp());
    if vol <= 0.0 || strike <= 0.0 || spot <= 0.0 {
        let (s_pv, k_pv) = (spot * df_q, strike * df_r);
        return if is_call {
            ((s_pv - k_pv).max(0.0), if s_pv > k_pv { df_q } else { 0.0 })
        } else {
            (
                (k_pv - s_pv).max(0.0),
                if s_pv < k_pv { -df_q } else { 0.0 },
            )
        };
    }
    let vol_sqrt_t = vol * maturity.sqrt();
    let d1 = ((spot / strike).ln() + (rate - dividend + 0.5 * vol * vol) * maturity) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    if is_call {
        let nd1 = norm_cdf(d1);
        (spot * df_q * nd1 - strike * df_r * norm_cdf(d2), df_q * nd1)
    } else {
        let nmd1 = norm_cdf(-d1);
        (
            strike * df_r * norm_cdf(-d2) - spot * df_q * nmd1,
            -df_q * nmd1,
        )
    }
}

/// Exact closed-form `(Y_0, Z_0)` for Cole--Hopf quadratic-$Z$ BSDE with affine log-spot payoff.
#[allow(clippy::too_many_arguments)]
pub fn cole_hopf_affine_closed_form(
    drifts: &[f64],
    dividends: &[f64],
    vols: &[f64],
    corr: &[Vec<f64>],
    maturity: f64,
    rate: f64,
    gamma: f64,
    constant: f64,
    weights: &[f64],
) -> Result<(f64, Vec<f64>), NonlinearFbsdeError> {
    let d = vols.len();
    let fin = |s: &[f64]| s.len() == d && s.iter().all(|v| v.is_finite());
    let pos = |s: &[f64]| s.len() == d && s.iter().all(|&v| v.is_finite() && v > 0.0);
    if d == 0
        || !fin(drifts)
        || !fin(dividends)
        || !pos(vols)
        || !fin(weights)
        || corr.len() != d
        || !maturity.is_finite()
        || maturity <= 0.0
        || !rate.is_finite()
        || !gamma.is_finite()
        || !constant.is_finite()
    {
        return Err(fbsde_invalid("invalid cole_hopf_affine_closed_form inputs"));
    }
    let chol = validate_and_factor_corr_f64(corr, d, "cole_hopf_affine corr")?;
    let v: Vec<f64> = (0..d)
        .map(|j| (j..d).map(|i| vols[i] * chol[i][j] * weights[i]).sum())
        .collect();
    let v_norm_sq = dot_f64(&v, &v);
    let drift_dot: f64 = (0..d)
        .map(|i| weights[i] * (drifts[i] - dividends[i] - 0.5 * vols[i] * vols[i]))
        .sum();
    let disc = (-rate * maturity).exp();
    let quad_fac = if (rate * maturity).abs() <= 1e-8 {
        let rt = rate * maturity;
        maturity * (1.0 - 1.5 * rt + (7.0 / 6.0) * rt * rt)
    } else {
        (disc - (-2.0 * rate * maturity).exp()) / rate
    };
    let y0 = constant * disc + drift_dot * maturity * disc + 0.5 * gamma * v_norm_sq * quad_fac;
    let z0: Vec<f64> = v.into_iter().map(|vj| disc * vj).collect();
    if !y0.is_finite() || z0.iter().any(|x| !x.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("cole_hopf_affine output"));
    }
    Ok((y0, z0))
}

/// Exact log-Laplace `(Y_0, Z_0)` for Cole--Hopf quadratic-$Z$ BSDE ($r = 0$) with nonlinear
/// multi-asset Log-Sum-Exp payoff.
#[allow(clippy::too_many_arguments)]
pub fn cole_hopf_log_sum_exp_closed_form(
    drifts: &[f64],
    dividends: &[f64],
    vols: &[f64],
    corr: &[Vec<f64>],
    maturity: f64,
    gamma: f64,
    weights: &[f64],
    loadings: &[Vec<f64>],
) -> Result<(f64, Vec<f64>), NonlinearFbsdeError> {
    let d = vols.len();
    let fin = |s: &[f64]| s.len() == d && s.iter().all(|v| v.is_finite());
    let pos = |s: &[f64]| s.len() == d && s.iter().all(|&v| v.is_finite() && v > 0.0);
    if !gamma.is_finite()
        || gamma.abs() <= 1e-12
        || weights.is_empty()
        || weights.iter().any(|&w| !w.is_finite() || w <= 0.0)
    {
        return Err(fbsde_invalid("invalid Cole--Hopf Log-Sum-Exp parameters"));
    }
    if d == 0
        || !fin(drifts)
        || !fin(dividends)
        || !pos(vols)
        || corr.len() != d
        || loadings.len() != weights.len()
        || loadings.iter().any(|r| !fin(r))
        || !maturity.is_finite()
        || maturity <= 0.0
    {
        return Err(fbsde_invalid("invalid Cole--Hopf Log-Sum-Exp dimensions"));
    }
    let chol = validate_and_factor_corr_f64(corr, d, "cole_hopf_lse corr")?;
    let b: Vec<f64> = (0..d)
        .map(|i| drifts[i] - dividends[i] - 0.5 * vols[i] * vols[i])
        .collect();
    let (mut log_terms, mut sig_t_a, mut max_log) = (Vec::new(), Vec::new(), f64::NEG_INFINITY);
    for (m, &w) in weights.iter().enumerate() {
        let a = &loadings[m];
        let v: Vec<f64> = (0..d)
            .map(|j| (j..d).map(|i| vols[i] * chol[i][j] * a[i]).sum())
            .collect();
        let v_sq = dot_f64(&v, &v);
        let ab = dot_f64(a, &b);
        let lt = w.ln() + (gamma * ab + 0.5 * gamma * gamma * v_sq) * maturity;
        max_log = max_log.max(lt);
        log_terms.push(lt);
        sig_t_a.push(v);
    }
    let exps: Vec<f64> = log_terms.iter().map(|&lt| (lt - max_log).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let mut z0 = vec![0.0_f64; d];
    for (m, &e) in exps.iter().enumerate() {
        let pm = e / sum_exp;
        for j in 0..d {
            z0[j] += pm * sig_t_a[m][j];
        }
    }
    let y0 = (max_log + sum_exp.ln()) / gamma;
    if !y0.is_finite() || z0.iter().any(|x| !x.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("cole_hopf_lse output"));
    }
    Ok((y0, z0))
}

/// Exact Girsanov-shifted Black--Scholes `(Y_0, Z_0)` for Knightian drift ambiguity
/// $f(y, z) = -r y \pm \kappa\|z\|_2$ on a monotone geometric basket call or put.
#[allow(clippy::too_many_arguments)]
pub fn knightian_geometric_basket_closed_form(
    spots: &[f64],
    drifts: &[f64],
    dividends: &[f64],
    vols: &[f64],
    corr: &[Vec<f64>],
    maturity: f64,
    rate: f64,
    kappa: f64,
    upper_expectation: bool,
    strike: f64,
    weights: &[f64],
    is_call: bool,
) -> Result<(f64, Vec<f64>), NonlinearFbsdeError> {
    let d = spots.len();
    let fin = |s: &[f64]| s.len() == d && s.iter().all(|v| v.is_finite());
    let pos = |s: &[f64]| s.len() == d && s.iter().all(|&v| v.is_finite() && v > 0.0);
    if d == 0
        || !pos(spots)
        || !fin(drifts)
        || !fin(dividends)
        || !pos(vols)
        || !fin(weights)
        || corr.len() != d
        || !maturity.is_finite()
        || maturity <= 0.0
        || !rate.is_finite()
        || !kappa.is_finite()
        || kappa < 0.0
        || !strike.is_finite()
        || strike < 0.0
    {
        return Err(fbsde_invalid(
            "invalid knightian_geometric_basket_closed_form inputs",
        ));
    }
    let chol = validate_and_factor_corr_f64(corr, d, "knightian_geo corr")?;
    let v_g: Vec<f64> = (0..d)
        .map(|j| (j..d).map(|i| vols[i] * chol[i][j] * weights[i]).sum())
        .collect();
    let sigma_g = dot_f64(&v_g, &v_g).sqrt();
    let g0 = spots
        .iter()
        .zip(weights)
        .map(|(&s, &a)| a * s.ln())
        .sum::<f64>()
        .exp();
    let mean_log_drift: f64 = (0..d)
        .map(|i| weights[i] * (drifts[i] - dividends[i] - 0.5 * vols[i] * vols[i]))
        .sum();
    let shift = (if upper_expectation { 1.0 } else { -1.0 })
        * (if is_call { 1.0 } else { -1.0 })
        * kappa
        * sigma_g;
    let q_eff = rate - (mean_log_drift + 0.5 * sigma_g * sigma_g + shift);
    let (price, dg) =
        fbsde_black_scholes_call_put(g0, strike, rate, q_eff, sigma_g, maturity, is_call);
    let z0: Vec<f64> = v_g.into_iter().map(|vj| g0 * dg * vj).collect();
    if !price.is_finite() || z0.iter().any(|x| !x.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("knightian_geo output"));
    }
    Ok((price, z0))
}
