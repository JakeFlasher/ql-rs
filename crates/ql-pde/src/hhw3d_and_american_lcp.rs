//! Three-dimensional Heston–Hull–White HV ADI pricing and two-factor American
//! Heston Ikonen–Toivanen LCP pricing, generic over `T: Real` (`f64`, `Dual`,
//! `Dual2`, `TapeVar`).
use crate::hhw_fd::{HhwDynamics, HhwFdConfig, solve_hhw3d_european};
use ql_ad::{Dual, Real, TapeScope};
use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_models::HestonParams;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum PdeError {
    InvalidGrid,
    NonPsdCorrelation,
    InvalidParameters(&'static str),
    SolverFailed(&'static str),
}
impl fmt::Display for PdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGrid => f.write_str("invalid PDE grid"),
            Self::NonPsdCorrelation => {
                f.write_str("correlation matrix is not positive semidefinite")
            }
            Self::InvalidParameters(s) => write!(f, "invalid PDE parameter: {s}"),
            Self::SolverFailed(s) => write!(f, "PDE solver failed: {s}"),
        }
    }
}
impl std::error::Error for PdeError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonPdeParams<T: Real = f64> {
    pub spot: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
    pub r: T,
    pub q: T,
}
impl<T: Real> HestonPdeParams<T> {
    pub fn validate(&self) -> Result<(), PdeError> {
        if [
            self.spot,
            self.v0,
            self.kappa,
            self.theta,
            self.sigma_v,
            self.rho,
            self.r,
            self.q,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(PdeError::InvalidParameters("non-finite"));
        }
        if self.spot.val() <= 0.0
            || self.v0.val() < 0.0
            || self.kappa.val() < 0.0
            || self.theta.val() < 0.0
            || self.sigma_v.val() < 0.0
            || self.rho.val().abs() > 1.0
        {
            return Err(PdeError::InvalidParameters("Heston domain"));
        }
        Ok(())
    }
}
impl Default for HestonPdeParams<f64> {
    fn default() -> Self {
        Self {
            spot: 100.0,
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
            r: 0.02,
            q: 0.0,
        }
    }
}

/// Parameters for three-dimensional Heston–Hull–White ADI European pricing.
///
/// The CIR variance SDE is $dv_t = \kappa_v(\theta_v - v_t)\,dt + \sigma_v \sqrt{v_t}\,dW_v$
/// and the domestic short-rate SDE is $dr_t = a_r(\vartheta(t) - r_t)\,dt + \sigma_r\,dW_r$,
/// fitted to flat domestic rate `r0` and flat foreign/dividend rate `r_for`.
///
/// `sigma_v` is the canonical vol-of-variance parameter used by the 3D HHW ADI
/// operator (consistent with [`HestonPdeParams::sigma_v`] and
/// [`ql_models::HestonParams::sigma_v`]). `eta_v` is retained as a validated
/// compatibility field; callers setting both should keep `eta_v == sigma_v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hhw3dAdiParams<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub expiry: T,
    pub v0: T,
    pub kappa_v: T,
    pub theta_v: T,
    pub eta_v: T,
    pub sigma_v: T,
    pub r0: T,
    pub a_r: T,
    pub sigma_r: T,
    pub r_for: T,
    pub rho_sv: T,
    pub rho_sr: T,
    pub rho_vr: T,
    pub is_call: bool,
    pub nx: usize,
    pub nv: usize,
    pub nr: usize,
    pub nt: usize,
}
impl Default for Hhw3dAdiParams<f64> {
    fn default() -> Self {
        Self {
            spot: 100.0,
            strike: 100.0,
            expiry: 1.0,
            v0: 0.04,
            kappa_v: 1.5,
            theta_v: 0.04,
            eta_v: 0.3,
            sigma_v: 0.3,
            r0: 0.02,
            a_r: 0.1,
            sigma_r: 0.01,
            r_for: 0.0,
            rho_sv: -0.7,
            rho_sr: 0.0,
            rho_vr: 0.0,
            is_call: true,
            nx: 41,
            nv: 21,
            nr: 15,
            nt: 30,
        }
    }
}
impl<T: Real> Hhw3dAdiParams<T> {
    pub fn validate(&self) -> Result<(), PdeError> {
        let vals = [
            self.spot,
            self.strike,
            self.expiry,
            self.v0,
            self.kappa_v,
            self.theta_v,
            self.eta_v,
            self.sigma_v,
            self.r0,
            self.a_r,
            self.sigma_r,
            self.r_for,
            self.rho_sv,
            self.rho_sr,
            self.rho_vr,
        ];
        if vals.iter().any(|x| !x.all_lanes_finite()) {
            return Err(PdeError::InvalidParameters("non-finite"));
        }
        if self.spot.val() <= 0.0
            || self.strike.val() <= 0.0
            || self.expiry.val() < 0.0
            || self.v0.val() < 0.0
            || self.kappa_v.val() < 0.0
            || self.theta_v.val() < 0.0
            || self.eta_v.val() < 0.0
            || self.sigma_v.val() < 0.0
            || self.a_r.val() < 0.0
            || self.sigma_r.val() < 0.0
        {
            return Err(PdeError::InvalidParameters("Heston-HW domain"));
        }
        if self.rho_sv.val().abs() > 1.0
            || self.rho_sr.val().abs() > 1.0
            || self.rho_vr.val().abs() > 1.0
        {
            return Err(PdeError::NonPsdCorrelation);
        }
        // Reject silent mismatch between compatibility field `eta_v` and canonical `sigma_v`.
        let vov_tol = 1e-12
            * self
                .sigma_v
                .val()
                .abs()
                .max(self.eta_v.val().abs())
                .max(1.0);
        if (self.eta_v.val() - self.sigma_v.val()).abs() > vov_tol {
            return Err(PdeError::InvalidParameters("eta_v must match sigma_v"));
        }
        // Schur-complement PSD check matching `HhwDynamics::validate`.
        let (a, b, c) = (self.rho_sv.val(), self.rho_sr.val(), self.rho_vr.val());
        let x = (1.0 - a) * (1.0 + a);
        let y = (1.0 - b) * (1.0 + b);
        let z = (-a).mul_add(b, c);
        if z.abs() > x.sqrt() * y.sqrt() * (1.0 + 8.0 * f64::EPSILON) {
            return Err(PdeError::NonPsdCorrelation);
        }
        validate_hhw3d_grid(self.nx, self.nv, self.nr, self.nt)?;
        Ok(())
    }
}

fn validate_hhw3d_grid(nx: usize, nv: usize, nr: usize, nt: usize) -> Result<(), PdeError> {
    if nx < 3 || nv < 3 || nr < 3 || nt < 1 {
        return Err(PdeError::InvalidGrid);
    }
    let n = nx
        .checked_mul(nv)
        .and_then(|v| v.checked_mul(nr))
        .filter(|&v| v <= 1_000_000)
        .ok_or(PdeError::InvalidGrid)?;
    let max_steps = (250_000_000usize / n).min(1_000_000);
    if nt > max_steps {
        return Err(PdeError::InvalidGrid);
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinhGrid3D {
    pub s: Vec<f64>,
    pub v: Vec<f64>,
    pub r: Vec<f64>,
}
impl SinhGrid3D {
    pub fn new(
        ns: usize,
        nv: usize,
        nr: usize,
        spot: f64,
        v0: f64,
        r0: f64,
    ) -> Result<Self, PdeError> {
        if ns < 3
            || nv < 3
            || nr < 3
            || !spot.is_finite()
            || spot <= 0.0
            || !v0.is_finite()
            || v0 < 0.0
            || !r0.is_finite()
        {
            return Err(PdeError::InvalidGrid);
        }
        fn mesh(n: usize, lo: f64, hi: f64, focus: f64, c: f64) -> Vec<f64> {
            let a = ((lo - focus) / c).asinh();
            let b = ((hi - focus) / c).asinh();
            (0..n)
                .map(|i| focus + c * (a + (b - a) * i as f64 / (n - 1) as f64).sinh())
                .collect()
        }
        Ok(Self {
            s: mesh(ns, (spot * 0.05).max(1e-8), spot * 5.0, spot, spot * 0.25),
            v: mesh(nv, 0.0, (v0 * 8.0).max(0.5), v0.max(0.04), 0.05),
            r: mesh(nr, r0 - 0.25, r0 + 0.25, r0, 0.05),
        })
    }
}

/// Checked 3D Heston–Hull–White ADI valuation and first-order AD Greeks report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hhw3dAdiGreeksReport {
    pub price: f64,
    /// Spot sensitivity $\partial V / \partial S$.
    pub delta: f64,
    /// Initial variance sensitivity $\partial V / \partial v_0$.
    pub dv0: f64,
    /// Initial volatility sensitivity $\partial V / \partial \sqrt{v_0} = 2\sqrt{v_0}\,\partial V/\partial v_0$.
    pub vega: f64,
    /// Vol-of-variance sensitivity $\partial V / \partial \sigma_v$.
    pub vol_of_vol_vega: f64,
    /// Domestic initial short-rate sensitivity $\partial V / \partial r_0$.
    pub rho: f64,
    /// Foreign rate / dividend-yield sensitivity $\partial V / \partial r_{\mathrm{for}}$.
    pub foreign_rho: f64,
    /// Calendar theta $-\partial V / \partial T$.
    pub theta: f64,
    pub integrated_variance: f64,
    pub rate_variance: f64,
    pub grid_nodes: usize,
    /// Hull–White discount-bond conservation error $|P_{\mathrm{FD}}(0, T) - e^{-r_0 T}|$.
    pub mass_error: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fd3dHestonHullWhiteEngine {
    pub nx: usize,
    pub nv: usize,
    pub nr: usize,
    pub nt: usize,
    pub theta: f64,
}
impl Default for Fd3dHestonHullWhiteEngine {
    fn default() -> Self {
        Self {
            nx: 41,
            nv: 21,
            nr: 15,
            nt: 30,
            theta: 0.5 + 3.0_f64.sqrt() / 6.0,
        }
    }
}
impl Fd3dHestonHullWhiteEngine {
    pub fn new(nx: usize, nv: usize, nr: usize, nt: usize) -> Result<Self, PdeError> {
        validate_hhw3d_grid(nx, nv, nr, nt)?;
        Ok(Self {
            nx,
            nv,
            nr,
            nt,
            theta: 0.5 + 3.0_f64.sqrt() / 6.0,
        })
    }

    pub fn price_european<T: Real>(&self, p: &Hhw3dAdiParams<T>) -> Result<T, PdeError> {
        self.solve(p).map(|x| x.price)
    }

    /// Solve the 3D Heston–Hull–White European PDE via Hundsdorfer–Verwer ADI
    /// rollback with two initial Douglas damping steps, preserving exact AD
    /// propagation for all `T: Real` scalar types.
    pub fn solve<T: Real>(&self, p: &Hhw3dAdiParams<T>) -> Result<Hhw3dAdiReport<T>, PdeError> {
        TapeScope::rollback_on_err(|| {
            // Validate the caller's mesh before an engine-level override. This
            // prevents a malformed specification from being silently repaired by
            // the default engine dimensions.
            p.validate()?;
            if !self.theta.is_finite() || self.theta < 0.5 || self.theta > 1.0 {
                return Err(PdeError::InvalidParameters("theta"));
            }
            let mut q = *p;
            q.nx = self.nx;
            q.nv = self.nv;
            q.nr = self.nr;
            q.nt = self.nt;
            q.validate()?;
            let t = q.expiry;
            // Exact E[\int_0^T v_s ds] = theta_v * T + (v0 - theta_v) * T * phi1(kappa_v * T),
            // smooth across kappa_v = 0 and T = 0 via ou_moments::decay_ratio.
            let integrated = q.theta_v * t + (q.v0 - q.theta_v) * t * decay_ratio(q.kappa_v * t);

            // Exact Var(\int_0^T r_s ds) = sigma_r^2 * T^3 * phi3(a_r * T),
            // smooth across a_r = 0 and T = 0 via ou_moments::integrated_decay_square.
            let rate_var = q.sigma_r * q.sigma_r * t * t * t * integrated_decay_square(q.a_r * t);

            let vol_of_vol = if !q.sigma_v.has_nonzero_derivative_lanes()
                && q.eta_v.has_nonzero_derivative_lanes()
            {
                q.eta_v
            } else if q.sigma_v.has_nonzero_derivative_lanes()
                && q.eta_v.has_nonzero_derivative_lanes()
                && (q.sigma_v - q.eta_v).has_nonzero_derivative_lanes()
            {
                return Err(PdeError::InvalidParameters(
                    "conflicting AD lanes on eta_v and sigma_v",
                ));
            } else {
                q.sigma_v
            };

            if q.expiry.val() == 0.0 {
                if q.expiry.has_nonzero_derivative_lanes() {
                    return Err(PdeError::InvalidParameters(
                        "expiry must be positive for AD expiry sensitivity",
                    ));
                }
                let gap = if q.is_call {
                    q.spot - q.strike
                } else {
                    q.strike - q.spot
                };
                if gap.val() == 0.0 && gap.has_nonzero_derivative_lanes() {
                    return Err(PdeError::InvalidParameters(
                        "non-smooth expiry = 0 ATM kink",
                    ));
                }
                let intrinsic = gap.max_val(T::zero());
                return Ok(Hhw3dAdiReport {
                    price: intrinsic,
                    integrated_variance: integrated,
                    rate_variance: rate_var,
                    grid_nodes: q.nx.saturating_mul(q.nv).saturating_mul(q.nr),
                    mass_error: T::zero(),
                });
            }

            let dynamics = HhwDynamics {
                spot: q.spot,
                v0: q.v0,
                kappa: q.kappa_v,
                theta: q.theta_v,
                vol_of_vol,
                rate_reversion: q.a_r,
                rate_vol: q.sigma_r,
                rho_sv: q.rho_sv,
                rho_sr: q.rho_sr,
                rho_vr: q.rho_vr,
            };
            let cfg = HhwFdConfig {
                nx: q.nx,
                nv: q.nv,
                nr: q.nr,
                nt: q.nt,
                damping_steps: 2.min(q.nt),
            };
            let (fd_val, mass_error) = solve_hhw3d_european(
                &dynamics, &cfg, q.strike, q.expiry, q.is_call, q.r0, q.r_for, self.theta,
            )?;

            let report = Hhw3dAdiReport {
                price: fd_val.price,
                integrated_variance: integrated,
                rate_variance: rate_var,
                grid_nodes: fd_val.grid_nodes,
                mass_error,
            };
            if !report.price.all_lanes_finite()
                || !report.integrated_variance.all_lanes_finite()
                || !report.rate_variance.all_lanes_finite()
                || !report.mass_error.all_lanes_finite()
            {
                return Err(PdeError::SolverFailed("non-finite HHW3D result"));
            }
            Ok(report)
        })
    }

    /// Price and compute first-order AD Greeks (`delta`, `dv0`, `vega`,
    /// `vol_of_vol_vega`, `rho`, `foreign_rho`, `theta`) in a single forward-AD
    /// 3D HHW ADI pass.
    pub fn price_and_ad_greeks(
        &self,
        p: &Hhw3dAdiParams<f64>,
    ) -> Result<Hhw3dAdiGreeksReport, PdeError> {
        p.validate()?;
        if p.expiry == 0.0 {
            return Err(PdeError::InvalidParameters(
                "expiry must be positive for AD Greeks",
            ));
        }
        if p.v0 == 0.0 && (p.sigma_v > 0.0 || (p.sigma_r > 0.0 && p.rho_sr != 0.0)) {
            return Err(PdeError::InvalidParameters(
                "singular v0 = 0 Greek boundary",
            ));
        }
        let vov = Dual::<6>::variable(p.sigma_v, 2);
        let p_ad = Hhw3dAdiParams {
            spot: Dual::<6>::variable(p.spot, 0),
            strike: Dual::from_value(p.strike),
            expiry: Dual::<6>::variable(p.expiry, 5),
            v0: Dual::<6>::variable(p.v0, 1),
            kappa_v: Dual::from_value(p.kappa_v),
            theta_v: Dual::from_value(p.theta_v),
            eta_v: vov,
            sigma_v: vov,
            r0: Dual::<6>::variable(p.r0, 3),
            a_r: Dual::from_value(p.a_r),
            sigma_r: Dual::from_value(p.sigma_r),
            r_for: Dual::<6>::variable(p.r_for, 4),
            rho_sv: Dual::from_value(p.rho_sv),
            rho_sr: Dual::from_value(p.rho_sr),
            rho_vr: Dual::from_value(p.rho_vr),
            is_call: p.is_call,
            nx: p.nx,
            nv: p.nv,
            nr: p.nr,
            nt: p.nt,
        };
        let rep = self.solve(&p_ad)?;
        let dv0 = rep.price.d[1];
        let vega = if p.v0 == 0.0 {
            0.0
        } else {
            2.0 * p.v0.sqrt() * dv0
        };
        let out = Hhw3dAdiGreeksReport {
            price: rep.price.val,
            delta: rep.price.d[0],
            dv0,
            vega,
            vol_of_vol_vega: rep.price.d[2],
            rho: rep.price.d[3],
            foreign_rho: rep.price.d[4],
            theta: -rep.price.d[5],
            integrated_variance: rep.integrated_variance.val,
            rate_variance: rep.rate_variance.val,
            grid_nodes: rep.grid_nodes,
            mass_error: rep.mass_error.val,
        };
        if ![
            out.price,
            out.delta,
            out.dv0,
            out.vega,
            out.vol_of_vol_vega,
            out.rho,
            out.foreign_rho,
            out.theta,
            out.integrated_variance,
            out.rate_variance,
            out.mass_error,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(PdeError::SolverFailed("non-finite HHW3D AD Greeks"));
        }
        Ok(out)
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hhw3dAdiReport<T: Real = f64> {
    pub price: T,
    pub integrated_variance: T,
    pub rate_variance: T,
    pub grid_nodes: usize,
    /// Hull–White discount-bond conservation error $|P_{\mathrm{FD}}(0, T) - e^{-r_0 T}|$.
    pub mass_error: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fd2dAmericanHestonLcpEngine {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub penalty_delta: f64,
}
impl Default for Fd2dAmericanHestonLcpEngine {
    fn default() -> Self {
        Self {
            nx: 80,
            nv: 40,
            nt: 60,
            penalty_delta: 1e-5,
        }
    }
}
impl Fd2dAmericanHestonLcpEngine {
    pub fn new(nx: usize, nv: usize, nt: usize, penalty_delta: f64) -> Result<Self, PdeError> {
        if nx < 3 || nv < 3 || nt < 2 || !penalty_delta.is_finite() || penalty_delta <= 0. {
            return Err(PdeError::InvalidGrid);
        };
        Ok(Self {
            nx,
            nv,
            nt,
            penalty_delta,
        })
    }
    pub fn price<T: Real>(
        &self,
        p: &HestonPdeParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
    ) -> Result<T, PdeError> {
        self.price_with_diagnostics(p, strike, expiry, is_call)
            .map(|report| report.price)
    }

    /// Price an American Heston option using genuine Ikonen–Toivanen (2004, 2009)
    /// Lagrange-multiplier operator-splitting LCP integrated into 2D Heston ADI time stepping,
    /// returning the price together with multiplier positivity and complementarity diagnostics.
    pub fn price_with_diagnostics<T: Real>(
        &self,
        p: &HestonPdeParams<T>,
        strike: T,
        expiry: T,
        is_call: bool,
    ) -> Result<crate::adi::AmericanHestonLcpReport<T>, PdeError> {
        TapeScope::rollback_on_err(|| {
            if self.nx < 3
                || self.nv < 3
                || self.nt < 2
                || !self.penalty_delta.is_finite()
                || self.penalty_delta <= 0.0
            {
                return Err(PdeError::InvalidGrid);
            }
            p.validate()?;
            if !strike.all_lanes_finite()
                || !expiry.all_lanes_finite()
                || strike.val() <= 0.
                || expiry.val() < 0.
            {
                return Err(PdeError::InvalidParameters("strike/expiry"));
            }
            let hp = HestonParams {
                v0: p.v0,
                kappa: p.kappa,
                theta: p.theta,
                sigma_v: p.sigma_v,
                rho: p.rho,
            };
            let engine = crate::adi::Fd2dHestonEngine {
                nx: self.nx,
                nv: self.nv,
                nt: self.nt,
                theta: 0.5,
                scheme: crate::adi::AdiScheme::ModifiedCraigSneyd,
            };
            engine.solve_american_ikonen_toivanen(
                &hp,
                (p.spot, strike, p.r, p.q, expiry),
                is_call,
                self.penalty_delta,
            )
        })
    }
    pub fn price_put<T: Real>(
        &self,
        p: &HestonPdeParams<T>,
        strike: T,
        expiry: T,
    ) -> Result<T, PdeError> {
        self.price(p, strike, expiry, false)
    }
    pub fn price_call<T: Real>(
        &self,
        p: &HestonPdeParams<T>,
        strike: T,
        expiry: T,
    ) -> Result<T, PdeError> {
        self.price(p, strike, expiry, true)
    }
}

pub fn try_price_hhw3d_adi<T: Real>(
    params: &Hhw3dAdiParams<T>,
) -> Result<Hhw3dAdiReport<T>, PdeError> {
    TapeScope::rollback_on_err(|| {
        params.validate()?;
        let engine = Fd3dHestonHullWhiteEngine::new(params.nx, params.nv, params.nr, params.nt)?;
        engine.solve(params)
    })
}
pub fn try_price_american_heston_lcp<T: Real>(
    params: &HestonPdeParams<T>,
    strike: T,
    expiry: T,
    is_call: bool,
) -> Result<T, PdeError> {
    Fd2dAmericanHestonLcpEngine::default().price(params, strike, expiry, is_call)
}
pub fn solve_hhw3d_adi<T: Real>(params: &Hhw3dAdiParams<T>) -> Result<T, PdeError> {
    try_price_hhw3d_adi(params).map(|x| x.price)
}
