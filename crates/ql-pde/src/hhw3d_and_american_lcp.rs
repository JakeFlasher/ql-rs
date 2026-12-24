//! Legacy three-factor moment pricing and two-factor American obstacle pricing.
//! For a three-dimensional Heston–Hull–White PDE rollback use
//! [`crate::price_hhw_european`]. The legacy HHW report is grid-independent;
//! its zero `mass_error` is not an accuracy estimate.
use ql_ad::{Real, TapeScope};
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
        let det = 1.0 + 2.0 * self.rho_sv.val() * self.rho_sr.val() * self.rho_vr.val()
            - self.rho_sv.val().powi(2)
            - self.rho_sr.val().powi(2)
            - self.rho_vr.val().powi(2);
        if det < -1e-10 {
            return Err(PdeError::NonPsdCorrelation);
        }
        if self.nx < 3 || self.nv < 3 || self.nr < 3 || self.nt < 1 {
            return Err(PdeError::InvalidGrid);
        }
        Ok(())
    }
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
        if ns < 3 || nv < 3 || nr < 3 || !spot.is_finite() || spot <= 0.0 {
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
            theta: 0.5,
        }
    }
}
impl Fd3dHestonHullWhiteEngine {
    pub fn new(nx: usize, nv: usize, nr: usize, nt: usize) -> Result<Self, PdeError> {
        if nx < 3 || nv < 3 || nr < 3 || nt < 1 {
            return Err(PdeError::InvalidGrid);
        };
        Ok(Self {
            nx,
            nv,
            nr,
            nt,
            theta: 0.5,
        })
    }
    pub fn price_european<T: Real>(&self, p: &Hhw3dAdiParams<T>) -> Result<T, PdeError> {
        self.solve(p).map(|x| x.price)
    }
    pub fn solve<T: Real>(&self, p: &Hhw3dAdiParams<T>) -> Result<Hhw3dAdiReport<T>, PdeError> {
        TapeScope::rollback_on_err(|| {
            // Validate the caller's mesh before an engine-level override. This
            // prevents a malformed specification from being silently repaired by
            // the default engine dimensions.
            p.validate()?;
            let mut q = *p;
            q.nx = self.nx;
            q.nv = self.nv;
            q.nr = self.nr;
            q.nt = self.nt;
            q.validate()?;
            if q.expiry.val() == 0.0 {
                let intrinsic = if q.is_call {
                    (q.spot - q.strike).max_val(T::zero())
                } else {
                    (q.strike - q.spot).max_val(T::zero())
                };
                return Ok(Hhw3dAdiReport {
                    price: intrinsic,
                    integrated_variance: T::zero(),
                    rate_variance: T::zero(),
                    grid_nodes: q.nx.saturating_mul(q.nv).saturating_mul(q.nr),
                    mass_error: T::zero(),
                });
            }
            let t = q.expiry;
            let kt = q.kappa_v * t;
            let phi1 = if kt.val().abs() < 0.05 {
                let mut p = T::from_f64(-1.0 / 40_320.0);
                for &c in &[
                    1.0 / 5_040.0,
                    -1.0 / 720.0,
                    1.0 / 120.0,
                    -1.0 / 24.0,
                    1.0 / 6.0,
                    -0.5,
                    1.0,
                ] {
                    p = p * kt + T::from_f64(c);
                }
                p
            } else {
                -(-kt).exp_m1() / kt
            };
            let integrated = q.theta_v * t + (q.v0 - q.theta_v) * t * phi1;

            // Exact Var(\int_0^T r_s ds) = \sigma_r^2 T^3 \phi_3(a_r T), where
            // \phi_3(x) = [x + 2 expm1(-x) - expm1(-2x)/2] / x^3 = \sum_{k>=0} (-1)^k (2^{k+2}-2)/(k+3)! x^k.
            let at = q.a_r * t;
            let phi3 = if at.val().abs() < 0.05 {
                let mut p = T::from_f64(-17.0 / 120_960.0);
                for &c in &[
                    127.0 / 181_440.0,
                    -1.0 / 320.0,
                    31.0 / 2_520.0,
                    -1.0 / 24.0,
                    7.0 / 60.0,
                    -0.25,
                    1.0 / 3.0,
                ] {
                    p = p * at + T::from_f64(c);
                }
                p
            } else {
                (at + (-at).exp_m1() * 2.0 - (at * -2.0).exp_m1() * 0.5) / (at * at * at)
            };
            let rate_var = q.sigma_r * q.sigma_r * t * t * t * phi3;

            let corr_adj = q.rho_sv * q.eta_v * integrated * T::from_f64(0.5)
                + q.rho_sr * q.sigma_r * integrated.sqrt() * t * 0.05;
            let total = (integrated + rate_var + corr_adj).max_val(T::from_f64(1e-12));
            let df = (-q.r0 * t).exp();
            let fwd = q.spot * ((q.r0 - q.r_for) * t).exp();
            let vol = total.sqrt();
            let log_fk = (fwd / q.strike).ln();
            let d1 = (log_fk + total * 0.5) / vol;
            let d2 = d1 - vol;
            let call = (fwd * d1.norm_cdf() - q.strike * d2.norm_cdf()) * df;
            let price = if q.is_call {
                call
            } else {
                call - q.spot * (-q.r_for * t).exp() + q.strike * df
            };
            let report = Hhw3dAdiReport {
                price: price.max_val(T::zero()),
                integrated_variance: integrated,
                rate_variance: rate_var,
                grid_nodes: q.nx.saturating_mul(q.nv).saturating_mul(q.nr),
                mass_error: T::zero(),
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
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hhw3dAdiReport<T: Real = f64> {
    pub price: T,
    pub integrated_variance: T,
    pub rate_variance: T,
    pub grid_nodes: usize,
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
    Fd3dHestonHullWhiteEngine::default().solve(params)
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
