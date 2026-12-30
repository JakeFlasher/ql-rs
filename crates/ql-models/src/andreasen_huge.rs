//! Andreasen–Huge (2010) arbitrage-free multi-slice volatility calibration,
//! continuous forward-PDE inter-expiry interpolation, and implied/local
//! volatility surface adapters.
//!
//! Reference: QuantLib `ql/termstructures/volatility/equityfx/`
//! `{andreasenhugevolatilityinterpl,andreasenhugevolatilityadapter,andreasenhugelocalvoladapter}.{hpp,cpp}`
//! and J. Andreasen & B. Huge (2010), *"Volatility Interpolation"*, Risk.

use crate::ModelsError;
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Generic Black implied volatility / total variance surface trait.
pub trait BlackVolSurface<T: Real = f64>: Send + Sync {
    /// Total Black variance $\sigma_{\text{impl}}^2(t, K) \cdot t$.
    fn black_variance(&self, t: f64, strike: T) -> Result<T, ModelsError>;

    /// Black implied volatility $\sigma_{\text{impl}}(t, K)$.
    fn black_vol(&self, t: f64, strike: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "BlackVolSurface::black_vol requires finite positive expiry t",
                ));
            }
            let var = self.black_variance(t, strike)?;
            Ok((var / T::from_f64(t)).max_val(T::zero()).sqrt())
        })
    }
}

/// Generic Dupire / local volatility surface trait $\sigma_{\text{LV}}(t, S)$.
pub trait LocalVolSurface<T: Real = f64>: Send + Sync {
    /// Instantaneous local volatility $\sigma_{\text{LV}}(t, S)$ at time `t` and spot `S`.
    fn local_vol(&self, t: f64, spot: T) -> Result<T, ModelsError>;
}

/// Constant local volatility surface $\sigma_{\text{LV}}(t, S) \equiv \sigma_0$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConstantLocalVolSurface<T: Real = f64> {
    pub vol: T,
}

impl<T: Real> ConstantLocalVolSurface<T> {
    pub fn try_new(vol: T) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !vol.all_lanes_finite() || vol.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "ConstantLocalVolSurface requires finite nonnegative volatility",
                ));
            }
            Ok(Self { vol })
        })
    }

    pub fn new(vol: T) -> Self {
        Self::try_new(vol).expect("valid constant local volatility")
    }
}

impl<T: Real> LocalVolSurface<T> for ConstantLocalVolSurface<T> {
    fn local_vol(&self, t: f64, spot: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "local_vol query requires finite t >= 0 and positive spot",
                ));
            }
            Ok(self.vol)
        })
    }
}

/// Closure-backed [`LocalVolSurface`] adapter.
#[derive(Clone, Copy, Debug)]
pub struct FnLocalVolSurface<F>(pub F);

impl<T: Real, F: Fn(f64, T) -> T + Send + Sync> LocalVolSurface<T> for FnLocalVolSurface<F> {
    fn local_vol(&self, t: f64, spot: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "local_vol query requires finite t >= 0 and positive spot",
                ));
            }
            let out = (self.0)(t, spot);
            if !out.all_lanes_finite() || out.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "local_vol closure returned negative or non-finite volatility",
                ));
            }
            Ok(out)
        })
    }
}

/// Discrete strike-grid local volatility interpolation mode matching
/// `QuantLib::AndreasenHugeVolatilityInterpl::InterpolationType`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AndreasenHugeInterpolationType {
    PiecewiseConstant,
    Linear,
    #[default]
    CubicSpline,
}

/// Option calibration mode matching
/// `QuantLib::AndreasenHugeVolatilityInterpl::CalibrationType`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AndreasenHugeCalibrationType {
    #[default]
    Call,
    Put,
    CallPut,
}

/// Expiry specification for an [`AndreasenHugeQuote`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AndreasenHugeExpiry {
    Dated(Date),
    Timed(f64),
}

/// Market observation payload for an [`AndreasenHugeQuote`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AndreasenHugeQuoteValue {
    ImpliedVol(f64),
    OptionPrice { price: f64, is_call: bool },
}

/// Single market option quote on a sparse or rectangular `(expiry, strike)` set.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AndreasenHugeQuote {
    pub expiry: AndreasenHugeExpiry,
    pub strike: f64,
    pub quote: AndreasenHugeQuoteValue,
}

impl AndreasenHugeQuote {
    pub fn from_dated_vol(expiry: Date, strike: f64, implied_vol: f64) -> Self {
        Self {
            expiry: AndreasenHugeExpiry::Dated(expiry),
            strike,
            quote: AndreasenHugeQuoteValue::ImpliedVol(implied_vol),
        }
    }

    pub fn from_dated_price(expiry: Date, strike: f64, price: f64, is_call: bool) -> Self {
        Self {
            expiry: AndreasenHugeExpiry::Dated(expiry),
            strike,
            quote: AndreasenHugeQuoteValue::OptionPrice { price, is_call },
        }
    }

    pub fn from_timed_vol(expiry_time: f64, strike: f64, implied_vol: f64) -> Self {
        Self {
            expiry: AndreasenHugeExpiry::Timed(expiry_time),
            strike,
            quote: AndreasenHugeQuoteValue::ImpliedVol(implied_vol),
        }
    }

    pub fn from_timed_price(expiry_time: f64, strike: f64, price: f64, is_call: bool) -> Self {
        Self {
            expiry: AndreasenHugeExpiry::Timed(expiry_time),
            strike,
            quote: AndreasenHugeQuoteValue::OptionPrice { price, is_call },
        }
    }
}

/// Configuration for [`AndreasenHugeCalibration`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AndreasenHugeConfig {
    pub interpolation_type: AndreasenHugeInterpolationType,
    pub calibration_type: AndreasenHugeCalibrationType,
    pub n_grid_points: usize,
    pub min_strike: Option<f64>,
    pub max_strike: Option<f64>,
    pub max_iterations: usize,
    pub root_eps: f64,
    pub f_eps: f64,
    pub g_eps: f64,
}

impl Default for AndreasenHugeConfig {
    fn default() -> Self {
        Self {
            interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
            calibration_type: AndreasenHugeCalibrationType::Call,
            n_grid_points: 500,
            min_strike: None,
            max_strike: None,
            max_iterations: 500,
            root_eps: 1e-12,
            f_eps: 1e-10,
            g_eps: 1e-10,
        }
    }
}

#[derive(Clone, Debug)]
struct TriBandOp {
    lower: Vec<f64>,
    diag: Vec<f64>,
    upper: Vec<f64>,
}

impl TriBandOp {
    fn apply(&self, r: &[f64]) -> Vec<f64> {
        let n = r.len();
        let mut out = vec![0.0; n];
        if n == 0 {
            return out;
        }
        out[0] = self.diag[0] * r[0] + if n > 1 { self.upper[0] * r[1] } else { 0.0 };
        for i in 1..n.saturating_sub(1) {
            out[i] = self.lower[i] * r[i - 1] + self.diag[i] * r[i] + self.upper[i] * r[i + 1];
        }
        if n > 1 {
            out[n - 1] = self.lower[n - 1] * r[n - 2] + self.diag[n - 1] * r[n - 1];
        }
        out
    }

    /// Solve `(I + a * self) * u = rhs` via Thomas algorithm, matching
    /// `QuantLib::TripleBandLinearOp::solve_splitting(rhs, a, 1.0)`.
    fn solve_splitting(&self, rhs: &[f64], a: f64) -> Vec<f64> {
        let n = rhs.len();
        let mut result = vec![0.0; n];
        if n == 0 {
            return result;
        }
        let mut temp = vec![0.0; n];
        let mut beta = 1.0 + a * self.diag[0];
        beta = 1.0 / beta;
        result[0] = rhs[0] * beta;
        for j in 1..n {
            temp[j] = a * self.upper[j - 1] * beta;
            beta = 1.0 + a * (self.diag[j] - temp[j] * self.lower[j]);
            beta = 1.0 / beta;
            result[j] = (rhs[j] - a * self.lower[j] * result[j - 1]) * beta;
        }
        for j in (0..n.saturating_sub(1)).rev() {
            result[j] -= temp[j + 1] * result[j + 1];
        }
        result
    }
}

#[derive(Clone, Debug)]
struct AhMesherAndOps {
    grid_points: Vec<f64>,
    d2cdk2_op: TriBandOp,
}

impl AhMesherAndOps {
    /// Matches `QuantLib::Concentrating1dMesher(start, end, n, pair(0.0, 0.025), false)`
    /// and `FirstDerivativeOp` / `SecondDerivativeOp`.
    fn new(start: f64, end: f64, n: usize) -> Self {
        let density = 0.025 * (end - start);
        let c1 = (start / density).asinh();
        let c2 = (end / density).asinh();
        let dx = 1.0 / (n - 1) as f64;
        let mut grid_points = vec![0.0; n];
        grid_points[0] = start;
        grid_points[n - 1] = end;
        for (i, gp) in grid_points.iter_mut().enumerate().take(n - 1).skip(1) {
            let li = i as f64 * dx;
            *gp = density * (c1 * (1.0 - li) + c2 * li).sinh();
        }
        // Interior rows use K²∂²/∂K² = ∂²/∂x² − ∂/∂x, x = ln(K/F).
        // Zero boundary rows leave the endpoint payoffs fixed at intrinsic.
        let mut d2_lower = vec![0.0; n];
        let mut d2_diag = vec![0.0; n];
        let mut d2_upper = vec![0.0; n];
        for i in 1..n - 1 {
            let hm = grid_points[i] - grid_points[i - 1];
            let hp = grid_points[i + 1] - grid_points[i];
            let left = hm * (hm + hp);
            let center = hm * hp;
            let right = hp * (hm + hp);
            d2_lower[i] = 2.0 / left + hp / left;
            d2_diag[i] = -2.0 / center - (hp - hm) / center;
            d2_upper[i] = 2.0 / right - hm / right;
        }
        Self {
            grid_points,
            d2cdk2_op: TriBandOp {
                lower: d2_lower,
                diag: d2_diag,
                upper: d2_upper,
            },
        }
    }

    fn build_map_t(&self, z: &[f64]) -> TriBandOp {
        let n = z.len();
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        for i in 1..n - 1 {
            lower[i] = -z[i] * self.d2cdk2_op.lower[i];
            diag[i] = -z[i] * self.d2cdk2_op.diag[i];
            upper[i] = -z[i] * self.d2cdk2_op.upper[i];
        }
        TriBandOp { lower, diag, upper }
    }
}

/// Natural cubic spline (`SecondDerivative = 0` at both ends) with optional
/// Dougherty–Edelman–Hyman monotonicity filter, matching
/// `QuantLib::CubicNaturalSpline` and `QuantLib::MonotonicCubicNaturalSpline`.
#[derive(Clone, Debug)]
struct QuantLibCubicSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

impl QuantLibCubicSpline {
    fn build(x: &[f64], y: &[f64], monotonic: bool) -> Self {
        let n = x.len();
        debug_assert!(n >= 2 && y.len() == n);
        let mut dx = vec![0.0; n - 1];
        let mut s = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            dx[i] = x[i + 1] - x[i];
            s[i] = (y[i + 1] - y[i]) / dx[i];
        }

        let mut tmp = vec![0.0; n];
        if n == 2 {
            tmp[0] = s[0];
            tmp[1] = s[0];
        } else {
            let mut lower = vec![0.0; n];
            let mut diag = vec![0.0; n];
            let mut upper = vec![0.0; n];
            let mut rhs = vec![0.0; n];

            diag[0] = 2.0;
            upper[0] = 1.0;
            rhs[0] = 3.0 * s[0];

            for i in 1..(n - 1) {
                lower[i] = dx[i];
                diag[i] = 2.0 * (dx[i] + dx[i - 1]);
                upper[i] = dx[i - 1];
                rhs[i] = 3.0 * (dx[i] * s[i - 1] + dx[i - 1] * s[i]);
            }

            lower[n - 1] = 1.0;
            diag[n - 1] = 2.0;
            rhs[n - 1] = 3.0 * s[n - 2];

            // Solve L * tmp = rhs via Thomas algorithm
            let mut c_prime = vec![0.0; n];
            let mut d_prime = vec![0.0; n];
            c_prime[0] = upper[0] / diag[0];
            d_prime[0] = rhs[0] / diag[0];
            for i in 1..n {
                let denom = diag[i] - lower[i] * c_prime[i - 1];
                c_prime[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
                d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
            }
            tmp[n - 1] = d_prime[n - 1];
            for i in (0..(n - 1)).rev() {
                tmp[i] = d_prime[i] - c_prime[i] * tmp[i + 1];
            }
        }

        if monotonic {
            for i in 0..n {
                let correction = if i == 0 {
                    if tmp[0] * s[0] > 0.0 {
                        tmp[0].signum() * tmp[0].abs().min((3.0 * s[0]).abs())
                    } else {
                        0.0
                    }
                } else if i == n - 1 {
                    if tmp[n - 1] * s[n - 2] > 0.0 {
                        tmp[n - 1].signum() * tmp[n - 1].abs().min((3.0 * s[n - 2]).abs())
                    } else {
                        0.0
                    }
                } else {
                    let pm = (s[i - 1] * dx[i] + s[i] * dx[i - 1]) / (dx[i - 1] + dx[i]);
                    let mut m = 3.0 * s[i - 1].abs().min(s[i].abs()).min(pm.abs());
                    if i > 1 && (s[i - 1] - s[i - 2]) * (s[i] - s[i - 1]) > 0.0 {
                        let pd = (s[i - 1] * (2.0 * dx[i - 1] + dx[i - 2]) - s[i - 2] * dx[i - 1])
                            / (dx[i - 2] + dx[i - 1]);
                        if pm * pd > 0.0 && pm * (s[i - 1] - s[i - 2]) > 0.0 {
                            m = m.max(1.5 * pm.abs().min(pd.abs()));
                        }
                    }
                    if i + 2 < n && (s[i] - s[i - 1]) * (s[i + 1] - s[i]) > 0.0 {
                        let pu = (s[i] * (2.0 * dx[i] + dx[i + 1]) - s[i + 1] * dx[i])
                            / (dx[i] + dx[i + 1]);
                        if pm * pu > 0.0 && -pm * (s[i] - s[i - 1]) > 0.0 {
                            m = m.max(1.5 * pm.abs().min(pu.abs()));
                        }
                    }
                    if tmp[i] * pm > 0.0 {
                        tmp[i].signum() * tmp[i].abs().min(m)
                    } else {
                        0.0
                    }
                };
                tmp[i] = correction;
            }
        }

        let mut a = vec![0.0; n - 1];
        let mut b = vec![0.0; n - 1];
        let mut c = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            a[i] = tmp[i];
            b[i] = (3.0 * s[i] - tmp[i + 1] - 2.0 * tmp[i]) / dx[i];
            c[i] = (tmp[i + 1] + tmp[i] - 2.0 * s[i]) / (dx[i] * dx[i]);
        }

        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            a,
            b,
            c,
        }
    }

    #[inline]
    fn locate(&self, xv: f64) -> usize {
        let n = self.x.len();
        if xv < self.x[0] {
            0
        } else if xv >= self.x[n - 1] {
            n - 2
        } else {
            self.x
                .partition_point(|&knot| knot <= xv)
                .saturating_sub(1)
                .min(n - 2)
        }
    }

    #[inline]
    fn eval(&self, xv: f64) -> f64 {
        let j = self.locate(xv);
        let d = xv - self.x[j];
        self.y[j] + d * (self.a[j] + d * (self.b[j] + d * self.c[j]))
    }

    #[inline]
    fn option_price_ad<T: Real>(&self, xv: T, is_call: bool) -> T {
        let j = self.locate(xv.val());
        let d = xv - T::from_f64(self.x[j]);
        let premium = T::from_f64(self.y[j])
            + d * (T::from_f64(self.a[j])
                + d * (T::from_f64(self.b[j]) + d * T::from_f64(self.c[j])));
        match (self.x[j] < 1., is_call) {
            (true, true) => premium + (T::one() - xv),
            (false, false) => premium + (xv - T::one()),
            _ => premium,
        }
    }
}

#[derive(Clone, Debug)]
struct QuantLibLinearInterp {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl QuantLibLinearInterp {
    fn new(x: Vec<f64>, y: Vec<f64>) -> Self {
        Self { x, y }
    }

    #[inline]
    fn locate(&self, xv: f64) -> usize {
        let n = self.x.len();
        if xv < self.x[0] {
            0
        } else if xv >= self.x[n - 1] {
            n - 2
        } else {
            self.x
                .partition_point(|&knot| knot <= xv)
                .saturating_sub(1)
                .min(n - 2)
        }
    }

    #[inline]
    fn eval(&self, xv: f64) -> f64 {
        let n = self.x.len();
        if n == 1 {
            return self.y[0];
        }
        let j = self.locate(xv);
        let dx = self.x[j + 1] - self.x[j];
        self.y[j] + (xv - self.x[j]) * (self.y[j + 1] - self.y[j]) / dx
    }

    #[inline]
    fn eval_ad<T: Real>(&self, xv: T) -> T {
        let n = self.x.len();
        if n == 1 {
            return T::from_f64(self.y[0]);
        }
        let j = self.locate(xv.val());
        let dx = self.x[j + 1] - self.x[j];
        T::from_f64(self.y[j])
            + (xv - T::from_f64(self.x[j])) * T::from_f64((self.y[j + 1] - self.y[j]) / dx)
    }
}

fn interpolate_sigma_on_grid(
    ln_market_strikes: &[f64],
    sig: &[f64],
    grid_points: &[f64],
    interp_type: AndreasenHugeInterpolationType,
) -> Vec<f64> {
    let m = ln_market_strikes.len();
    let effective_type = if m > 1 {
        interp_type
    } else {
        AndreasenHugeInterpolationType::PiecewiseConstant
    };
    let k_min = ln_market_strikes[0];
    let k_max = ln_market_strikes[m - 1];

    match effective_type {
        AndreasenHugeInterpolationType::CubicSpline => {
            let spline = QuantLibCubicSpline::build(ln_market_strikes, sig, false);
            grid_points
                .iter()
                .map(|&lk| {
                    let v = spline.eval(lk.clamp(k_min, k_max));
                    0.5 * v * v
                })
                .collect()
        }
        AndreasenHugeInterpolationType::Linear => {
            let lin = QuantLibLinearInterp::new(ln_market_strikes.to_vec(), sig.to_vec());
            grid_points
                .iter()
                .map(|&lk| {
                    let v = lin.eval(lk.clamp(k_min, k_max));
                    0.5 * v * v
                })
                .collect()
        }
        AndreasenHugeInterpolationType::PiecewiseConstant => {
            if m == 1 {
                let z0 = 0.5 * sig[0] * sig[0];
                return vec![z0; grid_points.len()];
            }
            let mut knots = vec![0.0; m];
            for i in 0..(m - 1) {
                knots[i] = 0.5 * (ln_market_strikes[i] + ln_market_strikes[i + 1]);
            }
            knots[m - 1] = ln_market_strikes[m - 1];
            grid_points
                .iter()
                .map(|&lk| {
                    let xc = lk.clamp(k_min, k_max);
                    let v = if xc <= knots[0] {
                        sig[0]
                    } else {
                        let idx = knots.partition_point(|&kn| kn < xc).min(m - 1);
                        sig[idx]
                    };
                    0.5 * v * v
                })
                .collect()
        }
    }
}

#[derive(Clone, Debug)]
struct SliceCostData {
    market_npvs: Vec<f64>,
    market_vegas: Vec<f64>,
    ln_market_strikes: Vec<f64>,
    previous_npvs: Vec<f64>,
    dt: f64,
    interp_type: AndreasenHugeInterpolationType,
}

impl SliceCostData {
    fn solve_for(&self, mesher: &AhMesherAndOps, dt: f64, sig: &[f64], b: &[f64]) -> Vec<f64> {
        let z = interpolate_sigma_on_grid(
            &self.ln_market_strikes,
            sig,
            &mesher.grid_points,
            self.interp_type,
        );
        let map_t = mesher.build_map_t(&z);
        map_t.solve_splitting(b, dt)
    }

    fn values(&self, mesher: &AhMesherAndOps, sig: &[f64]) -> Vec<f64> {
        let new_npvs = self.solve_for(mesher, self.dt, sig, &self.previous_npvs);
        let spline = QuantLibCubicSpline::build(&mesher.grid_points, &new_npvs, true);
        self.ln_market_strikes
            .iter()
            .zip(self.market_npvs.iter())
            .map(|(&k, &mkt)| spline.eval(k) - mkt)
            .collect()
    }

    fn vega_errors(&self, mesher: &AhMesherAndOps, sig: &[f64]) -> Vec<f64> {
        self.values(mesher, sig)
            .into_iter()
            .zip(self.market_vegas.iter())
            .map(|(diff, &vega)| diff / vega.max(1e-16))
            .collect()
    }
}

/// Positivity-constrained Levenberg–Marquardt optimizer matching QuantLib's
/// `LevenbergMarquardt` + `PositiveConstraint` + `EndCriteria`.
fn optimize_positive_lm<F>(
    m: usize,
    eval_res: F,
    max_iter: usize,
    root_eps: f64,
    f_eps: f64,
    g_eps: f64,
) -> Result<Vec<f64>, ModelsError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let mut x = vec![0.25; m];
    let mut r_vec = eval_res(&x);
    let n_res = r_vec.len();
    if r_vec.iter().any(|v| !v.is_finite()) {
        return Err(ModelsError::CalibrationFailed(
            "non-finite initial residual in Andreasen-Huge slice calibration",
        ));
    }
    let mut cost: f64 = r_vec.iter().map(|v| v * v).sum();
    let mut lambda = 1e-4_f64;
    let mut stationary_steps = 0usize;

    for _ in 0..max_iter.max(1) {
        let r_norm = cost.sqrt();
        if r_norm <= 1e-15 {
            break;
        }
        // Central finite-difference Jacobian (1 column per slice strike)
        let mut j_mat = DMatrix::<f64>::zeros(n_res, m);
        let mut x_pert = x.clone();
        for col in 0..m {
            let h = (1e-7 * x[col].max(1.0)).min(0.5 * x[col]).max(1e-9);
            x_pert[col] = x[col] + h;
            let r_up = eval_res(&x_pert);
            x_pert[col] = (x[col] - h).max(1e-8);
            let h_eff = (x[col] + h) - x_pert[col];
            let r_dn = eval_res(&x_pert);
            x_pert[col] = x[col];
            for row in 0..n_res {
                j_mat[(row, col)] = (r_up[row] - r_dn[row]) / h_eff;
            }
        }
        let r_dv = DVector::from_column_slice(&r_vec);
        let jt = j_mat.transpose();
        let grad = &jt * &r_dv;
        // MINPACK column-normalized gradient cosine max_j |J_j^T r| / (||J_j|| * ||r||)
        let mut max_cos = 0.0_f64;
        for col in 0..m {
            let col_norm = j_mat.column(col).norm();
            if col_norm > 0.0 && r_norm > 0.0 {
                max_cos = max_cos.max(grad[col].abs() / (col_norm * r_norm));
            }
        }
        if max_cos <= g_eps.min(1e-13) {
            break;
        }
        let jtj = &jt * &j_mat;

        let mut accepted = false;
        for _ in 0..36 {
            let mut damped = jtj.clone();
            for i in 0..m {
                let diag_scale = damped[(i, i)].max(1e-12);
                damped[(i, i)] += lambda * diag_scale + 1e-18;
            }
            let neg_grad = -&grad;
            let step = match damped.clone().qr().solve(&neg_grad) {
                Some(s) => s,
                None => match damped.svd(true, true).solve(&neg_grad, 1e-14) {
                    Ok(s) => s,
                    Err(_) => break,
                },
            };
            let step_norm = step.norm();
            if step_norm <= root_eps.min(1e-14) {
                accepted = true;
                stationary_steps = 100;
                break;
            }

            // QuantLib PositiveConstraint backtracking: scale step until strictly positive
            let mut alpha = 1.0_f64;
            let mut trial = vec![0.0; m];
            for _ in 0..64 {
                let mut ok = true;
                for i in 0..m {
                    trial[i] = x[i] + alpha * step[i];
                    if !trial[i].is_finite() || trial[i] <= 1e-7 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    break;
                }
                alpha *= 0.5;
            }
            if trial.iter().any(|&v| !v.is_finite() || v <= 1e-7) {
                for i in 0..m {
                    trial[i] = (x[i] + alpha * step[i]).max(1e-6);
                }
            }

            let r_trial = eval_res(&trial);
            if r_trial.iter().all(|v| v.is_finite()) {
                let trial_cost: f64 = r_trial.iter().map(|v| v * v).sum();
                if trial_cost < cost {
                    let abs_improve = cost - trial_cost;
                    let prev_cost = cost;
                    x = trial;
                    r_vec = r_trial;
                    cost = trial_cost;
                    lambda = (lambda * 0.25).max(1e-14);
                    accepted = true;
                    if (abs_improve <= f_eps * prev_cost && cost.sqrt() <= f_eps)
                        || (alpha * step_norm) <= root_eps
                    {
                        stationary_steps += 1;
                    } else {
                        stationary_steps = 0;
                    }
                    break;
                }
            }
            lambda = (lambda * 8.0).min(1e15);
        }

        if !accepted || stationary_steps >= 8 {
            break;
        }
    }

    Ok(x)
}

#[derive(Clone, Debug)]
struct CalibratedSlice {
    put_npvs_prior: Vec<f64>,
    call_npvs_prior: Vec<f64>,
    sigmas: Vec<f64>,
    ln_market_strikes: Vec<f64>,
    interp_type: AndreasenHugeInterpolationType,
}

impl CalibratedSlice {
    fn prices(&self, mesher: &AhMesherAndOps, dt: f64) -> (Vec<f64>, Vec<f64>) {
        let (calls, op) = self.solve_for_with_op(mesher, dt, &self.call_npvs_prior);
        let puts = op.solve_splitting(&self.put_npvs_prior, dt);
        (calls, puts)
    }

    fn solve_for_with_op(
        &self,
        mesher: &AhMesherAndOps,
        dt: f64,
        b: &[f64],
    ) -> (Vec<f64>, TriBandOp) {
        let z = interpolate_sigma_on_grid(
            &self.ln_market_strikes,
            &self.sigmas,
            &mesher.grid_points,
            self.interp_type,
        );
        let map_t = mesher.build_map_t(&z);
        let u = map_t.solve_splitting(b, dt);
        (u, map_t)
    }
}

/// Interpolate in K/F so that put–call parity is affine. Use the directly
/// solved OTM premium on each side to avoid subtracting two large ITM values.
fn price_spline(
    grid: &[f64],
    calls: &[f64],
    puts: &[f64],
) -> Result<QuantLibCubicSpline, ModelsError> {
    let n = grid.len();
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut secants: Vec<f64> = Vec::with_capacity(n - 1);
    for (i, &log_strike) in grid.iter().enumerate() {
        let strike = log_strike.exp();
        let premium = if strike < 1. { puts[i] } else { calls[i] };
        if !premium.is_finite() || !strike.is_finite() || x.last().is_some_and(|&a| strike <= a) {
            return Err(ModelsError::CalibrationFailed(
                "Invalid Andreasen-Huge price grid",
            ));
        }
        let premium = premium.max(0.);
        // Each segment stores puts for a left strike below one, calls
        // otherwise. Only change the affine parity term at the crossing.
        // Compare both hull slopes in the same coordinates.

        while let Some(&prev) = x.last() {
            let level = if prev < 1. && strike >= 1. {
                premium + (strike - 1.)
            } else {
                premium
            };
            let slope = (level - y[y.len() - 1]) / (strike - prev);
            if secants.last().is_none_or(|&before| {
                let shift = f64::from(x[x.len() - 2] < 1. && prev >= 1.);
                before - shift <= slope
            }) {
                secants.push(slope);
                break;
            }
            x.pop();
            y.pop();
            secants.pop();
        }
        x.push(strike);
        y.push(premium);
    }

    // Weighted harmonic means of the OTM secants give a shared nodal slope.
    let derivative = |i: usize| {
        let h = x[i] - x[i - 1];
        let w = x[i + 1] - x[i];
        let shift = f64::from(x[i - 1] < 1. && x[i] >= 1.);
        let u = secants[i - 1] - shift;
        let v = secants[i];
        let d = if u == 0. || v == 0. {
            0.
        } else {
            (h + w) * u * v / (h * u + w * v)
        };
        d.clamp(u, v)
    };
    let mut a = secants.clone();
    let mut b = vec![0.; a.len()];
    let mut c = vec![0.; a.len()];
    // Keep a secant when the four-point stencil touches an absorbing endpoint.
    // Convexity at both ends of a cubic requires 2L >= R and 2R >= L,
    // where L and R are the distances of the endpoint slopes from the secant.
    for i in 2..secants.len().saturating_sub(2) {
        let h = x[i + 1] - x[i];
        let left = secants[i] - derivative(i);
        let shift = f64::from(x[i] < 1. && x[i + 1] >= 1.);
        let right = (derivative(i + 1) + shift) - secants[i];
        let l = left.min(2. * right);
        let r = right.min(2. * left);
        a[i] -= l;
        b[i] = (2. * l - r) / h;
        c[i] = (r - l) / (h * h);
    }
    Ok(QuantLibCubicSpline { x, y, a, b, c })
}

#[derive(Clone, Debug)]
struct CachedLocalVolSlice {
    fwd: f64,
    interp: QuantLibLinearInterp,
}

/// Calibrated Andreasen–Huge multi-slice volatility interpolator matching
/// `QuantLib::AndreasenHugeVolatilityInterpl`.
pub struct AndreasenHugeCalibration {
    spot: f64,
    r_curve: Arc<dyn YieldTermStructure<f64>>,
    q_curve: Arc<dyn YieldTermStructure<f64>>,
    day_counter: DayCounter,
    config: AndreasenHugeConfig,
    strikes: Vec<f64>,
    expiry_dates: Vec<Option<Date>>,
    expiry_times: Vec<f64>,
    min_strike: f64,
    max_strike: f64,
    min_error: f64,
    max_error: f64,
    avg_error: f64,
    mesher: AhMesherAndOps,
    slices: Vec<CalibratedSlice>,
    price_cache: RwLock<HashMap<u64, Arc<QuantLibCubicSpline>>>,
    local_vol_cache: RwLock<HashMap<u64, CachedLocalVolSlice>>,
}

impl std::fmt::Debug for AndreasenHugeCalibration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AndreasenHugeCalibration")
            .field("spot", &self.spot)
            .field("expiry_times", &self.expiry_times)
            .field("min_strike", &self.min_strike)
            .field("max_strike", &self.max_strike)
            .field("min_error", &self.min_error)
            .field("max_error", &self.max_error)
            .field("avg_error", &self.avg_error)
            .finish()
    }
}

fn black76_npv_and_vega(
    fwd: f64,
    strike: f64,
    vol: f64,
    t: f64,
    df: f64,
    is_call: bool,
) -> (f64, f64) {
    let npv = ql_vol::black76_price(fwd, strike, vol, t, df, is_call);
    let sqrt_t = t.sqrt();
    let std_dev = (vol * sqrt_t).max(1e-15);
    let d1 = ((fwd / strike).ln() + 0.5 * std_dev * std_dev) / std_dev;
    let vega = df * fwd * d1.norm_pdf() * sqrt_t;
    (npv, vega.max(1e-12 * df * fwd))
}

impl AndreasenHugeCalibration {
    /// Calibrate sequential 1-step forward Dupire slices to an arbitrary sparse or
    /// irregular set of dated/timed `(expiry, strike, vol_or_price)` quotes.
    pub fn calibrate(
        quotes: &[AndreasenHugeQuote],
        spot: f64,
        r_curve: Arc<dyn YieldTermStructure<f64>>,
        q_curve: Arc<dyn YieldTermStructure<f64>>,
        day_counter: DayCounter,
        config: AndreasenHugeConfig,
    ) -> Result<Self, ModelsError> {
        if quotes.is_empty() || config.n_grid_points < 4 {
            return Err(ModelsError::InvalidInput(
                "Andreasen-Huge calibration requires non-empty quotes and n_grid_points >= 4",
            ));
        }
        if std::alloc::Layout::array::<f64>(config.n_grid_points).is_err() {
            return Err(ModelsError::InvalidInput(
                "Andreasen-Huge grid exceeds addressable storage",
            ));
        }
        if !spot.is_finite() || spot <= 0.0 {
            return Err(ModelsError::InvalidInput(
                "Andreasen-Huge calibration requires finite positive spot",
            ));
        }

        let ref_date = r_curve.reference_date();
        struct ResolvedQuote {
            expiry_time: f64,
            expiry_date: Option<Date>,
            strike: f64,
            quote: AndreasenHugeQuoteValue,
        }

        let same_strike = |s: f64, k: f64| (s - k).abs() <= 42.0 * f64::EPSILON * s;
        let mut resolved = Vec::with_capacity(quotes.len());
        let mut unique_strikes: Vec<f64> = Vec::new();
        let mut unique_expiries: Vec<(f64, Option<Date>)> = Vec::new();

        for q in quotes {
            if !q.strike.is_finite() || q.strike <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge quote strike must be finite and positive",
                ));
            }
            let (t, d_opt) = match q.expiry {
                AndreasenHugeExpiry::Dated(d) => {
                    let yf = day_counter.year_fraction(ref_date, d, None, None);
                    (yf, Some(d))
                }
                AndreasenHugeExpiry::Timed(t) => (t, None),
            };
            if !t.is_finite() || t <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge quote expiry must be strictly after reference date (t > 0)",
                ));
            }
            match q.quote {
                AndreasenHugeQuoteValue::ImpliedVol(v) => {
                    if !v.is_finite() || v <= 0.0 {
                        return Err(ModelsError::InvalidInput(
                            "Andreasen-Huge implied vol quote must be finite and positive",
                        ));
                    }
                }
                AndreasenHugeQuoteValue::OptionPrice { price, .. } => {
                    if !price.is_finite() || price < 0.0 {
                        return Err(ModelsError::InvalidInput(
                            "Andreasen-Huge option price quote must be finite and nonnegative",
                        ));
                    }
                }
            }

            if !unique_strikes.iter().any(|&s| same_strike(s, q.strike)) {
                unique_strikes.push(q.strike);
            }
            if !unique_expiries
                .iter()
                .any(|&(et, _)| (et - t).abs() <= 42.0 * f64::EPSILON * et.max(1.0))
            {
                unique_expiries.push((t, d_opt));
            }
            resolved.push(ResolvedQuote {
                expiry_time: t,
                expiry_date: d_opt,
                strike: q.strike,
                quote: q.quote,
            });
        }

        unique_strikes.sort_by(f64::total_cmp);
        unique_expiries.sort_by(|a, b| a.0.total_cmp(&b.0));

        let n_exp = unique_expiries.len();
        let n_str = unique_strikes.len();
        let mut markets = Vec::with_capacity(n_exp);
        for &(t, _) in &unique_expiries {
            let df = r_curve.discount_factor(t);
            let prepaid = spot * q_curve.discount_factor(t);
            let fwd = prepaid / df;
            if ![df, prepaid, fwd].iter().all(|v| v.is_finite() && *v > 0.) {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge requires positive finite discount factors and forwards",
                ));
            }
            markets.push((df, fwd));
        }
        let mut cal_matrix: Vec<Vec<Option<usize>>> = vec![vec![None; n_str]; n_exp];
        for (idx, rq) in resolved.iter().enumerate() {
            let l = unique_expiries
                .iter()
                .position(|&(et, _)| {
                    (et - rq.expiry_time).abs() <= 42.0 * f64::EPSILON * et.max(1.0)
                })
                .ok_or(ModelsError::InvalidInput("expiry lookup failed"))?;
            let k = unique_strikes
                .iter()
                .position(|&s| same_strike(s, rq.strike))
                .ok_or(ModelsError::InvalidInput("strike lookup failed"))?;
            if let AndreasenHugeQuoteValue::OptionPrice { price, is_call } = rq.quote {
                let (df, fwd) = markets[l];
                let (asset, cost) = if is_call {
                    (fwd, rq.strike)
                } else {
                    (rq.strike, fwd)
                };
                let upper = df * asset;
                let lower = df * (asset - cost).max(0.);
                let rounding = 8. * f64::EPSILON * upper;
                if !upper.is_finite() || price < lower - rounding || price > upper + rounding {
                    return Err(ModelsError::InvalidInput(
                        "Andreasen-Huge price quote violates discounted option bounds",
                    ));
                }
            }
            cal_matrix[l][k] = Some(idx);
            if unique_expiries[l].1.is_none() && rq.expiry_date.is_some() {
                unique_expiries[l].1 = rq.expiry_date;
            }
        }

        let min_strike = config.min_strike.unwrap_or(unique_strikes[0] / 8.0);
        let max_strike = config.max_strike.unwrap_or(unique_strikes[n_str - 1] * 8.0);
        if !min_strike.is_finite()
            || !max_strike.is_finite()
            || min_strike <= 0.0
            || max_strike <= min_strike
        {
            return Err(ModelsError::InvalidInput(
                "Andreasen-Huge strike domain requires 0 < min_strike < max_strike",
            ));
        }

        let expiry_times: Vec<f64> = unique_expiries.iter().map(|&(t, _)| t).collect();
        let expiry_dates: Vec<Option<Date>> = unique_expiries.iter().map(|&(_, d)| d).collect();
        let mut dts = vec![0.0; n_exp];
        for i in 0..n_exp {
            dts[i] = expiry_times[i] - if i == 0 { 0.0 } else { expiry_times[i - 1] };
        }

        let mesher = AhMesherAndOps::new(
            (min_strike / spot).ln(),
            (max_strike / spot).ln(),
            config.n_grid_points,
        );
        let mut npv_puts = vec![0.0; config.n_grid_points];
        let mut npv_calls = vec![0.0; config.n_grid_points];
        for i in 0..config.n_grid_points {
            let k_norm = mesher.grid_points[i].exp();
            npv_puts[i] = (k_norm - 1.0).max(0.0);
            npv_calls[i] = (1.0 - k_norm).max(0.0);
        }

        let mut slices = Vec::with_capacity(n_exp);
        let mut avg_error = 0.0;
        let mut min_error = f64::INFINITY;
        let mut max_error = 0.0_f64;
        let mut total_calibrated_quotes = 0usize;

        let build_slice_cost = |i_exp: usize,
                                is_call: bool,
                                prev_npvs: &[f64]|
         -> Result<Option<SliceCostData>, ModelsError> {
            let need = match config.calibration_type {
                AndreasenHugeCalibrationType::CallPut => true,
                AndreasenHugeCalibrationType::Call => is_call,
                AndreasenHugeCalibrationType::Put => !is_call,
            };
            if !need {
                return Ok(None);
            }
            let t = expiry_times[i_exp];
            let (df, fwd) = markets[i_exp];

            let mut ln_strikes = Vec::new();
            let mut mkt_npvs = Vec::new();
            let mut mkt_vegas = Vec::new();

            for (j, &strike) in unique_strikes.iter().enumerate() {
                if let Some(q_idx) = cal_matrix[i_exp][j] {
                    let (npv, vega) = match resolved[q_idx].quote {
                        AndreasenHugeQuoteValue::ImpliedVol(vol) => {
                            black76_npv_and_vega(fwd, strike, vol, t, df, is_call)
                        }
                        AndreasenHugeQuoteValue::OptionPrice {
                            price,
                            is_call: q_call,
                        } => {
                            let target_npv = if is_call == q_call {
                                price
                            } else if is_call {
                                (price + df * (fwd - strike)).max(0.0)
                            } else {
                                (price - df * (fwd - strike)).max(0.0)
                            };
                            let gap = if q_call { fwd - strike } else { strike - fwd };
                            let premium = (price - df * gap.max(0.)) / (df * fwd);
                            let k = strike / fwd;
                            let iv = if premium <= 0. {
                                1e-4
                            } else if premium >= k.min(1.) {
                                5.
                            } else {
                                ql_vol::implied_black_vol(1., k, t, premium, k >= 1.)
                                    .map_err(|_| {
                                        ModelsError::CalibrationFailed(
                                            "Black price quote inversion failed",
                                        )
                                    })?
                                    .clamp(1e-4, 5.)
                            };
                            let (_, vega) = black76_npv_and_vega(fwd, strike, iv, t, df, is_call);
                            (target_npv, vega)
                        }
                    };
                    mkt_npvs.push(npv / (df * fwd));
                    mkt_vegas.push(vega / (df * fwd));
                    ln_strikes.push((strike / fwd).ln());
                }
            }

            if ln_strikes.is_empty() {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge expiry slice has zero calibration quotes",
                ));
            }

            Ok(Some(SliceCostData {
                market_npvs: mkt_npvs,
                market_vegas: mkt_vegas,
                ln_market_strikes: ln_strikes,
                previous_npvs: prev_npvs.to_vec(),
                dt: dts[i_exp],
                interp_type: config.interpolation_type,
            }))
        };

        for (i_exp, &dt) in dts.iter().enumerate() {
            let put_cost = build_slice_cost(i_exp, false, &npv_puts)?;
            let call_cost = build_slice_cost(i_exp, true, &npv_calls)?;

            let ref_cost = call_cost
                .as_ref()
                .or(put_cost.as_ref())
                .ok_or(ModelsError::CalibrationFailed("empty cost function"))?;
            let m = ref_cost.ln_market_strikes.len();

            let sig = optimize_positive_lm(
                m,
                |s| match (&put_cost, &call_cost) {
                    (Some(pc), Some(cc)) => {
                        let mut out = pc.values(&mesher, s);
                        out.extend(cc.values(&mesher, s));
                        out
                    }
                    (Some(pc), None) => pc.values(&mesher, s),
                    (None, Some(cc)) => cc.values(&mesher, s),
                    (None, None) => Vec::new(),
                },
                config.max_iterations,
                config.root_eps,
                config.f_eps,
                config.g_eps,
            )?;

            let vega_diffs: Vec<f64> = match config.calibration_type {
                AndreasenHugeCalibrationType::CallPut => {
                    let pv = put_cost.as_ref().unwrap().vega_errors(&mesher, &sig);
                    let cv = call_cost.as_ref().unwrap().vega_errors(&mesher, &sig);
                    (0..m)
                        .map(|j| {
                            if ref_cost.ln_market_strikes[j] < 0. {
                                pv[j].abs()
                            } else {
                                cv[j].abs()
                            }
                        })
                        .collect()
                }
                AndreasenHugeCalibrationType::Put => put_cost
                    .as_ref()
                    .unwrap()
                    .vega_errors(&mesher, &sig)
                    .into_iter()
                    .map(f64::abs)
                    .collect(),
                AndreasenHugeCalibrationType::Call => call_cost
                    .as_ref()
                    .unwrap()
                    .vega_errors(&mesher, &sig)
                    .into_iter()
                    .map(f64::abs)
                    .collect(),
            };

            for &ve in &vega_diffs {
                avg_error += ve;
                min_error = min_error.min(ve);
                max_error = max_error.max(ve);
                total_calibrated_quotes += 1;
            }

            let slice = CalibratedSlice {
                put_npvs_prior: npv_puts,
                call_npvs_prior: npv_calls,
                sigmas: sig,
                ln_market_strikes: ref_cost.ln_market_strikes.clone(),
                interp_type: config.interpolation_type,
            };
            (npv_calls, npv_puts) = slice.prices(&mesher, dt);
            slices.push(slice);
        }

        avg_error /= total_calibrated_quotes.max(1) as f64;
        if !min_error.is_finite() {
            min_error = 0.0;
        }

        Ok(Self {
            spot,
            r_curve,
            q_curve,
            day_counter,
            config,
            strikes: unique_strikes,
            expiry_dates,
            expiry_times,
            min_strike,
            max_strike,
            min_error,
            max_error,
            avg_error,
            mesher,
            slices,
            price_cache: RwLock::new(HashMap::new()),
            local_vol_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Convenience constructor cloning concrete risk-free and dividend curves.
    pub fn calibrate_with_curves<R, Q>(
        quotes: &[AndreasenHugeQuote],
        spot: f64,
        r_curve: &R,
        q_curve: &Q,
        day_counter: DayCounter,
        config: AndreasenHugeConfig,
    ) -> Result<Self, ModelsError>
    where
        R: YieldTermStructure<f64> + Clone + 'static,
        Q: YieldTermStructure<f64> + Clone + 'static,
    {
        Self::calibrate(
            quotes,
            spot,
            Arc::new(r_curve.clone()),
            Arc::new(q_curve.clone()),
            day_counter,
            config,
        )
    }

    pub fn reference_date(&self) -> Date {
        self.r_curve.reference_date()
    }

    pub fn day_counter(&self) -> DayCounter {
        self.day_counter.clone()
    }

    pub fn max_date(&self) -> Option<Date> {
        self.expiry_dates.last().copied().flatten()
    }

    pub fn max_time(&self) -> f64 {
        self.expiry_times.last().copied().unwrap_or(0.0)
    }

    pub fn min_strike(&self) -> f64 {
        self.min_strike
    }

    pub fn max_strike(&self) -> f64 {
        self.max_strike
    }

    pub fn expiry_times(&self) -> &[f64] {
        &self.expiry_times
    }

    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }

    /// Returns `(min_error, max_error, avg_error)` in Black volatility units,
    /// matching `QuantLib::AndreasenHugeVolatilityInterpl::calibrationError()`.
    pub fn calibration_error(&self) -> (f64, f64, f64) {
        (self.min_error, self.max_error, self.avg_error)
    }

    pub fn forward(&self, t: f64) -> f64 {
        self.spot * self.q_curve.discount_factor(t) / self.r_curve.discount_factor(t)
    }

    pub fn discount_factor(&self, t: f64) -> f64 {
        self.r_curve.discount_factor(t)
    }

    pub fn dividend_discount_factor(&self, t: f64) -> f64 {
        self.q_curve.discount_factor(t)
    }

    pub fn year_fraction(&self, date: Date) -> f64 {
        self.day_counter
            .year_fraction(self.r_curve.reference_date(), date, None, None)
    }

    fn exercise_time_idx(&self, t: f64) -> usize {
        self.expiry_times
            .partition_point(|&et| et <= t)
            .min(self.expiry_times.len() - 1)
    }

    fn ensure_price_slice(&self, t: f64) -> Result<Arc<QuantLibCubicSpline>, ModelsError> {
        let key = t.to_bits();
        if let Ok(guard) = self.price_cache.read()
            && let Some(cached) = guard.get(&key)
        {
            return Ok(Arc::clone(cached));
        }
        let iu = self.exercise_time_idx(t);
        let dt = if iu == 0 {
            t
        } else {
            t - self.expiry_times[iu - 1]
        };
        let (calls, puts) = self.slices[iu].prices(&self.mesher, dt);
        let cached = Arc::new(price_spline(&self.mesher.grid_points, &calls, &puts)?);
        if let Ok(mut guard) = self.price_cache.write() {
            guard.insert(key, cached.clone());
        }
        Ok(cached)
    }

    fn compute_local_vol_slice_for_type(&self, t: f64, is_call: bool) -> Vec<f64> {
        let iu = self.exercise_time_idx(t);
        let dt = if iu == 0 {
            t
        } else {
            t - self.expiry_times[iu - 1]
        };
        let prior = if is_call {
            &self.slices[iu].call_npvs_prior
        } else {
            &self.slices[iu].put_npvs_prior
        };
        let (c_at_j, map_t) = self.slices[iu].solve_for_with_op(&self.mesher, dt, prior);
        let neg_map_c: Vec<f64> = map_t.apply(&c_at_j).into_iter().map(|v| -v).collect();
        let dcdt = map_t.solve_splitting(&neg_map_c, dt);
        let d2cdk2 = self.mesher.d2cdk2_op.apply(&c_at_j);

        let n = c_at_j.len();
        let mut lv = vec![0.25; n];
        for i in 0..n {
            let ratio = 2.0 * dcdt[i] / d2cdk2[i];
            let val = if ratio >= 0.0 && ratio.is_finite() {
                ratio.sqrt()
            } else {
                f64::NAN
            };
            lv[i] = if i > 0 && i + 1 < n && (!val.is_finite() || val < 0.0) {
                0.25
            } else if val.is_finite() {
                val
            } else {
                0.25
            };
        }
        lv
    }

    fn ensure_local_vol_slice(&self, t: f64) -> CachedLocalVolSlice {
        let key = t.to_bits();
        if let Ok(guard) = self.local_vol_cache.read()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }
        let n = self.mesher.grid_points.len();
        let lv = match self.config.calibration_type {
            AndreasenHugeCalibrationType::CallPut => {
                let put_lv = self.compute_local_vol_slice_for_type(t, false);
                let call_lv = self.compute_local_vol_slice_for_type(t, true);
                (0..n)
                    .map(|i| {
                        if self.mesher.grid_points[i] > 0.0 {
                            call_lv[i]
                        } else {
                            put_lv[i]
                        }
                    })
                    .collect::<Vec<_>>()
            }
            AndreasenHugeCalibrationType::Put => self.compute_local_vol_slice_for_type(t, false),
            AndreasenHugeCalibrationType::Call => self.compute_local_vol_slice_for_type(t, true),
        };
        let interp = QuantLibLinearInterp::new(
            self.mesher.grid_points[1..(n - 1)].to_vec(),
            lv[1..(n - 1)].to_vec(),
        );
        let fwd = self.forward(t);
        let cached = CachedLocalVolSlice { fwd, interp };
        if let Ok(mut guard) = self.local_vol_cache.write() {
            guard.insert(key, cached.clone());
        }
        cached
    }

    /// Discounted European option price using the forward Dupire interpolant.
    /// Interpolate the convex call curve in normalized strike, using intrinsic
    /// value beyond the absorbing endpoints and parity for puts.
    pub fn option_price(&self, t: f64, strike: f64, is_call: bool) -> Result<f64, ModelsError> {
        self.try_option_price_ad(t, strike, is_call)
    }

    /// Generic AD-enabled option price query at `(t, strike)`.
    pub fn try_option_price_ad<T: Real>(
        &self,
        t: f64,
        strike: T,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge option_price requires finite t >= 0 and strike > 0",
                ));
            }
            let df = self.discount_factor(t);
            let fwd = self.forward(t);
            if !df.is_finite() || df <= 0. || !fwd.is_finite() || fwd <= 0. {
                return Err(ModelsError::InvalidInput(
                    "Invalid Andreasen-Huge discount factor or forward",
                ));
            }
            let m = strike.val() / fwd;
            let grid = &self.mesher.grid_points;
            let result = if t == 0. || m <= grid[0].exp() || m >= grid[grid.len() - 1].exp() {
                let gap = T::from_f64(fwd) - strike;
                (if is_call { gap } else { -gap }).max_val(T::zero()) * df
            } else {
                let m = strike / fwd;
                let price = self.ensure_price_slice(t)?.option_price_ad(m, is_call);
                price.max_val(T::zero()) * (df * fwd)
            };
            if !result.all_lanes_finite() {
                return Err(ModelsError::CalibrationFailed(
                    "Invalid Andreasen-Huge option price",
                ));
            }
            Ok(result)
        })
    }

    /// Local volatility query at arbitrary `(t, strike)` matching
    /// `QuantLib::AndreasenHugeVolatilityInterpl::localVol`.
    pub fn local_vol(&self, t: f64, strike: f64) -> Result<f64, ModelsError> {
        self.try_local_vol_ad(t, strike)
    }

    /// Generic AD-enabled local volatility query at `(t, strike)`.
    pub fn try_local_vol_ad<T: Real>(&self, t: f64, strike: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge local_vol requires finite t >= 0 and strike > 0",
                ));
            }
            let cached = self.ensure_local_vol_slice(t);
            if !cached.fwd.is_finite() || cached.fwd <= 0. {
                return Err(ModelsError::InvalidInput("Invalid Andreasen-Huge forward"));
            }
            let n = self.mesher.grid_points.len();
            let k_lo = T::from_f64(self.mesher.grid_points[1]);
            let k_hi = T::from_f64(self.mesher.grid_points[n - 2]);
            let k = (strike / cached.fwd).ln().max_val(k_lo).min_val(k_hi);
            let lv = cached.interp.eval_ad(k);
            if !lv.all_lanes_finite() || lv.val() < 0. {
                return Err(ModelsError::CalibrationFailed(
                    "Invalid Andreasen-Huge local volatility",
                ));
            }
            Ok(lv)
        })
    }

    /// Black total variance $\sigma_{\text{impl}}^2(t, K) \cdot t$ from OTM forward-PDE option price,
    /// matching `QuantLib::AndreasenHugeVolatilityAdapter::blackVarianceImpl`.
    pub fn black_variance(&self, t: f64, strike: f64) -> Result<f64, ModelsError> {
        self.try_black_variance_ad(t, strike, 1e-12)
    }

    /// Black implied volatility $\sigma_{\text{impl}}(t, K)$ at arbitrary `(t, strike)`.
    pub fn implied_vol(&self, t: f64, strike: f64) -> Result<f64, ModelsError> {
        self.try_implied_vol_ad(t, strike, 1e-12)
    }

    pub fn try_black_variance_ad<T: Real>(
        &self,
        t: f64,
        strike: T,
        eps: f64,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge black_variance requires finite t >= 0 and strike > 0",
                ));
            }
            if t == 0.0 {
                return Ok(T::zero());
            }
            let vol = self.try_implied_vol_ad(t, strike, eps)?;
            let variance = vol * vol * t;
            if !variance.all_lanes_finite() {
                return Err(ModelsError::CalibrationFailed(
                    "Non-finite Andreasen-Huge variance",
                ));
            }
            Ok(variance)
        })
    }

    pub fn try_implied_vol_ad<T: Real>(
        &self,
        t: f64,
        strike: T,
        _eps: f64,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t <= 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "Andreasen-Huge implied_vol requires finite t > 0 and strike > 0",
                ));
            }
            let fwd = self.forward(t);
            let df = self.discount_factor(t);
            let is_call = fwd <= strike.val();
            let npv = self.try_option_price_ad(t, strike, is_call)?;
            let premium = npv / (df * fwd);
            if premium.val() == 0. {
                return Ok(T::zero());
            }
            ql_vol::implied_black_vol(T::one(), strike / fwd, T::from_f64(t), premium, is_call)
                .map_err(|_| ModelsError::CalibrationFailed("Black implied vol inversion failed"))
        })
    }

    /// Build an [`AndreasenHugeImpliedVolSurface`] adapter sharing this calibration.
    pub fn into_surfaces(self) -> (AndreasenHugeImpliedVolSurface, AndreasenHugeLocalVolSurface) {
        let arc = Arc::new(self);
        (
            AndreasenHugeImpliedVolSurface::new(Arc::clone(&arc)),
            AndreasenHugeLocalVolSurface::new(arc),
        )
    }
}

/// Implied Black volatility surface adapter over [`AndreasenHugeCalibration`],
/// matching `QuantLib::AndreasenHugeVolatilityAdapter`.
#[derive(Clone, Debug)]
pub struct AndreasenHugeImpliedVolSurface {
    calibration: Arc<AndreasenHugeCalibration>,
    eps: f64,
}

impl AndreasenHugeImpliedVolSurface {
    pub fn new(calibration: Arc<AndreasenHugeCalibration>) -> Self {
        Self {
            calibration,
            eps: 1e-12,
        }
    }

    pub fn with_tolerance(calibration: Arc<AndreasenHugeCalibration>, eps: f64) -> Self {
        Self {
            calibration,
            eps: eps.max(1e-15),
        }
    }

    pub fn calibration(&self) -> &Arc<AndreasenHugeCalibration> {
        &self.calibration
    }

    pub fn reference_date(&self) -> Date {
        self.calibration.reference_date()
    }

    pub fn max_date(&self) -> Option<Date> {
        self.calibration.max_date()
    }

    pub fn min_strike(&self) -> f64 {
        self.calibration.min_strike()
    }

    pub fn max_strike(&self) -> f64 {
        self.calibration.max_strike()
    }

    pub fn atm_level(&self, t: f64) -> f64 {
        self.calibration.forward(t)
    }

    pub fn implied_vol(&self, t: f64, strike: f64) -> Result<f64, ModelsError> {
        self.calibration.try_implied_vol_ad(t, strike, self.eps)
    }

    pub fn implied_vol_on(&self, expiry_date: Date, strike: f64) -> Result<f64, ModelsError> {
        let t = self.calibration.year_fraction(expiry_date);
        self.implied_vol(t, strike)
    }

    pub fn black_variance_at(&self, t: f64, strike: f64) -> Result<f64, ModelsError> {
        self.calibration.try_black_variance_ad(t, strike, self.eps)
    }

    pub fn option_price(&self, t: f64, strike: f64, is_call: bool) -> Result<f64, ModelsError> {
        self.calibration.try_option_price_ad(t, strike, is_call)
    }

    pub fn option_price_on(
        &self,
        expiry_date: Date,
        strike: f64,
        is_call: bool,
    ) -> Result<f64, ModelsError> {
        let t = self.calibration.year_fraction(expiry_date);
        self.option_price(t, strike, is_call)
    }

    pub fn try_implied_vol_ad<T: Real>(&self, t: f64, strike: T) -> Result<T, ModelsError> {
        self.calibration.try_implied_vol_ad(t, strike, self.eps)
    }

    pub fn try_option_price_ad<T: Real>(
        &self,
        t: f64,
        strike: T,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        self.calibration.try_option_price_ad(t, strike, is_call)
    }
}

impl<T: Real> BlackVolSurface<T> for AndreasenHugeImpliedVolSurface {
    fn black_variance(&self, t: f64, strike: T) -> Result<T, ModelsError> {
        self.calibration.try_black_variance_ad(t, strike, self.eps)
    }

    fn black_vol(&self, t: f64, strike: T) -> Result<T, ModelsError> {
        self.calibration.try_implied_vol_ad(t, strike, self.eps)
    }
}

/// Local volatility surface adapter over [`AndreasenHugeCalibration`],
/// matching `QuantLib::AndreasenHugeLocalVolAdapter`.
#[derive(Clone, Debug)]
pub struct AndreasenHugeLocalVolSurface {
    calibration: Arc<AndreasenHugeCalibration>,
}

impl AndreasenHugeLocalVolSurface {
    pub fn new(calibration: Arc<AndreasenHugeCalibration>) -> Self {
        Self { calibration }
    }

    pub fn calibration(&self) -> &Arc<AndreasenHugeCalibration> {
        &self.calibration
    }

    pub fn reference_date(&self) -> Date {
        self.calibration.reference_date()
    }

    pub fn max_date(&self) -> Option<Date> {
        self.calibration.max_date()
    }

    pub fn min_strike(&self) -> f64 {
        0.0
    }

    pub fn max_strike(&self) -> f64 {
        f64::MAX
    }

    pub fn local_vol_at(&self, t: f64, spot: f64) -> Result<f64, ModelsError> {
        self.try_local_vol_ad(t, spot)
    }

    pub fn local_vol_on(&self, date: Date, spot: f64) -> Result<f64, ModelsError> {
        let t = self.calibration.year_fraction(date);
        self.local_vol_at(t, spot)
    }

    pub fn try_local_vol_ad<T: Real>(&self, t: f64, spot: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "AndreasenHugeLocalVolSurface::local_vol requires finite t >= 0 and spot > 0",
                ));
            }
            let clamped = spot
                .max_val(T::from_f64(self.calibration.min_strike()))
                .min_val(T::from_f64(self.calibration.max_strike()));
            self.calibration.try_local_vol_ad(t, clamped)
        })
    }
}

impl<T: Real> LocalVolSurface<T> for AndreasenHugeLocalVolSurface {
    fn local_vol(&self, t: f64, spot: T) -> Result<T, ModelsError> {
        self.try_local_vol_ad(t, spot)
    }
}
