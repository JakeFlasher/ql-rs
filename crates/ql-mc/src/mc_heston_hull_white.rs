//! Dated 3-factor $(S_t, V_t, r_t)$ Monte Carlo engine (`QuantLib::MCHestonHullWhiteEngine`)
//! combining Andersen's martingale-corrected QE variance discretization with an exact
//! Ornstein–Uhlenbeck Gaussian Hull–White short-rate & integrated-rate step under a full
//! $3 \times 3$ correlation matrix $(\rho_{sv}, \rho_{sr}, \rho_{vr})$ over dated
//! `YieldTermStructure`s and optional [`DatedAnalyticHestonHullWhite`] control variate.

use crate::{HestonQeStep, PhiloxRng};
use ql_ad::Real;
use ql_math::sample_moments::{AntitheticStats, MonteCarloMoments, SampleError};
use ql_models::ql_curves::YieldTermStructure;
use ql_models::{
    DatedAnalyticHestonHullWhite, HestonParams, HullWhiteShortRateVol, ModelsError,
    hw_b_integral_ratio, hw_b_squared_ratio, hw_decay_ratio,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

/// Error type for [`McHestonHullWhiteEngine`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum McHestonHullWhiteError {
    #[error("invalid MC Heston-Hull-White input: {0}")]
    InvalidInput(&'static str),
    #[error("analytic control-variate engine error: {0}")]
    Analytic(#[from] ModelsError),
    #[error("numerical failure in MC Heston-Hull-White simulation: {0}")]
    Numerical(&'static str),
}

/// Full $3 \times 3$ correlation parameters between equity spot $W^S$, Heston variance $W^V$,
/// and Hull–White short rate $W^r$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonHullWhiteCorrelations {
    pub rho_sv: f64,
    pub rho_sr: f64,
    pub rho_vr: f64,
}

impl HestonHullWhiteCorrelations {
    pub fn new(rho_sv: f64, rho_sr: f64, rho_vr: f64) -> Self {
        Self {
            rho_sv,
            rho_sr,
            rho_vr,
        }
    }

    /// Construct with $\rho_{vr} = 0$, matching `QuantLib::HybridHestonHullWhiteProcess`
    /// when $\rho_{sv}^2 + \rho_{sr}^2 \le 1$, OR zero-variance-rate correlation.
    pub fn with_zero_vr(rho_sv: f64, rho_sr: f64) -> Self {
        Self {
            rho_sv,
            rho_sr,
            rho_vr: 0.0,
        }
    }

    /// Construct matching QuantLib's `HybridHestonHullWhiteProcess::diffusion` Cholesky
    /// convention (`retVal[2][1] = -rho_sr * rho_sv / sqrt(1 - rho_sv^2)` $\implies \rho_{vr} = 0$).
    pub fn quantlib_hybrid(rho_sv: f64, rho_sr: f64) -> Self {
        Self::with_zero_vr(rho_sv, rho_sr)
    }

    pub fn determinant(&self) -> f64 {
        1.0 - self.rho_sv * self.rho_sv - self.rho_sr * self.rho_sr - self.rho_vr * self.rho_vr
            + 2.0 * self.rho_sv * self.rho_sr * self.rho_vr
    }

    pub fn validate(&self) -> Result<(f64, f64, f64), McHestonHullWhiteError> {
        if !self.rho_sv.is_finite()
            || !self.rho_sr.is_finite()
            || !self.rho_vr.is_finite()
            || self.rho_sv.abs() >= 1.0
            || self.rho_sr.abs() > 1.0
            || self.rho_vr.abs() > 1.0
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "correlations must be finite with |rho_sv| < 1 and |rho_sr|, |rho_vr| <= 1",
            ));
        }
        let det = self.determinant();
        if det < -1e-12 {
            return Err(McHestonHullWhiteError::InvalidInput(
                "3x3 Heston-Hull-White correlation matrix is not positive semi-definite",
            ));
        }
        let l_r2 = (1.0 - self.rho_vr * self.rho_vr).max(0.0).sqrt();
        let (c_sr, c_s_perp) = if l_r2 > 1e-12 {
            let csr = (self.rho_sr - self.rho_sv * self.rho_vr) / l_r2;
            if csr * csr > 1.0 - self.rho_sv * self.rho_sv + 1e-11 {
                return Err(McHestonHullWhiteError::InvalidInput(
                    "3x3 Heston-Hull-White correlation matrix Cholesky failed",
                ));
            }
            let csp = (1.0 - self.rho_sv * self.rho_sv - csr * csr)
                .max(0.0)
                .sqrt();
            (csr, csp)
        } else {
            if (self.rho_sr - self.rho_sv * self.rho_vr).abs() > 1e-8 {
                return Err(McHestonHullWhiteError::InvalidInput(
                    "degenerate |rho_vr|=1 inconsistent with rho_sr and rho_sv",
                ));
            }
            (0.0, (1.0 - self.rho_sv * self.rho_sv).max(0.0).sqrt())
        };
        Ok((l_r2, c_sr, c_s_perp))
    }
}

/// Pricing report returned by [`McHestonHullWhiteEngine`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct McHestonHullWhiteReport {
    pub price: f64,
    pub standard_error: f64,
    pub control_variate_analytic: Option<f64>,
    pub control_variate_beta: f64,
}

#[derive(Clone, Copy)]
struct StepCell {
    dt: f64,
    exp_neg_a_dt: f64,
    b_dt: f64,
    mu2: f64,
    s2: f64,
    mu3: f64,
    s3: f64,
    sigma_r: f64,
    delta_phi: f64,
    neg_delta_q: f64,
    // QE variance constants
    exp_neg_kv_dt: f64,
    one_m_ev_over_kv: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    a_corr: f64,
}

#[derive(Clone, Copy)]
struct PathState {
    log_spot: f64,
    short_rate_factor: f64,
    integrated_rate: f64,
}

impl PathState {
    fn advance(&mut self, cell: &StepCell, g_x: f64, g_i: f64, drift: f64, shock: f64) {
        let delta_r = cell.delta_phi + cell.b_dt * self.short_rate_factor + cell.sigma_r * g_i;
        self.short_rate_factor = cell.exp_neg_a_dt * self.short_rate_factor + cell.sigma_r * g_x;
        self.integrated_rate += delta_r;
        self.log_spot += delta_r + cell.neg_delta_q + drift + shock;
    }

    fn spot_and_discount(self) -> Result<(f64, f64), McHestonHullWhiteError> {
        let spot = self.log_spot.exp();
        let discount = (-self.integrated_rate).exp();
        if spot.is_finite() && discount.is_finite() {
            Ok((spot, discount))
        } else {
            Err(McHestonHullWhiteError::Numerical("non-finite path state"))
        }
    }
}

/// Dated 3-factor $(S_t, V_t, r_t)$ Monte Carlo engine (`QuantLib::MCHestonHullWhiteEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct McHestonHullWhiteEngine {
    pub reference_date: Date,
    pub day_counter: DayCounter,
    pub heston: HestonParams<f64>,
    pub hw_a: f64,
    pub hw_vol: HullWhiteShortRateVol<f64>,
    pub correlations: HestonHullWhiteCorrelations,
    pub n_steps: usize,
    /// Number of raw draws, at least two. Odd antithetic runs end with one positive draw.
    pub n_paths: usize,
    pub antithetic: bool,
    pub control_variate: bool,
    pub seed: u64,
}

fn sampling_error(_: SampleError) -> McHestonHullWhiteError {
    McHestonHullWhiteError::Numerical("non-finite path payoff or Heston-Hull-White estimate")
}

fn estimate(
    raw_pairs: bool,
    values: impl IntoIterator<Item = Result<f64, McHestonHullWhiteError>>,
) -> Result<(f64, f64), McHestonHullWhiteError> {
    let mut stats = AntitheticStats::new(raw_pairs);
    for value in values {
        stats.push(value?).map_err(sampling_error)?;
    }
    stats.finish().map_err(sampling_error)
}

impl McHestonHullWhiteEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        reference_date: Date,
        day_counter: DayCounter,
        heston: HestonParams<f64>,
        hw_a: f64,
        hw_vol: HullWhiteShortRateVol<f64>,
        correlations: HestonHullWhiteCorrelations,
        n_steps: usize,
        n_paths: usize,
        seed: u64,
    ) -> Self {
        Self {
            reference_date,
            day_counter,
            heston,
            hw_a,
            hw_vol,
            correlations,
            n_steps: n_steps.max(1),
            n_paths: n_paths.max(2),
            antithetic: true,
            control_variate: true,
            seed,
        }
    }

    pub fn with_control_variate(mut self, enabled: bool) -> Self {
        self.control_variate = enabled;
        self
    }

    pub fn with_antithetic(mut self, enabled: bool) -> Self {
        self.antithetic = enabled;
        self
    }

    fn validate_model(&self, spot: f64) -> Result<(f64, f64, f64), McHestonHullWhiteError> {
        let h = &self.heston;
        if !spot.is_finite()
            || spot <= 0.0
            || [self.hw_a, h.v0, h.kappa, h.theta, h.sigma_v]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
            || !(-1.0..=1.0).contains(&h.rho)
            || (h.rho - self.correlations.rho_sv).abs() > 1e-12
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "invalid parameters or mismatch between heston.rho and correlations.rho_sv",
            ));
        }
        self.hw_vol.validate()?;
        self.correlations.validate()
    }

    fn build_step_cells(
        &self,
        expiry_time: f64,
        r_curve: &impl YieldTermStructure<f64>,
        q_curve: &impl YieldTermStructure<f64>,
        extra_times: &[f64],
    ) -> Result<(Vec<f64>, Vec<StepCell>), McHestonHullWhiteError> {
        let target_steps = self.n_steps.max(1);
        let max_dt = expiry_time / target_steps as f64;

        let mut knots: Vec<f64> = self
            .hw_vol
            .knot_times()
            .iter()
            .copied()
            .chain(r_curve.integration_knots().iter().copied())
            .chain(q_curve.integration_knots().iter().copied())
            .chain(extra_times.iter().copied())
            .filter(|t| t.is_finite() && *t > 0.0 && *t < expiry_time)
            .collect();
        knots.push(expiry_time);
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * expiry_time.max(1.0));

        // Each step consumes two distinct 32-bit Philox counters.
        const MAX_STEPS: usize = u32::MAX as usize / 2 + 1;
        if target_steps > MAX_STEPS {
            return Err(McHestonHullWhiteError::InvalidInput(
                "too many simulation steps",
            ));
        }
        let mut grid = Vec::new();
        grid.try_reserve_exact(target_steps + knots.len() + 1)
            .map_err(|_| McHestonHullWhiteError::InvalidInput("step grid capacity overflow"))?;
        grid.push(0.0);
        let mut prev = 0.0;
        for knot in knots {
            let span = knot - prev;
            if span <= 1e-14 * expiry_time.max(1.0) {
                continue;
            }
            let n_sub = ((span / max_dt) - 1e-11).ceil().max(1.0) as usize;
            let sub_dt = span / n_sub as f64;
            for j in 1..n_sub {
                grid.push(prev + j as f64 * sub_dt);
            }
            grid.push(knot);
            prev = knot;
        }

        let m = grid.len() - 1;
        if m > MAX_STEPS {
            return Err(McHestonHullWhiteError::InvalidInput(
                "too many simulation steps",
            ));
        }
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(m)
            .map_err(|_| McHestonHullWhiteError::InvalidInput("step cell capacity overflow"))?;
        let mut prev_bond_var = 0.0;
        let mut prev_df_r = r_curve.discount_factor(0.0);
        let mut prev_df_q = q_curve.discount_factor(0.0);
        if !prev_df_r.is_finite() || prev_df_r <= 0.0 || !prev_df_q.is_finite() || prev_df_q <= 0.0
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "curves returned non-positive discount factor at t = 0",
            ));
        }

        for k in 0..m {
            let s = grid[k];
            let t = grid[k + 1];
            let dt = t - s;
            let mid = 0.5 * (s + t);
            let sigma_r = self.hw_vol.vol_at(mid);
            let df_r = r_curve.discount_factor(t);
            let df_q = q_curve.discount_factor(t);
            if !df_r.is_finite() || df_r <= 0.0 || !df_q.is_finite() || df_q <= 0.0 {
                return Err(McHestonHullWhiteError::InvalidInput(
                    "curves returned non-positive discount factor on MC step grid",
                ));
            }
            let bond_var_t = self.hw_vol.integrated_bond_variance(self.hw_a, t);
            let delta_phi = (prev_df_r / df_r).ln() + 0.5 * (bond_var_t - prev_bond_var);
            let neg_delta_q = (df_q / prev_df_q).ln();

            prev_bond_var = bond_var_t;
            prev_df_r = df_r;
            prev_df_q = df_q;

            let a_dt = self.hw_a * dt;
            let exp_neg_a_dt = (-a_dt).exp();
            let dec_a = hw_decay_ratio(a_dt);
            let b_dt = dt * dec_a;
            let mu2 = dt.sqrt() * dec_a;
            let var_g2 = dt * hw_decay_ratio(2.0 * a_dt);
            let s2 = (var_g2 - mu2 * mu2).max(0.0).sqrt();

            let mu3 = dt * dt.sqrt() * hw_b_integral_ratio(a_dt);
            let var_g3 = dt * dt * dt * hw_b_squared_ratio(a_dt);
            let s3 = (var_g3 - mu3 * mu3).max(0.0).sqrt();

            let kv = self.heston.kappa;
            let sig_v = self.heston.sigma_v;
            let rho_sv = self.correlations.rho_sv;
            let exp_neg_kv_dt = (-kv * dt).exp();
            let one_m_ev_over_kv = dt * hw_decay_ratio(kv * dt);

            let rho_over_sig = if sig_v < 1e-12 { 0.0 } else { rho_sv / sig_v };
            let k1 = 0.5 * dt * (kv * rho_over_sig - 0.5) - rho_over_sig;
            let k2 = 0.5 * dt * (kv * rho_over_sig - 0.5) + rho_over_sig;
            let k3 = 0.5 * dt * (1.0 - rho_sv * rho_sv);

            cells.push(StepCell {
                dt,
                exp_neg_a_dt,
                b_dt,
                mu2,
                s2,
                mu3,
                s3,
                sigma_r,
                delta_phi,
                neg_delta_q,
                exp_neg_kv_dt,
                one_m_ev_over_kv,
                k1,
                k2,
                k3,
                a_corr: k2 + 0.5 * k3,
            });
        }

        Ok((grid, cells))
    }

    // Return the common QE-M drift and the residual stock volatility. The
    // short-rate path and its control share the same variance innovation.
    #[inline]
    fn qe_transition(
        &self,
        v: f64,
        w1: f64,
        cell: &StepCell,
    ) -> Result<(f64, f64, f64), McHestonHullWhiteError> {
        let h = &self.heston;
        let rho = self.correlations.rho_sv;
        let m = h.theta + (v - h.theta) * cell.exp_neg_kv_dt;
        let sig2 = h.sigma_v * h.sigma_v;
        let s2 = v * sig2 * cell.exp_neg_kv_dt * cell.one_m_ev_over_kv
            + 0.5 * h.theta * sig2 * h.kappa * cell.one_m_ev_over_kv * cell.one_m_ev_over_kv;
        let psi = s2 / (m * m);
        let checked = || {
            // Zero asset innovation leaves only the common part of the return.
            HestonQeStep::new(&HestonParams { rho, ..*h }, cell.dt, 0.0)
                .and_then(|step| step.advance(v, 0.0, w1))
                .map_err(|_| McHestonHullWhiteError::Numerical("invalid QE-M transition or moment"))
        };
        if h.sigma_v == 0.0 || psi <= f64::EPSILON {
            // Below machine precision in relative variance, use the exact
            // integrated variance for both shocks and the drift. Stochastic
            // QE uses an endpoint trapezoid, which can differ on coarse grids.
            let x = h.kappa * cell.dt;
            let integrated = if v >= h.theta {
                h.theta * cell.dt + (v - h.theta) * cell.one_m_ev_over_kv
            } else {
                let fraction = if x < 1.0 {
                    x * hw_b_integral_ratio(x)
                } else {
                    1.0 - cell.one_m_ev_over_kv / cell.dt
                };
                (v + (h.theta - v) * fraction) * cell.dt
            };
            let next = if h.sigma_v < 1e-12 {
                if v == h.theta {
                    v
                } else {
                    v * cell.exp_neg_kv_dt - h.theta * (-x).exp_m1()
                }
            } else {
                checked()?.1
            };
            let drift = -0.5 * integrated + rho * integrated.sqrt() * w1;
            return Ok((next, drift, (integrated * (1.0 - rho * rho)).sqrt()));
        }

        // Retain the original arithmetic on well-conditioned paths. Use
        // the centered step for tiny moments and near the MGF boundary.
        let (drift, next) = if h.sigma_v < 1e-12 || s2 < 1e-18 || m < 1e-9 || !psi.is_finite() {
            checked()?
        } else if psi <= 1.5 {
            let inv = 2.0 / psi;
            let b2 = inv - 1.0 + (inv * (inv - 1.0)).sqrt();
            let b = b2.sqrt();
            let a = m / (1.0 + b2);
            let den = 1.0 - 2.0 * cell.a_corr * a;
            if den > 1e-12 {
                let next = a * (b + w1) * (b + w1);
                let k0 =
                    -cell.a_corr * b * b * a / den + 0.5 * den.ln() - (cell.k1 + 0.5 * cell.k3) * v;
                (k0 + cell.k1 * v + cell.k2 * next, next)
            } else {
                checked()?
            }
        } else {
            let pp = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - pp) / m;
            if beta > cell.a_corr + 1e-12 && pp < 1.0 {
                let u = Real::norm_cdf(w1);
                let next = if u <= pp {
                    0.0
                } else {
                    ((1.0 - pp) / (1.0 - u)).ln() / beta
                };
                let k0 = -(pp + beta * (1.0 - pp) / (beta - cell.a_corr)).ln()
                    - (cell.k1 + 0.5 * cell.k3) * v;
                (k0 + cell.k1 * v + cell.k2 * next, next)
            } else {
                checked()?
            }
        };
        Ok((next, drift, (cell.k3 * v + cell.k3 * next).sqrt()))
    }

    fn draw_path(
        &self,
        log_spot: f64,
        cells: &[StepCell],
        (l_r2, c_sr, c_s_perp): (f64, f64, f64),
        (id, sign): (u64, f64),
        with_control: bool,
        mut observe: impl FnMut(usize, PathState, f64) -> Result<(), McHestonHullWhiteError>,
    ) -> Result<(PathState, PathState), McHestonHullWhiteError> {
        let mut path = PathState {
            log_spot,
            short_rate_factor: 0.0,
            integrated_rate: 0.0,
        };
        let mut control = path;
        let mut v = self.heston.v0;
        let rho_vr = self.correlations.rho_vr;
        let rho_sv = self.correlations.rho_sv;
        let inv_rho_compl = 1.0 / (1.0 - rho_sv * rho_sv).sqrt();
        let rng = PhiloxRng::new(self.seed);
        for (k, cell) in cells.iter().enumerate() {
            let [w1, w1_tilde, w2, w2_tilde] = rng.normal4(id, (2 * k) as u32).map(|w| sign * w);
            let w3 = sign * rng.normal4(id, (2 * k + 1) as u32)[0];
            let g1_x = cell.mu2 * w1 + cell.s2 * w1_tilde;
            let g1_i = cell.mu3 * w1 - cell.s3 * w1_tilde;
            let g2_x = cell.mu2 * w2 + cell.s2 * w2_tilde;
            let g2_i = cell.mu3 * w2 - cell.s3 * w2_tilde;
            let (next, drift, orth_std) = self.qe_transition(v, w1, cell)?;
            let z_perp = (c_sr * w2 + c_s_perp * w3) * inv_rho_compl;
            path.advance(
                cell,
                rho_vr * g1_x + l_r2 * g2_x,
                rho_vr * g1_i + l_r2 * g2_i,
                drift,
                orth_std * z_perp,
            );
            if with_control {
                control.advance(cell, g2_x, g2_i, drift, orth_std * w3);
            }
            v = next;
            observe(k, path, v)?;
        }
        Ok((path, control))
    }

    // Retain pair-order summation for complete runs. An odd run exposes both
    // members of each pair so the final singleton has the same raw weight.
    fn samples<const N: usize>(
        &self,
        mut draw: impl FnMut(u64, f64) -> Result<[f64; N], McHestonHullWhiteError>,
    ) -> (
        bool,
        impl ExactSizeIterator<Item = Result<[f64; N], McHestonHullWhiteError>>,
    ) {
        let n = self.n_paths.max(2);
        let raw_pairs = self.antithetic && !n.is_multiple_of(2);
        let averaged = self.antithetic && !raw_pairs;
        let count = if averaged { n / 2 } else { n };
        let values = (0..count).map(move |i| {
            if averaged {
                let x = draw(i as u64, 1.)?;
                let y = draw(i as u64, -1.)?;
                Ok(std::array::from_fn(|j| x[j].midpoint(y[j])))
            } else if raw_pairs {
                draw((i / 2) as u64, if i % 2 == 0 { 1. } else { -1. })
            } else {
                draw(i as u64, 1.)
            }
        });
        (raw_pairs, values)
    }

    /// Price a European Call or Put at `expiry_date` over general dated `YieldTermStructure`s.
    pub fn price_european_dated(
        &self,
        spot: f64,
        strike: f64,
        expiry_date: Date,
        r_curve: &impl YieldTermStructure<f64>,
        q_curve: &impl YieldTermStructure<f64>,
        is_call: bool,
    ) -> Result<McHestonHullWhiteReport, McHestonHullWhiteError> {
        let t = self
            .day_counter
            .year_fraction(self.reference_date, expiry_date, None, None);
        if t < 0.0 {
            return Err(McHestonHullWhiteError::InvalidInput(
                "expiry_date precedes reference_date",
            ));
        }
        self.price_european_at_time(spot, strike, t, r_curve, q_curve, is_call)
    }

    /// Price a European Call or Put at continuous maturity `expiry_time >= 0` over general
    /// risk-free and dividend `YieldTermStructure`s.
    /// Odd antithetic samples fit the control on complete pairs only. The reported
    /// error conditions on this fitted coefficient and includes the unpaired draw.
    pub fn price_european_at_time(
        &self,
        spot: f64,
        strike: f64,
        expiry_time: f64,
        r_curve: &impl YieldTermStructure<f64>,
        q_curve: &impl YieldTermStructure<f64>,
        is_call: bool,
    ) -> Result<McHestonHullWhiteReport, McHestonHullWhiteError> {
        if !strike.is_finite() || strike <= 0.0 || !expiry_time.is_finite() || expiry_time < 0.0 {
            return Err(McHestonHullWhiteError::InvalidInput(
                "invalid strike or expiry",
            ));
        }
        let cholesky = self.validate_model(spot)?;

        if expiry_time == 0.0 {
            let v = if is_call {
                (spot - strike).max(0.0)
            } else {
                (strike - spot).max(0.0)
            };
            return Ok(McHestonHullWhiteReport {
                price: v,
                standard_error: 0.0,
                control_variate_analytic: Some(v),
                control_variate_beta: 0.0,
            });
        }

        let (_, cells) = self.build_step_cells(expiry_time, r_curve, q_curve, &[])?;
        let cv_analytic = if self.control_variate {
            let cv_engine = DatedAnalyticHestonHullWhite::with_hw_vol(
                self.reference_date,
                self.day_counter.clone(),
                self.heston,
                self.hw_a,
                self.hw_vol.clone(),
                0.0,
            );
            Some(cv_engine.try_price_at_time(
                spot,
                strike,
                expiry_time,
                r_curve,
                q_curve,
                is_call,
            )?)
        } else {
            None
        };

        let log_spot = spot.ln();
        let payoff = |state: PathState| {
            let (s, df) = state.spot_and_discount()?;
            let intrinsic = if is_call { s - strike } else { strike - s };
            Ok::<_, McHestonHullWhiteError>(intrinsic.max(0.0) * df)
        };
        let sim_single = |id, sign| {
            let (path, control) = self.draw_path(
                log_spot,
                &cells,
                cholesky,
                (id, sign),
                self.control_variate,
                |_, _, _| Ok(()),
            )?;
            let control_pay = if self.control_variate {
                payoff(control)?
            } else {
                0.0
            };
            Ok([payoff(path)?, control_pay])
        };

        let (raw_pairs, samples) = self.samples(sim_single);
        let capacity_error = McHestonHullWhiteError::InvalidInput("path sample capacity overflow");
        if samples.len() > isize::MAX as usize / size_of::<f64>() {
            return Err(capacity_error);
        }
        let Some(mu_y) = cv_analytic else {
            let (price, standard_error) =
                estimate(raw_pairs, samples.map(|sample| sample.map(|[x, _]| x)))?;
            return Ok(McHestonHullWhiteReport {
                price,
                standard_error,
                control_variate_analytic: None,
                control_variate_beta: 0.0,
            });
        };

        let mut paths = Vec::new();
        paths
            .try_reserve_exact(samples.len())
            .map_err(|_| capacity_error)?;
        for sample in samples {
            let [x, y] = sample?;
            if !x.is_finite() || !y.is_finite() {
                return Err(McHestonHullWhiteError::Numerical(
                    "non-finite path payoff in McHestonHullWhiteEngine",
                ));
            }
            paths.push([x, y]);
        }

        // For odd counts, chunks_exact excludes the unpaired draw from the fit.
        let stride = if raw_pairs { 2 } else { 1 };
        let units = paths.chunks_exact(stride).map(|v| {
            if raw_pairs {
                std::array::from_fn(|i| v[0][i].midpoint(v[1][i]))
            } else {
                v[0]
            }
        });
        let n_eff = units.len();
        let n_f = n_eff as f64;
        let (sx, sy) = units
            .clone()
            .fold((0.0, 0.0), |(sx, sy), [x, y]| (sx + x, sy + y));
        let (mean_x, mean_y) = (sx / n_f, sy / n_f);
        let mut cov_xy = 0.0;
        let mut var_y = 0.0;
        for [x, y] in units {
            let dx = x - mean_x;
            let dy = y - mean_y;
            cov_xy += dx * dy;
            var_y += dy * dy;
        }
        let beta = if var_y > 1e-20 * n_f {
            (cov_xy / var_y).clamp(-2.5, 2.5)
        } else {
            1.0
        };

        let (raw_adj, standard_error) = if raw_pairs {
            estimate(
                true,
                paths.into_iter().map(|[x, y]| Ok(x - beta * (y - mu_y))),
            )?
        } else {
            let mut residuals = MonteCarloMoments::default();
            for [x, y] in paths {
                residuals
                    .push((x - mean_x) - beta * (y - mean_y))
                    .map_err(sampling_error)?;
            }
            // Preserve the fitted regression's residual degrees of freedom.
            let se = if n_eff > 1 {
                let denom = if n_eff > 2 { n_f - 2.0 } else { n_f };
                residuals.estimate().map_err(sampling_error)?.1 * ((n_f - 1.0) / denom).sqrt()
            } else {
                0.0
            };
            (mean_x - beta * (mean_y - mu_y), se)
        };
        if !raw_adj.is_finite() || !standard_error.is_finite() {
            return Err(McHestonHullWhiteError::Numerical(
                "non-finite control-variate estimate",
            ));
        }
        Ok(McHestonHullWhiteReport {
            // QuantLib clamps deep-OTM control-variate overshoots at zero.
            price: raw_adj.max(0.0),
            standard_error,
            control_variate_analytic: Some(mu_y),
            control_variate_beta: beta,
        })
    }

    /// Simulate path-dependent equity/rate expectations $\mathbb{E}\big[g\big(\{(t_k, S_{t_k}, V_{t_k}, D_{t_k})\}\big)\big]$
    /// over `observation_dates`, where $D_{t_k} = \exp(-\int_0^{t_k} r_u\,du)$ is the pathwise discount factor.
    pub fn price_path_dependent_dated<F>(
        &self,
        spot: f64,
        observation_dates: &[Date],
        r_curve: &impl YieldTermStructure<f64>,
        q_curve: &impl YieldTermStructure<f64>,
        payoff: F,
    ) -> Result<(f64, f64), McHestonHullWhiteError>
    where
        F: Fn(&[(f64, f64, f64, f64)]) -> f64,
    {
        if observation_dates.is_empty() {
            return Err(McHestonHullWhiteError::InvalidInput(
                "empty observation_dates",
            ));
        }
        let cholesky = self.validate_model(spot)?;
        let obs_times: Vec<f64> = observation_dates
            .iter()
            .map(|&d| {
                self.day_counter
                    .year_fraction(self.reference_date, d, None, None)
            })
            .collect();
        let expiry_time = *obs_times.last().unwrap();
        if obs_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || obs_times
                .windows(2)
                .any(|w| w[1] - w[0] <= 1e-11 * expiry_time.max(1.0))
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "observation_dates must be strictly increasing after reference_date",
            ));
        }
        let (grid, cells) = self.build_step_cells(expiry_time, r_curve, q_curve, &obs_times)?;

        let mut obs_at_step: Vec<Option<usize>> = vec![None; cells.len()];
        let mut cursor = 0usize;
        for (k, &t1) in grid[1..].iter().enumerate() {
            if cursor < obs_times.len()
                && (t1 - obs_times[cursor]).abs() <= 1e-11 * expiry_time.max(1.0)
            {
                obs_at_step[k] = Some(cursor);
                cursor += 1;
            }
        }
        if cursor != obs_times.len() {
            return Err(McHestonHullWhiteError::InvalidInput(
                "observation_dates could not be uniquely mapped onto simulation grid",
            ));
        }

        let log_spot = spot.ln();
        let mut state_buf = vec![(0.0, 0.0, 0.0, 0.0); obs_times.len()];
        let run_one = |id, sign| {
            self.draw_path(
                log_spot,
                &cells,
                cholesky,
                (id, sign),
                false,
                |k, path, v| {
                    if let Some(oi) = obs_at_step[k] {
                        let (s, df) = path.spot_and_discount()?;
                        state_buf[oi] = (obs_times[oi], s, v, df);
                    }
                    Ok(())
                },
            )?;
            Ok([payoff(&state_buf)])
        };
        let (raw_pairs, samples) = self.samples(run_one);
        estimate(
            raw_pairs,
            samples.map(|sample| sample.map(|[payoff]| payoff)),
        )
    }
}
