//! Dated 3-factor $(S_t, V_t, r_t)$ Monte Carlo engine (`QuantLib::MCHestonHullWhiteEngine`)
//! combining Andersen's martingale-corrected QE variance discretization with an exact
//! Ornstein–Uhlenbeck Gaussian Hull–White short-rate & integrated-rate step under a full
//! $3 \times 3$ correlation matrix $(\rho_{sv}, \rho_{sr}, \rho_{vr})$ over dated
//! `YieldTermStructure`s and optional [`DatedAnalyticHestonHullWhite`] control variate.

use crate::PhiloxRng;
use ql_ad::Real;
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
    k0_base: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    k4: f64,
    a_corr: f64,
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
    pub n_paths: usize,
    pub antithetic: bool,
    pub control_variate: bool,
    pub seed: u64,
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

        let mut grid = Vec::with_capacity(target_steps + knots.len() + 1);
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
        let mut cells = Vec::with_capacity(m);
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

            let (k0_base, k1, k2, k3, k4, a_corr) = if sig_v.abs() < 1e-12 {
                (
                    0.0,
                    -0.25 * dt,
                    -0.25 * dt,
                    0.5 * dt * (1.0 - rho_sv * rho_sv),
                    0.5 * dt * (1.0 - rho_sv * rho_sv),
                    0.0,
                )
            } else {
                let rho_over_sig = rho_sv / sig_v;
                let k1 = 0.5 * dt * (kv * rho_over_sig - 0.5) - rho_over_sig;
                let k2 = 0.5 * dt * (kv * rho_over_sig - 0.5) + rho_over_sig;
                let k3 = 0.5 * dt * (1.0 - rho_sv * rho_sv);
                let k4 = 0.5 * dt * (1.0 - rho_sv * rho_sv);
                let a_corr = k2 + 0.5 * k4;
                let k0_base = -rho_sv * kv * self.heston.theta * dt / sig_v;
                (k0_base, k1, k2, k3, k4, a_corr)
            };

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
                k0_base,
                k1,
                k2,
                k3,
                k4,
                a_corr,
            });
        }

        Ok((grid, cells))
    }

    #[inline]
    fn qe_variance_and_drift(&self, v: f64, w1: f64, cell: &StepCell) -> (f64, f64) {
        let v_pos = v.max(0.0);
        let theta = self.heston.theta;
        let sig_v = self.heston.sigma_v;
        let m = theta + (v_pos - theta) * cell.exp_neg_kv_dt;

        if sig_v.abs() < 1e-12 {
            let v_next = m.max(0.0);
            let v_int = (theta * cell.dt + (v_pos - theta) * cell.one_m_ev_over_kv).max(0.0);
            let log_drift = -0.5 * v_int + self.correlations.rho_sv * v_int.sqrt() * w1;
            return (v_next, log_drift);
        }

        let sig2 = sig_v * sig_v;
        let s2 = (v_pos * sig2 * cell.exp_neg_kv_dt * cell.one_m_ev_over_kv
            + 0.5
                * theta
                * sig2
                * self.heston.kappa
                * cell.one_m_ev_over_kv
                * cell.one_m_ev_over_kv)
            .max(1e-18);
        let psi = s2 / (m * m).max(1e-18);

        let (b, aa, pp, beta, v_next) = if psi <= 1.5 {
            let inv_psi = 2.0 / psi;
            let b2 = inv_psi - 1.0 + (inv_psi * (inv_psi - 1.0)).max(0.0).sqrt();
            let b = b2.sqrt();
            let aa = m / (1.0 + b2);
            (b, aa, 0.0, 0.0, aa * (b + w1) * (b + w1))
        } else {
            let pp = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - pp) / m.max(1e-16);
            let u = Real::norm_cdf(w1);
            let vv = if u <= pp {
                0.0
            } else {
                ((1.0 - pp) / (1.0 - u).max(f64::MIN_POSITIVE)).ln() / beta
            };
            (0.0, 0.0, pp, beta, vv)
        };
        let v_next = v_next.max(0.0);

        let mut k0 = cell.k0_base;
        if psi <= 1.5 {
            let den = 1.0 - 2.0 * cell.a_corr * aa;
            if den > 1e-12 {
                k0 = -cell.a_corr * b * b * aa / den + 0.5 * den.ln()
                    - (cell.k1 + 0.5 * cell.k3) * v_pos;
            }
        } else if beta > cell.a_corr + 1e-12 {
            k0 = -(pp + beta * (1.0 - pp) / (beta - cell.a_corr)).ln()
                - (cell.k1 + 0.5 * cell.k3) * v_pos;
        }

        (v_next, k0 + cell.k1 * v_pos + cell.k2 * v_next)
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
    pub fn price_european_at_time(
        &self,
        spot: f64,
        strike: f64,
        expiry_time: f64,
        r_curve: &impl YieldTermStructure<f64>,
        q_curve: &impl YieldTermStructure<f64>,
        is_call: bool,
    ) -> Result<McHestonHullWhiteReport, McHestonHullWhiteError> {
        if !spot.is_finite()
            || spot <= 0.0
            || !strike.is_finite()
            || strike <= 0.0
            || !expiry_time.is_finite()
            || expiry_time < 0.0
            || !self.hw_a.is_finite()
            || self.hw_a < 0.0
            || !self.heston.v0.is_finite()
            || self.heston.v0 < 0.0
            || !self.heston.kappa.is_finite()
            || self.heston.kappa < 0.0
            || !self.heston.theta.is_finite()
            || self.heston.theta < 0.0
            || !self.heston.sigma_v.is_finite()
            || self.heston.sigma_v < 0.0
            || (self.heston.rho - self.correlations.rho_sv).abs() > 1e-12
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "invalid parameters or mismatch between heston.rho and correlations.rho_sv",
            ));
        }
        self.hw_vol.validate()?;
        let (l_r2, c_sr, c_s_perp) = self.correlations.validate()?;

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
        let m_steps = cells.len();
        let rho_sv = self.correlations.rho_sv;
        let rho_vr = self.correlations.rho_vr;
        let inv_rho_compl = if 1.0 - rho_sv * rho_sv > 1e-15 {
            1.0 / (1.0 - rho_sv * rho_sv).sqrt()
        } else {
            0.0
        };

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

        let rng = PhiloxRng::new(self.seed);
        let log_s0 = spot.ln();

        let sim_single = |path_id: u64, sign: f64| -> (f64, f64) {
            let mut ln_s = log_s0;
            let mut v = self.heston.v0;
            let mut x_r = 0.0_f64;
            let mut r_int = 0.0_f64;

            // Paired uncorrelated (rho_sr = rho_vr = 0) control variate state
            let mut ln_s_cv = log_s0;
            let mut x_r_cv = 0.0_f64;
            let mut r_int_cv = 0.0_f64;

            for (k, cell) in cells.iter().enumerate() {
                let z4 = rng.normal4(path_id, (2 * k) as u32);
                let z_extra = rng.normal4(path_id, (2 * k + 1) as u32);
                let w1 = sign * z4[0];
                let w1_tilde = sign * z4[1];
                let w2 = sign * z4[2];
                let w2_tilde = sign * z4[3];
                let w3 = sign * z_extra[0];

                // Exact Brownian functionals for B_1 and B_2
                let g1_x = cell.mu2 * w1 + cell.s2 * w1_tilde;
                let g1_i = cell.mu3 * w1 - cell.s3 * w1_tilde;
                let g2_x = cell.mu2 * w2 + cell.s2 * w2_tilde;
                let g2_i = cell.mu3 * w2 - cell.s3 * w2_tilde;

                // Correlated OU short-rate & integrated-rate step
                let eps_x = cell.sigma_r * (rho_vr * g1_x + l_r2 * g2_x);
                let eps_i = cell.sigma_r * (rho_vr * g1_i + l_r2 * g2_i);
                let delta_r = cell.delta_phi + cell.b_dt * x_r + eps_i;
                x_r = cell.exp_neg_a_dt * x_r + eps_x;
                r_int += delta_r;

                // QE-M variance and drift
                let (v_next, log_drift) = self.qe_variance_and_drift(v, w1, cell);
                let orth_std = (cell.k3 * v + cell.k4 * v_next).max(0.0).sqrt();
                let z_perp = (c_sr * w2 + c_s_perp * w3) * inv_rho_compl;
                ln_s += delta_r + cell.neg_delta_q + log_drift + orth_std * z_perp;

                if self.control_variate {
                    let eps_x_cv = cell.sigma_r * g2_x;
                    let eps_i_cv = cell.sigma_r * g2_i;
                    let delta_r_cv = cell.delta_phi + cell.b_dt * x_r_cv + eps_i_cv;
                    x_r_cv = cell.exp_neg_a_dt * x_r_cv + eps_x_cv;
                    r_int_cv += delta_r_cv;
                    ln_s_cv += delta_r_cv + cell.neg_delta_q + log_drift + orth_std * w3;
                }

                v = v_next;
            }
            let _ = m_steps;

            let s_term = ln_s.exp();
            let df_path = (-r_int).exp();
            let pay = (if is_call {
                (s_term - strike).max(0.0)
            } else {
                (strike - s_term).max(0.0)
            }) * df_path;

            let pay_cv = if self.control_variate {
                let s_cv = ln_s_cv.exp();
                let df_cv = (-r_int_cv).exp();
                (if is_call {
                    (s_cv - strike).max(0.0)
                } else {
                    (strike - s_cv).max(0.0)
                }) * df_cv
            } else {
                0.0
            };

            (pay, pay_cv)
        };

        let n_eff = if self.antithetic {
            self.n_paths.div_ceil(2).max(1)
        } else {
            self.n_paths.max(2)
        };

        let mut xs = Vec::with_capacity(n_eff);
        let mut ys = if self.control_variate {
            Vec::with_capacity(n_eff)
        } else {
            Vec::new()
        };

        for p in 0..n_eff {
            let (x_obs, y_obs) = if self.antithetic {
                let (x_p, y_p) = sim_single(p as u64, 1.0);
                let (x_n, y_n) = sim_single(p as u64, -1.0);
                (0.5 * (x_p + x_n), 0.5 * (y_p + y_n))
            } else {
                sim_single(p as u64, 1.0)
            };
            if !x_obs.is_finite() || !y_obs.is_finite() {
                return Err(McHestonHullWhiteError::Numerical(
                    "non-finite path payoff in McHestonHullWhiteEngine",
                ));
            }
            xs.push(x_obs);
            if self.control_variate {
                ys.push(y_obs);
            }
        }

        let n_f = n_eff as f64;
        let mean_x = xs.iter().sum::<f64>() / n_f;

        if let Some(mu_y) = cv_analytic {
            let mean_y = ys.iter().sum::<f64>() / n_f;
            let mut cov_xy = 0.0;
            let mut var_y = 0.0;
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let dx = x - mean_x;
                let dy = y - mean_y;
                cov_xy += dx * dy;
                var_y += dy * dy;
            }
            // Match QuantLib beta = 1 when var_y is tiny, otherwise sample OLS beta clamped safely
            let beta = if var_y > 1e-20 * n_f {
                (cov_xy / var_y).clamp(-2.5, 2.5)
            } else {
                1.0
            };
            let raw_adj = mean_x - beta * (mean_y - mu_y);
            // Match QuantLib MCHestonHullWhiteEngine::calculate(): clamp deep-OTM CV overshoot at 0
            let price = raw_adj.max(0.0);

            let mut var_adj = 0.0;
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let resid = (x - mean_x) - beta * (y - mean_y);
                var_adj += resid * resid;
            }
            let denom = if n_eff > 2 { (n_eff - 2) as f64 } else { n_f };
            let se = ((var_adj / denom).max(0.0) / n_f).sqrt();

            Ok(McHestonHullWhiteReport {
                price,
                standard_error: se,
                control_variate_analytic: Some(mu_y),
                control_variate_beta: beta,
            })
        } else {
            let mut var_x = 0.0;
            for &x in &xs {
                let dx = x - mean_x;
                var_x += dx * dx;
            }
            let denom = (n_eff.saturating_sub(1)).max(1) as f64;
            let se = ((var_x / denom).max(0.0) / n_f).sqrt();
            Ok(McHestonHullWhiteReport {
                price: mean_x,
                standard_error: se,
                control_variate_analytic: None,
                control_variate_beta: 0.0,
            })
        }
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
        if observation_dates.is_empty()
            || !spot.is_finite()
            || spot <= 0.0
            || !self.hw_a.is_finite()
            || self.hw_a < 0.0
            || !self.heston.v0.is_finite()
            || self.heston.v0 < 0.0
            || !self.heston.kappa.is_finite()
            || self.heston.kappa < 0.0
            || !self.heston.theta.is_finite()
            || self.heston.theta < 0.0
            || !self.heston.sigma_v.is_finite()
            || self.heston.sigma_v < 0.0
            || (self.heston.rho - self.correlations.rho_sv).abs() > 1e-12
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "invalid parameters, mismatch between heston.rho and correlations.rho_sv, or empty observation_dates",
            ));
        }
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
        self.hw_vol.validate()?;
        let (l_r2, c_sr, c_s_perp) = self.correlations.validate()?;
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

        let rho_sv = self.correlations.rho_sv;
        let rho_vr = self.correlations.rho_vr;
        let inv_rho_compl = if 1.0 - rho_sv * rho_sv > 1e-15 {
            1.0 / (1.0 - rho_sv * rho_sv).sqrt()
        } else {
            0.0
        };
        let rng = PhiloxRng::new(self.seed);
        let log_s0 = spot.ln();
        let n_eff = if self.antithetic {
            self.n_paths.div_ceil(2).max(1)
        } else {
            self.n_paths.max(2)
        };

        let mut state_buf = vec![(0.0, 0.0, 0.0, 0.0); obs_times.len()];
        let mut run_one = |path_id: u64, sign: f64| -> f64 {
            let mut ln_s = log_s0;
            let mut v = self.heston.v0;
            let mut x_r = 0.0_f64;
            let mut r_int = 0.0_f64;

            for (k, cell) in cells.iter().enumerate() {
                let z4 = rng.normal4(path_id, (2 * k) as u32);
                let z_extra = rng.normal4(path_id, (2 * k + 1) as u32);
                let w1 = sign * z4[0];
                let w1_tilde = sign * z4[1];
                let w2 = sign * z4[2];
                let w2_tilde = sign * z4[3];
                let w3 = sign * z_extra[0];

                let g1_x = cell.mu2 * w1 + cell.s2 * w1_tilde;
                let g1_i = cell.mu3 * w1 - cell.s3 * w1_tilde;
                let g2_x = cell.mu2 * w2 + cell.s2 * w2_tilde;
                let g2_i = cell.mu3 * w2 - cell.s3 * w2_tilde;

                let eps_x = cell.sigma_r * (rho_vr * g1_x + l_r2 * g2_x);
                let eps_i = cell.sigma_r * (rho_vr * g1_i + l_r2 * g2_i);
                let delta_r = cell.delta_phi + cell.b_dt * x_r + eps_i;
                x_r = cell.exp_neg_a_dt * x_r + eps_x;
                r_int += delta_r;

                let (v_next, log_drift) = self.qe_variance_and_drift(v, w1, cell);
                let orth_std = (cell.k3 * v + cell.k4 * v_next).max(0.0).sqrt();
                let z_perp = (c_sr * w2 + c_s_perp * w3) * inv_rho_compl;
                ln_s += delta_r + cell.neg_delta_q + log_drift + orth_std * z_perp;
                v = v_next;

                if let Some(oi) = obs_at_step[k] {
                    state_buf[oi] = (obs_times[oi], ln_s.exp(), v, (-r_int).exp());
                }
            }
            payoff(&state_buf)
        };

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for p in 0..n_eff {
            let obs = if self.antithetic {
                0.5 * (run_one(p as u64, 1.0) + run_one(p as u64, -1.0))
            } else {
                run_one(p as u64, 1.0)
            };
            if !obs.is_finite() {
                return Err(McHestonHullWhiteError::Numerical(
                    "non-finite path-dependent payoff in McHestonHullWhiteEngine",
                ));
            }
            sum += obs;
            sum_sq += obs * obs;
        }
        let n_f = n_eff as f64;
        let mean = sum / n_f;
        let se = ((sum_sq / n_f - mean * mean).max(0.0) / n_f).sqrt();
        Ok((mean, se))
    }
}
