//! Dated 3-factor $(S_t, V_t, r_t)$ Monte Carlo engine (`QuantLib::MCHestonHullWhiteEngine`)
//! combining Andersen's martingale-corrected QE variance discretization with an exact
//! Ornstein–Uhlenbeck Gaussian Hull–White short-rate & integrated-rate step under a full
//! $3 \times 3$ correlation matrix $(\rho_{sv}, \rho_{sr}, \rho_{vr})$ over dated
//! `YieldTermStructure`s and optional [`DatedAnalyticHestonHullWhite`] control variate.

use crate::{HestonQeStep, PhiloxRng};
use ql_math::sample_moments::{AntitheticStats, MonteCarloMoments, SampleError};
use ql_models::ql_curves::{YieldTermStructure, curve_time, log_discount_ratio};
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
        ql_math::correlation3_determinant(self.rho_sv, self.rho_sr, self.rho_vr)
    }

    pub fn validate(&self) -> Result<(f64, f64, f64), McHestonHullWhiteError> {
        let (sv, sr, vr) = (self.rho_sv, self.rho_sr, self.rho_vr);
        if sv.abs() >= 1. || !ql_math::is_psd_correlation3(sv, sr, vr) {
            return Err(McHestonHullWhiteError::InvalidInput(
                "3x3 Heston-Hull-White correlations must be positive semidefinite with |rho_sv| < 1",
            ));
        }
        let l_r2 = ((1. - vr) * (1. + vr)).sqrt();
        let c_sr = if l_r2 == 0. {
            0.
        } else {
            (-sv).mul_add(vr, sr) / l_r2
        };
        let c_s_perp = (-c_sr).mul_add(c_sr, (1. - sv) * (1. + sv)).max(0.).sqrt();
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
    qe: HestonQeStep,
    exp_neg_a_dt: f64,
    b_dt: f64,
    mu2: f64,
    s2: f64,
    mu3: f64,
    s3: f64,
    sigma_r: f64,
    delta_phi: f64,
    neg_delta_q: f64,
}

#[derive(Clone, Copy, Default)]
struct PathState {
    log_return: f64,
    short_rate_factor: f64,
    integrated_rate: f64,
}

impl PathState {
    fn advance(&mut self, cell: &StepCell, g_x: f64, g_i: f64, drift: f64, shock: f64) {
        let delta_r = cell.delta_phi + cell.b_dt * self.short_rate_factor + cell.sigma_r * g_i;
        self.short_rate_factor = cell.exp_neg_a_dt * self.short_rate_factor + cell.sigma_r * g_x;
        self.integrated_rate += delta_r;
        self.log_return += delta_r + cell.neg_delta_q + drift + shock;
    }

    fn spot_and_discount(self, initial: f64) -> Result<(f64, f64), McHestonHullWhiteError> {
        let spot = crate::paths::spot_from_log_return(initial, self.log_return);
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
    values: impl ExactSizeIterator<Item = Result<f64, McHestonHullWhiteError>>,
) -> Result<(f64, f64), McHestonHullWhiteError> {
    if raw_pairs && values.len().is_multiple_of(2) {
        let mut pairs = MonteCarloMoments::in_path_order();
        let mut first = 0.;
        for (i, draw) in values.enumerate() {
            if i.is_multiple_of(2) {
                first = draw?;
            } else {
                pairs.push_pair(first, draw?).map_err(sampling_error)?;
            }
        }
        return crate::paths::pair_estimate(&pairs).map_err(sampling_error);
    }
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
            || !self.hw_a.is_finite()
            || self.hw_a < 0.0
            || !h.is_valid()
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
        let knots = self
            .hw_vol
            .knot_times()
            .iter()
            .chain(r_curve.integration_knots())
            .chain(q_curve.integration_knots())
            .chain(extra_times)
            .copied();
        // Each step consumes two distinct 32-bit Philox counters.
        let grid = crate::paths::simulation_time_grid(
            expiry_time,
            knots,
            self.n_steps.max(1),
            u32::MAX as usize / 2 + 1,
        )
        .map_err(McHestonHullWhiteError::InvalidInput)?;
        let m = grid.len() - 1;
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
            let delta_phi = log_discount_ratio(r_curve, s, prev_df_r, t, df_r)
                + 0.5 * (bond_var_t - prev_bond_var);
            let neg_delta_q = -log_discount_ratio(q_curve, s, prev_df_q, t, df_q);

            prev_bond_var = bond_var_t;
            prev_df_r = df_r;
            prev_df_q = df_q;

            let a_dt = self.hw_a * dt;
            let exp_neg_a_dt = (-a_dt).exp();
            let dec_a = hw_decay_ratio(a_dt);
            let b_dt = dt * dec_a;
            let sqrt_dt = dt.sqrt();
            let mu2 = sqrt_dt * dec_a;
            let int_mean = hw_b_integral_ratio(a_dt);
            let mu3 = dt * sqrt_dt * int_mean;
            // X + a I = ΔW for an OU shock and its integral, so s2 = a s3.
            // Use the integral near a=0 and the terminal factor for large a dt.
            let (s2, s3) = if a_dt <= 1. {
                let residual = sqrt_dt
                    * (hw_b_squared_ratio(a_dt) - int_mean * int_mean)
                        .max(0.)
                        .sqrt();
                (a_dt * residual, dt * residual)
            } else {
                let residual = sqrt_dt * (hw_decay_ratio(2. * a_dt) - dec_a * dec_a).max(0.).sqrt();
                (residual, residual / self.hw_a)
            };

            let params = HestonParams {
                rho: self.correlations.rho_sv,
                ..self.heston
            };
            let qe = HestonQeStep::new(&params, dt, 0.)
                .map_err(|_| McHestonHullWhiteError::Numerical("invalid QE-M step"))?;
            cells.push(StepCell {
                qe,
                exp_neg_a_dt,
                b_dt,
                mu2,
                s2,
                mu3,
                s3,
                sigma_r,
                delta_phi,
                neg_delta_q,
            });
        }

        Ok((grid, cells))
    }

    fn draw_path(
        &self,
        cells: &[StepCell],
        (l_r2, c_sr, c_s_perp): (f64, f64, f64),
        (id, sign): (u64, f64),
        with_control: bool,
        mut observe: impl FnMut(usize, PathState, f64) -> Result<(), McHestonHullWhiteError>,
    ) -> Result<(PathState, PathState), McHestonHullWhiteError> {
        let mut path = PathState::default();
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
            let (next, drift, orth_std) = cell.qe.advance_hhw(v, w1, rho_sv).map_err(|_| {
                McHestonHullWhiteError::Numerical("invalid QE-M transition or moment")
            })?;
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

    // The control fit uses complete pair means for even runs. Delay all
    // other pairing until the statistics can retain the midpoint residual.
    fn samples<const N: usize>(
        &self,
        fit_control: bool,
        mut draw: impl FnMut(u64, f64) -> Result<[f64; N], McHestonHullWhiteError>,
    ) -> (
        bool,
        impl ExactSizeIterator<Item = Result<[f64; N], McHestonHullWhiteError>>,
    ) {
        let n = self.n_paths.max(2);
        let averaged = self.antithetic && fit_control && n.is_multiple_of(2);
        let raw_pairs = self.antithetic && !averaged;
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
        if expiry_date < self.reference_date {
            return Err(McHestonHullWhiteError::InvalidInput(
                "expiry_date precedes reference_date",
            ));
        }
        let t = curve_time(&self.day_counter, self.reference_date, expiry_date);
        self.price_european_at_time(spot, strike, t, r_curve, q_curve, is_call)
    }

    /// Price a European Call or Put at continuous maturity `expiry_time >= 0` over general
    /// risk-free and dividend `YieldTermStructure`s.
    /// Control fitting uses independent draws or complete antithetic pairs.
    /// With fewer than three observations or negligible control variance the
    /// coefficient is fixed at one. Otherwise, fitting on the pricing sample
    /// can introduce finite-sample bias and the residual error is approximate.
    /// A final unpaired draw enters the price and error only.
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

        let max_log_return = f64::MAX.ln() - spot.ln();
        let payoff = |state: PathState| {
            if state.log_return > max_log_return || state.integrated_rate.abs() > 700. {
                let discounted_spot = crate::paths::spot_from_log_return(
                    spot,
                    state.log_return - state.integrated_rate,
                );
                let discounted_strike =
                    crate::paths::spot_from_log_return(strike, -state.integrated_rate);
                if discounted_spot.is_finite() && discounted_strike.is_finite() {
                    return Ok(crate::paths::intrinsic(
                        discounted_spot,
                        discounted_strike,
                        is_call,
                    ));
                }
            }
            let (s, df) = state.spot_and_discount(spot)?;
            let intrinsic = if is_call { s - strike } else { strike - s };
            Ok::<_, McHestonHullWhiteError>(intrinsic.max(0.0) * df)
        };
        let sim_single = |id, sign| {
            let (path, control) = self.draw_path(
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

        let (raw_pairs, samples) = self.samples(self.control_variate, sim_single);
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
        // A common binary cash unit keeps the regression invariant under a
        // change of currency. The unpaired draw cannot influence the fit.
        let peak = units.clone().fold(0_f64, |p, [x, y]| p.max(x).max(y));
        let unit = crate::paths::cash_unit(peak);
        let units = units.map(|pair| pair.map(|x| x / unit));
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
        // Two points determine a line exactly, leaving no residual degrees
        // of freedom to estimate the sampling error.
        let fitted = n_eff > 2 && var_y > 1e-20 * n_f * mean_y * mean_y;
        let beta = if fitted {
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
            let (mean_x, mean_y) = (mean_x * unit, mean_y * unit);
            let mut residuals = MonteCarloMoments::default();
            for [x, y] in paths {
                residuals
                    .push((x - mean_x) - beta * (y - mean_y))
                    .map_err(sampling_error)?;
            }
            // Only an estimated slope uses a second degree of freedom.
            let se = if n_eff > 1 {
                let se = residuals.estimate().map_err(sampling_error)?.1;
                if fitted {
                    se * ((n_f - 1.0) / (n_f - 2.0)).sqrt()
                } else {
                    se
                }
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
        if observation_dates.is_empty()
            || observation_dates[0] <= self.reference_date
            || observation_dates.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(McHestonHullWhiteError::InvalidInput(
                "observation_dates must increase strictly after reference_date",
            ));
        }
        let cholesky = self.validate_model(spot)?;
        let obs_times: Vec<f64> = observation_dates
            .iter()
            .map(|&d| curve_time(&self.day_counter, self.reference_date, d))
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
            if obs_times.get(cursor) == Some(&t1) {
                obs_at_step[k] = Some(cursor);
                cursor += 1;
            }
        }
        if cursor != obs_times.len() {
            return Err(McHestonHullWhiteError::InvalidInput(
                "observation_dates could not be uniquely mapped onto simulation grid",
            ));
        }

        let mut state_buf = vec![(0.0, 0.0, 0.0, 0.0); obs_times.len()];
        let run_one = |id, sign| {
            self.draw_path(&cells, cholesky, (id, sign), false, |k, path, v| {
                if let Some(oi) = obs_at_step[k] {
                    let (s, df) = path.spot_and_discount(spot)?;
                    state_buf[oi] = (obs_times[oi], s, v, df);
                }
                Ok(())
            })?;
            Ok([payoff(&state_buf)])
        };
        let (raw_pairs, samples) = self.samples(false, run_one);
        estimate(
            raw_pairs,
            samples.map(|sample| sample.map(|[payoff]| payoff)),
        )
    }
}
