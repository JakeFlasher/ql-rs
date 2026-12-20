//! Full 3-state `(x, y, V)` Andersen-QE Monte Carlo & 2-fold cross-fitted LSMC engines
//! for European/Bermudan swaptions and CMS/CMS-spread derivatives under [`SvCheyetteModel`].

use super::{
    SvCheyetteBermudanSpec, SvCheyetteCmsSpec, SvCheyetteModel, build_time_grid, real_decay_ratio,
};
use crate::capfloor::RatesError;
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_mc::{MonteCarloMoments, PhiloxRng, SampleError};

/// Monte Carlo configuration for full 3-state `(x, y, V)` Andersen-QE simulation & LSMC.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteQeMcConfig {
    /// Total number of antithetic paths (rounded up to an even integer >= 4).
    pub n_paths: usize,
    /// Time steps per year.
    pub steps_per_year: usize,
    /// Minimum number of time steps across the horizon.
    pub min_steps: usize,
    /// Philox RNG seed.
    pub seed: u64,
    /// Andersen QE quadratic/exponential branch threshold `1 < psi_c <= 2` (default `1.5`).
    pub psi_critical: f64,
}

impl Default for SvCheyetteQeMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 16_384,
            steps_per_year: 24,
            min_steps: 16,
            seed: 42,
            psi_critical: 1.5,
        }
    }
}

impl SvCheyetteQeMcConfig {
    fn path_count(&self) -> Result<usize, RatesError> {
        if self.n_paths < 4
            || self.steps_per_year == 0
            || self.min_steps == 0
            || !(self.psi_critical > 1.0 && self.psi_critical <= 2.0)
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteQeMcConfig".into(),
            ));
        }
        let n_paths = self
            .n_paths
            .checked_next_multiple_of(2)
            .ok_or_else(|| RatesError::InvalidInput("antithetic path count overflow".into()))?;
        if std::alloc::Layout::array::<f64>(n_paths).is_err() {
            return Err(RatesError::InvalidInput("too many QE paths".into()));
        }
        Ok(n_paths)
    }

    fn time_grid(
        &self,
        model: &SvCheyetteModel<f64>,
        events: &[f64],
    ) -> Result<Vec<f64>, RatesError> {
        let horizon = *events
            .last()
            .expect("validated non-empty exercise schedule");
        let mut mandatory = events.to_vec();
        mandatory.extend(
            model
                .pillars
                .iter()
                .map(|p| p.time)
                .filter(|&t| t < horizon),
        );
        // Philox uses the step index as a u32 counter. Check before allocating the grid.
        let target = ((horizon * self.steps_per_year as f64).ceil() as usize).max(self.min_steps);
        let max_steps = target.saturating_add(mandatory.len());
        if max_steps > u32::MAX as usize
            || std::alloc::Layout::array::<(f64, f64, f64)>(max_steps).is_err()
        {
            return Err(RatesError::InvalidInput("too many QE time steps".into()));
        }
        Ok(build_time_grid(
            horizon,
            &mandatory,
            self.steps_per_year,
            self.min_steps,
        ))
    }
}

fn step_parameters(model: &SvCheyetteModel<f64>, grid: &[f64]) -> Vec<(f64, f64, f64)> {
    grid.windows(2)
        .map(|w| {
            let (sig, b) = model.sigma_and_skew_at(0.5 * (w[0] + w[1]));
            (w[1] - w[0], sig, b)
        })
        .collect()
}

/// Valuation report from [`price_sv_cheyette_qe_mc`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteQeMcReport {
    pub bermudan_price: f64,
    /// Pair-based sampling error conditional on the fitted stopping policies.
    /// This diagnostic excludes policy-fitting uncertainty.
    pub bermudan_std_error: f64,
    pub european_prices: Vec<f64>,
    pub european_std_errors: Vec<f64>,
    pub discount_bond_prices: Vec<f64>,
}

/// Valuation report from [`price_sv_cheyette_cms_qe_mc`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteCmsMcReport {
    pub cms_expected_rate_1: f64,
    pub cms_expected_rate_2: Option<f64>,
    pub convexity_adjustment_1: f64,
    pub convexity_adjustment_2: Option<f64>,
    pub cms_coupon_pv: f64,
    pub option_pv: f64,
    pub option_std_error: f64,
    pub discount_bond_pay: f64,
}

/// Andersen exponential-mean quadrature weight `gamma2` so that
/// `E[(1 - gamma2) * V_t + gamma2 * V_{t+dt} | V_t] == (1/dt) * int_t^{t+dt} E[V_s | V_t] ds`.
#[inline]
fn cir_exp_mean_gamma2(u: f64) -> f64 {
    if u <= 0.0 {
        0.5
    } else if u < 1e-3 {
        let u2 = u * u;
        0.5 + u * (1.0 / 12.0 - u2 * (1.0 / 720.0 - u2 / 30_240.0))
    } else {
        (1.0 - real_decay_ratio(u)) / (-(-u).exp_m1())
    }
}

/// One Andersen (2008) QE step for the full 3-state SV-Cheyette SDE `(x, y, V, int_x)` over `dt`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn qe_step_3state(
    kappa: f64,
    theta_v: f64,
    eps_v: f64,
    rho_xv: f64,
    sqrt_one_minus_rho2: f64,
    sig_r: f64,
    b_r: f64,
    dt: f64,
    psi_c: f64,
    z_v: f64,
    z_perp: f64,
    x: &mut f64,
    y: &mut f64,
    v: &mut f64,
    int_x: &mut f64,
) {
    let v_cur = *v;
    let u = theta_v * dt;
    let e_v = (-u).exp();
    let v_next = if eps_v <= 1e-14 {
        (1.0 + (v_cur - 1.0) * e_v).max(0.0)
    } else {
        let d1_v = dt * real_decay_ratio(u);
        let m = (v_cur * e_v + (1.0 - e_v)).max(1e-16);
        let s2 = (v_cur * eps_v * eps_v * e_v * d1_v + 0.5 * eps_v * eps_v * theta_v * d1_v * d1_v)
            .max(0.0);
        let psi = s2 / (m * m);
        if psi <= 1e-12 {
            (m + s2.sqrt() * z_v).max(0.0)
        } else if psi <= psi_c {
            let two_over_psi = 2.0 / psi;
            let b2 = (two_over_psi - 1.0 + (two_over_psi * (two_over_psi - 1.0)).max(0.0).sqrt())
                .max(0.0);
            let a = m / (1.0 + b2);
            let b = b2.sqrt();
            a * (b + z_v) * (b + z_v)
        } else {
            let p = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p) / m;
            let u_cdf = z_v.norm_cdf().clamp(1e-15, 1.0 - 1e-15);
            if u_cdf <= p {
                0.0
            } else {
                ((1.0 - p) / (1.0 - u_cdf)).ln() / beta
            }
        }
    };

    // Exact exponential-mean CIR drift quadrature:
    // v_next - v_cur - theta_v * (1 - v_bar_exp) * dt == (1 + u * gamma2) * (v_next - m)
    // has identically zero drift for all (v_cur, theta_v, dt, eps_v).
    let gamma2 = cir_exp_mean_gamma2(u);
    let gamma1 = 1.0 - gamma2;
    let v_bar_exp = gamma1 * v_cur + gamma2 * v_next;
    let i_v = if eps_v > 1e-6 {
        (v_next - v_cur - theta_v * (1.0 - v_bar_exp) * dt) / eps_v
    } else {
        (v_bar_exp * dt).sqrt() * z_v
    };
    let dm = rho_xv * i_v + sqrt_one_minus_rho2 * (v_bar_exp * dt).sqrt() * z_perp;

    let x_cur = *x;
    let y_cur = *y;
    let e1 = (-kappa * dt).exp();
    let e2 = e1 * e1;
    let d1 = dt * real_decay_ratio(kappa * dt);
    let d2 = dt * real_decay_ratio(2.0 * kappa * dt);
    let ou_scale = (d2 / dt).sqrt();

    let lin0 = (1.0 + b_r * x_cur).max(0.0);
    let s0 = sig_r * lin0;
    // Milstein local-vol correction raises strong accuracy to O(dt) when b_r != 0.
    let dx_diff = if lin0 > 0.0 {
        s0 * dm + 0.5 * sig_r * b_r * s0 * (dm * dm - v_bar_exp * dt)
    } else {
        0.0
    };
    let x_pred = e1 * x_cur + d1 * y_cur + ou_scale * dx_diff;
    let lin1 = (1.0 + b_r * x_pred).max(0.0);
    let s1 = sig_r * lin1;
    let y_next = e2 * y_cur + d2 * (gamma1 * v_cur * s0 * s0 + gamma2 * v_next * s1 * s1);
    let x_next = e1 * x_cur + d1 * 0.5 * (y_cur + y_next) + ou_scale * dx_diff;

    *int_x += 0.5 * (x_cur + x_next) * dt;
    *x = x_next;
    *y = y_next;
    *v = v_next;
}

/// Evaluates the 7-term normalized 2D `(x, V)` regression basis for Longstaff-Schwartz LSMC.
#[inline]
fn lsmc_basis(
    x: f64,
    v: f64,
    x_mean: f64,
    x_inv_std: f64,
    v_mean: f64,
    v_inv_std: f64,
) -> [f64; 7] {
    let zx = ((x - x_mean) * x_inv_std).clamp(-6.0, 6.0);
    let zv = ((v - v_mean) * v_inv_std).clamp(-6.0, 6.0);
    [1.0, zx, zx * zx, zx * zx * zx, zv, zv * zv, zx * zv]
}

/// Fitted normalized 2D `(x, V)` LSMC continuation-value regression policy.
#[derive(Copy, Clone, Default)]
struct LsmcPolicy {
    beta: [f64; 7],
    x_mean: f64,
    x_inv_std: f64,
    v_mean: f64,
    v_inv_std: f64,
}

impl LsmcPolicy {
    fn continuation(&self, x: f64, v: f64) -> Option<f64> {
        let phi = lsmc_basis(
            x,
            v,
            self.x_mean,
            self.x_inv_std,
            self.v_mean,
            self.v_inv_std,
        );
        let value: f64 = phi.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        value.is_finite().then_some(value)
    }
}

/// Precomputed swap-tail discount ratios and Cheyette `G` factors at an exercise date.
struct PrecomputedSwapTail {
    p0_t0: f64,
    g0: f64,
    legs: Vec<(f64, f64, f64)>,
}

fn checked_discount(df: f64) -> Result<f64, RatesError> {
    if df.is_finite() && df > 0.0 {
        Ok(df)
    } else {
        Err(RatesError::InvalidInput(
            "invalid QE discount factor".into(),
        ))
    }
}

impl PrecomputedSwapTail {
    fn new<C: YieldTermStructure<f64>>(
        model: &SvCheyetteModel<f64>,
        curve: &C,
        fixing: f64,
        df_fixing: f64,
        times: &[f64],
    ) -> Result<Self, RatesError> {
        let ratio = |t| checked_discount(curve.discount_factor(t) / df_fixing);
        let p0_t0 = ratio(times[0])?;
        let g0 = model.g_factor(fixing, times[0]);
        let legs = times
            .windows(2)
            .map(|w| Ok((w[1] - w[0], ratio(w[1])?, model.g_factor(fixing, w[1]))))
            .collect::<Result<_, RatesError>>()?;
        Ok(Self { p0_t0, g0, legs })
    }

    fn floating_and_annuity(&self, x: f64, y: f64) -> Result<(f64, f64), RatesError> {
        let bond = |p0: f64, g: f64| checked_discount(p0 * (-g * x - 0.5 * g * g * y).exp());
        let start = bond(self.p0_t0, self.g0)?;
        let mut end = start;
        let mut annuity = 0.0;
        for &(tau, p0, g) in &self.legs {
            end = bond(p0, g)?;
            annuity += tau * end;
        }
        if !annuity.is_finite() || annuity <= 0.0 {
            return Err(RatesError::InvalidInput("invalid QE swap annuity".into()));
        }
        Ok((start - end, annuity))
    }

    fn swap_rate(&self, x: f64, y: f64) -> Result<f64, RatesError> {
        let (floating, annuity) = self.floating_and_annuity(x, y)?;
        Ok(floating / annuity)
    }
}

/// Fits continuation in exercise-date units on the in-the-money training paths.
fn fit_lsmc_betas(
    xs: &[f64],
    vs: &[f64],
    discounted: &[f64],
    discounts: &[f64],
    itm_indices: &[usize],
) -> Option<LsmcPolicy> {
    let target = |p: usize| discounted[p] / discounts[p];
    if itm_indices.len() < 8 {
        // Fit just the intercept when the seven-term basis would exhaust the sample.
        let mut moments = MonteCarloMoments::default();
        for &p in itm_indices {
            moments.push(target(p)).ok()?;
        }
        let mut policy = LsmcPolicy::default();
        policy.beta[0] = moments.sample_mean().ok()?;
        return Some(policy);
    }

    let inv_n = 1.0 / itm_indices.len() as f64;
    let x_mean: f64 = itm_indices.iter().map(|&p| xs[p]).sum::<f64>() * inv_n;
    let v_mean: f64 = itm_indices.iter().map(|&p| vs[p]).sum::<f64>() * inv_n;
    let x_var: f64 = itm_indices
        .iter()
        .map(|&p| {
            let d = xs[p] - x_mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let v_var: f64 = itm_indices
        .iter()
        .map(|&p| {
            let d = vs[p] - v_mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let x_inv_std = if x_var > 1e-20 {
        1.0 / x_var.sqrt()
    } else {
        0.0
    };
    let v_inv_std = if v_var > 1e-20 {
        1.0 / v_var.sqrt()
    } else {
        0.0
    };

    let mut ata = DMatrix::zeros(7, 7);
    let mut atb = DVector::<f64>::zeros(7);
    for &p in itm_indices {
        let phi = lsmc_basis(xs[p], vs[p], x_mean, x_inv_std, v_mean, v_inv_std);
        let y = target(p);
        if !y.is_finite() {
            return None;
        }
        for r in 0..7 {
            atb[r] += phi[r] * y;
            for c in 0..7 {
                ata[(r, c)] += phi[r] * phi[c];
            }
        }
    }
    let svd = ata.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let sol = svd.solve(&atb, 1e-10 * s_max).ok()?;
    if !sol.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(LsmcPolicy {
        beta: std::array::from_fn(|k| sol[k]),
        x_mean,
        x_inv_std,
        v_mean,
        v_inv_std,
    })
}

fn sample_error(error: SampleError) -> RatesError {
    RatesError::InvalidInput(format!("invalid QE antithetic pair ({error})"))
}

fn pair_std_error(moments: &MonteCarloMoments) -> Result<f64, RatesError> {
    moments.estimate().map(|(_, se)| se).map_err(sample_error)
}

/// Evaluates European and co-terminal Bermudan swaptions under the full 3-state `(x, y, V)`
/// [`SvCheyetteModel`] via antithetic Andersen-QE Monte Carlo and 2-fold cross-fitted
/// Longstaff-Schwartz LSMC (eliminating foresight bias while preserving full path efficiency).
pub fn price_sv_cheyette_qe_mc<C: YieldTermStructure<f64>>(
    model: &SvCheyetteModel<f64>,
    curve: &C,
    spec: &SvCheyetteBermudanSpec<f64>,
    cfg: &SvCheyetteQeMcConfig,
) -> Result<SvCheyetteQeMcReport, RatesError> {
    model.validate()?;
    let n_paths = cfg.path_count()?;
    let start_indices = spec.validate()?;
    let n_ex = spec.exercise_times.len();
    let time_grid = cfg.time_grid(model, &spec.exercise_times)?;

    let mut ex_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
    for (ex_idx, &te) in spec.exercise_times.iter().enumerate() {
        let g_idx = time_grid
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - te).abs().total_cmp(&(*b - te).abs()))
            .map(|(idx, _)| idx)
            .unwrap();
        ex_at_step[g_idx] = Some(ex_idx);
    }

    let step_params = step_parameters(model, &time_grid);

    let p0_ex: Vec<f64> = spec
        .exercise_times
        .iter()
        .map(|&t| checked_discount(curve.discount_factor(t)))
        .collect::<Result<_, _>>()?;

    // Precompute bond discounts & G factors for each exercise tail.
    let tail_data: Vec<PrecomputedSwapTail> = spec
        .exercise_times
        .iter()
        .enumerate()
        .map(|(e_idx, &te)| {
            let tail = &spec.swap_times[start_indices[e_idx]..];
            PrecomputedSwapTail::new(model, curve, te, p0_ex[e_idx], tail)
        })
        .collect::<Result<_, _>>()?;

    let n_pairs = n_paths / 2;
    let rng = PhiloxRng::new(cfg.seed);
    let sqrt_1mr2 = (1.0 - model.rho_xv * model.rho_xv).max(0.0).sqrt();

    let mut xs = vec![vec![0.0; n_paths]; n_ex];
    let mut vs = vec![vec![0.0; n_paths]; n_ex];
    let mut disc_factors = vec![vec![0.0; n_paths]; n_ex];
    let mut payoffs = vec![vec![0.0; n_paths]; n_ex];
    let mut euro_sum = vec![0.0; n_ex];
    let mut euro_pairs = vec![MonteCarloMoments::default(); n_ex];
    let mut bond_sum = vec![0.0; n_ex];

    let omega = if spec.is_payer { 1.0 } else { -1.0 };

    for pair_idx in 0..n_pairs {
        for (a_idx, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            let p_idx = 2 * pair_idx + a_idx;
            let mut x = 0.0;
            let mut y = 0.0;
            let mut v = model.v0;
            let mut int_x = 0.0;

            for (step, &(dt, sig_r, b_r)) in step_params.iter().enumerate() {
                let normals = rng.normal4(pair_idx as u64, step as u32);
                let z_v = normals[0] * sign;
                let z_perp = normals[1] * sign;
                qe_step_3state(
                    model.kappa,
                    model.theta_v,
                    model.epsilon_v,
                    model.rho_xv,
                    sqrt_1mr2,
                    sig_r,
                    b_r,
                    dt,
                    cfg.psi_critical,
                    z_v,
                    z_perp,
                    &mut x,
                    &mut y,
                    &mut v,
                    &mut int_x,
                );

                if let Some(ex_idx) = ex_at_step[step + 1] {
                    let df = checked_discount(p0_ex[ex_idx] * (-int_x).exp())?;
                    let (floating, ann) = tail_data[ex_idx].floating_and_annuity(x, y)?;
                    let imm = spec.notional * (omega * (floating - spec.strike * ann)).max(0.0);
                    let pv = df * imm;

                    xs[ex_idx][p_idx] = x;
                    vs[ex_idx][p_idx] = v;
                    disc_factors[ex_idx][p_idx] = df;
                    payoffs[ex_idx][p_idx] = imm;
                    euro_sum[ex_idx] += pv;
                    if a_idx == 1 {
                        let first = disc_factors[ex_idx][p_idx - 1] * payoffs[ex_idx][p_idx - 1];
                        euro_pairs[ex_idx]
                            .push(first.midpoint(pv))
                            .map_err(sample_error)?;
                    }
                    bond_sum[ex_idx] += df;
                }
            }
        }
    }

    let non_finite =
        || RatesError::InvalidInput("non-finite output in price_sv_cheyette_qe_mc".into());

    let inv_paths = 1.0 / n_paths as f64;
    let european_prices: Vec<f64> = euro_sum.iter().map(|&s| s * inv_paths).collect();
    let european_std_errors: Vec<f64> = euro_pairs
        .iter()
        .map(pair_std_error)
        .collect::<Result<_, _>>()?;
    let discount_bond_prices: Vec<f64> = bond_sum.iter().map(|&s| s * inv_paths).collect();
    if !european_prices.iter().all(|v| v.is_finite())
        || !discount_bond_prices
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    {
        return Err(non_finite());
    }

    if n_ex == 1 {
        return Ok(SvCheyetteQeMcReport {
            bermudan_price: european_prices[0],
            bermudan_std_error: european_std_errors[0],
            european_prices,
            european_std_errors,
            discount_bond_prices,
        });
    }

    // 2-fold cross-fitted Longstaff-Schwartz LSMC across antithetic pairs:
    // fold A = pairs [0..mid_pair), fold B = pairs [mid_pair..n_pairs).
    // Regression betas are trained on the training fold and evaluated out-of-sample on the test fold.
    let mid_pair = n_pairs / 2;
    let mut berm_discounted = vec![0.0; n_paths];

    for fold in 0..2 {
        let (train_lo, train_hi, eval_lo, eval_hi) = if fold == 0 {
            (0, 2 * mid_pair, 2 * mid_pair, n_paths)
        } else {
            (2 * mid_pair, n_paths, 0, 2 * mid_pair)
        };
        // Backward pass on training fold to learn exercise policies beta[ex_idx].
        let mut cf_train = vec![0.0; n_paths];
        for p in train_lo..train_hi {
            cf_train[p] = disc_factors[n_ex - 1][p] * payoffs[n_ex - 1][p];
        }
        let mut policies: Vec<Option<LsmcPolicy>> = vec![None; n_ex];

        for e in (0..n_ex - 1).rev() {
            let itm: Vec<_> = (train_lo..train_hi)
                .filter(|&p| payoffs[e][p] > 0.0)
                .collect();
            if !itm.is_empty() {
                let pol = fit_lsmc_betas(&xs[e], &vs[e], &cf_train, &disc_factors[e], &itm)
                    .ok_or_else(non_finite)?;
                for &p in &itm {
                    let cont = pol
                        .continuation(xs[e][p], vs[e][p])
                        .ok_or_else(non_finite)?;
                    if payoffs[e][p] >= cont {
                        cf_train[p] = disc_factors[e][p] * payoffs[e][p];
                    }
                }
                policies[e] = Some(pol);
            }
        }

        // Forward out-of-sample stopping evaluation on the held-out fold.
        for p in eval_lo..eval_hi {
            let mut stopped_pv = disc_factors[n_ex - 1][p] * payoffs[n_ex - 1][p];
            for e in 0..n_ex - 1 {
                if payoffs[e][p] > 0.0
                    && let Some(pol) = policies[e]
                {
                    let cont = pol
                        .continuation(xs[e][p], vs[e][p])
                        .ok_or_else(non_finite)?;
                    if payoffs[e][p] >= cont {
                        stopped_pv = disc_factors[e][p] * payoffs[e][p];
                        break;
                    }
                }
            }
            berm_discounted[p] = stopped_pv;
        }
    }

    let mut berm_sum = 0.0;
    let mut berm_pairs = MonteCarloMoments::default();
    for &[first, second] in berm_discounted.as_chunks::<2>().0 {
        let pair_avg = first.midpoint(second);
        berm_sum += pair_avg;
        berm_pairs.push(pair_avg).map_err(sample_error)?;
    }
    let bermudan_price = berm_sum / n_pairs as f64;
    if !bermudan_price.is_finite() {
        return Err(non_finite());
    }
    let bermudan_std_error = pair_std_error(&berm_pairs)?;

    Ok(SvCheyetteQeMcReport {
        bermudan_price,
        bermudan_std_error,
        european_prices,
        european_std_errors,
        discount_bond_prices,
    })
}

/// Cross-checks CMS convexity adjustment and CMS-spread option valuation against the
/// full 3-state `(x, y, V)` Andersen-QE Monte Carlo simulation.
pub fn price_sv_cheyette_cms_qe_mc<C: YieldTermStructure<f64>>(
    model: &SvCheyetteModel<f64>,
    curve: &C,
    spec: &SvCheyetteCmsSpec<f64>,
    cfg: &SvCheyetteQeMcConfig,
) -> Result<SvCheyetteCmsMcReport, RatesError> {
    model.validate()?;
    spec.validate()?;
    let n_paths = cfg.path_count()?;

    let tf = spec.fixing_time;
    let tp = spec.payment_time;
    let p0_tf = checked_discount(curve.discount_factor(tf))?;
    let p0_tp = checked_discount(curve.discount_factor(tp))?;
    let (s0_1, _) = model.swap_rate_and_annuity(curve, 0.0, &spec.swap_times_1, 0.0, 0.0)?;
    let s0_2 = match spec.swap_times_2 {
        Some(ref st2) => Some(model.swap_rate_and_annuity(curve, 0.0, st2, 0.0, 0.0)?.0),
        None => None,
    };

    let time_grid = cfg.time_grid(model, &[tf])?;
    let step_params = step_parameters(model, &time_grid);
    let precomp_swap = |times: &[f64]| PrecomputedSwapTail::new(model, curve, tf, p0_tf, times);
    let swap1 = precomp_swap(&spec.swap_times_1)?;
    let swap2 = spec.swap_times_2.as_deref().map(precomp_swap).transpose()?;
    let p_pay_ratio = checked_discount(p0_tp / p0_tf)?;
    let g_pay = model.g_factor(tf, tp);

    let n_pairs = n_paths / 2;
    let rng = PhiloxRng::new(cfg.seed);
    let sqrt_1mr2 = (1.0 - model.rho_xv * model.rho_xv).max(0.0).sqrt();
    let scale = spec.notional * spec.accrual_factor;

    let mut bond_pay_sum = 0.0;
    let mut s1_pay_sum = 0.0;
    let mut s2_pay_sum = 0.0;
    let mut opt_sum = 0.0;
    let mut opt_pairs = MonteCarloMoments::default();

    for pair_idx in 0..n_pairs {
        let mut pair_opt = [0.0; 2];
        for (a_idx, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            let mut x = 0.0;
            let mut y = 0.0;
            let mut v = model.v0;
            let mut int_x = 0.0;
            for (step, &(dt, sig_r, b_r)) in step_params.iter().enumerate() {
                let normals = rng.normal4(pair_idx as u64, step as u32);
                qe_step_3state(
                    model.kappa,
                    model.theta_v,
                    model.epsilon_v,
                    model.rho_xv,
                    sqrt_1mr2,
                    sig_r,
                    b_r,
                    dt,
                    cfg.psi_critical,
                    normals[0] * sign,
                    normals[1] * sign,
                    &mut x,
                    &mut y,
                    &mut v,
                    &mut int_x,
                );
            }
            let df_tf = p0_tf * (-int_x).exp();
            let p_tf_tp = p_pay_ratio * (-g_pay * x - 0.5 * g_pay * g_pay * y).exp();
            let df_pay = checked_discount(df_tf * p_tf_tp)?;
            let r1 = swap1.swap_rate(x, y)?;
            let r2 = swap2.as_ref().map(|sw| sw.swap_rate(x, y)).transpose()?;
            let index_rate = match r2 {
                Some(v2) => spec.gearing_1 * r1 - spec.gearing_2 * v2 + spec.margin,
                None => spec.gearing_1 * r1 + spec.margin,
            };
            let payoff = if spec.is_cap {
                (index_rate - spec.strike).max(0.0)
            } else {
                (spec.strike - index_rate).max(0.0)
            };
            let opt_pv = scale * df_pay * payoff;

            bond_pay_sum += df_pay;
            s1_pay_sum += df_pay * r1;
            if let Some(v2) = r2 {
                s2_pay_sum += df_pay * v2;
            }
            opt_sum += opt_pv;
            pair_opt[a_idx] = opt_pv;
        }
        opt_pairs
            .push(pair_opt[0].midpoint(pair_opt[1]))
            .map_err(sample_error)?;
    }

    let non_finite =
        || RatesError::InvalidInput("non-finite output in price_sv_cheyette_cms_qe_mc".into());

    let inv_paths = 1.0 / n_paths as f64;
    let discount_bond_pay = bond_pay_sum * inv_paths;
    if !discount_bond_pay.is_finite() || discount_bond_pay <= 0.0 {
        return Err(non_finite());
    }
    let cms_expected_rate_1 = (s1_pay_sum * inv_paths) / discount_bond_pay;
    let cms_expected_rate_2 = s0_2.map(|_| (s2_pay_sum * inv_paths) / discount_bond_pay);
    let convexity_adjustment_1 = cms_expected_rate_1 - s0_1;
    let convexity_adjustment_2 = cms_expected_rate_2.zip(s0_2).map(|(e2, f2)| e2 - f2);
    let expected_index = match cms_expected_rate_2 {
        Some(e2) => spec.gearing_1 * cms_expected_rate_1 - spec.gearing_2 * e2 + spec.margin,
        None => spec.gearing_1 * cms_expected_rate_1 + spec.margin,
    };
    let cms_coupon_pv = scale * p0_tp * expected_index;
    let option_pv = opt_sum * inv_paths;
    let option_std_error = pair_std_error(&opt_pairs)?;

    if ![
        cms_expected_rate_1,
        convexity_adjustment_1,
        cms_coupon_pv,
        option_pv,
        option_std_error,
        discount_bond_pay,
    ]
    .iter()
    .all(|v| v.is_finite())
        || cms_expected_rate_2.is_some_and(|v| !v.is_finite())
        || convexity_adjustment_2.is_some_and(|v| !v.is_finite())
    {
        return Err(non_finite());
    }

    Ok(SvCheyetteCmsMcReport {
        cms_expected_rate_1,
        cms_expected_rate_2,
        convexity_adjustment_1,
        convexity_adjustment_2,
        cms_coupon_pv,
        option_pv,
        option_std_error,
        discount_bond_pay,
    })
}
