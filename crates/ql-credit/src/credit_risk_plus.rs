//! CreditRisk+ multi-sector Poisson/Gamma Panjer loss-distribution engine.
//!
//! Implements the actuarial CreditRisk+ model (Credit Suisse, 1997; Haaf, Reiss
//! & Schoenmakers, 2003; Caspers, QuantLib `CreditRiskPlus`):
//! - Exposure banding into integer multiples `\nu_A >= 1` of `loss_unit` with
//!   mean-preserving adjusted intensity `\varepsilon_A = E_A p_A / (\nu_A u)`;
//! - Nonnegative per-sector Panjer probability-generating-function recursions
//!   for both Poisson (idiosyncratic) and Gamma-frailty (compound Negative Binomial)
//!   sectors, combined by discrete convolution;
//! - Exact sector/total expected loss and variance, discrete VaR and coherent
//!   Expected Shortfall (ES), and exact conditional-PGF Euler risk contributions
//!   `E[L_A | L = n u]` satisfying `\sum_A E[L_A | L = n u] = n u` identically.

use crate::CreditError;

/// Single-obligor exposure, unconditional default rate, and sector weights in CreditRisk+.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditRiskPlusObligor {
    /// Loss-given-default exposure `E_A >= 0` in currency.
    pub exposure: f64,
    /// Unconditional horizon default probability / intensity `p_A >= 0`.
    pub default_probability: f64,
    /// Fraction `w_{A, 0} \in [0, 1]` assigned to the idiosyncratic Poisson sector.
    pub idiosyncratic_weight: f64,
    /// Fractions `w_{A, 1..=K} >= 0` assigned to systematic Gamma sectors (`w_{A,0} + \sum_k w_{A,k} = 1`).
    pub sector_weights: Vec<f64>,
}

impl CreditRiskPlusObligor {
    /// Assign 100% of the obligor's default intensity to systematic sector `sector_index`.
    pub fn single_sector(
        exposure: f64,
        default_probability: f64,
        sector_index: usize,
        num_sectors: usize,
    ) -> Result<Self, CreditError> {
        if sector_index >= num_sectors {
            return Err(CreditError::InvalidInput);
        }
        let mut sector_weights = vec![0.0; num_sectors];
        sector_weights[sector_index] = 1.0;
        Ok(Self {
            exposure,
            default_probability,
            idiosyncratic_weight: 0.0,
            sector_weights,
        })
    }

    /// Assign 100% of the obligor's default intensity to the idiosyncratic Poisson sector.
    pub fn idiosyncratic(exposure: f64, default_probability: f64, num_sectors: usize) -> Self {
        Self {
            exposure,
            default_probability,
            idiosyncratic_weight: 1.0,
            sector_weights: vec![0.0; num_sectors],
        }
    }

    /// Assign general multi-sector weights `w_{A, 0} + \sum_{k=1}^K w_{A, k} = 1`.
    pub fn multi_sector(
        exposure: f64,
        default_probability: f64,
        idiosyncratic_weight: f64,
        sector_weights: Vec<f64>,
    ) -> Self {
        Self {
            exposure,
            default_probability,
            idiosyncratic_weight,
            sector_weights,
        }
    }
}

/// Multi-sector CreditRisk+ portfolio specification.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditRiskPlusSpec {
    pub obligors: Vec<CreditRiskPlusObligor>,
    /// Relative default variance `(\sigma_k / \mu_k)^2 >= 0` for each systematic sector `k = 0..K`.
    /// A zero entry treats that sector as deterministic-intensity Poisson.
    pub sector_relative_variances: Vec<f64>,
    /// Positive currency loss unit `u > 0` for exposure banding.
    pub loss_unit: f64,
    /// Upper bound on uncaptured upper-tail probability `1 - \sum_{n=0}^M p_n`.
    pub tail_tolerance: f64,
}

impl CreditRiskPlusSpec {
    /// Construct from QuantLib-style parallel arrays of single-sector obligor assignments.
    pub fn from_single_sector_assignments(
        exposures: &[f64],
        default_probabilities: &[f64],
        sectors: &[usize],
        sector_relative_variances: Vec<f64>,
        loss_unit: f64,
    ) -> Result<Self, CreditError> {
        let n = exposures.len();
        if n == 0 || default_probabilities.len() != n || sectors.len() != n {
            return Err(CreditError::InvalidInput);
        }
        let k = sector_relative_variances.len();
        let mut obligors = Vec::with_capacity(n);
        for i in 0..n {
            obligors.push(CreditRiskPlusObligor::single_sector(
                exposures[i],
                default_probabilities[i],
                sectors[i],
                k,
            )?);
        }
        Ok(Self {
            obligors,
            sector_relative_variances,
            loss_unit,
            tail_tolerance: 1e-12,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct BandedObligor {
    band: usize,
    eps: f64,
    idio_weight: f64,
    sector_weights: Vec<f64>,
}

/// Computed CreditRisk+ loss distribution, exact moments, and risk-allocation data.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditRiskPlus {
    pub loss_unit: f64,
    /// Grid values `n * loss_unit` for `n = 0..=M`.
    pub loss_levels: Vec<f64>,
    /// Discrete probability masses `P(L = n * loss_unit)`.
    pub probabilities: Vec<f64>,
    /// Cumulative probabilities `P(L <= n * loss_unit)`.
    pub cumulative_probabilities: Vec<f64>,
    /// Total captured probability mass `\sum_{n=0}^M p_n`.
    pub total_mass: f64,
    /// Exact expected loss `\sum_A E_A p_A` (conserved under exposure banding).
    pub expected_loss: f64,
    /// Expected loss attributed to the idiosyncratic Poisson sector.
    pub idiosyncratic_expected_loss: f64,
    /// Expected loss attributed to each systematic sector `k = 0..K`.
    pub sector_expected_losses: Vec<f64>,
    /// Exact variance of the banded CreditRisk+ PGF `\sum_A (\nu_A u) E_A p_A + \sum_k v_k EL_k^2`.
    pub banded_variance: f64,
    /// Analytical unbanded CreditRisk+ variance `\sum_A E_A^2 p_A + \sum_k v_k EL_k^2`.
    pub analytical_variance: f64,
    /// Variance attributed to the idiosyncratic Poisson sector (banded).
    pub idiosyncratic_variance: f64,
    /// Variance attributed to each systematic sector `k = 0..K` (banded).
    pub sector_variances: Vec<f64>,
    /// Standard deviation `\sqrt{banded_variance}`.
    pub std_dev: f64,
    /// Exact Euler contributions to `std_dev` (`\sum_A c_A = std_dev`).
    pub marginal_std_dev_contributions: Vec<f64>,
    banded_obligors: Vec<BandedObligor>,
    active_gamma_sectors: Vec<(usize, Vec<f64>)>,
}

fn convolve_truncated(a: &[f64], b: &[f64], max_idx: usize) -> Vec<f64> {
    let len = (a.len() + b.len() - 1).min(max_idx + 1);
    let mut out = vec![0.0; len];
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0.0 || i >= len {
            continue;
        }
        let max_j = (len - 1 - i).min(b.len() - 1);
        for j in 0..=max_j {
            out[i + j] += ai * b[j];
        }
    }
    out
}

fn panjer_poisson_sector(lambdas_by_band: &[f64], max_idx: usize) -> Vec<f64> {
    let mu: f64 = lambdas_by_band.iter().sum();
    if mu <= 0.0 {
        let mut g = vec![0.0; max_idx + 1];
        g[0] = 1.0;
        return g;
    }
    // Split large Poisson intensities so exp(-mu / splits) never underflows.
    let splits = ((mu / 250.0).ceil() as usize).max(1);
    let scale = 1.0 / splits as f64;
    let max_band = lambdas_by_band.len().saturating_sub(1);
    let mut sub = vec![0.0; max_idx + 1];
    sub[0] = (-mu * scale).exp();
    for n in 1..=max_idx {
        let hi = n.min(max_band);
        let mut s = 0.0;
        for j in 1..=hi {
            let lam = lambdas_by_band[j] * scale;
            if lam > 0.0 {
                s += (j as f64) * lam * sub[n - j];
            }
        }
        sub[n] = s / (n as f64);
    }
    let mut acc = sub.clone();
    for _ in 1..splits {
        acc = convolve_truncated(&acc, &sub, max_idx);
    }
    acc
}

fn panjer_gamma_sector(mus_by_band: &[f64], rel_var: f64, max_idx: usize) -> (Vec<f64>, Vec<f64>) {
    let mu: f64 = mus_by_band.iter().sum();
    if mu <= 0.0 {
        let mut g = vec![0.0; max_idx + 1];
        g[0] = 1.0;
        let mut h = vec![0.0; max_idx + 1];
        h[0] = 1.0;
        return (g, h);
    }
    let alpha = 1.0 / rel_var;
    let denom = 1.0 + rel_var * mu;
    let max_band = mus_by_band.len().saturating_sub(1);
    let mut r = vec![0.0; max_band + 1];
    for j in 1..=max_band {
        r[j] = (rel_var * mus_by_band[j]) / denom;
    }
    // Auxiliary geometric series H_k(z) = (1 / (1 + v_k mu_k)) / (1 - sum_j r_{k,j} z^j)
    // used for exact conditional PGF obligor risk contributions.
    let mut h = vec![0.0; max_idx + 1];
    h[0] = 1.0 / denom;
    for n in 1..=max_idx {
        let hi = n.min(max_band);
        let mut s = 0.0;
        for j in 1..=hi {
            if r[j] > 0.0 {
                s += r[j] * h[n - j];
            }
        }
        h[n] = s;
    }

    let log_inv_g0 = alpha * (rel_var * mu).ln_1p();
    let splits = ((log_inv_g0 / 250.0).ceil() as usize).max(1);
    let alpha_sub = alpha / splits as f64;
    let mut sub = vec![0.0; max_idx + 1];
    sub[0] = (-log_inv_g0 / splits as f64).exp();
    for n in 1..=max_idx {
        let hi = n.min(max_band);
        let nf = n as f64;
        let mut s = 0.0;
        for j in 1..=hi {
            if r[j] > 0.0 {
                let jf = j as f64;
                s += ((nf - jf + alpha_sub * jf) / nf) * r[j] * sub[n - j];
            }
        }
        sub[n] = s;
    }
    let mut g = sub.clone();
    for _ in 1..splits {
        g = convolve_truncated(&g, &sub, max_idx);
    }
    (g, h)
}

impl CreditRiskPlus {
    /// Compute the multi-sector CreditRisk+ loss distribution, exact moments, and risk contributions.
    pub fn compute(spec: &CreditRiskPlusSpec) -> Result<Self, CreditError> {
        let k_sectors = spec.sector_relative_variances.len();
        if spec.obligors.is_empty()
            || !spec.loss_unit.is_finite()
            || spec.loss_unit <= 0.0
            || !spec.tail_tolerance.is_finite()
            || !(1e-15..0.5).contains(&spec.tail_tolerance)
            || spec
                .sector_relative_variances
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }

        let u = spec.loss_unit;
        let mut banded_obligors = Vec::with_capacity(spec.obligors.len());
        let mut max_band = 0usize;
        let mut expected_loss = 0.0;
        let mut idio_el = 0.0;
        let mut sector_els = vec![0.0; k_sectors];
        let mut idio_banded_second = 0.0;
        let mut sector_banded_second = vec![0.0; k_sectors];
        let mut unbanded_second = 0.0;

        for ob in &spec.obligors {
            if !ob.exposure.is_finite()
                || ob.exposure < 0.0
                || !ob.default_probability.is_finite()
                || !(0.0..=1.0).contains(&ob.default_probability)
                || !ob.idiosyncratic_weight.is_finite()
                || ob.idiosyncratic_weight < 0.0
                || ob.sector_weights.len() != k_sectors
                || ob.sector_weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            {
                return Err(CreditError::InvalidInput);
            }
            let w_sum = ob.idiosyncratic_weight + ob.sector_weights.iter().sum::<f64>();
            if (w_sum - 1.0).abs() > 1e-9 {
                return Err(CreditError::InvalidInput);
            }
            let el_a = ob.exposure * ob.default_probability;
            expected_loss += el_a;
            idio_el += ob.idiosyncratic_weight * el_a;
            unbanded_second += ob.exposure * el_a;
            for k in 0..k_sectors {
                sector_els[k] += ob.sector_weights[k] * el_a;
            }
            let (band, eps) = if el_a == 0.0 {
                (0usize, 0.0)
            } else {
                let nu_f = (ob.exposure / u).round().max(1.0);
                if nu_f > 1e6 {
                    return Err(CreditError::InvalidInput);
                }
                let nu = nu_f as usize;
                max_band = max_band.max(nu);
                (nu, el_a / (nu as f64 * u))
            };
            let banded_exposure = band as f64 * u;
            idio_banded_second += ob.idiosyncratic_weight * banded_exposure * el_a;
            for k in 0..k_sectors {
                sector_banded_second[k] += ob.sector_weights[k] * banded_exposure * el_a;
            }
            banded_obligors.push(BandedObligor {
                band,
                eps,
                idio_weight: ob.idiosyncratic_weight,
                sector_weights: ob.sector_weights.clone(),
            });
        }

        let idiosyncratic_variance = idio_banded_second;
        let mut sector_variances = vec![0.0; k_sectors];
        let mut sys_var_extra = 0.0;
        for k in 0..k_sectors {
            let extra = spec.sector_relative_variances[k] * sector_els[k] * sector_els[k];
            sector_variances[k] = sector_banded_second[k] + extra;
            sys_var_extra += extra;
        }
        let banded_variance = idiosyncratic_variance + sector_variances.iter().sum::<f64>();
        let analytical_variance = unbanded_second + sys_var_extra;
        let std_dev = banded_variance.sqrt();

        let mut marginal_std_dev_contributions = Vec::with_capacity(spec.obligors.len());
        for (ob, bo) in spec.obligors.iter().zip(&banded_obligors) {
            if std_dev == 0.0 {
                marginal_std_dev_contributions.push(0.0);
            } else {
                let el_a = ob.exposure * ob.default_probability;
                let mut cov_a = (bo.band as f64 * u) * el_a;
                for k in 0..k_sectors {
                    cov_a += el_a
                        * ob.sector_weights[k]
                        * spec.sector_relative_variances[k]
                        * sector_els[k];
                }
                marginal_std_dev_contributions.push(cov_a / std_dev);
            }
        }

        // Accumulate per-band intensities for Poisson (idiosyncratic + zero-variance sectors)
        // and strictly positive-variance Gamma sectors.
        let mut poisson_lambdas = vec![0.0; max_band + 1];
        let mut gamma_sector_mus: Vec<(usize, f64, Vec<f64>)> = Vec::new();
        for bo in &banded_obligors {
            if bo.band == 0 || bo.eps == 0.0 {
                continue;
            }
            let mut w_pois = bo.idio_weight;
            for k in 0..k_sectors {
                if spec.sector_relative_variances[k] == 0.0 {
                    w_pois += bo.sector_weights[k];
                }
            }
            poisson_lambdas[bo.band] += w_pois * bo.eps;
        }
        for k in 0..k_sectors {
            let vk = spec.sector_relative_variances[k];
            if vk > 0.0 {
                let mut mus = vec![0.0; max_band + 1];
                let mut any = false;
                for bo in &banded_obligors {
                    if bo.band > 0 && bo.sector_weights[k] > 0.0 && bo.eps > 0.0 {
                        mus[bo.band] += bo.sector_weights[k] * bo.eps;
                        any = true;
                    }
                }
                if any {
                    gamma_sector_mus.push((k, vk, mus));
                }
            }
        }

        // Choose grid upper index M adaptively until `1 - total_mass <= tail_tolerance`.
        let mean_units = expected_loss / u;
        let sd_units = std_dev / u;
        let mut max_idx = if expected_loss == 0.0 {
            0usize
        } else {
            ((mean_units + 24.0 * sd_units + 32.0 * max_band.max(1) as f64).ceil() as usize)
                .max(max_band * 4)
                .max(32)
        };

        let (probs, active_gamma_q) = loop {
            if max_idx > 262_144 {
                return Err(CreditError::Solver(
                    "CreditRisk+ grid exceeded maximum bucket cap".into(),
                ));
            }
            let mut dist = panjer_poisson_sector(&poisson_lambdas, max_idx);
            let mut hs = Vec::with_capacity(gamma_sector_mus.len());
            for &(k, vk, ref mus) in &gamma_sector_mus {
                let (gk, hk) = panjer_gamma_sector(mus, vk, max_idx);
                dist = convolve_truncated(&dist, &gk, max_idx);
                hs.push((k, hk));
            }
            let mass: f64 = dist.iter().sum();
            if 1.0 - mass <= spec.tail_tolerance || expected_loss == 0.0 {
                let q_series: Vec<(usize, Vec<f64>)> = hs
                    .into_iter()
                    .map(|(k, hk)| (k, convolve_truncated(&dist, &hk, max_idx)))
                    .collect();
                break (dist, q_series);
            }
            max_idx *= 2;
        };

        let len = probs.len();
        let loss_levels: Vec<f64> = (0..len).map(|n| n as f64 * u).collect();
        let mut cumulative_probabilities = Vec::with_capacity(len);
        let mut cum = 0.0;
        for &p in &probs {
            cum += p;
            cumulative_probabilities.push(cum.min(1.0));
        }
        let total_mass = probs.iter().sum();

        Ok(Self {
            loss_unit: u,
            loss_levels,
            probabilities: probs,
            cumulative_probabilities,
            total_mass,
            expected_loss,
            idiosyncratic_expected_loss: idio_el,
            sector_expected_losses: sector_els,
            banded_variance,
            analytical_variance,
            idiosyncratic_variance,
            sector_variances,
            std_dev,
            marginal_std_dev_contributions,
            banded_obligors,
            active_gamma_sectors: active_gamma_q,
        })
    }

    /// First moment `\sum_{n=0}^M (n u) p_n` of the computed discrete distribution.
    pub fn distribution_mean(&self) -> f64 {
        self.loss_levels
            .iter()
            .zip(&self.probabilities)
            .map(|(&x, &p)| x * p)
            .sum()
    }

    /// Central second moment `\sum_{n=0}^M (n u - mean)^2 p_n` of the computed discrete distribution.
    pub fn distribution_variance(&self) -> f64 {
        let m = self.distribution_mean();
        self.loss_levels
            .iter()
            .zip(&self.probabilities)
            .map(|(&x, &p)| {
                let d = x - m;
                d * d * p
            })
            .sum()
    }

    fn quantile_bucket(&self, confidence: f64) -> Result<usize, CreditError> {
        if !confidence.is_finite() || !(0.0..1.0).contains(&confidence) {
            return Err(CreditError::InvalidInput);
        }
        if confidence == 0.0 {
            return Ok(0);
        }
        let idx = self
            .cumulative_probabilities
            .partition_point(|&c| c < confidence)
            .min(self.loss_levels.len() - 1);
        Ok(idx)
    }

    /// Discrete Value-at-Risk `VaR_\alpha(L) = \min \{ n u : P(L <= n u) >= \alpha \}`.
    pub fn var(&self, confidence: f64) -> Result<f64, CreditError> {
        Ok(self.loss_levels[self.quantile_bucket(confidence)?])
    }

    /// Coherent discrete Expected Shortfall (CVaR) at confidence level `\alpha \in (0, 1)`.
    pub fn expected_shortfall(&self, confidence: f64) -> Result<f64, CreditError> {
        let idx = self.quantile_bucket(confidence)?;
        let atom_excess = (self.cumulative_probabilities[idx] - confidence).max(0.0);
        let mut tail_sum = atom_excess * self.loss_levels[idx];
        for n in (idx + 1)..self.loss_levels.len() {
            tail_sum += self.probabilities[n] * self.loss_levels[n];
        }
        // Account conservatively for any residual mass beyond M at the grid cap.
        let uncaptured = (1.0 - self.total_mass).max(0.0);
        tail_sum += uncaptured * self.loss_levels[self.loss_levels.len() - 1];
        Ok(tail_sum / (1.0 - confidence))
    }

    /// Exact conditional expected obligor losses `E[L_A | L = bucket * u]`, satisfying
    /// `\sum_A E[L_A | L = bucket * u] = bucket * u` whenever `P(L = bucket * u) > 0`.
    pub fn conditional_obligor_losses_at_bucket(
        &self,
        bucket: usize,
    ) -> Result<Vec<f64>, CreditError> {
        if bucket >= self.probabilities.len() {
            return Err(CreditError::InvalidInput);
        }
        let pn = self.probabilities[bucket];
        if bucket == 0 || pn == 0.0 {
            return Ok(vec![0.0; self.banded_obligors.len()]);
        }
        let mut active_sector_mask = vec![false; self.sector_expected_losses.len()];
        for &(k, _) in &self.active_gamma_sectors {
            active_sector_mask[k] = true;
        }
        let mut out = Vec::with_capacity(self.banded_obligors.len());
        for bo in &self.banded_obligors {
            if bo.band == 0 || bo.eps == 0.0 || bucket < bo.band {
                out.push(0.0);
                continue;
            }
            let shift = bucket - bo.band;
            let mut w_pois = bo.idio_weight;
            for (k, &is_gamma) in active_sector_mask.iter().enumerate() {
                if !is_gamma {
                    w_pois += bo.sector_weights[k];
                }
            }
            let mut numer = w_pois * bo.eps * self.probabilities[shift];
            for &(k, ref qk) in &self.active_gamma_sectors {
                let wk = bo.sector_weights[k];
                if wk > 0.0 {
                    numer += wk * bo.eps * qk[shift];
                }
            }
            out.push((bo.band as f64 * self.loss_unit) * numer / pn);
        }
        Ok(out)
    }

    /// Exact Euler Expected-Shortfall risk contributions `RC_A^{ES_\alpha}` satisfying
    /// `\sum_A RC_A^{ES_\alpha} = expected_shortfall(\alpha)` (up to `tail_tolerance`).
    pub fn marginal_es_contributions(&self, confidence: f64) -> Result<Vec<f64>, CreditError> {
        let idx = self.quantile_bucket(confidence)?;
        let n_ob = self.banded_obligors.len();
        let mut active_sector_mask = vec![false; self.sector_expected_losses.len()];
        for &(k, _) in &self.active_gamma_sectors {
            active_sector_mask[k] = true;
        }
        let atom_weight = if self.probabilities[idx] > 0.0 {
            (self.cumulative_probabilities[idx] - confidence).max(0.0) / self.probabilities[idx]
        } else {
            0.0
        };
        let len = self.probabilities.len();
        let mut contribs = vec![0.0; n_ob];
        for (a, bo) in self.banded_obligors.iter().enumerate() {
            if bo.band == 0 || bo.eps == 0.0 {
                continue;
            }
            let mut w_pois = bo.idio_weight;
            for (k, &is_gamma) in active_sector_mask.iter().enumerate() {
                if !is_gamma {
                    w_pois += bo.sector_weights[k];
                }
            }
            let start = idx.max(bo.band);
            let mut numer_sum = 0.0;
            for n in start..len {
                let mult = if n == idx { atom_weight } else { 1.0 };
                if mult == 0.0 {
                    continue;
                }
                let shift = n - bo.band;
                let mut joint = w_pois * bo.eps * self.probabilities[shift];
                for &(k, ref qk) in &self.active_gamma_sectors {
                    let wk = bo.sector_weights[k];
                    if wk > 0.0 {
                        joint += wk * bo.eps * qk[shift];
                    }
                }
                numer_sum += mult * joint;
            }
            contribs[a] = (bo.band as f64 * self.loss_unit) * numer_sum / (1.0 - confidence);
        }
        Ok(contribs)
    }
}
