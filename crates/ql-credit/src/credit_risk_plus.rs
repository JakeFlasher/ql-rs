//! CreditRisk+ multi-sector Poisson/Gamma Panjer loss-distribution engine.
//!
//! Implements the actuarial CreditRisk+ model (Credit Suisse, 1997; Haaf, Reiss
//! & Schoenmakers, 2003; Caspers, QuantLib `CreditRiskPlus`):
//! - Exposure banding into integer multiples `\nu_A >= 1` of `loss_unit` with
//!   mean-preserving adjusted intensity `\varepsilon_A = E_A p_A / (\nu_A u)`;
//! - A joint nonnegative Panjer recursion for Poisson (idiosyncratic) and
//!   Gamma-frailty (compound Negative Binomial) sectors;
//! - Exact sector/total expected loss and variance, discrete VaR and coherent
//!   Expected Shortfall (ES), and exact conditional-PGF Euler risk contributions
//!   `E[L_A | L = n u]` satisfying `\sum_A E[L_A | L = n u] = n u` identically.

use crate::CreditError;
use ql_ad::ScaledJetCoeff as Coeff;
use ql_math::scaled_math::{scaled_exp, scaled_ln_1p, scaled_sqrt};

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
        let mut sector_weights = Vec::new();
        sector_weights
            .try_reserve_exact(num_sectors)
            .map_err(|_| CreditError::InvalidInput)?;
        sector_weights.resize(num_sectors, 0.0);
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
    eps: Coeff,
    poisson_weight: f64,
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
    portfolio: ProbabilitySeries,
    active_gamma_sectors: Vec<(usize, ProbabilitySeries)>,
}

#[derive(Clone, Debug, PartialEq)]
struct ProbabilitySeries {
    // Condition before rounding. Both masses in a finite ratio can
    // underflow even for a portfolio of a few thousand unit exposures.
    mass: Vec<Coeff>,
    exceedance: Vec<f64>,
}

// With total PGF G, sector intensity polynomial A and relative variance v,
// Q = G / (1 + v (A(1) - A)) is the PGF with that sector's Gamma shape
// increased by one. The Poisson case v = 0 gives Q = G.
struct PanjerSector {
    bands: Vec<(usize, Coeff)>,
    variance: f64,
    denominator: Coeff,
    q: Vec<Coeff>,
}

impl PanjerSector {
    fn new(rates: &[Coeff], variance: f64, log_p0: &mut Coeff) -> Self {
        let bands: Vec<_> = rates
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, r)| !r.is_zero())
            .collect();
        let mu = bands.iter().fold(Coeff::ZERO, |s, &(_, r)| s + r);
        *log_p0 = *log_p0
            - if variance == 0.0 {
                mu
            } else {
                scaled_ln_1p(mu * variance) / variance
            };
        Self {
            bands,
            variance,
            denominator: Coeff::from_f64(1.0) + mu * variance,
            q: Vec::new(),
        }
    }

    fn into_probabilities(self) -> ProbabilitySeries {
        let mut tail = Coeff::from_f64(1.0);
        let mut exceedance = Vec::with_capacity(self.q.len());
        for &p in &self.q {
            tail = tail - p;
            exceedance.push(tail.to_f64().max(0.0));
        }
        ProbabilitySeries {
            mass: self.q,
            exceedance,
        }
    }
}

// G' = sum_k A'_k Q_k. The two coefficient recurrences have only
// nonnegative terms and touch each occupied band once per grid point.
fn panjer_distribution(
    sectors: &mut [PanjerSector],
    mut log_p0: Coeff,
    mut max_idx: usize,
    tolerance: f64,
) -> Result<Vec<f64>, CreditError> {
    // Stay in the double-double range of scaled_exp even for large pools.
    let mut halvings = 0;
    while log_p0.to_f64() < -10_000.0 {
        log_p0 = log_p0.scale_exp2(-1);
        halvings += 1;
    }
    let mut p0 = scaled_exp(log_p0);
    for _ in 0..halvings {
        p0 = p0 * p0;
    }
    let mut cumulative = Coeff::ZERO;
    let mut cdf = Vec::new();
    loop {
        if max_idx > 262_144 {
            return Err(CreditError::Solver(
                "CreditRisk+ grid exceeded maximum bucket cap".into(),
            ));
        }
        for n in cdf.len()..=max_idx {
            let mut derivative = Coeff::ZERO;
            for sector in &mut *sectors {
                let mut rate_sum = Coeff::ZERO;
                for &(j, rate) in &sector.bands {
                    if j > n {
                        break;
                    }
                    let term = sector.q[n - j] * rate;
                    derivative = derivative + term * j as f64;
                    rate_sum = rate_sum + term;
                }
                sector.q.push(rate_sum * sector.variance);
            }
            let p = if n == 0 { p0 } else { derivative / n as f64 };
            for sector in &mut *sectors {
                sector.q[n] = if sector.variance == 0.0 {
                    p
                } else {
                    (p + sector.q[n]) / sector.denominator
                };
            }
            cumulative = cumulative + p;
            cdf.push(cumulative.to_f64().min(1.0));
        }
        if (Coeff::from_f64(1.0) - cumulative).to_f64() <= tolerance {
            return Ok(cdf);
        }
        max_idx *= 2;
    }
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
        // Form rates and moments in loss units. A change of currency can
        // round a variance to zero even with a representable deviation.
        let mut expected_loss = Coeff::ZERO;
        let mut idio_el = Coeff::ZERO;
        let mut sector_els = vec![Coeff::ZERO; k_sectors];
        let mut idio_banded_second = Coeff::ZERO;
        let mut sector_banded_second = vec![Coeff::ZERO; k_sectors];
        let mut unbanded_second = Coeff::ZERO;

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
            let exposure = Coeff::from_f64(ob.exposure) / u;
            let el_a = exposure * ob.default_probability;
            expected_loss = expected_loss + el_a;
            idio_el = idio_el + el_a * ob.idiosyncratic_weight;
            unbanded_second = unbanded_second + exposure * el_a;
            let (band, eps) = if el_a.is_zero() {
                (0usize, Coeff::ZERO)
            } else {
                let nu = (ob.exposure / u).round().max(1.);
                if nu > 1e6 {
                    return Err(CreditError::InvalidInput);
                }
                max_band = max_band.max(nu as usize);
                (nu as usize, el_a / nu)
            };
            let second = el_a * band as f64;
            idio_banded_second = idio_banded_second + second * ob.idiosyncratic_weight;
            for k in 0..k_sectors {
                sector_els[k] = sector_els[k] + el_a * ob.sector_weights[k];
                sector_banded_second[k] = sector_banded_second[k] + second * ob.sector_weights[k];
            }
            let mut poisson_weight = ob.idiosyncratic_weight;
            for (w, &v) in ob
                .sector_weights
                .iter()
                .zip(&spec.sector_relative_variances)
            {
                if v == 0.0 {
                    poisson_weight += w;
                }
            }
            banded_obligors.push(BandedObligor {
                band,
                eps,
                poisson_weight,
                sector_weights: ob.sector_weights.clone(),
            });
        }

        let money = |x: Coeff| (x * u).to_f64();
        let variance = |x: Coeff| (x * u * u).to_f64();
        let mut total = idio_banded_second;
        let mut sector_variances = Vec::with_capacity(k_sectors);
        for k in 0..k_sectors {
            let extra = sector_els[k] * sector_els[k] * spec.sector_relative_variances[k];
            let sector = sector_banded_second[k] + extra;
            sector_variances.push(variance(sector));
            total = total + sector;
            unbanded_second = unbanded_second + extra;
        }
        let banded_variance = variance(total);
        let analytical_variance = variance(unbanded_second);
        if !banded_variance.is_finite() || !analytical_variance.is_finite() {
            return Err(CreditError::InvalidInput);
        }
        let sd_units = scaled_sqrt(total);
        let marginal_std_dev_contributions = banded_obligors
            .iter()
            .map(|ob| {
                if sd_units.is_zero() {
                    return 0.;
                }
                let el = ob.eps * ob.band as f64;
                let mut cov = el * ob.band as f64;
                for k in 0..k_sectors {
                    cov = cov
                        + el * ob.sector_weights[k]
                            * spec.sector_relative_variances[k]
                            * sector_els[k];
                }
                money(cov / sd_units)
            })
            .collect();

        let max_idx = if expected_loss.is_zero() {
            0usize
        } else {
            ((expected_loss.to_f64() + 24. * sd_units.to_f64() + 32. * max_band.max(1) as f64)
                .ceil() as usize)
                .max(max_band * 4)
                .max(32)
        };
        // A zero-variance Gamma sector is another Poisson component.
        let mut rates = vec![Coeff::ZERO; max_band + 1];
        for ob in &banded_obligors {
            rates[ob.band] = rates[ob.band] + ob.eps * ob.poisson_weight;
        }
        let mut log_p0 = Coeff::ZERO;
        let mut sectors = vec![PanjerSector::new(&rates, 0.0, &mut log_p0)];
        let mut gamma_indices = Vec::new();
        for (k, &v) in spec.sector_relative_variances.iter().enumerate() {
            if v > 0.0 && !sector_els[k].is_zero() {
                rates.fill(Coeff::ZERO);
                for ob in &banded_obligors {
                    rates[ob.band] = rates[ob.band] + ob.eps * ob.sector_weights[k];
                }
                sectors.push(PanjerSector::new(&rates, v, &mut log_p0));
                gamma_indices.push(k);
            }
        }
        let cumulative_probabilities =
            panjer_distribution(&mut sectors, log_p0, max_idx, spec.tail_tolerance)?;
        let total_mass = cumulative_probabilities[cumulative_probabilities.len() - 1];
        let mut series = sectors.into_iter().map(PanjerSector::into_probabilities);
        let portfolio = series.next().expect("Poisson sector is always present");
        let active_gamma_sectors = gamma_indices.into_iter().zip(series).collect();
        let loss_levels: Vec<f64> = (0..portfolio.mass.len()).map(|n| n as f64 * u).collect();
        if !loss_levels[loss_levels.len() - 1].is_finite() {
            return Err(CreditError::InvalidInput);
        }

        Ok(Self {
            loss_unit: u,
            loss_levels,
            probabilities: portfolio.mass.iter().map(|p| p.to_f64()).collect(),
            portfolio,
            cumulative_probabilities,
            total_mass,
            expected_loss: money(expected_loss),
            idiosyncratic_expected_loss: money(idio_el),
            sector_expected_losses: sector_els.into_iter().map(money).collect(),
            banded_variance,
            analytical_variance,
            idiosyncratic_variance: variance(idio_banded_second),
            sector_variances,
            std_dev: money(sd_units),
            marginal_std_dev_contributions,
            banded_obligors,
            active_gamma_sectors,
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
                d * (d * p)
            })
            .sum()
    }

    fn quantile_bucket(&self, confidence: f64) -> Result<usize, CreditError> {
        if !confidence.is_finite() || !(0.0..1.0).contains(&confidence) {
            return Err(CreditError::InvalidInput);
        }
        let idx = if confidence < 0.5 {
            self.cumulative_probabilities
                .partition_point(|&c| c < confidence)
        } else {
            self.portfolio
                .exceedance
                .partition_point(|&p| p > 1.0 - confidence)
        };
        if idx == self.loss_levels.len() {
            return Err(CreditError::Solver(
                "CreditRisk+ quantile exceeds captured distribution".into(),
            ));
        }
        Ok(idx)
    }

    /// Discrete Value-at-Risk `VaR_\alpha(L) = \min \{ n u : P(L <= n u) >= \alpha \}`.
    /// Returns a solver error if the requested quantile lies beyond the computed grid.
    pub fn var(&self, confidence: f64) -> Result<f64, CreditError> {
        Ok(self.loss_levels[self.quantile_bucket(confidence)?])
    }

    /// Coherent discrete Expected Shortfall at confidence level `alpha in [0, 1)`.
    /// Only the VaR bucket needs to be on the grid, even for heavy Gamma tails.
    pub fn expected_shortfall(&self, confidence: f64) -> Result<f64, CreditError> {
        Ok(self
            .marginal_es_contributions(confidence)?
            .into_iter()
            .sum())
    }

    /// Exact conditional expected obligor losses `E[L_A | L = bucket * u]`, satisfying
    /// `\sum_A E[L_A | L = bucket * u] = bucket * u` whenever `P(L = bucket * u) > 0`.
    pub fn conditional_obligor_losses_at_bucket(
        &self,
        bucket: usize,
    ) -> Result<Vec<f64>, CreditError> {
        let &p = self
            .portfolio
            .mass
            .get(bucket)
            .ok_or(CreditError::InvalidInput)?;
        if bucket == 0 || p.is_zero() {
            return Ok(vec![0.0; self.banded_obligors.len()]);
        }
        Ok(self.allocate(bucket, p, None))
    }

    /// Exact Euler Expected-Shortfall contributions, including the fractional VaR atom.
    pub fn marginal_es_contributions(&self, confidence: f64) -> Result<Vec<f64>, CreditError> {
        let idx = self.quantile_bucket(confidence)?;
        let tail = 1.0 - confidence;
        let atom = if self.probabilities[idx] > 0.0 {
            ((tail - self.portfolio.exceedance[idx]) / self.probabilities[idx]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Ok(self.allocate(idx, Coeff::from_f64(tail), Some(atom)))
    }

    // Kurth & Tasche (2002), equations 13, 16 and 18. Each obligor shifts
    // its weighted PGFs by one exposure band. Tail probabilities follow from
    // finite CDFs up to the quantile, so no mass is parked at the grid cap.
    fn allocate(&self, bucket: usize, divisor: Coeff, tail_atom: Option<f64>) -> Vec<f64> {
        self.banded_obligors
            .iter()
            .map(|ob| {
                let el = ob.eps * (ob.band as f64 * self.loss_unit);
                let Some(shift) = bucket.checked_sub(ob.band) else {
                    return if tail_atom.is_some() {
                        (el / divisor).to_f64()
                    } else {
                        0.0
                    };
                };
                let probability = |series: &ProbabilitySeries| match tail_atom {
                    Some(atom) => {
                        Coeff::from_f64(series.exceedance[shift]) + series.mass[shift] * atom
                    }
                    None => series.mass[shift],
                };
                let mut p = probability(&self.portfolio) * ob.poisson_weight;
                for (k, sector) in &self.active_gamma_sectors {
                    p = p + probability(sector) * ob.sector_weights[*k];
                }
                (el * p / divisor).to_f64()
            })
            .collect()
    }
}
