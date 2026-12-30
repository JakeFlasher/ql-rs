//! Kalemanova, Schmid and Werner (2007), equations 36–49.

use super::basket_and_copula::{BaseLeg, implied_base_correlation};
use crate::TrancheError as E;
use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;

const LGD: f64 = 0.6;

/// Configuration for the Kalemanova–Schmid–Werner (2007) Normal Inverse Gaussian (NIG)
/// factor copula. Both components have zero mean and unit variance.
///
/// Kalemanova, A., Schmid, B. & Werner, R. (2007), *The Normal Inverse
/// Gaussian Distribution for Synthetic CDO Pricing*, *Journal of Derivatives* 14(3), 80–94.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoConfig<T> {
    /// NIG tail heaviness parameter $\alpha > |\beta|$.
    pub nig_tail_heaviness_alpha: T,
    /// NIG asymmetry parameter $\beta$. Negative values give crash skew.
    pub nig_skewness_beta: T,
    /// Single-factor asset correlation $\rho \in [0, 1]$.
    pub factor_correlation_rho: T,
    /// Portfolio 5-year cumulative default probability $p_d \in [0, 1]$.
    pub portfolio_default_probability: T,
    /// Tranche detachment point $D \in (0, 1]$.
    pub tranche_detachment_point: T,
}

/// Output report for the Kalemanova–Schmid–Werner (2007) NIG factor copula CDO engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoReport<T> {
    /// Implied NIG systemic factor excess kurtosis $\kappa_{\text{NIG}}$.
    pub systemic_factor_excess_kurtosis: T,
    /// Ratio of senior losses above D under NIG and Gaussian dependence.
    /// NaN if the denominator is zero or a positive numerator underflows.
    pub nig_tail_loss_amplification: T,
    /// Expected normalized tranche loss on $[0, D]$.
    pub equity_tranche_expected_loss: T,
    /// Absolute Gaussian base correlation matching the NIG loss.
    /// NaN when the loss fails to identify a unique correlation.
    pub base_correlation_skew_wedge: T,
}

// b = gamma²/alpha, skew = beta/alpha. Scaling all four NIG parameters
// multiplies b by the scale and leaves skew unchanged.
#[derive(Clone, Copy)]
struct Nig<T> {
    b: T,
    skew: T,
}

fn integrate<T: Real>(lo: T, hi: T, mut f: impl FnMut(T) -> T) -> T {
    let half = (hi - lo) * 0.5;
    let rule = gauss_legendre(16);
    let mut acc = T::zero();
    for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
        acc += f(lo + half * (1. + node)) * w;
    }
    half * acc
}

impl<T: Real> Nig<T> {
    fn shape(self) -> T {
        (T::one() - self.skew) * (T::one() + self.skew)
    }
    fn scale(self, f: T) -> Self {
        Self {
            b: self.b * f,
            ..self
        }
    }
    // x = mu + delta sinh(t), z = 2b sinh((t - atanh(skew))/2).
    // The exponential in the density becomes exp(-z²/2). Return x,
    // cosh of the half angle and the scaled cosh(t) without subtraction.
    fn coordinates(self, z: T) -> (T, T, T) {
        let u = z * 0.5 / self.b;
        let r = (T::one() + u * u).sqrt();
        let d = self.skew * u;
        let w = self.shape() * u * u;
        let t = if d.val() < 0. {
            (T::one() + w) / (r - d)
        } else {
            r + d
        };
        (z * t, r, t * t + w)
    }
    fn radial(self, x: T) -> T {
        let u = x / self.b;
        let d = T::one() + self.skew * u;
        let w = self.shape();
        let r = (d * d + w * u * u).sqrt();
        if d.val() >= 0. {
            x / ((r + d) * 0.5).sqrt()
        } else {
            self.b * ((r - d) * 2. / w).sqrt() * x.val().signum()
        }
    }
    // The Jacobian leaves sqrt(2h/pi) exp(h) K_1(h) times a normal
    // kernel. Use its large-h expansion before either exponential overflows.
    fn density(self, z: T) -> T {
        let (_, r, den) = self.coordinates(z);
        let inv = self.shape() / self.b / self.b / den;
        let psi = if inv.val() > 1. / 32. {
            let h = T::one() / inv;
            ql_math::modified_bessel_k(1., h) * h.exp() * (h * std::f64::consts::FRAC_2_PI).sqrt()
        } else {
            let mut s = T::one();
            for j in (1..=16).rev() {
                let k = 2. * (j as f64) - 1.;
                s = T::one() + inv * s * ((4. - k * k) / (8. * (j as f64)));
            }
            s
        };
        z.norm_pdf() * psi / (r * den.sqrt())
    }
    // Add geometric panels around the central peak for small b.
    fn grid(self, limit: i32) -> Vec<f64> {
        let mut cuts = (-limit..=limit).map(|i| 2. * i as f64).collect::<Vec<_>>();
        for i in 6..limit {
            let x = 2. * i as f64 + 1.;
            cuts.extend([-x, x]);
        }
        let mut k = self.b.val();
        while k < 2. && k > 0. {
            cuts.extend([-k, k]);
            k *= 2.;
        }
        cuts.sort_unstable_by(f64::total_cmp);
        cuts
    }
    fn quantile(self, p: T, upper: T, limit: i32) -> Result<T, E> {
        if p.val() > upper.val() {
            return Ok(-Self {
                skew: -self.skew,
                ..self
            }
            .quantile(upper, p, limit)?);
        }
        let dist = Nig {
            b: self.b.val(),
            skew: self.skew.val(),
        };
        let grid = self.grid(limit);
        let mut mass = 0.;
        let mut q = f64::NAN;
        for pair in grid.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let delta = |x| integrate(lo, x, |z| dist.density(z));
            let inc = delta(hi);
            let remaining = p.val() - mass;
            if inc >= remaining {
                q = ql_math::brent_solve(|x| delta(x) - remaining, lo, hi, (hi - lo) * 2e-15, 100)
                    .map_err(|_| E::Numerical)?;
                break;
            }
            mass += inc;
        }
        if !q.is_finite() {
            return Err(E::Numerical);
        }
        if ![p, self.b, self.skew]
            .iter()
            .any(T::has_nonzero_derivative_lanes)
        {
            return Ok(T::from_f64(q));
        }
        // Only the panel containing the quantile has a moving endpoint.
        let last = grid.partition_point(|&x| x < q).saturating_sub(1);
        let mut prefix = T::zero();
        for pair in grid.windows(2).take(last) {
            prefix += integrate(T::from_f64(pair[0]), T::from_f64(pair[1]), |z| {
                self.density(z)
            });
        }
        let lo = T::from_f64(grid[last]);
        ql_ad::try_ift_lift_1d_iterated(q, dist.density(q), |x| {
            prefix + integrate(lo, x, |z| self.density(z)) - p
        })
        .map_err(|_| E::Numerical)
    }
}

// Project the issuer density on Legendre polynomials once per panel.
// The antiderivative uses (2j+1) P_j = P'_{j+1} - P'_{j-1}.
const ORDER: usize = 24;
fn moments<T: Real>(lo: T, hi: T, z: Nig<T>) -> [T; ORDER] {
    let half = (hi - lo) * 0.5;
    let rule = gauss_legendre(ORDER);
    let mut m = [T::zero(); ORDER];
    for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
        let y = half * z.density(lo + half * (1. + x)) * w;
        let (mut pl, mut p) = (0., 1.);
        for (j, mj) in m.iter_mut().enumerate() {
            *mj += y * p;
            let k = j as f64;
            (pl, p) = (p, ((2. * k + 1.) * x * p - k * pl) / (k + 1.));
        }
    }
    m
}
fn partial<T: Real>(lo: T, hi: T, x: T, m: &[T; ORDER]) -> T {
    let y = (x - lo) * 2. / (hi - lo) - 1.;
    let (mut pl, mut p) = (T::one(), y);
    let mut acc = m[0] * (T::one() + y);
    for (j, &mj) in m.iter().enumerate().skip(1) {
        let k = j as f64;
        let next = (y * p * (2. * k + 1.) - pl * k) / (k + 1.);
        acc += mj * (next - pl);
        (pl, p) = (p, next);
    }
    acc * 0.5
}

fn layer<T: Real>(m: Nig<T>, rho: T, p: T, d: T) -> Result<(T, T, Option<T>), E> {
    let k = d / LGD;
    let s = rho.sqrt();
    let v = (T::one() - rho).sqrt();
    let total = m.scale(T::one() / s);
    let z = m.scale(v / s);
    let upper = (T::from_f64(LGD) - d) / LGD;
    let small = [p.val(), k.val(), 1. - p.val(), upper.val()]
        .into_iter()
        .fold(1., f64::min);
    let limit = ((96. - 2. * small.ln()).sqrt() * 0.5).ceil().max(6.) as i32;
    let c = total.coordinates(total.quantile(p, T::one() - p, limit)?).0;
    let q = z.quantile(k, upper, limit)?;
    let cut = m.radial((c - v * z.coordinates(q).0) / s);
    // If the equity wing is almost exhausted, integrate its unpaid
    // fraction directly. Its complement may round to one.
    let short = cut.val() > 1. && k.val() < p.val();
    // Retain at least 48 log units beyond the relevant crossing in
    // exp(-z²/2), up to binary64 underflow near |z| = 40.
    let reach = if short { cut.val() } else { cut.val().min(0.) };
    let limit = limit.max(((reach * reach + 96.).sqrt() * 0.5).ceil().min(20.) as i32);
    let bound = 2. * limit as f64;
    // The same shock threshold is c = s M + v Z. Integrate in M,
    // splitting at both distributions' panel boundaries and the kink.
    let mut split = vec![cut];
    let mut issuer = vec![q];
    for b in z.grid(limit) {
        let t = T::from_f64(b);
        let x = m.radial((c - v * z.coordinates(t).0) / s);
        if x.val().abs() < bound {
            split.push(x);
        }
        if b != q.val() {
            issuer.push(t);
        }
    }
    split.extend(m.grid(limit).into_iter().map(T::from_f64));
    split.retain(|x| x.val().abs() <= bound);
    split.sort_by(|x, y| x.val().total_cmp(&y.val()));
    split.dedup_by(|x, y| x.val() == y.val());
    issuer.sort_by(|x, y| x.val().total_cmp(&y.val()));
    // Reset the integral at q. It now gives F_Z(x) below q and the
    // positive difference F_Z(x) - k above q, even in a remote wing.
    let mut cdf = vec![T::zero()];
    let mut panels = Vec::with_capacity(issuer.len() - 1);
    for pair in issuer.windows(2) {
        let panel = moments(pair[0], pair[1], z);
        panels.push(panel);
        cdf.push(if pair[1].val() == q.val() {
            T::zero()
        } else {
            *cdf.last().unwrap() + panel[0]
        });
    }
    if short {
        let i = issuer.partition_point(|v| v.val() < q.val());
        for j in (0..i).rev() {
            cdf[j] = cdf[j + 1] + panels[j][0];
        }
    }
    let mut eq = T::zero();
    let mut sen = T::zero();
    for pair in split.windows(2) {
        let capped = pair[1].val() <= cut.val();
        let cond = integrate(pair[0], pair[1], |w| {
            let x = z.radial((c - s * m.coordinates(w).0) / v);
            if capped && x.val() <= q.val() || !capped && x.val() >= q.val() {
                return if capped || short {
                    T::zero()
                } else {
                    m.density(w)
                };
            }
            let j = issuer.partition_point(|i| i.val() < x.val());
            if j == 0 {
                return if !capped && short {
                    m.density(w)
                } else {
                    T::zero()
                };
            }
            let prob = if !capped && short {
                cdf[j] + integrate(x, issuer[j], |y| z.density(y))
            } else if j == cdf.len() {
                cdf[j - 1]
            } else {
                let left = issuer[j - 1];
                let right = issuer[j];
                // Direct integration resolves the tails and short spans
                // where normalizing the local coordinate loses precision.
                cdf[j - 1]
                    + if (right - left).val() < 1e-4 || left.val().abs() > 5. {
                        integrate(left, x, |y| z.density(y))
                    } else {
                        partial(left, right, x, &panels[j - 1])
                    }
            };
            m.density(w) * if capped { prob } else { prob / k }
        });
        if capped {
            sen += cond;
            if !short {
                eq += integrate(pair[0], pair[1], |w| m.density(w));
            }
        } else {
            eq += cond;
        }
    }
    if !eq.all_lanes_finite() || !sen.all_lanes_finite() {
        return Err(E::Numerical);
    }
    Ok(if short {
        (T::one() - eq, sen, Some(eq))
    } else {
        (eq, sen, None)
    })
}

/// Homogeneous NIG factor model with 60% LGD. The scaled issuer and
/// portfolio laws preserve the supplied PD. Invalid inputs return NaNs.
pub fn evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche<T: Real>(
    cfg: &KalemanovaSchmidWernerNigCdoConfig<T>,
) -> KalemanovaSchmidWernerNigCdoReport<T> {
    let a = cfg.nig_tail_heaviness_alpha;
    let beta = cfg.nig_skewness_beta;
    let rho = cfg.factor_correlation_rho;
    let p = cfg.portfolio_default_probability;
    let d = cfg.tranche_detachment_point;
    let nan = T::from_f64(f64::NAN);
    let solve = || {
        if ![a, beta, rho, p, d].iter().all(T::all_lanes_finite)
            || a.val() <= beta.val().abs()
            || d.val() <= 0.
            || d.val() > 1.
            || !(0. ..=1.).contains(&p.val())
            || !(0. ..=1.).contains(&rho.val())
        {
            return Err(E::Domain);
        }
        let g = T::from_f64(LGD);
        let skew = beta / a;
        let b = if beta.val() >= 0. {
            (a - beta) * (T::one() + skew)
        } else {
            (a + beta) * (T::one() - skew)
        };
        let m = Nig { b, skew };
        let kurt = (T::one() + skew * skew * 4.) * 3. / b / b;
        let gaussian =
            crate::try_gaussian_lhp_expected_tranche_loss(p, T::from_f64(0.4), rho, d, T::one())?;
        let (eq, sen, unpaid) = if d.val() >= g.val()
            || p.val() == 0.
            || p.val() == 1.
            || rho.val() == 0.
            || rho.val() == 1.
        {
            (
                crate::try_gaussian_lhp_expected_tranche_loss_fraction(
                    p,
                    T::from_f64(0.4),
                    rho,
                    T::zero(),
                    d,
                )?,
                gaussian,
                None,
            )
        } else {
            let (eq, sen, unpaid) = layer(m, rho, p, d)?;
            (eq, g * sen, unpaid)
        };
        let amp = if gaussian.val() == 0. || (sen.val() == 0. && rho.val() > 0.) {
            nan
        } else {
            sen / gaussian
        };
        // Fit the smaller raw loss. Rounding in the larger component
        // can overwhelm the entire correlation signal of a thin layer.
        let implied = TapeScope::rollback_on_err(|| {
            if let Some(unpaid) = unpaid {
                let base = crate::lhp_layer::equity_shortfall_fraction(p, g, rho, d)?;
                implied_base_correlation(p, g, rho, d, BaseLeg::RemainingEquity, unpaid, base)
            } else if eq.val() * d.val() < sen.val() {
                let base = crate::try_gaussian_lhp_expected_tranche_loss(
                    p,
                    T::one() - g,
                    rho,
                    T::zero(),
                    d,
                )?;
                implied_base_correlation(p, g, rho, d, BaseLeg::Equity, eq * d, base)
            } else {
                implied_base_correlation(p, g, rho, d, BaseLeg::Senior, sen, gaussian)
            }
        })
        .unwrap_or(nan);
        Ok(KalemanovaSchmidWernerNigCdoReport {
            systemic_factor_excess_kurtosis: kurt,
            nig_tail_loss_amplification: amp,
            equity_tranche_expected_loss: eq,
            base_correlation_skew_wedge: implied,
        })
    };
    TapeScope::rollback_on_err(solve).unwrap_or(KalemanovaSchmidWernerNigCdoReport {
        systemic_factor_excess_kurtosis: nan,
        nig_tail_loss_amplification: nan,
        equity_tranche_expected_loss: nan,
        base_correlation_skew_wedge: nan,
    })
}
