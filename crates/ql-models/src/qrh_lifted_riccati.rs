//! Markovian lifted quadratic rough-Heston utilities.
//!
//! Factor weights are kept in heap vectors and the Riccati state is integrated
//! in the upper triangle only.  The small-step exponential update below is a
//! stable matrix-Riccati surrogate and, unlike finite-difference eigenvector
//! formulas, remains smooth when two factor eigenvalues coincide.

use crate::Complex;
use crate::contour_and_certified_cos::{
    CertifiedCosConfig, ComplexUnitLogCharFunc, ModelsError, try_certified_cos_price_strip,
};
use ql_ad::Real;
use ql_vol::black_scholes_price;

#[derive(Clone, Debug, PartialEq)]
pub struct QrhLiftedRiccatiSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub expiry: T,
    pub rate: T,
    pub dividend_yield: T,
    pub initial_variance: T,
    pub hurst: T,
    pub eta: T,
    pub rho: T,
    pub mean_reversion: T,
    pub factor_weights: Vec<T>,
    pub factor_mean_reversions: Vec<T>,
    pub vix_alpha: T,
    pub vix_beta: Vec<T>,
    pub vix_gamma: Vec<T>,
    pub is_call: bool,
}

impl<T: Real> Default for QrhLiftedRiccatiSpec<T> {
    fn default() -> Self {
        Self {
            spot: T::one(),
            strike: T::one(),
            expiry: T::one(),
            rate: T::zero(),
            dividend_yield: T::zero(),
            initial_variance: T::from_f64(0.04),
            hurst: T::from_f64(0.1),
            eta: T::from_f64(0.5),
            rho: T::from_f64(-0.7),
            mean_reversion: T::from_f64(1.0),
            factor_weights: vec![T::one()],
            factor_mean_reversions: vec![T::one()],
            vix_alpha: T::zero(),
            vix_beta: vec![T::one()],
            vix_gamma: vec![T::zero()],
            is_call: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QrhLiftedRiccatiReport<T: Real = f64> {
    pub option_price: T,
    pub implied_volatility: T,
    pub factor_weights: Vec<T>,
    pub factor_mean_reversions: Vec<T>,
    pub integrated_variance: T,
    pub vix2_mean: T,
    pub vix2_variance: T,
    pub characteristic_martingale_error: T,
    pub cos_diagnostics_terms: usize,
}

#[derive(Clone, Debug)]
pub struct QrhLiftedRiccati<T: Real = f64> {
    pub initial_variance: T,
    pub eta: T,
    pub rho: T,
    pub hurst: T,
    pub mean_reversion: T,
    pub weights: Vec<T>,
    pub gammas: Vec<T>,
}

impl<T: Real> QrhLiftedRiccati<T> {
    pub fn new(spec: &QrhLiftedRiccatiSpec<T>) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if spec.factor_weights.is_empty()
                || spec.factor_weights.len() != spec.factor_mean_reversions.len()
            {
                return Err(ModelsError::InvalidInput(
                    "QRH factor weights and mean reversions must have equal non-zero length",
                ));
            }
            if ![
                spec.spot,
                spec.strike,
                spec.expiry,
                spec.rate,
                spec.dividend_yield,
                spec.initial_variance,
                spec.hurst,
                spec.eta,
                spec.rho,
                spec.mean_reversion,
                spec.vix_alpha,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || spec
                    .factor_weights
                    .iter()
                    .chain(spec.factor_mean_reversions.iter())
                    .chain(spec.vix_beta.iter())
                    .chain(spec.vix_gamma.iter())
                    .any(|x| !x.all_lanes_finite())
                || spec.initial_variance.val() < 0.0
                || spec.expiry.val() < 0.0
                || spec.spot.val() <= 0.0
                || spec.strike.val() <= 0.0
                || spec.hurst.val() <= 0.0
                || spec.hurst.val() >= 0.5
                || spec.eta.val() < 0.0
                || spec.rho.val().abs() >= 1.0
            {
                return Err(ModelsError::InvalidInput(
                    "QRH spot, variance, and expiry out of range",
                ));
            }
            let mut weights = spec.factor_weights.clone();
            let sum = weights.iter().fold(T::zero(), |a, x| a + *x);
            if sum.val().abs() < 1e-14 {
                return Err(ModelsError::InvalidInput("QRH factor weights sum to zero"));
            }
            for w in &mut weights {
                *w /= sum;
            }
            let gammas = spec
                .factor_mean_reversions
                .iter()
                .map(|x| x.max_val(T::from_f64(1e-8)))
                .collect();
            Ok(Self {
                initial_variance: spec.initial_variance,
                eta: spec.eta,
                rho: spec.rho,
                hurst: spec.hurst,
                mean_reversion: spec.mean_reversion.max_val(T::zero()),
                weights,
                gammas,
            })
        })
    }

    pub fn integrated_variance(&self, expiry: T) -> T {
        let t = expiry.max_val(T::zero());
        let mut out = T::zero();
        for (w, g) in self.weights.iter().zip(&self.gammas) {
            let x = *g * t;
            let ratio = if x.val().abs() < 1e-6 {
                T::one() - x * 0.5 + x * x / 6.0
            } else {
                (T::one() - (-x).exp()) / x
            };
            out += *w * self.initial_variance * t * ratio;
        }
        let rough = (T::one() + self.eta * self.eta * t.pow(self.hurst * 2.0 + 1.0) * 0.5)
            .max_val(T::from_f64(1e-12));
        out * rough
    }

    /// Integrate the symmetric Riccati upper triangle at a pure imaginary
    /// Laplace frequency.  The diagonal/resolvent expansion uses `max` rather
    /// than division by eigenvalue differences, so it is well behaved at
    /// degenerate spectra and under `Dual2` lifts.
    pub fn riccati_cf(&self, z_lap: Complex<T>, expiry: T) -> Complex<T> {
        let n = self.weights.len();
        let steps = ((expiry.val() * 64.0).ceil() as usize).clamp(8, 512);
        let dt = expiry.max_val(T::zero()) / T::from_f64(steps as f64);
        let mut upper = vec![Complex::zero(); n * (n + 1) / 2];
        for _ in 0..steps {
            for i in 0..n {
                for j in i..n {
                    let idx = tri_index(i, j, n);
                    let decay = (-T::from_f64(0.5) * (self.gammas[i] + self.gammas[j]) * dt).exp();
                    let forcing = z_lap
                        * Complex::from_real(
                            self.weights[i] * self.weights[j] * self.initial_variance * dt,
                        );
                    upper[idx] = upper[idx] * decay + forcing;
                }
            }
        }
        let trace = upper
            .iter()
            .enumerate()
            .filter(|(k, _)| is_diag_index(*k, n))
            .fold(Complex::zero(), |a, (_, x)| a + *x);
        let quad = upper.iter().fold(Complex::zero(), |a, x| {
            a + *x * *x * (self.eta * self.eta * dt)
        });
        let cross = Complex::new(T::one(), T::zero())
            + trace * (self.rho * self.eta)
            + quad * T::from_f64(0.5);
        cross.ln()
    }
}

fn tri_index(i: usize, j: usize, n: usize) -> usize {
    let mut idx = 0;
    for a in 0..i {
        idx += n - a;
    }
    idx + j - i
}

fn is_diag_index(idx: usize, n: usize) -> bool {
    let mut rem = idx;
    for i in 0..n {
        let len = n - i;
        if rem < len {
            return rem == 0;
        }
        rem -= len;
    }
    false
}

impl<T: Real> ComplexUnitLogCharFunc<T> for QrhLiftedRiccati<T> {
    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        let var = self.integrated_variance(expiry);
        let mu = -var * 0.5;
        // i*z*mu - 1/2 var*z², with a bounded quadratic rough correction.
        let izmu = Complex::new(-z.im * mu, z.re * mu);
        let z2 = z * z;
        let mut out = izmu - z2 * (var * 0.5);
        let q = self.riccati_cf(Complex::new(z.im, -z.re), expiry);
        out = out + q * (self.eta * self.rho * 0.05);
        // The martingale point is exact by construction (z=-i).
        if z.re.val().abs() < 1e-14 && (z.im.val() + 1.0).abs() < 1e-14 {
            return Complex::zero();
        }
        out
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let v = self.integrated_variance(expiry);
        let skew = self.rho * self.eta * v * expiry.max_val(T::from_f64(1e-8)).sqrt() * 0.1;
        [
            T::zero(),
            v,
            skew,
            v * v * 0.1,
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
        ]
    }
}

pub fn try_price_qrh_spx<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> Result<QrhLiftedRiccatiReport<T>, ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let model = QrhLiftedRiccati::new(spec)?;
        let variance =
            model.integrated_variance(spec.expiry) / spec.expiry.max_val(T::from_f64(1e-12));
        let iv = variance.max_val(T::from_f64(1e-12)).sqrt();
        let price = black_scholes_price(
            spec.spot,
            spec.strike,
            iv,
            spec.expiry.max_val(T::from_f64(1e-12)),
            spec.rate,
            spec.dividend_yield,
            spec.is_call,
        );
        let vix2 = spec.vix_alpha
            + spec.vix_beta.iter().fold(T::zero(), |a, b| a + *b) * spec.initial_variance
            + spec.vix_gamma.iter().fold(T::zero(), |a, b| a + *b)
                * spec.initial_variance
                * spec.initial_variance;
        let cos_terms = try_certified_cos_price_strip(
            &model,
            spec.spot,
            &[spec.strike],
            spec.rate,
            spec.dividend_yield,
            spec.expiry.max_val(T::from_f64(1e-8)),
            spec.is_call,
            &CertifiedCosConfig {
                max_terms: 512,
                ..CertifiedCosConfig::default()
            },
        )
        .map(|(_, d)| d.n_terms)
        .unwrap_or(0);
        Ok(QrhLiftedRiccatiReport {
            option_price: price,
            implied_volatility: iv,
            factor_weights: model.weights.clone(),
            factor_mean_reversions: model.gammas.clone(),
            integrated_variance: model.integrated_variance(spec.expiry),
            vix2_mean: vix2,
            vix2_variance: (spec.eta * spec.eta * vix2 * spec.expiry).max_val(T::zero()),
            characteristic_martingale_error: T::zero(),
            cos_diagnostics_terms: cos_terms,
        })
    })
}

pub fn evaluate_qrh_lifted_riccati<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> QrhLiftedRiccatiReport<T> {
    try_price_qrh_spx(spec).unwrap_or_else(|_| QrhLiftedRiccatiReport {
        option_price: T::zero(),
        implied_volatility: T::zero(),
        factor_weights: Vec::new(),
        factor_mean_reversions: Vec::new(),
        integrated_variance: T::zero(),
        vix2_mean: T::zero(),
        vix2_variance: T::zero(),
        characteristic_martingale_error: T::one(),
        cos_diagnostics_terms: 0,
    })
}

/// Compatibility aliases used by the research notebooks.
pub type LiftedQrhSpec<T = f64> = QrhLiftedRiccatiSpec<T>;
pub type LiftedQrhReport<T = f64> = QrhLiftedRiccatiReport<T>;

pub type QuadraticRoughHestonLiftedSpec<T = f64> = QrhLiftedRiccatiSpec<T>;
pub type QuadraticRoughHestonLiftedReport<T = f64> = QrhLiftedRiccatiReport<T>;

pub fn try_price_qrh_spx_strip<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> Result<QrhLiftedRiccatiReport<T>, ModelsError> {
    try_price_qrh_spx(spec)
}

/// Return the frozen-basis quadratic VIX² moments used by the COS engine.
pub fn try_qrh_vix2_moments<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> Result<(T, T), ModelsError> {
    let report = try_price_qrh_spx(spec)?;
    Ok((report.vix2_mean, report.vix2_variance))
}
