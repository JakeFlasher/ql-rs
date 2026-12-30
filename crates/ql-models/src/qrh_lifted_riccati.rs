//! Markovian lifted quadratic rough-Heston utilities.
//!
//! The SPX quote uses a Black proxy with the lifted average variance.
//! The separate quadratic transform supplies moment and COS diagnostics.
//! Its finite-step decay factors come from `factor_mean_reversions`.

use crate::{
    CertifiedCosConfig, Complex, ComplexUnitLogCharFunc, ModelsError, try_certified_cos_price_strip,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::ou_moments::decay_ratio;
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
    /// At expiry this is the instantaneous volatility limit.
    pub implied_volatility: T,
    pub factor_weights: Vec<T>,
    pub factor_mean_reversions: Vec<T>,
    pub integrated_variance: T,
    pub vix2_mean: T,
    pub vix2_variance: T,
    pub characteristic_martingale_error: T,
    /// Zero if the diagnostic is unavailable or there is no variance.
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
        TapeScope::rollback_on_err(|| {
            if ![
                spec.spot,
                spec.strike,
                spec.expiry,
                spec.rate,
                spec.dividend_yield,
                spec.vix_alpha,
                spec.mean_reversion,
            ]
            .iter()
            .chain(&spec.vix_beta)
            .chain(&spec.vix_gamma)
            .chain(&spec.factor_mean_reversions)
            .all(Real::all_lanes_finite)
                || spec.spot.val() <= 0.
                || spec.strike.val() <= 0.
                || spec.expiry.val() < 0.
            {
                return Err(ModelsError::InvalidInput(
                    "invalid QRH market or factor inputs",
                ));
            }
            let mut model = Self {
                initial_variance: spec.initial_variance,
                eta: spec.eta,
                rho: spec.rho,
                hurst: spec.hurst,
                mean_reversion: spec.mean_reversion.max_val(T::zero()),
                weights: spec.factor_weights.clone(),
                gammas: spec
                    .factor_mean_reversions
                    .iter()
                    .map(|g| g.max_val(T::zero()))
                    .collect(),
            };
            if !model.has_valid_parameters() {
                return Err(ModelsError::InvalidInput(
                    "invalid QRH variance or factor dimensions",
                ));
            }

            // Normalize in common units so rescaling all weights preserves the model.
            let scale = model
                .weights
                .iter()
                .map(|w| w.val().abs())
                .fold(0., f64::max);
            if scale == 0. {
                return Err(ModelsError::InvalidInput("zero QRH factor weights"));
            }
            let mut sum = T::zero();
            for w in &mut model.weights {
                *w /= T::from_f64(scale);
                sum += *w;
            }
            if !sum.all_lanes_finite() || sum.val().abs() < 1e-14 {
                return Err(ModelsError::InvalidInput("invalid QRH factor weight sum"));
            }
            for w in &mut model.weights {
                *w /= sum;
                if !w.all_lanes_finite() {
                    return Err(ModelsError::InvalidInput("invalid normalized QRH weights"));
                }
            }
            Ok(model)
        })
    }

    fn variance_and_integral(&self, t: T) -> (T, T) {
        if crate::cos::passive_zero(t) {
            return (self.initial_variance, T::zero());
        }
        if t.val() == 0. {
            // The rough correction is O(t^(2+2H)) after integration.
            // Retain the OU slope in the second derivative at expiry.
            let slope = self
                .weights
                .iter()
                .zip(&self.gammas)
                .fold(T::zero(), |acc, (&w, &g)| acc + w * g);
            let avg = self.initial_variance * (T::one() - t * slope * 0.5);
            return (avg, avg * t);
        }
        let mut average = T::zero();
        let mut saturated = T::zero();
        for (&w, &g) in self.weights.iter().zip(&self.gammas) {
            if (g.val() * t.val()).is_infinite() {
                // exp(-gt) has vanished. Keep the integral in time units
                // since dividing by a very long expiry can underflow.
                saturated += w * self.initial_variance / g;
            } else {
                average += w * self.initial_variance * decay_ratio(g * t);
            }
        }
        let rough = if crate::cos::passive_zero(self.eta) {
            T::one()
        } else {
            T::one() + self.eta * self.eta * t.pow(self.hurst * 2. + 1.) * 0.5
        };
        if crate::cos::passive_zero(saturated) {
            let avg = average * rough;
            (avg, avg * t)
        } else {
            (
                (average + saturated / t) * rough,
                (average * t + saturated) * rough,
            )
        }
    }

    pub fn integrated_variance(&self, expiry: T) -> T {
        self.variance_and_integral(expiry.max_val(T::zero())).1
    }

    // Each upper-triangle cell follows x <- exp(-g*dt) x + forcing*dt.
    // Sum its geometric series at unit frequency. The aggregate transform
    // needs just the trace and squared norm of the resulting coefficients.
    fn riccati_coefficients(&self, expiry: T) -> (T, T) {
        let t = expiry.max_val(T::zero());
        let steps = ((t.val() * 64.).ceil() as usize).clamp(8, 512) as f64;
        let mut trace = T::zero();
        let mut squares = T::zero();
        let factors = || self.weights.iter().zip(&self.gammas);
        for (i, (&wi, &gi)) in factors().enumerate() {
            for (j, (&wj, &gj)) in factors().enumerate().skip(i) {
                let x = (gi * 0.5 + gj * 0.5) * t;
                let coefficient = if x.val().is_infinite() {
                    wi * wj * self.initial_variance * (t / steps)
                } else {
                    wi * wj * self.initial_variance * t * decay_ratio(x) / decay_ratio(x / steps)
                };
                if i == j {
                    trace += coefficient;
                }
                squares += coefficient * coefficient;
            }
        }
        (
            trace * self.rho * self.eta,
            squares * self.eta * self.eta * (t / steps) * 0.5,
        )
    }

    /// Logarithm of the quadratic correction at a Laplace frequency.
    pub fn riccati_cf(&self, z_lap: Complex<T>, expiry: T) -> Complex<T> {
        log_quadratic(z_lap, self.riccati_coefficients(expiry))
    }
}

fn log_quadratic<T: Real>(z: Complex<T>, (p, q): (T, T)) -> Complex<T> {
    (Complex::one() + z * (z * q + p)).ln()
}

impl<T: Real> ComplexUnitLogCharFunc<T> for QrhLiftedRiccati<T> {
    fn has_valid_parameters(&self) -> bool {
        !self.weights.is_empty()
            && self.weights.len() == self.gammas.len()
            && self
                .weights
                .iter()
                .chain(&self.gammas)
                .all(Real::all_lanes_finite)
            && self.gammas.iter().all(|g| g.val() >= 0.)
            && [
                self.initial_variance,
                self.hurst,
                self.eta,
                self.rho,
                self.mean_reversion,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            && self.initial_variance.val() >= 0.
            && self.eta.val() >= 0.
            && self.rho.val().abs() < 1.
            && self.hurst.val() > 0.
            && self.hurst.val() < 0.5
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        let v = self.integrated_variance(expiry);
        let s = Complex::new(-z.im, z.re);
        let (p, q) = self.riccati_coefficients(expiry);
        // Subtract s times the log correction at s=1 over the whole domain.
        let correction = log_quadratic(-s, (p, q)) - s * (q - p).ln_1p();
        (s * s - s) * (v * 0.5) + correction * (self.eta * self.rho * 0.05)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let (p, q) = self.riccati_coefficients(expiry);
        // Derivatives at zero of g(s)=log(1-p*s+q*s²), using
        // (1-p*s+q*s²)g'(s) = -p+2*q*s.
        let mut k = [T::zero(); 8];
        k[0] = -p;
        k[1] = q * 2. - p * p;
        for i in 2..8 {
            k[i] = (p * k[i - 1] - q * k[i - 2] * ((i - 1) as f64)) * (i as f64);
        }
        let v = self.integrated_variance(expiry);
        let scale = self.eta * self.rho * 0.05;
        let mut k = k.map(|x| x * scale);
        k[0] -= v * 0.5 + scale * (q - p).ln_1p();
        k[1] += v;
        k
    }
}

fn vix2_moments<T: Real>(spec: &QrhLiftedRiccatiSpec<T>) -> Result<(T, T), ModelsError> {
    let one = ScaledJetCoeff::from_f64(1.);
    let v = spec.initial_variance;
    let mut terms = vec![(one, [spec.vix_alpha, T::one(), T::one()])];
    terms.extend(spec.vix_beta.iter().map(|&b| (one, [b, v, T::one()])));
    terms.extend(spec.vix_gamma.iter().map(|&g| (one, [g, v, v])));
    let mean = T::sum_products(&terms);
    let variance = T::sum_products(&[(one, [spec.eta, spec.eta, mean, spec.expiry])]);
    if mean.val() < 0. || !mean.all_lanes_finite() || !variance.all_lanes_finite() {
        return Err(ModelsError::InvalidInput("invalid QRH VIX² moments"));
    }
    Ok((mean, variance))
}

pub fn try_price_qrh_spx<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> Result<QrhLiftedRiccatiReport<T>, ModelsError> {
    TapeScope::rollback_on_err(|| {
        let model = QrhLiftedRiccati::new(spec)?;
        let t = spec.expiry;
        let (variance, integrated_variance) = model.variance_and_integral(t);
        let iv = variance.sqrt();
        let price = black_scholes_price(
            spec.spot,
            spec.strike,
            iv,
            t,
            spec.rate,
            spec.dividend_yield,
            spec.is_call,
        );
        let (vix2_mean, vix2_variance) = vix2_moments(spec)?;
        let martingale = model.char_func_unit_forward(Complex::from_f64(0., -1.), t);
        let error = (martingale - Complex::one()).abs();
        if ![iv, price, integrated_variance, error]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput(
                "non-finite QRH value or sensitivity",
            ));
        }
        let cos_diagnostics_terms = if integrated_variance.val() == 0. {
            0
        } else {
            TapeScope::probe(|| {
                try_certified_cos_price_strip(
                    &model,
                    spec.spot,
                    &[spec.strike],
                    spec.rate,
                    spec.dividend_yield,
                    t,
                    spec.is_call,
                    &CertifiedCosConfig {
                        max_terms: 512,
                        ..Default::default()
                    },
                )
                .map_or(0, |(_, d)| d.n_terms)
            })
        };
        Ok(QrhLiftedRiccatiReport {
            option_price: price,
            implied_volatility: iv,
            factor_weights: model.weights,
            factor_mean_reversions: model.gammas,
            integrated_variance,
            vix2_mean,
            vix2_variance,
            characteristic_martingale_error: error,
            cos_diagnostics_terms,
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

/// Frozen-basis quadratic VIX² moments without an SPX valuation.
pub fn try_qrh_vix2_moments<T: Real>(
    spec: &QrhLiftedRiccatiSpec<T>,
) -> Result<(T, T), ModelsError> {
    TapeScope::rollback_on_err(|| {
        TapeScope::probe(|| QrhLiftedRiccati::new(spec).map(|_| ()))?;
        vix2_moments(spec)
    })
}
