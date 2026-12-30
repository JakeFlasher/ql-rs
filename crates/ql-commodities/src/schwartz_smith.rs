use crate::apo_moments::{
    RelativeVariance, centered_covariance, in_units, log_covariance, vol_unit, weight_total,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, ScaledJetCoeff as Wide};
pub(crate) use ql_math::ou_moments::{annuity, decay_ratio, log_ratio};
use ql_math::ou_moments::{
    decay_moment2, integrated_decay_square, mean_reverting_weights, projected_std_dev,
};

use ql_instruments::OptionType;
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SchwartzSmithError {
    #[error("invalid Schwartz-Smith calibration input: {0}")]
    InvalidInput(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmith2F<T: Real> {
    pub chi0: T,
    pub xi0: T,
    pub kappa: T,
    pub sigma_chi: T,
    pub mu_xi: T,
    pub sigma_xi: T,
    pub rho: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSchwartzSmith2F {
    pub model: SchwartzSmith2F<f64>,
    pub market_times: Vec<f64>,
    pub market_futures: Vec<f64>,
    pub option_times: Vec<f64>,
    pub option_maturities: Vec<f64>,
    pub market_variances: Vec<f64>,
    pub sensitivity: ql_ad::IftSystemSensitivity,
}
impl SchwartzSmith2F<f64> {
    fn lift<T: Real>(self, seed: impl Fn(f64, usize) -> T) -> SchwartzSmith2F<T> {
        SchwartzSmith2F {
            chi0: seed(self.chi0, 0),
            xi0: seed(self.xi0, 1),
            kappa: seed(self.kappa, 2),
            sigma_chi: seed(self.sigma_chi, 3),
            mu_xi: T::from_f64(self.mu_xi),
            sigma_xi: seed(self.sigma_xi, 4),
            rho: seed(self.rho, 5),
        }
    }
}

fn calibration_bounds(p: &[f64; 6]) -> [bool; 6] {
    [
        false,
        false,
        p[2] <= 1e-4 + 1e-12,
        p[3] <= 1e-4 + 1e-12,
        p[4] <= 1e-4 + 1e-12,
        p[5].abs() >= 0.995 - 1e-12,
    ]
}

fn pin_parameter(a: &mut DMatrix<f64>, j: usize) {
    a.row_mut(j).fill(0.);
    a.column_mut(j).fill(0.);
    a[(j, j)] = 1.;
}

impl CalibratedSchwartzSmith2F {
    fn unpack(p: &[f64; 6], mu_xi: f64) -> SchwartzSmith2F<f64> {
        SchwartzSmith2F {
            chi0: p[0],
            xi0: p[1],
            kappa: p[2].max(1e-4),
            sigma_chi: p[3].max(1e-4),
            mu_xi,
            sigma_xi: p[4].max(1e-4),
            rho: p[5].clamp(-0.995, 0.995),
        }
    }
    /// Minimize equal-weight squared errors in log futures prices and
    /// integrated log variances. An overdetermined or constrained fit can
    /// have nonzero residuals. The RMS acceptance tolerance is 1e-8 times
    /// the larger of one and the largest quoted variance. Sensitivities
    /// refer to the supplied price and variance quotes in input order.
    pub fn calibrate(
        market_times: &[f64],
        market_futures: &[f64],
        option_times: &[f64],
        option_maturities: &[f64],
        market_variances: &[f64],
        initial: SchwartzSmith2F<f64>,
    ) -> Result<Self, String> {
        if market_times.len() != market_futures.len()
            || option_times.len() != option_maturities.len()
            || option_times.len() != market_variances.len()
            || market_times.is_empty()
            || market_times.len() + market_variances.len() < 6
            || market_times
                .iter()
                .zip(market_futures)
                .any(|(&t, &f)| !t.is_finite() || t < 0.0 || !f.is_finite() || f <= 0.0)
            || market_times.windows(2).any(|w| w[1] <= w[0])
            || option_times
                .iter()
                .zip(option_maturities)
                .zip(market_variances)
                .any(|((&t, &m), &v)| {
                    !t.is_finite()
                        || !m.is_finite()
                        || !v.is_finite()
                        || t < 0.0
                        || m < t
                        || v < 0.0
                })
            || ![
                initial.chi0,
                initial.xi0,
                initial.kappa,
                initial.sigma_chi,
                initial.mu_xi,
                initial.sigma_xi,
                initial.rho,
            ]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err("invalid Schwartz-Smith calibration input".into());
        }
        let m_fut = market_futures.len();
        let m_opt = market_variances.len();
        let m_tot = m_fut + m_opt;
        let mu_xi = initial.mu_xi;
        // The level is a translation in log space. Work relative to the
        // first quote to avoid losing small fitting errors to a large level.
        let reference = market_futures[0];
        let mut p = [
            initial.chi0,
            initial.xi0 - reference.ln(),
            initial.kappa.max(0.05),
            initial.sigma_chi.max(0.02),
            initial.sigma_xi.max(0.02),
            initial.rho.clamp(-0.95, 0.95),
        ];
        let target = market_futures
            .iter()
            .map(|&x| ql_math::scaled_math::log_ratio(x, reference))
            .chain(market_variances.iter().copied())
            .collect::<Vec<_>>();
        let residuals = |p: &[f64; 6]| {
            let quotes = Self::unpack(p, mu_xi).calibration_quotes(
                market_times,
                option_times,
                option_maturities,
            );
            DVector::from_iterator(m_tot, quotes.zip(&target).map(|(x, y)| x - y))
        };
        let jacobian = |p: &[f64; 6]| {
            let model = Self::unpack(p, mu_xi).lift(Dual::<6>::variable);
            let quotes = model.calibration_quotes(market_times, option_times, option_maturities);
            DMatrix::from_row_iterator(m_tot, 6, quotes.flat_map(|q| q.d))
        };
        let mut damp = 1e-3_f64;
        let mut r = residuals(&p);
        let mut loss = r.norm_squared();
        let mut jac = jacobian(&p);
        for _ in 0..96 {
            if loss < 1e-28 || damp > 1e12 {
                break;
            }
            let mut jtj = jac.tr_mul(&jac);
            let mut gradient = jac.tr_mul(&r);
            for (j, bound) in calibration_bounds(&p).into_iter().enumerate() {
                let outward = if j == 5 && p[j] > 0. {
                    gradient[j] < 0.
                } else {
                    gradient[j] > 0.
                };
                if bound && outward {
                    pin_parameter(&mut jtj, j);
                    gradient[j] = 0.;
                } else {
                    jtj[(j, j)] += damp;
                }
            }
            let Some(step) = jtj.lu().solve(&gradient) else {
                damp *= 10.;
                continue;
            };
            let mut cand = std::array::from_fn(|j| p[j] - step[j]);
            for x in &mut cand[2..5] {
                *x = x.max(1e-4);
            }
            cand[5] = cand[5].clamp(-0.995, 0.995);
            if cand == p {
                break;
            }
            let trial = residuals(&cand);
            let trial_loss = trial.norm_squared();
            // At a noisy optimum the decrease in loss can be smaller
            // than rounding in the residuals. Compare stationarity then.
            let roundoff = 16. * f64::EPSILON * (loss * m_tot as f64).sqrt();
            if trial_loss < loss
                || (trial_loss <= loss + roundoff
                    && jac.tr_mul(&trial).norm_squared() < gradient.norm_squared())
            {
                p = cand;
                r = trial;
                loss = trial_loss;
                jac = jacobian(&p);
                damp = (damp * 0.3).max(1e-14);
            } else {
                damp *= 4.;
            }
        }
        let scale = market_variances.iter().copied().fold(1., f64::max);
        if !loss.is_finite() || loss.sqrt() > 1e-8 * scale * (m_tot as f64).sqrt() {
            return Err("Schwartz-Smith calibration did not converge".into());
        }
        let mut model = Self::unpack(&p, mu_xi);
        let clamped = calibration_bounds(&p);
        let (j_theta, mut j_q) = if m_tot == 6 && !clamped.contains(&true) {
            // Differentiate the original square system without squaring
            // its condition number. The shared IFT handles rank loss.
            (jac, -DMatrix::identity(6, 6))
        } else {
            // Differentiate the constrained least-squares first-order
            // conditions. Include residual curvature, never LM damping.
            let mut h = jac.tr_mul(&jac);
            let quotes = model.lift(Dual2::<6>::variable).calibration_quotes(
                market_times,
                option_times,
                option_maturities,
            );
            for (q, &error) in quotes.zip(r.iter()) {
                for (i, row) in q.d2.iter().enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        h[(i, j)] += error * v;
                    }
                }
            }
            let mut rhs = -jac.transpose();
            for (j, fixed) in clamped.into_iter().enumerate() {
                if fixed {
                    pin_parameter(&mut h, j);
                    rhs.row_mut(j).fill(0.);
                }
            }
            (h, rhs)
        };
        for (mut col, &quote) in j_q.column_iter_mut().zip(market_futures) {
            col.unscale_mut(quote);
        }
        if j_theta.iter().chain(j_q.iter()).any(|x| !x.is_finite()) {
            return Err("Schwartz-Smith calibration Jacobian is non-finite".into());
        }
        model.xi0 += reference.ln();
        let sensitivity = ql_ad::IftSystemSensitivity::new(j_theta, j_q);
        Ok(Self {
            model,
            market_times: market_times.to_vec(),
            market_futures: market_futures.to_vec(),
            option_times: option_times.to_vec(),
            option_maturities: option_maturities.to_vec(),
            market_variances: market_variances.to_vec(),
            sensitivity,
        })
    }

    pub fn calibrate_typed(
        market_times: &[f64],
        market_futures: &[f64],
        option_times: &[f64],
        option_maturities: &[f64],
        market_variances: &[f64],
        initial: SchwartzSmith2F<f64>,
    ) -> Result<Self, SchwartzSmithError> {
        Self::calibrate(
            market_times,
            market_futures,
            option_times,
            option_maturities,
            market_variances,
            initial,
        )
        .map_err(SchwartzSmithError::InvalidInput)
    }
    pub fn futures_price<T: Real>(&self, t: T) -> T {
        self.model.lift(|x, _| T::from_f64(x)).futures_price(t)
    }
    pub fn futures_price_and_quote_delta(&self, t: f64) -> (f64, Vec<f64>) {
        let v = self
            .model
            .lift(Dual::<6>::variable)
            .futures_price(Dual::from_value(t));
        (v.val, self.sensitivity.vjp(&v.d))
    }
}
// Integrate a short OU and a correlated level shock. At extreme
// scales even the first two sensitivities need the clock and vol units
// restored together. Reuse the ordinary projected variance in unit space.
pub(super) fn wide_ou_variance<T: Real>(k: T, sigma: T, t: T, gap: T, long: T, rho: T) -> T {
    let delay = k * gap;
    if k.val() * t.val() > 1e100 {
        // With negligible terminal decay the two integrals of the short
        // factor are 1/k and 1/(2k), even if k*t is unrepresentable.
        let s = carried_price(sigma, -delay);
        let inv = T::one() / k;
        let c = Wide::from_f64;
        return T::sum_products(&[
            (c(0.5), [s, s, inv, T::one()]),
            (c(1.), [long, long, t, T::one()]),
            (c(2.), [rho, s, long, inv]),
        ]);
    }
    let (short, shift) = if delay.val() > 300. {
        (carried_price(sigma, -delay), T::zero())
    } else {
        (sigma, delay)
    };
    let unit = short.val().abs().max(long.val().abs());
    let unit = if unit == 0. { 1. } else { unit };
    let clock = if t.val() == 0. { 1. } else { t.val() };
    let inputs = [k * t, shift, short, long, rho, t];
    let scales = [1., 1., unit, unit, 1., clock];
    let [x, g, s, l, r, dt] =
        std::array::from_fn(|i| Dual2::<6>::variable(inputs[i].val() / scales[i], i));
    let v = factor_variance(x, g, s, l, r) * dt;
    let size = Wide::from_f64(unit) * unit * clock;
    T::lift_jet2_fn(
        &inputs,
        (size * v.val).to_f64(),
        |i| size * v.d1[i] / scales[i],
        |i, j| size * v.d2[i][j] / scales[i] / scales[j],
    )
}

pub(super) fn wide_ou_needed(k: f64, sigma: f64, t: f64, gap: f64) -> bool {
    let square = sigma * sigma;
    !square.is_finite()
        || (sigma != 0. && !square.is_normal())
        || !(square * t).is_finite()
        || t.max(gap) > f64::MAX.sqrt()
        || k * t > 1e100
        || k * gap > 300.
}

pub(super) fn carried_price<T: Real>(spot: T, growth: T) -> T {
    if growth.val().abs() < 700. || !growth.val().is_finite() {
        return spot * growth.exp();
    }
    let factor = Wide::from_log_product(1., growth.val());
    T::sum_products(&[(factor, [spot, (growth - growth.val()).exp()])])
}

// Average and variance over u in [0,1] of exp(-x u). For short intervals
// center the complementary loading, which remains accurate near a full hedge.
fn decay_variance<T: Real>(x: T, mean: T) -> T {
    if x.val().abs() <= 2. {
        let m = decay_moment2(x);
        x * x * (integrated_decay_square(x) - m * m)
    } else {
        decay_ratio(x * 2.) - mean * mean
    }
}

// Mean exposure of one exponential factor and a correlated level shock.
fn decay_projection<T: Real>(x: T, delay: T, short: T, level: T) -> (T, T) {
    let (a, b) = mean_reverting_weights(x);
    let at_expiry = short * (-delay).exp();
    let mean = if x.val().abs() <= 0.5 {
        // The post-exercise carry can be the entire residual exposure.
        let sum = if delay.val().abs() <= 0.5 {
            short + level + short * (-delay).exp_m1()
        } else {
            at_expiry + level
        };
        sum - at_expiry * b
    } else {
        at_expiry * a + level
    };
    (at_expiry, mean)
}

fn factor_variance<T: Real>(x: T, delay: T, short: T, long: T, rho: T) -> T {
    let (exposure, projected) = decay_projection(x, delay, short, rho * long);
    projected * projected
        + (T::one() - rho) * (T::one() + rho) * long * long
        + exposure * exposure * decay_variance(x, decay_ratio(x))
}

impl<T: Real> SchwartzSmith2F<T> {
    pub fn a_term(&self, t: T) -> T {
        self.mu_xi * t + self.log_futures_variance(t, t) * 0.5
    }
    fn calibration_quotes(
        self,
        futures: &[f64],
        options: &[f64],
        maturities: &[f64],
    ) -> impl Iterator<Item = T> {
        futures
            .iter()
            .map(move |&t| self.log_futures_price(T::from_f64(t)))
            .chain(
                options
                    .iter()
                    .zip(maturities)
                    .map(move |(&t, &m)| self.log_futures_variance(T::from_f64(t), T::from_f64(m))),
            )
    }
    fn log_futures_price(&self, t: T) -> T {
        self.chi0 * (-self.kappa * t).exp() + self.xi0 + self.a_term(t)
    }
    pub fn futures_price(&self, t: T) -> T {
        self.log_futures_price(t).exp()
    }
    fn annual_variance(&self, t_opt: T, t_fut: T, unit: T) -> T {
        factor_variance(
            self.kappa * t_opt,
            self.kappa * (t_fut - t_opt),
            in_units(self.sigma_chi, unit),
            in_units(self.sigma_xi, unit),
            self.rho,
        )
    }
    fn needs_wide_variance(&self, t: T, maturity: T) -> bool {
        wide_ou_needed(
            self.kappa.val(),
            self.sigma_chi.val(),
            t.val(),
            maturity.val() - t.val(),
        ) || wide_ou_needed(0., self.sigma_xi.val(), t.val(), 0.)
    }
    pub fn log_futures_variance(&self, t_opt: T, t_fut: T) -> T {
        if self.needs_wide_variance(t_opt, t_fut) {
            return wide_ou_variance(
                self.kappa,
                self.sigma_chi,
                t_opt,
                t_fut - t_opt,
                self.sigma_xi,
                self.rho,
            );
        }
        self.annual_variance(t_opt, t_fut, T::one()) * t_opt
    }
    pub fn price_futures_option(
        &self,
        t_opt: T,
        t_fut: T,
        strike: T,
        rate: T,
        option_type: OptionType,
    ) -> T {
        let f = self.futures_price(t_fut);
        if self.needs_wide_variance(t_opt, t_fut) {
            let variance = self.log_futures_variance(t_opt, t_fut);
            if variance.val() > 0. && variance.val().is_finite() {
                return black76_price(
                    f,
                    strike,
                    variance.sqrt(),
                    T::one(),
                    (-rate * t_opt).exp(),
                    option_type.is_call(),
                );
            }
        }
        let unit = vol_unit([self.sigma_chi, self.sigma_xi]);
        let vol = self
            .annual_variance(t_opt, t_fut, unit)
            .max_val(T::zero())
            .sqrt()
            * unit;
        black76_price(
            f,
            strike,
            vol,
            t_opt,
            (-rate * t_opt).exp(),
            option_type.is_call(),
        )
    }
}

/// Risk-neutral spot drift is the continuously compounded rate less the
/// current annual convenience yield. The yield reverts to `alpha_rn` at
/// speed `kappa` per year. Both diffusion coefficients are per square root
/// year, relative for spot and absolute for the yield.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GibsonSchwartz2F<T: Real = f64> {
    pub spot: T,
    pub convenience_yield0: T,
    pub rate: T,
    pub kappa: T,
    pub alpha_rn: T,
    pub sigma_spot: T,
    pub sigma_cy: T,
    pub rho: T,
}
// Moments of B_k(T_f - t), B_k(u) = integral_0^u exp(-k v) dv,
// with uniform t in [0, T_e]. Shifting by T_f-T_e avoids differencing
// antiderivatives at almost coincident maturities.
#[derive(Clone, Copy)]
pub(super) struct YieldLoading<T> {
    pub mean: T,
    mean_correction: T,
    centered_scale: T,
    centered_variance: T,
    pub scale: T,
    pub x: T,
}

impl<T: Real> YieldLoading<T> {
    pub fn new(k: T, expiry: T, maturity: T) -> Self {
        let gap = (maturity - expiry).max_val(T::zero());
        let delay = k * gap;
        let x = k * expiry;
        let decay = (-delay).exp();
        let scale = decay * expiry;
        let (extra, centered_scale, centered_variance) = if x.val().abs() <= 2. {
            let m = decay_moment2(x);
            (scale * m, scale, integrated_decay_square(x) - m * m)
        } else {
            let b = decay / k;
            let m = decay_ratio(x);
            (b * (T::one() - m), b, decay_variance(x, m))
        };
        let (mean, mean_correction) = if delay.val().abs() < 0.5 {
            // A hedge at the zero-speed loading can leave only the difference
            // between B(gap) and gap, smaller than one ulp of the mean.
            let (initial, drift) = mean_reverting_weights(delay);
            let mean = gap * initial + extra;
            (mean, (gap - mean) + (extra - gap * drift))
        } else {
            // The other exact hedge is at the long-run loading 1/k.
            let mean = -(-delay).exp_m1() / k + extra;
            (mean, (T::one() / k - mean) - (decay / k) * decay_ratio(x))
        };
        Self {
            mean,
            mean_correction,
            centered_scale,
            centered_variance,
            scale,
            x,
        }
    }

    pub fn dispersion(&self, cy: T) -> T {
        let d = cy * self.centered_scale;
        d * d * self.centered_variance
    }

    // Multiply the absolute yield volatility by a time loading before any
    // squaring or scaling. Only then are the loadings in spot-volatility units.
    fn parts(&self, spot: T, cy: T, rho: T) -> (T, T, T) {
        let b = cy * self.mean;
        let p = (spot - rho * b) - rho * (cy * self.mean_correction);
        (p, b, cy * self.centered_scale)
    }

    pub fn volatility(&self, spot: T, cy: T, rho: T) -> T {
        let (p, b, d) = self.parts(spot, cy, rho);
        let largest = spot.val().max(b.val()).max(d.val());
        let unit = if largest > 1e150 {
            T::from_f64(largest)
        } else {
            vol_unit([spot, b, d])
        };
        let b = in_units(b, unit);
        let d = in_units(d, unit);
        let residual = (T::one() - rho) * (T::one() + rho) * b * b + d * d * self.centered_variance;
        projected_std_dev(in_units(p, unit), residual) * unit
    }
}

impl<T: Real> GibsonSchwartz2F<T> {
    // Per-year affine constant, current-yield loading and log carry.
    pub(super) fn carry(&self, t: T) -> (T, T, T) {
        let x = self.kappa * t;
        let (initial, drift) = mean_reverting_weights(x);
        // Schwartz (1997), Eq. 20. Integrate the yield variance and its
        // covariance with spot. Use sigma/kappa units at long maturities.
        let (y, mean, square) = if x.val() > 2. {
            (
                self.sigma_cy / self.kappa,
                drift,
                drift - initial + decay_ratio(x * 2.),
            )
        } else {
            (
                self.sigma_cy * t,
                decay_moment2(x),
                integrated_decay_square(x),
            )
        };
        let convexity = y * (y * square * 0.5 - self.rho * self.sigma_spot * mean);
        let long = (self.rate - self.alpha_rn) * drift;
        let a = self.rate * initial + long + convexity;
        let carry = (self.rate - self.convenience_yield0) * initial + long + convexity;
        (a, initial, carry)
    }
    pub fn futures_price(&self, maturity: T) -> T {
        let t = maturity.max_val(T::zero());
        carried_price(self.spot, self.carry(t).2 * t)
    }
    pub(super) fn term_volatility(&self, t_opt: T, t_fut: T) -> T {
        YieldLoading::new(self.kappa, t_opt, t_fut).volatility(
            self.sigma_spot,
            self.sigma_cy,
            self.rho,
        )
    }
    pub fn log_futures_variance(&self, t_opt: T, t_fut: T) -> T {
        let t = t_opt.max_val(T::zero());
        if self.sigma_cy.val() == 0. && !self.sigma_cy.has_nonzero_derivative_lanes() {
            return T::sum_products(&[(Wide::from_f64(1.), [self.sigma_spot, self.sigma_spot, t])]);
        }
        let load = YieldLoading::new(self.kappa, t, t_fut);
        let (p, b, d) = load.parts(self.sigma_spot, self.sigma_cy, self.rho);
        let one = T::one();
        let w = Wide::from_f64(1.);
        T::sum_products(&[
            (w, [p, p, t, one, one]),
            (w, [b, b, t, one - self.rho, one + self.rho]),
            (w, [d, d, t, load.centered_variance, one]),
        ])
    }
    pub fn price_futures_option(
        &self,
        t_opt: T,
        t_fut: T,
        strike: T,
        option_type: OptionType,
    ) -> T {
        let vol = self.term_volatility(t_opt, t_fut);
        black76_price(
            self.futures_price(t_fut),
            strike,
            vol,
            t_opt,
            (-self.rate * t_opt).exp(),
            option_type.is_call(),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClewlowStricklandSwaptionSpec<T: Real = f64> {
    pub option_expiry: T,
    pub delivery_times: Vec<f64>,
    pub forward_prices: Vec<T>,
    pub delivery_weights: Vec<f64>,
    pub strike: T,
    pub rate: T,
    pub sigma_short: T,
    pub alpha_short: T,
    pub sigma_long: T,
    pub rho_factors: T,
    pub seasonal_vol_amp: T,
    pub is_payer_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClewlowStricklandValuation<T: Real> {
    pub npv: T,
    pub forward_swap_price: T,
    pub effective_strip_vol: T,
    pub first_contract_samuelson_vol: T,
    pub last_contract_samuelson_vol: T,
}

pub fn price_clewlow_strickland_strip_swaption<T: Real>(
    spec: &ClewlowStricklandSwaptionSpec<T>,
) -> ClewlowStricklandValuation<T> {
    let m = spec
        .delivery_times
        .len()
        .min(spec.forward_prices.len())
        .min(spec.delivery_weights.len());
    let te = spec.option_expiry.max_val(T::zero());
    if m == 0 {
        return ClewlowStricklandValuation {
            npv: T::zero(),
            forward_swap_price: T::zero(),
            effective_strip_vol: T::zero(),
            first_contract_samuelson_vol: T::zero(),
            last_contract_samuelson_vol: T::zero(),
        };
    }

    let (w_unit, w_sum) = weight_total(spec.delivery_weights[..m].iter().copied());
    let mut weights = (0..m)
        .map(|i| spec.forward_prices[i] * (spec.delivery_weights[i] / w_unit / w_sum))
        .collect::<Vec<_>>();
    let f_strip = weights.iter().copied().fold(T::zero(), |sum, w| sum + w);
    for w in &mut weights {
        *w /= f_strip;
    }

    let max_sigma = spec.sigma_short.val().max(spec.sigma_long.val());
    let small_width = max_sigma * te.val().sqrt() < 1e-5;
    let unit = if max_sigma > 1e150 {
        T::from_f64(max_sigma)
    } else {
        vol_unit([spec.sigma_short, spec.sigma_long])
    };
    let short = in_units(spec.sigma_short, unit);
    let long = in_units(spec.sigma_long, unit);
    let rho = spec.rho_factors;
    let x = spec.alpha_short * te;
    let var = decay_variance(x, decay_ratio(x));
    let residual = (T::one() - rho) * (T::one() + rho) * long * long;
    let factors = (0..m)
        .map(|i| {
            let t = T::from_f64(spec.delivery_times[i]).max_val(te);
            let season = T::one() + spec.seasonal_vol_amp * (t * std::f64::consts::TAU).cos();
            let (sigma, mean) = decay_projection(x, spec.alpha_short * (t - te), short, long * rho);
            (season, sigma, mean)
        })
        .collect::<Vec<_>>();
    let annual_cov = |i: usize, j: usize| {
        let (a, b, c) = factors[i];
        let (d, e, f) = factors[j];
        a * d * (c * f + residual + b * e * var)
    };
    let v_first = annual_cov(0, 0).sqrt() * unit;
    let v_last = annual_cov(m - 1, m - 1).sqrt() * unit;
    // Keep the original row-major reduction without a dense covariance matrix.
    let mut m2 = T::zero();
    let mut rv = RelativeVariance::zero();
    for i in 0..m {
        for j in 0..m {
            let c = annual_cov(i.min(j), i.max(j));
            if te.val() == 0. {
                m2 += weights[i] * weights[j] * c;
            } else if unit.val() < 1. && small_width {
                m2 += weights[i] * weights[j] * centered_covariance(c * te, unit, unit);
            } else {
                let integrated = if unit.val() == 1. {
                    c * te
                } else {
                    T::sum_products(&[(Wide::from_f64(1.), [c, unit, unit, te])])
                };
                rv.add(weights[i], weights[j], integrated, 1.);
            }
        }
    }
    let eff_vol = if te.val() == 0. {
        m2.max_val(T::zero()).sqrt() * unit
    } else if unit.val() < 1. && small_width {
        (log_covariance(m2, unit, unit) / te)
            .max_val(T::zero())
            .sqrt()
            * unit
    } else {
        rv.log_variance().max_val(T::zero()).sqrt() / te.sqrt()
    };

    let df = (-spec.rate * te).exp();
    let npv = black76_price(f_strip, spec.strike, eff_vol, te, df, spec.is_payer_call);

    ClewlowStricklandValuation {
        npv,
        forward_swap_price: f_strip,
        effective_strip_vol: eff_vol,
        first_contract_samuelson_vol: v_first,
        last_contract_samuelson_vol: v_last,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HikspoorsJaimungalMrjdSpec<T: Real = f64> {
    pub x0: T,
    pub y0: T,
    pub j0_spike: T,
    pub seasonal_phi: T,
    pub kappa_x: T,
    pub sigma_x: T,
    pub mu_y_rn: T,
    pub sigma_y: T,
    pub rho_xy: T,
    pub kappa_j_spike: T,
    pub jump_intensity: T,
    pub mean_jump_size: T,
    pub option_expiry: T,
    pub futures_maturity: T,
    pub strike: T,
    pub risk_free_rate: T,
    pub is_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HikspoorsJaimungalMrjdValuation<T: Real = f64> {
    pub futures_price: T,
    pub no_spike_futures_price: T,
    pub spike_premium_in_futures: T,
    pub futures_option_price: T,
    pub spot_option_price: T,
    pub spike_option_surcharge: T,
    pub implied_black76_vol: T,
}

// Log moment of the exponential shot noise at z=1. The log ratio
// has a removable singularity at zero decay, including both derivatives.
fn spike_moment<T: Real>(mu: T, x: T, count: T) -> T {
    if count.val() == 0. && !count.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    if mu.val() < 0. || mu.val() >= 1. {
        return T::from_f64(f64::NAN);
    }
    let q = mu / (T::one() - mu);
    count * q * decay_ratio(x) * log_ratio(-q * (-x).exp_m1())
}

#[derive(Clone, Copy)]
struct SpikeTransform<T> {
    mu: T,
    decay: T,
    loss: T,
    x: T,
    count: T,
    scale: T,
}

impl<T: Real> SpikeTransform<T> {
    // J(z)=lambda/kappa log((1-mu exp(-kappa t) z)/(1-mu z)).
    // Retain z-1 separately on the call contour when mu is close to one.
    fn log_moment(&self, base: f64, re: f64, im: f64) -> (T, T) {
        let p = T::one() - self.mu * base - self.mu * re;
        let q = self.mu * im;
        let denom = p * p + q * q;
        let wr = (self.mu * (base + re) * p - q * q) / denom;
        let wi = q / denom;
        let (x, y) = (self.loss * wr, self.loss * wi);
        if x.val().abs().max(y.val().abs()) < 1e-3 {
            // log(1+w)/w near zero, with w=(1-decay) mu z/(1-mu z).
            let (mut a, mut b) = (T::from_f64(1. / 7.), T::zero());
            for n in (1..=6).rev() {
                (a, b) = (b * y - a * x + 1. / n as f64, -a * y - b * x);
            }
            return (
                self.scale * (wr * a - wi * b),
                self.scale * (wi * a + wr * b),
            );
        }
        let r = self.decay + self.loss * p / denom;
        let phase = if r.val() > 0. && y.val() <= r.val() {
            (y / r).atan()
        } else {
            T::from_f64(std::f64::consts::FRAC_PI_2) - (r / y).atan()
        };
        let norm = if x.val().abs() < 0.5 {
            (x * (x + 2.) + y * y).ln_1p()
        } else {
            (r * r + y * y).ln()
        };
        let weight = self.count / self.x;
        (weight * norm * 0.5, weight * phase)
    }

    // Damped inversion of the OTM payoff. Move the put contour towards
    // the saddle point. The call contour must start left of the moment pole.
    fn contour(&self, h: f64, v: f64, call: bool) -> (f64, f64) {
        let mu = self.mu.val();
        let a = mu * self.decay.val();
        let drift = mu * self.scale.val();
        if call {
            let shift = 0.5_f64
                .min(0.5 * (1. - mu) / mu)
                .min(1. / v)
                .min(0.5 * (1. - mu) * (1. - a) / drift);
            (shift, 0.4_f64.min(2. / v.sqrt()))
        } else {
            let mut shift = 0.5_f64.min(2. / (h.abs() + v));
            while shift < 1e75 && h - v * shift + drift / (1. + mu * shift) / (1. + a * shift) > 0.
            {
                shift *= 1.5;
            }
            (-shift, if h >= 0. { -0.5 } else { 0.4 })
        }
    }

    // Integrate Re[ exp(h z + v z²/2 + J(z)) dz / (i z(z-1)) ]
    // along the tilted ray. The slope damps even the no-jump atom if v=0.
    fn otm_price(&self, h: T, v: T, call: bool) -> T {
        if !call && h.val() >= 0. && v.val() == 0. {
            return T::zero();
        }
        let base = if call { 1. } else { 0. };
        let (start, slope) = self.contour(h.val(), v.val(), call);
        let rule = ql_math::quadrature::gauss_legendre(32);
        let mut value = T::zero();
        let (mut lo, mut hi) = (0., start.abs());
        for _ in 0..120 {
            let half = 0.5 * (hi - lo);
            let mut tail = 0.;
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let u = lo + half * (1. + node);
                let r = start + slope * u;
                let a = base + r;
                let b = r + (base - 1.);
                let (jr, ji) = self.log_moment(base, r, u);
                let real = h * a + v * (0.5 * (a * a - u * u)) + jr;
                let phase = h * u + v * (a * u) + ji;
                let dr = a * b - u * u;
                let di = (a + b) * u;
                let scale = weight * half / (dr * dr + di * di);
                value += real.exp()
                    * (phase.cos() * (dr - di * slope) + phase.sin() * (di + dr * slope))
                    * scale;
                tail = real.val();
            }
            if tail < -50. || hi > 1e16 {
                break;
            }
            lo = hi;
            hi *= 2.;
        }
        value / std::f64::consts::PI
    }
}

/// Hikspoors & Jaimungal (2007) mean-reverting jump diffusion with independent
/// exponential log spikes. The mean jump must be in [0,1) for finite prices.
/// Option values use numerical transform inversion with Gaussian quadrature.
/// The implied volatility is NaN if expiry is zero or inversion is undefined.
pub fn price_hikspoors_jaimungal_mrjd_commodity<T: Real>(
    spec: &HikspoorsJaimungalMrjdSpec<T>,
) -> HikspoorsJaimungalMrjdValuation<T> {
    let te = spec.option_expiry.max_val(T::zero());
    let tm = spec.futures_maturity.max_val(te);
    let kj = spec.kappa_j_spike;
    let mu = spec.mean_jump_size;
    let rate = spec.jump_intensity.max_val(T::zero());
    let strike = spec.strike;
    let df = (-spec.risk_free_rate * te).exp();
    let diffusion = SchwartzSmith2F {
        chi0: spec.x0,
        xi0: spec.y0 + spec.seasonal_phi,
        kappa: spec.kappa_x,
        sigma_chi: spec.sigma_x,
        mu_xi: spec.mu_y_rn,
        sigma_xi: spec.sigma_y,
        rho: spec.rho_xy,
    };
    let no_spike_futures_price = diffusion.futures_price(tm);
    let premium = spec.j0_spike * (-kj * tm).exp() + spike_moment(mu, kj * tm, rate * tm);
    let futures_price = no_spike_futures_price * premium.exp();
    let spike_premium_in_futures = no_spike_futures_price * premium.exp_m1();

    let value = |maturity: T, forward: T| {
        let gap = maturity - te;
        let x = kj * te;
        let count = rate * te;
        let size = mu * (-kj * gap).exp();
        let var = diffusion.log_futures_variance(te, maturity);
        let call = forward.val() < strike.val();
        let otm = if te.val() == 0. || strike.val() <= 0. {
            T::zero()
        } else if (count.val() == 0. && !count.has_nonzero_derivative_lanes())
            || (size.val() == 0. && !size.has_nonzero_derivative_lanes())
        {
            ql_vol::black76_undiscounted(forward, strike, var.sqrt(), T::one(), call)
        } else if !forward.val().is_finite() || mu.val() < 0. || mu.val() >= 1. || kj.val() < 0. {
            T::from_f64(f64::NAN)
        } else {
            let h = ql_math::scaled_math::log_ratio(forward, strike)
                - var * 0.5
                - spike_moment(size, x, count);
            let transform = SpikeTransform {
                mu: size,
                decay: (-x).exp(),
                loss: -(-x).exp_m1(),
                x,
                count,
                scale: count * decay_ratio(x),
            };
            let unit = transform.otm_price(h, var, call);
            (unit * strike)
                .max_val(T::zero())
                .min_val(forward.min_val(strike))
        };
        // The contour includes the full OTM payoff and its strike derivative.
        // At the ATM tie use parity for exactly one of call and put.
        let price = if call == spec.is_call {
            otm
        } else if spec.is_call {
            otm + (forward - strike)
        } else {
            otm + (strike - forward)
        };
        (df * price, otm, call)
    };

    let (futures_option_price, otm, call) = value(tm, futures_price);
    let spot_forward = diffusion.futures_price(te)
        * (spec.j0_spike * (-kj * te).exp() + spike_moment(mu, kj * te, rate * te)).exp();
    let (spot_option_price, _, _) = value(te, spot_forward);
    let no_spike_opt = black76_price(
        no_spike_futures_price,
        strike,
        diffusion.log_futures_variance(te, tm).sqrt(),
        T::one(),
        df,
        spec.is_call,
    );
    let spike_option_surcharge = futures_option_price - no_spike_opt;
    let implied_black76_vol = ql_vol::implied_black_vol(futures_price, strike, te, otm, call)
        .unwrap_or_else(|_| T::from_f64(f64::NAN));

    HikspoorsJaimungalMrjdValuation {
        futures_price,
        no_spike_futures_price,
        spike_premium_in_futures,
        futures_option_price,
        spot_option_price,
        spike_option_surcharge,
        implied_black76_vol,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmithTwoFactorKalmanSpec<T: Real = f64> {
    pub prior_short_term_chi0: T,
    pub prior_equilibrium_xi0: T,
    pub mean_reversion_kappa: T,
    pub equilibrium_drift_mu: T,
    pub short_term_vol_sigma_chi: T,
    pub equilibrium_vol_sigma_xi: T,
    pub factor_correlation_rho: T,
    pub maturity_years: T,
    pub prior_var_p11: T,
    pub prior_var_p22: T,
    pub observed_log_futures: T,
    pub measurement_noise_var_r: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmithTwoFactorKalmanReport<T: Real = f64> {
    pub prior_model_log_futures: T,
    pub prior_model_futures_price: T,
    pub integrated_log_variance: T,
    pub kalman_innovation_residual: T,
    pub kalman_gain_chi: T,
    pub kalman_gain_xi: T,
    pub posterior_short_term_chi: T,
    pub posterior_equilibrium_xi: T,
    pub posterior_fitted_log_futures: T,
    pub state_variance_trace_reduction: T,
}

pub fn evaluate_schwartz_smith_two_factor_and_kalman_update<T: Real>(
    spec: &SchwartzSmithTwoFactorKalmanSpec<T>,
) -> SchwartzSmithTwoFactorKalmanReport<T> {
    let kappa = spec.mean_reversion_kappa;
    let mat = spec.maturity_years.max_val(T::zero());
    let h0 = (-kappa * mat).exp();
    let int_var = SchwartzSmith2F {
        chi0: spec.prior_short_term_chi0,
        xi0: spec.prior_equilibrium_xi0,
        kappa,
        sigma_chi: spec.short_term_vol_sigma_chi,
        mu_xi: spec.equilibrium_drift_mu,
        sigma_xi: spec.equilibrium_vol_sigma_xi,
        rho: spec.factor_correlation_rho,
    }
    .log_futures_variance(mat, mat);
    let a_ss = spec.equilibrium_drift_mu * mat + T::from_f64(0.5) * int_var;

    let prior_log_f = h0 * spec.prior_short_term_chi0 + spec.prior_equilibrium_xi0 + a_ss;
    let prior_f = prior_log_f.exp();

    let v_inn = spec.observed_log_futures - prior_log_f;
    let h0_p11 = h0 * spec.prior_var_p11;
    let s_inn = h0 * h0_p11 + spec.prior_var_p22 + spec.measurement_noise_var_r;
    let (k1, k2) = if s_inn.val() == 0. {
        (T::zero(), T::zero())
    } else {
        (h0_p11 / s_inn, spec.prior_var_p22 / s_inn)
    };
    let post_chi = spec.prior_short_term_chi0 + k1 * v_inn;
    let post_xi = spec.prior_equilibrium_xi0 + k2 * v_inn;
    let post_log_f = h0 * post_chi + post_xi + a_ss;
    let trace_red = h0_p11 * k1 + spec.prior_var_p22 * k2;

    SchwartzSmithTwoFactorKalmanReport {
        prior_model_log_futures: prior_log_f,
        prior_model_futures_price: prior_f,
        integrated_log_variance: int_var,
        kalman_innovation_residual: v_inn,
        kalman_gain_chi: k1,
        kalman_gain_xi: k2,
        posterior_short_term_chi: post_chi,
        posterior_equilibrium_xi: post_xi,
        posterior_fitted_log_futures: post_log_f,
        state_variance_trace_reduction: trace_red,
    }
}
// Geman (2005) & Eydeland–Wolyniec (2003) Gibson–Schwartz (1990) Two-Factor Spot &
// Stochastic Convenience-Yield Commodity Futures & Samuelson Volatility Engine.

/// Inputs to [`GibsonSchwartz2F`] in years. Supply the risk-neutral mean
/// of the annual yield for `long_run_convenience_alpha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanGibsonSchwartzSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub convenience_yield_delta0: T,
    pub long_run_convenience_alpha: T,
    pub mean_reversion_kappa: T,
    pub spot_volatility_sigma1: T,
    pub convenience_volatility_sigma2: T,
    pub spot_convenience_corr_rho: T,
    pub risk_free_rate: T,
    pub maturity_years_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanGibsonSchwartzReport<T: Real = f64> {
    pub convenience_loading_b_tau: T,
    pub affine_convexity_a_tau: T,
    pub gibson_schwartz_futures_price: T,
    pub instantaneous_futures_vol: T,
    /// Instantaneous futures volatility divided by spot volatility. NaN when the denominator is zero.
    pub samuelson_vol_attenuation_ratio: T,
    pub annualized_roll_yield: T,
}

pub fn evaluate_geman_gibson_schwartz_commodity_futures<T: Real>(
    spec: &GemanGibsonSchwartzSpec<T>,
) -> GemanGibsonSchwartzReport<T> {
    let tau = spec.maturity_years_tau.max_val(T::zero());
    let model = GibsonSchwartz2F {
        spot: spec.spot_price_s0,
        convenience_yield0: spec.convenience_yield_delta0,
        rate: spec.risk_free_rate,
        kappa: spec.mean_reversion_kappa,
        alpha_rn: spec.long_run_convenience_alpha,
        sigma_spot: spec.spot_volatility_sigma1,
        sigma_cy: spec.convenience_volatility_sigma2,
        rho: spec.spot_convenience_corr_rho,
    };
    let (a, b, carry) = model.carry(tau);
    let b_tau = b * tau;
    let a_tau = a * tau;
    let fut_price = carried_price(model.spot, carry * tau);
    let sig_f = model.term_volatility(T::zero(), tau);
    let samuelson_ratio = if model.sigma_spot.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        sig_f / model.sigma_spot
    };
    let roll_yield = -carry;

    GemanGibsonSchwartzReport {
        convenience_loading_b_tau: b_tau,
        affine_convexity_a_tau: a_tau,
        gibson_schwartz_futures_price: fut_price,
        instantaneous_futures_vol: sig_f,
        samuelson_vol_attenuation_ratio: samuelson_ratio,
        annualized_roll_yield: roll_yield,
    }
}
