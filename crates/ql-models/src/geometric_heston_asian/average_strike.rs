use super::{GeometricHestonAsian, GeometricHestonPrice, exchange_pv};
use crate::{
    Complex, ForwardStartError, ForwardStartIntegration, HestonParams,
    ptd_heston_and_asian::{discrete_asian_black, discrete_asian_log_mgf, discrete_joint_log_mgf},
    short_rate::decay_integral_ratio,
};

/// Fixed observation weights with a random geometric strike. A call pays
/// (S_T − multiplier × G)⁺ on the payment date; the put pays its opposite part.
#[derive(Clone, Copy, Debug)]
pub struct GeometricHestonAverageStrike<'a> {
    pub spot: f64,
    pub multiplier: f64,
    /// log(F(0,T)/spot), separate from the returns through the fixing dates.
    pub terminal_log_carry: f64,
    pub expiry_time: f64,
    pub payment_time: f64,
    pub discount_expiry: f64,
    pub discount_payment: f64,
    pub observed_count: usize,
    pub observed_log_sum: f64,
    pub fixing_times: &'a [f64],
    pub fixing_log_carries: &'a [f64],
}

impl GeometricHestonAverageStrike<'_> {
    fn validate_terms(&self, cfg: ForwardStartIntegration) -> Result<usize, ForwardStartError> {
        let ts = self.fixing_times;
        let expiry = self.expiry_time;
        let carry = self.terminal_log_carry;
        let strike = self.multiplier;
        let avg = GeometricHestonAsian {
            spot: self.spot,
            strike,
            expiry_time: expiry,
            payment_time: self.payment_time,
            discount_expiry: self.discount_expiry,
            discount_payment: self.discount_payment,
            observed_count: self.observed_count,
            observed_log_sum: self.observed_log_sum,
            fixing_times: ts,
            fixing_log_carries: self.fixing_log_carries,
        };
        let n = avg.check_terms(cfg)?;
        if !self.spot.is_finite()
            || self.spot <= 0.
            || !carry.is_finite()
            || (expiry == 0. && carry != 0.)
            || ts
                .iter()
                .zip(self.fixing_log_carries)
                .any(|(&t, &x)| t == expiry && x != carry)
        {
            return Err(ForwardStartError::InvalidInput);
        }
        Ok(n)
    }

    fn validate_model(&self, p: &HestonParams<f64>) -> Result<(), ForwardStartError> {
        let expiry = self.expiry_time;
        if expiry > 0.
            && ([p.v0, p.theta, p.kappa, p.sigma_v]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
                || !(-1.0..=1.0).contains(&p.rho))
        {
            return Err(ForwardStartError::InvalidInput);
        }
        Ok(())
    }

    fn adjustment(
        &self,
        p: &HestonParams<f64>,
        n: usize,
        stochastic: bool,
    ) -> Result<f64, ForwardStartError> {
        let ts = self.fixing_times;
        let lm = if !ts.iter().any(|&t| t > 0.) {
            0.
        } else if stochastic {
            let z = discrete_asian_log_mgf(p, Complex::one(), n, ts);
            if !z.re.is_finite() || z.im.abs() > 1e-12 || !z.im.is_finite() {
                return Err(ForwardStartError::Numerical);
            }
            z.re
        } else {
            discrete_asian_black(p, n, ts).1
        };
        if lm.is_finite() {
            Ok(lm)
        } else {
            Err(ForwardStartError::Numerical)
        }
    }

    /// Diffusion-only `log(E[G] / G_forwards)`, with `G_forwards` the geometric
    /// average of the known levels and future fixing forwards. This evaluates
    /// one real affine moment; it does not invert option prices or subtract
    /// logs of nearly equal rounded averages.
    pub fn log_mean_adjustment(&self, p: &HestonParams<f64>) -> Result<f64, ForwardStartError> {
        let n = self.validate_terms(ForwardStartIntegration::default())?;
        if self.observed_count == 0 && self.fixing_times.iter().all(|&t| t == self.expiry_time) {
            return Ok(0.);
        }
        self.validate_model(p)?;
        self.adjustment(p, n, stochastic(p, self.expiry_time))
    }

    pub fn price(
        &self,
        p: &HestonParams<f64>,
        is_call: bool,
        cfg: ForwardStartIntegration,
    ) -> Result<GeometricHestonPrice, ForwardStartError> {
        let ts = self.fixing_times;
        let expiry = self.expiry_time;
        let carry = self.terminal_log_carry;
        let strike = self.multiplier;
        let n = self.validate_terms(cfg)?;
        let df = self.discount_payment;
        let ft = level(self.spot, carry);
        if !(ft > 0. && ft.is_finite()) {
            return Err(ForwardStartError::Numerical);
        }
        let report = |price: f64, mean: f64, error: f64, evaluations: usize| {
            if !price.is_finite() || price < 0. || !(mean > 0. && mean.is_finite()) {
                return Err(ForwardStartError::Numerical);
            }
            Ok(GeometricHestonPrice {
                price,
                mean_average: mean,
                estimated_error: error,
                evaluations,
            })
        };
        if self.observed_count == 0 && ts.iter().all(|&t| t == expiry) {
            let h = if is_call { 1. - strike } else { strike - 1. };
            return report(if h > 0.0 { df * (ft * h) } else { 0.0 }, ft, 0., 0);
        }
        self.validate_model(p)?;
        let stochastic = stochastic(p, expiry);
        let lm = self.adjustment(p, n, stochastic)?;
        // Center the carries on the *terminal* forward before averaging:
        // nearly common forward growth is not additional moneyness.
        let nh = self.observed_count as f64;
        let nn = n as f64;
        let history = (-nh).mul_add(self.spot.ln(), self.observed_log_sum);
        let mut relative = (-nh).mul_add(carry, history) / nn;
        let mut correction = 0.;
        for &c in self.fixing_log_carries {
            let v = (c - carry) / nn;
            let next = relative + v;
            correction += if relative.abs() >= v.abs() {
                (relative - next) + v
            } else {
                (v - next) + relative
            };
            relative = next;
        }
        let lg = (relative + lm) + correction;
        let mean = level(ft, lg);
        if strike == 0. {
            return report(if is_call { df * ft } else { 0. }, mean, 0., 0);
        }
        let log_k = if (strike - 1.).abs() < 0.5 {
            (strike - 1.).ln_1p()
        } else {
            strike.ln()
        };
        let log_fk = ((log_k + relative) + lm) + correction;
        let ratio_diff = if lg.abs() < 0.5 && (strike - 1.).abs() < 0.5 {
            strike.mul_add(lg.exp_m1(), strike - 1.)
        } else {
            log_fk.exp_m1()
        };
        let weight = if (strike * mean).is_normal() {
            strike * mean
        } else {
            level(ft, log_fk)
        };
        let diff = if ratio_diff.abs() < 0.5 {
            ft * ratio_diff
        } else {
            weight - ft
        };
        if !diff.is_finite() || !weight.is_finite() || weight <= 0. {
            return Err(ForwardStartError::Numerical);
        }
        let intrinsic = if is_call {
            (-diff).max(0.)
        } else {
            diff.max(0.)
        };
        if expiry == 0. || (p.v0 == 0. && (p.kappa == 0. || p.theta == 0.)) {
            return report(df * intrinsic, mean, 0., 0);
        }
        let var = relative_variance(p, n, ts, expiry);
        if !var.is_finite() || var <= 0. {
            return Err(ForwardStartError::Numerical);
        }
        if !stochastic {
            let value = ql_vol::black76_with_difference(weight, ft, diff, var.sqrt(), 1., !is_call);
            return report(df * value, mean, 0., 0);
        }
        // Under the stock measure the option is on G/S_T. Before fixing h,
        // the stock density adds a unit exponent to the log-return increment.
        let (price, error, evals) = exchange_pv(
            |z| {
                let value = discrete_joint_log_mgf(p, ts, expiry, |remaining| {
                    Complex::one() - z * ((n - remaining) as f64 / nn)
                });
                value - z * lm
            },
            p.kappa == 0. || p.theta == 0.,
            var,
            weight,
            ft,
            diff,
            log_fk,
            df,
            !is_call,
            cfg,
        )?;
        report(price, mean, error, evals)
    }
}

fn stochastic(p: &HestonParams<f64>, expiry: f64) -> bool {
    expiry > 0. && p.sigma_v > 0. && !(p.v0 == 0. && (p.kappa == 0. || p.theta == 0.))
}

fn level(anchor: f64, log_return: f64) -> f64 {
    let scaled = anchor * log_return.exp();
    if scaled.is_normal() {
        scaled
    } else {
        (anchor.ln() + log_return).exp()
    }
}

// Expected quadratic variation of log(G/S_T) under the share measure.
// CIR drift remains κθ − (κ−ρσ)V, including at a zero or negative speed.
fn relative_variance(p: &HestonParams<f64>, n: usize, ts: &[f64], expiry: f64) -> f64 {
    let b = p.kappa - p.rho * p.sigma_v;
    let a = p.kappa * p.theta;
    let (mut v, mut previous, mut var) = (p.v0, 0., 0.);
    for (h, &end) in ts.iter().chain(std::iter::once(&expiry)).enumerate() {
        let dt = end - previous;
        let x = b * dt;
        let phi = decay_integral_ratio(x);
        let phi2 = if x.abs() < 1e-4 {
            0.5 - x * (1. / 6. - x / 24.)
        } else {
            (1. - phi) / x
        };
        let j = dt * (v * phi + (a * dt) * phi2);
        let w = (n - (ts.len() - h)) as f64 / n as f64;
        var += (w * w) * j;
        v = v * (-x).exp() + a * (dt * phi);
        previous = end;
    }
    var
}
