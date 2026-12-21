use crate::LevyModel;
use ql_ad::{Dual, Dual2, Real};
use ql_instruments::OptionType;
use ql_vol::black_scholes_price;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MertonJumpDiffusion<T: Real> {
    pub sigma: T,
    pub lambda_j: T,
    pub mu_j: T,
    pub delta_j: T,
}
impl<T: Real> LevyModel<T> for MertonJumpDiffusion<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        Ok(Some(beta.is_finite()))
    }
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        let passive_zero = |x: T| x.val() == 0.0 && !x.has_nonzero_derivative_lanes();
        (passive_zero(self.lambda_j) || (passive_zero(self.mu_j) && passive_zero(self.delta_j)))
            .then_some(self.sigma)
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid Merton martingale domain");
        -self.sigma * self.sigma * 0.5
            - self.lambda_j * (self.mu_j + self.delta_j * self.delta_j * 0.5).exp_m1()
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        self.char_exponent_shifted(u, T::zero())
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let q = self.delta_j * self.delta_j;
        let b2_u2 = beta * beta - u * u;
        let log_amp = beta * self.mu_j + q * b2_u2 * 0.5;
        let ang = u * (self.mu_j + q * beta);
        let e = log_amp.exp();
        // Resolve exp(log_amp) cos(ang) - 1 for small jumps.
        let jump = if log_amp.val().abs() < 0.5 && ang.val().abs() < 0.5 {
            let s = (ang * 0.5).sin();
            log_amp.exp_m1() - e * s * s * 2.
        } else {
            e * ang.cos() - 1.
        };
        let re = self.sigma * self.sigma * b2_u2 * 0.5 + self.lambda_j * jump;
        let im = self.sigma * self.sigma * u * beta + self.lambda_j * e * ang.sin();
        (re, im)
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        let om = self.martingale_compensator();
        let c1 = (r - q + om + self.lambda_j * self.mu_j) * t;
        let mu2 = self.mu_j * self.mu_j;
        let del2 = self.delta_j * self.delta_j;
        let c2 = (self.sigma * self.sigma + self.lambda_j * (mu2 + del2)) * t;
        let mu4 = mu2 * mu2;
        let del4 = del2 * del2;
        let c4 = self.lambda_j * (mu4 + mu2 * 6.0 * del2 + del4 * 3.0) * t;
        (c1, c2, c4)
    }
}
// Each summand is bounded by one. Geometric bounds on both omitted tails
// control option error under both the cash and stock-tilted Poisson laws.
fn poisson_expectation<T: Real>(
    mean: T,
    max_terms: usize,
    tail_tolerance: f64,
    payoff: impl Fn(usize) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    if !mean.all_lanes_finite() || mean.val() < 0.0 || mean.val() > (1_u64 << 52) as f64 {
        return Err("unrepresentable Poisson mean");
    }
    if max_terms == 0 {
        return Err("Poisson work budget exhausted");
    }
    let mode = mean.val().floor() as usize;
    let log_weight = if mode == 0 {
        -mean
    } else if mode < 16 {
        -mean + mean.ln() * mode as f64 - T::from_f64((2..=mode).map(|n| (n as f64).ln()).sum())
    } else {
        // Stirling's correction and the local log deviance avoid cancellation
        // between terms of order mean*ln(mean), including parameter derivatives.
        let n = mode as f64;
        let z = (mean - n) / n;
        let mut power = z * z;
        let mut deviance = -power * 0.5;
        for k in 3..=12 {
            power *= z;
            deviance += power * (if k % 2 == 0 { -1.0 } else { 1.0 }) / k as f64;
        }
        let inv = 1.0 / n;
        let inv2 = inv * inv;
        let correction = inv
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 360.0
                        + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 / 1188.0))));
        deviance * n - T::from_f64(0.5 * (std::f64::consts::TAU * n).ln() + correction)
    };
    let weight = log_weight.exp();
    let mut sum = weight * payoff(mode)?;
    let (mut lower, mut upper) = (mode, mode);
    let (mut w_lower, mut w_upper) = (weight, weight);
    let mut used = 1;
    loop {
        let lower_tail = if lower == 0 {
            0.0
        } else {
            w_lower.val() * lower as f64 / mean.val() / (1.0 - (lower - 1) as f64 / mean.val())
        };
        let upper_tail = w_upper.val() * mean.val()
            / (upper + 1) as f64
            / (1.0 - mean.val() / (upper + 2) as f64);
        // n=1,2 must be evaluated even at mean=0 to retain Dual2 intensity jets.
        if lower_tail + upper_tail <= tail_tolerance && upper >= 2 {
            return Ok(sum);
        }
        if used == max_terms {
            return Err("Poisson work budget exhausted before both tails converged");
        }
        if lower_tail > upper_tail && upper >= 2 {
            w_lower *= T::from_f64(lower as f64) / mean;
            lower -= 1;
            sum += w_lower * payoff(lower)?;
        } else {
            upper += 1;
            w_upper *= mean / upper as f64;
            sum += w_upper * payoff(upper)?;
        }
        used += 1;
    }
}

impl<T: Real> MertonJumpDiffusion<T> {
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [self.sigma, self.lambda_j, self.mu_j, self.delta_j]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || self.sigma.val() < 0.0
                || self.lambda_j.val() < 0.0
                || self.delta_j.val() < 0.0
            {
                return Err(
                    "Merton requires finite parameters and nonnegative sigma, lambda and delta",
                );
            }
            if !(self.mu_j + self.delta_j * self.delta_j * 0.5)
                .exp()
                .all_lanes_finite()
            {
                return Err("unrepresentable Merton stock moment");
            }
            Ok(())
        })
    }

    /// `max_terms` is a work budget for each centered Poisson expectation, not
    /// an upper jump count. Panics on invalid inputs or insufficient tail budget.
    #[allow(clippy::too_many_arguments)]
    pub fn merton_series_price(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        kind: OptionType,
        max_terms: usize,
    ) -> T {
        self.try_merton_series_price(spot, strike, rate, div, expiry, kind, max_terms)
            .expect("Merton series failed")
    }

    /// Generic compatibility API: zero-variance ATM jets retain the legacy
    /// diffusion-only convention. Use the concrete checked methods below for
    /// jump-volatility activity detection or an explicitly declared right ray.
    #[allow(clippy::too_many_arguments)]
    pub fn try_merton_series_price(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        kind: OptionType,
        max_terms: usize,
    ) -> Result<T, &'static str> {
        let sign = if kind.is_call() { 1.0 } else { -1.0 };
        self.series_price_with_boundary(
            spot,
            strike,
            rate,
            div,
            expiry,
            kind,
            max_terms,
            2e-15,
            |_, stock| {
                let d = self.sigma * expiry.sqrt() * if stock { 0.5 } else { -0.5 };
                Ok((d * sign).norm_cdf())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn series_price_with_boundary(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        kind: OptionType,
        max_terms: usize,
        tail_tolerance: f64,
        boundary_probability: impl Fn(usize, bool) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_martingale_domain()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err("invalid Merton option inputs");
            }
            if expiry.val() == 0.0 {
                let intrinsic = crate::intrinsic_value(spot, strike, kind);
                if !intrinsic.all_lanes_finite() {
                    return Err("non-finite Merton option price");
                }
                return Ok(intrinsic);
            }
            let log_moment = self.mu_j + self.delta_j * self.delta_j * 0.5;
            let jump_moment = log_moment.exp();
            let mean = self.lambda_j * expiry;
            let variance = self.sigma * self.sigma * expiry;
            let log_drift = (rate - div - self.lambda_j * log_moment.exp_m1()) * expiry;
            let log_forward = (spot / strike).ln() + log_drift;
            let sign = if kind.is_call() { 1.0 } else { -1.0 };
            let probability = |n: usize, stock: bool| {
                let var = variance + self.delta_j * self.delta_j * n as f64;
                let log_mean = log_forward - variance * 0.5 + self.mu_j * n as f64;
                if var.val() == 0.0 {
                    if log_mean.val() == 0.0
                        || (spot * (log_drift + self.mu_j * n as f64).exp()).val() == strike.val()
                    {
                        boundary_probability(n, stock)
                    } else if sign * log_mean.val() > 0.0 {
                        Ok(T::one())
                    } else {
                        Ok(T::zero())
                    }
                } else {
                    let st = var.sqrt();
                    let d = log_mean / st + if stock { st } else { T::zero() };
                    Ok((d * sign).norm_cdf())
                }
            };
            // w_n exp((r_n-r)T) equals the stock-tilted weight. Summing the two
            // bounded CDF legs separately avoids 0*infinity in that adjustment.
            let cash =
                poisson_expectation(mean, max_terms, tail_tolerance, |n| probability(n, false))?;
            let stock = poisson_expectation(mean * jump_moment, max_terms, tail_tolerance, |n| {
                probability(n, true)
            })?;
            let price = (spot * (-div * expiry).exp() * stock
                - strike * (-rate * expiry).exp() * cash)
                * sign;
            if !price.all_lanes_finite() {
                return Err("non-finite Merton option price");
            }
            Ok(price)
        })
    }
}

fn merton_has_jet<const N: usize>(x: Dual2<N>, second_order: bool) -> bool {
    x.d1.iter().any(|d| *d != 0.0) || (second_order && x.d2.iter().flatten().any(|d| *d != 0.0))
}

// One lane-aware adapter; both concrete AD APIs and the declared scalar ray
// share the generic centered cash/stock Poisson expectations above.
#[allow(clippy::too_many_arguments)]
fn checked_merton_boundary<const N: usize>(
    model: &MertonJumpDiffusion<Dual2<N>>,
    spot: Dual2<N>,
    strike: Dual2<N>,
    rate: Dual2<N>,
    div: Dual2<N>,
    expiry: Dual2<N>,
    kind: OptionType,
    max_terms: usize,
    second_order: bool,
    ray: Option<[f64; 2]>,
) -> Result<Dual2<N>, &'static str> {
    let finite_jet = |x: Dual2<N>| {
        x.d1.iter().all(|d| d.is_finite())
            && (!second_order || x.d2.iter().flatten().all(|d| d.is_finite()))
    };
    if [
        model.sigma,
        model.delta_j,
        model.mu_j,
        model.lambda_j,
        spot,
        strike,
        rate,
        div,
        expiry,
    ]
    .into_iter()
    .any(|x| !finite_jet(x))
    {
        return Err("Merton requires finite derivative lanes");
    }
    for v in [model.sigma, model.delta_j] {
        if v.val == 0.0 && v.d1.iter().any(|d| *d < 0.0) {
            return Err("zero-volatility jets must point into the nonnegative right domain");
        }
    }
    if expiry.val == 0.0
        && (merton_has_jet(expiry, second_order)
            || (spot.val == strike.val && merton_has_jet(spot - strike, second_order)))
    {
        return Err("zero-expiry Merton time/moneyness jets are not identified");
    }
    let sigma_active = merton_has_jet(model.sigma, second_order);
    let delta_active = merton_has_jet(model.delta_j, second_order);
    let sign = if kind.is_call() { 1.0 } else { -1.0 };
    // Origin jet coefficients carry jump-count factors; retain a few more
    // tail terms there without changing the interior/legacy stopping rule.
    let tail_tolerance = if model.sigma.val == 0.0 && model.delta_j.val == 0.0 {
        2e-18
    } else {
        2e-15
    };
    let result = model.series_price_with_boundary(
        spot,
        strike,
        rate,
        div,
        expiry,
        kind,
        max_terms,
        tail_tolerance,
        |n, stock| {
            if model.sigma.val == 0.0
                && model.delta_j.val == 0.0
                && sigma_active
                && delta_active
                && ray.is_none()
            {
                return Err(
                    "joint sigma/delta jets at zero variance do not exist; declare a right ray",
                );
            }
            // Remove only the zero jump-volatility activity from the base
            // forward. Its compensator starts at order delta^2 and is handled
            // below, not misclassified as an independent moneyness direction.
            let base_delta = if model.delta_j.val == 0.0 {
                Dual2::zero()
            } else {
                model.delta_j
            };
            let moment = (model.mu_j + base_delta * base_delta * 0.5).exp();
            let drift =
                (rate - div - model.lambda_j * (moment - 1.0)) * expiry + model.mu_j * n as f64;
            if merton_has_jet(spot * drift.exp() - strike, second_order) {
                return Err(
                    "zero-variance Merton jets require fixed conditional forward moneyness",
                );
            }
            let d = if let Some([sigma_dot, delta_dot]) = ray {
                let speed = (expiry * (sigma_dot * sigma_dot)
                    + Dual2::from_value(n as f64 * delta_dot * delta_dot))
                .sqrt();
                if speed.val == 0.0 {
                    // n=0 on a pure jump-volatility ray: the compensator
                    // moves the forward BELOW strike, not along a half hinge.
                    return Ok(Dual2::from_value(if kind.is_call() { 0.0 } else { 1.0 }));
                }
                let h = if sigma_dot > 0.0 {
                    model.sigma / sigma_dot
                } else {
                    model.delta_j / delta_dot
                };
                let shift = -(model.lambda_j * moment * expiry * (delta_dot * delta_dot)
                    + expiry * (sigma_dot * sigma_dot))
                    * 0.5;
                h * (shift / speed + if stock { speed } else { Dual2::zero() })
            } else if delta_active && model.sigma.val == 0.0 && !sigma_active {
                if n == 0 {
                    return Ok(Dual2::from_value(if kind.is_call() { 0.0 } else { 1.0 }));
                }
                let sqrt_n = (n as f64).sqrt();
                model.delta_j
                    * (-model.lambda_j * moment * expiry / (2.0 * sqrt_n)
                        + if stock {
                            Dual2::from_value(sqrt_n)
                        } else {
                            Dual2::zero()
                        })
            } else {
                model.sigma * expiry.sqrt() * if stock { 0.5 } else { -0.5 }
            };
            Ok((d * sign).norm_cdf())
        },
    )?;
    if !finite_jet(result) {
        return Err("non-finite Merton option derivatives");
    }
    Ok(result)
}

impl<const N: usize> MertonJumpDiffusion<Dual2<N>> {
    /// Checked fixed-conditional-forward right jets at zero variance. Supports
    /// one active volatility component with other smooth parameter lanes;
    /// rejects joint sigma/delta Hessians and independent moneyness kinks.
    #[allow(clippy::too_many_arguments)]
    pub fn try_merton_series_price_dual2(
        &self,
        spot: Dual2<N>,
        strike: Dual2<N>,
        rate: Dual2<N>,
        div: Dual2<N>,
        expiry: Dual2<N>,
        kind: OptionType,
        max_terms: usize,
    ) -> Result<Dual2<N>, &'static str> {
        checked_merton_boundary(
            self, spot, strike, rate, div, expiry, kind, max_terms, true, None,
        )
    }
}

impl<const N: usize> MertonJumpDiffusion<Dual<N>> {
    /// First-order counterpart of [`MertonJumpDiffusion::try_merton_series_price_dual2`].
    #[allow(clippy::too_many_arguments)]
    pub fn try_merton_series_price_dual(
        &self,
        spot: Dual<N>,
        strike: Dual<N>,
        rate: Dual<N>,
        div: Dual<N>,
        expiry: Dual<N>,
        kind: OptionType,
        max_terms: usize,
    ) -> Result<Dual<N>, &'static str> {
        let [
            sigma,
            lambda_j,
            mu_j,
            delta_j,
            spot,
            strike,
            rate,
            div,
            expiry,
        ] = [
            self.sigma,
            self.lambda_j,
            self.mu_j,
            self.delta_j,
            spot,
            strike,
            rate,
            div,
            expiry,
        ]
        .map(|x| Dual2 {
            val: x.val,
            d1: x.d,
            d2: [[0.0; N]; N],
        });
        let model = MertonJumpDiffusion {
            sigma,
            lambda_j,
            mu_j,
            delta_j,
        };
        let result = checked_merton_boundary(
            &model, spot, strike, rate, div, expiry, kind, max_terms, false, None,
        )?;
        Ok(Dual {
            val: result.val,
            d: result.d1,
        })
    }
}

impl MertonJumpDiffusion<f64> {
    /// Price and first/second RIGHT derivatives along the straight ray
    /// (sigma, delta) = h * volatility_direction, h >= 0, at (0, 0).
    /// This directional result is not a joint volatility gradient/Hessian.
    #[allow(clippy::too_many_arguments)]
    pub fn try_merton_series_price_right_ray(
        &self,
        spot: f64,
        strike: f64,
        rate: f64,
        div: f64,
        expiry: f64,
        kind: OptionType,
        max_terms: usize,
        volatility_direction: [f64; 2],
    ) -> Result<Dual2<1>, &'static str> {
        if self.sigma != 0.0
            || self.delta_j != 0.0
            || volatility_direction
                .iter()
                .any(|d| !d.is_finite() || *d < 0.0)
            || volatility_direction == [0.0; 2]
        {
            return Err(
                "Merton right ray requires zero volatilities and a nonzero nonnegative direction",
            );
        }
        let model = MertonJumpDiffusion {
            sigma: Dual2::variable(0.0, 0) * volatility_direction[0],
            delta_j: Dual2::variable(0.0, 0) * volatility_direction[1],
            lambda_j: Dual2::from_value(self.lambda_j),
            mu_j: Dual2::from_value(self.mu_j),
        };
        checked_merton_boundary(
            &model,
            Dual2::from_value(spot),
            Dual2::from_value(strike),
            Dual2::from_value(rate),
            Dual2::from_value(div),
            Dual2::from_value(expiry),
            kind,
            max_terms,
            true,
            Some(volatility_direction),
        )
    }
}

/// Free-function spelling convenient for benchmark and scripting callers.
#[allow(clippy::too_many_arguments)]
pub fn merton_series_price<T: Real>(
    model: &MertonJumpDiffusion<T>,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    max_terms: usize,
) -> T {
    model.merton_series_price(
        spot,
        strike,
        rate,
        div_yield,
        expiry,
        option_type,
        max_terms,
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContTankovBatesSvjPideSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub maturity: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
    pub jump_intensity_lambda: T,
    pub jump_mean_mu_j: T,
    pub jump_std_sigma_j: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContTankovBatesSvjPideReport<T: Real = f64> {
    pub martingale_jump_compensator_omega: T,
    pub cumulant_c1_mean: T,
    pub cumulant_c2_variance: T,
    pub cumulant_c3_skewness_term: T,
    pub cumulant_c4_excess_kurtosis_term: T,
    pub bates_svj_call_price: T,
    pub bates_svj_put_price: T,
    pub pure_heston_no_jump_call_price: T,
    pub jump_wing_convexity_uplift: T,
    pub put_call_parity_abs_error: T,
}

#[derive(Clone, Copy)]
struct Cx<T: Real> {
    re: T,
    im: T,
}
impl<T: Real> Cx<T> {
    fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn div(self, o: Self) -> Self {
        let scale = o.re.val().abs().max(o.im.val().abs());
        let (x, y) = (o.re / scale, o.im / scale);
        let den = x * x + y * y;
        let (a, b) = (self.re / scale, self.im / scale);
        Self::new((a * x + b * y) / den, (b * x - a * y) / den)
    }
    fn scale(self, x: T) -> Self {
        Self::new(self.re * x, self.im * x)
    }
    fn exp(self) -> Self {
        let e = self.re.exp();
        Self::new(e * self.im.cos(), e * self.im.sin())
    }
    fn ln(self) -> Self {
        let scale = self.re.val().abs().max(self.im.val().abs());
        let x = self.re / scale;
        let y = self.im / scale;
        let mag = (x * x + y * y).ln() * 0.5 + scale.ln();
        let arg = if self.re.val().abs() >= self.im.val().abs() {
            let a = (self.im / self.re).atan();
            if self.re.val().is_sign_negative() {
                a + std::f64::consts::PI.copysign(self.im.val())
            } else {
                a
            }
        } else {
            T::from_f64(std::f64::consts::FRAC_PI_2.copysign(self.im.val()))
                - (self.re / self.im).atan()
        };
        Self::new(mag, arg)
    }
    fn sqrt(self) -> Self {
        let r = (self.re * self.re + self.im * self.im).sqrt();
        if r.val() == 0.0 {
            return Self::new(T::zero(), T::zero());
        }
        if self.re.val() >= 0.0 {
            let a = ((r + self.re) * T::from_f64(0.5)).sqrt();
            let b = self.im / (a * T::from_f64(2.0));
            Self::new(a, b)
        } else {
            let b_mag = ((r - self.re) * T::from_f64(0.5)).sqrt();
            let b = if self.im.val() >= 0.0 { b_mag } else { -b_mag };
            let a = self.im / (b * T::from_f64(2.0));
            Self::new(a, b)
        }
    }
}

#[derive(Clone, Copy)]
struct BatesInvariants<T: Real> {
    t: T,
    kappa: T,
    sigv: T,
    sigv_sq: T,
    half_sigj2: T,
    rate_minus_div: T,
    jump_exp: T,
}

/// Pure Heston log-return characteristic function $\mathbb{E}[e^{i z \ln(S_T / S_0)}]$
/// evaluated via the cancellation-free Andersen–Lake log-factor $A(t) = 1 + (k_u - d)\frac{1 - e^{-d t}}{2 d}$
/// with continuous Lord–Kahl phase unwrapping along increasing contour nodes $z = u - i/2$.
fn bates_heston_cf_unwrapped<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
    inv: &BatesInvariants<T>,
    drift_x: T,
    z: Cx<T>,
    prev_arg: &mut f64,
) -> Cx<T> {
    let t = inv.t;
    let kappa = inv.kappa;
    let sigv = inv.sigv;
    let sigv_sq = inv.sigv_sq;
    let one = Cx::new(T::one(), T::zero());
    let iu = Cx::new(-z.im, z.re);
    let forcing = iu.add(z.mul(z));
    let ku = Cx::new(kappa, T::zero()).sub(iu.scale(s.rho * sigv));
    let d_sq = ku.mul(ku).add(forcing.scale(sigv_sq));

    let half_t = t * T::from_f64(0.5);
    let ku_t_mag = ku.re.val().hypot(ku.im.val()) * t.val();
    let w_sq = d_sq.scale(t * t);
    let w_sq_mag = w_sq.re.val().hypot(w_sq.im.val());

    if w_sq_mag <= 0.25 && ku_t_mag <= 0.5 {
        // Small |d*t| and |k_u*t|: even-function series directly in d^2 avoids sqrt(0)
        // derivative singularities and sigma_v^-2 cancellation when kappa, sigma_v -> 0.
        let a = d_sq.scale(half_t * half_t);
        let b = ku.mul(ku).scale(half_t * half_t);
        let k_half = ku.scale(half_t);

        const INV_FACT: [f64; 18] = [
            1.0,
            1.0,
            1.0 / 2.0,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5040.0,
            1.0 / 40320.0,
            1.0 / 362880.0,
            1.0 / 3628800.0,
            1.0 / 39916800.0,
            1.0 / 479001600.0,
            1.0 / 6227020800.0,
            1.0 / 87178291200.0,
            1.0 / 1307674368000.0,
            1.0 / 20922789888000.0,
            1.0 / 355687428096000.0,
        ];

        let mut cosh_dt2 = one;
        let mut sinh_over_d = one;
        let mut a_pow = one;
        for n in 1..=8 {
            a_pow = a_pow.mul(a);
            cosh_dt2 = cosh_dt2.add(a_pow.scale(T::from_f64(INV_FACT[2 * n])));
            sinh_over_d = sinh_over_d.add(a_pow.scale(T::from_f64(INV_FACT[2 * n + 1])));
        }
        sinh_over_d = sinh_over_d.scale(half_t);
        let m_fac = cosh_dt2.add(ku.mul(sinh_over_d));
        let big_d = forcing.scale(T::from_f64(-1.0)).mul(sinh_over_d).div(m_fac);

        let mut q_n = one;
        let mut b_pow = one;
        let mut p_sum = Cx::new(T::zero(), T::zero());
        for n in 1..=8 {
            if n > 1 {
                b_pow = b_pow.mul(b);
                q_n = a.mul(q_n).add(b_pow);
            }
            let coeff = Cx::new(T::from_f64(INV_FACT[2 * n]), T::zero())
                .add(k_half.scale(T::from_f64(INV_FACT[2 * n + 1])));
            p_sum = p_sum.add(q_n.mul(coeff));
        }
        let p_fac = k_half
            .scale(T::from_f64(-1.0))
            .exp()
            .mul(p_sum)
            .scale(half_t * half_t);
        let eta = forcing.mul(p_fac).scale(sigv_sq);
        let mut log1p_over_eta = Cx::new(T::from_f64(1.0 / 13.0), T::zero());
        for k in (1..=12).rev() {
            let term = if k % 2 == 1 {
                1.0 / k as f64
            } else {
                -1.0 / k as f64
            };
            log1p_over_eta = Cx::new(T::from_f64(term), T::zero()).add(eta.mul(log1p_over_eta));
        }
        let c_heston = forcing
            .mul(p_fac)
            .mul(log1p_over_eta)
            .scale(T::from_f64(-2.0) * kappa * s.theta);

        let dr = d_sq.re.val();
        let di = d_sq.im.val();
        let r_mag = dr.hypot(di);
        let (d_re, d_im) = if r_mag == 0.0 {
            (0.0, 0.0)
        } else if dr >= 0.0 {
            let a_r = (0.5 * (r_mag + dr)).sqrt();
            (a_r, di / (2.0 * a_r))
        } else {
            let b_r = (0.5 * (r_mag - dr)).sqrt().copysign(di);
            (di / (2.0 * b_r), b_r)
        };
        let ht = half_t.val();
        let e_mag = (-d_re * ht).exp();
        let (e_sin, e_cos) = (-d_im * ht).sin_cos();
        let (er, ei) = (e_mag * e_cos, e_mag * e_sin);
        let mr = m_fac.re.val();
        let mi = m_fac.im.val();
        let ar = er * mr - ei * mi;
        let ai = er * mi + ei * mr;
        let raw_arg = ai.atan2(ar);
        let k_wind = ((*prev_arg - raw_arg) / std::f64::consts::TAU).round();
        *prev_arg = raw_arg + k_wind * std::f64::consts::TAU;

        return iu.scale(drift_x).add(c_heston).add(big_d.scale(s.v0)).exp();
    }

    let d = d_sq.sqrt();
    let w = d.scale(t);
    let w_mag = w.re.val().hypot(w.im.val());
    let (phi1, phi2) = if w_mag < 0.05 {
        let mut p1 = Cx::new(T::from_f64(-1.0 / 3628800.0), T::zero());
        for (sign, inv_f) in [
            (1.0, 1.0 / 362880.0),
            (-1.0, 1.0 / 40320.0),
            (1.0, 1.0 / 5040.0),
            (-1.0, 1.0 / 720.0),
            (1.0, 1.0 / 120.0),
            (-1.0, 1.0 / 24.0),
            (1.0, 1.0 / 6.0),
            (-1.0, 0.5),
            (1.0, 1.0),
        ] {
            p1 = Cx::new(T::from_f64(sign * inv_f), T::zero()).add(w.mul(p1));
        }
        let mut p2 = Cx::new(T::from_f64(-1.0 / 39916800.0), T::zero());
        for (sign, inv_f) in [
            (1.0, 1.0 / 3628800.0),
            (-1.0, 1.0 / 362880.0),
            (1.0, 1.0 / 40320.0),
            (-1.0, 1.0 / 5040.0),
            (1.0, 1.0 / 720.0),
            (-1.0, 1.0 / 120.0),
            (1.0, 1.0 / 24.0),
            (-1.0, 1.0 / 6.0),
            (1.0, 0.5),
        ] {
            p2 = Cx::new(T::from_f64(sign * inv_f), T::zero()).add(w.mul(p2));
        }
        (p1, p2)
    } else {
        let ed = w.scale(T::from_f64(-1.0)).exp();
        let p1 = one.sub(ed).div(w);
        let p2 = one.sub(p1).div(w);
        (p1, p2)
    };

    let q = phi1.scale(half_t);
    let t_minus_2q = w.mul(phi2).scale(t);
    let (ku_minus_d, r_scaled) = if ku.re.val() >= 0.0 {
        let r_s = forcing.scale(T::from_f64(-1.0)).div(ku.add(d));
        (r_s.scale(sigv_sq), r_s)
    } else {
        let kmd = ku.sub(d);
        (kmd, kmd.scale(T::one() / sigv_sq))
    };

    let xi = ku_minus_d.mul(q);
    let a_fac = one.add(xi);
    let ln_a_raw = a_fac.ln();
    let k_wind = ((*prev_arg - ln_a_raw.im.val()) / std::f64::consts::TAU).round();
    let unwrapped_arg = ln_a_raw.im + T::from_f64(k_wind * std::f64::consts::TAU);
    *prev_arg = unwrapped_arg.val();

    let c_heston = if xi.re.val().hypot(xi.im.val()) < 0.05 && k_wind == 0.0 {
        // Cancellation-free series for (2/sigma_v^2) * (xi - ln(1 + xi)).
        let mut s_log = Cx::new(T::from_f64(1.0 / 12.0), T::zero());
        for k in (2..=11).rev() {
            let term = if k % 2 == 0 {
                1.0 / k as f64
            } else {
                -1.0 / k as f64
            };
            s_log = Cx::new(T::from_f64(term), T::zero()).add(xi.mul(s_log));
        }
        let rq = r_scaled.mul(q);
        let log_diff_scaled = rq.mul(rq).mul(s_log).scale(sigv_sq * T::from_f64(2.0));
        r_scaled
            .mul(t_minus_2q)
            .add(log_diff_scaled)
            .scale(kappa * s.theta)
    } else {
        let c_log = Cx::new(ln_a_raw.re, unwrapped_arg);
        ku_minus_d
            .scale(t)
            .sub(c_log.scale(T::from_f64(2.0)))
            .scale(kappa * s.theta / sigv_sq)
    };
    let big_d = forcing.scale(T::from_f64(-1.0)).mul(q).div(a_fac);
    iu.scale(drift_x).add(c_heston).add(big_d.scale(s.v0)).exp()
}

#[derive(Clone, Copy)]
struct TruncPoly4<T: Real> {
    c: [T; 5],
}

impl<T: Real> TruncPoly4<T> {
    fn zero() -> Self {
        Self { c: [T::zero(); 5] }
    }
    fn one() -> Self {
        let mut out = Self::zero();
        out.c[0] = T::one();
        out
    }
    fn constant(x: T) -> Self {
        let mut out = Self::zero();
        out.c[0] = x;
        out
    }
    fn variable() -> Self {
        let mut out = Self::zero();
        out.c[1] = T::one();
        out
    }
    fn add(self, rhs: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] + rhs.c[i]),
        }
    }
    fn sub(self, rhs: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] - rhs.c[i]),
        }
    }
    fn scale(self, x: T) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] * x),
        }
    }
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::zero();
        for i in 0..=4 {
            for j in 0..=4 - i {
                out.c[i + j] += self.c[i] * rhs.c[j];
            }
        }
        out
    }
    fn div(self, rhs: Self) -> Self {
        // The closed form is only used with a nonzero constant denominator.
        // Recursing on coefficients avoids a generic Newton iteration and is
        // exact in the quotient algebra T[[z]]/(z^5).
        let mut out = Self::zero();
        for n in 0..=4 {
            let mut v = self.c[n];
            for j in 1..=n {
                v -= rhs.c[j] * out.c[n - j];
            }
            out.c[n] = v / rhs.c[0];
        }
        out
    }
    fn exp_nilpotent(self) -> Self {
        // This helper is called only for a polynomial with zero constant.
        let mut out = Self::one();
        let mut power = Self::one();
        let mut fact = 1.0;
        for n in 1..=4 {
            power = power.mul(self);
            fact *= n as f64;
            out = out.add(power.scale(T::from_f64(1.0 / fact)));
        }
        out
    }
}

fn bates_heston_rk4_cumulants<T: Real>(s: &ContTankovBatesSvjPideSpec<T>, steps: usize) -> [T; 4] {
    let rhs = |state: [T; 8]| {
        let mut out = [T::zero(); 8];
        for n in 0..4 {
            out[n] = -s.kappa * state[n];
            if n == 0 {
                out[n] -= T::from_f64(0.5);
            }
            if n == 1 {
                out[n] += T::from_f64(0.5);
            }
            if n > 0 {
                out[n] += s.rho * s.sigma_v * state[n - 1];
                for j in 0..n {
                    out[n] += s.sigma_v * s.sigma_v * state[j] * state[n - 1 - j] * 0.5;
                }
            }
            out[n + 4] = s.kappa * s.theta * state[n];
        }
        out
    };
    let dt = s.maturity / steps as f64;
    let mut state = [T::zero(); 8];
    let mut compensation = [T::zero(); 8];
    for _ in 0..steps {
        let a = rhs(state);
        let b = rhs(std::array::from_fn(|i| state[i] + dt * a[i] * 0.5));
        let c = rhs(std::array::from_fn(|i| state[i] + dt * b[i] * 0.5));
        let d = rhs(std::array::from_fn(|i| state[i] + dt * c[i]));
        for i in 0..8 {
            // Keep accumulated roundoff below the Richardson tolerance.
            let increment = dt * (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]) / 6.0 - compensation[i];
            let next = state[i] + increment;
            compensation[i] = (next - state[i]) - increment;
            state[i] = next;
        }
    }
    std::array::from_fn::<_, 4, _>(|i| (state[i + 4] + s.v0 * state[i]) * [1.0, 2.0, 6.0, 24.0][i])
}

// Evaluate well-conditioned mean reversion directly in T[[z]]/(z^5),
// without sigma_v² division or complex sqrt/log.
fn bates_heston_log_cumulants<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
) -> Result<[T; 4], &'static str> {
    if !s.maturity.all_lanes_finite()
        || s.maturity.val() < 0.0
        || !s.kappa.all_lanes_finite()
        || s.kappa.val() < 0.0
        || !s.theta.all_lanes_finite()
        || s.theta.val() < 0.0
        || !s.v0.all_lanes_finite()
        || s.v0.val() < 0.0
        || !s.sigma_v.all_lanes_finite()
        || s.sigma_v.val() < 0.0
        || !s.rho.all_lanes_finite()
        || s.rho.val().abs() > 1.0
    {
        return Err("invalid Bates cumulant inputs");
    }
    if s.maturity.val() == 0.0 {
        return Ok([T::zero(); 4]);
    }
    let scale = s.kappa.val() * s.maturity.val();
    if !scale.is_finite() || scale > 512.0 {
        return Err("Bates cumulant time scale too large");
    }
    let integrate = |steps| bates_heston_rk4_cumulants(s, steps);
    if scale <= 1e-2 || s.kappa.val() <= 1e-3 {
        // Refine the RK4 pair until both the raw difference and the
        // Richardson correction meet the strict scaled tolerance.
        let mut coarse = integrate(16);
        let mut fine = integrate(32);
        let mut steps = 32usize;
        loop {
            let out = std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 15.0);
            if out.iter().all(|x| x.all_lanes_finite())
                && (0..4).all(|i| {
                    let difference = fine[i].val() - coarse[i].val();
                    let tolerance = 1e-15 * (1.0 + out[i].val().abs());
                    difference.abs() < tolerance && (difference / 15.0).abs() < tolerance
                })
            {
                return Ok(out);
            }
            if fine.iter().any(|x| !x.all_lanes_finite())
                || coarse.iter().any(|x| !x.all_lanes_finite())
            {
                return Err("non-finite Bates cumulants");
            }
            coarse = fine;
            steps *= 2;
            if steps > 32_768 {
                return Err("Bates cumulants did not converge");
            }
            fine = integrate(steps);
        }
    }

    let z = TruncPoly4::<T>::variable();
    let kappa = s.kappa;
    let sigma = s.sigma_v;
    let k = TruncPoly4::constant(kappa).sub(z.scale(s.rho * sigma));
    let kappa_sq = kappa * kappa;
    let c1 = (sigma * sigma - T::from_f64(2.0) * kappa * s.rho * sigma) / kappa_sq;
    let c2 = sigma * sigma * (s.rho * s.rho - T::one()) / kappa_sq;
    let x = z.scale(c1).add(z.mul(z).scale(c2));
    let x2 = x.mul(x);
    let x3 = x2.mul(x);
    let x4 = x3.mul(x);
    let d = TruncPoly4::one()
        .add(x.scale(T::from_f64(0.5)))
        .sub(x2.scale(T::from_f64(0.125)))
        .add(x3.scale(T::from_f64(0.0625)))
        .sub(x4.scale(T::from_f64(5.0 / 128.0)))
        .scale(kappa);
    let numer = z.mul(z).sub(z);
    let kd = k.add(d);
    let delta = numer.div(kd);
    let g_tilde = delta.div(kd);
    let g = g_tilde.scale(sigma * sigma);
    let d_minus_k = d.sub(TruncPoly4::constant(kappa));
    let w = d_minus_k.scale(-s.maturity);
    let ed0 = (-kappa * s.maturity).exp();
    let ed = w.exp_nilpotent().scale(ed0);
    let one = TruncPoly4::one();
    let one_minus_ed = one.sub(ed);
    let big_d = delta.mul(one_minus_ed).div(one.sub(g.mul(ed)));
    let q_tilde = g_tilde.mul(one_minus_ed).div(one.sub(g));
    let q2 = q_tilde.mul(q_tilde);
    let q3 = q2.mul(q_tilde);
    let q4 = q3.mul(q_tilde);
    let sig2 = sigma * sigma;
    let sig4 = sig2 * sig2;
    let sig6 = sig4 * sig2;
    let a = delta
        .scale(s.maturity)
        .sub(q_tilde.scale(T::from_f64(2.0)))
        .add(q2.scale(sigma * sigma))
        .sub(q3.scale(T::from_f64(2.0 / 3.0) * sig4))
        .add(q4.scale(T::from_f64(0.5) * sig6))
        .scale(kappa * s.theta);
    let log_k = a.add(big_d.scale(s.v0));
    let out = std::array::from_fn(|i| log_k.c[i + 1] * [1.0, 2.0, 6.0, 24.0][i]);
    if out.iter().all(|x| x.all_lanes_finite()) {
        Ok(out)
    } else {
        Err("non-finite Bates cumulants")
    }
}

pub fn try_evaluate_cont_tankov_bates_svj_characteristic_and_pide<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
) -> Result<ContTankovBatesSvjPideReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![
            s.maturity,
            s.v0,
            s.kappa,
            s.theta,
            s.sigma_v,
            s.jump_intensity_lambda,
            s.jump_std_sigma_j,
        ]
        .iter()
        .all(|x| x.all_lanes_finite() && x.val() >= 0.0)
            || ![s.spot, s.strike]
                .iter()
                .all(|x| x.all_lanes_finite() && x.val() > 0.0)
            || ![s.risk_free_rate, s.dividend_yield, s.jump_mean_mu_j]
                .iter()
                .all(|x| x.all_lanes_finite())
            || !s.rho.all_lanes_finite()
            || !(-1.0..=1.0).contains(&s.rho.val())
        {
            return Err("invalid Bates inputs");
        }
        if !(s.jump_mean_mu_j + s.jump_std_sigma_j * s.jump_std_sigma_j * T::from_f64(0.5))
            .exp()
            .all_lanes_finite()
        {
            return Err("unrepresentable Bates jump moment");
        }
        let heston_cumulants = bates_heston_log_cumulants(s)?;
        let t = s.maturity;
        let kappa = s.kappa;
        let sigv = s.sigma_v;
        let bates_inv = BatesInvariants {
            t,
            kappa,
            sigv,
            sigv_sq: sigv * sigv,
            half_sigj2: T::from_f64(0.5) * s.jump_std_sigma_j * s.jump_std_sigma_j,
            rate_minus_div: s.risk_free_rate - s.dividend_yield,
            jump_exp: (s.jump_mean_mu_j
                + s.jump_std_sigma_j * s.jump_std_sigma_j * T::from_f64(0.5))
            .exp(),
        };
        const X: [f64; 16] = [
            -0.9894009349916499,
            -0.9445750230732326,
            -0.8656312023878318,
            -0.755404408355003,
            -0.6178762444026438,
            -0.45801677765722737,
            -0.2816035507792589,
            -0.09501250983763744,
            0.09501250983763744,
            0.2816035507792589,
            0.45801677765722737,
            0.6178762444026438,
            0.755404408355003,
            0.8656312023878318,
            0.9445750230732326,
            0.9894009349916499,
        ];
        const W: [f64; 16] = [
            0.027152459411754096,
            0.062253523938647894,
            0.09515851168249279,
            0.12462897125553388,
            0.14959598881657674,
            0.16915651939500254,
            0.18260341504492358,
            0.1894506104550685,
            0.1894506104550685,
            0.18260341504492358,
            0.16915651939500254,
            0.14959598881657674,
            0.12462897125553388,
            0.09515851168249279,
            0.062253523938647894,
            0.027152459411754096,
        ];
        let disc_s = s.spot * (-s.dividend_yield * t).exp();
        let disc_k = s.strike * (-s.risk_free_rate * t).exp();
        if t.val() == 0.0 {
            let call = (s.spot - s.strike).max_val(T::zero());
            let put = (s.strike - s.spot).max_val(T::zero());
            return Ok(ContTankovBatesSvjPideReport {
                martingale_jump_compensator_omega: T::zero(),
                cumulant_c1_mean: T::zero(),
                cumulant_c2_variance: T::zero(),
                cumulant_c3_skewness_term: T::zero(),
                cumulant_c4_excess_kurtosis_term: T::zero(),
                bates_svj_call_price: call,
                bates_svj_put_price: put,
                pure_heston_no_jump_call_price: call,
                jump_wing_convexity_uplift: T::zero(),
                put_call_parity_abs_error: T::zero(),
            });
        }
        let omega = s.jump_intensity_lambda * bates_inv.jump_exp - s.jump_intensity_lambda;
        let c1 = heston_cumulants[0]
            + (s.risk_free_rate - s.dividend_yield - omega) * t
            + s.jump_intensity_lambda * s.jump_mean_mu_j * t;
        let c2 = heston_cumulants[1]
            + s.jump_intensity_lambda
                * (s.jump_std_sigma_j * s.jump_std_sigma_j + s.jump_mean_mu_j * s.jump_mean_mu_j)
                * t;
        let mu2 = s.jump_mean_mu_j * s.jump_mean_mu_j;
        let mu3 = mu2 * s.jump_mean_mu_j;
        let mu4 = mu2 * mu2;
        let del2 = s.jump_std_sigma_j * s.jump_std_sigma_j;
        let del4 = del2 * del2;
        let c3 = heston_cumulants[2]
            + s.jump_intensity_lambda * (mu3 + T::from_f64(3.0) * s.jump_mean_mu_j * del2) * t;
        let c4 = heston_cumulants[3]
            + s.jump_intensity_lambda
                * (mu4 + T::from_f64(6.0) * mu2 * del2 + T::from_f64(3.0) * del4)
                * t;

        let call_lb = (disc_s - disc_k).max_val(T::zero());
        let (call, pure_call) = if s.v0.val() == 0.0
            && s.theta.val() == 0.0
            && !s.v0.has_nonzero_derivative_lanes()
            && !s.theta.has_nonzero_derivative_lanes()
        {
            let merton = MertonJumpDiffusion {
                sigma: T::zero(),
                lambda_j: s.jump_intensity_lambda,
                mu_j: s.jump_mean_mu_j,
                delta_j: s.jump_std_sigma_j,
            };
            let call = merton
                .try_merton_series_price(
                    s.spot,
                    s.strike,
                    s.risk_free_rate,
                    s.dividend_yield,
                    t,
                    OptionType::Call,
                    16_384,
                )?
                .max_val(call_lb)
                .min_val(disc_s);
            (call, call_lb)
        } else {
            // Single-contour Lewis (2001) integral along z = u - i/2 mapped via u(s) = 0.5 * sinh(s),
            // where du / (u^2 + 1/4) = 2 * sech(s) * ds smoothly resolves both the u ~ O(1) Lorentzian
            // peak and high-frequency short-maturity / skewed tails, preserves exact degree-1
            // homogeneity in (spot, strike), and evaluates both pure-Heston and jump-augmented Bates
            // prices in one pass with continuous Lord-Kahl phase unwrapping.
            let x_money = (s.spot / s.strike).ln();
            let drift_x0 = bates_inv.rate_minus_div * t;
            let var_scale = if heston_cumulants[1].val() > 1e-12 {
                heston_cumulants[1].val()
            } else {
                c2.val()
            };
            let c_u = (1.0 / var_scale.max(1e-12).sqrt()).clamp(0.5, 1e5);
            let s_max = if s.v0.val() == 0.0 && s.theta.val() == 0.0 {
                20.0_f64
            } else {
                (80.0 * c_u).asinh().clamp(12.0, 22.0)
            };

            let s_primal = ContTankovBatesSvjPideSpec {
                spot: s.spot.val(),
                strike: s.strike.val(),
                maturity: t.val(),
                risk_free_rate: s.risk_free_rate.val(),
                dividend_yield: s.dividend_yield.val(),
                v0: s.v0.val(),
                kappa: kappa.val(),
                theta: s.theta.val(),
                sigma_v: sigv.val(),
                rho: s.rho.val(),
                jump_intensity_lambda: s.jump_intensity_lambda.val(),
                jump_mean_mu_j: s.jump_mean_mu_j.val(),
                jump_std_sigma_j: s.jump_std_sigma_j.val(),
            };
            let inv_primal = BatesInvariants {
                t: bates_inv.t.val(),
                kappa: bates_inv.kappa.val(),
                sigv: bates_inv.sigv.val(),
                sigv_sq: bates_inv.sigv_sq.val(),
                half_sigj2: bates_inv.half_sigj2.val(),
                rate_minus_div: bates_inv.rate_minus_div.val(),
                jump_exp: bates_inv.jump_exp.val(),
            };
            let drift_x0_primal = drift_x0.val();
            let omega_primal = omega.val();
            let lam_t_primal = s_primal.jump_intensity_lambda * s_primal.maturity;
            let osc_len = x_money.val().abs()
                + ((s_primal.risk_free_rate - s_primal.dividend_yield - omega_primal)
                    * s_primal.maturity)
                    .abs()
                + lam_t_primal * s_primal.jump_mean_mu_j.abs()
                + 0.25;
            let primal_envelope = |sv: f64| -> f64 {
                let u_f = 0.5 * sv.sinh();
                let z = Cx::new(u_f, -0.5);
                let mut dummy_arg = 0.0;
                let base_cf = bates_heston_cf_unwrapped(
                    &s_primal,
                    &inv_primal,
                    drift_x0_primal,
                    z,
                    &mut dummy_arg,
                );
                // On z = u - i/2, martingale jump damping satisfies |jump_mult(z)| <= 1,
                // so |base_cf(z)| upper-bounds both pure-Heston and Bates integrands;
                // include the u(s) * sech(s) = tanh(s) factor so strike/spot derivatives
                // (which multiply the integrand by u) are resolved alongside the value.
                (2.0 / sv.cosh() + sv.tanh()) * base_cf.re.hypot(base_cf.im)
            };

            let mut panels: Vec<(f64, f64)> = Vec::with_capacity(1024);
            let mut active_heap: std::collections::BinaryHeap<(u64, u64, u64)> =
                std::collections::BinaryHeap::new();
            const INITIAL_PANELS: usize = 24;
            const MAX_PANELS: usize = 1024;
            for k in 0..INITIAL_PANELS {
                let s_a = s_max * (k as f64 / INITIAL_PANELS as f64);
                let s_b = s_max * ((k + 1) as f64 / INITIAL_PANELS as f64);
                let phase = 0.5 * (s_b.sinh() - s_a.sinh()) * osc_len;
                let s_mid = 0.5 * (s_a + s_b);
                if phase.is_finite()
                    && phase > 6.0
                    && primal_envelope(s_a).max(primal_envelope(s_mid)) > 1e-12
                {
                    active_heap.push((phase.to_bits(), s_a.to_bits(), s_b.to_bits()));
                } else {
                    panels.push((s_a, s_b));
                }
            }
            while panels.len() + active_heap.len() < MAX_PANELS {
                let Some((_, a_bits, b_bits)) = active_heap.pop() else {
                    break;
                };
                let s_a = f64::from_bits(a_bits);
                let s_b = f64::from_bits(b_bits);
                let s_mid = 0.5 * (s_a + s_b);
                if s_mid <= s_a || s_mid >= s_b {
                    panels.push((s_a, s_b));
                    continue;
                }
                for (lo, hi) in [(s_a, s_mid), (s_mid, s_b)] {
                    let phase = 0.5 * (hi.sinh() - lo.sinh()) * osc_len;
                    let mid = 0.5 * (lo + hi);
                    if phase.is_finite()
                        && phase > 6.0
                        && primal_envelope(lo).max(primal_envelope(mid)) > 1e-12
                    {
                        active_heap.push((phase.to_bits(), lo.to_bits(), hi.to_bits()));
                    } else {
                        panels.push((lo, hi));
                    }
                }
            }
            for (_, a_bits, b_bits) in active_heap {
                panels.push((f64::from_bits(a_bits), f64::from_bits(b_bits)));
            }
            panels.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            let mut int_b = T::zero();
            let mut int_0 = T::zero();
            let mut prev_arg = 0.0_f64;
            let one_cx = Cx::new(T::one(), T::zero());
            for (s_a, s_b) in panels {
                let mid = 0.5 * (s_a + s_b);
                let half_step = 0.5 * (s_b - s_a);
                for i in 0..16 {
                    let sv = mid + half_step * X[i];
                    let u_f = 0.5 * sv.sinh();
                    let u = T::from_f64(u_f);
                    let weight = T::from_f64(W[i] * half_step * 2.0 / sv.cosh());

                    let z = Cx::new(u, T::from_f64(-0.5));
                    let iz = Cx::new(T::from_f64(0.5), u);
                    let base_cf =
                        bates_heston_cf_unwrapped(s, &bates_inv, drift_x0, z, &mut prev_arg);
                    let jump_arg = iz
                        .scale(s.jump_mean_mu_j)
                        .add(z.mul(z).scale(-bates_inv.half_sigj2))
                        .exp();
                    let jump_mult = iz
                        .scale(-omega * t)
                        .add(jump_arg.sub(one_cx).scale(s.jump_intensity_lambda * t))
                        .exp();
                    let bates_cf = base_cf.mul(jump_mult);
                    let phase = Cx::new(T::zero(), u * x_money).exp();
                    int_0 += weight * phase.mul(base_cf).re;
                    int_b += weight * phase.mul(bates_cf).re;
                }
            }
            let sqrt_sk_disc_inv_pi =
                (s.spot * s.strike).sqrt() * (-s.risk_free_rate * t).exp() / std::f64::consts::PI;
            let call = (disc_s - sqrt_sk_disc_inv_pi * int_b)
                .max_val(call_lb)
                .min_val(disc_s);
            let pure_call = (disc_s - sqrt_sk_disc_inv_pi * int_0)
                .max_val(call_lb)
                .min_val(disc_s);
            (call, pure_call)
        };
        let put = call - disc_s + disc_k;
        let report = ContTankovBatesSvjPideReport {
            martingale_jump_compensator_omega: omega,
            cumulant_c1_mean: c1,
            cumulant_c2_variance: c2,
            cumulant_c3_skewness_term: c3,
            cumulant_c4_excess_kurtosis_term: c4,
            bates_svj_call_price: call,
            bates_svj_put_price: put,
            pure_heston_no_jump_call_price: pure_call,
            jump_wing_convexity_uplift: call - pure_call,
            put_call_parity_abs_error: (call - put - disc_s + disc_k).abs(),
        };
        if ![
            report.martingale_jump_compensator_omega,
            report.cumulant_c1_mean,
            report.cumulant_c2_variance,
            report.cumulant_c3_skewness_term,
            report.cumulant_c4_excess_kurtosis_term,
            report.bates_svj_call_price,
            report.bates_svj_put_price,
            report.pure_heston_no_jump_call_price,
            report.jump_wing_convexity_uplift,
            report.put_call_parity_abs_error,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err("non-finite Bates SVJ report");
        }
        Ok(report)
    })
}

/// Compatibility wrapper retaining the historical infallible API.  Service
/// boundaries should call the checked `try_` sibling instead of panicking on
/// malformed financial inputs.
pub fn evaluate_cont_tankov_bates_svj_characteristic_and_pide<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
) -> ContTankovBatesSvjPideReport<T> {
    try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(s).expect("invalid Bates inputs")
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContTankovMertonJumpDiffusionSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub diffusion_vol_sigma: T,
    pub jump_intensity_lambda: T,
    pub log_jump_mean_mu: T,
    pub log_jump_std_delta: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContTankovMertonJumpDiffusionReport<T: Real = f64> {
    pub martingale_jump_compensator_k: T,
    pub risk_neutral_jump_intensity: T,
    pub merton_jump_diffusion_call: T,
    pub pure_diffusion_bs_call: T,
    pub jump_tail_option_uplift: T,
    pub total_log_return_variance: T,
    pub jump_induced_excess_kurtosis: T,
}

pub fn evaluate_cont_tankov_merton_jump_diffusion<T: Real>(
    spec: &ContTankovMertonJumpDiffusionSpec<T>,
) -> ContTankovMertonJumpDiffusionReport<T> {
    let s0 = spec.spot_price;
    let k = spec.strike_price;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sig = spec.diffusion_vol_sigma;
    let lam = spec.jump_intensity_lambda;
    let mu_j = spec.log_jump_mean_mu;
    let del_j = spec.log_jump_std_delta;
    let mat = spec.maturity_years;
    let model = MertonJumpDiffusion {
        sigma: sig,
        lambda_j: lam,
        mu_j,
        delta_j: del_j,
    };
    let mjd_call = model.merton_series_price(s0, k, r, q, mat, OptionType::Call, 16_384);
    let bs_diff = black_scholes_price(s0, k, sig, mat, r, q, true);
    let k_j = (mu_j + del_j * del_j * 0.5).exp() - T::one();
    let lam_prime = lam * (T::one() + k_j);

    let mu2 = mu_j * mu_j;
    let del2 = del_j * del_j;
    let var_mjd = (sig * sig + lam * (mu2 + del2)) * mat;
    let fourth_jump =
        lam * (mu2 * mu2 + T::from_f64(6.0) * mu2 * del2 + T::from_f64(3.0) * del2 * del2) * mat;
    let kurt_ex = fourth_jump / (var_mjd * var_mjd).max_val(T::from_f64(1e-12));

    ContTankovMertonJumpDiffusionReport {
        martingale_jump_compensator_k: k_j,
        risk_neutral_jump_intensity: lam_prime,
        merton_jump_diffusion_call: mjd_call,
        pure_diffusion_bs_call: bs_diff,
        jump_tail_option_uplift: mjd_call - bs_diff,
        total_log_return_variance: var_mjd,
        jump_induced_excess_kurtosis: kurt_ex,
    }
}

#[cfg(test)]
mod cumulant_convergence_tests {
    use super::*;

    #[test]
    fn short_time_and_tiny_kappa_richardson_converge_strictly_below_1e_minus_15() {
        for (maturity, kappa, sigma_v, rho) in [
            (0.005, 1.0, 0.3, -0.7),
            (0.25, 1e-14, 0.3, -0.7),
            (1.0, 0.0, 0.3, -0.7),
            (2.0, 0.0, 0.8, 0.0),
        ] {
            let s = ContTankovBatesSvjPideSpec {
                spot: 100.0,
                strike: 100.0,
                maturity,
                risk_free_rate: 0.02,
                dividend_yield: 0.0,
                v0: 0.04,
                kappa,
                theta: 0.06,
                sigma_v,
                rho,
                jump_intensity_lambda: 0.0,
                jump_mean_mu_j: 0.0,
                jump_std_sigma_j: 0.0,
            };
            let actual = bates_heston_log_cumulants(&s).unwrap();
            let mut coarse = bates_heston_rk4_cumulants(&s, 16);
            let mut steps = 32;
            loop {
                let fine = bates_heston_rk4_cumulants(&s, steps);
                let extrapolated: [f64; 4] =
                    std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 15.0);
                if (0..4).all(|i| {
                    let tolerance = 1e-15 * (1.0 + extrapolated[i].abs());
                    (fine[i] - coarse[i]).abs() < tolerance
                        && ((fine[i] - coarse[i]) / 15.0).abs() < tolerance
                }) {
                    assert_eq!(actual, extrapolated);
                    break;
                }
                coarse = fine;
                steps *= 2;
                assert!(steps <= 32_768);
            }
            let reference = if kappa <= 1e-14 {
                // Exact kappa=0 Riccati polynomials; the tiny-kappa correction
                // in this case is below 1e-16.
                let t = maturity;
                let v = s.sigma_v;
                let r = s.rho;
                [
                    -0.5 * t,
                    t - 0.5 * r * v * t.powi(2) + v.powi(2) * t.powi(3) / 12.0,
                    1.5 * r * v * t.powi(2) - 0.5 * v.powi(2) * (1.0 + r * r) * t.powi(3)
                        + 0.25 * r * v.powi(3) * t.powi(4)
                        - v.powi(4) * t.powi(5) / 40.0,
                    v.powi(2) * (1.0 + 2.0 * r * r) * t.powi(3)
                        - 0.5 * r * v.powi(3) * (r * r + 4.0) * t.powi(4)
                        + v.powi(4) * (11.0 * r * r + 6.0) * t.powi(5) / 20.0
                        - 17.0 * r * v.powi(5) * t.powi(6) / 120.0
                        + 17.0 * v.powi(6) * t.powi(7) / 1680.0,
                ]
                .map(|x| x * s.v0)
            } else {
                bates_heston_rk4_cumulants(&s, 2048)
            };
            for (actual, reference) in actual.iter().zip(reference) {
                assert!((actual - reference).abs() < 1e-15 * (1.0 + reference.abs()));
            }
        }
    }
}
