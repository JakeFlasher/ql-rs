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
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid Merton martingale domain");
        -self.sigma * self.sigma * 0.5
            - self.lambda_j * ((self.mu_j + self.delta_j * self.delta_j * 0.5).exp() - 1.0)
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        let q = self.delta_j * self.delta_j;
        let e = (-q * u * u * 0.5).exp();
        let ang = u * self.mu_j;
        let re = -self.sigma * self.sigma * u * u * 0.5 + self.lambda_j * (e * ang.cos() - 1.0);
        let im = self.lambda_j * e * ang.sin();
        (re, im)
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let q = self.delta_j * self.delta_j;
        let b2_u2 = beta * beta - u * u;
        let e = (beta * self.mu_j + q * b2_u2 * 0.5).exp();
        let ang = u * (self.mu_j + q * beta);
        let re = self.sigma * self.sigma * b2_u2 * 0.5 + self.lambda_j * (e * ang.cos() - 1.0);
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
    if !mean.val().is_finite() || mean.val() < 0.0 || mean.val() > (1_u64 << 52) as f64 {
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
        if [self.sigma, self.lambda_j, self.mu_j, self.delta_j]
            .iter()
            .any(|x| !x.val().is_finite())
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
            .val()
            .is_finite()
        {
            return Err("unrepresentable Merton stock moment");
        }
        Ok(())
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
        self.validate_martingale_domain()?;
        if [spot, strike, rate, div, expiry]
            .iter()
            .any(|x| !x.val().is_finite())
            || spot.val() <= 0.0
            || strike.val() <= 0.0
            || expiry.val() < 0.0
        {
            return Err("invalid Merton option inputs");
        }
        if expiry.val() == 0.0 {
            return Ok(if kind.is_call() {
                (spot - strike).max_val(T::zero())
            } else {
                (strike - spot).max_val(T::zero())
            });
        }
        let jump_moment = (self.mu_j + self.delta_j * self.delta_j * 0.5).exp();
        let mean = self.lambda_j * expiry;
        let variance = self.sigma * self.sigma * expiry;
        let log_drift = (rate - div - self.lambda_j * (jump_moment - 1.0)) * expiry;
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
        let cash = poisson_expectation(mean, max_terms, tail_tolerance, |n| probability(n, false))?;
        let stock = poisson_expectation(mean * jump_moment, max_terms, tail_tolerance, |n| {
            probability(n, true)
        })?;
        let price =
            (spot * (-div * expiry).exp() * stock - strike * (-rate * expiry).exp() * cash) * sign;
        if !price.val().is_finite() {
            return Err("non-finite Merton option price");
        }
        Ok(price)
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
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    fn scale(self, x: T) -> Self {
        Self::new(self.re * x, self.im * x)
    }
    fn exp(self) -> Self {
        let e = self.re.exp();
        Self::new(e * self.im.cos(), e * self.im.sin())
    }
    fn ln(self) -> Self {
        let r = (self.re * self.re + self.im * self.im)
            .sqrt()
            .max_val(T::from_f64(1e-14));
        let a = if self.re.val() >= 0.0 {
            (self.im / self.re.max_val(T::from_f64(1e-14))).atan()
        } else {
            T::from_f64(std::f64::consts::PI)
                + (self.im / self.re.min_val(T::from_f64(-1e-14))).atan()
        };
        Self::new(r.ln(), a)
    }
    fn sqrt(self) -> Self {
        let r = (self.re * self.re + self.im * self.im).sqrt();
        let a = ((r + self.re) / T::from_f64(2.0)).max_val(T::zero()).sqrt();
        let b = ((r - self.re) / T::from_f64(2.0)).max_val(T::zero()).sqrt();
        Self::new(a, if self.im.val() >= 0.0 { b } else { -b })
    }
}

#[derive(Clone, Copy)]
struct BatesInvariants<T: Real> {
    t: T,
    kappa: T,
    sigv: T,
    sigv_sq: T,
    a_coeff: T,
    half_sigj2: T,
    spot_ln: T,
    rate_minus_div: T,
    jump_exp: T,
}

fn bates_cf<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
    inv: &BatesInvariants<T>,
    drift_x: T,
    u: Cx<T>,
    lambda: T,
) -> Cx<T> {
    let t = inv.t;
    let kappa = inv.kappa;
    let sigv = inv.sigv;
    let iu = Cx::new(-u.im, u.re);
    if sigv.val().abs() < 1e-5 {
        // Riccati form avoids the closed form's sigma_v^-2 cancellation and
        // retains volatility/correlation jets in the deterministic-variance limit.
        let forcing = iu.add(u.mul(u)).scale(T::from_f64(-0.5));
        let linear = iu.scale(s.rho * sigv).sub(Cx::new(kappa, T::zero()));
        let rhs = |d: Cx<T>| {
            forcing
                .add(linear.mul(d))
                .add(d.mul(d).scale(sigv * sigv * 0.5))
        };
        let steps = 256_usize.max((kappa.val() * t.val() * 32.0).ceil() as usize);
        let dt = t / steps as f64;
        let mut d = Cx::new(T::zero(), T::zero());
        let mut a = d;
        for _ in 0..steps {
            let k1 = rhs(d);
            let d2 = d.add(k1.scale(dt * 0.5));
            let k2 = rhs(d2);
            let d3 = d.add(k2.scale(dt * 0.5));
            let k3 = rhs(d3);
            let d4 = d.add(k3.scale(dt));
            let k4 = rhs(d4);
            a = a.add(
                d.add(d2.scale(T::from_f64(2.0)))
                    .add(d3.scale(T::from_f64(2.0)))
                    .add(d4)
                    .scale(kappa * s.theta * dt / 6.0),
            );
            d = d.add(
                k1.add(k2.scale(T::from_f64(2.0)))
                    .add(k3.scale(T::from_f64(2.0)))
                    .add(k4)
                    .scale(dt / 6.0),
            );
        }
        let jump = iu
            .scale(s.jump_mean_mu_j)
            .add(u.mul(u).scale(-inv.half_sigj2))
            .exp()
            .sub(Cx::new(T::one(), T::zero()))
            .scale(lambda * t);
        return iu.scale(drift_x).add(a).add(d.scale(s.v0)).add(jump).exp();
    }
    let ku = Cx::new(kappa, T::zero()).sub(Cx::new(T::zero(), s.rho * sigv).mul(u));
    let d = ku.mul(ku).add(iu.add(u.mul(u)).scale(sigv * sigv)).sqrt();
    let g = ku.sub(d).div(ku.add(d));
    let ed = d.scale(-t).exp();
    let one = Cx::new(T::one(), T::zero());
    let c_log = one.sub(g.mul(ed)).div(one.sub(g)).ln();
    let c = iu.scale(drift_x).add(
        ku.sub(d)
            .scale(t)
            .sub(c_log.scale(T::from_f64(2.0)))
            .scale(inv.a_coeff),
    );
    let big_d = ku
        .sub(d)
        .mul(one.sub(ed))
        .div(one.sub(g.mul(ed)))
        .scale(T::one() / inv.sigv_sq);
    let jump_arg = iu
        .scale(s.jump_mean_mu_j)
        .add(u.mul(u).scale(-inv.half_sigj2))
        .exp();
    let exponent = c
        .add(big_d.scale(s.v0))
        .add(Cx::new(lambda * t, T::zero()).mul(jump_arg.sub(one)));
    exponent.exp()
}

// K(z,t)=A(z,t)+v0 D(z,t). Ordinary z coefficients through degree four obey
// D'=(z²-z)/2+(rho*sigma*z-kappa)D+sigma²D²/2, A'=kappa*theta*D.
// Step-doubled RK4 controls integration error without finite differences of a CF.
fn bates_heston_log_cumulants<T: Real>(s: &ContTankovBatesSvjPideSpec<T>) -> [T; 4] {
    let scale = s.kappa.val() * s.maturity.val();
    assert!(
        scale.is_finite() && scale <= 512.0,
        "Bates cumulant time scale too large"
    );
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
    let integrate = |steps: usize| {
        let dt = s.maturity / steps as f64;
        let mut state = [T::zero(); 8];
        for _ in 0..steps {
            let a = rhs(state);
            let b = rhs(std::array::from_fn(|i| state[i] + dt * a[i] * 0.5));
            let c = rhs(std::array::from_fn(|i| state[i] + dt * b[i] * 0.5));
            let d = rhs(std::array::from_fn(|i| state[i] + dt * c[i]));
            for i in 0..8 {
                state[i] += dt * (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]) / 6.0;
            }
        }
        std::array::from_fn::<_, 4, _>(|i| {
            (state[i + 4] + s.v0 * state[i]) * [1.0, 2.0, 6.0, 24.0][i]
        })
    };
    let mut steps = 256_usize.max((scale * 32.0).ceil() as usize);
    let mut coarse = integrate(steps);
    loop {
        steps *= 2;
        assert!(steps <= 131_072, "Bates Riccati cumulants did not converge");
        let fine = integrate(steps);
        assert!(
            fine.iter().all(|x| x.val().is_finite()),
            "non-finite Bates cumulants"
        );
        if (0..4)
            .all(|i| (fine[i].val() - coarse[i].val()).abs() <= 1e-13 * (1.0 + fine[i].val().abs()))
        {
            return std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 15.0);
        }
        coarse = fine;
    }
}

pub fn evaluate_cont_tankov_bates_svj_characteristic_and_pide<T: Real>(
    s: &ContTankovBatesSvjPideSpec<T>,
) -> ContTankovBatesSvjPideReport<T> {
    assert!(
        [
            s.maturity,
            s.v0,
            s.kappa,
            s.theta,
            s.sigma_v,
            s.jump_intensity_lambda,
            s.jump_std_sigma_j
        ]
        .iter()
        .all(|x| x.val().is_finite() && x.val() >= 0.0)
            && [s.spot, s.strike]
                .iter()
                .all(|x| x.val().is_finite() && x.val() > 0.0)
            && [s.risk_free_rate, s.dividend_yield, s.jump_mean_mu_j]
                .iter()
                .all(|x| x.val().is_finite())
            && (-1.0..=1.0).contains(&s.rho.val()),
        "invalid Bates inputs"
    );
    let heston_cumulants = bates_heston_log_cumulants(s);
    let t = s.maturity;
    let kappa = s.kappa;
    let sigv = s.sigma_v;
    let bates_inv = BatesInvariants {
        t,
        kappa,
        sigv,
        sigv_sq: sigv * sigv,
        a_coeff: if sigv.val().abs() < 1e-5 {
            T::zero()
        } else {
            s.kappa * s.theta / (sigv * sigv)
        },
        half_sigj2: T::from_f64(0.5) * s.jump_std_sigma_j * s.jump_std_sigma_j,
        spot_ln: s.spot.ln(),
        rate_minus_div: s.risk_free_rate - s.dividend_yield,
        jump_exp: (s.jump_mean_mu_j + s.jump_std_sigma_j * s.jump_std_sigma_j * T::from_f64(0.5))
            .exp(),
    };
    const X: [f64; 16] = [
        -0.9894009349,
        -0.9445750231,
        -0.8656312024,
        -0.7554044084,
        -0.6178762444,
        -0.4580167777,
        -0.2816035508,
        -0.0950125098,
        0.0950125098,
        0.2816035508,
        0.4580167777,
        0.6178762444,
        0.7554044084,
        0.8656312024,
        0.9445750231,
        0.9894009349,
    ];
    const W: [f64; 16] = [
        0.0271524594,
        0.0622535239,
        0.0951585117,
        0.1246289713,
        0.1495959888,
        0.1691565194,
        0.1826034150,
        0.1894506105,
        0.1894506105,
        0.1826034150,
        0.1691565194,
        0.1495959888,
        0.1246289713,
        0.0951585117,
        0.0622535239,
        0.0271524594,
    ];
    let logk = s.strike.ln();
    let disc_s = s.spot * (-s.dividend_yield * t).exp();
    let disc_k = s.strike * (-s.risk_free_rate * t).exp();
    let price = |lambda: T| -> (T, T) {
        if t.val() == 0.0 {
            return (
                (s.spot - s.strike).max_val(T::zero()),
                (s.strike - s.spot).max_val(T::zero()),
            );
        }
        let omega = lambda * bates_inv.jump_exp - lambda;
        let drift_x = bates_inv.spot_ln + (bates_inv.rate_minus_div - omega) * bates_inv.t;
        let phi_mi = Cx::new(s.spot * (bates_inv.rate_minus_div * t).exp(), T::zero());
        let mut p1 = T::from_f64(0.5);
        let mut p2 = T::from_f64(0.5);
        let nseg = 4usize;
        for seg in 0..nseg {
            let lo = if seg == 0 {
                T::from_f64(1e-8)
            } else {
                T::from_f64(seg as f64 * 80.0 / nseg as f64)
            };
            let hi = T::from_f64((seg + 1) as f64 * 80.0 / nseg as f64);
            let mid = (lo + hi) / T::from_f64(2.0);
            let half = (hi - lo) / T::from_f64(2.0);
            for i in 0..16 {
                let u = mid + half * T::from_f64(X[i]);
                let iu_logk = Cx::new(T::zero(), -u * logk);
                let e = iu_logk.exp();
                let cf_u = bates_cf(s, &bates_inv, drift_x, Cx::new(u, T::zero()), lambda);
                let cf_shift = bates_cf(
                    s,
                    &bates_inv,
                    drift_x,
                    Cx::new(u, T::from_f64(-1.0)),
                    lambda,
                );
                let den = Cx::new(T::zero(), u);
                p2 += T::from_f64(W[i]) * (e.mul(cf_u).div(den)).re * half
                    / T::from_f64(std::f64::consts::PI);
                p1 += T::from_f64(W[i]) * (e.mul(cf_shift).div(den.mul(phi_mi))).re * half
                    / T::from_f64(std::f64::consts::PI);
            }
        }
        (
            disc_s * p1 - disc_k * p2,
            disc_k * (T::one() - p2) - disc_s * (T::one() - p1),
        )
    };
    let (call, put) = price(s.jump_intensity_lambda);
    let (pure_call, _) = price(T::zero());
    let omega = s.jump_intensity_lambda
        * ((s.jump_mean_mu_j + s.jump_std_sigma_j * s.jump_std_sigma_j * 0.5).exp() - 1.0);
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
    ContTankovBatesSvjPideReport {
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
    }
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
