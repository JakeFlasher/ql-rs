//! Analytical and Monte Carlo valuation of index-linked contingent convertible
//! catastrophe (`CocoCat`) equity-conversion bonds.
//!
//! Implements the 3-factor model of Burnecki, Giuricich & Palmowski (2018),
//! *"Valuation of contingent convertible catastrophe bonds - the case for equity
//! conversion"* (`arXiv:1804.07997`), combining:
//! - Longstaff (1989) / Beaglehole & Tenney (1992) Double-Square-Root (`DSR`)
//!   short-rate dynamics with closed-form zero-coupon bond prices;
//! - Catastrophe-diluted risk-neutral equity dynamics correlated with short rates;
//! - Time-inhomogeneous compound Poisson catastrophe loss arrivals under a dual
//!   Palmowski-Rolski exponential severity tilt and correlated Girsanov `DSR`
//!   measure reduction (Theorems 4 and 5).

use ql_ad::Real;
use ql_math::sample_moments::AntitheticStats;
use ql_mc::PhiloxRng;
use std::f64::consts::{LN_2, PI, TAU};
use std::sync::LazyLock;
use thiserror::Error;

// Limit the variable-sized work buffers to 33,554,432 f64 cells or their AD equivalent.
const MAX_BUFFER_BYTES: usize = 256 << 20;

/// Domain and numerical validation errors for index-linked `CocoCat` pricing.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CocoCatError {
    /// Contractual schedule, face amount, maturity, or payout fraction is invalid.
    #[error("invalid CocoCat contractual parameter: {0}")]
    InvalidContract(&'static str),
    /// Longstaff Double-Square-Root short-rate parameter is out of domain.
    #[error("invalid Longstaff DSR rate parameter: {0}")]
    InvalidRateParameter(&'static str),
    /// Equity or correlation parameter is out of domain.
    #[error("invalid CocoCat equity parameter: {0}")]
    InvalidEquityParameter(&'static str),
    /// Catastrophe arrival intensity, severity law, or trigger threshold is invalid.
    #[error("invalid catastrophe process parameter: {0}")]
    InvalidCatastropheParameter(&'static str),
    /// Correlated Girsanov `DSR` parameter `theta_r* = theta_r - sigma_r * rho * sigma_s * (1 - nu)` is not positive.
    #[error(
        "Girsanov DSR drift parameter theta_r* = theta_r - sigma_r * rho * sigma_s * (1 - nu) must be strictly positive"
    )]
    NonPositiveGirsanovDrift,
    /// Untilt or Palmowski-Rolski tilted severity Laplace transform diverges.
    #[error("tilted severity Laplace transform is infinite or undefined: {0}")]
    DivergentSeverityLaplaceTransform(&'static str),
    /// Quadrature, FFT grid power, or Monte Carlo configuration is invalid.
    #[error("invalid CocoCat numerical configuration: {0}")]
    InvalidNumericalConfig(&'static str),
    /// Computed valuation or sensitivity lane is non-finite.
    #[error("non-finite CocoCat valuation output")]
    NonFiniteOutput,
}

/// Deterministic catastrophe arrival intensity schedule `lambda(t)` on `[0, T]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CatIntensitySchedule<T: Real> {
    /// Homogeneous Poisson intensity `lambda(t) = lambda > 0`.
    Constant(T),
    /// Seasonal-trend intensity `lambda(t) = base + trend * t + amplitude * sin(frequency * t + phase)`
    /// (Burnecki et al. 2018, Eq. 68), validated strictly positive across `[0, T]`.
    SeasonalTrend {
        /// Baseline annual arrival rate.
        base: T,
        /// Secular linear trend per year.
        trend: T,
        /// Seasonal harmonic amplitude.
        amplitude: T,
        /// Seasonal phase shift (radians).
        phase: T,
        /// Angular seasonal frequency (radians per year, e.g. `2 * pi`).
        frequency: T,
    },
}

impl<T: Real> CatIntensitySchedule<T> {
    /// Evaluate instantaneous arrival intensity `lambda(t)`.
    #[inline]
    pub fn rate_at(&self, t: T) -> T {
        match *self {
            Self::Constant(lam) => lam,
            Self::SeasonalTrend {
                base,
                trend,
                amplitude,
                phase,
                frequency,
            } => base + trend * t + amplitude * (frequency * t + phase).sin(),
        }
    }

    /// Evaluate integrated arrival intensity `Lambda(t) = \int_0^t lambda(u) du`.
    #[inline]
    pub fn integrated_rate(&self, t: T) -> T {
        match *self {
            Self::Constant(lam) => lam * t,
            Self::SeasonalTrend {
                base,
                trend,
                amplitude,
                phase,
                frequency,
            } => {
                let half_wt = frequency * t * 0.5;
                let osc = if half_wt.val().abs() < 1e-5 {
                    let wt2 = half_wt * half_wt;
                    let sinc = T::one() - wt2 / 6.0 + wt2 * wt2 / 120.0;
                    amplitude * t * sinc * (half_wt + phase).sin()
                } else {
                    (amplitude * 2.0 / frequency) * half_wt.sin() * (half_wt + phase).sin()
                };
                base * t + trend * t * t * 0.5 + osc
            }
        }
    }

    fn validate_on_horizon(&self, maturity: T) -> Result<f64, CocoCatError> {
        let t_end = maturity.val();
        match *self {
            Self::Constant(lam) => {
                if !lam.all_lanes_finite() || lam.val() <= 0.0 {
                    return Err(CocoCatError::InvalidCatastropheParameter(
                        "constant catastrophe intensity must be finite and strictly positive",
                    ));
                }
                Ok(lam.val())
            }
            Self::SeasonalTrend {
                base,
                trend,
                amplitude,
                phase,
                frequency,
            } => {
                if ![base, trend, amplitude, phase, frequency]
                    .iter()
                    .all(|x| x.all_lanes_finite())
                {
                    return Err(CocoCatError::InvalidCatastropheParameter(
                        "seasonal-trend intensity parameters must be finite",
                    ));
                }
                let b = base.val();
                let m = trend.val();
                let w = frequency.val().abs();
                let a = amplitude.val() * frequency.val().signum();
                let phi = phase.val() * frequency.val().signum();
                let end = w * t_end + phi;
                let start_rate = b + a * phi.sin();
                let end_rate = b + m * t_end + a * end.sin();
                let mut min_rate = start_rate.min(end_rate);
                let mut max_rate = start_rate.max(end_rate);
                // At a stationary phase the sine is fixed, so the first and last
                // occurrence bound every intermediate cycle, even with a trend.
                if w > 0.0 && a != 0.0 {
                    let ratio = if m == 0.0 { 0.0 } else { -m / (a * w) };
                    if ratio.abs() <= 1.0 {
                        let angle = ratio.acos();
                        for phase in [-angle, angle] {
                            let first = (phase - phi.sin().atan2(phi.cos())).rem_euclid(TAU) / w;
                            let last =
                                t_end - (end.sin().atan2(end.cos()) - phase).rem_euclid(TAU) / w;
                            for u in [first, last] {
                                if (0.0..=t_end).contains(&u) {
                                    let r = b + m * u + a * phase.sin();
                                    min_rate = min_rate.min(r);
                                    max_rate = max_rate.max(r);
                                }
                            }
                        }
                    }
                }
                if !start_rate.is_finite()
                    || !end_rate.is_finite()
                    || !max_rate.is_finite()
                    || min_rate <= 0.0
                {
                    return Err(CocoCatError::InvalidCatastropheParameter(
                        "seasonal-trend catastrophe intensity must remain strictly positive on [0, T]",
                    ));
                }
                Ok(max_rate)
            }
        }
    }
}

/// Single-event catastrophe loss severity law `F_X` on `(0, infinity)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CatSeverityLaw<T: Real> {
    /// Gamma distribution with density `rate^shape * x^(shape - 1) * exp(-rate * x) / Gamma(shape)`.
    Gamma {
        /// Positive shape parameter `k > 0`.
        shape: T,
        /// Positive rate parameter `beta = 1 / scale > 0`.
        rate: T,
    },
    /// Heavy-tailed Burr Type XII distribution with survival `(1 + (x / scale)^c)^(-alpha)`.
    BurrTypeXii {
        /// Positive outer tail exponent `alpha > 0` (`k_b` in Burnecki et al. 2018).
        alpha: T,
        /// Positive inner shape exponent `c > 0` (`c_b` in Burnecki et al. 2018).
        c: T,
        /// Positive scale parameter `scale > 0` (`zeta_b` in Burnecki et al. 2018).
        scale: T,
    },
    /// Classical Pareto Type I distribution on `[xm, infinity)` with survival `(x / xm)^(-alpha)`.
    Pareto {
        /// Positive tail shape exponent `alpha > 0`.
        alpha: T,
        /// Positive minimum loss threshold `xm > 0`.
        xm: T,
    },
}

/// Method for evaluating `n`-fold tilted severity convolutions `(F_X^(nu))^(n*)(D)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SeverityConvolutionMethod {
    /// Closed-form incomplete gamma for [`CatSeverityLaw::Gamma`], and damped radix-2 FFT (`grid_power = 12`) otherwise.
    Auto,
    /// Exact regularized lower incomplete gamma `P(n * shape, (rate + u) * D)` (`Gamma` only).
    ClosedFormGamma,
    /// Exponentially damped generic `(T, T)` radix-2 FFT Stieltjes convolution of size `2^grid_power` with Richardson extrapolation.
    DampedFft {
        /// Base-2 logarithm of the FFT grid length (`6 <= grid_power <= 16`).
        grid_power: u32,
    },
}

/// Contractual equity conversion price rule `K_P(tau)` at catastrophe trigger time `tau`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ConversionPriceRule<T: Real> {
    /// Constant conversion price `K_P = K > 0` (Theorem 5, corresponding to `nu = 0`).
    FixedStrike(T),
    /// Power-of-spot conversion price `K_P(tau) = strike_coeff * S_tau^nu` (`strike_coeff > 0`, `nu in [0, 1]`),
    /// reducing to Burnecki's `S_tau^nu` (Theorem 4) at `strike_coeff = 1` and smoothly to `FixedStrike(strike_coeff)` as `nu -> 0+`.
    SpotPower {
        /// Positive conversion price multiplier `K_coeff > 0`.
        strike_coeff: T,
        /// Spot power exponent `nu in [0, 1]`.
        nu: T,
    },
}

/// Coupon payment structure prior to catastrophe trigger `tau`.
#[derive(Clone, Debug, PartialEq)]
pub enum CocoCatCouponSchedule<T: Real> {
    /// Zero-coupon structure (no pre-trigger coupons).
    ZeroCoupon,
    /// Continuous coupon stream at annual rate `coupon_rate >= 0` paid until `min(tau, T)`.
    Continuous {
        /// Annualized continuous coupon rate.
        coupon_rate: T,
    },
    /// Discrete fixed-rate coupons paid at `payment_times` (`0 < t_1 < ... < t_N <= T`) if `tau > t_i`.
    DiscreteFixed {
        /// Annualized fixed coupon rate.
        coupon_rate: T,
        /// Strictly increasing coupon payment dates in years.
        payment_times: Vec<f64>,
    },
    /// Discrete floating LIBOR + spread coupons (Burnecki et al. 2018, Section 4.1) paid at `payment_times` if `tau > t_i`.
    DiscreteFloatingSpread {
        /// Annualized catastrophe risk spread `c >= 0` over simple forward rate `R(t_{i-1}, t_{i-1}, t_i)`.
        spread: T,
        /// Strictly increasing coupon payment dates in years.
        payment_times: Vec<f64>,
    },
}

/// Full specification for an index-linked `CocoCat` bond.
#[derive(Clone, Debug, PartialEq)]
pub struct IlCocoCatSpec<T: Real = f64> {
    /// Principal / par amount `Z > 0`.
    pub face_value: T,
    /// Bond maturity `T > 0` in years.
    pub maturity: T,
    /// Pre-trigger coupon schedule.
    pub coupons: CocoCatCouponSchedule<T>,
    /// Initial instantaneous short rate `r_0 >= 0`.
    pub r0: T,
    /// Risk-neutral Longstaff `DSR` speed parameter `theta_r > 0`.
    pub theta_r: T,
    /// Longstaff `DSR` volatility parameter `sigma_r > 0` (with `m_r = sigma_r^2 / (4 * theta_r)`).
    pub sigma_r: T,
    /// Initial share price `S_0 > 0` of the issuer.
    pub spot: T,
    /// Diffusive equity volatility `sigma_S >= 0`.
    pub sigma_s: T,
    /// Instantaneous correlation `rho in (-1, 1)` between rate and equity Brownian motions.
    pub rho: T,
    /// Log-equity catastrophe jump dilution coefficient `alpha` in `S_t^C = exp(-alpha * L_t + ...)`.
    pub alpha_dilution: T,
    /// Catastrophe arrival intensity schedule `lambda_t`.
    pub intensity: CatIntensitySchedule<T>,
    /// Single-event catastrophe loss severity distribution `F_X`.
    pub severity: CatSeverityLaw<T>,
    /// Cumulative index loss threshold `D > 0` defining `tau = inf { t >= 0 : L_t >= D }`.
    pub trigger_threshold: T,
    /// Fraction `zeta in [0, 1]` of principal converted into equity upon trigger `tau <= T`.
    pub conversion_fraction: T,
    /// Cash principal recovery fraction in `[0, 1]` on the non-converted `(1 - zeta)` slice redeemed at `T` upon trigger (`0` in pure Burnecki).
    pub write_down_recovery: T,
    /// Conversion price rule `K_P(tau)`.
    pub conversion_rule: ConversionPriceRule<T>,
    /// Severity convolution evaluation strategy.
    pub convolution_method: SeverityConvolutionMethod,
    /// Positive Gauss-Legendre node count on `[0, T]`, rounded up to a multiple of 16.
    pub time_quadrature_nodes: usize,
}

/// Analytical valuation decomposition for an index-linked `CocoCat` bond.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IlCocoCatReport<T: Real = f64> {
    /// Total issue-date risk-neutral dirty price `V_0`.
    pub total_price: T,
    /// Present value of surviving maturity principal redemption (plus any non-converted write-down recovery).
    pub redemption_survival_pv: T,
    /// Present value of the equity conversion leg upon trigger `tau <= T`.
    pub conversion_equity_pv: T,
    /// Present value of pre-trigger coupon payments.
    pub coupon_stream_pv: T,
    /// Untilt risk-neutral catastrophe trigger probability `P(tau <= T) = P(L_T >= D)`.
    pub risk_neutral_trigger_prob: T,
    /// Palmowski-Rolski tilted trigger probability `P^(nu)(tau <= T)` under tilt `u = alpha * (1 - nu)`.
    pub tilted_trigger_prob: T,
}

/// Configuration for the 3-factor `(r_t, S_t, L_t)` Monte Carlo reference engine.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CocoCatMcConfig {
    /// Total number of simulated paths (`>= 1`).
    pub num_paths: usize,
    /// Base diffusive time steps per year (`>= 1`).
    pub steps_per_year: usize,
    /// Deterministic Philox counter-based RNG seed.
    pub seed: u64,
    /// Pair catastrophe and diffusive draws. An odd path count leaves one ordinary draw.
    pub antithetic: bool,
}

impl Default for CocoCatMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 50_000,
            steps_per_year: 64,
            seed: 0x2018_0407_9970_c0ca,
            antithetic: true,
        }
    }
}

/// Statistical report returned by [`simulate_il_cococat_mc`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CocoCatMcReport {
    /// Monte Carlo mean total price.
    pub total_price: f64,
    /// Estimated standard error, zero for one path or a single antithetic pair.
    pub total_price_std_err: f64,
    /// Monte Carlo mean survival / principal redemption PV.
    pub redemption_survival_pv: f64,
    /// Monte Carlo mean equity conversion PV.
    pub conversion_equity_pv: f64,
    /// Monte Carlo mean coupon stream PV.
    pub coupon_stream_pv: f64,
    /// Monte Carlo empirical trigger probability `P(tau <= T)`.
    pub risk_neutral_trigger_prob: f64,
}

// 16-point Gauss-Legendre nodes and weights on [-1, 1].
const GL16_X: [f64; 16] = [
    -0.989_400_934_991_649_9,
    -0.944_575_023_073_232_6,
    -0.865_631_202_387_831_8,
    -0.755_404_408_355_003,
    -0.617_876_244_402_643_8,
    -0.458_016_777_657_227_37,
    -0.281_603_550_779_258_9,
    -0.095_012_509_837_637_44,
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_37,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

const GL16_W: [f64; 16] = [
    0.027_152_459_411_754_095,
    0.062_253_523_938_647_894,
    0.095_158_511_682_492_78,
    0.124_628_971_255_533_87,
    0.149_595_988_816_576_73,
    0.169_156_519_395_002_54,
    0.182_603_415_044_923_58,
    0.189_450_610_455_068_5,
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_73,
    0.124_628_971_255_533_87,
    0.095_158_511_682_492_78,
    0.062_253_523_938_647_894,
    0.027_152_459_411_754_095,
];

// 4-point Gauss-Legendre nodes and weights on [0, 1].
const GL4_01_X: [f64; 4] = [
    0.069_431_844_202_973_71,
    0.330_009_478_207_571_87,
    0.669_990_521_792_428_1,
    0.930_568_155_797_026_2,
];

const GL4_01_W: [f64; 4] = [
    0.173_927_422_568_726_92,
    0.326_072_577_431_273_1,
    0.326_072_577_431_273_1,
    0.173_927_422_568_726_92,
];

struct TanhSinhNode {
    z: f64,
    weight: f64,
}

static TANH_SINH_01: LazyLock<Vec<TanhSinhNode>> = LazyLock::new(|| {
    // Double-exponential quadrature on (0, 1): z(xi) = 1 / (1 + exp(-pi * sinh(xi))).
    let n_half = 64_isize;
    let h = 4.2 / (n_half as f64);
    let mut nodes = Vec::with_capacity((2 * n_half + 1) as usize);
    for k in -n_half..=n_half {
        let xi = (k as f64) * h;
        let sh = xi.sinh();
        let ch = xi.cosh();
        let arg = PI * sh;
        let half = 0.5 * arg;
        let z = if arg >= 0.0 {
            1.0 / (1.0 + (-arg).exp())
        } else {
            let e = arg.exp();
            e / (1.0 + e)
        };
        let denom = half.cosh();
        let weight = h * (0.25 * PI * ch) / (denom * denom);
        if z > 0.0 && z < 1.0 && weight > 1e-300 {
            nodes.push(TanhSinhNode { z, weight });
        }
    }
    nodes
});

/// Closed-form zero-coupon bond price `P(r_0, tau, theta_r, sigma_r)` in the Longstaff (1989)
/// Double-Square-Root (`DSR`) short-rate model (Burnecki et al. 2018, Eq. 15):
///
/// `dr_t = theta_r * (m_r - sqrt(r_t)) dt + sigma_r * sqrt(r_t) dW_t`, `m_r = sigma_r^2 / (4 * theta_r)`.
pub fn longstaff_dsr_zcb<T: Real>(
    r0: T,
    tau: T,
    theta_r: T,
    sigma_r: T,
) -> Result<T, CocoCatError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !r0.all_lanes_finite() || r0.val() < 0.0 {
            return Err(CocoCatError::InvalidRateParameter(
                "initial short rate r0 must be finite and non-negative",
            ));
        }
        if !tau.all_lanes_finite() || tau.val() < 0.0 {
            return Err(CocoCatError::InvalidRateParameter(
                "time to maturity tau must be finite and non-negative",
            ));
        }
        if !theta_r.all_lanes_finite() || theta_r.val() <= 0.0 {
            return Err(CocoCatError::InvalidRateParameter(
                "DSR speed parameter theta_r must be finite and strictly positive",
            ));
        }
        if !sigma_r.all_lanes_finite() || sigma_r.val() <= 0.0 {
            return Err(CocoCatError::InvalidRateParameter(
                "DSR volatility parameter sigma_r must be finite and strictly positive",
            ));
        }
        let price = scaled_dsr_log_discount(r0, T::one(), tau, theta_r, sigma_r).exp();
        if !price.all_lanes_finite() {
            return Err(CocoCatError::NonFiniteOutput);
        }
        Ok(price)
    })
}

/// Evaluates the log of `E[exp(-nu * \int_0^s r_u du)] = P_DSR(nu * r0, s, sqrt(nu) * theta_star, sqrt(nu) * sigma_r)`
/// using an algebraically factored representation free of `sqrt(nu)` or `1 / sigma_r^3` singularities
/// across all `nu >= 0` and `s >= 0`.
#[inline]
fn scaled_dsr_log_discount<T: Real>(r0: T, nu: T, s: T, theta_star: T, sigma_r: T) -> T {
    let z = if r0.val() == 0. { T::zero() } else { r0.sqrt() };
    dsr_log_discount(r0, z, nu, s, theta_star, sigma_r)
}

// The Gaussian root z is signed on a simulated path, with r = z^2.
fn dsr_log_discount<T: Real>(r0: T, z: T, nu: T, s: T, theta_star: T, sigma_r: T) -> T {
    let u2 = nu * sigma_r * sigma_r * s * s * 0.5;
    let (tanh_over_u, ln_cosh_term, c_kernel, a_cubic_kernel) = if u2.val().abs() < 1e-6 {
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        let u8 = u4 * u4;
        let toh =
            T::one() - u2 / 3.0 + u4 * (2.0 / 15.0) - u6 * (17.0 / 315.0) + u8 * (62.0 / 2835.0);
        let lnc = -T::from_f64(0.5) * (u2 * 0.5 - u4 / 12.0 + u6 / 45.0 - u8 * (17.0 / 2520.0));
        let ck = T::from_f64(0.5)
            * (T::one() - u2 * (5.0 / 12.0) + u4 * (61.0 / 360.0) - u6 * (277.0 / 4032.0));
        let ak = -T::from_f64(1.0 / 12.0) + u2 / 30.0 - u4 * (17.0 / 1260.0) + u6 * (31.0 / 5670.0);
        (toh, lnc, ck, ak)
    } else {
        let u = u2.sqrt();
        let e_neg_2u = (-u * 2.0).exp();
        let one_plus_e2 = T::one() + e_neg_2u;
        let toh = -(-u * 2.0).exp_m1() / (u * one_plus_e2);
        let lnc = -T::from_f64(0.5) * (u + e_neg_2u.ln_1p() - LN_2);
        let expm1_over_u = (-u).exp_m1() / u;
        let ck = expm1_over_u * expm1_over_u / one_plus_e2;
        let ak = (toh - T::one()) / (u2 * 4.0);
        (toh, lnc, ck, ak)
    };

    let b_term = -nu * r0 * s * tanh_over_u;
    let c_term = nu * theta_star * z * s * s * c_kernel;
    let ln_a = ln_cosh_term + nu * theta_star * theta_star * s * s * s * a_cubic_kernel;
    ln_a + b_term + c_term
}

/// Regularized lower incomplete gamma `P(a, x)` for `a > 0, x >= 0`.
pub fn regularized_lower_incomplete_gamma<T: Real>(a: T, x: T) -> T {
    ql_math::incomplete_gamma_p(a, x)
}

/// Returns `(L f_X)(u)` and `1 - (L f_X)(u)` without catastrophic cancellation for small `u`.
fn severity_laplace_and_deficit<T: Real>(
    severity: &CatSeverityLaw<T>,
    u: T,
) -> Result<(T, T), CocoCatError> {
    match *severity {
        CatSeverityLaw::Gamma { shape, rate } => {
            let shifted = rate + u;
            if !shifted.all_lanes_finite() || shifted.val() <= 0.0 {
                return Err(CocoCatError::DivergentSeverityLaplaceTransform(
                    "Gamma rate + tilt parameter must be strictly positive",
                ));
            }
            let log_l = -shape * (u / rate).ln_1p();
            let laplace = log_l.exp();
            let deficit = -log_l.exp_m1();
            Ok((laplace, deficit))
        }
        CatSeverityLaw::BurrTypeXii { alpha, c, scale } => {
            if !u.all_lanes_finite() || u.val() < 0.0 {
                return Err(CocoCatError::DivergentSeverityLaplaceTransform(
                    "heavy-tailed BurrTypeXii severity requires non-negative tilt alpha * (1 - nu) >= 0",
                ));
            }
            let inv_neg_alpha = -T::one() / alpha;
            let inv_c = T::one() / c;
            let mut deficit = T::zero();
            let mut direct = T::zero();
            let mut w_sum = 0.0_f64;
            for node in TANH_SINH_01.iter() {
                let q = scale * (T::from_f64(node.z).pow(inv_neg_alpha) - T::one()).pow(inv_c);
                let arg = -u * q;
                deficit -= arg.exp_m1() * node.weight;
                direct += arg.exp() * node.weight;
                w_sum += node.weight;
            }
            // Normalize against the unit quadrature sum (1.0 to < 1e-16).
            let norm = 1.0 / w_sum;
            let deficit = deficit * norm;
            let laplace = if (u * scale).val() < 0.5 {
                T::one() - deficit
            } else {
                direct * norm
            };
            Ok((laplace, deficit))
        }
        CatSeverityLaw::Pareto { alpha, xm } => {
            if !u.all_lanes_finite() || u.val() < 0.0 {
                return Err(CocoCatError::DivergentSeverityLaplaceTransform(
                    "heavy-tailed Pareto severity requires non-negative tilt alpha * (1 - nu) >= 0",
                ));
            }
            let inv_neg_alpha = -T::one() / alpha;
            let mut deficit = T::zero();
            let mut direct = T::zero();
            let mut w_sum = 0.0_f64;
            for node in TANH_SINH_01.iter() {
                let q = xm * T::from_f64(node.z).pow(inv_neg_alpha);
                let arg = -u * q;
                deficit -= arg.exp_m1() * node.weight;
                direct += arg.exp() * node.weight;
                w_sum += node.weight;
            }
            let norm = 1.0 / w_sum;
            let deficit = deficit * norm;
            let laplace = if (u * xm).val() < 0.5 {
                T::one() - deficit
            } else {
                direct * norm
            };
            Ok((laplace, deficit))
        }
    }
}

/// Evaluates unnormalized tilted density `exp(-u * x) * f_X(x)` for `x > 0`.
#[inline]
fn unnormalized_tilted_pdf<T: Real>(severity: &CatSeverityLaw<T>, u: T, x: T) -> T {
    match *severity {
        CatSeverityLaw::Gamma { .. } => unreachable!("Gamma has a closed-form tilted CDF"),
        CatSeverityLaw::BurrTypeXii { alpha, c, scale } => {
            let y = x / scale;
            let yc = y.pow(c);
            let pdf =
                (alpha * c / scale) * y.pow(c - T::one()) / (T::one() + yc).pow(alpha + T::one());
            (-u * x).exp() * pdf
        }
        CatSeverityLaw::Pareto { alpha, xm } => {
            if x.val() < xm.val() {
                T::zero()
            } else {
                let pdf = (alpha / xm) * (x / xm).pow(-alpha - T::one());
                (-u * x).exp() * pdf
            }
        }
    }
}

/// Tabulates exact tilted single-jump CDF values `F_X^(nu)(j * h)` for `j = 0..=max_idx`.
fn tabulate_tilted_cdf<T: Real>(
    severity: &CatSeverityLaw<T>,
    u: T,
    untilt: bool,
    laplace_u: T,
    h: T,
    max_idx: usize,
) -> Vec<T> {
    let mut cdf = Vec::with_capacity(max_idx + 1);
    cdf.push(T::zero());
    match *severity {
        CatSeverityLaw::Gamma { shape, rate } => {
            let beta_u = if untilt { rate } else { rate + u };
            for j in 1..=max_idx {
                cdf.push(regularized_lower_incomplete_gamma(
                    shape,
                    beta_u * h * (j as f64),
                ));
            }
        }
        CatSeverityLaw::BurrTypeXii { alpha, c, scale } if untilt => {
            for j in 1..=max_idx {
                let x = h * (j as f64);
                let surv = (T::one() + (x / scale).pow(c)).pow(-alpha);
                cdf.push(T::one() - surv);
            }
        }
        CatSeverityLaw::Pareto { alpha, xm } if untilt => {
            for j in 1..=max_idx {
                let x = h * (j as f64);
                if x.val() <= xm.val() {
                    cdf.push(T::zero());
                } else {
                    cdf.push(T::one() - (x / xm).pow(-alpha));
                }
            }
        }
        _ => {
            let inv_l = T::one() / laplace_u;
            let mut acc = T::zero();
            for j in 1..=max_idx {
                let a = h * ((j - 1) as f64);
                let b = h * (j as f64);
                let inc = integrate_tilted_cell(severity, u, a, b, j == 1) * inv_l;
                acc += inc;
                cdf.push(acc);
            }
        }
    }
    cdf
}

fn integrate_tilted_cell<T: Real>(
    severity: &CatSeverityLaw<T>,
    u: T,
    a: T,
    b: T,
    near_zero: bool,
) -> T {
    if let CatSeverityLaw::Pareto { xm, .. } = *severity {
        if b.val() <= xm.val() {
            return T::zero();
        }
        if a.val() < xm.val() {
            return integrate_tilted_smooth_panel(severity, u, xm, b);
        }
    }
    if near_zero {
        // Quadratic substitution x = b * t^2 regularizes integrable x^(c - 1) singularities at x = 0.
        let mut sum = T::zero();
        for k in 0..16 {
            let t = 0.5 * (GL16_X[k] + 1.0);
            let w = 0.5 * GL16_W[k];
            let x = b * (t * t);
            let dx_dt = b * (2.0 * t);
            sum += unnormalized_tilted_pdf(severity, u, x) * dx_dt * w;
        }
        sum
    } else {
        integrate_tilted_smooth_panel(severity, u, a, b)
    }
}

#[inline]
fn integrate_tilted_smooth_panel<T: Real>(severity: &CatSeverityLaw<T>, u: T, a: T, b: T) -> T {
    let width = b - a;
    let mut sum = T::zero();
    for k in 0..4 {
        let x = a + width * GL4_01_X[k];
        sum += unnormalized_tilted_pdf(severity, u, x) * GL4_01_W[k];
    }
    sum * width
}

/// Generic in-place Cooley-Tukey radix-2 FFT over `(T, T)` complex pairs.
fn fft_radix2_in_place<T: Real>(buf: &mut [(T, T)], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = sign * TAU / (len as f64);
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let theta = angle_step * (k as f64);
                let (w_im, w_re) = theta.sin_cos();
                let u = buf[start + k];
                let v = buf[start + k + half];
                let t_re = v.0 * w_re - v.1 * w_im;
                let t_im = v.0 * w_im + v.1 * w_re;
                buf[start + k] = (u.0 + t_re, u.1 + t_im);
                buf[start + k + half] = (u.0 - t_re, u.1 - t_im);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for item in buf.iter_mut() {
            item.0 = item.0 * inv_n;
            item.1 = item.1 * inv_n;
        }
    }
}

struct DampedFftLevel<T: Real> {
    m_len: usize,
    p_hat: Vec<(T, T)>,
    readout_hat: Vec<(f64, f64)>,
}

impl<T: Real> DampedFftLevel<T> {
    fn from_cdf_stride(cdf_fine: &[T], stride: usize, m_len: usize, j_idx: usize) -> Self {
        let gamma = 27.5 / (m_len as f64);
        let mut buf = vec![(T::zero(), T::zero()); m_len];
        buf[0].0 = cdf_fine[stride] * 0.5;
        let max_mass_j = j_idx + 1;
        for j in 1..=max_mass_j {
            let p_j = (cdf_fine[(j + 1) * stride] - cdf_fine[(j - 1) * stride]) * 0.5;
            buf[j].0 = p_j * (-gamma * (j as f64)).exp();
        }
        fft_radix2_in_place(&mut buf, false);
        let half = m_len >> 1;
        buf.truncate(half + 1);

        let mut readout = vec![(0.0_f64, 0.0_f64); m_len];
        for (j, slot) in readout.iter_mut().enumerate().take(j_idx) {
            slot.0 = (gamma * (j as f64)).exp();
        }
        readout[j_idx].0 = 0.5 * (gamma * (j_idx as f64)).exp();
        fft_radix2_in_place(&mut readout, false);
        readout.truncate(half + 1);

        Self {
            m_len,
            p_hat: buf,
            readout_hat: readout,
        }
    }

    #[inline]
    fn parseval_readout(&self, q_hat: &[(T, T)]) -> T {
        let half = self.m_len >> 1;
        let mut sum = self.p_zero_or_term(0, q_hat[0]) + self.p_zero_or_term(half, q_hat[half]);
        let mut pair_sum = T::zero();
        for m in 1..half {
            let (a_re, a_im) = self.readout_hat[m];
            let (q_re, q_im) = q_hat[m];
            pair_sum += q_re * a_re + q_im * a_im;
        }
        sum += pair_sum * 2.0;
        sum * (1.0 / (self.m_len as f64))
    }

    #[inline]
    fn p_zero_or_term(&self, idx: usize, q: (T, T)) -> T {
        q.0 * self.readout_hat[idx].0
    }

    fn survival_and_neg_deriv(&self, lambda_int: T) -> (T, T) {
        let half = self.m_len >> 1;
        let mut surv_acc = T::zero();
        let mut deriv_acc = T::zero();
        for m in 0..=half {
            let (p_re, p_im) = self.p_hat[m];
            let d_re = p_re - T::one();
            let d_im = p_im;
            let w_re = lambda_int * d_re;
            let w_im = lambda_int * d_im;
            let exp_r = w_re.exp();
            let q_re = exp_r * w_im.cos();
            let q_im = exp_r * w_im.sin();
            // q' = (p_hat - 1) * q
            let qp_re = d_re * q_re - d_im * q_im;
            let qp_im = d_re * q_im + d_im * q_re;

            let (a_re, a_im) = self.readout_hat[m];
            let mult = if m == 0 || m == half { 1.0 } else { 2.0 };
            surv_acc += (q_re * a_re + q_im * a_im) * mult;
            deriv_acc -= (qp_re * a_re + qp_im * a_im) * mult;
        }
        let inv_m = 1.0 / (self.m_len as f64);
        (surv_acc * inv_m, deriv_acc * inv_m)
    }

    fn n_fold_convolutions(&self, max_n: usize) -> Result<Vec<T>, CocoCatError> {
        let half = self.m_len >> 1;
        let mut powers = vec![(T::one(), T::zero()); half + 1];
        let mut out = convolution_buffer(max_n)?;
        out.push(T::one());
        for _ in 1..=max_n {
            for (pw, &ph) in powers.iter_mut().zip(&self.p_hat) {
                let re = pw.0 * ph.0 - pw.1 * ph.1;
                let im = pw.0 * ph.1 + pw.1 * ph.0;
                *pw = (re, im);
            }
            out.push(self.parseval_readout(&powers));
        }
        Ok(out)
    }
}

fn convolution_buffer<T>(max_n: usize) -> Result<Vec<T>, CocoCatError> {
    let count = max_n
        .checked_add(1)
        .filter(|&n| n <= MAX_BUFFER_BYTES / size_of::<T>())
        .ok_or(CocoCatError::InvalidNumericalConfig(
            "convolution table exceeds 256 MiB",
        ))?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(count).map_err(|_| {
        CocoCatError::InvalidNumericalConfig("unable to allocate convolution table")
    })?;
    Ok(buffer)
}

enum RenewalRequest {
    Convolutions(usize),
    Compound(f64),
}

#[derive(Copy, Clone)]
enum RenewalQuantity {
    Survival,
    Trigger,
    Density,
}

enum TiltedRenewalOracle<T: Real> {
    PoissonSeries {
        convs: Vec<T>,
        // Gamma CDFs near one are stored as upper tails to retain rare triggers.
        upper_terms: usize,
    },
    LargeIntensityFft {
        fine: DampedFftLevel<T>,
        coarse: DampedFftLevel<T>,
        coarsest: Option<DampedFftLevel<T>>,
        use_richardson: bool,
    },
}

#[inline]
fn romberg3<T: Real>(s0: T, s1: T, s2: T) -> T {
    (s0 * 64.0 - s1 * 20.0 + s2) * (1.0 / 45.0)
}

impl<T: Real> TiltedRenewalOracle<T> {
    fn build(
        severity: &CatSeverityLaw<T>,
        u: T,
        untilt: bool,
        laplace_u: T,
        threshold_d: T,
        request: RenewalRequest,
        method: SeverityConvolutionMethod,
    ) -> Result<Self, CocoCatError> {
        let resolved = match method {
            SeverityConvolutionMethod::Auto => match severity {
                CatSeverityLaw::Gamma { .. } => SeverityConvolutionMethod::ClosedFormGamma,
                CatSeverityLaw::BurrTypeXii { .. } | CatSeverityLaw::Pareto { .. } => {
                    SeverityConvolutionMethod::DampedFft { grid_power: 12 }
                }
            },
            other => other,
        };

        let max_n = match request {
            RenewalRequest::Convolutions(n) => Some(n),
            RenewalRequest::Compound(mean) => {
                if !mean.is_finite() || mean < 0.0 {
                    return Err(CocoCatError::InvalidNumericalConfig(
                        "invalid integrated intensity",
                    ));
                }
                if matches!(resolved, SeverityConvolutionMethod::DampedFft { .. }) && mean > 120.0 {
                    None
                } else {
                    // One additional convolution for the density's forward difference.
                    Some((mean + 12.0 * (mean + 1.0).sqrt() + 43.0).ceil() as usize)
                }
            }
        };
        match resolved {
            SeverityConvolutionMethod::ClosedFormGamma => match *severity {
                CatSeverityLaw::Gamma { shape, rate } => {
                    let z = (rate + u) * threshold_d;
                    let max_n = max_n.expect("Gamma uses a finite renewal table");
                    let mut convs = convolution_buffer(max_n)?;
                    let upper_terms = if matches!(request, RenewalRequest::Compound(_)) {
                        ((z.val() / shape.val()) as usize).min(max_n) + 1
                    } else {
                        0
                    };
                    convs.push(if upper_terms == 0 {
                        T::one()
                    } else {
                        T::zero()
                    });
                    for n in 1..=max_n {
                        let a = shape * (n as f64);
                        let v = if n < upper_terms {
                            ql_math::incomplete_gamma_q(a, z)
                        } else {
                            regularized_lower_incomplete_gamma(a, z)
                        };
                        if !v.all_lanes_finite() {
                            return Err(CocoCatError::NonFiniteOutput);
                        }
                        convs.push(v);
                    }
                    Ok(Self::PoissonSeries { convs, upper_terms })
                }
                _ => Err(CocoCatError::InvalidNumericalConfig(
                    "ClosedFormGamma convolution is only valid for CatSeverityLaw::Gamma",
                )),
            },
            SeverityConvolutionMethod::DampedFft { grid_power } => {
                if !(6..=16).contains(&grid_power) {
                    return Err(CocoCatError::InvalidNumericalConfig(
                        "DampedFft grid_power must lie in 6..=16",
                    ));
                }
                let m_fine = 1_usize << grid_power;
                if max_n.is_some_and(|n| n.checked_mul(m_fine).is_none()) {
                    return Err(CocoCatError::InvalidNumericalConfig(
                        "excessive FFT convolution work",
                    ));
                }
                let j_fine = 3 * (m_fine >> 3);
                let h_fine = threshold_d * (1.0 / (j_fine as f64));
                let cdf_fine =
                    tabulate_tilted_cdf(severity, u, untilt, laplace_u, h_fine, j_fine + 12);
                let fine = DampedFftLevel::from_cdf_stride(&cdf_fine, 1, m_fine, j_fine);
                let coarse =
                    DampedFftLevel::from_cdf_stride(&cdf_fine, 2, m_fine >> 1, j_fine >> 1);
                // Pareto has a derivative kink at x = xm, whereas Gamma and BurrTypeXii are C^infinity on (0, infinity).
                let use_richardson = !matches!(severity, CatSeverityLaw::Pareto { .. });
                let coarsest = (use_richardson && grid_power >= 8).then(|| {
                    DampedFftLevel::from_cdf_stride(&cdf_fine, 4, m_fine >> 2, j_fine >> 2)
                });

                if let Some(max_n) = max_n {
                    let mut convs = fine.n_fold_convolutions(max_n)?;
                    if use_richardson {
                        let lower = coarse.n_fold_convolutions(max_n)?;
                        if let Some(cr2) = coarsest {
                            let lowest = cr2.n_fold_convolutions(max_n)?;
                            for n in 1..=max_n {
                                convs[n] = romberg3(convs[n], lower[n], lowest[n]);
                            }
                        } else {
                            for n in 1..=max_n {
                                convs[n] = (convs[n] * 4.0 - lower[n]) * (1.0 / 3.0);
                            }
                        }
                    }
                    if !convs.iter().all(|v| v.all_lanes_finite()) {
                        return Err(CocoCatError::NonFiniteOutput);
                    }
                    Ok(Self::PoissonSeries {
                        convs,
                        upper_terms: 0,
                    })
                } else {
                    Ok(Self::LargeIntensityFft {
                        fine,
                        coarse,
                        coarsest,
                        use_richardson,
                    })
                }
            }
            SeverityConvolutionMethod::Auto => unreachable!(),
        }
    }

    fn evaluate(&self, lambda_int: T, quantity: RenewalQuantity) -> T {
        match self {
            Self::PoissonSeries { convs, upper_terms } => {
                poisson_series_eval(lambda_int, convs, *upper_terms, quantity)
            }
            Self::LargeIntensityFft {
                fine,
                coarse,
                coarsest,
                use_richardson,
            } => {
                let evaluate = |level: &DampedFftLevel<T>| {
                    let (survival, density) = level.survival_and_neg_deriv(lambda_int);
                    if matches!(quantity, RenewalQuantity::Density) {
                        density
                    } else {
                        survival
                    }
                };
                let f = evaluate(fine);
                let value = if let Some(cr2) = coarsest {
                    romberg3(f, evaluate(coarse), evaluate(cr2))
                } else if *use_richardson {
                    (f * 4.0 - evaluate(coarse)) * (1.0 / 3.0)
                } else {
                    f
                };
                if matches!(quantity, RenewalQuantity::Trigger) {
                    T::one() - value
                } else {
                    value
                }
            }
        }
    }

    fn survival(&self, lambda_int: T) -> T {
        self.evaluate(lambda_int, RenewalQuantity::Survival)
    }

    fn trigger_probability(&self, lambda_int: T) -> T {
        self.evaluate(lambda_int, RenewalQuantity::Trigger)
    }

    fn trigger_density(&self, lambda_rate: T, lambda_int: T) -> T {
        lambda_rate * self.evaluate(lambda_int, RenewalQuantity::Density)
    }
}

fn poisson_series_eval<T: Real>(
    lambda_int: T,
    convs: &[T],
    upper_terms: usize,
    quantity: RenewalQuantity,
) -> T {
    let n_terms = convs.len() - usize::from(matches!(quantity, RenewalQuantity::Density));
    let coefficient = |n: usize, upper: bool| {
        if (n < upper_terms) == upper {
            convs[n]
        } else {
            T::one() - convs[n]
        }
    };
    let mut sum = T::zero();
    for n in 0..n_terms {
        let w = ql_math::poisson_pmf(n as u64, lambda_int);
        let coeff = match quantity {
            RenewalQuantity::Survival => coefficient(n, false),
            RenewalQuantity::Trigger => coefficient(n, true),
            RenewalQuantity::Density if n < upper_terms => {
                coefficient(n + 1, true) - coefficient(n, true)
            }
            RenewalQuantity::Density => coefficient(n, false) - coefficient(n + 1, false),
        };
        sum += w * coeff;
    }
    sum
}

/// Evaluates `(F_X^(nu))^(n*)(D)` for `n = 0..=max_n` under exponential tilt `u >= 0`.
/// Each output table is limited to 256 MiB.
pub fn evaluate_tilted_severity_convolutions<T: Real>(
    severity: &CatSeverityLaw<T>,
    tilt_u: T,
    threshold_d: T,
    max_n: usize,
    method: SeverityConvolutionMethod,
) -> Result<Vec<T>, CocoCatError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_severity_params(severity)?;
        if !threshold_d.all_lanes_finite() || threshold_d.val() <= 0.0 {
            return Err(CocoCatError::InvalidCatastropheParameter(
                "trigger threshold D must be finite and strictly positive",
            ));
        }
        let (laplace_u, _) = severity_laplace_and_deficit(severity, tilt_u)?;
        match TiltedRenewalOracle::build(
            severity,
            tilt_u,
            false,
            laplace_u,
            threshold_d,
            RenewalRequest::Convolutions(max_n),
            method,
        )? {
            TiltedRenewalOracle::PoissonSeries { convs, .. } => Ok(convs),
            TiltedRenewalOracle::LargeIntensityFft { .. } => {
                unreachable!("explicit convolution count")
            }
        }
    })
}

fn validate_severity_params<T: Real>(severity: &CatSeverityLaw<T>) -> Result<(), CocoCatError> {
    match *severity {
        CatSeverityLaw::Gamma { shape, rate } => {
            if !shape.all_lanes_finite()
                || shape.val() <= 0.0
                || !rate.all_lanes_finite()
                || rate.val() <= 0.0
            {
                return Err(CocoCatError::InvalidCatastropheParameter(
                    "Gamma severity requires finite shape > 0 and rate > 0",
                ));
            }
        }
        CatSeverityLaw::BurrTypeXii { alpha, c, scale } => {
            if !alpha.all_lanes_finite()
                || alpha.val() <= 0.0
                || !c.all_lanes_finite()
                || c.val() <= 0.0
                || !scale.all_lanes_finite()
                || scale.val() <= 0.0
            {
                return Err(CocoCatError::InvalidCatastropheParameter(
                    "BurrTypeXii severity requires finite alpha > 0, c > 0, and scale > 0",
                ));
            }
        }
        CatSeverityLaw::Pareto { alpha, xm } => {
            if !alpha.all_lanes_finite()
                || alpha.val() <= 0.0
                || !xm.all_lanes_finite()
                || xm.val() <= 0.0
            {
                return Err(CocoCatError::InvalidCatastropheParameter(
                    "Pareto severity requires finite alpha > 0 and xm > 0",
                ));
            }
        }
    }
    Ok(())
}

impl<T: Real> IlCocoCatSpec<T> {
    /// Validate all contractual, rate, equity, catastrophe, and numerical domain constraints.
    pub fn validate(&self) -> Result<(f64, T), CocoCatError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.face_value.all_lanes_finite() || self.face_value.val() <= 0.0 {
                return Err(CocoCatError::InvalidContract(
                    "face_value must be finite and strictly positive",
                ));
            }
            if !self.maturity.all_lanes_finite() || self.maturity.val() <= 0.0 {
                return Err(CocoCatError::InvalidContract(
                    "maturity must be finite and strictly positive",
                ));
            }
            if !self.r0.all_lanes_finite() || self.r0.val() < 0.0 {
                return Err(CocoCatError::InvalidRateParameter(
                    "r0 must be finite and non-negative",
                ));
            }
            if !self.theta_r.all_lanes_finite() || self.theta_r.val() <= 0.0 {
                return Err(CocoCatError::InvalidRateParameter(
                    "theta_r must be finite and strictly positive",
                ));
            }
            if !self.sigma_r.all_lanes_finite() || self.sigma_r.val() <= 0.0 {
                return Err(CocoCatError::InvalidRateParameter(
                    "sigma_r must be finite and strictly positive",
                ));
            }
            if !self.spot.all_lanes_finite() || self.spot.val() <= 0.0 {
                return Err(CocoCatError::InvalidEquityParameter(
                    "spot must be finite and strictly positive",
                ));
            }
            if !self.sigma_s.all_lanes_finite() || self.sigma_s.val() < 0.0 {
                return Err(CocoCatError::InvalidEquityParameter(
                    "sigma_s must be finite and non-negative",
                ));
            }
            if !self.rho.all_lanes_finite() || self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
                return Err(CocoCatError::InvalidEquityParameter(
                    "rho must lie strictly inside (-1, 1)",
                ));
            }
            if !self.alpha_dilution.all_lanes_finite() {
                return Err(CocoCatError::InvalidEquityParameter(
                    "alpha_dilution must be finite",
                ));
            }
            if !self.trigger_threshold.all_lanes_finite() || self.trigger_threshold.val() <= 0.0 {
                return Err(CocoCatError::InvalidCatastropheParameter(
                    "trigger_threshold D must be finite and strictly positive",
                ));
            }
            if !self.conversion_fraction.all_lanes_finite()
                || !(0.0..=1.0).contains(&self.conversion_fraction.val())
            {
                return Err(CocoCatError::InvalidContract(
                    "conversion_fraction zeta must lie in [0, 1]",
                ));
            }
            if !self.write_down_recovery.all_lanes_finite()
                || !(0.0..=1.0).contains(&self.write_down_recovery.val())
            {
                return Err(CocoCatError::InvalidContract(
                    "write_down_recovery must lie in [0, 1]",
                ));
            }

            let nu_eff = match self.conversion_rule {
                ConversionPriceRule::FixedStrike(k) => {
                    if !k.all_lanes_finite() || k.val() <= 0.0 {
                        return Err(CocoCatError::InvalidContract(
                            "FixedStrike conversion price K must be finite and strictly positive",
                        ));
                    }
                    T::zero()
                }
                ConversionPriceRule::SpotPower { strike_coeff, nu } => {
                    if !strike_coeff.all_lanes_finite() || strike_coeff.val() <= 0.0 {
                        return Err(CocoCatError::InvalidContract(
                            "SpotPower strike_coeff must be finite and strictly positive",
                        ));
                    }
                    if !nu.all_lanes_finite() || !(0.0..=1.0).contains(&nu.val()) {
                        return Err(CocoCatError::InvalidContract(
                            "SpotPower exponent nu must lie in [0, 1]",
                        ));
                    }
                    nu
                }
            };

            let theta_star =
                self.theta_r - self.sigma_r * self.rho * self.sigma_s * (T::one() - nu_eff);
            if !theta_star.all_lanes_finite() || theta_star.val() <= 0.0 {
                return Err(CocoCatError::NonPositiveGirsanovDrift);
            }

            validate_coupons(&self.coupons, self.maturity.val())?;
            let max_lambda = self.intensity.validate_on_horizon(self.maturity)?;
            validate_severity_params(&self.severity)?;

            // Check both untilt equity compensator Lf_X(alpha) and tilted Lf_X(alpha * (1 - nu)).
            let _ = severity_laplace_and_deficit(&self.severity, self.alpha_dilution)?;
            let _ = severity_laplace_and_deficit(
                &self.severity,
                self.alpha_dilution * (T::one() - nu_eff),
            )?;

            if self.time_quadrature_nodes == 0
                || self
                    .time_quadrature_nodes
                    .checked_next_multiple_of(16)
                    .is_none()
            {
                return Err(CocoCatError::InvalidNumericalConfig(
                    "time_quadrature_nodes must specify a representable positive panel count",
                ));
            }
            if let SeverityConvolutionMethod::DampedFft { grid_power } = self.convolution_method
                && !(6..=16).contains(&grid_power)
            {
                return Err(CocoCatError::InvalidNumericalConfig(
                    "DampedFft grid_power must lie in 6..=16",
                ));
            }
            if matches!(
                self.convolution_method,
                SeverityConvolutionMethod::ClosedFormGamma
            ) && !matches!(self.severity, CatSeverityLaw::Gamma { .. })
            {
                return Err(CocoCatError::InvalidNumericalConfig(
                    "ClosedFormGamma convolution is only valid for CatSeverityLaw::Gamma",
                ));
            }

            Ok((max_lambda, theta_star))
        })
    }
}

fn validate_coupons<T: Real>(
    coupons: &CocoCatCouponSchedule<T>,
    maturity: f64,
) -> Result<(), CocoCatError> {
    match coupons {
        CocoCatCouponSchedule::ZeroCoupon => Ok(()),
        CocoCatCouponSchedule::Continuous { coupon_rate } => {
            if !coupon_rate.all_lanes_finite() || coupon_rate.val() < 0.0 {
                return Err(CocoCatError::InvalidContract(
                    "continuous coupon_rate must be finite and non-negative",
                ));
            }
            Ok(())
        }
        CocoCatCouponSchedule::DiscreteFixed {
            coupon_rate,
            payment_times,
        } => {
            if !coupon_rate.all_lanes_finite() || coupon_rate.val() < 0.0 {
                return Err(CocoCatError::InvalidContract(
                    "discrete coupon_rate must be finite and non-negative",
                ));
            }
            validate_payment_times(payment_times, maturity)
        }
        CocoCatCouponSchedule::DiscreteFloatingSpread {
            spread,
            payment_times,
        } => {
            if !spread.all_lanes_finite() || spread.val() < 0.0 {
                return Err(CocoCatError::InvalidContract(
                    "floating coupon spread must be finite and non-negative",
                ));
            }
            validate_payment_times(payment_times, maturity)
        }
    }
}

fn validate_payment_times(times: &[f64], maturity: f64) -> Result<(), CocoCatError> {
    if times.is_empty()
        || times.iter().any(|&t| !t.is_finite() || t <= 0.0)
        || times.windows(2).any(|w| w[1] <= w[0])
        || *times.last().unwrap_or(&0.0) > maturity
    {
        return Err(CocoCatError::InvalidContract(
            "coupon payment_times must be non-empty, strictly increasing, positive, and <= maturity",
        ));
    }
    Ok(())
}

/// Integrates a smooth integrand `f(s)` over `[0, maturity]` via composite 16-point Gauss-Legendre quadrature.
fn integrate_composite_gl16<T: Real>(
    maturity: T,
    total_nodes: usize,
    mut f: impl FnMut(T) -> T,
) -> T {
    let panels = total_nodes.div_ceil(16).max(1);
    let panel_width = maturity * (1.0 / (panels as f64));
    let half_w = panel_width * 0.5;
    let mut total = T::zero();
    for p in 0..panels {
        let mid = panel_width * ((p as f64) + 0.5);
        for k in 0..16 {
            let s = mid + half_w * GL16_X[k];
            total += f(s) * GL16_W[k];
        }
    }
    total * half_w
}

/// Analytical valuation of an index-linked `CocoCat` bond via Burnecki, Giuricich & Palmowski
/// (2018, Theorems 4 & 5). The gamma renewal table is limited to 256 MiB.
pub fn price_il_cococat_bond<T: Real>(
    spec: &IlCocoCatSpec<T>,
) -> Result<IlCocoCatReport<T>, CocoCatError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (_, theta_star) = spec.validate()?;
        let lambda_mat = spec.intensity.integrated_rate(spec.maturity);
        let rn_oracle = TiltedRenewalOracle::build(
            &spec.severity,
            T::zero(),
            true,
            T::one(),
            spec.trigger_threshold,
            RenewalRequest::Compound(lambda_mat.val()),
            spec.convolution_method,
        )?;

        let surv_mat = rn_oracle.survival(lambda_mat);
        let rn_trig_prob = rn_oracle.trigger_probability(lambda_mat);
        let log_df = |t| scaled_dsr_log_discount(spec.r0, T::one(), t, spec.theta_r, spec.sigma_r);
        let zcb_mat = log_df(spec.maturity).exp();

        let redemption_survival_pv = spec.face_value
            * zcb_mat
            * (surv_mat
                + (T::one() - spec.conversion_fraction) * spec.write_down_recovery * rn_trig_prob);

        let coupon_stream_pv = match &spec.coupons {
            CocoCatCouponSchedule::ZeroCoupon => T::zero(),
            CocoCatCouponSchedule::Continuous { coupon_rate } => {
                spec.face_value
                    * *coupon_rate
                    * integrate_composite_gl16(spec.maturity, spec.time_quadrature_nodes, |s| {
                        let lam_s = spec.intensity.integrated_rate(s);
                        let surv_s = rn_oracle.survival(lam_s);
                        log_df(s).exp() * surv_s
                    })
            }
            CocoCatCouponSchedule::DiscreteFixed {
                coupon_rate: rate,
                payment_times,
            }
            | CocoCatCouponSchedule::DiscreteFloatingSpread {
                spread: rate,
                payment_times,
            } => {
                let floating = matches!(
                    spec.coupons,
                    CocoCatCouponSchedule::DiscreteFloatingSpread { .. }
                );
                let (mut pv, mut prev, mut prev_log) = (T::zero(), 0., T::zero());
                for &ti in payment_times {
                    let t = T::from_f64(ti);
                    let survival = rn_oracle.survival(spec.intensity.integrated_rate(t));
                    let log = log_df(t);
                    // The discounted reset is P(0, prev) - P(0, t).
                    let reset = if floating {
                        -prev_log.exp() * (log - prev_log).exp_m1()
                    } else {
                        T::zero()
                    };
                    pv += spec.face_value * survival * (reset + *rate * (ti - prev) * log.exp());
                    prev = ti;
                    prev_log = log;
                }
                pv
            }
        };

        let (laplace_alpha, deficit_alpha) =
            severity_laplace_and_deficit(&spec.severity, spec.alpha_dilution)?;

        let (conversion_equity_pv, tilted_trigger_prob) = match spec.conversion_rule {
            ConversionPriceRule::FixedStrike(strike) => {
                // Theorem 5: rate-independent exact reduction under u = alpha.
                let lambda_mat_0 = laplace_alpha * lambda_mat;
                let tilted_oracle = TiltedRenewalOracle::build(
                    &spec.severity,
                    spec.alpha_dilution,
                    false,
                    laplace_alpha,
                    spec.trigger_threshold,
                    RenewalRequest::Compound(lambda_mat_0.val()),
                    spec.convolution_method,
                )?;
                let p0_trig = tilted_oracle.trigger_probability(lambda_mat_0);
                let conv_pv =
                    spec.face_value * spec.conversion_fraction * (spec.spot / strike) * p0_trig;
                (conv_pv, p0_trig)
            }
            ConversionPriceRule::SpotPower { strike_coeff, nu } => {
                // Theorem 4: dual Palmowski-Rolski tilt u = alpha * (1 - nu) + correlated Girsanov DSR reduction.
                let one_minus_nu = T::one() - nu;
                let tilt_u = spec.alpha_dilution * one_minus_nu;
                let (laplace_u, deficit_u) = severity_laplace_and_deficit(&spec.severity, tilt_u)?;
                let lambda_mat_nu = laplace_u * lambda_mat;
                let tilted_oracle = TiltedRenewalOracle::build(
                    &spec.severity,
                    tilt_u,
                    false,
                    laplace_u,
                    spec.trigger_threshold,
                    RenewalRequest::Compound(lambda_mat_nu.val()),
                    spec.convolution_method,
                )?;
                let p_nu_trig = tilted_oracle.trigger_probability(lambda_mat_nu);
                let spot_factor = spec.spot.pow(one_minus_nu) / strike_coeff;
                let half_sig2_nu = spec.sigma_s * spec.sigma_s * nu * one_minus_nu * 0.5;
                let phi_coeff = one_minus_nu * deficit_alpha - deficit_u;
                let log_weight = |s, lam| {
                    let log_zcb = scaled_dsr_log_discount(spec.r0, nu, s, theta_star, spec.sigma_r);
                    log_zcb - half_sig2_nu * s + phi_coeff * lam
                };
                // Near the fixed-strike limit integrate only the variation of
                // the payoff. The renewal law gives the constant term exactly.
                let centered = log_weight(spec.maturity, lambda_mat).val().abs() < LN_2;
                let base = if centered { p_nu_trig } else { T::zero() };
                let integral = base
                    + integrate_composite_gl16(spec.maturity, spec.time_quadrature_nodes, |s| {
                        let lam_s = spec.intensity.integrated_rate(s);
                        let rate_s = spec.intensity.rate_at(s);
                        let w = log_weight(s, lam_s);
                        let value = if centered { w.exp_m1() } else { w.exp() };
                        value * tilted_oracle.trigger_density(laplace_u * rate_s, laplace_u * lam_s)
                    });
                let conv_pv = spec.face_value * spec.conversion_fraction * spot_factor * integral;
                (conv_pv, p_nu_trig)
            }
        };

        let total_price = redemption_survival_pv + conversion_equity_pv + coupon_stream_pv;
        let report = IlCocoCatReport {
            total_price,
            redemption_survival_pv,
            conversion_equity_pv,
            coupon_stream_pv,
            risk_neutral_trigger_prob: rn_trig_prob,
            tilted_trigger_prob,
        };
        if ![
            report.total_price,
            report.redemption_survival_pv,
            report.conversion_equity_pv,
            report.coupon_stream_pv,
            report.risk_neutral_trigger_prob,
            report.tilted_trigger_prob,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(CocoCatError::NonFiniteOutput);
        }
        Ok(report)
    })
}

pub(crate) struct PhiloxStream {
    rng: PhiloxRng,
    path: u64,
    step: u32,
    invert: bool,
    u_buf: [f64; 4],
    u_idx: usize,
    n_buf: [f64; 4],
    n_idx: usize,
}

impl PhiloxStream {
    #[inline]
    pub(crate) fn new(seed: u64, path: u64, invert: bool) -> Self {
        Self::from_rng(PhiloxRng::new(seed), path, invert)
    }

    #[inline]
    pub(crate) fn from_rng(rng: PhiloxRng, path: u64, invert: bool) -> Self {
        Self {
            rng,
            path,
            step: 0,
            invert,
            u_buf: [0.0; 4],
            u_idx: 4,
            n_buf: [0.0; 4],
            n_idx: 4,
        }
    }

    #[inline]
    pub(crate) fn next_uniform(&mut self) -> f64 {
        if self.u_idx >= 4 {
            self.u_buf = self.rng.uniform4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.u_idx = 0;
        }
        let u = self.u_buf[self.u_idx];
        self.u_idx += 1;
        if self.invert { 1.0 - u } else { u }
    }

    #[inline]
    pub(crate) fn next_normal(&mut self) -> f64 {
        if self.n_idx >= 4 {
            self.n_buf = self.rng.normal4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.n_idx = 0;
        }
        let z = self.n_buf[self.n_idx];
        self.n_idx += 1;
        if self.invert { -z } else { z }
    }

    #[inline]
    pub(crate) fn next_exponential(&mut self, lambda: f64) -> f64 {
        -self.next_uniform().ln() / lambda
    }

    /// Marsaglia & Tsang (2000) Gamma(shape, 1) sampler for `shape >= 1`.
    fn sample_gamma_ge_one(&mut self, shape: f64) -> f64 {
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_normal();
            let one_plus_cz = 1.0 + c * z;
            if one_plus_cz <= 0.0 {
                continue;
            }
            let v = one_plus_cz * one_plus_cz * one_plus_cz;
            let u = self.next_uniform();
            let z2 = z * z;
            if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Exact Marsaglia & Tsang (2000) Gamma sampler with Stuart boosting for `shape < 1`.
    pub(crate) fn next_gamma(&mut self, shape: f64, rate: f64) -> f64 {
        if shape < 1.0 {
            let g = self.sample_gamma_ge_one(shape + 1.0);
            let u = self.next_uniform();
            return g * u.powf(1.0 / shape) / rate;
        }
        self.sample_gamma_ge_one(shape) / rate
    }

    /// Exact log-Gamma(shape, 1) draw using Marsaglia & Tsang for `shape >= 1`
    /// and `log(Gamma(shape + 1)) + ln(U) / shape` for `0 < shape < 1`.
    pub(crate) fn next_log_gamma(&mut self, shape: f64) -> f64 {
        let (a, boost) = if shape < 1.0 {
            (shape + 1.0, self.next_uniform().ln() / shape)
        } else {
            (shape, 0.0)
        };
        self.sample_gamma_ge_one(a).ln() + boost
    }
}

fn sample_severity_f64(stream: &mut PhiloxStream, severity: &CatSeverityLaw<f64>) -> f64 {
    match *severity {
        CatSeverityLaw::Gamma { shape, rate } => stream.next_gamma(shape, rate),
        CatSeverityLaw::BurrTypeXii { alpha, c, scale } => {
            let u = stream.next_uniform();
            scale * (u.powf(-1.0 / alpha) - 1.0).powf(1.0 / c)
        }
        CatSeverityLaw::Pareto { alpha, xm } => {
            let u = stream.next_uniform();
            xm * u.powf(-1.0 / alpha)
        }
    }
}

/// Exact Lewis-Shedler thinning for first threshold passage `(tau, L_tau)` on `(0, maturity]`.
fn sample_cat_trigger_event(
    stream: &mut PhiloxStream,
    spec: &IlCocoCatSpec<f64>,
    max_lambda: f64,
) -> Result<Option<(f64, f64)>, CocoCatError> {
    let mut t = 0.0_f64;
    let mut loss = 0.0_f64;
    loop {
        let next = t + stream.next_exponential(max_lambda);
        if next <= t {
            return Err(CocoCatError::InvalidNumericalConfig(
                "arrival clock cannot advance",
            ));
        }
        t = next;
        if t > spec.maturity {
            return Ok(None);
        }
        let accept = match spec.intensity {
            CatIntensitySchedule::Constant(_) => true,
            CatIntensitySchedule::SeasonalTrend { .. } => {
                stream.next_uniform() * max_lambda <= spec.intensity.rate_at(t)
            }
        };
        if accept {
            loss += sample_severity_f64(stream, &spec.severity);
            if loss >= spec.trigger_threshold {
                return Ok(Some((t, loss)));
            }
        }
    }
}

/// Reference 3-factor `(r_t, S_t, L_t)` Monte Carlo simulation under `Q = Q_F x P_C`.
///
/// Uses exact Lewis-Shedler catastrophe arrival thinning, exact Marsaglia-Tsang / inverse-CDF
/// severity draws, and the exact Beaglehole-Tenney Gaussian representation `r_t = z_t^2` with
/// Brownian-bridge Simpson integration of `\int r_u du`. The two time grids together
/// are limited to 256 MiB. The thinning envelope must fit the Philox counter.
pub fn simulate_il_cococat_mc(
    spec: &IlCocoCatSpec<f64>,
    config: &CocoCatMcConfig,
) -> Result<CocoCatMcReport, CocoCatError> {
    let (max_lambda, _) = spec.validate()?;
    if max_lambda * spec.maturity > u32::MAX as f64 {
        return Err(CocoCatError::InvalidNumericalConfig(
            "arrival envelope exceeds Philox counter",
        ));
    }
    if config.num_paths == 0 || config.steps_per_year == 0 {
        return Err(CocoCatError::InvalidNumericalConfig(
            "Monte Carlo num_paths and steps_per_year must be strictly positive",
        ));
    }

    let (_, deficit_alpha) = severity_laplace_and_deficit(&spec.severity, spec.alpha_dilution)?;
    let n_base_steps = ((spec.maturity * (config.steps_per_year as f64)).ceil() as usize).max(8);
    let coupon_times: &[f64] = match &spec.coupons {
        CocoCatCouponSchedule::DiscreteFixed { payment_times, .. }
        | CocoCatCouponSchedule::DiscreteFloatingSpread { payment_times, .. } => payment_times,
        CocoCatCouponSchedule::ZeroCoupon | CocoCatCouponSchedule::Continuous { .. } => &[],
    };
    let paths_per_unit = if config.antithetic && config.num_paths > 1 {
        2
    } else {
        1
    };
    let n_units = config.num_paths.div_ceil(paths_per_unit);
    let grid_error = || CocoCatError::InvalidNumericalConfig("Monte Carlo grid is too large");
    let capacity = n_base_steps
        .checked_add(coupon_times.len())
        .and_then(|n| n.checked_add(2)) // time zero and a possible trigger
        .ok_or_else(grid_error)?;
    // Two Philox paths per unit, three normals per segment.
    if n_units as u64 > u64::MAX / 2 + 1 || capacity > MAX_BUFFER_BYTES / (2 * size_of::<f64>()) {
        return Err(grid_error());
    }

    let mut base_times = Vec::new();
    let mut path_times = Vec::new();
    base_times
        .try_reserve_exact(capacity)
        .and_then(|_| path_times.try_reserve_exact(capacity))
        .map_err(|_| grid_error())?;
    base_times.push(0.0_f64);
    for k in 1..n_base_steps {
        base_times.push(spec.maturity * (k as f64) / (n_base_steps as f64));
    }
    base_times.push(spec.maturity);
    base_times.extend_from_slice(coupon_times);
    base_times.sort_unstable_by(f64::total_cmp);
    base_times.dedup();

    let corr_orth = (1.0 - spec.rho * spec.rho).sqrt();
    let z0 = spec.r0.sqrt();

    let mut stats = AntitheticStats::new(config.antithetic);
    let mut sums = [0.0_f64; 4];
    let mut triggers = 0usize;
    let mut scale = 1.0;

    for unit in 0..n_units {
        let paired = config.antithetic && unit < config.num_paths / 2;
        let signs: &[bool] = if paired { &[false, true] } else { &[false] };
        let mut values = [0.0_f64; 4];

        for &invert in signs {
            let mut cat_stream = PhiloxStream::new(config.seed, (unit as u64) * 2, invert);
            let mut diff_stream = PhiloxStream::new(
                config.seed ^ 0x55aa_55aa_55aa_55aa,
                (unit as u64) * 2 + 1,
                invert,
            );

            let trigger = sample_cat_trigger_event(&mut cat_stream, spec, max_lambda)?;
            let (triggered, tau, l_tau) = match trigger {
                Some((tau, loss)) => (true, tau, loss),
                None => (false, spec.maturity + 1.0, 0.0),
            };

            path_times.clear();
            path_times.extend_from_slice(&base_times);
            if triggered {
                let pos = path_times.partition_point(|&t| t < tau);
                if path_times[pos] != tau {
                    path_times.insert(pos, tau);
                }
            }

            let n_seg = path_times.len() - 1;
            let mut z = z0;
            let mut int_r = 0.0_f64;
            let mut w2 = 0.0_f64;
            let mut coup_pv = 0.0_f64;
            let mut conv_pv = 0.0_f64;

            let mut c_idx = 0_usize;
            let mut prev_coupon_t = 0.0_f64;
            let mut z_at_coupon_start = z0;

            for seg in 0..n_seg {
                let t0 = path_times[seg];
                let t1 = path_times[seg + 1];
                let dt = t1 - t0;
                let g1 = diff_stream.next_normal();
                let g2 = diff_stream.next_normal();
                let g_mid = diff_stream.next_normal();

                let sqrt_dt = dt.sqrt();
                let dw1 = sqrt_dt * g1;
                let dw2 = sqrt_dt * (spec.rho * g1 + corr_orth * g2);
                let z_next = z - 0.5 * spec.theta_r * dt + 0.5 * spec.sigma_r * dw1;
                let z_mid = 0.5 * (z + z_next) + 0.25 * spec.sigma_r * sqrt_dt * g_mid;
                let d_int_r = (dt / 6.0) * (z * z + 4.0 * z_mid * z_mid + z_next * z_next);

                if let CocoCatCouponSchedule::Continuous { coupon_rate } = spec.coupons
                    && (!triggered || t1 <= tau)
                {
                    let df0 = (-int_r).exp();
                    let df1 = (-(int_r + d_int_r)).exp();
                    let int_r_half = int_r
                        + (dt / 12.0) * (2.5 * z * z + 4.0 * z_mid * z_mid - 0.5 * z_next * z_next);
                    let df_mid = (-int_r_half).exp();
                    coup_pv +=
                        spec.face_value * coupon_rate * (dt / 6.0) * (df0 + 4.0 * df_mid + df1);
                }

                int_r += d_int_r;
                w2 += dw2;
                z = z_next;

                if triggered && t1 == tau {
                    conv_pv = conversion_payoff_mc(spec, tau, l_tau, int_r, w2, deficit_alpha);
                }

                while c_idx < coupon_times.len() && coupon_times[c_idx] == t1 {
                    let ct = coupon_times[c_idx];
                    let accrual = ct - prev_coupon_t;
                    if !triggered || tau > ct {
                        let df = (-int_r).exp();
                        match &spec.coupons {
                            CocoCatCouponSchedule::DiscreteFixed { coupon_rate, .. } => {
                                coup_pv += spec.face_value * *coupon_rate * accrual * df;
                            }
                            CocoCatCouponSchedule::DiscreteFloatingSpread { spread, .. } => {
                                let z = z_at_coupon_start;
                                let log_fwd = dsr_log_discount(
                                    z * z,
                                    z,
                                    1.,
                                    accrual,
                                    spec.theta_r,
                                    spec.sigma_r,
                                );
                                let reset = if log_fwd < -LN_2 {
                                    (-int_r - log_fwd).exp() - df
                                } else {
                                    (-log_fwd).exp_m1() * df
                                };
                                coup_pv += spec.face_value * (reset + *spread * accrual * df);
                            }
                            _ => {}
                        }
                    }
                    prev_coupon_t = ct;
                    z_at_coupon_start = z;
                    c_idx += 1;
                }
            }

            let df_mat = (-int_r).exp();
            let red_pv = if !triggered {
                spec.face_value * df_mat
            } else {
                spec.face_value
                    * (1.0 - spec.conversion_fraction)
                    * spec.write_down_recovery
                    * df_mat
            };

            let path_tot = red_pv + conv_pv + coup_pv;
            stats
                .push(path_tot)
                .map_err(|_| CocoCatError::NonFiniteOutput)?;
            triggers += usize::from(triggered);
            for (value, pv) in values.iter_mut().zip([path_tot, red_pv, conv_pv, coup_pv]) {
                *value = if invert { value.midpoint(pv) } else { pv };
            }
        }

        // Keep the paired reduction order, with half weight for an unpaired tail.
        let weight = signs.len() as f64 / paths_per_unit as f64;
        if !(sums[0] + values[0] * weight * scale).is_finite() {
            sums = sums.map(|x| x * 0.5);
            scale *= 0.5;
        }
        for (sum, value) in sums.iter_mut().zip(values) {
            *sum += value * weight * scale;
        }
    }

    let (_, std_err) = stats.finish().map_err(|_| CocoCatError::NonFiniteOutput)?;
    let n = config.num_paths as f64;
    let means = sums.map(|sum| sum / (n / paths_per_unit as f64 * scale));
    if !means.iter().all(|v| v.is_finite()) {
        return Err(CocoCatError::NonFiniteOutput);
    }
    let [
        total_price,
        redemption_survival_pv,
        conversion_equity_pv,
        coupon_stream_pv,
    ] = means;
    Ok(CocoCatMcReport {
        total_price,
        total_price_std_err: std_err,
        redemption_survival_pv,
        conversion_equity_pv,
        coupon_stream_pv,
        risk_neutral_trigger_prob: triggers as f64 / n,
    })
}

#[inline]
fn conversion_payoff_mc(
    spec: &IlCocoCatSpec<f64>,
    tau: f64,
    l_tau: f64,
    int_r_tau: f64,
    w2_tau: f64,
    deficit_alpha: f64,
) -> f64 {
    if spec.conversion_fraction == 0.0 {
        return 0.0;
    }
    // Eq. (46): combine the strike and stock powers, cancelling the rate
    // integral before exponentiation. At nu=1 the stock path vanishes.
    let (strike, nu) = match spec.conversion_rule {
        ConversionPriceRule::FixedStrike(k) => (k, 0.0),
        ConversionPriceRule::SpotPower { strike_coeff, nu } => (strike_coeff, nu),
    };
    let mut exponent = -nu * int_r_tau;
    if nu != 1.0 {
        let log_equity = spec.spot.ln() - spec.alpha_dilution * l_tau
            + deficit_alpha * spec.intensity.integrated_rate(tau)
            - 0.5 * spec.sigma_s * spec.sigma_s * tau
            + spec.sigma_s * w2_tau;
        exponent += (1.0 - nu) * log_equity;
    }
    (spec.face_value.ln() + spec.conversion_fraction.ln() - strike.ln() + exponent).exp()
}
