//! Arbitrage-free SABR smile from the effective forward equation.
//!
//! Solves the 1D conservative free-boundary forward Fokker–Planck PDE of Hagan, Kumar,
//! Lesniewski & Woodward (2014, *"Arbitrage-Free SABR"*) for $\beta \in (0, 1)$ using
//! Rannacher smoothing followed by the L-stable second-order Lawson–Swayne DIRK scheme,
//! tracking zero-strike absorption probability $P_L(\tau) = \mathbb{P}(F_\tau = 0)$
//! and strictly non-negative continuous risk-neutral density $q(K) \ge 0$ while conserving
//! unit total probability and martingale forward $\mathbb{E}[F_\tau] = F_0$ to machine precision.

use crate::bachelier::lift_bachelier_otm_vol;
use crate::black::{VolError, lift_black_otm_vol};
use crate::kahale_smile::SmileSectionSlice;
use crate::kls_sabr_pde_and_arbitrage::{KlsSabrParams, advance_sabr};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::log_ratio as ln1prel;
use thiserror::Error;

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum NoArbSabrError {
    #[error("invalid NoArbSABR parameters: {0}")]
    InvalidInput(&'static str),
    #[error("implied volatility inversion failed")]
    ImpliedVolFailed,
}

/// Parameters for the arbitrage-free SABR model ($\beta \in (0, 1)$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoArbSabrParams<T: Real = f64> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub nu: T,
    pub rho: T,
}

impl<T: Real> NoArbSabrParams<T> {
    pub fn validate(&self) -> Result<(), NoArbSabrError> {
        if ![
            self.forward,
            self.expiry,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(NoArbSabrError::InvalidInput(
                "all SABR inputs and derivative lanes must be finite",
            ));
        }
        if self.forward.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "forward must be strictly positive",
            ));
        }
        if self.expiry.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "expiry must be strictly positive",
            ));
        }
        if self.alpha.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "alpha must be strictly positive",
            ));
        }
        if !(self.beta.val() > 0.0 && self.beta.val() < 1.0) {
            return Err(NoArbSabrError::InvalidInput(
                "beta must lie strictly inside (0, 1)",
            ));
        }
        if self.nu.val() < 0.0 {
            return Err(NoArbSabrError::InvalidInput("nu must be non-negative"));
        }
        if self.rho.val().abs() >= 1.0 {
            return Err(NoArbSabrError::InvalidInput(
                "rho must lie strictly inside (-1, 1)",
            ));
        }
        Ok(())
    }
}

/// Numerical grid and time-stepping configuration for [`NoArbSabrSmile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoArbSabrConfig {
    /// Number of spatial intervals on $[0, F_0]$ (default `100`).
    pub left_intervals: usize,
    /// Number of smoothly stretched spatial intervals on $[F_0, F_{\max}]$ (default `200`).
    pub right_intervals: usize,
    /// Number of Lawson–Swayne second-order L-stable steps after 4 Rannacher Euler substeps (default `40`).
    pub time_steps: usize,
}

impl Default for NoArbSabrConfig {
    fn default() -> Self {
        Self {
            left_intervals: 100,
            right_intervals: 200,
            time_steps: 40,
        }
    }
}

/// Arbitrage-free SABR smile section supporting generic `T: Real` (`f64`, `Dual`, `Dual2`).
#[derive(Debug, Clone)]
pub struct NoArbSabrSmile<T: Real = f64> {
    params: NoArbSabrParams<T>,
    f_grid: Vec<T>,
    q_nodal: Vec<T>,
    abs_prob_zero: T,
    abs_prob_upper: T,
    /// Suffix zeroth moments $\sum_{m=k}^{M-1} \int_{F_m}^{F_{m+1}} q(f)\,df + P_R$.
    tail_m0: Vec<T>,
    /// Undiscounted calls at grid points, including upper absorption.
    calls: Vec<T>,
    /// Prefix zeroth moments $P_L + \sum_{m=0}^{k-1} \int_{F_m}^{F_{m+1}} q(f)\,df$.
    head_m0: Vec<T>,
    /// Undiscounted puts at grid points, including lower absorption.
    puts: Vec<T>,
}

/// Upstream QuantLib compatibility alias.
pub type NoArbSabrSmileSection<T = f64> = NoArbSabrSmile<T>;

impl<T: Real> NoArbSabrSmile<T> {
    /// Builds an arbitrage-free SABR smile with default PDE resolution.
    pub fn new(
        expiry: T,
        forward: T,
        alpha: T,
        beta: T,
        nu: T,
        rho: T,
    ) -> Result<Self, NoArbSabrError> {
        Self::with_config(
            NoArbSabrParams {
                forward,
                expiry,
                alpha,
                beta,
                nu,
                rho,
            },
            NoArbSabrConfig::default(),
        )
    }

    /// Builds an arbitrage-free SABR smile with custom [`NoArbSabrConfig`].
    pub fn with_config(
        params: NoArbSabrParams<T>,
        config: NoArbSabrConfig,
    ) -> Result<Self, NoArbSabrError> {
        TapeScope::rollback_on_err(|| Self::build(params, config))
    }

    fn build(params: NoArbSabrParams<T>, config: NoArbSabrConfig) -> Result<Self, NoArbSabrError> {
        use NoArbSabrError::InvalidInput;
        params.validate()?;
        if config.left_intervals < 16 || config.right_intervals < 32 || config.time_steps < 4 {
            return Err(NoArbSabrError::InvalidInput(
                "grid intervals and time_steps must be sufficiently positive",
            ));
        }

        let m_l = config.left_intervals;
        let m_r = config.right_intervals;
        let m_total = m_l
            .checked_add(m_r)
            .ok_or(InvalidInput("SABR grid size overflow"))?;
        if m_total.checked_mul(config.time_steps).is_none()
            || std::alloc::Layout::array::<[T; 3]>(m_total).is_err()
        {
            return Err(InvalidInput("SABR grid size overflow"));
        }

        // Retain the derivative of the moving right boundary. In CEV
        // coordinates log(F_hi/F) = log1p((1-β)u)/(1-β), smooth at β=1.
        let root_t = params.expiry.sqrt();
        let sigma = params.alpha * params.forward.pow(params.beta - T::one());
        let n = params.nu * root_t;
        let log_mult = (sigma + n * 0.6) * root_t * 8.5;
        let ratio_max = if log_mult.val() >= 60_f64.ln() {
            T::from_f64(60.)
        } else {
            let u = sigma * root_t * 9. * (n * 1.2).cosh();
            let log_cev = u * ln1prel((T::one() - params.beta) * u);
            if !log_cev.all_lanes_finite() {
                return Err(InvalidInput("SABR grid boundary is unrepresentable"));
            }
            log_mult
                .max_val(log_cev)
                .max_val(T::from_f64(4_f64.ln()))
                .min_val(T::from_f64(60_f64.ln()))
                .exp()
        };

        // Resolve narrow laws on both sides of the forward. A fixed hat
        // width h alone would price the initial ATM Dirac mass at h/6.
        let core = (sigma * root_t * 16.).min_val(T::one());
        let h_l = params.forward * core / (m_l as f64);
        let f_max = params.forward * ratio_max;
        let uniform_right_end = params.forward + h_l * (m_r as f64);
        let cubic_excess = if f_max.val() > uniform_right_end.val() {
            f_max - uniform_right_end
        } else {
            T::zero()
        };

        let mut f_grid = Vec::with_capacity(m_total + 1);
        for j in 0..=m_l {
            if j == 0 {
                f_grid.push(T::zero());
            } else if j == m_l {
                f_grid.push(params.forward);
            } else {
                let u = 1. - (j as f64 * 2. / m_l as f64).min(1.);
                let wing = params.forward * (T::one() - core) * (1. - u * u * u);
                f_grid.push(h_l * (j as f64) + wing);
            }
        }
        // Keep the first cell symmetric at the forward.
        let denom_r = (m_r - 1) as f64;
        for k in 1..=m_r {
            let u = ((k - 1) as f64) / denom_r;
            let v = (2. * u - 1.).max(0.);
            let stretch = core * (u * u * u) + (T::one() - core) * (v * v * v);
            let f_val = params.forward + h_l * (k as f64) + cubic_excess * stretch;
            f_grid.push(f_val);
        }

        if !f_grid.iter().all(Real::all_lanes_finite)
            || f_grid.windows(2).any(|p| p[0].val() >= p[1].val())
        {
            return Err(InvalidInput("SABR grid collapsed or became non-finite"));
        }
        let sabr = KlsSabrParams {
            forward: params.forward,
            expiry: params.expiry,
            alpha: params.alpha,
            beta: params.beta,
            rho: params.rho,
            nu: params.nu,
            shift: T::zero(),
        };
        // Evolve the mass of each linear hat, whose centroid differs from
        // the mesh point in the stretched wing. Fluxes between centroids
        // preserve the first moment of the reconstructed density.
        let width = |j: usize| (f_grid[j + 1] - f_grid[j - 1]) * 0.5;
        let mut centers = Vec::with_capacity(m_total + 1);
        centers.push(T::zero());
        centers.extend(f_grid.windows(3).map(|p| (p[0] + p[1] + p[2]) / 3.));
        centers.push(f_grid[m_total]);
        let mut nodes = Vec::with_capacity(m_total - 1);
        for j in 1..m_total {
            let dl = centers[j] - centers[j - 1];
            let dr = centers[j + 1] - centers[j];
            nodes.push(
                sabr.node(f_grid[j], None, width(j), dl, dr)
                    .map_err(InvalidInput)?,
            );
        }
        let (q, abs_prob_zero, abs_prob_upper) =
            advance_sabr(&nodes, m_l - 1, params.expiry, config.time_steps, 40.)
                .map_err(InvalidInput)?;
        let mut q_nodal = Vec::with_capacity(m_total + 1);
        q_nodal.push(T::zero());
        q_nodal.extend(
            q.into_iter()
                .enumerate()
                .map(|(i, mass)| mass / width(i + 1)),
        );
        q_nodal.push(T::zero());

        // Integrate outwards from each boundary in payoff units. This
        // avoids subtracting two first moments of order F at small vol.
        let mut tail_m0 = vec![T::zero(); m_total + 1];
        let mut head_m0 = vec![T::zero(); m_total + 1];
        let mut calls = vec![T::zero(); m_total + 1];
        let mut puts = vec![T::zero(); m_total + 1];
        tail_m0[m_total] = abs_prob_upper;
        head_m0[0] = abs_prob_zero;
        for m in 0..m_total {
            let h = f_grid[m + 1] - f_grid[m];
            let (q0, q1) = (q_nodal[m], q_nodal[m + 1]);
            let mass = h * (q0 + q1) * 0.5;
            head_m0[m + 1] = head_m0[m] + mass;
            tail_m0[m] = mass;
            puts[m + 1] = puts[m] + h * (head_m0[m] + h * (q0 / 3. + q1 / 6.));
        }
        for m in (0..m_total).rev() {
            let h = f_grid[m + 1] - f_grid[m];
            let next = tail_m0[m + 1];
            calls[m] = calls[m + 1] + h * (next + h * (q_nodal[m] / 6. + q_nodal[m + 1] / 3.));
            tail_m0[m] += next;
        }

        if !q_nodal
            .iter()
            .chain(&head_m0)
            .chain(&puts)
            .chain(&tail_m0)
            .chain(&calls)
            .all(Real::all_lanes_finite)
            || (abs_prob_zero.val() + tail_m0[0].val() - 1.).abs() > 1e-10
            || (calls[0].val() - params.forward.val()).abs() > 1e-10 * params.forward.val()
        {
            return Err(InvalidInput(
                "SABR density failed probability or forward conservation",
            ));
        }
        Ok(Self {
            params,
            f_grid,
            q_nodal,
            abs_prob_zero,
            abs_prob_upper,
            tail_m0,
            calls,
            head_m0,
            puts,
        })
    }

    #[inline]
    pub fn params(&self) -> &NoArbSabrParams<T> {
        &self.params
    }

    #[inline]
    pub fn forward(&self) -> T {
        self.params.forward
    }

    #[inline]
    pub fn numerical_forward(&self) -> T {
        self.calls[0]
    }

    #[inline]
    pub fn expiry(&self) -> T {
        self.params.expiry
    }

    #[inline]
    pub fn alpha(&self) -> T {
        self.params.alpha
    }

    #[inline]
    pub fn beta(&self) -> T {
        self.params.beta
    }

    #[inline]
    pub fn nu(&self) -> T {
        self.params.nu
    }

    #[inline]
    pub fn rho(&self) -> T {
        self.params.rho
    }

    /// Zero-strike absorption probability $\mathbb{P}(F_\tau = 0) \in [0, 1)$.
    #[inline]
    pub fn absorption_probability(&self) -> T {
        self.abs_prob_zero
    }

    /// Probability absorbed at the upper numerical boundary.
    #[inline]
    pub fn upper_boundary_probability(&self) -> T {
        self.abs_prob_upper
    }

    #[inline]
    fn locate_cell(&self, strike_val: f64) -> usize {
        let m_total = self.f_grid.len() - 1;
        self.f_grid
            .partition_point(|x| x.val() <= strike_val)
            .saturating_sub(1)
            .min(m_total - 1)
    }

    /// Strictly non-negative continuous risk-neutral density $q(K) \ge 0$ for $K > 0$.
    pub fn density(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() <= 0.0 || strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let h = self.f_grid[m + 1] - self.f_grid[m];
        let u = (strike - self.f_grid[m]) / h;
        ((T::one() - u) * self.q_nodal[m] + u * self.q_nodal[m + 1]).max_val(T::zero())
    }

    /// Undiscounted digital call price $\mathbb{P}(F_\tau > K)$.
    pub fn digital_call_undiscounted(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() < 0.0 {
            return T::one();
        }
        if strike.val() == 0.0 {
            return self.tail_m0[0];
        }
        if strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let q_k = self.density(strike);
        let rem = self.f_grid[m + 1] - strike;
        let partial = rem * (q_k + self.q_nodal[m + 1]) * 0.5;
        (partial + self.tail_m0[m + 1])
            .max_val(T::zero())
            .min_val(T::one())
    }

    /// Undiscounted call price $C(K) = \mathbb{E}[(F_\tau - K)_+]$ with $C(0) = F_0$ and $C''(K) = q(K) \ge 0$.
    /// At either atom, strike risk is the right derivative, minus the strict digital call.
    pub fn call_price_undiscounted(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() < 0.0 {
            return self.calls[0] - strike;
        }
        if strike.val() == 0. {
            return self.calls[0] - strike * self.tail_m0[0];
        }
        if strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let q_k = self.density(strike);
        let rem = self.f_grid[m + 1] - strike;
        self.calls[m + 1]
            + rem * (self.tail_m0[m + 1] + rem * (q_k / 6. + self.q_nodal[m + 1] / 3.))
    }

    /// Undiscounted put price $P(K) = \mathbb{E}[(K - F_\tau)_+] = K P_L + \int_0^K (K - f) q(f)\,df$,
    /// integrated directly from $0$ to $K$ to retain small time values.
    /// At either atom, strike risk is the right derivative, the inclusive digital put.
    pub fn put_price_undiscounted(&self, strike: T) -> T {
        if strike.val() < 0.0 {
            return T::zero();
        }
        let m_total = self.f_grid.len() - 1;
        if strike.val() >= self.f_grid[m_total].val() {
            return strike - self.calls[0];
        }
        let m = self.locate_cell(strike.val());
        let h = strike - self.f_grid[m];
        self.puts[m]
            + h * (self.head_m0[m] + h * (self.q_nodal[m] / 3. + self.density(strike) / 6.))
    }

    /// Discounted option price (`is_call == true` for call, `false` for put).
    pub fn option_price(&self, strike: T, is_call: bool, discount: T) -> T {
        let undisc = if is_call {
            self.call_price_undiscounted(strike)
        } else {
            self.put_price_undiscounted(strike)
        };
        discount * undisc
    }

    /// Discounted digitals pay for $F_T>K$ (call) or $F_T\le K$ (put).
    pub fn digital_option_price(&self, strike: T, is_call: bool, discount: T) -> T {
        let probability = if is_call {
            self.digital_call_undiscounted(strike)
        } else if strike.val() < 0. {
            T::zero()
        } else if strike.val() >= self.f_grid[self.f_grid.len() - 1].val() {
            T::one()
        } else {
            // Integrate the lower tail directly, including the zero atom.
            let m = self.locate_cell(strike.val());
            let partial =
                (strike - self.f_grid[m]) * (self.q_nodal[m] + self.density(strike)) * 0.5;
            (self.head_m0[m] + partial).min_val(T::one())
        };
        discount * probability
    }

    /// Implied Black-76 lognormal volatility $\sigma_B(K)$ with exact AD/IFT sensitivities.
    pub fn implied_black_vol(&self, strike: T) -> Result<T, VolError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(VolError::InvalidInput);
            }
            let (fwd, is_call, otm) = self.otm_price_undiscounted(strike);
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_black_otm_vol(fwd, strike, self.params.expiry, otm, is_call, 0)
        })
    }

    /// Implied Bachelier normal volatility $\sigma_N(K)$ with exact AD/IFT sensitivities.
    pub fn implied_normal_vol(&self, strike: T) -> Result<T, VolError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || strike.val() < 0.0 {
                return Err(VolError::InvalidInput);
            }
            let (fwd, is_call, otm) = self.otm_price_undiscounted(strike);
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_bachelier_otm_vol(fwd, strike, self.params.expiry, otm, is_call, 0)
        })
    }

    fn otm_price_undiscounted(&self, strike: T) -> (T, bool, T) {
        let fwd = self.calls[0];
        let is_call = strike.val() >= fwd.val();
        let otm = if is_call {
            self.call_price_undiscounted(strike)
        } else {
            self.put_price_undiscounted(strike)
        };
        (fwd, is_call, otm)
    }
}

impl SmileSectionSlice for NoArbSabrSmile<f64> {
    fn forward(&self) -> f64 {
        self.params.forward
    }

    fn expiry(&self) -> f64 {
        self.params.expiry
    }

    fn min_strike(&self) -> f64 {
        0.0
    }

    fn max_strike(&self) -> f64 {
        f64::INFINITY
    }

    fn volatility(&self, strike: f64) -> f64 {
        self.implied_black_vol(strike).unwrap_or(0.0)
    }

    fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        NoArbSabrSmile::option_price(self, strike, is_call, discount)
    }

    fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64, _gap: f64) -> f64 {
        NoArbSabrSmile::digital_option_price(self, strike, is_call, discount)
    }

    fn density(&self, strike: f64, discount: f64, _gap: f64) -> f64 {
        discount * NoArbSabrSmile::density(self, strike)
    }
}
