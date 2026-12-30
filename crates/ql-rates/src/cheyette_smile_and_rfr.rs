//! Explicit 1F/2F Cheyette local volatility and swaption density calibration,
//! randomized Hull-White (`rHW`) swaption smile and Fokker-Planck dynamics,
//! and affine backward-looking and term-basis RFR caplets.

use crate::capfloor::RatesError;
use crate::g2::{decay_ratio, integrated_decay_square};
use crate::smile_calibration::{Calibration, bachelier_forward_cash};
use crate::sv_cheyette::PrimalCurveRef;
use ql_ad::{Dual, IftSystemSensitivity, Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::{PhiloxRng, brent_solve, sample_moments::AntitheticStats, scaled_math::hypot};
use ql_models::hull_white::price_fixed_swaption;

// ---------------------------------------------------------------------------
// Internal complex & special-function helpers over `T: Real`
// ---------------------------------------------------------------------------

use crate::sv_cheyette::{Cplx, cplx_decay_ratio, cplx_log1p_over_x};

#[inline]
fn b_factor_ad<T: Real>(theta: T, tau: f64) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    decay_ratio(theta * tau) * tau
}

// ---------------------------------------------------------------------------
// 1. Explicit 1F & 2F Cheyette 3rd-Order Local Volatility & Swaption Density
//    (Gairat, Gorovoy & Shcherbakov, arXiv:2506.23876v3)
// ---------------------------------------------------------------------------

/// One-factor Cheyette local variance approximation (Gairat, Gorovoy &
/// Shcherbakov, Eq. 12). The cubic correction `+(dw_dk)^3` lies outside
/// the first-order quotient.
pub fn explicit_cheyette_1f_local_variance_exact<T: Real>(
    mu: T,
    k: T,
    w: T,
    dw_dt: T,
    dw_dk: T,
    d2w_dk2: T,
) -> Result<T, RatesError> {
    TapeScope::rollback_on_err(|| {
        if ![mu, k, w, dw_dt, dw_dk, d2w_dk2]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite inputs in Cheyette 1F local variance".into(),
            ));
        }
        if w.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "total variance w must be strictly positive".into(),
            ));
        }
        let (num, den) = crate::Cheyette1F::local_variance_parts(mu, k, w, dw_dt, dw_dk, d2w_dk2);
        if !den.all_lanes_finite() || den.val() <= 1e-14 {
            return Err(RatesError::InvalidInput(
                "non-positive Durrleman denominator in Cheyette local variance".into(),
            ));
        }
        let sigma_sq = num / den + dw_dk * dw_dk * dw_dk;
        if !sigma_sq.all_lanes_finite() || sigma_sq.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "negative Cheyette local variance indicates calendar or butterfly arbitrage".into(),
            ));
        }
        Ok(sigma_sq)
    })
}

/// Two-factor Cheyette projection parameters for explicit local volatility and
/// Breeden-Litzenberger swaption density calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cheyette2FLocalVol<T: Real = f64> {
    pub mu1: T,
    pub mu2: T,
    pub sigma1: T,
    pub sigma2: T,
    pub rho: T,
}

/// Projected 2-factor Cheyette local-volatility quantities at `(T, k)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cheyette2FLocalVolReport<T: Real = f64> {
    pub mu_eff: T,
    pub conditional_y: T,
    pub total_local_variance: T,
}

impl<T: Real> Cheyette2FLocalVol<T> {
    /// Builds a degenerate 1-factor instance (`sigma2 = 0`, `rho = 0`).
    pub fn from_1f(mu: T, sigma: T) -> Self {
        Self {
            mu1: mu,
            mu2: mu,
            sigma1: sigma,
            sigma2: T::zero(),
            rho: T::zero(),
        }
    }

    /// Validates parameter finiteness, correlation bounds, and positive instantaneous variance.
    pub fn validate(&self) -> Result<(), RatesError> {
        TapeScope::rollback_on_err(|| {
            if ![self.mu1, self.mu2, self.sigma1, self.sigma2, self.rho]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(RatesError::InvalidInput(
                    "non-finite Cheyette2FLocalVol parameters".into(),
                ));
            }
            if self.sigma1.val() < 0.0 || self.sigma2.val() < 0.0 {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol factor volatilities must be non-negative".into(),
                ));
            }
            if self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol correlation rho must lie in (-1, 1)".into(),
                ));
            }
            // Strictly interior correlation makes every nonzero vector
            // of loadings positive definite, even below the squaring range.
            if self.sigma1.val() == 0. && self.sigma2.val() == 0. {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol instantaneous total variance must be positive".into(),
                ));
            }
            Ok(())
        })
    }

    // Return the common volatility unit and time-averaged Var(X1+X2)
    // and Cov(X2, X1+X2) in squared units.
    fn kernel_components(&self, maturity: f64) -> Result<(f64, T, T), RatesError> {
        use ql_math::ou_moments::{exponential_b, exponential_difference_square};
        self.validate()?;
        if !maturity.is_finite() || maturity < 0.0 {
            return Err(RatesError::InvalidInput(
                "Cheyette2FLocalVol maturity must be finite and non-negative".into(),
            ));
        }
        let scale = self.sigma1.val().max(self.sigma2.val());
        let (x, y) = (self.sigma1 / scale, self.sigma2 / scale);
        let m = (self.mu1 + self.mu2) * maturity;
        let d = (self.mu2 - self.mu1) * maturity;
        let mean = decay_ratio(m);
        let fast = m.val() - d.val().abs() > 80.;
        let (var, cov) = if self.rho.val() < -0.9 && (d.val().abs() <= 0.25 || fast) {
            // Integrate the squared loading difference before adding the
            // residual correlation. D(m) is the exponential decay ratio.
            // diff = D(m) - D(m+d), sq = D(m-d) + D(m+d) - 2 D(m).
            let (diff, sq) = if fast {
                let diff = mean * (d / (m + d));
                (diff, diff * (d / (m - d)) * 2.)
            } else {
                (
                    d * exponential_b(m, d, 1.),
                    d * d * exponential_difference_square(m, d),
                )
            };
            let gap = x - y;
            let residual = (self.rho + 1.) * x * y * mean;
            (
                gap * gap * mean + gap * (x + y) * diff + x * x * sq + residual * 2.,
                residual - y * (gap * mean + y * diff),
            )
        } else {
            let a = x * x * decay_ratio(self.mu1 * (2. * maturity));
            let b = y * y * decay_ratio(self.mu2 * (2. * maturity));
            let c = self.rho * x * y * mean;
            (a + b + c * 2., b + c)
        };
        if !var.all_lanes_finite() || var.val() <= 0. || !cov.all_lanes_finite() {
            return Err(RatesError::InvalidInput(
                "singular 2F Cheyette variance denominator".into(),
            ));
        }
        Ok((scale, var, cov))
    }

    /// Baseline Gaussian total variance `V_0(T) = int_0^T (v_1 + v_2 + 2*rho*v_12) dt`.
    pub fn baseline_total_variance(&self, maturity: f64) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (scale, var, _) = self.kernel_components(maturity)?;
            let unit = ql_ad::ScaledJetCoeff::from_f64(scale) * scale * maturity;
            let total = T::sum_products(&[(unit, [var])]);
            if !total.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite 2F Cheyette integrated variance".into(),
                ));
            }
            Ok(total)
        })
    }

    /// Effective 2-factor mean reversion `mu_eff(T)` projecting `(X_1, X_2)` onto `X_T = X_1 + X_2`.
    pub fn effective_mean_reversion(&self, maturity: f64) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (_, var, cov) = self.kernel_components(maturity)?;
            let mu = self.mu1 + (self.mu2 - self.mu1) * (cov / var);
            if !mu.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite 2F Cheyette projection".into(),
                ));
            }
            Ok(mu)
        })
    }

    /// Conditional auxiliary variance state `y_bar(T, x) = w(T, x) + 0.5 * (dw_dx)^2`.
    #[inline]
    pub fn conditional_auxiliary_y(w: T, dw_dx: T) -> T {
        w + dw_dx * dw_dx * 0.5
    }
}

/// Computes effective 2-factor mean reversion `mu_eff(T)`, conditional `y_bar(T, k)`,
/// and exact 3rd-order projected local variance `sigma_tot^2(T, k)`.
pub fn explicit_cheyette_2f_local_variance<T: Real>(
    model: &Cheyette2FLocalVol<T>,
    maturity: f64,
    k: T,
    w: T,
    dw_dt: T,
    dw_dk: T,
    d2w_dk2: T,
) -> Result<Cheyette2FLocalVolReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let mu_eff = model.effective_mean_reversion(maturity)?;
        let conditional_y = Cheyette2FLocalVol::conditional_auxiliary_y(w, dw_dk);
        let total_local_variance =
            explicit_cheyette_1f_local_variance_exact(mu_eff, k, w, dw_dt, dw_dk, d2w_dk2)?;
        Ok(Cheyette2FLocalVolReport {
            mu_eff,
            conditional_y,
            total_local_variance,
        })
    })
}

/// Bachelier (`beta = 0`) SABR swaption smile. The analytical
/// Breeden-Litzenberger density is checked at each requested strike.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheyetteBachelierSabrSmile<T: Real = f64> {
    pub alpha: T,
    pub rho: T,
    pub nu: T,
}

impl<T: Real> CheyetteBachelierSabrSmile<T> {
    /// Validates Bachelier SABR smile parameters.
    pub fn validate(&self, expiry: f64) -> Result<(), RatesError> {
        if ![self.alpha, self.rho, self.nu]
            .iter()
            .all(Real::all_lanes_finite)
            || !expiry.is_finite()
            || expiry <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid Bachelier SABR smile or expiry".into(),
            ));
        }
        if self.alpha.val() <= 0.0 || self.nu.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR requires alpha > 0 and nu >= 0".into(),
            ));
        }
        if self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR rho must lie in (-1, 1)".into(),
            ));
        }
        let time_corr = 1.0
            + (2.0 - 3.0 * self.rho.val() * self.rho.val()) / 24.0 * self.nu.val().powi(2) * expiry;
        if !time_corr.is_finite() || time_corr <= 0.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR time-correction factor must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates `(sigma_N(K), d_sigma_N/dK, d^2_sigma_N/dK^2)` smoothly across `K = S_0`.
    pub fn normal_vol_and_strike_derivatives(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
    ) -> Result<(T, T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate(expiry)?;
            if !forward.all_lanes_finite() || !strike.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite forward or strike in Bachelier SABR smile".into(),
                ));
            }
            // Two independent strike tangents through the shared beta-zero
            // SABR kernel give the slope and mixed (second) derivative.
            type StrikeJet<T> = ql_ad::Jet1<T, true>;
            let c = |x| StrikeJet::constant(StrikeJet::constant(x));
            let k = StrikeJet::variable(StrikeJet::variable(strike));
            let vol = ql_vol::sabr::try_normal_sabr_vol(
                c(forward),
                k,
                c(T::from_f64(expiry)),
                c(self.alpha),
                c(T::zero()),
                c(self.rho),
                c(self.nu),
            )
            .map_err(|_| {
                RatesError::InvalidInput(
                    "invalid Bachelier SABR volatility or strike derivatives".into(),
                )
            })?;
            Ok((vol.v.v, vol.v.dv, vol.dv.dv))
        })
    }

    /// Market swaption price at strike `K` under Bachelier SABR.
    pub fn swaption_price(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
        annuity: T,
        notional: T,
        is_payer: bool,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate(expiry)?;
            let vol = ql_vol::sabr::try_normal_sabr_vol(
                forward,
                strike,
                T::from_f64(expiry),
                self.alpha,
                T::zero(),
                self.rho,
                self.nu,
            )
            .map_err(|_| RatesError::InvalidInput("invalid Bachelier SABR volatility".into()))?;
            bachelier_forward_cash(notional, forward, annuity, strike, vol, expiry, is_payer)
                .ok_or_else(|| RatesError::InvalidInput("invalid Bachelier SABR cash price".into()))
        })
    }

    /// Exact analytical Breeden-Litzenberger swap-rate density `p_S^{mkt}(T, K) = d^2 c_unit / dK^2`.
    pub fn breeden_litzenberger_density(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (sigma_n, d_sigma, d2_sigma) =
                self.normal_vol_and_strike_derivatives(forward, strike, expiry)?;
            let sqrt_t = expiry.sqrt();
            let v = sigma_n * sqrt_t;
            if !v.all_lanes_finite() || v.val() <= 0. {
                return Err(RatesError::InvalidInput(
                    "degenerate zero normal volatility in Breeden-Litzenberger density".into(),
                ));
            }
            let dv = d_sigma * sqrt_t;
            let d2v = d2_sigma * sqrt_t;
            let d = (forward - strike) / v;
            let one_plus_d_dv = T::one() + d * dv;
            let density = d.norm_pdf() * (one_plus_d_dv * one_plus_d_dv / v + d2v);
            if !density.all_lanes_finite() || density.val() < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative market swaption Breeden-Litzenberger density".into(),
                ));
            }
            Ok(density)
        })
    }
}

/// Calibrated short-rate state density node at strike `K` and inverted root `x_K`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheyetteDensityNode<T: Real = f64> {
    pub strike: T,
    pub state_x: T,
    pub conditional_y: T,
    pub swap_rate_slope: T,
    pub deflated_annuity: T,
    pub market_swaption_density: T,
    pub short_rate_density: T,
}

/// Calibrated Cheyette short-rate density strip at option expiry `T`.
#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteShortRateDensityCalibration<T: Real = f64> {
    pub expiry: f64,
    pub forward_swap_rate: T,
    pub initial_annuity: T,
    pub nodes: Vec<CheyetteDensityNode<T>>,
}

impl<T: Real> CheyetteShortRateDensityCalibration<T> {
    /// Trapezoidal integral `int p_x(T, x) dx` across the calibrated `state_x` grid.
    pub fn integrate_density(&self) -> T {
        if self.nodes.len() < 2 {
            return T::zero();
        }
        let mut area = T::zero();
        for w in self.nodes.windows(2) {
            let dx = w[1].state_x - w[0].state_x;
            area += (w[0].short_rate_density + w[1].short_rate_density) * dx * 0.5;
        }
        area
    }

    /// Reprices a European swaption from the calibrated `T`-forward state density `p_x(T, x)`.
    pub fn reprice_swaption(&self, strike: T, notional: T, is_payer: bool) -> T {
        if self.nodes.len() < 2 {
            return T::zero();
        }
        let mut pv = T::zero();
        for w in self.nodes.windows(2) {
            let dx = w[1].state_x - w[0].state_x;
            let payoff0 = if is_payer {
                (w[0].strike - strike).max_val(T::zero())
            } else {
                (strike - w[0].strike).max_val(T::zero())
            };
            let payoff1 = if is_payer {
                (w[1].strike - strike).max_val(T::zero())
            } else {
                (strike - w[1].strike).max_val(T::zero())
            };
            let f0 = w[0].deflated_annuity * payoff0 * w[0].short_rate_density;
            let f1 = w[1].deflated_annuity * payoff1 * w[1].short_rate_density;
            pv += (f0 + f1) * dx * 0.5;
        }
        notional * pv
    }
}

// Solve P_start - P_end - K A = 0. Remove a common exponential
// using the latest payment on the left and the earliest on the right.
// Every remaining exponent is nonpositive as the bracket expands.
struct SwapEquation<T> {
    residual: T,
    slope: T,
    curvature: f64,
    annuity: T,
    log_factor: T,
}

fn swap_equation<T: Real>(bonds: &[(f64, T, T)], base_gap: T, k: T, x: T) -> SwapEquation<T> {
    let last = bonds.len() - 1;
    let pivot = if x.val() < 0. {
        bonds[last].2
    } else {
        bonds[0].2
    };
    let (mut residual, mut slope, mut annuity) = (T::zero(), T::zero(), T::zero());
    let mut curvature = 0.;
    for (i, &(tau, base, g)) in bonds.iter().enumerate() {
        let d = pivot - g;
        let bond = base * (d * x).exp();
        let cash = if i == 0 {
            bond
        } else {
            annuity += bond * tau;
            let principal = if i == last { T::one() } else { T::zero() };
            -k.mul_add(T::from_f64(tau), principal) * bond
        };
        residual += cash;
        slope += cash * d;
        curvature += cash.val() * d.val() * d.val();
    }
    if k.val().abs() * bonds[last].0 < f64::EPSILON.sqrt() {
        // Keep sub-ulp coupon rates separate from the terminal principal.
        let dx = (bonds[last].2 - bonds[0].2) * x;
        let change = if x.val() < 0. {
            bonds[0].1 * dx.exp_m1()
        } else {
            -bonds[last].1 * (-dx).exp_m1()
        };
        residual = base_gap + change - k * annuity;
    }
    SwapEquation {
        residual,
        slope,
        curvature,
        annuity,
        log_factor: -pivot * x,
    }
}

/// Inverts `S(T, x_K; y_bar) = K` via Brent + `ql_ad::try_ift_lift_1d` and maps the
/// Breeden-Litzenberger swaption density `p_S^{mkt}(T, K)` to the `T`-forward short-rate
/// density `p_x(T, x_K) = A_0 * |S'(x_K)| / A(T, x_K) * p_S^{mkt}(T, K)`.
pub fn calibrate_cheyette_short_rate_density<T: Real, C: YieldTermStructure<T>>(
    model: &Cheyette2FLocalVol<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
    market_smile: &CheyetteBachelierSabrSmile<T>,
    strikes: &[T],
    conditional_y_override: Option<T>,
) -> Result<CheyetteShortRateDensityCalibration<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        market_smile.validate(expiry)?;
        if swap_times.len() < 2
            || swap_times.iter().any(|t| !t.is_finite())
            || swap_times.windows(2).any(|w| w[1] <= w[0])
            || swap_times[0] < expiry - 1e-12
        {
            return Err(RatesError::InvalidInput(
                "swap_times must be strictly increasing with swap_times[0] >= expiry".into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }

        let mu_eff = model.effective_mean_reversion(expiry)?;
        let y_bar = match conditional_y_override {
            Some(y) => {
                if !y.all_lanes_finite() || y.val() < 0.0 {
                    return Err(RatesError::InvalidInput(
                        "conditional_y_override must be finite and non-negative".into(),
                    ));
                }
                y
            }
            None => model.baseline_total_variance(expiry)?,
        };

        use crate::sv_cheyette_swaption_cms::swap_discount;
        let mut bonds = Vec::with_capacity(swap_times.len());
        let mut a0 = T::zero();
        let mut prev = swap_times[0];
        let mut scale = 0_f64;
        for &t in swap_times {
            let tau = t - prev;
            let df = swap_discount(curve, t)?;
            let g = b_factor_ad(mu_eff, (t - expiry).max(0.));
            a0 += df * tau;
            scale = scale.max(df.val());
            bonds.push((tau, df, g));
            prev = t;
        }
        let last = bonds.len() - 1;
        if !a0.all_lanes_finite() || a0.val() <= 0. {
            return Err(RatesError::InvalidInput(
                "invalid initial swap annuity".into(),
            ));
        }
        let (_, start_df, start_g) = bonds[0];
        let (_, end_df, end_g) = bonds[last];
        let log_growth =
            ql_curves::log_discount_ratio(curve, swap_times[0], start_df, swap_times[last], end_df);
        let floating = if log_growth.val().abs() < f64::EPSILON.sqrt() {
            end_df * log_growth.exp_m1()
        } else {
            start_df - end_df
        };
        let s0 = floating / a0;
        for (_, df, g) in &mut bonds {
            *df = (*df / scale) * (-*g * *g * y_bar * 0.5).exp();
        }
        let log_base = log_growth + (end_g - start_g) * (end_g + start_g) * (y_bar * 0.5);
        let base_gap = if log_base.val().abs() < f64::EPSILON.sqrt() {
            bonds[last].1 * log_base.exp_m1()
        } else {
            bonds[0].1 - bonds[last].1
        };
        let primal: Vec<_> = bonds
            .iter()
            .map(|&(tau, b, g)| (tau, b.val(), g.val()))
            .collect();
        // As x tends to negative infinity the terminal bond dominates.
        let lower_rate = -1. / bonds[last].0;
        let mut nodes = Vec::with_capacity(strikes.len());
        for &k in strikes {
            if k.val() <= lower_rate {
                return Err(RatesError::InvalidInput(
                    "strike at or below the swap rate lower asymptote".into(),
                ));
            }
            let residual = |x| swap_equation(&primal, base_gap.val(), k.val(), x).residual;
            let (mut lo, mut hi) = (-0.25_f64, 0.25_f64);
            while lo.is_finite() && residual(lo) > 0. {
                lo *= 2.;
            }
            while hi.is_finite() && residual(hi) < 0. {
                hi *= 2.;
            }
            let x_star = brent_solve(residual, lo, hi, 1e-13, 200).map_err(|e| {
                RatesError::InvalidInput(format!("Cheyette swap-rate inversion failed: {e}"))
            })?;
            let at_root = swap_equation(&bonds, base_gap, k, T::from_f64(x_star));
            let x_lifted = try_ift_lift_1d(
                x_star,
                |_| at_root.residual,
                at_root.slope,
                at_root.curvature,
            )
            .map_err(|e| RatesError::InvalidInput(format!("Cheyette IFT lift failed: {e}")))?;

            let state = swap_equation(&bonds, base_gap, k, x_lifted);
            // At a par root the derivative of the residual is A times S'.
            let slope_x = state.slope / state.annuity;
            let defl_ann = crate::sv_cheyette::affine_bond_value(
                T::one(),
                state.annuity * scale,
                state.log_factor,
            );
            if !defl_ann.all_lanes_finite()
                || defl_ann.val() <= 0.
                || !slope_x.all_lanes_finite()
                || slope_x.val() <= 0.
            {
                return Err(RatesError::InvalidInput(
                    "singular swap-rate Jacobian or deflated annuity at inverted state".into(),
                ));
            }
            let p_s_mkt = market_smile.breeden_litzenberger_density(s0, k, expiry)?;
            let p_x = ql_math::scaled_math::mul_ratio(slope_x * p_s_mkt, a0, defl_ann);
            if !p_x.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite short-rate density".into(),
                ));
            }
            nodes.push(CheyetteDensityNode {
                strike: k,
                state_x: x_lifted,
                conditional_y: y_bar,
                swap_rate_slope: slope_x,
                deflated_annuity: defl_ann,
                market_swaption_density: p_s_mkt,
                short_rate_density: p_x,
            });
        }

        Ok(CheyetteShortRateDensityCalibration {
            expiry,
            forward_swap_rate: s0,
            initial_annuity: a0,
            nodes,
        })
    })
}

// ---------------------------------------------------------------------------
// 2. Randomized Hull-White (`rHW`) Swaption Smile & Fokker-Planck Softmax Drift
//    (Van der Zwaard, Grzelak & Oosterlee, arXiv:2403.14841v1)
// ---------------------------------------------------------------------------

/// Smooth `C^inf` positivity floor `theta_min + softplus_beta(x - theta_min)`
/// preserving machine-precision identity `theta_n == x` for `x - theta_min >= 0.025`.
#[inline]
fn softplus_positivity_floor<T: Real>(x: T, theta_min: f64) -> T {
    const SHARPNESS: f64 = 2000.0;
    let u = x - theta_min;
    let bu = u * SHARPNESS;
    if bu.val() >= 50.0 {
        x
    } else if bu.val() >= 0.0 {
        x + (-bu).exp().ln_1p() / SHARPNESS
    } else if bu.val() <= -50.0 {
        T::from_f64(theta_min)
    } else {
        T::from_f64(theta_min) + bu.exp().ln_1p() / SHARPNESS
    }
}

/// Randomized Hull-White (`rHW`) model with `N`-point Gauss-Hermite mean-reversion
/// mixture and piecewise-constant short-rate volatility pillars.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedHullWhite<T: Real = f64> {
    pub a_hat: T,
    pub b_hat: T,
    pub theta_min: f64,
    pub sigma_pillars: Vec<(f64, T)>,
    pub n_quad: usize,
}

impl<T: Real> RandomizedHullWhite<T> {
    /// Creates a `RandomizedHullWhite` model with default `theta_min = 1e-4`.
    pub fn new(a_hat: T, b_hat: T, sigma_pillars: Vec<(f64, T)>, n_quad: usize) -> Self {
        Self {
            a_hat,
            b_hat,
            theta_min: 1e-4,
            sigma_pillars,
            n_quad,
        }
    }

    /// Validates parameters, quadrature order, and strictly increasing volatility pillars.
    pub fn validate(&self) -> Result<(), RatesError> {
        if !self.a_hat.all_lanes_finite()
            || !self.b_hat.all_lanes_finite()
            || !self.theta_min.is_finite()
            || self.theta_min <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid a_hat, b_hat, or theta_min in RandomizedHullWhite".into(),
            ));
        }
        if self.b_hat.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite b_hat must be non-negative".into(),
            ));
        }
        if self.n_quad == 0 || self.n_quad > 64 {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite n_quad must lie in 1..=64".into(),
            ));
        }
        if self.sigma_pillars.is_empty()
            || self
                .sigma_pillars
                .iter()
                .any(|(t, s)| !t.is_finite() || *t <= 0.0 || !s.all_lanes_finite() || s.val() < 0.0)
            || self.sigma_pillars.windows(2).any(|w| w[1].0 <= w[0].0)
        {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite sigma_pillars must be non-empty, strictly increasing, and non-negative".into(),
            ));
        }
        Ok(())
    }

    /// Returns `(omega_n, theta_n)` Gauss-Hermite mixture branches with smooth positivity floor.
    pub fn quadrature_branches(&self) -> Result<Vec<(f64, T)>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let rule = ql_math::probabilist_gauss_hermite(self.n_quad).map_err(|_| {
                RatesError::InvalidInput("failed to build Gauss-Hermite quadrature rule".into())
            })?;
            Ok(rule
                .weights()
                .iter()
                .copied()
                .zip(rule.nodes().iter().copied())
                .map(|(w, z)| {
                    let raw = self.a_hat + self.b_hat * z;
                    (w, softplus_positivity_floor(raw, self.theta_min))
                })
                .collect())
        })
    }

    /// Evaluates piecewise-constant instantaneous volatility `sigma_x(t)` on `(t_{k-1}, t_k]`,
    /// extrapolating the final pillar flat beyond `t_last`.
    pub fn sigma_at(&self, t: f64) -> T {
        for &(pillar_t, sigma) in &self.sigma_pillars {
            if t <= pillar_t {
                return sigma;
            }
        }
        self.sigma_pillars
            .last()
            .map(|&(_, s)| s)
            .unwrap_or_else(T::zero)
    }

    fn intervals(&self, t: f64) -> impl Iterator<Item = (f64, T)> {
        self.sigma_pillars
            .iter()
            .copied()
            .chain(self.sigma_pillars.last().map(|&(_, sigma)| (t, sigma)))
            .scan(0., move |start, (end, sigma)| {
                if *start >= t {
                    return None;
                }
                let stop = t.min(end);
                let dt = stop - *start;
                *start = stop;
                Some((dt, sigma))
            })
    }

    /// Exact branch short-rate variance `Var_0(r_n(t)) = int_0^t exp(-2*theta_n*(t-s)) sigma_x^2(s) ds`.
    pub fn branch_short_rate_variance(&self, theta_n: T, t: f64) -> T {
        self.intervals(t).fold(T::zero(), |var, (dt, sigma)| {
            let decay = (-theta_n * (2. * dt)).exp();
            var * decay + sigma * sigma * b_factor_ad(theta_n * 2., dt)
        })
    }

    // Work in standard deviations to preserve the right vega of a zero
    // pillar and positive widths whose squares round to zero.
    fn branch_std_dev(&self, theta: T, t: f64) -> T {
        self.intervals(t).fold(T::zero(), |sd, (dt, sigma)| {
            let step = sigma * b_factor_ad(theta * 2., dt).sqrt();
            if sd.val() == 0. && !sd.has_nonzero_derivative_lanes() {
                step
            } else {
                let carried = sd * (-theta * dt).exp();
                if step.val() == 0. && !step.has_nonzero_derivative_lanes() {
                    carried
                } else {
                    hypot(carried, step)
                }
            }
        })
    }
}

/// European swaption strike strip specification for `RandomizedHullWhite`.
#[derive(Clone, Debug, PartialEq)]
pub struct SwaptionSmileStripSpec<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strikes: Vec<T>,
    pub is_payer: bool,
}

impl<T: Real> SwaptionSmileStripSpec<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.expiry.is_finite()
            || self.expiry <= 0.0
            || self.swap_times.len() < 2
            || self.swap_times.iter().any(|t| !t.is_finite())
            || self.swap_times.windows(2).any(|w| w[1] <= w[0])
            || self.swap_times[0] < self.expiry - 1e-12
            || self.strikes.is_empty()
            || self.strikes.iter().any(|k| !k.all_lanes_finite())
        {
            return Err(RatesError::InvalidInput(
                "invalid SwaptionSmileStripSpec".into(),
            ));
        }
        Ok(())
    }
}

/// Prices each mixture branch by exchanging the coupon bond against the
/// start bond. The shared Gaussian solver also handles negative coupons.
pub fn price_rhw_swaption_strip<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    spec: &SwaptionSmileStripSpec<T>,
) -> Result<Vec<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        let branches = model.quadrature_branches()?;
        let taus: Vec<f64> = spec.swap_times.windows(2).map(|w| w[1] - w[0]).collect();
        let max_tau = taus.iter().copied().fold(1e-12_f64, f64::max);
        if spec
            .strikes
            .iter()
            .any(|k| k.val() <= -1.0 / max_tau + 1e-8)
        {
            return Err(RatesError::InvalidInput(
                "swaption strike violates positive terminal bond coupon 1 + K * tau_m > 0".into(),
            ));
        }

        let mut totals = vec![T::zero(); spec.strikes.len()];
        for (weight, theta) in branches {
            let sd = model.branch_std_dev(theta, spec.expiry);
            for (total, &strike) in totals.iter_mut().zip(&spec.strikes) {
                let pv = price_fixed_swaption(
                    curve,
                    spec.swap_times[0],
                    &spec.swap_times[1..],
                    &taus,
                    strike,
                    spec.is_payer,
                    |start, end| {
                        sd * (-theta * (start - spec.expiry).max(0.)).exp()
                            * b_factor_ad(theta, end - start)
                    },
                )
                .map_err(|e| RatesError::InvalidInput(format!("rHW bond exchange failed: {e}")))?;
                *total += spec.notional * pv * weight;
            }
        }
        if totals.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
            return Err(RatesError::InvalidInput("invalid rHW cash price".into()));
        }
        Ok(totals)
    })
}

// The public drift and the Heun steps use the same discounted Gaussian
// marginals. Cache their normalizers once per time step.
struct RhwMarginal<T> {
    variance: T,
    sd: T,
    log_weight: T,
}

struct RhwPosterior<T> {
    marginals: Vec<RhwMarginal<T>>,
    max_sd: T,
}

impl<T: Real> RhwPosterior<T> {
    fn new(
        model: &RandomizedHullWhite<T>,
        branches: &[(f64, T)],
        t: f64,
    ) -> Result<Self, RatesError> {
        let mut marginals = Vec::<RhwMarginal<T>>::with_capacity(branches.len());
        let mut max_sd = T::zero();
        for &(w, theta) in branches {
            let mut variance = model.branch_short_rate_variance(theta, t);
            let sd = if variance.val().is_normal() {
                variance.sqrt()
            } else {
                let sd = model.branch_std_dev(theta, t);
                variance = sd * sd;
                sd
            };
            if !variance.all_lanes_finite()
                || !sd.all_lanes_finite()
                || marginals.first().is_some_and(|first| {
                    (variance.val() == 0.) != (first.variance.val() == 0.)
                        || (sd.val() == 0.) != (first.sd.val() == 0.)
                })
            {
                return Err(RatesError::InvalidInput(
                    "invalid rHW branch variances".into(),
                ));
            }
            max_sd = max_sd.max_val(sd);
            let log_weight = T::from_f64(w.ln())
                - if sd.val() == 0. {
                    T::zero()
                } else if (1e-50..1e50).contains(&variance.val()) {
                    variance.ln() * 0.5
                } else {
                    ql_math::scaled_math::log_ratio(sd, T::one())
                };
            marginals.push(RhwMarginal {
                variance,
                sd,
                log_weight,
            });
        }
        Ok(Self { marginals, max_sd })
    }

    fn drift(
        &self,
        branches: &[(f64, T)],
        x: T,
        mut drift: T,
        weights: &mut [T],
    ) -> Result<T, RatesError> {
        // Until volatility starts all branches have their prior weights.
        let prior = self.max_sd.val() == 0.;
        let mut total = T::zero();
        if !prior {
            let mut peak = f64::NEG_INFINITY;
            let tail = x.val().abs() > 100. * self.max_sd.val();
            for (m, g) in self.marginals.iter().zip(weights.iter_mut()) {
                // In the tail subtract the widest Gaussian's quadratic
                // exponent before squaring, preserving ties and prior odds.
                let z = x.val() / m.sd.val();
                let gap = if tail {
                    (self.max_sd.val() - m.sd.val()) / self.max_sd.val()
                } else {
                    1.
                };
                *g = if gap > 0. && gap * z * z > 4096. {
                    T::from_f64(f64::NEG_INFINITY)
                } else if tail && z.abs() > 1e150 {
                    m.log_weight
                } else if !tail && (1e-50..1e50).contains(&m.variance.val()) {
                    m.log_weight - x * x / (m.variance * 2.)
                } else {
                    use ql_math::scaled_math::mul_ratio;
                    let z = mul_ratio(x, T::one(), m.sd);
                    let fac = if tail {
                        let d = mul_ratio(self.max_sd - m.sd, T::one(), self.max_sd);
                        d * (T::from_f64(2.) - d)
                    } else {
                        T::one()
                    };
                    m.log_weight - fac * z * z * 0.5
                };
                peak = peak.max(g.val());
            }
            for w in weights.iter_mut() {
                *w = (*w - peak).exp();
                total += *w;
            }
        }
        for ((m, &(w, theta)), lambda) in self.marginals.iter().zip(branches).zip(weights) {
            *lambda = if prior {
                T::from_f64(w)
            } else {
                *lambda / total
            };
            drift += (m.variance - theta * x) * *lambda;
        }
        if !drift.all_lanes_finite() {
            return Err(RatesError::InvalidInput("non-finite rHW drift".into()));
        }
        Ok(drift)
    }
}

/// Evaluates the discounted-marginal Fokker-Planck posterior weights `Lambda_n(t, y)`
/// (using detached primal shift `gamma_max = max_i gamma_i.val()`) and risk-neutral
/// short-rate drift `mu_r^Q(t, y)`.
pub fn rhw_fokker_planck_drift<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    t: f64,
    short_rate_y: T,
    df0_dt: T,
) -> Result<(T, Vec<T>), RatesError> {
    TapeScope::rollback_on_err(|| {
        if !t.is_finite()
            || t < 0.0
            || !short_rate_y.all_lanes_finite()
            || !df0_dt.all_lanes_finite()
        {
            return Err(RatesError::InvalidInput(
                "invalid inputs in rhw_fokker_planck_drift".into(),
            ));
        }
        let branches = model.quadrature_branches()?;
        let posterior = RhwPosterior::new(model, &branches, t)?;
        if t > 0. && posterior.max_sd.val() == 0. {
            return Err(RatesError::InvalidInput(
                "degenerate zero branch variance in rhw_fokker_planck_drift".into(),
            ));
        }
        let x = short_rate_y - curve.instantaneous_forward(t);
        let mut weights = vec![T::zero(); branches.len()];
        let drift = posterior.drift(&branches, x, df0_dt, &mut weights)?;
        Ok((drift, weights))
    })
}

/// Monte Carlo configuration for the `rHW` Fokker-Planck mimicking short-rate process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RhwFokkerPlanckMcConfig {
    /// Total draws, at least two. An odd count includes one final unpaired draw.
    pub n_paths: usize,
    pub n_steps: usize,
    pub seed: u64,
}

/// Monte Carlo valuation report for `simulate_rhw_fokker_planck_mc`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwFokkerPlanckMcReport<T: Real = f64> {
    pub expiry_zcb_price: T,
    pub expiry_zcb_std_error: f64,
    pub swaption_prices: Vec<T>,
    pub swaption_std_errors: Vec<f64>,
}

/// Simulates the 1D Fokker-Planck mimicking SDE up to `spec.expiry` using antithetic
/// Heun predictor-corrector stepping and detached softmax weights `Lambda_n(t, y)`.
pub fn simulate_rhw_fokker_planck_mc<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    spec: &SwaptionSmileStripSpec<T>,
    cfg: &RhwFokkerPlanckMcConfig,
) -> Result<RhwFokkerPlanckMcReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        if cfg.n_paths < 2 || cfg.n_steps == 0 {
            return Err(RatesError::InvalidInput(
                "RhwFokkerPlanckMcConfig requires n_paths >= 2 and n_steps >= 1".into(),
            ));
        }
        // All running sample counts must be exact in f64. Philox uses u32 steps.
        let n_pairs = cfg
            .n_paths
            .checked_next_multiple_of(2)
            .filter(|_| cfg.n_paths as u64 <= 1_u64 << f64::MANTISSA_DIGITS)
            .ok_or_else(|| RatesError::InvalidInput("unrepresentable rHW path count".into()))?
            / 2;
        let grid_len = cfg
            .n_steps
            .checked_add(1)
            .filter(|&len| {
                u32::try_from(cfg.n_steps).is_ok()
                    && std::alloc::Layout::array::<Vec<T>>(len).is_ok()
                    && std::alloc::Layout::array::<T>(cfg.n_steps).is_ok()
            })
            .ok_or_else(|| RatesError::InvalidInput("unrepresentable rHW time grid".into()))?;
        let branches = model.quadrature_branches()?;
        let n_b = branches.len();
        let n_steps = cfg.n_steps;
        let dt = spec.expiry / n_steps as f64;
        let sqrt_dt = dt.sqrt();

        let thetas: Vec<T> = branches.iter().map(|(_, th)| *th).collect();
        let mut step_sigmas = Vec::with_capacity(n_steps);
        let mut grid = Vec::with_capacity(grid_len);
        grid.push(RhwPosterior::new(model, &branches, 0.)?);
        for step in 0..n_steps {
            step_sigmas.push(model.sigma_at((step as f64 + 0.5) * dt));
            grid.push(RhwPosterior::new(model, &branches, (step + 1) as f64 * dt)?);
        }
        let centered_drift_and_lambdas =
            |step: usize, x, out: &mut [T]| grid[step].drift(&branches, x, T::zero(), out);
        use crate::sv_cheyette_swaption_cms::swap_discount;
        let p0_te = swap_discount(curve, spec.expiry)?;
        let m = spec.swap_times.len() - 1;
        let taus: Vec<f64> = spec.swap_times.windows(2).map(|w| w[1] - w[0]).collect();
        let p_ratio_0 = swap_discount(curve, spec.swap_times[0])? / p0_te;
        let p_ratios = spec.swap_times[1..]
            .iter()
            .map(|&tj| Ok(swap_discount(curve, tj)? / p0_te))
            .collect::<Result<Vec<T>, RatesError>>()?;

        let b0_branch: Vec<T> = thetas
            .iter()
            .map(|&th| b_factor_ad(th, (spec.swap_times[0] - spec.expiry).max(0.0)))
            .collect();
        let bj_branch: Vec<Vec<T>> = thetas
            .iter()
            .map(|&th| {
                spec.swap_times[1..]
                    .iter()
                    .map(|&tj| b_factor_ad(th, tj - spec.expiry))
                    .collect()
            })
            .collect();
        let base_0_branch: Vec<T> = (0..n_b)
            .map(|b| {
                let v_te = grid[n_steps].marginals[b].variance;
                p_ratio_0 * (-b0_branch[b] * b0_branch[b] * v_te * 0.5).exp()
            })
            .collect();
        let base_j_branch: Vec<Vec<T>> = (0..n_b)
            .map(|b| {
                let v_te = grid[n_steps].marginals[b].variance;
                (0..m)
                    .map(|j| p_ratios[j] * (-bj_branch[b][j] * bj_branch[b][j] * v_te * 0.5).exp())
                    .collect()
            })
            .collect();

        let rng = PhiloxRng::new(cfg.seed);
        let omega_sign = if spec.is_payer { 1.0 } else { -1.0 };
        let n_strikes = spec.strikes.len();

        let mut zcb_sum = T::zero();
        let mut zcb_stats = AntitheticStats::new(true);
        let mut swpt_sums = vec![T::zero(); n_strikes];
        let mut swaption_stats: Vec<_> =
            (0..n_strikes).map(|_| AntitheticStats::new(true)).collect();
        let mut path_payoffs = vec![0.0; n_strikes];
        let mut lam_buf = vec![T::zero(); n_b];
        let sample_error =
            |_| RatesError::InvalidInput("non-finite rHW Monte Carlo estimate".into());

        for pair_idx in 0..n_pairs {
            for sign in [1., -1.].into_iter().take(cfg.n_paths - 2 * pair_idx) {
                let mut x = T::zero();
                let mut int_x = T::zero();
                for (step, &sig_step) in step_sigmas.iter().enumerate() {
                    let z = rng.normal4(pair_idx as u64, step as u32)[0] * sign;
                    let dw = sig_step * (sqrt_dt * z);
                    let drift0 = centered_drift_and_lambdas(step, x, &mut lam_buf)?;
                    let x_pred = x + drift0 * dt + dw;
                    let drift1 = centered_drift_and_lambdas(step + 1, x_pred, &mut lam_buf)?;
                    let x_next = x + (drift0 + drift1) * (0.5 * dt) + dw;
                    int_x += (x + x_next) * (0.5 * dt);
                    x = x_next;
                }
                centered_drift_and_lambdas(n_steps, x, &mut lam_buf)?;
                let discount_te = p0_te * (-int_x).exp();
                zcb_sum += discount_te;
                zcb_stats.push(discount_te.val()).map_err(sample_error)?;
                path_payoffs.fill(0.);

                // Posterior conditional expectation of swap cashflows across branches at expiry.
                for b in 0..n_b {
                    let p_b0 = base_0_branch[b] * (-b0_branch[b] * x).exp();
                    let mut ann_b = T::zero();
                    let mut p_bm = T::zero();
                    for j in 0..m {
                        let pj = base_j_branch[b][j] * (-bj_branch[b][j] * x).exp();
                        ann_b += pj * taus[j];
                        if j + 1 == m {
                            p_bm = pj;
                        }
                    }
                    let flt_b = p_b0 - p_bm;
                    let weight = discount_te * lam_buf[b] * spec.notional;
                    for s_idx in 0..n_strikes {
                        let raw = (flt_b - spec.strikes[s_idx] * ann_b) * omega_sign;
                        let payoff = raw.max_val(T::zero());
                        let contrib = weight * payoff;
                        swpt_sums[s_idx] += contrib;
                        path_payoffs[s_idx] += contrib.val();
                    }
                }
                for (stats, &payoff) in swaption_stats.iter_mut().zip(&path_payoffs) {
                    stats.push(payoff).map_err(sample_error)?;
                }
            }
        }

        let inv_paths = 1.0 / cfg.n_paths as f64;
        let zcb_mean = zcb_sum * inv_paths;
        let (_, zcb_se) = zcb_stats.finish().map_err(sample_error)?;
        let mut swaption_std_errors = Vec::with_capacity(n_strikes);
        for (price, stats) in swpt_sums.iter_mut().zip(swaption_stats) {
            *price = *price * inv_paths;
            swaption_std_errors.push(stats.finish().map_err(sample_error)?.1);
        }
        if !zcb_mean.all_lanes_finite() || !swpt_sums.iter().all(Real::all_lanes_finite) {
            return Err(RatesError::InvalidInput(
                "non-finite rHW Monte Carlo price".into(),
            ));
        }

        Ok(RhwFokkerPlanckMcReport {
            expiry_zcb_price: zcb_mean,
            expiry_zcb_std_error: zcb_se,
            swaption_prices: swpt_sums,
            swaption_std_errors,
        })
    })
}

/// Co-terminal swaption smile calibration quote for `RandomizedHullWhite`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwCoterminalSmileQuote {
    pub notional: f64,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: f64,
    pub market_price: f64,
    pub weight: f64,
    pub is_payer: bool,
}

impl RhwCoterminalSmileQuote {
    /// Builds a price quote from a Bachelier normal implied volatility on `curve`.
    pub fn from_bachelier_vol<C: YieldTermStructure<f64>>(
        curve: &C,
        notional: f64,
        expiry: f64,
        swap_times: Vec<f64>,
        strike: f64,
        normal_vol: f64,
        is_payer: bool,
    ) -> Result<Self, RatesError> {
        let q = crate::SvCheyetteSmileQuote::from_bachelier_vol(
            curve, notional, expiry, swap_times, strike, normal_vol, 1., is_payer,
        )?;
        Ok(Self {
            notional,
            expiry,
            swap_times: q.swap_times,
            strike,
            market_price: q.market_price,
            weight: q.weight,
            is_payer,
        })
    }
}

/// Configuration and initial guess for `calibrate_rhw_coterminal_smiles`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwCalibrationConfig {
    pub initial_a_hat: f64,
    pub initial_b_hat: f64,
    pub initial_sigmas: Vec<f64>,
    pub theta_min: f64,
    pub n_quad: usize,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for RhwCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_a_hat: 0.05,
            initial_b_hat: 0.02,
            initial_sigmas: vec![0.01],
            theta_min: 1e-4,
            n_quad: 5,
            tol: 1e-10,
            max_iter: 100,
        }
    }
}

/// Calibrated `RandomizedHullWhite` model with exact Gauss-Newton + 2nd-order residual
/// `IftSystemSensitivity` wrt `market_price` quotes.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedRhw {
    pub model: RandomizedHullWhite<f64>,
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub sensitivity: IftSystemSensitivity,
}

fn rhw_model<S: Real>(
    pillar_times: &[f64],
    cfg: &RhwCalibrationConfig,
    params: &[S],
) -> RandomizedHullWhite<S> {
    RandomizedHullWhite {
        a_hat: params[0],
        b_hat: params[1],
        theta_min: cfg.theta_min,
        sigma_pillars: pillar_times
            .iter()
            .copied()
            .zip(params[2..].iter().copied())
            .collect(),
        n_quad: cfg.n_quad,
    }
}

fn eval_rhw_quotes<S: Real, C: YieldTermStructure<f64>>(
    curve: &C,
    model: &RandomizedHullWhite<S>,
    quotes: &[RhwCoterminalSmileQuote],
    groups: &[Vec<usize>],
) -> Result<Vec<S>, RatesError> {
    let curve = PrimalCurveRef {
        curve,
        _marker: std::marker::PhantomData::<f64>,
    };
    let mut prices = vec![S::zero(); quotes.len()];
    for group in groups {
        let q = &quotes[group[0]];
        let strip = SwaptionSmileStripSpec {
            notional: S::from_f64(q.notional),
            expiry: q.expiry,
            swap_times: q.swap_times.clone(),
            strikes: group
                .iter()
                .map(|&i| S::from_f64(quotes[i].strike))
                .collect(),
            is_payer: q.is_payer,
        };
        for (&i, pv) in group
            .iter()
            .zip(price_rhw_swaption_strip(model, &curve, &strip)?)
        {
            prices[i] = pv;
        }
    }
    Ok(prices)
}

/// Calibrates `(a_hat, b_hat, sigma_1..sigma_E)` of `RandomizedHullWhite` to co-terminal
/// swaption smile quotes using `levenberg_marquardt` and builds `IftSystemSensitivity`
/// on the first-order optimality system `J^T r(theta^*, q) = 0`.
pub fn calibrate_rhw_coterminal_smiles<C: YieldTermStructure<f64>>(
    curve: &C,
    pillar_times: &[f64],
    quotes: &[RhwCoterminalSmileQuote],
    cfg: &RhwCalibrationConfig,
) -> Result<CalibratedRhw, RatesError> {
    if pillar_times.is_empty()
        || pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || pillar_times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(RatesError::InvalidInput(
            "pillar_times must be non-empty, positive, and strictly increasing".into(),
        ));
    }
    if cfg.initial_sigmas.len() != pillar_times.len()
        || !cfg.initial_a_hat.is_finite()
        || !cfg.initial_b_hat.is_finite()
        || cfg.initial_b_hat < 0.0
        || cfg
            .initial_sigmas
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.0)
        || !cfg.theta_min.is_finite()
        || cfg.theta_min <= 0.0
        || cfg.n_quad == 0
        || cfg.n_quad > 64
        || !cfg.tol.is_finite()
        || cfg.tol <= 0.0
        || cfg.max_iter == 0
    {
        return Err(RatesError::InvalidInput(
            "invalid RhwCalibrationConfig".into(),
        ));
    }
    let p_dim = 2 + pillar_times.len();
    let m_quotes = quotes.len();
    if m_quotes < p_dim {
        return Err(RatesError::InvalidInput(
            "calibrate_rhw_coterminal_smiles requires at least 2 + pillar_times.len() quotes"
                .into(),
        ));
    }
    if quotes.iter().any(|q| {
        !q.notional.is_finite()
            || q.notional <= 0.0
            || !q.expiry.is_finite()
            || q.expiry <= 0.0
            || q.swap_times.len() < 2
            || q.swap_times.iter().any(|t| !t.is_finite())
            || q.swap_times.windows(2).any(|w| w[1] <= w[0])
            || q.swap_times[0] < q.expiry - 1e-12
            || !q.strike.is_finite()
            || !q.market_price.is_finite()
            || q.market_price < 0.
            || !q.weight.is_finite()
            || q.weight <= 0.0
    }) {
        return Err(RatesError::InvalidInput(
            "invalid quote in calibrate_rhw_coterminal_smiles".into(),
        ));
    }

    // Batch strikes once, then scatter prices back to the caller's row order.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, q) in quotes.iter().enumerate() {
        if let Some(group) = groups.iter_mut().find(|g| {
            let a = &quotes[g[0]];
            a.expiry == q.expiry
                && a.is_payer == q.is_payer
                && a.notional == q.notional
                && a.swap_times == q.swap_times
        }) {
            group.push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    let calibration = Calibration::new(
        quotes.iter().map(|q| (q.market_price, q.weight)),
        RatesError::InvalidInput,
    );

    // Log-bijection theta_k = floor_k + exp(u_k) keeps LM strictly inside the positive
    // orthant with non-vanishing gradient across all trial steps.
    let floor_for = |idx: usize| -> f64 {
        if idx == 0 {
            cfg.theta_min
        } else if idx == 1 {
            1e-6
        } else {
            1e-7
        }
    };
    let map_param = |u_raw: Dual<8>, idx: usize| -> Dual<8> {
        let clamped = u_raw
            .max_val(Dual::from_value(-28.0))
            .min_val(Dual::from_value(8.0));
        clamped.exp() + floor_for(idx)
    };

    let mut init_vec = Vec::with_capacity(p_dim);
    init_vec.push((cfg.initial_a_hat - floor_for(0)).max(1e-6).ln());
    init_vec.push((cfg.initial_b_hat - floor_for(1)).max(1e-5).ln());
    for &sig in &cfg.initial_sigmas {
        init_vec.push((sig - floor_for(2)).max(1e-6).ln());
    }
    let raw = calibration
        .solve(
            init_vec,
            |u| {
                let params: Vec<_> = u
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| map_param(x, i))
                    .collect();
                eval_rhw_quotes(
                    curve,
                    &rhw_model(pillar_times, cfg, &params),
                    quotes,
                    &groups,
                )
            },
            cfg.tol,
            cfg.max_iter,
        )
        .map_err(|e| RatesError::InvalidInput(format!("rHW LM calibration failed: {e}")))?;
    let theta = raw
        .iter()
        .enumerate()
        .map(|(i, &u)| u.clamp(-28., 8.).exp() + floor_for(i))
        .collect();
    let fit = calibration.polish::<4>(
        theta,
        cfg.tol,
        |v| {
            v.iter()
                .enumerate()
                .all(|(i, &x)| x.is_finite() && x > floor_for(i))
        },
        |p| eval_rhw_quotes(curve, &rhw_model(pillar_times, cfg, p), quotes, &groups),
        |p| eval_rhw_quotes(curve, &rhw_model(pillar_times, cfg, p), quotes, &groups),
    )?;
    let model = rhw_model(pillar_times, cfg, &fit.theta);
    let prices = eval_rhw_quotes(curve, &model, quotes, &groups)?;
    let (residuals, rmse, _) = calibration.diagnostics(&prices)?;
    Ok(CalibratedRhw {
        model,
        rmse,
        residuals,
        sensitivity: fit.sensitivity,
    })
}

// ---------------------------------------------------------------------------
// 3. Fontana Affine Backward-Looking & Term-Basis RFR Caplets
//    (Fontana, arXiv:2202.09116v3)
// ---------------------------------------------------------------------------

/// Complex affine Riccati exponent pair `(A^X, B^X)` in `C x C`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AffineRiccatiExponent<T: Real = f64> {
    pub a_re: T,
    pub a_im: T,
    pub b_re: T,
    pub b_im: T,
}

// Log(P(t,S)/P(t,U)) minus the initial curve's log growth. Integrating
// B(u+s) = B(u) + exp(-a*u) B(s) avoids subtracting two long-horizon
// integrated variances when the interval S to U is short.
fn gaussian_state_growth<T: Real>(a: T, sigma: T, x: T, t: f64, start: f64, end: f64) -> T {
    let b0 = b_factor_ad(a, start - t);
    let db = (-a * (start - t)).exp() * b_factor_ad(a, end - start);
    let sb = sigma * b_factor_ad(a, t);
    let variance = sigma * b_factor_ad(a * 2., t) * sigma;
    db * (x + (sb * sb + (b0 * 2. + db) * variance) * 0.5)
}

/// Complex affine Riccati interface for shifted short-rate processes `r_t = varphi(t) + X_t`
/// calibrated identically to any initial `YieldTermStructure<T>`.
pub trait AffineShortRateProcess<T: Real>: Send + Sync {
    /// Validates model parameters.
    fn validate(&self) -> Result<(), RatesError>;

    /// Initial unshifted state `X_0` at `t = 0`.
    fn initial_state(&self) -> T;

    /// Unshifted state `X_t` at `valuation_t` (equals `initial_state()` when `valuation_t == 0`).
    fn state_at(&self, valuation_t: f64) -> T;

    /// Optional Gaussian Ornstein-Uhlenbeck reversion and volatility.
    /// Other affine processes use the Riccati contour.
    #[doc(hidden)]
    fn gaussian_ou_parameters(&self) -> Option<(T, T)> {
        None
    }

    /// Evaluates `(A^X(q, p; tau), B^X(q, p; tau))` in `C x C` such that
    /// `E[exp(-q * int_0^tau X_v dv + p * X_tau) | X_0 = x] = exp(A^X + B^X * x)`
    /// for `Re(q) >= 0` and `Re(p) <= 0`.
    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError>;

    /// Model zero-coupon bond price `P(t, u)` at `(t, X_t)` matched to `curve` at `t = 0`.
    fn zero_coupon_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        maturity_u: f64,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite() || !maturity_u.is_finite() || t < 0.0 || maturity_u < t {
                return Err(RatesError::InvalidInput(
                    "invalid bond dates in AffineShortRateProcess::zero_coupon_bond".into(),
                ));
            }
            if maturity_u == t {
                return Ok(T::one());
            }
            use crate::sv_cheyette_swaption_cms::swap_discount;
            let pm_t = swap_discount(curve, t)?;
            let pm_u = swap_discount(curve, maturity_u)?;
            let matched = |exponent| {
                crate::sv_cheyette::affine_bond(pm_t, pm_u, exponent).ok_or_else(|| {
                    RatesError::InvalidInput("unrepresentable affine discount".into())
                })
            };
            if t == 0. {
                return matched(T::zero());
            }
            let x0 = self.initial_state();
            let xt = self.state_at(t);
            if let Some((a, sigma)) = self.gaussian_ou_parameters() {
                let x = xt - x0 * (-a * t).exp();
                return matched(-gaussian_state_growth(a, sigma, x, t, t, maturity_u));
            }
            let exp_u = self.unshifted_riccati_exponent(
                T::one(),
                T::zero(),
                T::zero(),
                T::zero(),
                maturity_u,
            )?;
            let exp_t =
                self.unshifted_riccati_exponent(T::one(), T::zero(), T::zero(), T::zero(), t)?;
            let exp_tau = self.unshifted_riccati_exponent(
                T::one(),
                T::zero(),
                T::zero(),
                T::zero(),
                maturity_u - t,
            )?;
            matched(
                exp_tau.a_re - exp_u.a_re + exp_t.a_re + exp_tau.b_re * xt
                    - (exp_u.b_re - exp_t.b_re) * x0,
            )
        })
    }
}

/// Shifted Gaussian Hull-White short-rate process `r_t = varphi(t) + X_t`
/// (`dX_t = -a * X_t dt + sigma dW_t`) implementing [`AffineShortRateProcess`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GaussianHullWhiteProcess<T: Real = f64> {
    pub a: T,
    pub sigma: T,
    pub current_x: T,
}

impl<T: Real> GaussianHullWhiteProcess<T> {
    /// Creates a `GaussianHullWhiteProcess` with `X_0 = current_x = 0`.
    pub fn new(a: T, sigma: T) -> Self {
        Self {
            a,
            sigma,
            current_x: T::zero(),
        }
    }

    /// Creates a `GaussianHullWhiteProcess` with explicit state `current_x` at `t > 0`.
    pub fn with_state(a: T, sigma: T, current_x: T) -> Self {
        Self {
            a,
            sigma,
            current_x,
        }
    }
}

impl<T: Real> AffineShortRateProcess<T> for GaussianHullWhiteProcess<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if ![self.a, self.sigma, self.current_x]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite GaussianHullWhiteProcess parameters".into(),
            ));
        }
        if self.a.val() < 0.0 || self.sigma.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "GaussianHullWhiteProcess requires a >= 0 and sigma >= 0".into(),
            ));
        }
        Ok(())
    }

    fn initial_state(&self) -> T {
        T::zero()
    }

    fn state_at(&self, valuation_t: f64) -> T {
        if valuation_t <= 0.0 {
            T::zero()
        } else {
            self.current_x
        }
    }

    fn gaussian_ou_parameters(&self) -> Option<(T, T)> {
        Some((self.a, self.sigma))
    }

    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !tau.is_finite() || tau < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative horizon tau in GaussianHullWhiteProcess".into(),
                ));
            }
            let q = Cplx::new(int_weight_re, int_weight_im);
            let p = Cplx::new(terminal_re, terminal_im);
            if tau == 0.0 {
                return Ok(AffineRiccatiExponent {
                    a_re: T::zero(),
                    a_im: T::zero(),
                    b_re: p.re,
                    b_im: p.im,
                });
            }
            let exp_neg_a = (-self.a * tau).exp();
            let b1 = b_factor_ad(self.a, tau);
            let b2 = b_factor_ad(self.a * 2.0, tau);
            let int_b_sq = integrated_decay_square(self.a * tau) * (tau * tau * tau);

            let b_out = p.scale(exp_neg_a).sub(q.scale(b1));
            let p_sq = p.mul(p);
            let pq = p.mul(q);
            let q_sq = q.mul(q);
            let bracket = p_sq
                .scale(b2)
                .sub(pq.scale(b1 * b1))
                .add(q_sq.scale(int_b_sq));
            let a_out = bracket.scale(self.sigma * self.sigma * 0.5);
            Ok(AffineRiccatiExponent {
                a_re: a_out.re,
                a_im: a_out.im,
                b_re: b_out.re,
                b_im: b_out.im,
            })
        })
    }
}

/// Shifted CIR++ with compound-Poisson exponential upward jumps (`JCIR++`):
/// `r_t = varphi(t) + X_t`, `dX_t = (alpha - beta * X_t) dt + sigma * sqrt(X_t) dW_t + dJ_t`,
/// with jump arrival intensity `jump_intensity >= 0` and mean jump size `jump_mean >= 0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirPlusPlusJumpProcess<T: Real = f64> {
    pub x0: T,
    pub alpha: T,
    pub beta: T,
    pub sigma: T,
    pub jump_intensity: T,
    pub jump_mean: T,
    pub current_x: Option<T>,
}

impl<T: Real> CirPlusPlusJumpProcess<T> {
    /// Creates a `JCIR++` process at `X_0 = x0`.
    pub fn new(x0: T, alpha: T, beta: T, sigma: T, jump_intensity: T, jump_mean: T) -> Self {
        Self {
            x0,
            alpha,
            beta,
            sigma,
            jump_intensity,
            jump_mean,
            current_x: None,
        }
    }

    /// Overrides the current state `X_t` for positive valuation times `t > 0`.
    pub fn with_current_state(mut self, xt: T) -> Self {
        self.current_x = Some(xt);
        self
    }
}

impl<T: Real> AffineShortRateProcess<T> for CirPlusPlusJumpProcess<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.x0,
            self.alpha,
            self.beta,
            self.sigma,
            self.jump_intensity,
            self.jump_mean,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self
                .current_x
                .is_some_and(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(RatesError::InvalidInput(
                "non-finite or negative state in CirPlusPlusJumpProcess".into(),
            ));
        }
        if self.x0.val() < 0.0
            || self.alpha.val() < 0.0
            || self.beta.val() <= 0.0
            || self.sigma.val() < 0.0
            || self.jump_intensity.val() < 0.0
            || self.jump_mean.val() < 0.0
        {
            return Err(RatesError::InvalidInput(
                "CirPlusPlusJumpProcess requires x0, alpha, sigma, jump_intensity, jump_mean >= 0 and beta > 0".into(),
            ));
        }
        Ok(())
    }

    fn initial_state(&self) -> T {
        self.x0
    }

    fn state_at(&self, valuation_t: f64) -> T {
        if valuation_t <= 0.0 {
            self.x0
        } else {
            self.current_x.unwrap_or(self.x0)
        }
    }

    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !tau.is_finite() || tau < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative horizon tau in CirPlusPlusJumpProcess".into(),
                ));
            }
            let q = Cplx::new(int_weight_re, int_weight_im);
            let p = Cplx::new(terminal_re, terminal_im);
            if tau == 0.0 {
                return Ok(AffineRiccatiExponent {
                    a_re: T::zero(),
                    a_im: T::zero(),
                    b_re: p.re,
                    b_im: p.im,
                });
            }
            if q.re.val() < -1e-12 || p.re.val() > 1e-12 {
                return Err(RatesError::InvalidInput(
                    "CirPlusPlusJumpProcess requires damped contour Re(q) >= 0 and Re(p) <= 0"
                        .into(),
                ));
            }

            let beta_c = Cplx::from_real(self.beta);
            let sig2 = self.sigma * self.sigma;
            // gamma = sqrt(beta^2 + 2*sigma^2*q) lies strictly in Re(gamma) >= beta > 0.
            let disc = Cplx::from_real(self.beta * self.beta).add(q.scale(sig2 * 2.0));
            let gamma = disc.sqrt_cut_plane();
            let gamma_tau = gamma.scale_f64(tau);
            let exp_neg_gamma = Cplx::new(-gamma_tau.re, -gamma_tau.im).exp();
            let s_gamma = cplx_decay_ratio(gamma_tau).scale_f64(tau);
            let gamma_plus_beta = gamma.add(beta_c);

            // eta = q / (gamma + beta) + p / 2; D(tau) = 1 - sigma^2 * eta * S_gamma(tau).
            let q_over_gpb = q.div(gamma_plus_beta);
            let eta = q_over_gpb.add(p.scale_f64(0.5));
            let w_cir = eta.mul(s_gamma).scale(-sig2);
            let denom_b = Cplx::one().add(w_cir);
            // (gamma - beta)/2 * p - q = (sigma^2 * q / (gamma + beta)) * p - q.
            let c_tilde = q_over_gpb.scale(sig2).mul(p).sub(q);
            let num_b = p.mul(exp_neg_gamma).add(c_tilde.mul(s_gamma));
            let b_out = num_b.div(denom_b);

            // Diffusion integral int_0^tau B(u) du without sigma -> 0 singularity or branch cuts.
            let w_cir_mag_sq = w_cir.re.val() * w_cir.re.val() + w_cir.im.val() * w_cir.im.val();
            let int_b = if w_cir_mag_sq <= 0.0625 || sig2.val() <= 1e-10 {
                let term1 = q_over_gpb.scale_f64(-2.0 * tau);
                let term2 = eta
                    .mul(s_gamma)
                    .scale_f64(2.0)
                    .mul(cplx_log1p_over_x(w_cir));
                term1.add(term2)
            } else {
                let d0 = gamma_plus_beta.sub(p.scale(sig2));
                let d1 = gamma.sub(beta_c).add(p.scale(sig2));
                let ratio = d1.div(d0);
                let ln_d = Cplx::one()
                    .add(ratio.mul(exp_neg_gamma))
                    .ln_cut_plane()
                    .sub(Cplx::one().add(ratio).ln_cut_plane());
                let gamma_minus_beta_half = q_over_gpb.scale(sig2);
                gamma_minus_beta_half
                    .scale_f64(tau)
                    .add(ln_d)
                    .scale(T::from_f64(-2.0) / sig2)
            };
            let mut a_out = int_b.scale(self.alpha);

            // Exact compound-Poisson exponential-jump integral lambda_J * int_0^tau mu_J*B / (1 - mu_J*B) du.
            if self.jump_intensity.val() > 0.0 && self.jump_mean.val() > 0.0 {
                let mu_j = self.jump_mean;
                let one_minus_mu_p = Cplx::one().sub(p.scale(mu_j));
                let g0_hat = c_tilde.div(gamma).scale(mu_j);
                let g1_hat = p.scale(mu_j).sub(g0_hat);
                let d0_over_2g = gamma_plus_beta.sub(p.scale(sig2)).div(gamma.scale_f64(2.0));
                let f0_hat = d0_over_2g.sub(g0_hat);
                let f1_hat = one_minus_mu_p.sub(f0_hat);

                let w_jump = f1_hat
                    .mul(gamma)
                    .mul(s_gamma)
                    .div(one_minus_mu_p)
                    .scale_f64(-1.0);
                let w_jump_mag_sq =
                    w_jump.re.val() * w_jump.re.val() + w_jump.im.val() * w_jump.im.val();
                let int_jump = if w_jump_mag_sq <= 0.0625 {
                    let lead = g0_hat.div(f0_hat).scale_f64(tau);
                    let num_diff = g1_hat.mul(f0_hat).sub(g0_hat.mul(f1_hat));
                    let rem = num_diff
                        .div(f0_hat.mul(one_minus_mu_p))
                        .mul(s_gamma)
                        .mul(cplx_log1p_over_x(w_jump));
                    lead.add(rem)
                } else {
                    let lead = g0_hat.div(f0_hat).scale_f64(tau);
                    let num_diff = g1_hat.mul(f0_hat).sub(g0_hat.mul(f1_hat));
                    let f_tau = f0_hat.add(f1_hat.mul(exp_neg_gamma));
                    let ln_ratio = f_tau.div(one_minus_mu_p).ln_cut_plane();
                    let rem = num_diff.div(gamma.mul(f0_hat).mul(f1_hat)).mul(ln_ratio);
                    lead.sub(rem)
                };
                a_out = a_out.add(int_jump.scale(self.jump_intensity));
            }

            Ok(AffineRiccatiExponent {
                a_re: a_out.re,
                a_im: a_out.im,
                b_re: b_out.re,
                b_im: b_out.im,
            })
        })
    }
}

/// Option payoff varieties in Fontana's affine RFR framework.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AffineRfrOptionKind {
    ForwardLookingCaplet,
    ForwardLookingFloorlet,
    BackwardLookingCaplet,
    BackwardLookingFloorlet,
    TermBasisCaplet,
}

/// Prices a strike strip of forward-looking, backward-looking (pre-accrual `t <= S` and
/// in-accrual `S < t <= T`), and term-basis RFR caplets/floorlets. Gaussian
/// processes use the exact bond option. Other processes share one damped
/// `ExpSinh` quadrature across strikes.
///
/// After S, supply the known gross fixing for forward-looking options,
/// or gross compounding through t for backward-looking and term-basis
/// options. In this last period the term-basis strike includes the fixing.
#[allow(clippy::too_many_arguments)]
pub fn price_affine_rfr_caplet_strip<
    T: Real,
    A: AffineShortRateProcess<T>,
    C: YieldTermStructure<T>,
>(
    model: &A,
    curve: &C,
    kind: AffineRfrOptionKind,
    valuation_t: f64,
    start_s: f64,
    end_t: f64,
    strikes: &[T],
    accrued_compound: Option<T>,
) -> Result<Vec<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if !valuation_t.is_finite()
            || !start_s.is_finite()
            || !end_t.is_finite()
            || valuation_t < 0.0
            || start_s < 0.0
            || end_t <= start_s
            || valuation_t > end_t
        {
            return Err(RatesError::InvalidInput(
                "invalid dates in price_affine_rfr_caplet_strip (require 0 <= t <= T and S < T)"
                    .into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }
        let tau = end_t - start_s;
        let extended = |k: T| k.mul_add(T::from_f64(tau), T::one());
        if strikes.iter().any(|&k| {
            let gross = k.val().mul_add(tau, 1.);
            !gross.is_finite() || gross <= 0.
        }) {
            return Err(RatesError::InvalidInput(
                "extended strike K_tilde = 1 + (T - S)*K must be finite and positive".into(),
            ));
        }
        if let Some(acc) = accrued_compound
            && (!acc.all_lanes_finite() || acc.val() <= 0.0)
        {
            return Err(RatesError::InvalidInput(
                "accrued_compound must be finite and strictly positive".into(),
            ));
        }

        let checked = |prices: Vec<T>| {
            if prices.iter().all(Real::all_lanes_finite) {
                Ok(prices)
            } else {
                Err(RatesError::InvalidInput(
                    "non-finite affine optionlet value".into(),
                ))
            }
        };
        let forward = matches!(
            kind,
            AffineRfrOptionKind::ForwardLookingCaplet | AffineRfrOptionKind::ForwardLookingFloorlet
        );
        let is_cap = !matches!(
            kind,
            AffineRfrOptionKind::ForwardLookingFloorlet
                | AffineRfrOptionKind::BackwardLookingFloorlet
        );
        let p_t_end = model.zero_coupon_bond(curve, valuation_t, end_t)?;
        let in_accrual = valuation_t > start_s;
        let level = if in_accrual {
            let observed = accrued_compound.ok_or_else(|| {
                RatesError::InvalidInput(
                    "accrued_compound is required when valuation_t > start_s".into(),
                )
            })?;
            if forward || valuation_t == end_t {
                return checked(
                    strikes
                        .iter()
                        .map(|&k| {
                            let diff = (observed - T::one()) - k * tau;
                            p_t_end * (if is_cap { diff } else { -diff }).max_val(T::zero())
                        })
                        .collect(),
                );
            }
            observed
        } else {
            model.zero_coupon_bond(curve, valuation_t, start_s)?
        };
        let dt_pre = (start_s - valuation_t).max(0.);
        let basis = !in_accrual && kind == AffineRfrOptionKind::TermBasisCaplet;
        let gaussian = model.gaussian_ou_parameters();
        let deviation = if forward && dt_pre == 0. {
            Some(T::zero())
        } else {
            gaussian.map(|(a, sigma)| {
                use crate::rfr::{RfrRateType, hw_accrual_deviation};
                let rate_type = if forward {
                    RfrRateType::ForwardLooking
                } else {
                    RfrRateType::BackwardLooking
                };
                // The pre-reset term-basis payoff removes the common random
                // S-to-T bond. Its only shock is compounding during accrual.
                let span = end_t - valuation_t.max(start_s);
                hw_accrual_deviation(a, sigma, if basis { 0. } else { dt_pre }, span, rate_type)
            })
        };
        if let Some(sd) = deviation {
            let strike_df = if basis { level } else { p_t_end };
            let log_growth = if basis
                || (level.val() - strike_df.val()).abs() > f64::EPSILON.sqrt() * strike_df.val()
            {
                None
            } else if valuation_t == 0. {
                Some(ql_curves::log_discount_ratio(
                    curve, start_s, level, end_t, p_t_end,
                ))
            } else if let Some((a, sigma)) = gaussian {
                let t = valuation_t;
                let start = t.max(start_s);
                let initial = ql_curves::log_discount_ratio(
                    curve,
                    start,
                    curve.discount_factor(start),
                    end_t,
                    curve.discount_factor(end_t),
                );
                let x = model.state_at(t) - model.initial_state() * (-a * t).exp();
                let realized = if in_accrual { level.ln() } else { T::zero() };
                Some(realized + initial + gaussian_state_growth(a, sigma, x, t, start, end_t))
            } else {
                None
            };
            return checked(
                strikes
                    .iter()
                    .map(|&k| {
                        crate::rfr::hw_optionlet_pv(
                            level,
                            strike_df,
                            k * tau,
                            log_growth,
                            sd,
                            T::one(),
                            is_cap,
                        )
                    })
                    .collect(),
            );
        }

        let x0 = model.initial_state();
        let xt = model.state_at(valuation_t);
        let real_bond_exp = |h: f64| -> Result<(T, T), RatesError> {
            let exp_h =
                model.unshifted_riccati_exponent(T::one(), T::zero(), T::zero(), T::zero(), h)?;
            Ok((exp_h.a_re, exp_h.b_re))
        };
        let shift_integral = |u1: f64, u2: f64| -> Result<T, RatesError> {
            if u1 == u2 {
                return Ok(T::zero());
            }
            let (a1, b1) = real_bond_exp(u1)?;
            let (a2, b2) = real_bond_exp(u2)?;
            let pm1 = curve.discount_factor(u1);
            let pm2 = curve.discount_factor(u2);
            Ok(ql_math::scaled_math::log_ratio(pm1, pm2) + (a2 - a1) + (b2 - b1) * x0)
        };

        if in_accrual {
            let rem = end_t - valuation_t;
            let phi_t_end = shift_integral(valuation_t, end_t)?;
            let eval_psi_in = |z_re: T, z_im: T| -> Result<Cplx<T>, RatesError> {
                let z = Cplx::new(z_re, z_im);
                let r2 = model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), rem)?;
                let expo = z
                    .scale(-phi_t_end)
                    .add(Cplx::new(r2.a_re, r2.a_im))
                    .add(Cplx::new(r2.b_re, r2.b_im).scale(xt));
                Ok(expo.exp())
            };

            let eff_strikes: Vec<_> = strikes.iter().map(|&k| extended(k) / level).collect();
            let caps = evaluate_damped_expsinh_strip(T::one(), p_t_end, &eff_strikes, eval_psi_in)?;
            return checked(
                strikes
                    .iter()
                    .zip(caps)
                    .map(|(&k, cap)| {
                        let pv = level * cap;
                        if is_cap {
                            pv
                        } else {
                            pv - (level - extended(k) * p_t_end)
                        }
                    })
                    .collect(),
            );
        }

        let phi_t_s = shift_integral(valuation_t, start_s)?;
        let phi_s_end = shift_integral(start_s, end_t)?;
        let (a1_st, b1_st) = real_bond_exp(tau)?;
        let eval_psi_pre = |z_re: T, z_im: T| -> Result<Cplx<T>, RatesError> {
            let z = Cplx::new(z_re, z_im);
            match kind {
                AffineRfrOptionKind::BackwardLookingCaplet
                | AffineRfrOptionKind::BackwardLookingFloorlet => {
                    let r2 =
                        model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), tau)?;
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        r2.b_re,
                        r2.b_im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .sub(z.scale(phi_s_end))
                        .add(Cplx::new(r2.a_re + r1.a_re, r2.a_im + r1.a_im))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
                AffineRfrOptionKind::ForwardLookingCaplet
                | AffineRfrOptionKind::ForwardLookingFloorlet => {
                    let term_p = z.scale(b1_st);
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        term_p.re,
                        term_p.im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .add(z.scale(a1_st - phi_s_end))
                        .add(Cplx::new(r1.a_re, r1.a_im))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
                AffineRfrOptionKind::TermBasisCaplet => {
                    let r2 =
                        model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), tau)?;
                    let p_s = Cplx::new(r2.b_re, r2.b_im).sub(z.scale(b1_st));
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        p_s.re,
                        p_s.im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .add(Cplx::new(r2.a_re + r1.a_re, r2.a_im + r1.a_im))
                        .sub(z.scale(a1_st))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
            }
        };

        let psi_at_one = match kind {
            AffineRfrOptionKind::TermBasisCaplet => eval_psi_pre(T::one(), T::zero())?.re,
            _ => p_t_end,
        };
        let k_tildes: Vec<T> = strikes.iter().copied().map(extended).collect();
        let caps = evaluate_damped_expsinh_strip(level, psi_at_one, &k_tildes, eval_psi_pre)?;
        checked(
            k_tildes
                .into_iter()
                .zip(caps)
                .map(|(k, cap)| {
                    if is_cap {
                        cap
                    } else {
                        cap - (level - k * p_t_end)
                    }
                })
                .collect(),
        )
    })
}

/// Evaluates `E[D * (1 - kappa_j * exp(-Y))_+]` across all `kappa_j` simultaneously using
/// strike-shared `ExpSinh` quadrature along `z = 0.5 - i * lambda`:
/// `psi_0 - (1 / pi) * int_0^inf Re[ kappa_j^(0.5 - i*lambda) / (0.25 + lambda^2) * Psi(0.5 - i*lambda) ] d_lambda`.
fn evaluate_damped_expsinh_strip<T, F>(
    psi_zero: T,
    psi_one: T,
    kappas: &[T],
    eval_psi: F,
) -> Result<Vec<T>, RatesError>
where
    T: Real,
    F: Fn(T, T) -> Result<Cplx<T>, RatesError>,
{
    let psi_half = eval_psi(T::from_f64(0.5), T::zero())?.re;
    // Estimate primal variance scale v_0 from second difference of ln Psi(z) on {0, 0.5, 1};
    // hold `s0` strictly detached (`f64`) so quadrature nodes carry zero AD kinks.
    let v_ad = (psi_zero.ln() + psi_one.ln() - psi_half.ln() * 2.0) * 4.0;
    let v0 = v_ad.val().max(0.0);

    if v0 <= 1e-18 {
        return Ok(kappas
            .iter()
            .map(|&kap| (psi_zero - kap * psi_one).max_val(T::zero()))
            .collect());
    }

    // For ultra-tiny variance (e.g. t -> T^- intrinsic limit where v0 < 1e-9), subtract a
    // pole-matched smooth Gaussian control variate cancelling z = 0 and z = 1 identically.
    let use_cv = v0 < 1e-9;
    let (m_cv, v_cv) = if use_cv {
        let v_pos = v_ad.max_val(T::from_f64(1e-18));
        ((psi_zero / psi_one).ln(), v_pos)
    } else {
        (T::zero(), T::zero())
    };

    // Quantize primal `s0` to a power of two so quadrature nodes are locally constant under
    // both AD and finite-difference perturbations, and use `alpha_de = 0.7` in `ExpSinh`
    // to maintain wide strip analyticity and fine phase resolution on `JCIR++` tails.
    let s0_raw = (1.0 / v0.sqrt()).clamp(0.5, 1e8);
    let s0 = 2.0_f64.powi(s0_raw.log2().round() as i32);
    const ALPHA_DE: f64 = 0.7;
    const T_MIN: f64 = -5.5;
    const T_MAX: f64 = 3.8;
    const N_NODES: usize = 520;
    let h = (T_MAX - T_MIN) / (N_NODES - 1) as f64;
    let inv_pi = std::f64::consts::FRAC_1_PI;

    let ln_kappas: Vec<T> = kappas.iter().map(|&kap| kap.ln()).collect();
    let sqrt_kappas: Vec<T> = kappas.iter().map(|&kap| kap.sqrt()).collect();
    let mut integrals = vec![T::zero(); kappas.len()];

    for q_idx in 0..N_NODES {
        let t_node = T_MIN + q_idx as f64 * h;
        let sh = t_node.sinh();
        let ch = t_node.cosh();
        let arg = ALPHA_DE * sh;
        if arg > 52.0 {
            continue;
        }
        let lambda = s0 * arg.exp();
        let dlambda = lambda * ALPHA_DE * ch * h;
        let weight = dlambda * inv_pi / (0.25 + lambda * lambda);
        if weight <= 1e-30 {
            continue;
        }

        let mut psi_z = eval_psi(T::from_f64(0.5), T::from_f64(-lambda))?;
        if use_cv {
            let z = Cplx::new(T::from_f64(0.5), T::from_f64(-lambda));
            let z_m1 = Cplx::new(T::from_f64(-0.5), T::from_f64(-lambda));
            let cv_exp = z
                .scale(-m_cv)
                .add(z.mul(z_m1).scale(v_cv * 0.5))
                .exp()
                .scale(psi_zero);
            psi_z = psi_z.sub(cv_exp);
        }

        for s_idx in 0..kappas.len() {
            let phase = -ln_kappas[s_idx] * lambda;
            // Re[ (cos(phase) + i*sin(phase)) * (psi_re + i*psi_im) ]
            let re_part = phase.cos() * psi_z.re - phase.sin() * psi_z.im;
            integrals[s_idx] += sqrt_kappas[s_idx] * re_part * weight;
        }
    }

    if use_cv {
        let sig_cv = v_cv.sqrt();
        Ok(kappas
            .iter()
            .enumerate()
            .map(|(idx, &kap)| {
                // Smooth analytical Gaussian expectation E[psi_0 * (1 - kap * exp(-Y_cv))_+]
                // where E[exp(-Y_cv)] = psi_1 / psi_0 => Y_cv ~ N(m_cv + 0.5*v_cv, v_cv).
                let d1 = (m_cv - ln_kappas[idx] + v_cv * 0.5) / sig_cv;
                let d2 = d1 - sig_cv;
                let cv_price = psi_zero * d1.norm_cdf() - kap * psi_one * d2.norm_cdf();
                cv_price - integrals[idx]
            })
            .collect())
    } else {
        Ok(integrals
            .into_iter()
            .map(|int_val| psi_zero - int_val)
            .collect())
    }
}
