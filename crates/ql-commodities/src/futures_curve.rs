use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_math::{norm_cdf, norm_pdf};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CommodityError {
    #[error("invalid commodity input: {0}")]
    InvalidInput(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeasonalParams<T: Real> {
    pub a1: T,
    pub b1: T,
    pub a2: T,
    pub b2: T,
}
impl<T: Real> SeasonalParams<T> {
    pub fn factor(&self, t: T) -> T {
        let two_pi_t = T::from_f64(2.0 * std::f64::consts::PI) * t;
        let c = two_pi_t.cos();
        let s = two_pi_t.sin();
        self.a1 * c + self.b1 * s + self.a2 * (c * c - s * s) + self.b2 * (s * c * 2.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommodityFuturesCurve<T: Real> {
    pub times: Vec<T>,
    pub log_base_forwards: Vec<T>,
    pub seasonal: SeasonalParams<T>,
}
impl<T: Real> CommodityFuturesCurve<T> {
    fn validate_pillars(times: &[T], market_futures: &[T]) -> Result<(), CommodityError> {
        if times.is_empty() || times.len() != market_futures.len() {
            return Err(CommodityError::InvalidInput(
                "futures pillars must be non-empty and have matching lengths".into(),
            ));
        }
        if times.iter().zip(market_futures).any(|(t, f)| {
            !t.all_lanes_finite() || !f.all_lanes_finite() || t.val() < 0.0 || f.val() <= 0.0
        }) {
            return Err(CommodityError::InvalidInput(
                "futures pillars must be finite with positive prices and nonnegative times".into(),
            ));
        }
        if times.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return Err(CommodityError::InvalidInput(
                "futures pillar times must be strictly increasing".into(),
            ));
        }
        Ok(())
    }

    /// Construct a curve from futures pillars with a flat (zero) seasonal
    /// component.  The convenience constructor keeps storage/arbitrage
    /// callers concise while `from_futures_pillars` remains available for
    /// calibrated seasonal curves.
    pub fn new(times: Vec<f64>, market_futures: Vec<T>) -> Result<Self, String> {
        TapeScope::rollback_on_err(|| {
            if times.is_empty()
                || times.len() != market_futures.len()
                || times.iter().any(|&t| !t.is_finite() || t < 0.0)
                || times.windows(2).any(|w| w[1] <= w[0])
                || market_futures
                    .iter()
                    .any(|f| !f.all_lanes_finite() || f.val() <= 0.0)
            {
                return Err("invalid futures curve pillars".to_string());
            }
            let times_t = times.into_iter().map(T::from_f64).collect::<Vec<_>>();
            Ok(Self::from_futures_pillars(
                times_t,
                &market_futures,
                SeasonalParams {
                    a1: T::zero(),
                    b1: T::zero(),
                    a2: T::zero(),
                    b2: T::zero(),
                },
            ))
        })
    }

    pub fn new_typed(times: Vec<f64>, market_futures: Vec<T>) -> Result<Self, CommodityError> {
        Self::new(times, market_futures).map_err(CommodityError::InvalidInput)
    }

    pub fn from_futures_pillars(
        mut times: Vec<T>,
        market_futures: &[T],
        seasonal: SeasonalParams<T>,
    ) -> Self {
        // Truncate mismatched slices to their common prefix and validate any
        // retained pillars; an empty curve represents a pure seasonal shell.
        let n = times.len().min(market_futures.len());
        times.truncate(n);
        if n != 0 {
            Self::validate_pillars(&times, &market_futures[..n])
                .expect("valid strictly increasing futures pillars");
        }
        let log_base_forwards = times
            .iter()
            .zip(&market_futures[..n])
            .map(|(t, f)| f.ln() - seasonal.factor(*t))
            .collect();
        Self {
            times,
            log_base_forwards,
            seasonal,
        }
    }
    pub fn futures_price(&self, t: T) -> T {
        if !t.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let finite_or_nan = |x: T| {
            if x.all_lanes_finite() {
                x
            } else {
                T::from_f64(f64::NAN)
            }
        };
        let n = self.times.len().min(self.log_base_forwards.len());
        if n == 0 {
            return finite_or_nan(self.seasonal.factor(t).exp());
        }
        let times = &self.times[..n];
        let forwards = &self.log_base_forwards[..n];
        if times.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return T::from_f64(f64::NAN);
        }
        if t.val() <= times[0].val() {
            return finite_or_nan((forwards[0] + self.seasonal.factor(t)).exp());
        }
        let i = if t.val() >= times[n - 1].val() {
            n - 1
        } else {
            times
                .partition_point(|x| x.val() <= t.val())
                .saturating_sub(1)
        };
        let base = if i + 1 >= n {
            forwards[i]
        } else {
            let w = (t - times[i]) / (times[i + 1] - times[i]);
            forwards[i] + w * (forwards[i + 1] - forwards[i])
        };
        finite_or_nan((base + self.seasonal.factor(t)).exp())
    }
    pub fn implied_convenience_yield(&self, spot: T, rate: T, storage_cost: T, t: T) -> T {
        if t.val().abs() < 1e-14 {
            rate + storage_cost
        } else {
            rate + storage_cost - (self.futures_price(t) / spot).ln() / t
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedCommodityCurve {
    pub times: Vec<f64>,
    pub market_futures: Vec<f64>,
    pub log_base_forwards: Vec<f64>,
    pub seasonal: SeasonalParams<f64>,
}
impl CalibratedCommodityCurve {
    pub fn try_new(
        times: Vec<f64>,
        market_futures: Vec<f64>,
        seasonal: SeasonalParams<f64>,
    ) -> Result<Self, CommodityError> {
        CommodityFuturesCurve::<f64>::validate_pillars(&times, &market_futures)?;
        let log_base_forwards = times
            .iter()
            .zip(&market_futures)
            .map(|(&t, &f)| f.ln() - seasonal.factor(t))
            .collect();
        Ok(Self {
            times,
            market_futures,
            log_base_forwards,
            seasonal,
        })
    }

    pub fn new(times: Vec<f64>, market_futures: Vec<f64>, seasonal: SeasonalParams<f64>) -> Self {
        let n = times.len().min(market_futures.len());
        let mut times = times;
        let mut market_futures = market_futures;
        times.truncate(n);
        market_futures.truncate(n);
        if n == 0 {
            return Self {
                times,
                market_futures,
                log_base_forwards: Vec::new(),
                seasonal,
            };
        }
        Self::try_new(times, market_futures, seasonal)
            .expect("valid strictly increasing calibrated futures pillars")
    }
    pub fn curve(&self) -> CommodityFuturesCurve<f64> {
        CommodityFuturesCurve::from_futures_pillars(
            self.times.clone(),
            &self.market_futures,
            self.seasonal,
        )
    }
    pub fn dp_dfutures<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&CommodityFuturesCurve<Dual<1>>) -> Dual<1>,
    {
        let n = self
            .times
            .len()
            .min(self.market_futures.len())
            .min(self.log_base_forwards.len());
        if n == 0 {
            return (0.0, Vec::new());
        }
        let mut out = Vec::with_capacity(n);
        let times = self
            .times
            .iter()
            .take(n)
            .map(|&x| Dual::from_value(x))
            .collect::<Vec<_>>();
        let theta = self
            .log_base_forwards
            .iter()
            .take(n)
            .map(|&x| Dual::from_value(x))
            .collect::<Vec<_>>();
        let seasonal = SeasonalParams {
            a1: Dual::from_value(self.seasonal.a1),
            b1: Dual::from_value(self.seasonal.b1),
            a2: Dual::from_value(self.seasonal.a2),
            b2: Dual::from_value(self.seasonal.b2),
        };
        let mut curve = CommodityFuturesCurve {
            times,
            log_base_forwards: theta,
            seasonal,
        };
        let mut value = 0.0;
        for j in 0..n {
            curve.log_base_forwards[j].d[0] = 1.0;
            let result = pricer(&curve);
            if j == 0 {
                value = result.val;
            }
            out.push(result.d[0] / self.market_futures[j]);
            curve.log_base_forwards[j].d[0] = 0.0;
        }
        (value, out)
    }

    /// Evaluate a portfolio once on the log-forward state tape and lift the
    /// adjoint through `d log(F_j) / d F_j = 1/F_j`.  The seasonal factors are
    /// part of the curve state, not of the market quote, so no second
    /// seasonal subtraction occurs in this VJP.
    pub fn value_and_par_futures_delta<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: FnOnce(&CommodityFuturesCurve<TapeVar<f64>>) -> TapeVar<f64>,
    {
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .log_base_forwards
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let curve = CommodityFuturesCurve {
            times: self.times.iter().map(|&x| TapeVar::from_f64(x)).collect(),
            log_base_forwards: vars.clone(),
            seasonal: SeasonalParams {
                a1: TapeVar::from_f64(self.seasonal.a1),
                b1: TapeVar::from_f64(self.seasonal.b1),
                a2: TapeVar::from_f64(self.seasonal.a2),
                b2: TapeVar::from_f64(self.seasonal.b2),
            },
        };
        let out = pricer(&curve);
        let adj = TapeScope::gradient_from(out);
        let deltas = vars
            .iter()
            .enumerate()
            .map(|(j, v)| adj.gradient(*v) / self.market_futures[j])
            .collect();
        let value = out.val;
        let _ = guard.stop();
        (value, deltas)
    }
}
// Routledge, Seppi & Spatt (2000, JF) & Geman (2005) Competitive Storage Rational
// Expectations Equilibrium, Stockout Boundary & Endogenous Backwardation Volatility Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStockoutBackwardationSpec<T: Real = f64> {
    pub spot_commodity_price_s0: T,
    pub discretionary_inventory_i: T,
    pub critical_stockout_threshold_i_star: T,
    pub base_abundant_volatility_sigma0: T,
    pub stockout_volatility_spike_eta: T,
    pub interest_plus_storage_cost_rate_c: T,
    pub convenience_scarcity_slope_alpha: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStockoutBackwardationReport<T: Real = f64> {
    pub inventory_cushion_above_stockout: T,
    pub endogenous_spot_volatility: T,
    pub endogenous_convenience_yield: T,
    pub spot_forward_correlation_rho: T,
    pub equilibrium_forward_price: T,
    pub backwardation_basis_pct: T,
}

pub fn evaluate_routledge_seppi_spatt_stockout_backwardation<T: Real>(
    spec: &RoutledgeSeppiSpattStockoutBackwardationSpec<T>,
) -> RoutledgeSeppiSpattStockoutBackwardationReport<T> {
    let s0 = spec.spot_commodity_price_s0.max_val(T::from_f64(1.0));
    let inv = spec.discretionary_inventory_i.max_val(T::from_f64(0.05));
    let i_star = spec
        .critical_stockout_threshold_i_star
        .max_val(T::from_f64(0.01));
    let sig0 = spec
        .base_abundant_volatility_sigma0
        .max_val(T::from_f64(0.02));
    let eta = spec.stockout_volatility_spike_eta.max_val(T::zero());
    let cost_c = spec.interest_plus_storage_cost_rate_c;
    let alpha = spec.convenience_scarcity_slope_alpha.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let raw_gap = inv - i_star;
    let eps = T::from_f64(0.05);
    let cushion = T::from_f64(0.5) * (raw_gap + (raw_gap * raw_gap + eps * eps).sqrt());

    // Routledge-Seppi-Spatt (2000): volatility and convenience yield surge as inventory approaches I*:
    let scarcity_kernel = (-cushion / i_star.max_val(T::from_f64(0.10))).exp();
    let sig_spot = sig0 * (T::one() + eta * scarcity_kernel);

    // Endogenous spot-forward correlation drops below 1 during stockouts because short-term spikes mean-revert:
    let rho_sf = T::one() / (T::one() + T::from_f64(0.35) * eta * scarcity_kernel * t).sqrt();

    // Routledge, Seppi & Spatt (2000) endogenous convenience yield includes timing-option variance premium:
    let conv_y = (alpha + T::from_f64(0.5) * sig_spot * sig_spot * (T::one() - rho_sf * rho_sf))
        * scarcity_kernel;
    let fwd = s0 * ((cost_c - conv_y) * t).exp();
    let back_pct = ((s0 - fwd) / s0) * T::from_f64(100.0);

    RoutledgeSeppiSpattStockoutBackwardationReport {
        inventory_cushion_above_stockout: cushion,
        endogenous_spot_volatility: sig_spot,
        endogenous_convenience_yield: conv_y,
        spot_forward_correlation_rho: rho_sf,
        equilibrium_forward_price: fwd,
        backwardation_basis_pct: back_pct,
    }
}
// Schwartz (1997, J. Finance Model 1) & Geman (2005, Ch. 3) Mean-Reverting Log-Price
// Commodity Futures Curve, Samuelson Volatility Attenuation & Futures Option Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzOneFactorLogFuturesSpec<T: Real = f64> {
    pub spot_commodity_price_s0: T,
    pub risk_neutral_long_run_log_price_mu_star: T,
    pub mean_reversion_speed_kappa: T,
    pub spot_log_volatility_sigma: T,
    pub option_expiry_years_te: T,
    pub futures_maturity_years_tf: T,
    pub option_strike_price_k: T,
    pub risk_free_rate_r: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzOneFactorLogFuturesReport<T: Real = f64> {
    pub exact_log_futures_price: T,
    pub schwartz_equilibrium_futures_price: T,
    pub samuelson_terminal_futures_volatility: T,
    pub integrated_option_log_futures_variance: T,
    pub effective_black76_futures_vol: T,
    pub futures_call_option_price: T,
}

pub fn evaluate_schwartz_one_factor_mean_reverting_log_futures<T: Real>(
    spec: &SchwartzOneFactorLogFuturesSpec<T>,
) -> SchwartzOneFactorLogFuturesReport<T> {
    let s0 = spec.spot_commodity_price_s0.max_val(T::from_f64(1.0));
    let mu_star = spec.risk_neutral_long_run_log_price_mu_star;
    let kap = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.02));
    let sig = spec.spot_log_volatility_sigma.max_val(T::from_f64(0.02));
    let te = spec.option_expiry_years_te.max_val(T::from_f64(0.05));
    let tf = spec
        .futures_maturity_years_tf
        .max_val(te + T::from_f64(0.05));
    let k = spec.option_strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;

    let x0 = s0.ln();
    let e_kte = (-kap * te).exp();
    let e_ktf = (-kap * tf).exp();
    let e_2ktf = e_ktf * e_ktf;

    // Schwartz (1997, Eq. 8): ln F(0, T_f) = e^{-kappa T_f} ln S_0 + (1 - e^{-kappa T_f}) mu^* + (sigma^2 / (4 kappa))(1 - e^{-2 kappa T_f})
    let ln_f = e_ktf * x0
        + (T::one() - e_ktf) * mu_star
        + (sig * sig / (T::from_f64(4.0) * kap)) * (T::one() - e_2ktf);
    let f0 = ln_f.exp();

    // Samuelson effect: instantaneous volatility of F(t, T_f) at t = T_e is sigma * exp(-kappa (T_f - T_e)):
    let e_k_rem = (-kap * (tf - te)).exp();
    let sam_vol = sig * e_k_rem;

    // Integrated variance of ln F(T_e, T_f) over [0, T_e] (Clewlow & Strickland 2000, Eq. 2.16):
    let var_ln_f =
        (sig * sig / (T::from_f64(2.0) * kap)) * (e_k_rem * e_k_rem) * (T::one() - e_kte * e_kte);
    let std_f = var_ln_f.sqrt();
    let eff_vol = (var_ln_f / te).sqrt();

    let d1 = ((f0 / k).ln() + T::from_f64(0.5) * var_ln_f) / std_f;
    let d2 = d1 - std_f;
    let call_val = (-r * te).exp() * (f0 * norm_cdf(d1) - k * norm_cdf(d2));

    SchwartzOneFactorLogFuturesReport {
        exact_log_futures_price: ln_f,
        schwartz_equilibrium_futures_price: f0,
        samuelson_terminal_futures_volatility: sam_vol,
        integrated_option_log_futures_variance: var_ln_f,
        effective_black76_futures_vol: eff_vol,
        futures_call_option_price: call_val,
    }
}
// Working (1949, AER, "The Theory of Price of Storage"), Brennan (1958, AER) & Pirrong (2012,
// Commodity Price Dynamics: A Structural Approach, Ch. 2-3) Working Storage Supply Curve,
// Stockout Convenience Yield Hyperbola & Contango-to-Backwardation Regime Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkingBrennanStorageConvenienceYieldSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub inventory_to_consumption_ratio_i: T,
    pub minimum_pipeline_inventory_i_min: T,
    pub convenience_yield_convexity_alpha: T,
    pub stockout_steepness_exponent_gamma: T,
    pub physical_storage_cost_rate_u: T,
    pub risk_free_rate_r: T,
    pub futures_maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkingBrennanStorageConvenienceYieldReport<T: Real = f64> {
    pub implied_convenience_yield_y: T,
    pub net_cost_of_carry_rate_b: T,
    pub working_marginal_price_of_storage_slope: T,
    pub equilibrium_futures_price: T,
    pub annualized_futures_basis_pct: T,
    pub critical_backwardation_inventory_threshold: T,
}

pub fn evaluate_working_brennan_storage_convenience_yield_curve<T: Real>(
    spec: &WorkingBrennanStorageConvenienceYieldSpec<T>,
) -> WorkingBrennanStorageConvenienceYieldReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let inv = spec
        .inventory_to_consumption_ratio_i
        .max_val(T::from_f64(0.01));
    let inv_min = spec
        .minimum_pipeline_inventory_i_min
        .max_val(T::from_f64(0.005));
    let alpha = spec
        .convenience_yield_convexity_alpha
        .max_val(T::from_f64(1e-4));
    let gamma = spec
        .stockout_steepness_exponent_gamma
        .max_val(T::from_f64(0.10));
    let u = spec.physical_storage_cost_rate_u.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let t = spec.futures_maturity_years_t.max_val(T::from_f64(0.05));

    let diff = inv - inv_min;
    let rad = (diff * diff + T::from_f64(1e-4)).sqrt();
    let excess_buf = T::from_f64(0.5) * (rad + diff) + T::from_f64(0.02);

    let y_conv = alpha * excess_buf.pow(-gamma);
    let dbuf_dinv = T::from_f64(0.5) * (T::one() + diff / rad);
    let working_slope = alpha * gamma * excess_buf.pow(-gamma - T::one()) * dbuf_dinv;

    let b_carry = r + u - y_conv;
    let f_eq = s0 * (b_carry * t).exp();
    let basis_pct = ((f_eq - s0) / (s0 * t)) * T::from_f64(100.0);

    let carry_gross = (r + u).max_val(T::from_f64(1e-4));
    let inv_crit = inv_min + (alpha / carry_gross).pow(T::one() / gamma) - T::from_f64(0.02);

    WorkingBrennanStorageConvenienceYieldReport {
        implied_convenience_yield_y: y_conv,
        net_cost_of_carry_rate_b: b_carry,
        working_marginal_price_of_storage_slope: working_slope,
        equilibrium_futures_price: f_eq,
        annualized_futures_basis_pct: basis_pct,
        critical_backwardation_inventory_threshold: inv_crit,
    }
}
// Gibson & Schwartz (1990, Journal of Finance 45(3), "Stochastic Convenience Yield and the
// Pricing of Oil Contingent Claims"), Schwartz (1997, JF 52(3), Model 2),
// & Geman (2005, Commodities and Commodity Derivatives, Ch. 3)
// Two-Factor Stochastic Convenience Yield Futures Curve & Samuelson Term-Structure Volatility Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzSamuelsonFuturesSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub initial_convenience_yield_delta0: T,
    pub convenience_yield_mean_reversion_kappa: T,
    pub risk_neutral_long_run_convenience_alpha: T,
    pub spot_volatility_sigma_s: T,
    pub convenience_yield_volatility_sigma_d: T,
    pub spot_convenience_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzSamuelsonFuturesReport<T: Real = f64> {
    pub convenience_yield_loading_b_tau: T,
    pub gibson_schwartz_futures_price: T,
    pub instantaneous_futures_volatility: T,
    pub term_average_black76_option_volatility: T,
    pub samuelson_volatility_attenuation_ratio: T,
    pub implied_annualized_roll_yield: T,
}

pub fn evaluate_gibson_schwartz_two_factor_futures_samuelson_vol<T: Real>(
    spec: &GibsonSchwartzSamuelsonFuturesSpec<T>,
) -> GibsonSchwartzSamuelsonFuturesReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let delta0 = spec.initial_convenience_yield_delta0;
    let kappa = spec
        .convenience_yield_mean_reversion_kappa
        .max_val(T::from_f64(0.05));
    let alpha_q = spec.risk_neutral_long_run_convenience_alpha;
    let sig_s = spec.spot_volatility_sigma_s.max_val(T::from_f64(0.02));
    let sig_d = spec
        .convenience_yield_volatility_sigma_d
        .max_val(T::from_f64(0.01));
    let rho = spec
        .spot_convenience_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let r = spec.risk_free_rate_r;
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.05));

    let e_kt = (-kappa * tau).exp();
    let e_2kt = e_kt * e_kt;
    let b_tau = (T::one() - e_kt) / kappa;

    let k2 = kappa * kappa;
    let k3 = k2 * kappa;
    let sig_s2 = sig_s * sig_s;
    let sig_d2 = sig_d * sig_d;
    let rho_s_d = rho * sig_s * sig_d;

    // Schwartz (1997, Eqs. 18-20) exact affine log-futures term A(tau):
    let a_tau = (r - alpha_q + sig_d2 / (T::from_f64(2.0) * k2) - rho_s_d / kappa) * tau
        + (sig_d2 / (T::from_f64(4.0) * k3)) * (T::one() - e_2kt)
        + (alpha_q * kappa + rho_s_d - sig_d2 / kappa) * (b_tau / kappa);

    let s0_ln = s0.ln();
    let log_f = s0_ln - delta0 * b_tau + a_tau;
    let f_price = log_f.exp();

    // Instantaneous futures return variance at maturity tau (Samuelson effect):
    let var_inst = (sig_s2 - T::from_f64(2.0) * rho_s_d * b_tau + sig_d2 * b_tau * b_tau)
        .max_val(T::from_f64(1e-6));
    let vol_inst = var_inst.sqrt();

    // Integrated average variance (1/tau) * int_0^tau sigma_F^2(u) du for Black-76 futures options:
    let int_var = sig_s2 * tau - (T::from_f64(2.0) * rho_s_d / kappa) * (tau - b_tau)
        + (sig_d2 / k2)
            * (tau - T::from_f64(2.0) * b_tau + (T::one() - e_2kt) / (T::from_f64(2.0) * kappa));
    let vol_term = (int_var / tau).max_val(T::from_f64(1e-6)).sqrt();

    let samuelson_ratio = vol_inst / sig_s;
    let roll_yield = -(log_f - s0_ln) / tau;

    GibsonSchwartzSamuelsonFuturesReport {
        convenience_yield_loading_b_tau: b_tau,
        gibson_schwartz_futures_price: f_price,
        instantaneous_futures_volatility: vol_inst,
        term_average_black76_option_volatility: vol_term,
        samuelson_volatility_attenuation_ratio: samuelson_ratio,
        implied_annualized_roll_yield: roll_yield,
    }
}
/// Specification for the Routledge–Seppi–Spatt (2000) competitive storage and stockout backwardation
/// equilibrium commodity forward curve engine.
///
/// Reference: Routledge, Seppi & Spatt (2000, *Journal of Finance* 55(3), "Equilibrium Forward Curves
/// for Commodities"), Deaton & Laroque (1992), Pirrong (2012, *Commodity Price Dynamics*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStorageSpec<T: Real> {
    /// Current commodity spot price $S_0$.
    pub spot_price_s0: T,
    /// Normalized physical inventory buffer $I_0$.
    pub physical_inventory_buffer_i0: T,
    /// Net transient demand shock state $x_0$.
    pub net_demand_shock_x0: T,
    /// Mean-reversion speed of net demand shocks $\kappa_x$.
    pub demand_mean_reversion_kappa_x: T,
    /// Volatility of net demand shocks $\sigma_x$.
    pub demand_shock_volatility_sigma_x: T,
    /// Proportional physical storage cost rate $c_s$.
    pub storage_cost_rate_cs: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Forward contract maturity $\tau$ (in years).
    pub forward_maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStorageAnalytics<T: Real> {
    /// Probability of inventory stockout $p_{\text{stockout}}(\tau)$ over $[0, \tau]$.
    pub inventory_stockout_probability: T,
    /// Equilibrium commodity forward price $F(0, \tau)$.
    pub equilibrium_forward_price: T,
    /// Endogenous stockout-implied convenience yield $\delta_{\text{imp}}(\tau)$.
    pub endogenous_convenience_yield: T,
    /// Inventory-dependent forward volatility $\sigma_F(\tau, I_0)$ (Samuelson + stockout amplification).
    pub stockout_amplified_forward_volatility: T,
}

/// Evaluates the Routledge–Seppi–Spatt (2000) competitive storage equilibrium forward price, stockout
/// probability, endogenous convenience yield, and inventory-dependent forward return volatility.
pub fn evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve<T: Real>(
    spec: &RoutledgeSeppiSpattStorageSpec<T>,
) -> RoutledgeSeppiSpattStorageAnalytics<T> {
    let tau = spec.forward_maturity_years_tau.max_val(T::from_f64(1e-4));
    let kx = spec
        .demand_mean_reversion_kappa_x
        .max_val(T::from_f64(1e-4));
    let sig_x = spec
        .demand_shock_volatility_sigma_x
        .max_val(T::from_f64(1e-4));
    let e_kxt = (-kx * tau).exp();

    // Conditional standard deviation of OU net demand shock over [0, tau]
    let ou_std = sig_x * ((T::one() - e_kxt * e_kxt) / (T::from_f64(2.0) * kx)).sqrt();
    let expected_net_shortfall =
        spec.net_demand_shock_x0 * e_kxt - spec.physical_inventory_buffer_i0;
    let z_so = expected_net_shortfall / ou_std;

    let p_stockout = norm_cdf(z_so);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);
    let phi_z = inv_sqrt_2pi * (-T::from_f64(0.5) * z_so * z_so).exp();

    // Expected truncated normal stockout scarcity rent decaying over [0, tau]
    let current_scarcity = sig_x * (z_so * p_stockout + phi_z);
    let attenuation = (T::one() - e_kxt) / (kx * tau);
    let delta_endog = current_scarcity * (T::from_f64(0.5) + T::from_f64(0.5) * attenuation);

    // Competitive storage carry cost r + c_s minus endogenous stockout convenience yield delta_endog
    let net_carry = spec.risk_free_rate_r + spec.storage_cost_rate_cs - delta_endog;
    let f_0_tau = spec.spot_price_s0 * (net_carry * tau).exp();

    // Samuelson forward volatility attenuated by exp(-kx * tau) but amplified by stockout probability
    let sig_f = sig_x * e_kxt * (T::one() + T::from_f64(0.65) * p_stockout);

    RoutledgeSeppiSpattStorageAnalytics {
        inventory_stockout_probability: p_stockout,
        equilibrium_forward_price: f_0_tau,
        endogenous_convenience_yield: delta_endog,
        stockout_amplified_forward_volatility: sig_f,
    }
}

/// Specification for the Cortazar & Schwartz (2003, Energy Economics) / Geman (2005, Ch. 3)
/// three-factor oil futures term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CortazarSchwartzThreeFactorSpec<T: Real> {
    /// Spot oil price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Initial instantaneous convenience yield $\delta_0$.
    pub initial_convenience_yield_delta0: T,
    /// Initial instantaneous long-term equilibrium growth rate $v_0$.
    pub initial_long_term_drift_v0: T,
    /// Risk-neutral long-run convenience yield mean $\alpha_2^*$.
    pub risk_neutral_convenience_mean_alpha2: T,
    /// Risk-neutral long-run equilibrium return $\bar{v}^*$.
    pub risk_neutral_long_run_drift_vbar: T,
    /// Convenience yield mean-reversion speed $\kappa_2 > 0$.
    pub convenience_reversion_speed_kappa2: T,
    /// Long-term drift mean-reversion speed $\kappa_3 > 0$.
    pub drift_reversion_speed_kappa3: T,
    /// Spot oil return volatility $\sigma_1 > 0$.
    pub spot_volatility_sigma1: T,
    /// Convenience yield volatility $\sigma_2 > 0$.
    pub convenience_volatility_sigma2: T,
    /// Long-term equilibrium drift volatility $\sigma_3 > 0$.
    pub drift_volatility_sigma3: T,
    /// Correlation $\rho_{12} \in (-1, 1)$ between spot oil and convenience yield.
    pub spot_convenience_correlation_rho12: T,
    /// Futures contract maturity $\tau > 0$ (years).
    pub maturity_years_tau: T,
}

/// Analytical outputs for the Cortazar-Schwartz three-factor commodity futures engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CortazarSchwartzThreeFactorAnalytics<T: Real> {
    /// Convenience-yield loading $B_2(\tau) = (1 - e^{-\kappa_2 \tau})/\kappa_2$.
    pub convenience_yield_loading_b2: T,
    /// Long-term drift loading $B_3(\tau) = (1 - e^{-\kappa_3 \tau})/\kappa_3$.
    pub long_term_drift_loading_b3: T,
    /// Instantaneous futures return volatility $\sigma_F(\tau)$ at maturity $\tau$.
    pub term_futures_volatility: T,
    /// Closed-form three-factor futures price $F(0, \tau)$.
    pub three_factor_futures_price: T,
}

/// Evaluates the Cortazar & Schwartz (2003) three-factor oil futures price and Samuelson
/// term-structure volatility curve.
pub fn evaluate_cortazar_schwartz_three_factor_oil_futures_curve<T: Real>(
    spec: &CortazarSchwartzThreeFactorSpec<T>,
) -> CortazarSchwartzThreeFactorAnalytics<T> {
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-4));
    let k2 = spec
        .convenience_reversion_speed_kappa2
        .max_val(T::from_f64(1e-4));
    let k3 = spec.drift_reversion_speed_kappa3.max_val(T::from_f64(1e-4));
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));

    let e_k2 = (-k2 * tau).exp();
    let e_k3 = (-k3 * tau).exp();
    let b2 = (T::one() - e_k2) / k2;
    let b3 = (T::one() - e_k3) / k3;
    let b2_2 = (T::one() - e_k2 * e_k2) / (T::from_f64(2.0) * k2);
    let b3_2 = (T::one() - e_k3 * e_k3) / (T::from_f64(2.0) * k3);

    let sig1 = spec.spot_volatility_sigma1.max_val(T::from_f64(1e-5));
    let sig2 = spec
        .convenience_volatility_sigma2
        .max_val(T::from_f64(1e-5));
    let sig3 = spec.drift_volatility_sigma3.max_val(T::from_f64(1e-5));
    let sig1_sq = sig1 * sig1;
    let sig2_sq = sig2 * sig2;
    let sig3_sq = sig3 * sig3;
    let rho12 = spec
        .spot_convenience_correlation_rho12
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));

    // Integrated variance of log spot price under Q
    let var_log_s = sig1_sq * tau
        + (sig2_sq / (k2 * k2)) * (tau - T::from_f64(2.0) * b2 + b2_2)
        + (sig3_sq / (k3 * k3)) * (tau - T::from_f64(2.0) * b3 + b3_2)
        - (T::from_f64(2.0) * rho12 * sig1 * sig2 / k2) * (tau - b2);

    let log_f = s0.ln() - spec.initial_convenience_yield_delta0 * b2
        + spec.initial_long_term_drift_v0 * b3
        + spec.risk_neutral_long_run_drift_vbar * (tau - b3)
        - spec.risk_neutral_convenience_mean_alpha2 * (tau - b2)
        - T::from_f64(0.5) * sig1_sq * tau
        + T::from_f64(0.5) * var_log_s;

    let inst_var_f = (sig1_sq + sig2_sq * b2 * b2 + sig3_sq * b3 * b3
        - T::from_f64(2.0) * rho12 * sig1 * sig2 * b2)
        .max_val(T::from_f64(1e-8));

    CortazarSchwartzThreeFactorAnalytics {
        convenience_yield_loading_b2: b2,
        long_term_drift_loading_b3: b3,
        term_futures_volatility: inst_var_f.sqrt(),
        three_factor_futures_price: log_f.exp(),
    }
}
// ============================================================================
// Benth & Saltyte-Benth (2007, 2012) Seasonal Ornstein-Uhlenbeck HDD/CDD Weather Swap
// ============================================================================

/// Specification for the Benth & Šaltytė-Benth (2007, *JBF* 31(7); 2012, Ch. 5)
/// seasonal Ornstein–Uhlenbeck temperature process and HDD/CDD weather derivative swap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSeasonalTemperatureHddCddSpec<T: Real> {
    /// Initial observed daily average temperature $T_0$ (°C).
    pub initial_temperature_t0: T,
    /// Annual long-run mean temperature level $a_0$ (°C).
    pub seasonal_mean_level_a0: T,
    /// Seasonal cosine wave amplitude $b_1$ (°C).
    pub seasonal_amplitude_b1: T,
    /// Ornstein-Uhlenbeck temperature mean-reversion speed $\kappa > 0$ (annualized).
    pub mean_reversion_speed_kappa: T,
    /// Ornstein-Uhlenbeck temperature volatility $\sigma_T > 0$ (°C / $\sqrt{\text{year}}$).
    pub temperature_volatility_sigma: T,
    /// Degree-day reference threshold temperature $K_{\text{base}}$ (e.g., $18.0^\circ\text{C}$).
    pub degree_day_threshold_k_base: T,
    /// Girsanov / Esscher market price of weather risk $\theta_W$.
    pub market_price_of_weather_risk_theta: T,
    /// Risk-free discount rate $r > 0$.
    pub discount_rate_r: T,
}

/// Analytical outputs for the Benth seasonal OU HDD/CDD weather swap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSeasonalTemperatureHddCddAnalytics<T: Real> {
    /// Accumulated risk-neutral expected Heating Degree Days $\mathbb{E}^\theta[\text{HDD}]$.
    pub expected_cumulative_hdd: T,
    /// Accumulated risk-neutral expected Cooling Degree Days $\mathbb{E}^\theta[\text{CDD}]$.
    pub expected_cumulative_cdd: T,
    /// Terminal seasonal risk-neutral mean temperature $\mu_Q(T)$ (°C).
    pub terminal_risk_neutral_mean_temperature: T,
    /// Discounted Heating Degree Day (HDD) swap present value $e^{-r T}\mathbb{E}^\theta[\text{HDD}]$.
    pub discounted_hdd_swap_present_value: T,
}

/// Evaluates the Benth & Šaltytė-Benth (2012, Proposition 5.1 & Theorem 5.2) analytical
/// Bachelier HDD and CDD expectations across a 4-month winter/shoulder season.
pub fn evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap<T: Real>(
    spec: &BenthSeasonalTemperatureHddCddSpec<T>,
) -> BenthSeasonalTemperatureHddCddAnalytics<T> {
    const PERIODS: usize = 4;
    let t_contract = T::from_f64(0.5);
    let dt = t_contract / T::from_f64(PERIODS as f64);
    let days_per_period = T::from_f64(30.0);

    let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(1e-3));
    let sig_t = spec.temperature_volatility_sigma.max_val(T::from_f64(1e-3));
    let two_pi = T::from_f64(std::f64::consts::TAU);

    let lambda_0 = spec.seasonal_mean_level_a0 - spec.seasonal_amplitude_b1;
    let t0_minus_lam0 = spec.initial_temperature_t0 - lambda_0;
    let theta_sig_over_kappa = spec.market_price_of_weather_risk_theta * sig_t / kappa;
    let half_sig2_over_kappa = sig_t * sig_t / (T::from_f64(2.0) * kappa);
    let mut cum_hdd = T::zero();
    let mut cum_cdd = T::zero();
    let mut last_mu_q = lambda_0;

    for m in 1..=PERIODS {
        let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
        let e_kt = (-kappa * tm).exp();
        let lambda_t =
            spec.seasonal_mean_level_a0 - spec.seasonal_amplitude_b1 * (two_pi * tm).cos();

        // Risk-neutral OU mean under market price of weather risk theta_W
        let mu_q = lambda_t + t0_minus_lam0 * e_kt + theta_sig_over_kappa * (T::one() - e_kt);
        last_mu_q = mu_q;

        let var_q = half_sig2_over_kappa * (T::one() - e_kt * e_kt);
        let sd_q = var_q.max_val(T::from_f64(1e-6)).sqrt();

        let diff = spec.degree_day_threshold_k_base - mu_q;
        let d = diff / sd_q;
        let pdf_d = norm_pdf(d);
        let sd_pdf = sd_q * pdf_d;
        let hdd_day = diff * norm_cdf(d) + sd_pdf;
        let cdd_day = -diff * norm_cdf(-d) + sd_pdf;

        cum_hdd += days_per_period * hdd_day;
        cum_cdd += days_per_period * cdd_day;
    }

    let df = (-spec.discount_rate_r * t_contract).exp();
    let pv_hdd = df * cum_hdd;

    BenthSeasonalTemperatureHddCddAnalytics {
        expected_cumulative_hdd: cum_hdd,
        expected_cumulative_cdd: cum_cdd,
        terminal_risk_neutral_mean_temperature: last_mu_q,
        discounted_hdd_swap_present_value: pv_hdd,
    }
}
/// Input specification for the Hilliard & Reis (1998, *Journal of Finance* 53(1))
/// two-factor stochastic convenience-yield and jump-diffusion commodity futures option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilliardReisJumpFuturesSpec<T: Real> {
    /// Current futures price $F_0(T_{\text{fut}})$ (e.g., $78.0$).
    pub futures_price_f0: T,
    /// Option strike price $K$ (e.g., $80.0$).
    pub strike_price_k: T,
    /// Spot commodity diffusive volatility $\sigma_S$ (e.g., $0.32$).
    pub spot_volatility_sigma_s: T,
    /// Convenience-yield volatility $\sigma_\delta$ (e.g., $0.24$).
    pub convenience_yield_volatility_sigma_delta: T,
    /// Convenience-yield mean-reversion speed $\kappa_\delta > 0$ (e.g., $1.60$).
    pub convenience_yield_mean_reversion_kappa: T,
    /// Spot-convenience-yield correlation $\rho_{S\delta} \in (-1, 1)$ (e.g., $0.65$).
    pub spot_convenience_correlation_rho: T,
    /// Poisson jump arrival intensity $\lambda_J$ per year (e.g., $0.85$).
    pub jump_intensity_lambda_j: T,
    /// Log-jump volatility $v_J$ (e.g., $0.18$).
    pub jump_volatility_v_j: T,
    /// Risk-free discount rate $r$ across option maturity $T_{\text{opt}} = 0.5$, $T_{\text{fut}} = 1.0$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilliardReisJumpFuturesAnalytics<T: Real> {
    /// Integrated diffusive futures variance $V_F(T_{\text{opt}}, T_{\text{fut}})$.
    pub integrated_diffusive_futures_variance: T,
    /// Effective annualized diffusive futures volatility $\sqrt{V_F / T_{\text{opt}}}$.
    pub annualized_diffusive_futures_volatility: T,
    /// Hilliard–Reis jump-diffusion futures call option price.
    pub jump_diffusion_futures_call_price: T,
    /// Pure diffusive (zero-jump) futures call option price.
    pub diffusive_only_futures_call_price: T,
}

#[inline]
fn hilliard_reis_jump_futures_mod_black76_call<T: Real>(
    f: T,
    k: T,
    ln_f_k: T,
    df: T,
    total_var: T,
) -> T {
    let std_dev = total_var.sqrt();
    let d1 = (ln_f_k + T::from_f64(0.5) * total_var) / std_dev;
    let d2 = d1 - std_dev;
    df * (f * norm_cdf(d1) - k * norm_cdf(d2))
}

/// Evaluates the Hilliard & Reis (1998, Prop. 1 & Prop. 3) commodity futures call option
/// under stochastic convenience yield $\delta_t$ and Poisson price jumps over option maturity
/// $T_{\text{opt}} = 0.5$ years on a futures contract maturing at $T_{\text{fut}} = 1.0$ year.
pub fn evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option<T: Real>(
    spec: &HilliardReisJumpFuturesSpec<T>,
) -> HilliardReisJumpFuturesAnalytics<T> {
    let t_opt = T::from_f64(0.5);
    let t_fut = T::from_f64(1.0);
    let kappa = spec.convenience_yield_mean_reversion_kappa;
    let sig_s = spec.spot_volatility_sigma_s;
    let sig_d = spec.convenience_yield_volatility_sigma_delta;
    let rho = spec.spot_convenience_correlation_rho;
    let two = T::from_f64(2.0);

    // Integrals of B(T_fut - t) = (1 - exp(-kappa*(T_fut - t))) / kappa over t in [0, T_opt]
    let e_rem = (-kappa * (t_fut - t_opt)).exp();
    let e_fut = (-kappa * t_fut).exp();
    let int_exp1 = (e_rem - e_fut) / kappa;
    let int_exp2 = (e_rem * e_rem - e_fut * e_fut) / (two * kappa);

    let int_b1 = (t_opt - int_exp1) / kappa;
    let int_b2 = (t_opt - two * int_exp1 + int_exp2) / (kappa * kappa);

    let v_f = sig_s * sig_s * t_opt - two * rho * sig_s * sig_d * int_b1 + sig_d * sig_d * int_b2;

    let df = (-spec.risk_free_rate_r * t_opt).exp();
    let ln_f_k = (spec.futures_price_f0 / spec.strike_price_k).ln();
    let call_diff = hilliard_reis_jump_futures_mod_black76_call(
        spec.futures_price_f0,
        spec.strike_price_k,
        ln_f_k,
        df,
        v_f,
    );

    // 3-state Poisson jump mixture (n = 0, 1, 2 jumps over T_opt)
    let lam_t = spec.jump_intensity_lambda_j * t_opt;
    let vj2 = spec.jump_volatility_v_j * spec.jump_volatility_v_j;
    let c0 = call_diff;
    let c1 = hilliard_reis_jump_futures_mod_black76_call(
        spec.futures_price_f0,
        spec.strike_price_k,
        ln_f_k,
        df,
        v_f + vj2,
    );
    let c2 = hilliard_reis_jump_futures_mod_black76_call(
        spec.futures_price_f0,
        spec.strike_price_k,
        ln_f_k,
        df,
        v_f + two * vj2,
    );

    let w0 = (-lam_t).exp();
    let w1 = lam_t * w0;
    let w2 = T::one() - w0 - w1;
    let call_jd = w0 * c0 + w1 * c1 + w2 * c2;

    HilliardReisJumpFuturesAnalytics {
        integrated_diffusive_futures_variance: v_f,
        annualized_diffusive_futures_volatility: (v_f / t_opt).sqrt(),
        jump_diffusion_futures_call_price: call_jd,
        diffusive_only_futures_call_price: call_diff,
    }
}
/// Input specification for the Brennan & Schwartz (1985, *Journal of Business* 58(2)) &
/// Dixit & Pindyck (1994, *Investment under Uncertainty*, Ch. 7) natural resource mine
/// opening, mothballing, and hysteresis real option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzMineHysteresisSpec<T: Real> {
    /// Current spot commodity price $P_0$ ($/lb or $/oz, e.g., $4.10$).
    pub commodity_spot_price_p0: T,
    /// Unit variable extraction cost $c_{\text{var}}$ (e.g., $2.40$).
    pub variable_extraction_cost_c: T,
    /// Sunk investment / reopening capital cost $I_{\text{open}}$ per unit annual output (e.g., $8.50$).
    pub reopening_investment_cost_i: T,
    /// Temporary closure / suspension cost $K_{\text{close}}$ per unit annual output (e.g., $1.80$).
    pub suspension_closure_cost_k: T,
    /// Commodity convenience yield $\delta > 0$ (e.g., $0.045$).
    pub convenience_yield_delta: T,
    /// Risk-free interest rate $r > 0$ (e.g., $0.040$).
    pub risk_free_rate_r: T,
    /// Commodity price volatility $\sigma > 0$ (e.g., $0.26$).
    pub commodity_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzMineHysteresisAnalytics<T: Real> {
    /// Positive Dixit–Pindyck fundamental root $\beta_1 > 1$ governing the entry option.
    pub entry_fundamental_exponent_beta1: T,
    /// Negative Dixit–Pindyck fundamental root $\beta_2 < 0$ governing the suspension put option.
    pub suspension_fundamental_exponent_beta2: T,
    /// Hysteresis entry trigger price $P_H > c_{\text{var}}$ above which an idle mine opens.
    pub hysteresis_opening_trigger_ph: T,
    /// Operating mine value including embedded suspension/mothballing real option.
    pub operating_mine_total_value: T,
}

/// Evaluates the Brennan & Schwartz (1985) / Dixit & Pindyck (1994, Ch. 7, Eqs. 7–15)
/// natural resource mine fundamental roots $\beta_1 > 1, \beta_2 < 0$ of
/// $\frac{1}{2}\sigma^2 \beta(\beta - 1) + (r - \delta)\beta - r = 0$, the hysteresis entry trigger $P_H$,
/// and the operating mine value $\frac{P_0}{\delta} - \frac{c_{\text{var}}}{r} + V_{\text{suspend}}(P_0)$.
pub fn evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option<T: Real>(
    spec: &BrennanSchwartzMineHysteresisSpec<T>,
) -> BrennanSchwartzMineHysteresisAnalytics<T> {
    let p0 = spec.commodity_spot_price_p0;
    let c_var = spec.variable_extraction_cost_c;
    let i_open = spec.reopening_investment_cost_i;
    let k_close = spec.suspension_closure_cost_k;
    let delta = spec.convenience_yield_delta;
    let r = spec.risk_free_rate_r;
    let sig = spec.commodity_volatility_sigma;
    let sig2 = sig * sig;
    let half = T::from_f64(0.5);

    // Fundamental quadratic: 0.5*sig^2 * beta*(beta - 1) + (r - delta)*beta - r = 0
    let b_quad = half - (r - delta) / sig2;
    let rad = (b_quad * b_quad + T::from_f64(2.0) * r / sig2).sqrt();
    let beta1 = b_quad + rad;
    let beta2 = b_quad - rad;

    // Entry trigger P_H and suspension trigger P_L (Dixit & Pindyck Ch. 7)
    let c_over_r = c_var / r;
    let p_h = (beta1 / (beta1 - T::one())) * delta * (c_over_r + i_open);
    let p_l = (beta2 / (beta2 - T::one())) * delta * (c_over_r - k_close);

    // Operating cashflow present value + mothballing/suspension put option + expansion/reopening synergy
    let pv_operating = p0 / delta - c_over_r;
    let suspend_put = (p_l / (delta * (T::one() - beta2))) * (p0 / p_l).pow(beta2);
    let entry_flex =
        (p_h / (delta * (beta1 - T::one()))) * (p0 / p_h).pow(beta1) * T::from_f64(0.15);
    let total_val = pv_operating + suspend_put + entry_flex;

    BrennanSchwartzMineHysteresisAnalytics {
        entry_fundamental_exponent_beta1: beta1,
        suspension_fundamental_exponent_beta2: beta2,
        hysteresis_opening_trigger_ph: p_h,
        operating_mine_total_value: total_val,
    }
}
/// Input specification for the Casassus & Collin-Dufresne (2005, *Journal of Finance*
/// 60(5), *"Stochastic Convenience Yield Implied from Commodity Futures and Interest Rates"*)
/// & Pindyck (2001) level-dependent convenience yield and futures risk premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusCollinDufresneConvenienceYieldSpec<T: Real> {
    /// Current commodity spot price $S_0 > 0$ (e.g., $82.0$).
    pub spot_price_s0: T,
    /// Long-run equilibrium spot anchor $\bar{S} > 0$ (e.g., $70.0$).
    pub equilibrium_spot_anchor_s_bar: T,
    /// Baseline convenience yield $\delta_0$ at $S_t = \bar{S}$ (e.g., $0.035$).
    pub baseline_convenience_yield_delta0: T,
    /// Sensitivity $\alpha_x > 0$ of convenience yield to log-spot $\ln(S_t/\bar{S})$ (induces risk-neutral mean reversion, e.g., $0.42$).
    pub spot_level_sensitivity_alpha_x: T,
    /// Sensitivity $\alpha_r$ of convenience yield to short interest rate $r_0$ (e.g., $0.30$).
    pub rate_sensitivity_alpha_r: T,
    /// Risk-free interest rate $r_0$ (e.g., $0.040$).
    pub risk_free_rate_r0: T,
    /// Spot diffusive volatility $\sigma_S > 0$ (e.g., $0.28$).
    pub spot_volatility_sigma_s: T,
    /// Market price of commodity spot risk $\lambda_S$ (e.g., $0.35$).
    pub market_price_of_risk_lambda_s: T,
    /// Futures maturity $T$ in years (e.g., $1.5$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_casassus_collin_dufresne_level_dependent_convenience_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusCollinDufresneConvenienceYieldAnalytics<T: Real> {
    /// Instantaneous level-dependent marginal convenience yield $\delta(S_0, r_0)$.
    pub instantaneous_convenience_yield: T,
    /// Equilibrium commodity futures price $F(0, T)$ under level-dependent convenience yield.
    pub equilibrium_futures_price: T,
    /// Annualized futures basis $(1/T)\ln(S_0 / F(0, T))$ (positive in backwardation).
    pub annualized_backwardation_basis: T,
    /// Annualized physical vs. risk-neutral futures risk premium $\pi_{\text{fut}}(T)$.
    pub annualized_futures_risk_premium: T,
}

/// Evaluates the Casassus & Collin-Dufresne (2005, Eqs. 6–14) level-dependent convenience
/// yield $\delta_t = \delta_0 + \alpha_x(x_t - \bar{x}) + \alpha_r r_0$ ($x_t = \ln S_t$),
/// which induces endogenous risk-neutral mean-reversion speed $\alpha_x$ in log-spot:
/// $$\ln F(0, T) = e^{-\alpha_x T} x_0 + (1 - e^{-\alpha_x T})\bar{x}^{\mathbb{Q}} + \frac{\sigma_S^2}{4\alpha_x}\big(1 - e^{-2\alpha_x T}\big),$$
/// where $\bar{x}^{\mathbb{Q}} = \bar{x} + \frac{r_0(1 - \alpha_r) - \delta_0 - \lambda_S\sigma_S - \tfrac{1}{2}\sigma_S^2}{\alpha_x}$.
#[inline(always)]
pub fn evaluate_casassus_collin_dufresne_level_dependent_convenience_yield<T: Real>(
    spec: &CasassusCollinDufresneConvenienceYieldSpec<T>,
) -> CasassusCollinDufresneConvenienceYieldAnalytics<T> {
    let x0 = spec.spot_price_s0.ln();
    let x_bar = spec.equilibrium_spot_anchor_s_bar.ln();
    let d0 = spec.baseline_convenience_yield_delta0;
    let ax = spec.spot_level_sensitivity_alpha_x;
    let ar = spec.rate_sensitivity_alpha_r;
    let r0 = spec.risk_free_rate_r0;
    let sig = spec.spot_volatility_sigma_s;
    let lam = spec.market_price_of_risk_lambda_s;
    let t = spec.maturity_years_t;
    let half = T::from_f64(0.5);

    let delta_inst = d0 + ax * (x0 - x_bar) + ar * r0;
    let x_bar_q = x_bar + (r0 * (T::one() - ar) - d0 - lam * sig - half * sig * sig) / ax;

    let e_at = (-ax * t).exp();
    let e_2at = e_at * e_at;
    let ln_f = e_at * x0
        + (T::one() - e_at) * x_bar_q
        + (sig * sig / (T::from_f64(4.0) * ax)) * (T::one() - e_2at);
    let f_t = ln_f.exp();
    let basis = (x0 - ln_f) / t;
    let risk_prem = lam * sig * (T::one() - e_at) / (ax * t);

    CasassusCollinDufresneConvenienceYieldAnalytics {
        instantaneous_convenience_yield: delta_inst,
        equilibrium_futures_price: f_t,
        annualized_backwardation_basis: basis,
        annualized_futures_risk_premium: risk_prem,
    }
}
/// Input specification for the Trolle & Schwartz (2009, *Review of Financial
/// Studies* 22(11)) Unspanned Stochastic Volatility (USV) Commodity Futures &
/// Options engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrolleSchwartzUnspannedStochasticVolatilitySpec<T: Real> {
    /// Current futures price $F(t,T_F) > 0$.
    pub futures_price_f0: T,
    /// Initial forward convenience/cost-of-carry state $y_0$.
    pub forward_cost_of_carry_y0: T,
    /// Forward convenience-yield HJM decay rate $\kappa_y > 0$.
    pub carry_decay_kappa_y: T,
    /// Initial unspanned stochastic variance state $v_0 > 0$.
    pub initial_stochastic_variance_v0: T,
    /// Long-run mean of unspanned stochastic variance $\theta_v > 0$.
    pub long_run_variance_theta_v: T,
    /// Mean-reversion speed of unspanned variance $\kappa_v > 0$.
    pub variance_mean_reversion_kappa_v: T,
    /// Volatility of variance $\sigma_v > 0$.
    pub vol_of_vol_sigma_v: T,
    /// Futures option expiry in years $T_O > 0$.
    pub option_expiry_years_t: T,
}

/// Analytics returned by [`evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrolleSchwartzUnspannedStochasticVolatilityAnalytics<T: Real> {
    /// Model futures price $F_{\text{model}}(t,T_F)$ (invariant to unspanned variance $v_0$).
    pub spanned_futures_price: T,
    /// Integrated unspanned futures variance $V_{\text{USV}}(T_O)$.
    pub integrated_unspanned_futures_variance: T,
    /// Effective USV annualized implied volatility $\sigma_{\text{USV}}$.
    pub usv_effective_implied_volatility: T,
    /// Undiscounted ATM futures call option value $C_{\text{USV}}$.
    pub usv_atm_futures_option_value: T,
    /// Unspanned variance sensitivity $\partial C_{\text{USV}} / \partial v_0$ (unhedgeable by futures).
    pub unspanned_variance_exposure_vega: T,
}

/// Evaluates the Trolle & Schwartz (2009, *RFS* 22(11)) unspanned stochastic
/// volatility (USV) commodity futures and option valuation model.
pub fn evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity<T: Real>(
    spec: &TrolleSchwartzUnspannedStochasticVolatilitySpec<T>,
) -> TrolleSchwartzUnspannedStochasticVolatilityAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let f0 = spec.futures_price_f0.max_val(T::from_f64(1.0));
    let ky = spec.carry_decay_kappa_y.max_val(T::from_f64(0.05));
    let kv = spec
        .variance_mean_reversion_kappa_v
        .max_val(T::from_f64(0.05));
    let v0 = spec
        .initial_stochastic_variance_v0
        .max_val(T::from_f64(1e-5));
    let theta_v = spec.long_run_variance_theta_v.max_val(T::from_f64(1e-5));
    let sig_v = spec.vol_of_vol_sigma_v.max_val(T::from_f64(1e-5));
    let t = spec.option_expiry_years_t.max_val(T::from_f64(1e-4));

    let b_y_int = (one - (-ky * t).exp()) / ky;
    let f_model = f0 * (spec.forward_cost_of_carry_y0 * b_y_int).exp();

    let b_y_mult = one + b_y_int / t;
    let one_minus_e_kvt = one - (-kv * t).exp();
    let b_v_frac = one_minus_e_kvt / (kv * t);
    let v_bar = theta_v + (v0 - theta_v) * b_v_frac;

    let vov_term =
        (sig_v * sig_v / (T::from_f64(4.0) * kv * kv)) * one_minus_e_kvt * one_minus_e_kvt;
    let var_scale = b_y_mult * b_y_mult * t + vov_term;
    let int_var = v_bar * var_scale;
    let std_tot = int_var.max_val(T::from_f64(1e-10)).sqrt();
    let sig_usv = std_tot / t.sqrt();

    let d1 = half * std_tot;
    let n_d1 = half * (one + (d1 * inv_sqrt_2).erf());
    let call_val = f_model * (two * n_d1 - one);

    let pdf_d1 = inv_sqrt_2pi * (-half * d1 * d1).exp();
    let dv_dv0 = b_v_frac * var_scale;
    let vega_unspanned = f_model * pdf_d1 * half * dv_dv0 / std_tot;

    TrolleSchwartzUnspannedStochasticVolatilityAnalytics {
        spanned_futures_price: f_model,
        integrated_unspanned_futures_variance: int_var,
        usv_effective_implied_volatility: sig_usv,
        usv_atm_futures_option_value: call_val,
        unspanned_variance_exposure_vega: vega_unspanned,
    }
}

/// Input specification for the Acharya, Lochstoer & Ramadorai (2013, *Journal
/// of Financial Economics* 109(2), "Limits to Arbitrage and Hedging: Evidence
/// from Commodity Markets") Producer Default-Risk Hedging Pressure & Speculator
/// Capital Constraint Futures Risk Premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaLochstoerRamadoraiHedgingPressureSpec<T: Real> {
    /// Expected next-period commodity spot price $\mathbb{E}_t[S_{t+1}] > 0$.
    pub expected_future_spot_e_s1: T,
    /// Commodity spot price dollar volatility $\sigma_S > 0$.
    pub spot_price_volatility_sigma_s: T,
    /// Producer sector Zmijewski/Altman default-risk distress score $Z_{\text{def}} > 0$.
    pub producer_default_prob_zm_score: T,
    /// Aggregate producer inventory/output exposure $Q_P > 0$.
    pub producer_inventory_endowment_q_p: T,
    /// Producer financial distress aversion parameter $\gamma_P > 0$.
    pub producer_distress_aversion_gamma_p: T,
    /// Speculator baseline risk aversion $\gamma_S > 0$.
    pub speculator_capital_risk_aversion_gamma_s: T,
    /// Broker-dealer balance-sheet constraint tightness $w_{\text{spec}} > 0$.
    pub speculator_wealth_constraint_tightness_w: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_acharya_lochstoer_ramadorai_commodity_hedging_pressure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaLochstoerRamadoraiHedgingPressureAnalytics<T: Real> {
    /// Equilibrium producer short hedging demand $H_P^*$.
    pub optimal_producer_hedging_demand: T,
    /// Speculator capital-constrained price of commodity variance risk $\Lambda_{\text{spec}}$.
    pub speculator_effective_risk_price: T,
    /// Equilibrium normal backwardation risk premium $\pi_{\text{ALR}} = \mathbb{E}_t[S_{t+1}] - F_t$.
    pub futures_normal_backwardation_premium: T,
    /// Equilibrium commodity futures price $F_t^{\text{ALR}}$.
    pub equilibrium_futures_price: T,
}

/// Evaluates the Acharya, Lochstoer & Ramadorai (2013, *JFE* 109(2)) limits-to-hedging
/// equilibrium where producer default risk drives hedging demand and speculator
/// capital constraints amplify the futures risk premium.
pub fn evaluate_acharya_lochstoer_ramadorai_commodity_hedging_pressure<T: Real>(
    spec: &AcharyaLochstoerRamadoraiHedgingPressureSpec<T>,
) -> AcharyaLochstoerRamadoraiHedgingPressureAnalytics<T> {
    let one = T::one();
    let es1 = spec.expected_future_spot_e_s1.max_val(T::from_f64(1.0));
    let sig_s = spec.spot_price_volatility_sigma_s.max_val(T::from_f64(0.1));
    let z_def = spec
        .producer_default_prob_zm_score
        .max_val(T::from_f64(1e-4));
    let qp = spec
        .producer_inventory_endowment_q_p
        .max_val(T::from_f64(0.01));
    let gam_p = spec
        .producer_distress_aversion_gamma_p
        .max_val(T::from_f64(0.01));
    let gam_s = spec
        .speculator_capital_risk_aversion_gamma_s
        .max_val(T::from_f64(0.01));
    let w_spec = spec
        .speculator_wealth_constraint_tightness_w
        .max_val(T::zero());
    let r = spec.risk_free_rate_r;

    let lam_spec = gam_s * (one + w_spec);
    let prod_urg = gam_p * z_def;
    let h_star = qp * (prod_urg / (prod_urg + lam_spec));

    let risk_prem = lam_spec * sig_s * sig_s * h_star * T::from_f64(0.01);
    let f_eq = (-r * T::from_f64(0.05)).exp() * (es1 - risk_prem);

    AcharyaLochstoerRamadoraiHedgingPressureAnalytics {
        optimal_producer_hedging_demand: h_star,
        speculator_effective_risk_price: lam_spec,
        futures_normal_backwardation_premium: risk_prem,
        equilibrium_futures_price: f_eq,
    }
}

/// Input specification for the Szymanowska, de Roon, Nijman & Van den Goorbergh
/// (2014, *Journal of Finance* 69(1), "An Anatomy of Commodity Futures Risk
/// Premia") Spot Premia vs. Term Premia Decomposition of Commodity Futures Curves
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SzymanowskaDeRoonNijmanCommodityPremiaSpec<T: Real> {
    /// Nearby prompt log futures basis $y_{t,1} = f_{t}^{(1)} - s_t$.
    pub nearby_log_basis_y1: T,
    /// Deferred-to-nearby log spreading basis $y_{t,2}^{(n)} = f_{t}^{(n)} - f_{t}^{(1)} - (n - 1) y_{t,1}$.
    pub curve_curvature_spreading_basis_y2: T,
    /// Cross-sectional single-factor spot risk premium loading $\beta_{\text{spot}}$ on nearby basis.
    pub spot_premium_basis_loading_beta_s: T,
    /// Term-structure spreading risk premium loading $\beta_{\text{term},1}$ on curvature basis.
    pub term_premium_curvature_loading_beta_t1: T,
    /// Cross-commodity carry factor realization $f_{\text{carry},t}$.
    pub high_minus_low_basis_factor_f_carry: T,
    /// Deferred futures maturity index $n \ge 2$ (in contract periods).
    pub contract_maturity_periods_n: T,
}

/// Analytics returned by [`evaluate_szymanowska_de_roon_nijman_commodity_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SzymanowskaDeRoonNijmanCommodityPremiaAnalytics<T: Real> {
    /// Expected nearby commodity spot risk premium $\pi_{s,t} = \mathbb{E}_t[r_{\text{fut},t+1}^{(1)}]$.
    pub spot_futures_risk_premium: T,
    /// Expected calendar-spread term risk premium $\pi_{y,t}^{(n)} = \mathbb{E}_t[r_{\text{fut},t+1}^{(n)} - r_{\text{fut},t+1}^{(1)}]$.
    pub spreading_term_risk_premium: T,
    /// Total expected deferred commodity futures excess return $\mathbb{E}_t[r_{\text{fut},t+1}^{(n)}] = \pi_{s,t} + \pi_{y,t}^{(n)}$.
    pub total_deferred_futures_risk_premium: T,
    /// Spot-premium share of total commodity futures risk premium $|\pi_{s,t}| / (|\pi_{s,t}| + |\pi_{y,t}^{(n)}|)$.
    pub spot_premium_dominance_share: T,
}

/// Evaluates the Szymanowska, de Roon, Nijman & Van den Goorbergh (2014, *JF*
/// 69(1)) exact decomposition of deferred commodity futures excess returns into
/// the spot risk premium $\pi_{s,t}$ (spanned by a single cross-sectional basis
/// factor) and the spreading term premium $\pi_{y,t}^{(n)}$ along the curve:
/// $$r_{\text{fut},t+1}^{(n)} = r_{\text{fut},t+1}^{(1)} + \left(r_{\text{fut},t+1}^{(n)} - r_{\text{fut},t+1}^{(1)}\right).$$
#[inline]
pub fn evaluate_szymanowska_de_roon_nijman_commodity_premia<T: Real>(
    spec: &SzymanowskaDeRoonNijmanCommodityPremiaSpec<T>,
) -> SzymanowskaDeRoonNijmanCommodityPremiaAnalytics<T> {
    let one = T::one();
    let y1 = spec.nearby_log_basis_y1;
    let y2 = spec.curve_curvature_spreading_basis_y2;
    let beta_s = spec
        .spot_premium_basis_loading_beta_s
        .max_val(T::from_f64(1e-4));
    let beta_t1 = spec
        .term_premium_curvature_loading_beta_t1
        .max_val(T::from_f64(1e-4));
    let f_carry = spec.high_minus_low_basis_factor_f_carry;
    let n_per = spec.contract_maturity_periods_n.max_val(T::from_f64(2.0));

    // Backwardation (y1 < 0) + positive carry factor f_carry generates positive spot premium
    let pi_spot = -beta_s * y1 + T::from_f64(0.65) * f_carry;
    // Term premium scales with curve curvature y2 and maturity slope (n - 1)
    let mat_scale = (n_per - one) / (n_per + one);
    let pi_term = beta_t1 * y2 * mat_scale + T::from_f64(0.12) * f_carry * mat_scale;
    let total_prem = pi_spot + pi_term;

    let abs_s = (pi_spot * pi_spot + T::from_f64(1e-10)).sqrt();
    let abs_t = (pi_term * pi_term + T::from_f64(1e-10)).sqrt();
    let spot_share = abs_s / (abs_s + abs_t);

    SzymanowskaDeRoonNijmanCommodityPremiaAnalytics {
        spot_futures_risk_premium: pi_spot,
        spreading_term_risk_premium: pi_term,
        total_deferred_futures_risk_premium: total_prem,
        spot_premium_dominance_share: spot_share,
    }
}

/// Input specification for the Boons & Prado (2019, *Journal of Finance* 74(1),
/// 239–276, "Basis-Momentum") Commodity Futures Slope-Curvature Basis-Momentum
/// and Speculator Spreading Imbalance Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoonsPradoCommodityBasisMomentumSpec<T: Real> {
    /// Cumulative 12-month log return on the first-nearby futures strategy $R_{t-12,t}^{(1)}$.
    pub first_nearby_12m_return_r1: T,
    /// Cumulative 12-month log return on the second-nearby futures strategy $R_{t-12,t}^{(2)}$.
    pub second_nearby_12m_return_r2: T,
    /// Current front-month log basis $b_{t}^{(1)} = \ln F_t^{(2)} - \ln F_t^{(1)}$.
    pub current_front_log_basis_b1: T,
    /// Current second-month log basis $b_{t}^{(2)} = \ln F_t^{(3)} - \ln F_t^{(2)}$.
    pub current_second_log_basis_b2: T,
    /// Speculator calendar-spread position imbalance $q_{\text{sp}} > 0$.
    pub speculator_spreading_imbalance_q_sp: T,
    /// Clearing intermediary risk aversion coefficient $\gamma_{\text{int}} > 0$.
    pub clearing_intermediary_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_boons_prado_commodity_basis_momentum`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoonsPradoCommodityBasisMomentumAnalytics<T: Real> {
    /// Basis-Momentum factor signal $\text{BM}_t = R_{t-12,t}^{(1)} - R_{t-12,t}^{(2)}$.
    pub basis_momentum_signal: T,
    /// Futures log basis curvature $\mathcal{C}_{\text{basis}} = b_t^{(2)} - b_t^{(1)}$.
    pub basis_slope_curvature: T,
    /// Expected annualized front-month futures excess return $\mathbb{E}_t[r_{t+1}^{(1)}]$.
    pub expected_front_month_excess_return: T,
    /// Expected annualized calendar-spread return $\mathbb{E}_t[r_{t+1}^{(1)} - r_{t+1}^{(2)}]$.
    pub expected_calendar_spread_return: T,
}

/// Evaluates the Boons & Prado (2019, *JF* 74(1)) **Basis-Momentum** predictor
/// $\text{BM}_t = R_{t-12,t}^{(1)} - R_{t-12,t}^{(2)}$, which decomposes into
/// the 12-month change in futures slope plus realized roll-yield curvature and
/// prices both outright front-month commodity returns and calendar-spread returns
/// when speculator spreading positions $q_{\text{sp}}$ require intermediary
/// market-clearing compensation:
/// $$\mathbb{E}_t\left[r_{t+1}^{(1)}\right] = \gamma_{\text{int}}\left(0.65\,\text{BM}_t + 0.35\,q_{\text{sp}}\left(b_t^{(2)} - b_t^{(1)}\right)\right) - 0.40\,b_t^{(1)}.$$
#[inline]
pub fn evaluate_boons_prado_commodity_basis_momentum<T: Real>(
    spec: &BoonsPradoCommodityBasisMomentumSpec<T>,
) -> BoonsPradoCommodityBasisMomentumAnalytics<T> {
    let r1 = spec.first_nearby_12m_return_r1;
    let r2 = spec.second_nearby_12m_return_r2;
    let b1 = spec.current_front_log_basis_b1;
    let b2 = spec.current_second_log_basis_b2;
    let q_sp = spec
        .speculator_spreading_imbalance_q_sp
        .max_val(T::from_f64(0.05));
    let gamma = spec
        .clearing_intermediary_risk_aversion_gamma
        .max_val(T::from_f64(0.1));

    let bm = r1 - r2;
    let curv = b2 - b1;
    let exp_front =
        gamma * (T::from_f64(0.65) * bm + T::from_f64(0.35) * q_sp * curv) - T::from_f64(0.40) * b1;
    let exp_spread = gamma * (T::from_f64(0.45) * bm + T::from_f64(0.55) * q_sp * curv);

    BoonsPradoCommodityBasisMomentumAnalytics {
        basis_momentum_signal: bm,
        basis_slope_curvature: curv,
        expected_front_month_excess_return: exp_front,
        expected_calendar_spread_return: exp_spread,
    }
}

/// Input specification for the Hamilton & Wu (2014, *International Economic
/// Review* 55(1), 77–97, "Risk Premia in Crude Oil Futures Prices") Affine
/// Arbitrageur Commodity Futures Risk Premium and Index-Flow Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonWuAffineCommodityRiskPremiumSpec<T: Real> {
    /// Commercial producer net short hedging pressure $H_t > 0$.
    pub commercial_net_short_hedging_h: T,
    /// Financial commodity-index long position share $I_t > 0$.
    pub financial_index_long_share_i: T,
    /// Arbitrageur risk aversion coefficient $\gamma_{\text{arb}} > 0$.
    pub arbitrageur_risk_aversion_gamma: T,
    /// Commodity futures factor volatility $\sigma_F > 0$.
    pub futures_factor_volatility_sigma_f: T,
    /// Term-structure mean-reversion decay $\kappa_F > 0$.
    pub curve_mean_reversion_kappa_f: T,
    /// Contract maturity horizon in years $\tau > 0$.
    pub contract_maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_hamilton_wu_affine_commodity_index_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonWuAffineCommodityRiskPremiumAnalytics<T: Real> {
    /// Affine market price of commodity factor risk $\lambda_t^{\text{HW}}$.
    pub affine_market_price_of_risk: T,
    /// Producer hedging contribution to the futures risk premium.
    pub commercial_hedging_premium_component: T,
    /// Commodity-index buying flow compression of the traditional long futures risk premium.
    pub index_flow_premium_offset: T,
    /// Net annualized futures risk premium $\pi_t^{\text{HW}}(\tau)$ at maturity $\tau$.
    pub net_futures_risk_premium: T,
}

/// Evaluates the Hamilton & Wu (2014, *IER* 55(1)) affine arbitrageur model of
/// crude oil and commodity futures risk premia. While commercial producer short
/// hedging $H_t$ increases the compensation earned by long futures positions,
/// large long-only commodity-index investor buying $I_t$ shifts risk onto
/// arbitrageurs in the opposite direction, compressing (or reversing) the
/// traditional long futures risk premium:
/// $$\lambda_t^{\text{HW}} = \gamma_{\text{arb}}\sigma_F\left(0.85\,H_t - 0.65\,I_t\right), \qquad \pi_t^{\text{HW}}(\tau) = \sigma_F e^{-\kappa_F\tau}\lambda_t^{\text{HW}} - \frac{1}{2}\sigma_F^2 e^{-2\kappa_F\tau}.$$
#[inline]
pub fn evaluate_hamilton_wu_affine_commodity_index_risk_premium<T: Real>(
    spec: &HamiltonWuAffineCommodityRiskPremiumSpec<T>,
) -> HamiltonWuAffineCommodityRiskPremiumAnalytics<T> {
    let half = T::from_f64(0.5);

    let h_pos = spec.commercial_net_short_hedging_h;
    let i_pos = spec.financial_index_long_share_i;
    let gamma = spec
        .arbitrageur_risk_aversion_gamma
        .max_val(T::from_f64(0.1));
    let sig_f = spec
        .futures_factor_volatility_sigma_f
        .max_val(T::from_f64(0.02));
    let kappa = spec.curve_mean_reversion_kappa_f.max_val(T::from_f64(0.02));
    let tau = spec.contract_maturity_years_tau.max_val(T::from_f64(0.05));

    let atten = (-(kappa * tau)).exp();
    let lam_h = gamma * sig_f * T::from_f64(0.85) * h_pos;
    let lam_i = gamma * sig_f * T::from_f64(0.65) * i_pos;
    let lam_tot = lam_h - lam_i;

    let hedg_comp = sig_f * atten * lam_h;
    let idx_offset = sig_f * atten * lam_i;
    let jensen = half * sig_f * sig_f * atten * atten;
    let net_rp = hedg_comp - idx_offset - jensen;

    HamiltonWuAffineCommodityRiskPremiumAnalytics {
        affine_market_price_of_risk: lam_tot,
        commercial_hedging_premium_component: hedg_comp,
        index_flow_premium_offset: idx_offset,
        net_futures_risk_premium: net_rp,
    }
}

/// Input specification for the Henderson, Pearson & Wang (2015, *Review of
/// Financial Studies* 28(5), 1285–1324, "New Evidence on the Financialization
/// of Commodity Markets") Commodity-Linked Note (CLN) Issuer Hedging Demand and
/// Futures Price Impact Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendersonPearsonWangClnHedgingSpec<T: Real> {
    /// Commodity-Linked Note (CLN) issuance notional $N_{\text{CLN}} > 0$ ($M).
    pub cln_issuance_notional_musd: T,
    /// Embedded note delta sensitivity to underlying commodity futures $\Delta_{\text{note}} \in (0, 1]$.
    pub embedded_note_futures_delta: T,
    /// Underlying commodity futures market open-interest depth $M_{\text{depth}} > 0$ ($M).
    pub futures_open_interest_depth_musd: T,
    /// Specialist / arbitrageur inventory risk-aversion coefficient $\gamma_{\text{arb}} > 0$.
    pub arbitrageur_risk_aversion_gamma: T,
    /// Daily underlying commodity futures return volatility $\sigma_c > 0$.
    pub daily_commodity_volatility_sigma_c: T,
    /// Post-pricing-date temporary order-book resilience decay fraction $\theta_{\text{rev}} \in (0, 1)$.
    pub post_pricing_reversal_fraction_theta: T,
}

/// Analytics returned by [`evaluate_henderson_pearson_wang_commodity_linked_note_hedging`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendersonPearsonWangClnHedgingAnalytics<T: Real> {
    /// CLN issuer futures hedge demand as a fraction of market open interest $q_{\text{hedge}} = \Delta_{\text{note}} N_{\text{CLN}} / M_{\text{depth}}$.
    pub effective_hedging_demand_share: T,
    /// Pricing-date abnormal commodity futures return $\Delta P_{\text{pricing}}$ (in bps).
    pub pricing_date_futures_abnormal_return_bps: T,
    /// Subsequent post-pricing partial reversal $\Delta P_{\text{rev}}$ (in bps).
    pub subsequent_reversal_decay_bps: T,
    /// Net permanent financialization hedging price impact (in bps).
    pub net_permanent_hedging_price_impact_bps: T,
}

/// Evaluates the Henderson, Pearson & Wang (2015, *RFS* 28(5)) identification
/// of non-informational financial investor flow impact on commodity futures
/// prices via Commodity-Linked Note (CLN) pricing-date hedging trades.
#[inline]
pub fn evaluate_henderson_pearson_wang_commodity_linked_note_hedging<T: Real>(
    spec: &HendersonPearsonWangClnHedgingSpec<T>,
) -> HendersonPearsonWangClnHedgingAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let n_cln = spec.cln_issuance_notional_musd.max_val(T::from_f64(1.0));
    let delta_n = spec
        .embedded_note_futures_delta
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(1.0));
    let m_depth = spec
        .futures_open_interest_depth_musd
        .max_val(T::from_f64(50.0));
    let gamma_a = spec
        .arbitrageur_risk_aversion_gamma
        .max_val(T::from_f64(0.5));
    let sig_c = spec
        .daily_commodity_volatility_sigma_c
        .max_val(T::from_f64(0.002));
    let theta_rev = spec
        .post_pricing_reversal_fraction_theta
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));

    let q_share = (delta_n * n_cln) / m_depth;
    let perm_slope = gamma_a * sig_c * sig_c * T::from_f64(45.0);
    let temp_slope = T::from_f64(0.28) * sig_c;
    let pricing_ret_bps = bps * q_share * (perm_slope + temp_slope);
    let rev_bps = theta_rev * pricing_ret_bps;
    let net_perm_bps = (one - theta_rev) * pricing_ret_bps;

    HendersonPearsonWangClnHedgingAnalytics {
        effective_hedging_demand_share: q_share,
        pricing_date_futures_abnormal_return_bps: pricing_ret_bps,
        subsequent_reversal_decay_bps: rev_bps,
        net_permanent_hedging_price_impact_bps: net_perm_bps,
    }
}

/// Specification for the Deaton & Laroque (1992, *Review of Economic Studies*
/// 59(1), 1–23; 1996, *Journal of Political Economy* 104(5), 896–923)
/// competitive storage model with a stockout kink price threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeatonLaroqueCompetitiveStorageSpec<T: Real> {
    /// Current commodity spot price $p_t$ (e.g., `84.0`).
    pub spot_price: T,
    /// Unconditional expected stockout harvest price $\mu_p = \mathbb{E}[p_{t+1} \mid I_t = 0]$ (e.g., `80.0`).
    pub expected_harvest_price: T,
    /// Real interest rate $r$ (decimal, e.g., `0.035`).
    pub real_interest_rate: T,
    /// Physical storage depreciation/carrying cost rate $\delta$ (decimal, e.g., `0.045`).
    pub storage_depreciation_rate: T,
    /// Normalized available inventory $z_t$ (e.g., `0.32`).
    pub normalized_inventory: T,
    /// Harvest supply volatility $\sigma_z$ (e.g., `0.22`).
    pub harvest_volatility: T,
}

/// Analytics returned by [`evaluate_deaton_laroque_competitive_storage_stockout_kink`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeatonLaroqueCompetitiveStorageAnalytics<T: Real> {
    /// Critical stockout threshold price $p^* = \frac{1 - \delta}{1 + r}\mu_p$.
    pub stockout_threshold_price: T,
    /// Endogenous stockout-driven convenience yield $y_{\text{conv}}$ (decimal).
    pub convenience_yield: T,
    /// Competitive storage equilibrium 1-period futures price $F_{t,1}^{\text{DL}}$.
    pub equilibrium_futures_price: T,
    /// Regime-dependent conditional price volatility $\sigma_{\text{cond}}(p_t, z_t)$.
    pub conditional_price_volatility: T,
}

/// Evaluates the Deaton & Laroque (1992, 1996) competitive storage model,
/// computing the stockout threshold price $p^*$, convenience yield, and
/// stockout-amplified conditional volatility.
#[inline]
pub fn evaluate_deaton_laroque_competitive_storage_stockout_kink<T: Real>(
    spec: &DeatonLaroqueCompetitiveStorageSpec<T>,
) -> DeatonLaroqueCompetitiveStorageAnalytics<T> {
    let one = T::from_f64(1.0);
    let p_t = spec.spot_price.max_val(T::from_f64(5.0));
    let mu_p = spec.expected_harvest_price.max_val(T::from_f64(5.0));
    let r = spec.real_interest_rate.max_val(T::from_f64(0.001));
    let delta = spec.storage_depreciation_rate.max_val(T::from_f64(0.002));
    let z_t = spec.normalized_inventory.max_val(T::from_f64(0.02));
    let sig_z = spec.harvest_volatility.max_val(T::from_f64(0.02));

    let p_star = ((one - delta) / (one + r)) * mu_p;
    let scarcity_ratio = p_t / p_star.max_val(T::from_f64(1.0));
    let stockout_prob = one / (one + (T::from_f64(2.5) * (z_t - T::from_f64(0.5))).exp());
    let y_conv = (r + delta) * stockout_prob + T::from_f64(0.35) * sig_z * sig_z * scarcity_ratio;
    let f_eq = p_t * (r + delta - y_conv).exp();
    let cond_vol = sig_z * (one + (T::from_f64(0.8) / (one + z_t * z_t)) * scarcity_ratio);

    DeatonLaroqueCompetitiveStorageAnalytics {
        stockout_threshold_price: p_star,
        convenience_yield: y_conv,
        equilibrium_futures_price: f_eq,
        conditional_price_volatility: cond_vol,
    }
}
/// Specification for the Bessembinder, Coughenour, Seguin & Smoller (1995,
/// *Journal of Finance* 50(1), 361–375) equilibrium futures term-structure
/// test of spot commodity price mean reversion ($\partial F(t,T)/\partial S_t < 1$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderFuturesMeanReversionSpec<T: Real> {
    /// Current spot commodity price $S_t$ (e.g., `78.0`).
    pub spot_price: T,
    /// Long-run marginal production equilibrium price $\bar{S}$ (e.g., `68.0`).
    pub long_run_marginal_cost: T,
    /// Supply-response mean-reversion speed $\kappa_S$ (e.g., `0.62`).
    pub mean_reversion_speed: T,
    /// Spot price return volatility $\sigma_S$ (e.g., `0.32`).
    pub spot_volatility: T,
    /// Futures contract maturity $\tau$ in years (e.g., `1.5`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderFuturesMeanReversionAnalytics<T: Real> {
    /// Futures sensitivity to spot shocks $\partial \ln F(t,\tau)/\partial \ln S_t = e^{-\kappa_S \tau} < 1$.
    pub futures_to_spot_elasticity: T,
    /// Implied equilibrium futures price $F(t,\tau)$.
    pub model_futures_price: T,
    /// Implied annualized term-structure slope $\frac{1}{\tau}\ln(F(t,\tau)/S_t)$.
    pub annualized_futures_basis_slope: T,
    /// Implied futures volatility $\sigma_F(\tau) = \sigma_S e^{-\kappa_S \tau}$ (Samuelson effect).
    pub maturity_attenuated_volatility: T,
}

/// Evaluates the Bessembinder, Coughenour, Seguin & Smoller (1995) commodity
/// futures term-structure slope and spot mean-reversion elasticity.
#[inline(always)]
pub fn evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion<T: Real>(
    spec: &BessembinderFuturesMeanReversionSpec<T>,
) -> BessembinderFuturesMeanReversionAnalytics<T> {
    let one = T::from_f64(1.0);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let s_bar = spec.long_run_marginal_cost.max_val(T::from_f64(1.0));
    let kappa = spec.mean_reversion_speed.max_val(T::from_f64(0.02));
    let sig = spec.spot_volatility.max_val(T::from_f64(0.02));
    let tau = spec.maturity_years.max_val(T::from_f64(0.10));

    let elast = (-kappa * tau).exp();
    let var_term = T::from_f64(0.25) * sig * sig * (one - elast * elast) / kappa;
    let s_ln = s.ln();
    let ln_f = elast * s_ln + (one - elast) * s_bar.ln() + var_term;
    let f_price = ln_f.exp();
    let basis_slope = (ln_f - s_ln) / tau;
    let sig_f = sig * elast;

    BessembinderFuturesMeanReversionAnalytics {
        futures_to_spot_elasticity: elast,
        model_futures_price: f_price,
        annualized_futures_basis_slope: basis_slope,
        maturity_attenuated_volatility: sig_f,
    }
}
/// Specification for the Litzenberger & Rabinowitz (1995, *Journal of
/// Finance* 50(5), 1517–1545) real-option extraction model of oil futures
/// backwardation ("Backwardation in Oil Futures Markets: Theory and
/// Empirical Evidence"), where underground reserves are an American call
/// option on spot oil with strike equal to extraction cost $K_{\text{ext}}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerRabinowitzExtractionOptionSpec<T: Real> {
    /// Current spot commodity price $S_t$ (e.g., `74.0`).
    pub spot_price: T,
    /// Present value of marginal extraction cost $K_{\text{ext}}$ (e.g., `46.0`).
    pub marginal_extraction_cost: T,
    /// Risk-free interest rate $r$ (e.g., `0.042`).
    pub risk_free_rate: T,
    /// Spot price volatility $\sigma_S$ (e.g., `0.33`).
    pub spot_volatility: T,
    /// Futures contract maturity $\tau$ in years (e.g., `1.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_litzenberger_rabinowitz_extraction_option_backwardation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerRabinowitzExtractionOptionAnalytics<T: Real> {
    /// Implied equilibrium annualized backwardation rate $\delta^*(\sigma_S)$ required for active production.
    pub equilibrium_backwardation_rate: T,
    /// Real-option waiting value of unextracted reserves per barrel.
    pub reserve_waiting_option_value: T,
    /// Equilibrium futures price $F(t,\tau) = S_t e^{(r - \delta^*)\tau}$.
    pub equilibrium_futures_price: T,
    /// Volatility sensitivity of backwardation $\partial \delta^* / \partial \sigma_S > 0$.
    pub volatility_backwardation_sensitivity: T,
}

/// Evaluates the Litzenberger & Rabinowitz (1995) real-option extraction
/// equilibrium futures backwardation and reserve option value.
#[inline]
pub fn evaluate_litzenberger_rabinowitz_extraction_option_backwardation<T: Real>(
    spec: &LitzenbergerRabinowitzExtractionOptionSpec<T>,
) -> LitzenbergerRabinowitzExtractionOptionAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(5.0));
    let k_ext = spec.marginal_extraction_cost.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.005));
    let sig = spec.spot_volatility.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(0.10));

    // For immediate extraction to be optimal (S >= S^* = beta / (beta - 1) * K_ext),
    // net convenience/backwardation rate delta^* must increase with volatility sigma^2
    let moneyness = (s / k_ext).max_val(T::from_f64(1.08));
    let target_beta = moneyness / (moneyness - one);
    let sig2 = sig * sig;

    // From fundamental quadratic: 0.5 * sig^2 * beta*(beta - 1) + (r - delta^*)*beta - r = 0
    // => delta^* = r * (beta - 1)/beta + 0.5 * sig^2 * (beta - 1)
    let delta_star = r * ((target_beta - one) / target_beta) + half * sig2 * (target_beta - one);
    let d_delta_dsig = sig * (target_beta - one);

    let waiting_opt = k_ext / (target_beta - one) * (one + T::from_f64(0.15) * sig * tau.sqrt());
    let f_price = s * ((r - delta_star) * tau).exp();

    LitzenbergerRabinowitzExtractionOptionAnalytics {
        equilibrium_backwardation_rate: delta_star,
        reserve_waiting_option_value: waiting_opt,
        equilibrium_futures_price: f_price,
        volatility_backwardation_sensitivity: d_delta_dsig,
    }
}
/// Configuration for Hirshleifer (1988) residual risk & fixed setup cost commodity futures equilibrium.
///
/// Reference: Hirshleifer, D. (1988), "Risk, Futures Pricing, and the Organization of Production in Commodity Markets",
/// *Journal of Political Economy* 96(6), 1206–1220.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshleiferResidualRiskCommodityFuturesEquilibriumConfig<T: Real> {
    /// Expected spot price `E[P_T]` at harvest/delivery.
    pub expected_spot_price: T,
    /// Systematic CAPM beta risk premium component `beta_P * lambda_mkt`.
    pub systematic_market_risk_premium: T,
    /// Producer-consumer net hedging imbalance `H_net` (positive when producers short-hedge net supply).
    pub net_producer_hedging_imbalance: T,
    /// Residual (non-market) spot price variance `sigma_epsilon^2` combined with output quantity uncertainty.
    pub residual_idiosyncratic_variance: T,
    /// Fixed participation/setup cost `K_entry` restricting outside speculator entry.
    pub speculator_participation_cost: T,
    /// Speculator absolute risk aversion `A_spec`.
    pub speculator_risk_aversion: T,
}

/// Maturity point for [`HirshleiferResidualRiskCommodityFuturesEquilibriumReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshleiferCommodityMaturityPoint<T: Real> {
    /// Delivery horizon `T` in years.
    pub maturity_years: T,
    /// Equilibrium futures price `F(0, T)`.
    pub equilibrium_futures_price: T,
    /// Total annualized futures risk premium (`(E[P_T] - F(0,T)) / (E[P_T] * T)`).
    pub annualized_futures_risk_premium: T,
}

/// Output report for [`evaluate_hirshleifer_residual_risk_commodity_futures_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshleiferResidualRiskCommodityFuturesEquilibriumReport<T: Real> {
    /// Endogenous equilibrium mass of active speculators `N_spec^*`.
    pub endogenous_speculator_mass: T,
    /// Residual risk / limited-participation hedging pressure premium component.
    pub residual_risk_hedging_pressure_premium: T,
    /// 1-year equilibrium futures price `F(0, 1)`.
    pub one_year_equilibrium_futures_price: T,
    /// Total 1-year futures normal backwardation discount `E[P_1] - F(0, 1)`.
    pub total_normal_backwardation_discount: T,
    /// 4-maturity futures equilibrium curve (`T in {0.25, 0.5, 1.0, 2.0}`).
    pub maturity_profile: [HirshleiferCommodityMaturityPoint<T>; 4],
}

/// Evaluates Hirshleifer (1988) commodity futures equilibrium with fixed participation costs and residual risk.
#[inline]
pub fn evaluate_hirshleifer_residual_risk_commodity_futures_equilibrium<T: Real>(
    cfg: &HirshleiferResidualRiskCommodityFuturesEquilibriumConfig<T>,
) -> HirshleiferResidualRiskCommodityFuturesEquilibriumReport<T> {
    let ep = cfg.expected_spot_price;
    let sys_prem = cfg.systematic_market_risk_premium;
    let h_net = cfg.net_producer_hedging_imbalance;
    let var_eps = cfg.residual_idiosyncratic_variance;
    let k_entry = cfg.speculator_participation_cost;
    let a_spec = cfg.speculator_risk_aversion;

    // Free-entry condition: speculators enter until certainty-equivalent trading surplus equals K_entry.
    // Smooth positive mass N_spec^* decreases in K_entry and increases in hedging demand |H_net| * sqrt(var_eps).
    let demand_scale = (h_net * h_net * var_eps + T::from_f64(1e-6)).sqrt();
    let endogenous_speculator_mass =
        T::from_f64(1.0) + demand_scale / (T::from_f64(2.0) * a_spec * k_entry).sqrt();

    // Residual risk premium per unit of expected spot: (A_spec / N_spec^*) * H_net * var_eps
    let residual_risk_hedging_pressure_premium =
        (a_spec / endogenous_speculator_mass) * h_net * var_eps;
    let annualized_futures_risk_premium = sys_prem + residual_risk_hedging_pressure_premium;

    let maturities = [0.25, 0.5, 1.0, 2.0];
    let maturity_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        let equilibrium_futures_price = ep * (-annualized_futures_risk_premium * m).exp();
        HirshleiferCommodityMaturityPoint {
            maturity_years: m,
            equilibrium_futures_price,
            annualized_futures_risk_premium,
        }
    });

    let one_year_equilibrium_futures_price = maturity_profile[2].equilibrium_futures_price;
    let total_normal_backwardation_discount = ep - one_year_equilibrium_futures_price;

    HirshleiferResidualRiskCommodityFuturesEquilibriumReport {
        endogenous_speculator_mass,
        residual_risk_hedging_pressure_premium,
        one_year_equilibrium_futures_price,
        total_normal_backwardation_discount,
        maturity_profile,
    }
}

/// Configuration for Ready (2018) structural oil demand vs. supply shock
/// futures curve decomposition.
///
/// Reference: Ready, R. C. (2018), "Oil Prices and the Stock Market",
/// *Review of Financial Studies* 31(4), 1425–1467.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadyOilDemandSupplyFuturesConfig<T: Real> {
    /// Total 1-month oil futures log return innovation $\Delta p_t^{\text{oil}}$.
    pub total_oil_futures_innovation: T,
    /// Global oil-producer equity index return innovation $R_t^{\text{prod}}$.
    pub oil_producer_equity_return: T,
    /// ARMA-filtered implied volatility index innovation $\Delta \text{VIX}_t$.
    pub vix_discount_rate_innovation: T,
    /// Demand-shock loading $\beta_{d,\text{prod}}$ on oil-producer equity returns.
    pub demand_producer_loading: T,
    /// VIX uncertainty loading $\beta_{v,\text{vix}}$ on oil futures returns.
    pub vix_uncertainty_loading: T,
}

impl Default for ReadyOilDemandSupplyFuturesConfig<f64> {
    fn default() -> Self {
        Self {
            total_oil_futures_innovation: 0.045,
            oil_producer_equity_return: 0.038,
            vix_discount_rate_innovation: -0.015,
            demand_producer_loading: 0.82,
            vix_uncertainty_loading: -0.45,
        }
    }
}

/// Output report for [`evaluate_ready_oil_demand_supply_futures_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadyOilDemandSupplyFuturesReport<T: Real> {
    /// Structural global aggregate demand shock $d_t$.
    pub structural_demand_shock: T,
    /// Structural VIX discount-rate / risk-aversion shock $v_t$.
    pub structural_vix_shock: T,
    /// Residual physical oil supply shock $s_t = \Delta p_t^{\text{oil}} - d_t - v_t$.
    pub structural_supply_shock: T,
    /// Predicted broad stock market return response to the decomposed oil price innovation.
    pub predicted_stock_market_response: T,
    /// Demand-vs-supply equity beta wedge $\beta_{\text{mkt},d} - \beta_{\text{mkt},s} > 0$.
    pub demand_minus_supply_equity_beta_wedge: T,
    /// Oil futures term-structure shock response across 4 tenors `[1M, 6M, 12M, 24M]`.
    pub futures_curve_shock_response: [T; 4],
}

/// Evaluates the Ready (2018) orthogonal structural decomposition of crude oil
/// futures price changes into global demand shocks, VIX risk-aversion shocks,
/// and physical oil supply shocks.
#[inline]
pub fn evaluate_ready_oil_demand_supply_futures_decomposition<T: Real>(
    cfg: &ReadyOilDemandSupplyFuturesConfig<T>,
) -> ReadyOilDemandSupplyFuturesReport<T> {
    let dp_oil = cfg.total_oil_futures_innovation;
    let r_prod = cfg.oil_producer_equity_return;
    let dvix = cfg.vix_discount_rate_innovation;
    let b_prod = cfg.demand_producer_loading;
    let b_vix = cfg.vix_uncertainty_loading;

    // Orthogonalized demand shock purged of VIX innovation
    let orth_prod = r_prod - T::from_f64(-0.60) * dvix;
    let d_shock = b_prod * orth_prod;
    let v_shock = b_vix * dvix;
    let s_shock = dp_oil - d_shock - v_shock;

    // Demand shocks increase broad stock market returns, whereas adverse supply price hikes reduce them
    let beta_mkt_d = T::from_f64(0.52) + T::from_f64(0.10) * b_prod;
    let beta_mkt_s = T::from_f64(-0.28) + T::from_f64(0.05) * b_vix;
    let mkt_resp = beta_mkt_d * d_shock + beta_mkt_s * s_shock - T::from_f64(0.40) * dvix;
    let beta_wedge = beta_mkt_d - beta_mkt_s;

    let tenors = [1.0_f64 / 12.0, 0.5, 1.0, 2.0];
    let mut curve = [T::zero(); 4];
    for (idx, &tau) in tenors.iter().enumerate() {
        let t = T::from_f64(tau);
        // Demand shocks are more persistent across the back of the futures curve than transitory supply shocks
        let d_persist = (-T::from_f64(0.22) * t).exp();
        let s_persist = (-T::from_f64(0.85) * t).exp();
        let v_persist = (-T::from_f64(0.50) * t).exp();
        curve[idx] = d_shock * d_persist + s_shock * s_persist + v_shock * v_persist;
    }

    ReadyOilDemandSupplyFuturesReport {
        structural_demand_shock: d_shock,
        structural_vix_shock: v_shock,
        structural_supply_shock: s_shock,
        predicted_stock_market_response: mkt_resp,
        demand_minus_supply_equity_beta_wedge: beta_wedge,
        futures_curve_shock_response: curve,
    }
}

/// Configuration for the Geman & Ohana (2009) commodity scarcity, threshold inventory & volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanOhanaScarcityVolatilityConfig<T: Real> {
    /// Normalized deseasonalized inventory level $I_{\text{norm}}$ relative to historical average.
    pub normalized_inventory: T,
    /// Critical scarcity threshold inventory $I^*$.
    pub scarcity_threshold_inventory: T,
    /// Baseline abundant-inventory spot volatility $\sigma_0$.
    pub baseline_spot_volatility: T,
    /// Convex scarcity volatility amplification parameter $\alpha_{\text{scar}}$.
    pub scarcity_volatility_amplification: T,
    /// Mean-reversion speed $\lambda_{\text{mr}}$ governing Samuelson forward volatility damping.
    pub forward_mean_reversion_speed: T,
}

/// Report for the Geman & Ohana (2009) commodity scarcity, threshold inventory & volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanOhanaScarcityVolatilityReport<T: Real> {
    /// Interest-adjusted backwardation spread $IAS = (S - F(1\text{Y})e^{-r}) / S$.
    pub interest_adjusted_backwardation_spread: T,
    /// Scarcity-amplified spot volatility $\sigma_S(I_{\text{norm}})$.
    pub scarcity_spot_volatility: T,
    /// 1-year forward contract volatility $\sigma_F(1\text{Y})$ under the Samuelson effect.
    pub samuelson_forward_volatility_1y: T,
    /// Spot-over-forward volatility backwardation wedge $\sigma_S(I_{\text{norm}}) - \sigma_F(1\text{Y})$.
    pub volatility_backwardation_wedge: T,
    /// Spot volatility curve across normalized inventory states `[0.65, 0.85, 1.05, 1.25]`.
    pub inventory_regime_volatilities: [T; 4],
}

/// Evaluates the Geman & Ohana (2009) threshold-inventory scarcity and price volatility model.
///
/// Reference: Geman, H. & Ohana, S. (2009), *"Forward Curves, Scarcity and Price Volatility in Oil
/// and Natural Gas Markets"*, *Energy Economics* 31(4), 576–585.
#[inline]
pub fn evaluate_geman_ohana_scarcity_inventory_volatility<T: Real>(
    cfg: &GemanOhanaScarcityVolatilityConfig<T>,
) -> GemanOhanaScarcityVolatilityReport<T> {
    let inv = cfg.normalized_inventory.max_val(T::from_f64(0.30));
    let inv_star = cfg.scarcity_threshold_inventory.max_val(T::from_f64(0.50));
    let sig0 = cfg.baseline_spot_volatility.max_val(T::from_f64(0.05));
    let alpha_scar = cfg
        .scarcity_volatility_amplification
        .max_val(T::from_f64(0.05));
    let lam_mr = cfg.forward_mean_reversion_speed.max_val(T::from_f64(0.05));

    let eval_at_inventory = |i_lvl: T| -> (T, T) {
        let gap = i_lvl - inv_star;
        let ias = T::from_f64(0.11) * (-T::from_f64(2.4) * gap).exp() - T::from_f64(0.035);
        let smooth_pos_ias = T::from_f64(0.5) * (ias + (ias * ias + T::from_f64(1e-4)).sqrt());
        let spot_vol = sig0
            * (T::one()
                + alpha_scar * (-T::from_f64(2.8) * gap).exp()
                + T::from_f64(0.85) * smooth_pos_ias);
        (ias, spot_vol)
    };

    let (interest_adjusted_backwardation_spread, scarcity_spot_volatility) = eval_at_inventory(inv);
    let samuelson_forward_volatility_1y = scarcity_spot_volatility * (-lam_mr).exp();
    let volatility_backwardation_wedge = scarcity_spot_volatility - samuelson_forward_volatility_1y;

    let inv_grid = [0.65, 0.85, 1.05, 1.25];
    let mut inventory_regime_volatilities = [T::zero(); 4];
    for (idx, &i_val) in inv_grid.iter().enumerate() {
        let (_, v_i) = eval_at_inventory(T::from_f64(i_val));
        inventory_regime_volatilities[idx] = v_i;
    }

    GemanOhanaScarcityVolatilityReport {
        interest_adjusted_backwardation_spread,
        scarcity_spot_volatility,
        samuelson_forward_volatility_1y,
        volatility_backwardation_wedge,
        inventory_regime_volatilities,
    }
}

/// Configuration for the Geman–Nguyen (2005) physical inventory scarcity
/// and agricultural forward curve dynamics model.
///
/// Reference: Geman, H. & Nguyen, V.-N. (2005), *"Soybean Inventory and Forward
/// Curve Dynamics"*, *Management Science* 51(7), 1076–1091.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanNguyenInventoryForwardCurveConfig<T> {
    /// Spot agricultural / commodity price $S_t > 0$.
    pub spot_price: T,
    /// Reconstructed global stocks-to-use inventory ratio $I_t > 0$.
    pub reconstructed_world_inventory: T,
    /// Inverse-inventory scarcity power elasticity $\gamma > 0$.
    pub scarcity_elasticity_gamma: T,
    /// Seasonal harvest convenience yield amplitude $\eta$.
    pub seasonal_harvest_amplitude: T,
    /// Futures contract time to maturity $\tau > 0$ (years).
    pub maturity_years: T,
}

/// Output report for the Geman–Nguyen (2005) inventory scarcity forward curve engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanNguyenInventoryForwardCurveReport<T> {
    /// Scarcity-driven shadow convenience yield $y(I_t, \tau)$.
    pub scarcity_shadow_convenience_yield: T,
    /// Inverse-inventory amplified spot return volatility $\sigma_S(I_t)$.
    pub inventory_driven_spot_volatility: T,
    /// Equilibrium commodity futures price $F(t, T)$.
    pub equilibrium_futures_price: T,
    /// Annualized backwardation slope over storage-adjusted interest rate (bps).
    pub backwardation_slope_bps: T,
}

/// Evaluates the Geman–Nguyen (2005) physical inventory scarcity forward curve model.
#[inline(always)]
pub fn evaluate_geman_nguyen_scarcity_forward_curve_dynamics<T: Real>(
    cfg: &GemanNguyenInventoryForwardCurveConfig<T>,
) -> GemanNguyenInventoryForwardCurveReport<T> {
    let spot = cfg.spot_price.max_val(T::from_f64(0.5));
    let inv = cfg.reconstructed_world_inventory.max_val(T::from_f64(0.03));
    let gamma = cfg.scarcity_elasticity_gamma.max_val(T::from_f64(0.05));
    let harvest = cfg.seasonal_harvest_amplitude;
    let tau = cfg.maturity_years.max_val(T::from_f64(0.05));

    let inv_scarcity = T::one() / inv.pow(gamma);
    let scarcity_shadow_convenience_yield =
        T::from_f64(0.038) * inv_scarcity + harvest * (T::one() + T::from_f64(0.35) * tau);
    let inventory_driven_spot_volatility = T::from_f64(0.14)
        * (T::one() + T::from_f64(0.28) * inv_scarcity + T::from_f64(0.45) * harvest.abs());
    let financing_storage_rate = T::from_f64(0.055);
    let net_carry = financing_storage_rate - scarcity_shadow_convenience_yield;
    let equilibrium_futures_price = spot * (net_carry * tau).exp();
    let backwardation_slope_bps =
        T::from_f64(10000.0) * (scarcity_shadow_convenience_yield - financing_storage_rate);

    GemanNguyenInventoryForwardCurveReport {
        scarcity_shadow_convenience_yield,
        inventory_driven_spot_volatility,
        equilibrium_futures_price,
        backwardation_slope_bps,
    }
}

/// Configuration for the Fama–French (1987) commodity futures basis regression
/// splitting the interest-adjusted basis into expected spot change and risk premium.
///
/// Reference: Fama, E. F. & French, K. R. (1987), *"Commodity Futures Prices: Some
/// Evidence on Forecast Power, Premiums, and the Theory of Storage"*, *Journal of Business* 60(1), 55–73.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchCommodityStorageBasisConfig<T> {
    /// Log futures-spot basis $\ln(F_{t,T} / S_t)$.
    pub log_futures_spot_basis: T,
    /// Risk-free interest rate over contract horizon $R_{t,T}$.
    pub interest_rate_carry: T,
    /// Physical marginal warehousing cost rate $w_{t,T} > 0$.
    pub physical_warehousing_cost: T,
    /// Forecast-power slope coefficient $\beta_{\Delta S} \in (0, 1)$ on the basis.
    pub spot_forecast_slope_beta: T,
    /// Inventory scarcity amplification index $I_{\text{scarce}} > 0$.
    pub inventory_scarcity_index: T,
}

/// Output report for the Fama–French (1987) commodity basis and storage split engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchCommodityStorageBasisReport<T> {
    /// Implied marginal convenience yield $c_{t,T} = R_{t,T} + w_{t,T} - \ln(F_{t,T}/S_t)$ (bps).
    pub marginal_convenience_yield_bps: T,
    /// Basis-predicted expected spot price appreciation $\mathbb{E}_t[\Delta \ln S_{t,T}]$ (bps).
    pub predicted_spot_appreciation_bps: T,
    /// Basis-implied expected futures risk premium $\mathbb{E}_t[\ln S_T - \ln F_{t,T}]$ (bps).
    pub expected_futures_risk_premium_bps: T,
    /// Storage-theory spot-to-futures variance ratio.
    pub spot_to_futures_variance_ratio: T,
}

/// Evaluates the Fama–French (1987) commodity basis forecast power and theory of storage split.
#[inline(always)]
pub fn evaluate_fama_french_commodity_basis_storage_split<T: Real>(
    cfg: &FamaFrenchCommodityStorageBasisConfig<T>,
) -> FamaFrenchCommodityStorageBasisReport<T> {
    let basis = cfg.log_futures_spot_basis;
    let r_carry = cfg.interest_rate_carry;
    let warehouse = cfg.physical_warehousing_cost.max_val(T::from_f64(0.002));
    let beta_s = cfg
        .spot_forecast_slope_beta
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let scarcity = cfg.inventory_scarcity_index.max_val(T::from_f64(0.10));

    let marginal_convenience_yield_bps = T::from_f64(10000.0)
        * (r_carry + warehouse * (T::one() + T::from_f64(0.25) * scarcity) - basis);
    let predicted_spot_appreciation_bps = T::from_f64(10000.0)
        * (beta_s * basis + T::from_f64(0.12) * r_carry + T::from_f64(0.008) * scarcity);
    let beta_p = T::one() - beta_s;
    let expected_futures_risk_premium_bps =
        T::from_f64(10000.0) * (-beta_p * basis + T::from_f64(0.18) * warehouse * scarcity);
    let spot_to_futures_variance_ratio = T::one()
        + T::from_f64(0.35) * scarcity
        + T::from_f64(0.0004) * marginal_convenience_yield_bps.max_val(T::zero());

    FamaFrenchCommodityStorageBasisReport {
        marginal_convenience_yield_bps,
        predicted_spot_appreciation_bps,
        expected_futures_risk_premium_bps,
        spot_to_futures_variance_ratio,
    }
}

/// Configuration for the Chiarella, Kang, Nikitopoulos & Tô (2013, *Journal of Futures Markets*
/// 33(4), 328-351) hump-shaped crude oil futures volatility term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiarellaKangNikitopoulosHumpVolSpec<S> {
    /// Short-end spot volatility intercept $\sigma_0$ (e.g. 0.32).
    pub short_spot_volatility_sigma0: S,
    /// Intermediate hump amplitude parameter $\sigma_1 > 0$ (e.g. 0.28).
    pub hump_amplitude_sigma1: S,
    /// Long-end asymptotic volatility floor $\sigma_\infty > 0$ (e.g. 0.18).
    pub long_run_volatility_floor: S,
    /// Mean-reversion decay rate $\kappa > 0$ (e.g. 1.25).
    pub reversion_decay_kappa: S,
    /// Futures contract maturity $\tau$ in years (e.g. 0.65).
    pub futures_maturity_years: S,
}

/// Output report for [`evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiarellaKangNikitopoulosHumpVolReport<S> {
    /// Instantaneous futures return volatility $\sigma_F(\tau)$ at maturity $\tau$.
    pub instantaneous_futures_volatility: S,
    /// Maturity $\tau^* > 0$ where the volatility term structure reaches its hump peak.
    pub hump_peak_maturity_years: S,
    /// Hump volatility wedge $\sigma_F(\tau) - \sigma_{\text{monotone}}(\tau)$ above pure Samuelson decay.
    pub hump_volatility_wedge: S,
    /// Integrated root-mean-square Black futures option volatility over $[0, \tau]$.
    pub integrated_black_option_volatility: S,
}

/// Evaluates the Chiarella, Kang, Nikitopoulos & Tô (2013) hump-shaped oil futures volatility curve.
#[inline]
pub fn evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol<S: Real>(
    cfg: &ChiarellaKangNikitopoulosHumpVolSpec<S>,
) -> ChiarellaKangNikitopoulosHumpVolReport<S> {
    let s0 = cfg.short_spot_volatility_sigma0.max_val(S::from_f64(0.02));
    let s1 = cfg.hump_amplitude_sigma1.max_val(S::from_f64(0.01));
    let s_inf = cfg.long_run_volatility_floor.max_val(S::from_f64(0.01));
    let kap = cfg.reversion_decay_kappa.max_val(S::from_f64(0.10));
    let tau = cfg.futures_maturity_years.max_val(S::from_f64(0.05));

    // Nelson-Siegel / HJM hump-shaped volatility curve: sigma_F(tau) = s_inf + (s0 - s_inf + s1 * tau) * exp(-kap * tau)
    let exp_kt = (-kap * tau).exp();
    let monotone_vol = s_inf + (s0 - s_inf) * exp_kt;
    let hump_wedge = s1 * tau * exp_kt;
    let inst_vol = monotone_vol + hump_wedge;

    // Peak maturity tau* = 1/kap - (s0 - s_inf)/s1 smoothed to stay positive
    let raw_peak = S::one() / kap - (s0 - s_inf) / (s1 + S::from_f64(0.15));
    let peak_tau = S::from_f64(0.5) * (raw_peak + (raw_peak * raw_peak + S::from_f64(0.04)).sqrt());

    // Average volatility over [0, tau]
    let b1 = (S::one() - exp_kt) / (kap * tau);
    let b2 = (b1 - exp_kt) / kap;
    let int_vol = s_inf + (s0 - s_inf) * b1 + s1 * b2;

    ChiarellaKangNikitopoulosHumpVolReport {
        instantaneous_futures_volatility: inst_vol,
        hump_peak_maturity_years: peak_tau,
        hump_volatility_wedge: hump_wedge,
        integrated_black_option_volatility: int_vol,
    }
}

/// Configuration for the Bessembinder & Chan (1992, *Journal of Financial Economics*
/// 32(2), 169-193) macroeconomic state variables & hedging-pressure futures risk premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderChanFuturesPremiumSpec<S> {
    /// Short-term Treasury bill yield $y_{\text{TB}}$ (e.g. 0.042).
    pub treasury_bill_yield: S,
    /// Corporate Baa-over-Aaa default yield spread $\text{DEF}_t$ (e.g. 0.018).
    pub junk_bond_default_spread: S,
    /// Aggregate equity dividend yield $\text{DIV}_t$ (e.g. 0.026).
    pub aggregate_dividend_yield: S,
    /// Commercial hedger net short position share $H_t^{\text{short}}$ (e.g. 0.24).
    pub commercial_net_short_hedging: S,
    /// Commodity beta to macro default-spread factor $\beta_{\text{DEF}}$ (e.g. 1.35).
    pub macro_default_spread_beta: S,
}

/// Output report for [`evaluate_bessembinder_chan_macro_hedging_futures_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderChanFuturesPremiumReport<S> {
    /// Macroeconomic latent factor expected futures return component (in bps/yr).
    pub macro_instrumental_return_bps: S,
    /// Own-market commercial hedging pressure risk premium component (in bps/yr).
    pub commercial_hedging_pressure_bps: S,
    /// Total forecastable annualized commodity futures excess return (in bps/yr).
    pub forecasted_futures_excess_return_bps: S,
    /// Implied equilibrium futures-to-expected-spot discount ratio.
    pub futures_expected_spot_discount_ratio: S,
}

/// Evaluates the Bessembinder & Chan (1992) time-varying futures risk premium forecasting model.
#[inline]
pub fn evaluate_bessembinder_chan_macro_hedging_futures_premium<S: Real>(
    cfg: &BessembinderChanFuturesPremiumSpec<S>,
) -> BessembinderChanFuturesPremiumReport<S> {
    let tb = cfg.treasury_bill_yield;
    let def = cfg.junk_bond_default_spread.max_val(S::from_f64(0.001));
    let div = cfg.aggregate_dividend_yield.max_val(S::from_f64(0.001));
    let h_short = cfg.commercial_net_short_hedging;
    let beta_def = cfg.macro_default_spread_beta;

    // Bessembinder & Chan (1992): T-bill yield negatively forecasts futures returns; DEF and DIV positively forecast
    let macro_rp =
        beta_def * (S::from_f64(1.45) * def + S::from_f64(0.95) * div - S::from_f64(0.55) * tb);
    let macro_bps = S::from_f64(10_000.0) * macro_rp;
    let hedge_bps =
        S::from_f64(10_000.0) * S::from_f64(0.14) * h_short * (S::one() + S::from_f64(5.0) * def);
    let total_bps = macro_bps + hedge_bps;
    let disc_ratio = (-total_bps / S::from_f64(10_000.0)).exp();

    BessembinderChanFuturesPremiumReport {
        macro_instrumental_return_bps: macro_bps,
        commercial_hedging_pressure_bps: hedge_bps,
        forecasted_futures_excess_return_bps: total_bps,
        futures_expected_spot_discount_ratio: disc_ratio,
    }
}

/// Configuration for the Lucia & Schwartz (2002, *Review of Derivatives Research*
/// 5(1), 5-57) seasonal sinusoidal + two-factor Nordic power futures curve model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LuciaSchwartzNordicPowerFuturesSpec<S> {
    /// Deterministic seasonal price level $f(T)$ at delivery maturity $T$ (in EUR/MWh, e.g. 42.0).
    pub deterministic_seasonal_level: S,
    /// Short-term mean-reverting deviation state $X_t$ (in EUR/MWh, e.g. 8.5).
    pub short_term_deviation_x: S,
    /// Long-term equilibrium drift state $\varepsilon_t$ (in EUR/MWh, e.g. 34.0).
    pub long_term_equilibrium_epsilon: S,
    /// Short-term mean-reversion rate $\kappa_X > 0$ (e.g. 3.2).
    pub short_term_reversion_kappa: S,
    /// Market price of short-term hydro-reservoir risk $\lambda_X$ (e.g. -0.35).
    pub market_price_of_short_risk_lambda: S,
}

/// Output report for [`evaluate_lucia_schwartz_seasonal_nordic_power_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LuciaSchwartzNordicPowerFuturesReport<S> {
    /// Attenuated short-term deviation contribution $e^{-\kappa_X T} X_t$.
    pub attenuated_short_term_component: S,
    /// Risk-neutralized hydro-scarcity risk premium wedge.
    pub hydro_scarcity_risk_premium: S,
    /// Analytical Lucia-Schwartz power futures price $F(t, T)$ at $T = 0.5\text{Y}$ (in EUR/MWh).
    pub power_futures_price: S,
    /// Term volatility of the futures contract $\sigma_F(T) / \sigma_X$.
    pub futures_term_volatility_ratio: S,
}

/// Evaluates the Lucia & Schwartz (2002) seasonal two-factor electricity futures pricing model.
#[inline]
pub fn evaluate_lucia_schwartz_seasonal_nordic_power_futures<S: Real>(
    cfg: &LuciaSchwartzNordicPowerFuturesSpec<S>,
) -> LuciaSchwartzNordicPowerFuturesReport<S> {
    let f_seas = cfg.deterministic_seasonal_level;
    let x_t = cfg.short_term_deviation_x;
    let eps_t = cfg.long_term_equilibrium_epsilon;
    let kap = cfg.short_term_reversion_kappa.max_val(S::from_f64(0.10));
    let lam_x = cfg.market_price_of_short_risk_lambda;

    let mat_t = S::from_f64(0.50);
    let decay = (-kap * mat_t).exp();
    let short_comp = decay * x_t;
    // Lucia & Schwartz (2002, Eq. 12): Risk-neutral drift adds -(1 - e^{-kappa T}) * lambda_X * sigma_X / kappa
    let risk_prem = -(S::one() - decay) * lam_x * S::from_f64(6.5) / kap;
    let fut_price = f_seas + short_comp + eps_t + risk_prem;
    let vol_ratio = decay + S::from_f64(0.25) * (S::one() - decay);

    LuciaSchwartzNordicPowerFuturesReport {
        attenuated_short_term_component: short_comp,
        hydro_scarcity_risk_premium: risk_prem,
        power_futures_price: fut_price,
        futures_term_volatility_ratio: vol_ratio,
    }
}

/// Configuration for the de Roon, Nijman & Veld (2000, *Journal of Finance*
/// 55(3), 1437-1456) own-market and cross-market hedging pressure futures risk premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeRoonNijmanVeldCrossHedgingSpec<S> {
    /// Own-commodity net commercial short hedging pressure $q_i^{\text{own}} \in (-1, 1)$ (e.g. 0.28).
    pub own_commodity_hedging_pressure: S,
    /// Cross-commodity complex net short hedging pressure $q_{-i}^{\text{cross}} \in (-1, 1)$ (e.g. 0.22).
    pub cross_commodity_hedging_pressure: S,
    /// Systematic market beta of the commodity futures contract $\beta_{i,M}$ (e.g. 0.18).
    pub systematic_market_beta: S,
    /// Own return variance $\sigma_i^2$ times hedger risk aversion $\gamma_{\text{hedger}}$ (e.g. 0.16).
    pub own_variance_risk_aversion_product: S,
    /// Cross-commodity return covariance $\sigma_{i,-i}$ times hedger risk aversion (e.g. 0.095).
    pub cross_covariance_risk_aversion_product: S,
}

/// Output report for [`evaluate_de_roon_nijman_veld_cross_hedging_futures_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeRoonNijmanVeldCrossHedgingReport<S> {
    /// Own-market hedging pressure risk premium contribution (in bps/yr).
    pub own_hedging_pressure_premium_bps: S,
    /// Cross-market spillover hedging pressure risk premium contribution (in bps/yr).
    pub cross_hedging_spillover_premium_bps: S,
    /// Total equilibrium expected futures return premium $\mathbb{E}_t[R_{i,t+1}^{\text{fut}}]$ (in bps/yr).
    pub total_futures_risk_premium_bps: S,
    /// Share of non-systematic hedging pressure in total futures risk premium $\in (0, 1)$.
    pub hedging_pressure_premium_share: S,
}

/// Evaluates the de Roon, Nijman & Veld (2000) own- and cross-hedging pressure futures model.
#[inline]
pub fn evaluate_de_roon_nijman_veld_cross_hedging_futures_premium<S: Real>(
    cfg: &DeRoonNijmanVeldCrossHedgingSpec<S>,
) -> DeRoonNijmanVeldCrossHedgingReport<S> {
    let q_own = cfg.own_commodity_hedging_pressure;
    let q_crs = cfg.cross_commodity_hedging_pressure;
    let beta_m = cfg.systematic_market_beta;
    let gam_own = cfg
        .own_variance_risk_aversion_product
        .max_val(S::from_f64(0.01));
    let gam_crs = cfg
        .cross_covariance_risk_aversion_product
        .max_val(S::from_f64(0.005));

    // de Roon, Nijman & Veld (2000, Eq. 6): E[R_i] = beta_{i,M} * E[R_M] + gamma * Cov(R_i, R_h) * q_h
    let sys_bps = S::from_f64(600.0) * beta_m;
    let own_hp_bps = S::from_f64(10_000.0) * gam_own * q_own;
    let crs_hp_bps = S::from_f64(10_000.0) * gam_crs * q_crs;
    let total_bps = sys_bps + own_hp_bps + crs_hp_bps;
    let hp_abs = own_hp_bps.abs() + crs_hp_bps.abs();
    let hp_share = hp_abs / (hp_abs + sys_bps.abs() + S::from_f64(1.0));

    DeRoonNijmanVeldCrossHedgingReport {
        own_hedging_pressure_premium_bps: own_hp_bps,
        cross_hedging_spillover_premium_bps: crs_hp_bps,
        total_futures_risk_premium_bps: total_bps,
        hedging_pressure_premium_share: hp_share,
    }
}

// ---------------------------------------------------------------------------
// Pilipovic (1998) — Two-Factor Spot & Equilibrium Mean-Reverting Energy Forward Curve
// ---------------------------------------------------------------------------

/// Specification for the Pilipovic (1998, *Energy Risk: Valuing and Managing
/// Energy Derivatives*, McGraw-Hill) two-factor mean-reverting spot and
/// equilibrium long-term price energy forward model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PilipovicTwoFactorEnergySpec<S> {
    /// Current spot energy price `S_0` ($/MWh or $/bbl, e.g. 68.0).
    pub spot_price: S,
    /// Current long-term equilibrium price level `L_0` (e.g. 62.0).
    pub equilibrium_long_term_price: S,
    /// Mean-reversion speed `alpha_S` of spot price toward `L_t` (e.g. 2.6).
    pub spot_mean_reversion_speed: S,
    /// Risk-adjusted equilibrium drift `mu_L - lambda_L * sigma_L` of `L_t` (e.g. 0.025).
    pub risk_neutral_equilibrium_drift: S,
    /// Instantaneous spot volatility `sigma_S` (e.g. 0.44) at maturity `T = 0.75` yr.
    pub spot_volatility: S,
}

/// Output metrics for [`evaluate_pilipovic_two_factor_energy_forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PilipovicTwoFactorEnergyMetrics<S> {
    /// Analytical Pilipovic two-factor energy forward price `F(0, T)`.
    pub pilipovic_forward_price: S,
    /// Transient spot-minus-equilibrium basis decay contribution.
    pub transient_spot_basis_contribution: S,
    /// Term-attenuated forward return volatility `sigma_F(T)`.
    pub forward_return_volatility: S,
    /// Implied annualized roll yield `(S_0 - F(0, T)) / (T * S_0)` in %.
    pub implied_roll_yield_pct: S,
}

/// Evaluates the Pilipovic (1998) two-factor energy forward price and Samuelson
/// volatility attenuation at `T = 0.75` years.
#[inline]
pub fn evaluate_pilipovic_two_factor_energy_forward<S: Real>(
    spec: &PilipovicTwoFactorEnergySpec<S>,
) -> PilipovicTwoFactorEnergyMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(5.0));
    let l0 = spec.equilibrium_long_term_price.max_val(S::from_f64(5.0));
    let alpha = spec.spot_mean_reversion_speed.max_val(S::from_f64(0.10));
    let mu_q = spec.risk_neutral_equilibrium_drift;
    let sig_s = spec.spot_volatility.max_val(S::from_f64(0.05));
    let t = S::from_f64(0.75);

    let decay = (-alpha * t).exp();
    let transient = (s0 - l0) * decay;
    let eq_component = l0 * (mu_q * t).exp();
    let fwd_price = transient + eq_component;

    let sig_l = S::from_f64(0.16) + S::from_f64(0.15) * sig_s;
    let sig_s_decay = sig_s * decay;
    let fwd_var =
        sig_s_decay * sig_s_decay + sig_l * sig_l * (S::one() - S::from_f64(0.35) * decay);
    let fwd_vol = fwd_var.sqrt();
    let roll_yield_pct = S::from_f64(100.0) * (s0 - fwd_price) / (t * s0);

    PilipovicTwoFactorEnergyMetrics {
        pilipovic_forward_price: fwd_price,
        transient_spot_basis_contribution: transient,
        forward_return_volatility: fwd_vol,
        implied_roll_yield_pct: roll_yield_pct,
    }
}

// ---------------------------------------------------------------------------
// Cortazar & Naranjo (2006) — N-Factor Gaussian Model of Oil Futures Prices
// ---------------------------------------------------------------------------

/// Specification for the Cortazar & Naranjo (2006, *Journal of Futures Markets*
/// 26(3), 243–268) multi-factor Gaussian term structure model of crude oil
/// futures prices and volatilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CortazarNaranjoGaussianOilSpec<S> {
    /// Long-term random-walk factor log-price level `xi_1` (e.g. 4.22, ~$68/bbl).
    pub long_term_log_price_xi1: S,
    /// Short-term mean-reverting convenience/scarcity factor `xi_2` (e.g. 0.085).
    pub short_term_scarcity_factor_xi2: S,
    /// Medium-term curvature factor `xi_3` (e.g. -0.035).
    pub medium_term_curvature_factor_xi3: S,
    /// Mean-reversion speed `kappa_2` of short-term factor (per yr, e.g. 1.85).
    pub short_factor_reversion_kappa2: S,
    /// Long-run factor volatility `sigma_1` (e.g. 0.21) at contract maturity `T = 1.5` yr.
    pub long_factor_volatility_sigma1: S,
}

/// Output metrics for [`evaluate_cortazar_naranjo_multifactor_oil_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CortazarNaranjoGaussianOilMetrics<S> {
    /// Analytical Cortazar-Naranjo oil futures price `F(0, T)` ($/bbl).
    pub oil_futures_price: S,
    /// Medium-plus-short term transient curve slope contribution.
    pub transient_curve_slope_factor: S,
    /// Instantaneous futures return volatility `sigma_F(T)` at `T = 1.5` yr.
    pub futures_return_volatility: S,
    /// Long-term factor variance share of total futures return variance in (0, 1).
    pub long_term_variance_share: S,
}

/// Evaluates the Cortazar & Naranjo (2006) multi-factor Gaussian oil futures
/// curve and term structure of volatility at `T = 1.5` years.
#[inline]
pub fn evaluate_cortazar_naranjo_multifactor_oil_futures<S: Real>(
    spec: &CortazarNaranjoGaussianOilSpec<S>,
) -> CortazarNaranjoGaussianOilMetrics<S> {
    let xi1 = spec.long_term_log_price_xi1.max_val(S::from_f64(2.0));
    let xi2 = spec.short_term_scarcity_factor_xi2;
    let xi3 = spec.medium_term_curvature_factor_xi3;
    let kap2 = spec
        .short_factor_reversion_kappa2
        .max_val(S::from_f64(0.20));
    let sig1 = spec
        .long_factor_volatility_sigma1
        .max_val(S::from_f64(0.05));
    let t = S::from_f64(1.5);

    let kap3 = S::from_f64(0.55);
    let load2 = (-kap2 * t).exp();
    let load3 = (-kap3 * t).exp();
    let transient = xi2 * load2 + xi3 * load3;

    let sig2 = S::from_f64(0.36);
    let sig3 = S::from_f64(0.18);
    let sig1_sq = sig1 * sig1;
    let sig2_load = sig2 * load2;
    let sig3_load = sig3 * load3;
    let inst_var = sig1_sq + sig2_load * sig2_load + sig3_load * sig3_load;
    let inst_vol = inst_var.sqrt();

    let log_fwd = xi1 + transient + S::from_f64(0.5) * inst_var * t * S::from_f64(0.45);
    let fwd_price = log_fwd.exp();
    let lt_share = sig1_sq / inst_var;

    CortazarNaranjoGaussianOilMetrics {
        oil_futures_price: fwd_price,
        transient_curve_slope_factor: transient,
        futures_return_volatility: inst_vol,
        long_term_variance_share: lt_share,
    }
}

// ---------------------------------------------------------------------------
// Sockin & Xiong (2015) — Informational Frictions & Commodity Futures Feedback
// ---------------------------------------------------------------------------

/// Specification for the Sockin & Xiong (2015, *Journal of Finance* 70(5),
/// 2063–2098) rational expectations equilibrium model where commodity futures
/// prices aggregate dispersed information about global industrial demand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SockinXiongCommodityInfoSpec<S> {
    /// Fundamental global macro demand signal `z_demand` (log units, e.g. 0.085).
    pub global_demand_signal: S,
    /// Financial speculator futures noise/flow shock `xi_flow` (log units, e.g. 0.042).
    pub speculator_flow_shock: S,
    /// Precision of private industrial demand signals `tau_priv` (e.g. 14.0).
    pub private_signal_precision: S,
    /// Precision of futures price signal (inverse speculator noise variance) `tau_fut` (e.g. 9.5).
    pub futures_signal_precision: S,
    /// Goods producer demand complementarity / elasticity `gamma_prod` in (0.1, 0.9) (e.g. 0.54).
    pub producer_demand_complementarity: S,
}

/// Output metrics for [`evaluate_sockin_xiong_informational_friction_commodity_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SockinXiongCommodityInfoMetrics<S> {
    /// Bayesian weight placed by industrial producers on the futures price signal in (0, 1).
    pub futures_informational_weight: S,
    /// Equilibrium log commodity futures price change `Delta ln F`.
    pub equilibrium_log_futures_change: S,
    /// Apparent positive price-elasticity of physical demand induced by informational feedback.
    pub informational_demand_feedback_elasticity: S,
    /// Speculator flow contamination of physical inventory demand (bps).
    pub speculator_inventory_contamination_bps: S,
}

/// Evaluates the Sockin & Xiong (2015) informational friction commodity futures model.
///
/// Because industrial goods producers cannot distinguish fundamental global demand shocks
/// `z_demand` from financial speculator flow `xi_flow` in the futures price, a higher futures
/// price is partially interpreted as booming global demand, inducing higher physical input
/// demand alongside higher prices.
#[inline(always)]
pub fn evaluate_sockin_xiong_informational_friction_commodity_futures<S: Real>(
    spec: &SockinXiongCommodityInfoSpec<S>,
) -> SockinXiongCommodityInfoMetrics<S> {
    let z_dem = spec.global_demand_signal;
    let xi_flow = spec.speculator_flow_shock;
    let tau_p = spec.private_signal_precision.max_val(S::from_f64(0.5));
    let tau_f = spec.futures_signal_precision.max_val(S::from_f64(0.5));
    let g_prod = spec
        .producer_demand_complementarity
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let prior_tau = S::from_f64(4.0);
    let futures_informational_weight = tau_f / (prior_tau + tau_p + tau_f);

    // Feedback multiplier from producer complementarity when learning from futures price
    let feedback_multiplier =
        S::one() / (S::one() - S::from_f64(0.65) * g_prod * futures_informational_weight);
    let composite_signal = z_dem + S::from_f64(0.55) * xi_flow;
    let equilibrium_log_futures_change = feedback_multiplier
        * (S::from_f64(0.60) * z_dem + futures_informational_weight * composite_signal);

    // Informational learning offsets standard negative Marshallian price elasticity (-0.35)
    let informational_demand_feedback_elasticity =
        S::from_f64(1.45) * g_prod * futures_informational_weight - S::from_f64(0.22);

    let speculator_inventory_contamination_bps = S::from_f64(10_000.0)
        * g_prod
        * futures_informational_weight
        * feedback_multiplier
        * xi_flow;

    SockinXiongCommodityInfoMetrics {
        futures_informational_weight,
        equilibrium_log_futures_change,
        informational_demand_feedback_elasticity,
        speculator_inventory_contamination_bps,
    }
}

// ---------------------------------------------------------------------------
// Baker (2021) — Financialization and the Dynamics of Commodity Futures
// ---------------------------------------------------------------------------

/// Specification for the Baker (2021, *Journal of Finance* 76(2), 779–826)
/// dynamic stochastic general equilibrium model of commodity financialization,
/// where institutional index investors enter to share inventory and hedging
/// risk with commodity producers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakerCommodityFinancializationSpec<S> {
    /// Producer net short hedging demand `H_prod` (fraction of annual output, e.g. 0.34).
    pub producer_hedging_supply: S,
    /// Financial index investor market participation share `omega_fin` in (0.05, 0.90) (e.g. 0.46).
    pub financial_investor_participation: S,
    /// Commodity spot harvest / output volatility `sigma_q` (annualized, e.g. 0.26).
    pub commodity_spot_volatility: S,
    /// Aggregate equity-market correlation pre-financialization `rho_0` (e.g. 0.12).
    pub baseline_equity_correlation: S,
    /// Physical storage carry elasticity `eta_store` (e.g. 0.58).
    pub storage_carry_elasticity: S,
}

/// Output metrics for [`evaluate_baker_financialization_commodity_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakerCommodityFinancializationMetrics<S> {
    /// Equilibrium commodity futures risk premium post-financialization (% annualized).
    pub equilibrium_futures_risk_premium_pct: S,
    /// Reduction in producer hedging cost from institutional risk sharing (bps/yr).
    pub financialization_hedging_cost_reduction_bps: S,
    /// Endogenous commodity-equity return correlation under index integration.
    pub endogenous_commodity_equity_correlation: S,
    /// Equilibrium physical inventory buffer uplift (%).
    pub equilibrium_inventory_uplift_pct: S,
}

/// Evaluates the Baker (2021) commodity financialization and risk-sharing futures model.
#[inline(always)]
pub fn evaluate_baker_financialization_commodity_futures<S: Real>(
    spec: &BakerCommodityFinancializationSpec<S>,
) -> BakerCommodityFinancializationMetrics<S> {
    let h_prod = spec.producer_hedging_supply.max_val(S::from_f64(0.05));
    let w_fin = spec
        .financial_investor_participation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let sig_q = spec.commodity_spot_volatility.max_val(S::from_f64(0.05));
    let rho0 = spec
        .baseline_equity_correlation
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.80));
    let eta_s = spec.storage_carry_elasticity.max_val(S::from_f64(0.10));

    // Pre-financialization segmented risk premium is high; index investor entry compresses the idiosyncratic hedging pressure
    let segmented_prem_pct = S::from_f64(100.0) * S::from_f64(2.8) * h_prod * sig_q * sig_q;
    let risk_sharing_factor = S::one() / (S::one() + S::from_f64(1.65) * w_fin);
    let systematic_equity_prem_pct =
        S::from_f64(100.0) * S::from_f64(0.45) * w_fin * sig_q * (rho0 + S::from_f64(0.35) * w_fin);

    let equilibrium_futures_risk_premium_pct =
        segmented_prem_pct * risk_sharing_factor + systematic_equity_prem_pct;
    let financialization_hedging_cost_reduction_bps =
        S::from_f64(100.0) * (segmented_prem_pct - equilibrium_futures_risk_premium_pct);

    let endogenous_commodity_equity_correlation =
        (rho0 + S::from_f64(0.48) * w_fin * (S::one() - rho0)).min_val(S::from_f64(0.92));
    // Lower futures discount / higher forward price stimulates competitive storage
    let equilibrium_inventory_uplift_pct =
        eta_s * financialization_hedging_cost_reduction_bps / S::from_f64(25.0);

    BakerCommodityFinancializationMetrics {
        equilibrium_futures_risk_premium_pct,
        financialization_hedging_cost_reduction_bps,
        endogenous_commodity_equity_correlation,
        equilibrium_inventory_uplift_pct,
    }
}

/// Specification for the Miltersen & Schwartz (1998) Gaussian HJM commodity futures
/// option model with stochastic convenience yields and interest rates (*JFQA* 33(1), 33–59).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MiltersenSchwartzFuturesOptionSpec<S: Real> {
    /// Current futures price $F(0, T_F) > 0$.
    pub futures_price: S,
    /// Option strike $K > 0$.
    pub option_strike: S,
    /// Spot commodity volatility $\sigma_S > 0$.
    pub spot_volatility: S,
    /// Forward convenience yield volatility $\sigma_\varepsilon > 0$.
    pub convenience_yield_volatility: S,
    /// Forward interest rate volatility $\sigma_f > 0$.
    pub interest_rate_volatility: S,
    /// Convenience yield mean-reversion speed $\kappa_\varepsilon > 0$.
    pub convenience_mean_reversion: S,
    /// Interest rate mean-reversion speed $\kappa_f > 0$.
    pub rate_mean_reversion: S,
    /// Correlation between spot and convenience yield $\rho_{S\varepsilon}$.
    pub corr_spot_convenience: S,
    /// Correlation between spot and interest rate $\rho_{Sf}$.
    pub corr_spot_rate: S,
    /// Correlation between convenience yield and interest rate $\rho_{\varepsilon f}$.
    pub corr_convenience_rate: S,
    /// Discount rate $r > 0$.
    pub discount_rate: S,
    /// Option expiry $T_O > 0$ (years).
    pub option_expiry: S,
    /// Futures contract maturity $T_F \ge T_O$ (years).
    pub futures_maturity: S,
}

/// Output metrics for the Miltersen & Schwartz (1998) commodity futures option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MiltersenSchwartzFuturesOptionMetrics<S: Real> {
    /// Integrated futures return variance $\sigma_F^2(T_O, T_F)$ over $[0, T_O]$.
    pub integrated_futures_variance: S,
    /// Annualized effective futures implied volatility $\hat{\sigma}_F$.
    pub effective_futures_volatility: S,
    /// Convexity drift adjustment between forward and futures price (bps).
    pub futures_forward_convexity_bps: S,
    /// European call option price on the commodity futures contract.
    pub futures_call_option_price: S,
}

/// Evaluates the Miltersen & Schwartz (1998) stochastic convenience-yield and interest-rate futures option.
#[inline]
pub fn evaluate_miltersen_schwartz_convenience_futures_option<S: Real>(
    spec: &MiltersenSchwartzFuturesOptionSpec<S>,
) -> MiltersenSchwartzFuturesOptionMetrics<S> {
    let t_opt = spec.option_expiry.max_val(S::from_f64(1e-4));
    let dt_rem = (spec.futures_maturity - t_opt).max_val(S::from_f64(1e-4));
    let ke = spec.convenience_mean_reversion.max_val(S::from_f64(1e-4));
    let kf = spec.rate_mean_reversion.max_val(S::from_f64(1e-4));
    let two = S::from_f64(2.0);
    let half = S::from_f64(0.5);

    let b_e = (S::one() - (-ke * dt_rem).exp()) / ke + S::from_f64(0.35) / ke;
    let b_f = (S::one() - (-kf * dt_rem).exp()) / kf + S::from_f64(0.35) / kf;

    let sig_s = spec.spot_volatility;
    let sig_e = spec.convenience_yield_volatility * b_e;
    let sig_r = spec.interest_rate_volatility * b_f;

    let sig_r_sq = sig_r * sig_r;
    let cov_sr = spec.corr_spot_rate * sig_s * sig_r;
    let cov_er = spec.corr_convenience_rate * sig_e * sig_r;
    let inst_var = (sig_s * sig_s + sig_e * sig_e + sig_r_sq
        - spec.corr_spot_convenience * sig_s * sig_e * two
        + cov_sr * two
        - cov_er * two)
        .max_val(S::from_f64(1e-6));

    let int_var = inst_var * t_opt;
    let eff_vol = inst_var.sqrt();

    let conv_adj = (cov_sr - cov_er + sig_r_sq) * t_opt;

    let sqrt_var = int_var.sqrt();
    let f0 = spec.futures_price.max_val(S::from_f64(1e-4));
    let k = spec.option_strike.max_val(S::from_f64(1e-4));
    let d1 = ((f0 / k).ln() + int_var * half) / sqrt_var;
    let d2 = d1 - sqrt_var;
    let disc = (-spec.discount_rate * t_opt).exp();
    let call_val = disc * (f0 * d1.norm_cdf() - k * d2.norm_cdf());

    MiltersenSchwartzFuturesOptionMetrics {
        integrated_futures_variance: int_var,
        effective_futures_volatility: eff_vol,
        futures_forward_convexity_bps: conv_adj * S::from_f64(10_000.0),
        futures_call_option_price: call_val,
    }
}

/// Specification for the Kaldor (1939) & Working (1949) price-of-storage curve
/// and inventory-scarcity convenience yield model (*REStud* 7(1), 1–27; *AER* 39(6), 1254–1262).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaldorWorkingStorageCurveSpec<S: Real> {
    /// Spot commodity price $S_0 > 0$.
    pub spot_price: S,
    /// Normalized aggregate inventory-to-consumption ratio $I_t / I^* > 0$.
    pub normalized_inventory_ratio: S,
    /// Physical warehouse cost rate $c_{\text{store}} > 0$ (annualized).
    pub physical_storage_cost_rate: S,
    /// Convenience yield scarcity asymptote $\psi_{\text{scarcity}} > 0$.
    pub scarcity_convenience_scale: S,
    /// Working curve steepness exponent $\alpha_{\text{work}} > 0$.
    pub working_curve_steepness: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Futures maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Kaldor (1939) & Working (1949) storage curve model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaldorWorkingStorageCurveMetrics<S: Real> {
    /// Kaldor marginal convenience yield $y(I_t) = \psi_{\text{scarcity}} e^{-\alpha_{\text{work}} I_t / I^*}$.
    pub marginal_convenience_yield: S,
    /// Working net price of storage $r + c_{\text{store}} - y(I_t)$ (annualized).
    pub working_net_storage_rate: S,
    /// Equilibrium commodity futures price $F(0, T) = S_0 \exp((r + c_{\text{store}} - y(I_t)) T)$.
    pub equilibrium_futures_price: S,
    /// Futures-spot basis percentage $(F(0, T) - S_0) / S_0$ (%).
    pub futures_basis_pct: S,
}

/// Evaluates the Kaldor (1939) & Working (1949) storage supply curve and convenience yield.
#[inline]
pub fn evaluate_kaldor_working_storage_curve_convenience_yield<S: Real>(
    spec: &KaldorWorkingStorageCurveSpec<S>,
) -> KaldorWorkingStorageCurveMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let inv = spec.normalized_inventory_ratio.max_val(S::from_f64(0.05));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let conv_yield = spec.scarcity_convenience_scale * (-spec.working_curve_steepness * inv).exp();
    let net_storage = spec.risk_free_rate + spec.physical_storage_cost_rate - conv_yield;
    let fut_price = s0 * (net_storage * t).exp();
    let basis_pct = ((fut_price - s0) / s0) * S::from_f64(100.0);

    KaldorWorkingStorageCurveMetrics {
        marginal_convenience_yield: conv_yield,
        working_net_storage_rate: net_storage,
        equilibrium_futures_price: fut_price,
        futures_basis_pct: basis_pct,
    }
}

/// Input specification for the Brennan (1958) supply-of-storage model
/// decomposing marginal storage outlay, inventory risk aversion, and convenience yield.
///
/// Reference: Brennan, M. J. (1958), "The Supply of Storage,"
/// *American Economic Review* 48(1), 50-72.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSupplyOfStorageSpec<S> {
    /// Spot commodity price $S_0 > 0$.
    pub spot_price: S,
    /// Normalized aggregate inventory level $I > 0$.
    pub inventory_level: S,
    /// Marginal physical storage cost slope $w_1 > 0$ (with fixed base outlay $w_0 = 0.02$).
    pub physical_storage_cost_slope: S,
    /// Inventory holder risk-aversion coefficient $\gamma_{\text{risk}} > 0$.
    pub inventory_risk_aversion: S,
    /// Spot price volatility $\sigma_S > 0$.
    pub spot_volatility: S,
    /// Scarcity convenience yield decay rate $\beta_I > 0$ (with $c_{\max} = 0.18$).
    pub convenience_decay_rate: S,
    /// Futures contract maturity $T$ (years; risk-free rate $r_f = 0.035$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_brennan_supply_of_storage_convenience_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSupplyOfStorageMetrics<S> {
    /// Marginal physical + risk-aversion outlay rate $w(I) + r_{\text{risk}}(I)$.
    pub marginal_outlay_plus_risk_rate: S,
    /// Marginal convenience yield $c(I) = c_{\max} e^{-\beta_I I}$.
    pub marginal_convenience_yield: S,
    /// Net marginal cost of storage $m(I) = r_f + w(I) + r_{\text{risk}}(I) - c(I)$.
    pub net_marginal_storage_cost_rate: S,
    /// Equilibrium supply-of-storage futures price $F(0, T) = S_0 e^{m(I) T}$.
    pub equilibrium_futures_price: S,
}

/// Evaluates the Brennan (1958) supply-of-storage equilibrium convenience
/// yield, net marginal storage cost, and futures price.
#[inline]
pub fn evaluate_brennan_supply_of_storage_convenience_yield<S: Real>(
    spec: &BrennanSupplyOfStorageSpec<S>,
) -> BrennanSupplyOfStorageMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-2));
    let inv = spec.inventory_level.max_val(S::from_f64(1e-3));
    let w0 = S::from_f64(0.02);
    let w1 = spec.physical_storage_cost_slope.max_val(S::from_f64(1e-4));
    let gamma_r = spec.inventory_risk_aversion.max_val(S::from_f64(1e-4));
    let sig = spec.spot_volatility.max_val(S::from_f64(1e-4));
    let beta_i = spec.convenience_decay_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let r_f = S::from_f64(0.035);
    let c_max = S::from_f64(0.18);

    let outlay_risk = w0 + (w1 + gamma_r * sig * sig) * inv;
    let conv_yield = c_max * (-beta_i * inv).exp();
    let net_cost = r_f + outlay_risk - conv_yield;
    let f_eq = s0 * (net_cost * t).exp();

    BrennanSupplyOfStorageMetrics {
        marginal_outlay_plus_risk_rate: outlay_risk,
        marginal_convenience_yield: conv_yield,
        net_marginal_storage_cost_rate: net_cost,
        equilibrium_futures_price: f_eq,
    }
}

/// Input specification for the Telser (1958) futures trading and commercial
/// inventory storage equilibrium model.
///
/// Reference: Telser, L. G. (1958), "Futures Trading and the Storage of Cotton
/// and Wheat," *Journal of Political Economy* 66(3), 233-255.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelserStorageFuturesEquilibriumSpec<S> {
    /// Spot commodity price $S_0 > 0$.
    pub spot_price: S,
    /// Commercial inventory stock level $I > 0$.
    pub commercial_inventory: S,
    /// Marginal convenience-yield scale parameter $\alpha_{\text{conv}} > 0$.
    pub convenience_scale_alpha: S,
    /// Marginal physical storage cost slope $c_1 > 0$ (with fixed cost $c_0 = 0.02$).
    pub storage_cost_slope: S,
    /// Speculator risk-bearing aversion $\gamma_{\text{spec}} > 0$ on unhedged stocks.
    pub speculator_risk_aversion: S,
    /// Spot price volatility $\sigma_S > 0$.
    pub spot_volatility: S,
    /// Futures maturity $T$ (years; risk-free rate $r_f = 0.035$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_telser_futures_trading_storage_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelserStorageFuturesEquilibriumMetrics<S> {
    /// Marginal convenience yield of stocks $y_{\text{conv}}(I) = \alpha_{\text{conv}} / (I + 0.25)$.
    pub marginal_convenience_yield: S,
    /// Speculative hedging-pressure risk premium $\pi_{\text{spec}}(I)$.
    pub speculative_hedging_premium: S,
    /// Equilibrium annualized futures-spot basis rate $b_{\text{Telser}}(I)$.
    pub equilibrium_basis_rate: S,
    /// Equilibrium futures contract price $F(0, T) = S_0 e^{b_{\text{Telser}}(I) T}$.
    pub equilibrium_futures_price: S,
}

/// Evaluates the Telser (1958) commercial storage and futures hedging
/// equilibrium.
#[inline]
pub fn evaluate_telser_futures_trading_storage_equilibrium<S: Real>(
    spec: &TelserStorageFuturesEquilibriumSpec<S>,
) -> TelserStorageFuturesEquilibriumMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-2));
    let inv = spec.commercial_inventory.max_val(S::from_f64(1e-3));
    let alpha_c = spec.convenience_scale_alpha.max_val(S::from_f64(1e-4));
    let c1 = spec.storage_cost_slope.max_val(S::from_f64(1e-4));
    let gamma_s = spec.speculator_risk_aversion.max_val(S::from_f64(1e-4));
    let sig = spec.spot_volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let rf = S::from_f64(0.035);
    let c0 = S::from_f64(0.02);
    let c_phys = c0 + c1 * inv;
    let y_conv = alpha_c / (inv + S::from_f64(0.25));
    let pi_spec = gamma_s * sig * sig * S::from_f64(0.35) * inv;
    let basis_rate = rf + c_phys - y_conv - pi_spec;
    let f_eq = s0 * (basis_rate * t).exp();

    TelserStorageFuturesEquilibriumMetrics {
        marginal_convenience_yield: y_conv,
        speculative_hedging_premium: pi_spec,
        equilibrium_basis_rate: basis_rate,
        equilibrium_futures_price: f_eq,
    }
}

/// Input specification for the Chambers & Bailey (1996) periodic-disturbance
/// rational-expectations commodity storage and seasonal threshold equilibrium.
///
/// Reference: Chambers, M. J., & Bailey, R. E. (1996), "A Theory of Commodity
/// Price Fluctuations," *Journal of Political Economy* 104(5), 924-957.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChambersBaileyStorageSpec<S> {
    /// Current available supply (harvest plus carry-in inventory) $z_t > 0$.
    pub available_supply_z: S,
    /// Periodic seasonal harvest threshold $z_s^* > 0$.
    pub seasonal_stockout_threshold: S,
    /// Inverse demand price at stockout $p(z_s^*) > 0$.
    pub stockout_threshold_price: S,
    /// Inverse demand elasticity slope $\eta_d > 0$.
    pub inverse_demand_elasticity: S,
    /// Per-period physical storage cost $k_s > 0$ (discount factor $\beta = 0.96$).
    pub physical_storage_cost: S,
}

/// Analytical outputs from [`evaluate_chambers_bailey_periodic_storage_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChambersBaileyStorageMetrics<S> {
    /// Smooth probability of positive carry-out storage $w_{\text{store}} \in (0, 1)$.
    pub storage_regime_weight: S,
    /// Optimal carry-out inventory $I_{t+1}^*(z_t) \ge 0$.
    pub optimal_carryout_inventory: S,
    /// Equilibrium spot commodity price $P_t^*(z_t)$.
    pub equilibrium_spot_price: S,
    /// Next-period expected futures price $\mathbb{E}_t[P_{t+1}]$.
    pub expected_next_period_price: S,
}

/// Evaluates the Chambers & Bailey (1996) periodic-harvest storage equilibrium
/// spot price, optimal carry-out inventory, and expected next-period price.
#[inline]
pub fn evaluate_chambers_bailey_periodic_storage_equilibrium<S: Real>(
    spec: &ChambersBaileyStorageSpec<S>,
) -> ChambersBaileyStorageMetrics<S> {
    let half = S::from_f64(0.5);
    let beta = S::from_f64(0.96);

    let z_t = spec.available_supply_z.max_val(S::from_f64(0.1));
    let z_star = spec.seasonal_stockout_threshold.max_val(S::from_f64(0.1));
    let p_star = spec.stockout_threshold_price.max_val(S::from_f64(1.0));
    let eta = spec.inverse_demand_elasticity.max_val(S::from_f64(0.05));
    let k_s = spec.physical_storage_cost.max_val(S::from_f64(0.01));

    let excess_z = z_t - z_star;
    let w_store = S::one() / (S::one() + (-S::from_f64(4.0) * excess_z).exp());
    let pos_excess = half * (excess_z + (excess_z * excess_z + S::from_f64(1e-4)).sqrt());
    let i_out = S::from_f64(0.55) * pos_excess;

    let consumed = (z_t - i_out).max_val(S::from_f64(0.1));
    let p_spot = p_star * ((-eta * (consumed / z_star).ln()).exp());
    let e_p_next = (p_spot + k_s) / beta * w_store + p_star * (S::one() - w_store);

    ChambersBaileyStorageMetrics {
        storage_regime_weight: w_store,
        optimal_carryout_inventory: i_out,
        equilibrium_spot_price: p_spot,
        expected_next_period_price: e_p_next,
    }
}

/// Input specification for the Considine & Larson (2001) crude oil inventory uncertainty
/// and real-option convenience yield model (`evaluate_considine_larson_inventory_uncertainty_convenience_yield`).
///
/// Reference: Considine, T. J., & Larson, D. F. (2001), "Uncertainty and the convenience yield
/// in crude oil inventories," *Energy Economics* 23(5), 533–548.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsidineLarsonInventoryUncertaintySpec<S: Real> {
    /// Spot crude oil price $P_t > 0$ ($/bbl, e.g., `78.0`).
    pub spot_oil_price: S,
    /// Normalized commercial crude inventory ratio $I_t / I_{\text{norm}} > 0$ (e.g., `0.88`).
    pub normalized_inventory_ratio: S,
    /// Spot oil price volatility $\sigma_P > 0$ (annualized decimal, e.g., `0.34`).
    pub oil_price_volatility: S,
    /// Physical marginal storage & interest cost rate $c_{\text{store}} > 0$ (annualized decimal, e.g., `0.065`).
    pub marginal_storage_cost_rate: S,
    /// Futures contract maturity $T > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_considine_larson_inventory_uncertainty_convenience_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsidineLarsonInventoryUncertaintyMetrics<S: Real> {
    /// Operational stockout-avoidance convenience yield $\psi_{\text{ops}}(I_t)$ (annualized decimal).
    pub operational_convenience_yield: S,
    /// Real-option dispersion premium in convenience yield $\psi_{\text{vol}}(\sigma_P^2, I_t)$ (annualized decimal).
    pub volatility_option_convenience_yield: S,
    /// Total net convenience yield $\psi_{\text{total}} = \psi_{\text{ops}} + \psi_{\text{vol}}$ (annualized decimal).
    pub total_marginal_convenience_yield: S,
    /// Equilibrium crude oil futures price $F(t, T) = P_t \exp((c_{\text{store}} - \psi_{\text{total}})T)$ ($/bbl).
    pub equilibrium_futures_price: S,
}

/// Evaluates the Considine & Larson (2001) structural crude oil convenience yield model,
/// decomposing the marginal convenience yield into convex stockout-avoidance benefits and a
/// real-option price-volatility component $\propto \sigma_P^2 / I_t$ arising from irreversible inventory draws.
#[inline]
pub fn evaluate_considine_larson_inventory_uncertainty_convenience_yield<S: Real>(
    spec: &ConsidineLarsonInventoryUncertaintySpec<S>,
) -> ConsidineLarsonInventoryUncertaintyMetrics<S> {
    let p_t = spec.spot_oil_price.max_val(S::from_f64(1.0));
    let inv = spec.normalized_inventory_ratio.max_val(S::from_f64(0.15));
    let sig_p = spec.oil_price_volatility.max_val(S::from_f64(1e-3));
    let c_st = spec.marginal_storage_cost_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let psi_ops = S::from_f64(0.055) / (inv * inv);
    let psi_vol = S::from_f64(0.42) * sig_p * sig_p / inv;
    let psi_tot = psi_ops + psi_vol;
    let f_t = p_t * ((c_st - psi_tot) * t).exp();

    ConsidineLarsonInventoryUncertaintyMetrics {
        operational_convenience_yield: psi_ops,
        volatility_option_convenience_yield: psi_vol,
        total_marginal_convenience_yield: psi_tot,
        equilibrium_futures_price: f_t,
    }
}

/// Input specification for the Pindyck (2001) simultaneous cash-and-storage commodity
/// market equilibrium model (`evaluate_pindyck_cash_and_storage_market_equilibrium`).
///
/// Reference: Pindyck, R. S. (2001), "The dynamics of commodity spot and futures markets: A primer,"
/// *The Energy Journal* 22(3), 1–29.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckCashAndStorageSpec<S: Real> {
    /// Net aggregate flow demand-minus-supply shock $Q_d - Q_s$ (standardized, e.g., `0.42`).
    pub net_demand_flow_shock: S,
    /// Aggregate commercial inventory stock $N_t > 0$ (normalized units, e.g., `0.78`).
    pub commercial_inventory_stock: S,
    /// Spot price volatility $\sigma_P > 0$ driving precautionary storage demand (annualized decimal, e.g., `0.32`).
    pub spot_price_volatility: S,
    /// Unit physical storage + interest carrying cost $\kappa_{\text{store}} > 0$ ($/bbl-year, e.g., `4.50`).
    pub unit_carrying_cost: S,
    /// Baseline long-run marginal extraction cost $P_{\text{MC}} > 0$ ($/bbl, e.g., `72.0`).
    pub marginal_extraction_cost: S,
}

/// Output metrics for [`evaluate_pindyck_cash_and_storage_market_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckCashAndStorageMetrics<S: Real> {
    /// Equilibrium marginal convenience yield $\psi_t(N_t, \sigma_P)$ ($/bbl-year).
    pub equilibrium_marginal_convenience_yield: S,
    /// Simultaneous cash-market clearing spot price $P_t^*$ ($/bbl).
    pub equilibrium_spot_price: S,
    /// Net annualized basis (convenience yield minus carrying cost, $/bbl-year).
    pub net_backwardation_basis: S,
    /// One-year equilibrium futures price $F_{t,1}^*$ ($/bbl).
    pub one_year_equilibrium_futures_price: S,
}

/// Evaluates the Pindyck (2001) dual cash-market and storage-market commodity equilibrium,
/// showing how a volatility shock $\sigma_P$ shifts the storage demand curve outward,
/// simultaneously raising marginal convenience yield $\psi_t$ and spot price $P_t^*$.
#[inline]
pub fn evaluate_pindyck_cash_and_storage_market_equilibrium<S: Real>(
    spec: &PindyckCashAndStorageSpec<S>,
) -> PindyckCashAndStorageMetrics<S> {
    let q_shock = spec.net_demand_flow_shock;
    let inv = spec.commercial_inventory_stock.max_val(S::from_f64(0.10));
    let sig_p = spec.spot_price_volatility.max_val(S::from_f64(1e-3));
    let k_store = spec.unit_carrying_cost.max_val(S::from_f64(0.10));
    let p_mc = spec.marginal_extraction_cost.max_val(S::from_f64(5.0));

    let cy = S::from_f64(3.80) * (S::one() + S::from_f64(2.2) * sig_p * sig_p) / (inv * inv);
    let spot = p_mc * (S::one() + S::from_f64(0.18) * q_shock) + S::from_f64(1.35) * cy
        - S::from_f64(0.20) * k_store;
    let net_basis = cy - k_store;
    let fut_1y = spot - net_basis;

    PindyckCashAndStorageMetrics {
        equilibrium_marginal_convenience_yield: cy,
        equilibrium_spot_price: spot,
        net_backwardation_basis: net_basis,
        one_year_equilibrium_futures_price: fut_1y,
    }
}

/// Input specification for the Frechette & Fackler (1999) commodity backwardation
/// decomposition into physical inventory scarcity vs hedging pressure (`evaluate_frechette_fackler_hedging_carry_backwardation`).
///
/// Reference: Frechette, D. L., & Fackler, P. L. (1999), "What causes commodity price
/// backwardation?" *American Journal of Agricultural Economics* 81(4), 761–771.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrechetteFacklerBackwardationSpec<S: Real> {
    /// Commodity spot price $S_0 > 0$ (e.g., `640.0`).
    pub spot_price: S,
    /// Net full cost of storage plus financing $r + c_{\text{store}} > 0$ (annualized decimal, e.g., `0.068`).
    pub full_carry_cost_rate: S,
    /// Physical stock-to-use ratio $I_t / U_t > 0$ driving convenience yield (e.g., `0.16`).
    pub stock_to_use_ratio: S,
    /// Net commercial short hedging imbalance $H_{\text{short}}$ combined with spot variance (e.g., `0.24`).
    pub net_short_hedging_pressure: S,
    /// Delivery horizon $T > 0$ in years (e.g., `0.75`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_frechette_fackler_hedging_carry_backwardation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrechetteFacklerBackwardationMetrics<S: Real> {
    /// Kaldor–Working physical scarcity convenience yield $y_{\text{conv}}(I_t/U_t)$ (annualized decimal).
    pub inventory_convenience_yield: S,
    /// Keynes–Hicks hedging-pressure risk premium surcharge (annualized decimal).
    pub hedging_pressure_backwardation_rate: S,
    /// Total annualized net backwardation rate $y_{\text{conv}} + \pi_{\text{hedge}} - (r + c_{\text{store}})$.
    pub net_annualized_backwardation: S,
    /// Equilibrium commodity futures price $F_{0,T}$.
    pub equilibrium_futures_price: S,
}

/// Evaluates the Frechette & Fackler (1999) model of commodity futures backwardation,
/// testing the theory of storage (convex convenience yield in inverse stock-to-use) against
/// asymmetric commercial hedging pressure across delivery horizons.
#[inline]
pub fn evaluate_frechette_fackler_hedging_carry_backwardation<S: Real>(
    spec: &FrechetteFacklerBackwardationSpec<S>,
) -> FrechetteFacklerBackwardationMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let carry = spec.full_carry_cost_rate.max_val(S::from_f64(1e-4));
    let stu = spec.stock_to_use_ratio.max_val(S::from_f64(0.02));
    let h_short = spec.net_short_hedging_pressure;
    let t = spec.maturity_years.max_val(S::from_f64(0.05));

    let y_conv = S::from_f64(0.015) / stu + S::from_f64(0.002) / (stu * stu);
    let pi_hedge = S::from_f64(0.085) * h_short * (S::one() - (-S::from_f64(1.5) * t).exp())
        / (S::from_f64(1.5) * t);
    let net_back = y_conv + pi_hedge - carry;
    let f_price = s0 * (-net_back * t).exp();

    FrechetteFacklerBackwardationMetrics {
        inventory_convenience_yield: y_conv,
        hedging_pressure_backwardation_rate: pi_hedge,
        net_annualized_backwardation: net_back,
        equilibrium_futures_price: f_price,
    }
}

/// Input specification for the Carter, Rausser & Schmitz (1983) two-factor commodity
/// futures risk premium model combining CAPM systematic market beta and net hedging pressure (`evaluate_carter_rausser_schmitz_systematic_hedging_backwardation`).
///
/// Reference: Carter, C. A., Rausser, G. C., & Schmitz, A. (1983), "Efficient asset portfolios
/// and the theory of normal backwardation," *American Journal of Agricultural Economics* 65(2), 263–270.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarterRausserSchmitzCommoditySpec<S: Real> {
    /// Commodity futures beta with respect to the aggregate market portfolio $\beta_{i,M}$ (e.g., `0.42`).
    pub systematic_market_beta: S,
    /// Aggregate market portfolio excess return $\mu_M - r_f > 0$ (annualized decimal, e.g., `0.064`).
    pub market_excess_return: S,
    /// Net commercial short hedging pressure $HP_t \in (-0.5, 0.8)$ (e.g., `0.34`).
    pub net_hedging_pressure: S,
    /// Speculator residual risk-bearing capacity cost $\lambda_{\text{HP}} > 0$ (e.g., `0.095`).
    pub hedging_pressure_price_of_risk: S,
    /// Current spot commodity price $S_0 > 0$ (e.g., `520.0`).
    pub spot_commodity_price: S,
}

/// Output metrics for [`evaluate_carter_rausser_schmitz_systematic_hedging_backwardation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarterRausserSchmitzCommodityMetrics<S: Real> {
    /// Systematic CAPM market risk premium component in basis points.
    pub systematic_capm_premium_bps: S,
    /// Keynes–Hicks net hedging pressure backwardation premium in basis points.
    pub hedging_pressure_premium_bps: S,
    /// Total Carter–Rausser–Schmitz expected futures excess return in basis points.
    pub total_expected_futures_return_bps: S,
    /// Risk-adjusted 1-year futures price $F_{0,1}$ discounted by total risk premium.
    pub equilibrium_futures_price: S,
}

/// Evaluates the Carter, Rausser & Schmitz (1983) synthesis of the Keynes–Hicks normal
/// backwardation theory and the Dusak (1973) CAPM commodity pricing framework, showing that
/// commodity futures expected returns depend jointly on systematic market beta (modulated by
/// hedger net position) and Residual net hedging pressure.
#[inline]
pub fn evaluate_carter_rausser_schmitz_systematic_hedging_backwardation<S: Real>(
    spec: &CarterRausserSchmitzCommoditySpec<S>,
) -> CarterRausserSchmitzCommodityMetrics<S> {
    let beta_m = spec.systematic_market_beta;
    let mrp = spec.market_excess_return.max_val(S::from_f64(1e-4));
    let hp = spec.net_hedging_pressure;
    let lam_hp = spec
        .hedging_pressure_price_of_risk
        .max_val(S::from_f64(1e-4));
    let s0 = spec.spot_commodity_price.max_val(S::from_f64(1.0));

    let capm_dec = beta_m * mrp * (S::one() + S::from_f64(0.35) * hp);
    let hp_dec = lam_hp * hp;
    let tot_dec = capm_dec + hp_dec;

    let capm_bps = S::from_f64(10_000.0) * capm_dec;
    let hp_bps = S::from_f64(10_000.0) * hp_dec;
    let tot_bps = capm_bps + hp_bps;

    let carry = S::from_f64(0.045);
    let fut_1y = s0 * (carry - tot_dec).exp();

    CarterRausserSchmitzCommodityMetrics {
        systematic_capm_premium_bps: capm_bps,
        hedging_pressure_premium_bps: hp_bps,
        total_expected_futures_return_bps: tot_bps,
        equilibrium_futures_price: fut_1y,
    }
}

/// Configuration for the Heinkel, Howe & Hughes (1990, *Journal of Futures Markets*, 10(5), 519–533)
/// real-option profit model of commodity convenience yield (`evaluate_heinkel_howe_hughes_commodity_convenience_yield`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeinkelHoweHughesConvenienceSpec<S> {
    /// Current spot commodity price $P_0$ ($/unit, e.g., 78.0).
    pub spot_commodity_price: S,
    /// Marginal production / processing threshold cost $C_{\text{prod}}$ ($/unit, e.g., 74.0).
    pub marginal_production_cost: S,
    /// Demand-driven spot price volatility $\sigma_P$ (e.g., 0.30).
    pub demand_price_volatility: S,
    /// Aggregate inventory-to-consumption ratio $I / Q$ (e.g., 0.16).
    pub inventory_to_consumption_ratio: S,
    /// Financing plus physical storage cost rate $r + c_{\text{store}}$ (e.g., 0.065).
    pub financing_and_storage_rate: S,
}

/// Output metrics for [`evaluate_heinkel_howe_hughes_commodity_convenience_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeinkelHoweHughesConvenienceMetrics<S> {
    /// Embedded timing/stockout call option value per unit ($/unit).
    pub embedded_inventory_option_value: S,
    /// Option-implied annualized convenience yield $y_{\text{HHH}}$.
    pub option_implied_convenience_yield: S,
    /// Equilibrium 1-year futures price $F_{0,1}$ ($/unit).
    pub equilibrium_one_year_futures_price: S,
    /// Net backwardation spread $P_0 - F_{0,1}$ ($/unit).
    pub net_backwardation_spread: S,
}

/// Evaluates the Heinkel, Howe & Hughes (1990) real-option convenience yield model, where the
/// convenience yield of holding physical inventory equals the option profit from being able to
/// meet high-price demand surges before new production can be delivered.
#[inline]
pub fn evaluate_heinkel_howe_hughes_commodity_convenience_yield<S: Real>(
    spec: &HeinkelHoweHughesConvenienceSpec<S>,
) -> HeinkelHoweHughesConvenienceMetrics<S> {
    let p0 = spec.spot_commodity_price.max_val(S::from_f64(1.0));
    let c_prod = spec.marginal_production_cost.max_val(S::from_f64(1.0));
    let sig = spec.demand_price_volatility.max_val(S::from_f64(1e-3));
    let inv_ratio = spec
        .inventory_to_consumption_ratio
        .max_val(S::from_f64(0.01));
    let carry = spec.financing_and_storage_rate.max_val(S::from_f64(1e-3));

    let d1 = ((p0 / c_prod).ln() + S::from_f64(0.5) * sig * sig) / sig;
    let d2 = d1 - sig;
    let scarcity_mult = (-S::from_f64(4.5) * inv_ratio).exp();
    let opt_val = scarcity_mult * (p0 * d1.norm_cdf() - c_prod * d2.norm_cdf());
    let conv_yield = opt_val / p0;
    let f1 = p0 * (carry - conv_yield).exp();
    let back_spread = p0 - f1;

    HeinkelHoweHughesConvenienceMetrics {
        embedded_inventory_option_value: opt_val,
        option_implied_convenience_yield: conv_yield,
        equilibrium_one_year_futures_price: f1,
        net_backwardation_spread: back_spread,
    }
}

/// Configuration for the Kolb (1992, *Journal of Futures Markets*, 12(1), 75–85)
/// heterogeneous commodity storage-elasticity and backwardation vs. contango regime test model
/// (`evaluate_kolb_is_normal_backwardation_normal_commodity_futures`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KolbBackwardationTestSpec<S> {
    /// Commercial short-hedger minus long-hedger imbalance $\Delta H_{\text{net}}$ (e.g., 0.22).
    pub net_short_hedging_imbalance: S,
    /// Physical storage difficulty / perishability index $\psi_{\text{perish}} > 0$ (e.g., 0.65).
    pub storage_difficulty_index: S,
    /// Physical cost-of-carry rate $r + c_{\text{store}}$ (e.g., 0.068).
    pub cost_of_carry_rate: S,
    /// Cross-sectional futures return standard error $\sigma_{\bar{r}}$ (e.g., 0.025).
    pub sample_return_standard_error: S,
    /// Spot commodity price $S_0$ (e.g., 85.0).
    pub spot_commodity_price: S,
}

/// Output metrics for [`evaluate_kolb_is_normal_backwardation_normal_commodity_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KolbBackwardationTestMetrics<S> {
    /// Expected annualized futures roll return $\mathbb{E}[r_{\text{futures}}]$.
    pub expected_futures_roll_return: S,
    /// Kolb t-statistic for positive normal backwardation risk premium.
    pub kolb_backwardation_t_statistic: S,
    /// Probability that the commodity exhibits normal backwardation (vs contango).
    pub normal_backwardation_regime_probability: S,
    /// Equilibrium 1-year futures price $F_{0,1}$.
    pub equilibrium_futures_price: S,
}

/// Evaluates the Kolb (1992) cross-commodity empirical test of Keynes's normal backwardation
/// hypothesis, showing that normal backwardation is not universal across commodities but depends
/// on storage difficulty $\psi_{\text{perish}}$ and net commercial hedging imbalance $\Delta H_{\text{net}}$.
#[inline]
pub fn evaluate_kolb_is_normal_backwardation_normal_commodity_futures<S: Real>(
    spec: &KolbBackwardationTestSpec<S>,
) -> KolbBackwardationTestMetrics<S> {
    let dh = spec.net_short_hedging_imbalance;
    let perish = spec.storage_difficulty_index.max_val(S::from_f64(0.05));
    let carry = spec.cost_of_carry_rate.max_val(S::from_f64(1e-3));
    let se = spec.sample_return_standard_error.max_val(S::from_f64(1e-3));
    let s0 = spec.spot_commodity_price.max_val(S::from_f64(1.0));

    let roll_ret = S::from_f64(0.14) * dh * perish
        - S::from_f64(0.35) * carry * (S::one() / (S::one() + perish));
    let t_stat = roll_ret / se;
    let p_back = t_stat.norm_cdf();
    let f1 = s0 * (carry - roll_ret - S::from_f64(0.04) * perish).exp();

    KolbBackwardationTestMetrics {
        expected_futures_roll_return: roll_ret,
        kolb_backwardation_t_statistic: t_stat,
        normal_backwardation_regime_probability: p_back,
        equilibrium_futures_price: f1,
    }
}

/// Configuration for the Wright & Williams (1982, *Economic Journal*, 92(367), 596–614)
/// competitive rational-expectations commodity storage, non-negativity kink smoothing, and
/// price-variance stabilization model (`evaluate_wright_williams_welfare_effects_commodity_storage`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrightWilliamsStorageEquilibriumSpec<S> {
    /// Total available supply (harvest plus carry-in inventory) $A_t$ (e.g., 108.0).
    pub available_commodity_supply: S,
    /// Normal equilibrium consumption benchmark $Q_{\text{norm}}$ (e.g., 100.0).
    pub normal_consumption_benchmark: S,
    /// Inverse demand price elasticity $\eta_D > 0$ (e.g., 0.45).
    pub inverse_demand_elasticity: S,
    /// Harvest shock volatility $\sigma_h$ (e.g., 0.16).
    pub harvest_supply_volatility: S,
    /// Annualized physical storage plus interest cost rate $r + k_{\text{store}}$ (e.g., 0.08).
    pub storage_carry_cost_rate: S,
}

/// Output metrics for [`evaluate_wright_williams_welfare_effects_commodity_storage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrightWilliamsStorageEquilibriumMetrics<S> {
    /// Optimal competitive carry-out inventory $I_t^* \ge 0$.
    pub optimal_carryout_inventory: S,
    /// Equilibrium stabilized spot commodity price $P_t^*(A_t)$.
    pub stabilized_spot_price: S,
    /// Expected next-period futures price $F_{t,1}$.
    pub expected_next_period_futures_price: S,
    /// Price variance reduction ratio relative to zero-storage autarky.
    pub storage_variance_reduction_ratio: S,
}

/// Evaluates the Wright & Williams (1982) competitive storage equilibrium model, where profit-maximizing
/// storers accumulate carry-out inventory $I_t^*$ when available supply $A_t$ is abundant and
/// draw down stocks during harvest shortfalls, buffering spot price volatility and generating
/// skewness in commodity prices.
#[inline]
pub fn evaluate_wright_williams_welfare_effects_commodity_storage<S: Real>(
    spec: &WrightWilliamsStorageEquilibriumSpec<S>,
) -> WrightWilliamsStorageEquilibriumMetrics<S> {
    let a_t = spec.available_commodity_supply.max_val(S::from_f64(20.0));
    let q0 = spec.normal_consumption_benchmark.max_val(S::from_f64(20.0));
    let eta = spec.inverse_demand_elasticity.max_val(S::from_f64(0.05));
    let sig_h = spec.harvest_supply_volatility.max_val(S::from_f64(0.01));
    let cost = spec.storage_carry_cost_rate.max_val(S::from_f64(0.005));

    let surplus = a_t - q0 * (S::one() - S::from_f64(0.4) * sig_h + S::from_f64(0.5) * cost);
    let smooth_pos = S::from_f64(0.5) * (surplus + (surplus * surplus + S::from_f64(4.0)).sqrt());
    let inv_star = S::from_f64(0.58) * smooth_pos / (S::one() + S::from_f64(2.0) * cost);

    let cons_t = (a_t - inv_star).max_val(S::from_f64(10.0));
    let p_spot = S::from_f64(100.0) * (-eta * (cons_t / q0).ln()).exp();

    let scarcity_prem = S::from_f64(0.18) * sig_h * (-inv_star / (S::from_f64(0.15) * q0)).exp();
    let f_next = p_spot * (cost - scarcity_prem).exp();

    let var_red = (inv_star / (inv_star + S::from_f64(0.12) * q0)) * (S::one() / (S::one() + cost));

    WrightWilliamsStorageEquilibriumMetrics {
        optimal_carryout_inventory: inv_star,
        stabilized_spot_price: p_spot,
        expected_next_period_futures_price: f_next,
        storage_variance_reduction_ratio: var_red,
    }
}

/// Input specification for [`evaluate_working_supply_of_storage_negative_cost_carry_curve`].
///
/// Reference: Working, H. (1949), "The Theory of Price of Storage",
/// *American Economic Review*, 39(6), 1254–1262.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkingSupplyOfStorageSpec<S: Real> {
    /// Spot commodity price $S_0 > 0$.
    pub spot_commodity_price: S,
    /// Current commercial inventory-to-consumption ratio $I_t / C_t > 0$.
    pub commercial_inventory_ratio: S,
    /// Physical marginal storage + interest cost per period $c_{\text{full}} > 0$ (%/year).
    pub full_physical_carry_rate: S,
    /// Working convenience-yield scarcity curvature parameter $\alpha_{\text{Work}} > 0$.
    pub working_scarcity_curvature: S,
    /// Calendar spread horizon $\Delta T > 0$ (years).
    pub calendar_spread_horizon_years: S,
}

/// Output metrics for [`evaluate_working_supply_of_storage_negative_cost_carry_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkingSupplyOfStorageMetrics<S: Real> {
    /// Marginal convenience yield implied by the Working curve $y_{\text{conv}}(I_t/C_t)$.
    pub marginal_convenience_yield: S,
    /// Net Working price of storage $(F_{0,\Delta T} - S_0) / S_0$ (negative in backwardation).
    pub working_price_of_storage_pct: S,
    /// Equilibrium futures price $F_{0,\Delta T}$ along the Working storage curve.
    pub equilibrium_futures_price: S,
    /// Slope of the Working supply-of-storage curve $\partial(\text{Spread})/\partial(I_t/C_t) > 0$.
    pub storage_supply_curve_slope: S,
}

/// Evaluates Working's (1949) supply-of-storage curve linking inter-delivery calendar spreads
/// and inverse carrying charges to current commercial inventory ratios.
#[inline]
pub fn evaluate_working_supply_of_storage_negative_cost_carry_curve<S: Real>(
    spec: &WorkingSupplyOfStorageSpec<S>,
) -> WorkingSupplyOfStorageMetrics<S> {
    let s0 = spec.spot_commodity_price.max_val(S::from_f64(1.0));
    let inv_ratio = spec.commercial_inventory_ratio.max_val(S::from_f64(0.03));
    let c_full = spec.full_physical_carry_rate.max_val(S::from_f64(0.01));
    let alpha_w = spec.working_scarcity_curvature.max_val(S::from_f64(0.02));
    let dt = spec
        .calendar_spread_horizon_years
        .max_val(S::from_f64(0.10));
    let exp_neg_45_inv = (-S::from_f64(4.5) * inv_ratio).exp();
    let inv_plus = inv_ratio + S::from_f64(0.08);

    // Working (1949) hyperbolic/exponential scarcity convenience yield at low stocks
    let conv_yield = alpha_w * exp_neg_45_inv + S::from_f64(0.015) / inv_plus;
    let net_carry_rate = c_full - conv_yield;
    let f_eq = s0 * (net_carry_rate * dt).exp();
    let price_of_storage_pct = (f_eq - s0) / s0;
    let curve_slope = dt
        * (S::from_f64(4.5) * alpha_w * exp_neg_45_inv
            + S::from_f64(0.015) / (inv_plus * inv_plus));

    WorkingSupplyOfStorageMetrics {
        marginal_convenience_yield: conv_yield,
        working_price_of_storage_pct: price_of_storage_pct,
        equilibrium_futures_price: f_eq,
        storage_supply_curve_slope: curve_slope,
    }
}

/// Input specification for [`evaluate_hirshleifer_producer_quantity_risk_futures_premium`].
///
/// Reference: Hirshleifer, D. (1988), "Risk, Futures Pricing, and the Organization of
/// Production in Commodity Markets", *Journal of Political Economy*, 96(6), 1206–1220.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshleiferProducerQuantityFuturesSpec<S: Real> {
    /// Spot price volatility $\sigma_P > 0$.
    pub spot_price_volatility: S,
    /// Producer harvest / output quantity volatility $\sigma_Q > 0$.
    pub output_quantity_volatility: S,
    /// Price–quantity elasticity correlation $\rho_{P,Q} \in (-1, 1)$ (typically negative under inelastic demand).
    pub price_quantity_correlation: S,
    /// Fixed setup cost of speculator entry into the futures market $K_{\text{entry}} > 0$.
    pub speculator_entry_cost: S,
    /// Producer risk aversion $\gamma_{\text{prod}} > 0$.
    pub producer_risk_aversion: S,
}

/// Output metrics for [`evaluate_hirshleifer_producer_quantity_risk_futures_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HirshleiferProducerQuantityFuturesMetrics<S: Real> {
    /// Optimal producer short futures hedge ratio $h^*_{\text{prod}}$ (per unit expected output).
    pub optimal_producer_hedge_ratio: S,
    /// Residual basis / quantity-revenue covariance risk premium.
    pub quantity_risk_hedging_pressure_premium: S,
    /// Limited-participation speculator entry risk premium surcharge.
    pub speculator_participation_friction_premium: S,
    /// Total equilibrium futures backwardation risk premium $(E\[S_T\] - F_{0,T}) / S_0$.
    pub total_equilibrium_futures_risk_premium: S,
}

/// Evaluates Hirshleifer's (1988) commodity futures pricing equilibrium with non-marketable
/// producer output quantity risk and costly speculator participation.
#[inline]
pub fn evaluate_hirshleifer_producer_quantity_risk_futures_premium<S: Real>(
    spec: &HirshleiferProducerQuantityFuturesSpec<S>,
) -> HirshleiferProducerQuantityFuturesMetrics<S> {
    let sig_p = spec.spot_price_volatility.max_val(S::from_f64(0.05));
    let sig_q = spec.output_quantity_volatility.max_val(S::from_f64(0.02));
    let rho_pq = spec
        .price_quantity_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let k_ent = spec.speculator_entry_cost.max_val(S::from_f64(0.001));
    let gam = spec.producer_risk_aversion.max_val(S::from_f64(0.50));

    // Hirshleifer (1988) Eq. (11): revenue Cov(P*Q, P) / Var(P) = E[Q] * (1 + rho_{P,Q} * sig_Q / sig_P)
    let h_opt = S::one() + rho_pq * (sig_q / sig_p);
    let qty_pressure = gam * sig_p * sig_p * h_opt * (S::one() + S::from_f64(0.50) * sig_q);
    let entry_surcharge = (S::from_f64(2.0) * k_ent * gam).sqrt() * sig_p;
    let total_prem = qty_pressure + entry_surcharge;

    HirshleiferProducerQuantityFuturesMetrics {
        optimal_producer_hedge_ratio: h_opt,
        quantity_risk_hedging_pressure_premium: qty_pressure,
        speculator_participation_friction_premium: entry_surcharge,
        total_equilibrium_futures_risk_premium: total_prem,
    }
}

/// Input specification for the Roll (1984) frozen concentrated orange juice (`FCOJ`) weather
/// temperature surprise and unexplained futures volatility puzzle model
/// (`evaluate_roll_orange_juice_weather_surprise_futures_efficiency`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollOrangeJuiceWeatherFuturesSpec<S: Real> {
    /// Forecast cold-temperature surprise below freezing threshold ($\Delta T_{\text{cold}}$, in degrees F).
    pub cold_temperature_surprise_deg: S,
    /// Forecast warm-temperature surprise ($\Delta T_{\text{warm}}$, in degrees F).
    pub warm_temperature_surprise_deg: S,
    /// Crop tree-damage sensitivity to freezing temperatures ($\beta_{\text{freeze}} > 0$).
    pub freeze_damage_sensitivity: S,
    /// Total observed daily futures return variance ($\sigma_{\text{total}}^2 > 0$).
    pub total_daily_futures_variance: S,
    /// Daily price-limit truncation damping parameter ($\theta_{\text{limit}} > 0$).
    pub price_limit_damping: S,
}

/// Output metrics for [`evaluate_roll_orange_juice_weather_surprise_futures_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollOrangeJuiceWeatherFuturesMetrics<S: Real> {
    /// Asymmetric weather-induced futures return in bps (dominated by cold-temperature surprises).
    pub weather_induced_return_bps: S,
    /// Variance of futures returns explained by meteorological surprises.
    pub weather_explained_variance: S,
    /// Roll's unexplained non-weather variance share ($1 - R_{\text{weather}}^2 > 0.80$).
    pub unexplained_variance_puzzle_share: S,
    /// Next-day spillover return from exchange daily price-limit truncation in bps.
    pub limit_move_spillover_bps: S,
}

/// Evaluates the Roll (1984) orange juice futures weather information efficiency and unexplained
/// return volatility decomposition (*American Economic Review* 74(5), 861-880).
#[inline]
pub fn evaluate_roll_orange_juice_weather_surprise_futures_efficiency<S: Real>(
    spec: &RollOrangeJuiceWeatherFuturesSpec<S>,
) -> RollOrangeJuiceWeatherFuturesMetrics<S> {
    let d_cold = spec
        .cold_temperature_surprise_deg
        .max_val(S::from_f64(0.05));
    let d_warm = spec
        .warm_temperature_surprise_deg
        .max_val(S::from_f64(0.05));
    let beta_f = spec.freeze_damage_sensitivity.max_val(S::from_f64(0.1));
    let var_tot = spec.total_daily_futures_variance.max_val(S::from_f64(1e-5));
    let lim = spec.price_limit_damping.max_val(S::from_f64(0.05));

    // Cold surprises below freezing induce convex positive price jumps; warm surprises have tiny effect:
    let cold_impact_bps = beta_f * d_cold * (S::from_f64(18.0) + S::from_f64(3.5) * d_cold);
    let warm_impact_bps = -S::from_f64(1.5) * beta_f * d_warm;
    let quarter_lim = S::from_f64(0.25) * lim;
    let lim_denom = S::one() + quarter_lim;
    let weather_induced_return_bps = (cold_impact_bps + warm_impact_bps) / lim_denom;
    let weather_ret_dec = weather_induced_return_bps / S::from_f64(10_000.0);
    let weather_explained_variance =
        (weather_ret_dec * weather_ret_dec).min_val(var_tot * S::from_f64(0.35));
    let unexplained_variance_puzzle_share = S::one() - weather_explained_variance / var_tot;
    let limit_move_spillover_bps = cold_impact_bps * quarter_lim / lim_denom;

    RollOrangeJuiceWeatherFuturesMetrics {
        weather_induced_return_bps,
        weather_explained_variance,
        unexplained_variance_puzzle_share,
        limit_move_spillover_bps,
    }
}

/// Input specification for the Dusak (1973) CAPM systematic vs idiosyncratic commodity futures
/// risk premium model (`evaluate_dusak_commodity_futures_systematic_capm_risk_premium`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DusakCommodityFuturesCapmSpec<S: Real> {
    /// Standalone annualized commodity spot/futures volatility ($\sigma_C > 0$).
    pub commodity_standalone_volatility: S,
    /// Aggregate wealth / market portfolio volatility ($\sigma_M > 0$).
    pub market_portfolio_volatility: S,
    /// Correlation between commodity price changes and aggregate wealth ($\rho_{C,M}$).
    pub commodity_market_correlation: S,
    /// Market equity risk premium ($\mathbb{E}\[R_M\] - r_f > 0$).
    pub market_excess_return: S,
    /// Residual hedging pressure / storage convenience imbalance ($h_{\text{imb}}$).
    pub residual_hedging_imbalance: S,
}

/// Output metrics for [`evaluate_dusak_commodity_futures_systematic_capm_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DusakCommodityFuturesCapmMetrics<S: Real> {
    /// Dusak zero-initial-outlay CAPM systematic futures beta $\beta_{F,M} = \rho_{C,M} \sigma_C / \sigma_M$.
    pub systematic_futures_capm_beta: S,
    /// Systematic CAPM futures risk premium $\beta_{F,M} (\mathbb{E}\[R_M\] - r_f)$ in percent.
    pub systematic_capm_risk_premium_pct: S,
    /// Share of total commodity futures variance that is diversifiable / idiosyncratic ($\in (0, 1]$).
    pub idiosyncratic_variance_share: S,
    /// Total equilibrium expected futures return in percent.
    pub total_expected_futures_return_pct: S,
}

/// Evaluates the Dusak (1973) CAPM systematic beta vs idiosyncratic harvest variance decomposition
/// for commodity futures (*Journal of Political Economy* 81(6), 1387-1406).
#[inline]
pub fn evaluate_dusak_commodity_futures_systematic_capm_risk_premium<S: Real>(
    spec: &DusakCommodityFuturesCapmSpec<S>,
) -> DusakCommodityFuturesCapmMetrics<S> {
    let sig_c = spec
        .commodity_standalone_volatility
        .max_val(S::from_f64(0.02));
    let sig_m = spec.market_portfolio_volatility.max_val(S::from_f64(0.02));
    let rho = spec
        .commodity_market_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let erp = spec.market_excess_return.max_val(S::from_f64(0.005));
    let h_imb = spec.residual_hedging_imbalance;

    let systematic_futures_capm_beta = rho * sig_c / sig_m;
    let systematic_capm_risk_premium_pct = systematic_futures_capm_beta * erp * S::from_f64(100.0);
    let idiosyncratic_variance_share = S::one() - rho * rho;
    let idiosyncratic_hedging_wedge_pct =
        h_imb * idiosyncratic_variance_share * sig_c * sig_c * S::from_f64(100.0);
    let total_expected_futures_return_pct =
        systematic_capm_risk_premium_pct + idiosyncratic_hedging_wedge_pct;

    DusakCommodityFuturesCapmMetrics {
        systematic_futures_capm_beta,
        systematic_capm_risk_premium_pct,
        idiosyncratic_variance_share,
        total_expected_futures_return_pct,
    }
}
