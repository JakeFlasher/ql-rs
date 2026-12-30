use crate::apo_moments::{in_units, vol_unit};
use crate::schwartz_smith::{
    GemanGibsonSchwartzSpec, GibsonSchwartz2F, SchwartzSmith2F, YieldLoading, carried_price,
    evaluate_geman_gibson_schwartz_commodity_futures,
};
use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_math::norm_cdf;
use ql_math::ou_moments::{
    decay_moment2, decay_ratio, exponential_b, integrate_loadings, integrated_b_product,
    integrated_decay_square, mean_reverting_weights, projected_std_dev,
};
use ql_vol::black76_price;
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
        // Preserve the clock derivative while avoiding phase loss over
        // repeated seasons. Keep the existing nonfinite-angle guard.
        let tau = std::f64::consts::TAU;
        let phase = if (tau * t.val()).is_finite() {
            (t - t.val().round()) * tau
        } else {
            return T::from_f64(f64::NAN);
        };
        let c = phase.cos();
        let s = phase.sin();
        self.a1 * c + self.b1 * s + self.a2 * (c * c - s * s) + self.b2 * (s * c * 2.0)
    }

    // (factor(t) - factor(0)) / t with both derivatives regular at zero.
    fn annual_change(&self, t: T) -> T {
        let tau = std::f64::consts::TAU;
        let x = t * tau;
        if x.val().abs() > 0.125 {
            return (self.factor(t) - (self.a1 + self.a2)) / t;
        }
        let sinc = |z: T| {
            ql_math::ou_moments::lift_maclaurin(
                z * z,
                &[
                    1.,
                    -1. / 6.,
                    1. / 120.,
                    -1. / 5040.,
                    1. / 362880.,
                    -1. / 39916800.,
                    1. / 6227020800.,
                ],
            )
        };
        let s = sinc(x);
        let half = sinc(x * 0.5);
        ((self.b1 + self.b2 * x.cos() * 2.) * s
            - x * (self.a1 * half * half * 0.5 + self.a2 * s * s * 2.))
            * tau
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommodityFuturesCurve<T: Real> {
    pub times: Vec<T>,
    pub log_base_forwards: Vec<T>,
    pub seasonal: SeasonalParams<T>,
}
impl<T: Real> CommodityFuturesCurve<T> {
    fn try_from_pillars(
        times: Vec<T>,
        market_futures: &[T],
        seasonal: SeasonalParams<T>,
    ) -> Result<Self, CommodityError> {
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
        if ![seasonal.a1, seasonal.b1, seasonal.a2, seasonal.b2]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(CommodityError::InvalidInput(
                "non-finite seasonality".into(),
            ));
        }
        TapeScope::rollback_on_err(|| {
            let mut log_base_forwards = Vec::with_capacity(times.len());
            for (&t, &f) in times.iter().zip(market_futures) {
                let base = f.ln() - seasonal.factor(t);
                if !base.all_lanes_finite() {
                    return Err(CommodityError::InvalidInput(
                        "non-finite deseasonalized log forward".into(),
                    ));
                }
                log_base_forwards.push(base);
            }
            Ok(Self {
                times,
                log_base_forwards,
                seasonal,
            })
        })
    }

    /// Futures curve with zero seasonality.
    pub fn new(times: Vec<f64>, market_futures: Vec<T>) -> Result<Self, String> {
        let zero = T::zero();
        Self::try_from_pillars(
            times.into_iter().map(T::from_f64).collect(),
            &market_futures,
            SeasonalParams {
                a1: zero,
                b1: zero,
                a2: zero,
                b2: zero,
            },
        )
        .map_err(|_| "invalid futures curve pillars".to_owned())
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
        if n == 0 {
            return Self {
                times,
                log_base_forwards: Vec::new(),
                seasonal,
            };
        }
        Self::try_from_pillars(times, &market_futures[..n], seasonal)
            .expect("valid strictly increasing futures pillars")
    }
    // When annualizing, center the log level and divide time differences
    // by the tenor before applying the slope.
    fn base_log(&self, t: T, anchor: Option<T>) -> T {
        let n = self.times.len().min(self.log_base_forwards.len());
        let times = &self.times[..n];
        if !t.all_lanes_finite() || times.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return T::from_f64(f64::NAN);
        }
        let i = times
            .partition_point(|x| x.val() <= t.val())
            .saturating_sub(1);
        let base = if n == 0 {
            T::zero()
        } else {
            self.log_base_forwards[i]
        };
        let level = anchor.map_or(base, |a| (base - a) / t);
        if i + 1 >= n || t.val() <= times[0].val() {
            return level;
        }
        let start = times[i];
        let dt = if anchor.is_none() {
            t - start
        } else if start.val() == 0. && !start.has_nonzero_derivative_lanes() {
            T::one()
        } else {
            (t - start) / t
        };
        level + dt / (times[i + 1] - start) * (self.log_base_forwards[i + 1] - base)
    }
    pub fn futures_price(&self, t: T) -> T {
        let price = (self.base_log(t, None) + self.seasonal.factor(t)).exp();
        if price.all_lanes_finite() {
            price
        } else {
            T::from_f64(f64::NAN)
        }
    }
    /// Continuous annual yield. Exactly at inception the historical
    /// convention returns the funding and storage rates.
    pub fn implied_convenience_yield(&self, spot: T, rate: T, storage_cost: T, t: T) -> T {
        if t.val() == 0. {
            return rate + storage_cost;
        }
        let base_spot = spot.ln() - (self.seasonal.a1 + self.seasonal.a2);
        rate + storage_cost - self.base_log(t, Some(base_spot)) - self.seasonal.annual_change(t)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedCommodityCurve {
    pub times: Vec<f64>,
    pub market_futures: Vec<f64>,
    /// Calibration snapshot. Pricing and risk rebuild from the current public inputs.
    pub log_base_forwards: Vec<f64>,
    pub seasonal: SeasonalParams<f64>,
}
impl CalibratedCommodityCurve {
    pub fn try_new(
        times: Vec<f64>,
        market_futures: Vec<f64>,
        seasonal: SeasonalParams<f64>,
    ) -> Result<Self, CommodityError> {
        let curve = CommodityFuturesCurve::try_from_pillars(times, &market_futures, seasonal)?;
        Ok(Self {
            times: curve.times,
            market_futures,
            log_base_forwards: curve.log_base_forwards,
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
    fn lifted_curve<T: Real>(&self, log_base_forwards: Vec<T>) -> CommodityFuturesCurve<T> {
        CommodityFuturesCurve {
            times: self.times[..log_base_forwards.len()]
                .iter()
                .copied()
                .map(T::from_f64)
                .collect(),
            log_base_forwards,
            seasonal: SeasonalParams {
                a1: T::from_f64(self.seasonal.a1),
                b1: T::from_f64(self.seasonal.b1),
                a2: T::from_f64(self.seasonal.a2),
                b2: T::from_f64(self.seasonal.b2),
            },
        }
    }

    pub fn dp_dfutures<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&CommodityFuturesCurve<Dual<1>>) -> Dual<1>,
    {
        let state = self.curve().log_base_forwards;
        let mut curve = self.lifted_curve(state.iter().copied().map(Dual::from_value).collect());
        if state.is_empty() {
            return (pricer(&curve).val, Vec::new());
        }
        let mut out = Vec::with_capacity(state.len());
        let mut value = 0.0;
        for j in 0..state.len() {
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
        let state = self.curve().log_base_forwards;
        let (value, mut deltas) =
            TapeScope::value_and_gradient(&state, |vars| pricer(&self.lifted_curve(vars.to_vec())));
        for (delta, quote) in deltas.iter_mut().zip(&self.market_futures) {
            *delta /= quote;
        }
        (value, deltas)
    }
}

/// Inventory scarcity scenario inspired by Routledge, Seppi & Spatt (2000).
/// The buffer is discretionary inventory above the critical stockout threshold,
/// floored at zero. Both inventory quantities use the same physical units.
/// Funding, storage and the peak convenience yield are annual decimal rates.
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
    /// NaN because the inventory and spot shock dynamics are unspecified.
    pub spot_forward_correlation_rho: T,
    pub equilibrium_forward_price: T,
    /// Spot less forward as a percentage of spot.
    pub backwardation_basis_pct: T,
}

/// Uses the exponential scarcity weight from
/// [`crate::evaluate_routledge_seppi_spatt_competitive_storage_equilibrium`]
/// with the excess buffer. The threshold is strictly positive.
pub fn evaluate_routledge_seppi_spatt_stockout_backwardation<T: Real>(
    spec: &RoutledgeSeppiSpattStockoutBackwardationSpec<T>,
) -> RoutledgeSeppiSpattStockoutBackwardationReport<T> {
    let threshold = spec.critical_stockout_threshold_i_star;
    let excess = storage_quantity(spec.discretionary_inventory_i) - threshold;
    let cushion = if excess.val() < 0. { T::zero() } else { excess };
    let (_, yield_rate, spot_vol) = inventory_scarcity(
        cushion,
        threshold,
        spec.convenience_scarcity_slope_alpha,
        spec.base_abundant_volatility_sigma0,
        spec.stockout_volatility_spike_eta,
    );
    let spot = spec.spot_commodity_price_s0;
    let growth = storage_growth(
        spot,
        spec.interest_plus_storage_cost_rate_c - yield_rate,
        spec.maturity_years_t,
    );
    RoutledgeSeppiSpattStockoutBackwardationReport {
        inventory_cushion_above_stockout: cushion,
        endogenous_spot_volatility: spot_vol,
        endogenous_convenience_yield: yield_rate,
        spot_forward_correlation_rho: T::from_f64(f64::NAN),
        equilibrium_forward_price: carried_price(spot, growth),
        backwardation_basis_pct: -growth.exp_m1() * 100.,
    }
}

// Schwartz (1997, J. Finance Model 1) & Geman (2005, Ch. 3) Mean-Reverting Log-Price
// Commodity Futures Curve, Samuelson Volatility Attenuation & Futures Option Engine.

/// Schwartz (1997) Model 1, with time in years. Supply the long-run mean
/// of log spot under the pricing measure, including the risk adjustment
/// and Itô correction. Volatility is per square root year.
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
    let s0 = spec.spot_commodity_price_s0;
    let mu = spec.risk_neutral_long_run_log_price_mu_star;
    let kap = spec.mean_reversion_speed_kappa;
    let sig = spec.spot_log_volatility_sigma.max_val(T::zero());
    let te = spec.option_expiry_years_te.max_val(T::zero());
    let tf = spec.futures_maturity_years_tf.max_val(te);
    let x0 = s0.ln();
    // Model 1 is the single OU factor with a constant log-price level.
    let model = SchwartzSmith2F {
        chi0: x0 - mu,
        xi0: mu,
        kappa: kap,
        sigma_chi: sig,
        mu_xi: T::zero(),
        sigma_xi: T::zero(),
        rho: T::zero(),
    };
    let half_var = model.log_futures_variance(tf, tf) * 0.5;
    let (ln_f, f0) = if (kap.val() * tf.val()).abs() < 0.5 {
        let carry = model.chi0 * (-kap * tf).exp_m1() + half_var;
        (x0 + carry, carried_price(s0, carry))
    } else {
        let log_price = mu + model.chi0 * (-kap * tf).exp() + half_var;
        (log_price, log_price.exp())
    };
    let sam_vol = carried_price(sig, -kap * (tf - te));
    let eff_vol = if kap.val() * te.val() > 1e100 {
        sam_vol / (kap.sqrt() * te.sqrt()) * std::f64::consts::FRAC_1_SQRT_2
    } else {
        sam_vol * decay_ratio(kap * te * 2.).sqrt()
    };
    let var_ln_f = model.log_futures_variance(te, tf);
    let call_val = black76_price(
        f0,
        spec.option_strike_price_k,
        eff_vol,
        te,
        (-spec.risk_free_rate_r * te).exp(),
        true,
    );

    SchwartzOneFactorLogFuturesReport {
        exact_log_futures_price: ln_f,
        schwartz_equilibrium_futures_price: f0,
        samuelson_terminal_futures_volatility: sam_vol,
        integrated_option_log_futures_variance: var_ln_f,
        effective_black76_futures_vol: eff_vol,
        futures_call_option_price: call_val,
    }
}

// These scenario reports have no error channel. Keep invalid quantities out
// of the affected fields without flooring small valid inputs or active zeros.
fn storage_quantity<T: Real>(value: T) -> T {
    if value.val() >= 0. && value.all_lanes_finite() {
        value
    } else {
        T::from_f64(f64::NAN)
    }
}

fn positive_quote<T: Real>(value: T) -> T {
    if value.val() > 0. && value.all_lanes_finite() {
        value
    } else {
        T::from_f64(f64::NAN)
    }
}

// Exact summation retains an arbitrarily small carry when any two terms offset.
fn net_storage_rate<T: Real>(rate: T, cost: T, income: T) -> T {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[(one, [rate]), (one, [cost]), (-one, [income])])
}

// Shared inventory scenario. The volatility multiplier affects risk only.
pub(super) fn inventory_scarcity<T: Real>(
    buffer: T,
    threshold: T,
    peak_yield: T,
    base_vol: T,
    amplification: T,
) -> (T, T, T) {
    let log_weight = if threshold.val() > 0. && threshold.all_lanes_finite() {
        -storage_quantity(buffer) / threshold
    } else {
        T::from_f64(f64::NAN)
    };
    let weight = log_weight.exp();
    let weighted = |size| {
        let amount = storage_quantity(size);
        if log_weight.val() < -700. {
            carried_price(amount, log_weight)
        } else {
            amount * weight
        }
    };
    let spot_vol = storage_quantity(base_vol) * (T::one() + weighted(amplification));
    (weight, weighted(peak_yield), spot_vol)
}

pub(super) fn storage_growth<T: Real>(spot: T, carry: T, years: T) -> T {
    if spot.val() > 0. && spot.all_lanes_finite() && carry.all_lanes_finite() {
        carry * storage_quantity(years)
    } else {
        T::from_f64(f64::NAN)
    }
}

/// Working–Brennan storage scenario with continuous annual rates. The
/// convenience yield is `alpha / buffer^gamma`. For the inventory difference
/// `d = I - I_min`, use the smooth buffer `0.02 + (d + hypot(d, 0.01))/2`.
///
/// Storage scenarios require positive spot, nonnegative inventory, years,
/// physical costs, volatilities and curve parameters. Financing can be signed.
/// Invalid inputs produce NaN in the affected outputs.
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
    /// Derivative of the annual net carry rate with respect to inventory.
    pub working_marginal_price_of_storage_slope: T,
    pub equilibrium_futures_price: T,
    /// Simple annualized return in percentage points, 100 times carry at zero maturity.
    pub annualized_futures_basis_pct: T,
    /// Inventory where net carry vanishes. NaN without a unique finite nonnegative root.
    pub critical_backwardation_inventory_threshold: T,
}

pub fn evaluate_working_brennan_storage_convenience_yield_curve<T: Real>(
    spec: &WorkingBrennanStorageConvenienceYieldSpec<T>,
) -> WorkingBrennanStorageConvenienceYieldReport<T> {
    let s0 = spec.spot_price_s0;
    let inv = storage_quantity(spec.inventory_to_consumption_ratio_i);
    let inv_min = storage_quantity(spec.minimum_pipeline_inventory_i_min);
    let alpha = storage_quantity(spec.convenience_yield_convexity_alpha);
    let gamma = storage_quantity(spec.stockout_steepness_exponent_gamma);
    let cost = storage_quantity(spec.physical_storage_cost_rate_u);
    let gross = spec.risk_free_rate_r + cost;

    let diff = inv - inv_min;
    let rad = projected_std_dev(diff, T::from_f64(1e-4));
    let offset = T::from_f64(0.02);
    let quarter_width_sq = T::from_f64(0.000025);
    let positive = if diff.val() < 0. {
        quarter_width_sq / (rad * 0.5 - diff * 0.5)
    } else {
        rad * 0.5 + diff * 0.5
    };
    let buffer = positive + offset;
    let y_conv = carried_price(alpha, -gamma * buffer.ln());
    let working_slope = gamma * y_conv * (positive / rad) / buffer;
    let b_carry = net_storage_rate(spec.risk_free_rate_r, cost, y_conv);
    let t = spec.futures_maturity_years_t;
    let growth = storage_growth(s0, b_carry, t);
    let f_eq = carried_price(s0, growth);
    let basis_pct = if growth.val() > 700. {
        let scale = T::from_f64(100.) / t;
        carried_price(scale, growth) - scale
    } else {
        b_carry * decay_ratio(-growth) * 100.
    };

    // Invert the same smoothed positive part used in the yield.
    let mut inv_crit = T::from_f64(f64::NAN);
    if gross.val() > 0. && alpha.val() > 0. && gamma.val() > 0. {
        let target = (alpha / gross).pow(T::one() / gamma) - offset;
        if target.val() > 0. {
            inv_crit = storage_quantity(inv_min + (target - quarter_width_sq / target));
        }
    }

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
    /// Instantaneous futures volatility divided by spot volatility. NaN when the denominator is zero.
    pub samuelson_volatility_attenuation_ratio: T,
    pub implied_annualized_roll_yield: T,
}

pub fn evaluate_gibson_schwartz_two_factor_futures_samuelson_vol<T: Real>(
    spec: &GibsonSchwartzSamuelsonFuturesSpec<T>,
) -> GibsonSchwartzSamuelsonFuturesReport<T> {
    let tau = spec.maturity_years_tau.max_val(T::zero());
    let base = evaluate_geman_gibson_schwartz_commodity_futures(&GemanGibsonSchwartzSpec {
        spot_price_s0: spec.spot_price_s0,
        convenience_yield_delta0: spec.initial_convenience_yield_delta0,
        long_run_convenience_alpha: spec.risk_neutral_long_run_convenience_alpha,
        mean_reversion_kappa: spec.convenience_yield_mean_reversion_kappa,
        spot_volatility_sigma1: spec.spot_volatility_sigma_s,
        convenience_volatility_sigma2: spec.convenience_yield_volatility_sigma_d,
        spot_convenience_corr_rho: spec.spot_convenience_correlation_rho,
        risk_free_rate: spec.risk_free_rate_r,
        maturity_years_tau: tau,
    });
    let vol_term = YieldLoading::new(spec.convenience_yield_mean_reversion_kappa, tau, tau)
        .volatility(
            spec.spot_volatility_sigma_s,
            spec.convenience_yield_volatility_sigma_d,
            spec.spot_convenience_correlation_rho,
        );

    GibsonSchwartzSamuelsonFuturesReport {
        convenience_yield_loading_b_tau: base.convenience_loading_b_tau,
        gibson_schwartz_futures_price: base.gibson_schwartz_futures_price,
        instantaneous_futures_volatility: base.instantaneous_futures_vol,
        term_average_black76_option_volatility: vol_term,
        samuelson_volatility_attenuation_ratio: base.samuelson_vol_attenuation_ratio,
        implied_annualized_roll_yield: base.annualized_roll_yield,
    }
}
/// Terminal shortfall scenario inspired by Routledge, Seppi & Spatt (2000).
/// Net demand follows a zero-mean OU process with the supplied initial state.
/// Demand and the fixed inventory buffer are normalized to annual yield units,
/// so a shortfall of 0.01 corresponds to one percentage point of annual yield.
/// The scenario takes spot and inventory as inputs and does not solve a
/// dynamic storage equilibrium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStorageSpec<T: Real> {
    /// Positive spot commodity price.
    pub spot_price_s0: T,
    /// Nonnegative inventory buffer.
    pub physical_inventory_buffer_i0: T,
    /// Signed current demand state.
    pub net_demand_shock_x0: T,
    /// Nonnegative demand mean-reversion speed per year.
    pub demand_mean_reversion_kappa_x: T,
    /// Nonnegative absolute demand volatility per square root year.
    pub demand_shock_volatility_sigma_x: T,
    /// Annual physical storage cost rate.
    pub storage_cost_rate_cs: T,
    /// Annual continuously compounded financing rate.
    pub risk_free_rate_r: T,
    /// Nonnegative forward maturity in years.
    pub forward_maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattStorageAnalytics<T: Real> {
    /// Probability of strictly positive terminal shortfall, P(X_T > I).
    pub inventory_stockout_probability: T,
    /// Spot carried to maturity at funding plus storage less the scenario yield.
    pub equilibrium_forward_price: T,
    /// Annual convenience yield equal to the expected positive terminal shortfall.
    pub endogenous_convenience_yield: T,
    /// Annualized instantaneous forward volatility from demand shocks alone.
    pub stockout_amplified_forward_volatility: T,
}

/// The terminal demand gap is normal. Its positive part gives the yield,
/// and its exercise probability is the yield's derivative with respect to
/// the conditional mean. With fixed spot, forward volatility is therefore
/// `sigma_x * T * exp(-kappa_x * T) * P(X_T > I)`.
pub fn evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve<T: Real>(
    spec: &RoutledgeSeppiSpattStorageSpec<T>,
) -> RoutledgeSeppiSpattStorageAnalytics<T> {
    let t = storage_quantity(spec.forward_maturity_years_tau);
    let k = storage_quantity(spec.demand_mean_reversion_kappa_x);
    let sigma = storage_quantity(spec.demand_shock_volatility_sigma_x);
    let inventory = storage_quantity(spec.physical_inventory_buffer_i0);
    let demand = spec.net_demand_shock_x0;
    let x = k * t;
    let gap = if x.val() < 0.5 {
        (demand - inventory) + demand * (-x).exp_m1()
    } else {
        carried_price(demand, -x) - inventory
    };
    let variance_time = if x.val() > 0.5 {
        -(-x * 2.).exp_m1() * 0.5 / k
    } else {
        t * decay_ratio(x * 2.)
    };
    let yield_rate = ql_vol::bachelier_price(gap, T::zero(), sigma, variance_time, T::one(), true);
    let probability = if yield_rate.val().is_nan() {
        T::from_f64(f64::NAN)
    } else if variance_time.val() == 0. || sigma.val() == 0. {
        T::from_f64(f64::from(gap.val() > 0.))
    } else {
        norm_cdf(gap / (sigma * variance_time.sqrt()))
    };
    let carry = net_storage_rate(
        spec.risk_free_rate_r,
        storage_quantity(spec.storage_cost_rate_cs),
        yield_rate,
    );
    let growth = storage_growth(spec.spot_price_s0, carry, t);
    let sensitivity = if sigma.val() > t.val() {
        carried_price(sigma, -x) * t
    } else {
        carried_price(t, -x) * sigma
    };
    RoutledgeSeppiSpattStorageAnalytics {
        inventory_stockout_probability: probability,
        equilibrium_forward_price: carried_price(spec.spot_price_s0, growth),
        endogenous_convenience_yield: yield_rate,
        stockout_amplified_forward_volatility: sensitivity * probability,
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
    let tau = spec.maturity_years_tau.max_val(T::zero());
    let x3 = spec.drift_reversion_speed_kappa3 * tau;
    let (a3, d3) = mean_reverting_weights(x3);
    let b3 = tau * a3;
    let drift = spec.initial_long_term_drift_v0 * a3 + spec.risk_neutral_long_run_drift_vbar * d3;
    // The drift factor is independent of spot and convenience yield.
    let loading = spec.drift_volatility_sigma3 * tau;
    let convexity = loading * loading * integrated_decay_square(x3) * 0.5;
    let model = GibsonSchwartz2F {
        spot: spec.spot_price_s0,
        rate: drift + convexity,
        convenience_yield0: spec.initial_convenience_yield_delta0,
        alpha_rn: spec.risk_neutral_convenience_mean_alpha2,
        kappa: spec.convenience_reversion_speed_kappa2,
        sigma_spot: spec.spot_volatility_sigma1,
        sigma_cy: spec.convenience_volatility_sigma2,
        rho: spec.spot_convenience_correlation_rho12,
    };
    let vol = model.term_volatility(T::zero(), tau);
    CortazarSchwartzThreeFactorAnalytics {
        convenience_yield_loading_b2: tau * decay_ratio(model.kappa * tau),
        long_term_drift_loading_b3: b3,
        term_futures_volatility: projected_std_dev(spec.drift_volatility_sigma3 * b3, vol * vol),
        three_factor_futures_price: model.futures_price(tau),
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
    /// Annualized mean-reversion speed. Zero gives the Brownian limit.
    pub mean_reversion_speed_kappa: T,
    /// Nonnegative temperature volatility (°C per square root of a year).
    pub temperature_volatility_sigma: T,
    /// Degree-day reference threshold temperature $K_{\text{base}}$ (e.g., $18.0^\circ\text{C}$).
    pub degree_day_threshold_k_base: T,
    /// Market price of weather risk. The risk-neutral drift adjustment is
    /// `theta * sigma` in °C per year.
    pub market_price_of_weather_risk_theta: T,
    /// Continuously compounded annual discount rate.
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

/// Seasonal Gaussian OU expectations for HDD and CDD over 120 days. The first
/// fixing is tomorrow, each day uses ACT/365F and cash settles on day 120.
pub fn evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap<T: Real>(
    spec: &BenthSeasonalTemperatureHddCddSpec<T>,
) -> BenthSeasonalTemperatureHddCddAnalytics<T> {
    const DAYS: usize = 120;
    let k = spec.mean_reversion_speed_kappa;
    let sigma = spec.temperature_volatility_sigma;
    let risk = spec.market_price_of_weather_risk_theta * sigma;
    let strike = spec.degree_day_threshold_k_base;
    let seasonal = |t: f64| {
        spec.seasonal_mean_level_a0 - spec.seasonal_amplitude_b1 * (std::f64::consts::TAU * t).cos()
    };
    let deviation = spec.initial_temperature_t0 - seasonal(0.);
    let (mut cum_hdd, mut cum_cdd, mut last_mu_q) = (T::zero(), T::zero(), T::zero());
    for day in 1..=DAYS {
        let t = day as f64 / 365.;
        let x = k * t;
        last_mu_q = seasonal(t) + deviation * (-x).exp() + risk * t * decay_ratio(x);
        let sd = sigma * (decay_ratio(x * 2.) * t).sqrt();
        // Price the smaller tail directly and recover the other by degree-day parity.
        let cold = last_mu_q.val() <= strike.val();
        let tail = ql_vol::bachelier_price(last_mu_q, strike, sd, T::one(), T::one(), cold);
        if cold {
            cum_hdd += tail + (strike - last_mu_q);
            cum_cdd += tail;
        } else {
            cum_hdd += tail;
            cum_cdd += tail + (last_mu_q - strike);
        }
    }
    let pv_hdd = (-spec.discount_rate_r * (DAYS as f64 / 365.)).exp() * cum_hdd;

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

// Conditional jump multipliers have unit expectation. Include the Poisson
// tails to below rounding in the forward, with the mode inside the window.
fn poisson_call<T: Real>(mean: T, conditional: impl Fn(T) -> T) -> T {
    let m = mean.val();
    if m > 1e6 {
        // At extreme intensity, match Poisson moments through degree four
        // in three nodes. The first unmatched normalized moments are O(m^-3).
        let root = (mean * 3. + 0.25).sqrt();
        let lo = root - 0.5;
        let hi = root + 0.5;
        return conditional(mean) * (2. / 3.)
            + (conditional(mean - lo) * (hi / root) + conditional(mean + hi) * (lo / root)) / 6.;
    }
    let width = 12. * m.sqrt() + 48.;
    let start = (m - width).max(0.).floor() as u64;
    let end = (m + width).ceil() as u64;
    let mut value = T::zero();
    for n in start..=end {
        value += ql_math::poisson_pmf(n, mean) * conditional(T::from_f64(n as f64));
    }
    value
}

/// Evaluates the Hilliard & Reis (1998, Prop. 1 & Prop. 3) commodity futures call option
/// under stochastic convenience yield $\delta_t$ and Poisson price jumps over option maturity
/// $T_{\text{opt}} = 0.5$ years on a futures contract maturing at $T_{\text{fut}} = 1.0$ year.
/// Jumps have unit expected multiplier. The Poisson sum uses a tail window,
/// switching to a fourth-moment quadrature above one million expected jumps.
pub fn evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option<T: Real>(
    spec: &HilliardReisJumpFuturesSpec<T>,
) -> HilliardReisJumpFuturesAnalytics<T> {
    let t_opt = T::from_f64(0.5);
    let load = YieldLoading::new(spec.convenience_yield_mean_reversion_kappa, t_opt, T::one());
    let vol = load.volatility(
        spec.spot_volatility_sigma_s,
        spec.convenience_yield_volatility_sigma_delta,
        spec.spot_convenience_correlation_rho,
    );
    let v_f = vol * vol * t_opt;
    let df = (-spec.risk_free_rate_r * t_opt).exp();
    let unit = vol_unit([vol, spec.jump_volatility_v_j]);
    let diff_std = in_units(vol, unit) * t_opt.sqrt();
    let jump = in_units(spec.jump_volatility_v_j, unit);
    let conditional = |n: T| {
        let std_dev = projected_std_dev(diff_std, jump * jump * n) * unit;
        black76_price(
            spec.futures_price_f0,
            spec.strike_price_k,
            std_dev,
            T::one(),
            df,
            true,
        )
    };
    let call_diff = conditional(T::zero());
    let call_jd = poisson_call(spec.jump_intensity_lambda_j * t_opt, conditional);

    HilliardReisJumpFuturesAnalytics {
        integrated_diffusive_futures_variance: v_f,
        annualized_diffusive_futures_volatility: vol,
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

// B(x+h)/B(x) − exp(−h/2), with B = decay_ratio. For a narrow band
// take the divided difference of sinhc(z/2) in z² before multiplying by h.
fn mine_loading_gap<T: Real>(x: T, h: T) -> T {
    if x.val().is_infinite() {
        return -(-h * 0.5).exp_m1();
    }
    let z = x + h;
    if z.val() > 0.25 {
        let weight = (-x).exp() / decay_ratio(x);
        return -(-h * 0.5).exp_m1() - (h / z) * (T::one() - weight * decay_ratio(h));
    }
    let (mut value, mut diff) = (T::zero(), T::zero());
    for denom in [40874803200., 92897280., 322560., 1920., 24.] {
        value = value * x * x + 1. / denom;
        diff = diff * z * z + value;
    }
    (-h * 0.5).exp() * h * (x * 2. + h) * diff / (T::one() + value * x * x)
}

// Eliminate both option coefficients by matching values and slopes at the
// two switches. For h = log(H/L) and q = (c−rK)/(c+rI), solve for either
// −log(q) or (1−q)(1+s)/s. See Davis & Cairns (2015), eq. 12.
fn mine_switch_equation<T: Real>(p: T, s: T, h: T, logarithmic: bool) -> T {
    if h.val() == 0. {
        return T::zero();
    }
    let (x, y) = (p * h, s * h);
    let (opening, ex) = if x.val().is_infinite() {
        (T::one(), T::zero())
    } else {
        (h * decay_ratio(x) - (-x).exp_m1(), (-x).exp())
    };
    let (closing, ey, scaled) = if y.val().is_infinite() {
        (T::one(), T::zero(), T::one())
    } else {
        (
            y * decay_ratio(y + h),
            (-(y + h)).exp(),
            -(-(y + h)).exp_m1(),
        )
    };
    let denominator = closing + opening * ey;
    if logarithmic {
        return h + (denominator / (opening + closing * ex)).ln();
    }
    // Cancel the common factor s/(1+s) before taking rate sensitivities.
    let half = (-h * 0.5).exp();
    let gap = mine_loading_gap(y, h);
    let change = mine_loading_gap(x, h) + half * gap / (half + gap);
    opening * (scaled / denominator) * change
}

fn mine_switch_width<T: Real>(p: T, s: T, spread: T, logarithmic: bool) -> T {
    use ql_ad::Jet1;
    if spread.val() == 0. {
        return T::zero();
    }
    let f = |h| mine_switch_equation(p.val(), s.val(), h, logarithmic) - spread.val();
    let mut upper = 1.;
    while f(upper) < 0. && upper < 4096. {
        upper *= 2.;
    }
    let Ok(h) = ql_math::brent_solve(f, 0., upper, 0., 1024) else {
        return T::from_f64(f64::NAN);
    };
    let slope = mine_switch_equation(
        Jet1::<f64>::constant(p.val()),
        Jet1::constant(s.val()),
        Jet1::variable(h),
        logarithmic,
    )
    .dv;
    ql_ad::try_ift_lift_1d_iterated(h, slope, |x| {
        mine_switch_equation(p, s, x, logarithmic) - spread
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Perpetual unit-output mine with operating margin P−c, zero idle cash flow,
/// reopening cost I and suspension cost K. Spot follows risk-neutral GBM with
/// drift r−δ. Repeated switches have no depletion, delay, or salvage proceeds.
pub fn evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option<T: Real>(
    spec: &BrennanSchwartzMineHysteresisSpec<T>,
) -> BrennanSchwartzMineHysteresisAnalytics<T> {
    let price = storage_quantity(spec.commodity_spot_price_p0);
    let cost = storage_quantity(spec.variable_extraction_cost_c);
    let open = storage_quantity(spec.reopening_investment_cost_i);
    let close = storage_quantity(spec.suspension_closure_cost_k);
    let yield_rate = positive_quote(spec.convenience_yield_delta);
    let rate = positive_quote(spec.risk_free_rate_r);
    let sigma = storage_quantity(spec.commodity_volatility_sigma);
    let half_var = sigma * sigma * 0.5;
    let drift = rate - yield_rate;
    let disc =
        ql_math::scaled_math::hypot(drift, sigma * (rate + yield_rate + half_var * 0.5).sqrt());
    // Solve directly for p = β₁−1 and s = −β₂, rationalizing the small root.
    let positive_root = |b: T, c: T| {
        if b.val() >= 0. {
            c * 2. / (disc + b)
        } else {
            (disc - b) / sigma / sigma
        }
    };
    let p = positive_root(drift + half_var, yield_rate);
    let s = positive_root(half_var - drift, rate);
    let m = p + 1.;
    let entry = cost + rate * open;
    let exit = cost - rate * close;
    let perpetual = price / yield_rate - cost / rate;
    let (trigger, value) = if sigma.val() == 0. && drift.val() == 0. {
        (entry, perpetual.max_val(-close))
    } else if exit.val() <= 0. {
        // Even total suspension cannot save the closure cost.
        (entry + entry / s, perpetual)
    } else {
        // w = r/s remains well conditioned as r approaches zero.
        let w = if drift.val() <= half_var.val() {
            (disc + (half_var - drift)) * 0.5
        } else {
            half_var * m
        };
        let scaled = (open + close) * ((rate + w) / entry);
        let logarithmic = exit.val() < entry.val() * 0.5;
        let spread = if logarithmic {
            ql_math::scaled_math::log_ratio(entry, exit)
        } else {
            scaled
        };
        let h = mine_switch_width(p, s, spread, logarithmic);
        let high = if spread.val() == 0. || s.val().is_infinite() {
            entry
        } else {
            let y = s * h;
            entry * (decay_ratio(y) + (-y).exp() * (scaled / (y + h))) / decay_ratio(y + h)
        };
        let low = carried_price(high, -h);
        let v = if price.val() < low.val() {
            // Suspend immediately, retaining the right to reopen.
            if m.val().is_infinite() || price.val() == 0. {
                -close
            } else {
                let fraction = if s.val().is_infinite() {
                    T::one()
                } else {
                    (s + 1.) / (m + s)
                };
                let idle_at_high = (high - entry + entry / m) * fraction / yield_rate;
                carried_price(
                    idle_at_high,
                    m * ql_math::scaled_math::log_ratio(price, high),
                ) - close
            }
        } else if s.val().is_infinite() {
            perpetual
        } else {
            let (fraction, remaining) = if m.val().is_infinite() {
                (T::one(), T::zero())
            } else {
                (m / (m + s), T::one() / (w * m + rate))
            };
            // Combine the cost perpetuity and the suspension put before
            // dividing by r. Their separate values diverge as r approaches zero.
            let distance = ql_math::scaled_math::log_ratio(price, low);
            let exposure = s * distance;
            let until_close = if s.val() < 1. {
                distance * decay_ratio(exposure) / w
            } else {
                -(-exposure).exp_m1() / rate
            };
            let at_low = (close + low / (rate + w)) * fraction + cost * remaining;
            price / yield_rate - cost * until_close - carried_price(at_low, -exposure)
        };
        (high, v)
    };
    BrennanSchwartzMineHysteresisAnalytics {
        entry_fundamental_exponent_beta1: m,
        suspension_fundamental_exponent_beta2: -s,
        hysteresis_opening_trigger_ph: trigger,
        operating_mine_total_value: value,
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
    /// Annual convenience yield at the spot anchor and a zero short rate.
    pub baseline_convenience_yield_delta0: T,
    /// Log-spot sensitivity and risk-neutral mean reversion speed per year (nonnegative).
    pub spot_level_sensitivity_alpha_x: T,
    /// Sensitivity $\alpha_r$ of convenience yield to short interest rate $r_0$ (e.g., $0.30$).
    pub rate_sensitivity_alpha_r: T,
    /// Risk-free interest rate $r_0$ (e.g., $0.040$).
    pub risk_free_rate_r0: T,
    /// Spot diffusive volatility $\sigma_S > 0$ (e.g., $0.28$).
    pub spot_volatility_sigma_s: T,
    /// Market price of spot risk per square root year. Adds `lambda_s * sigma_s`
    /// to the physical spot drift relative to the risk-neutral drift.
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
    /// Annualized log ratio of physical expected terminal spot to futures price.
    pub annualized_futures_risk_premium: T,
}

/// Constant-rate specialization of Casassus & Collin-Dufresne (2005),
/// Eqs. 2–3 and 22–23. Annual yield is the baseline plus the log-spot
/// deviation times `alpha_x` and the short rate times `alpha_r`.
/// Risk-neutral spot drift is rate less yield. The market price of risk
/// enters only the physical expectation. Annualized fields use their
/// instantaneous limits at zero maturity.
pub fn evaluate_casassus_collin_dufresne_level_dependent_convenience_yield<T: Real>(
    spec: &CasassusCollinDufresneConvenienceYieldSpec<T>,
) -> CasassusCollinDufresneConvenienceYieldAnalytics<T> {
    let spot = spec.spot_price_s0;
    let k = spec.spot_level_sensitivity_alpha_x;
    let r = spec.risk_free_rate_r0;
    let sig = spec.spot_volatility_sigma_s;
    let t = spec.maturity_years_t;
    let rate_yield = spec.rate_sensitivity_alpha_r * r;
    let level_yield = k * ql_math::scaled_math::log_ratio(spot, spec.equilibrium_spot_anchor_s_bar);
    let delta_inst = spec.baseline_convenience_yield_delta0 + rate_yield + level_yield;
    let carry = (r - spec.baseline_convenience_yield_delta0) - rate_yield - level_yield;
    // Combine the log-spot Itô correction and lognormal convexity before
    // division by maturity. E(x) − E(2x) = E(x)(1 − exp(−x))/2.
    let x = k * t;
    let loading = decay_ratio(x);
    let growth = loading * carry + (loading * sig) * ((-x).exp_m1() * sig) * 0.25;
    let f_t = carried_price(spot, growth * t);
    let basis = -growth;
    let risk_prem = spec.market_price_of_risk_lambda_s * sig * loading;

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

/// One-factor Trolle–Schwartz projection at matched option and futures expiry.
/// Spot and carry share one shock with unit spot and unit/year carry loadings.
/// Use Black at expected integrated variance. The quoted future already embeds
/// carry, and variance volatility affects higher moments only. The reported
/// exposure holds the futures quote fixed and differentiates with respect to v₀.
pub fn evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity<T: Real>(
    spec: &TrolleSchwartzUnspannedStochasticVolatilitySpec<T>,
) -> TrolleSchwartzUnspannedStochasticVolatilityAnalytics<T> {
    let f0 = storage_quantity(spec.futures_price_f0);
    let ky = storage_quantity(spec.carry_decay_kappa_y);
    let kv = storage_quantity(spec.variance_mean_reversion_kappa_v);
    let v0 = storage_quantity(spec.initial_stochastic_variance_v0);
    let theta = storage_quantity(spec.long_run_variance_theta_v);
    let t = storage_quantity(spec.option_expiry_years_t);
    let x = ky * t;
    let z = kv * t;
    // Resolve variance decay near valuation and carry decay near delivery.
    let cut = |speed: f64| {
        if speed > 32. {
            (32. / speed).min(0.5)
        } else {
            0.
        }
    };
    let (a, b) = (cut(z.val()), 1. - cut(x.val()));
    let rule = ql_math::quadrature::gauss_legendre(32);
    let (mut average, mut sensitivity) = (T::zero(), T::zero());
    for (lo, hi) in [(0., a), (a, b), (b, 1.)] {
        if lo == hi {
            continue;
        }
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let u = lo + (hi - lo) * (node + 1.) * 0.5;
            let loading = T::one() + t * (1. - u) * decay_ratio(x * (1. - u));
            let weight = loading * loading * (w * (hi - lo) * 0.5);
            let decay = -z * u;
            let initial = weight * decay.exp();
            average += v0 * initial - theta * (weight * decay.exp_m1());
            sensitivity += initial;
        }
    }
    let sigma = average.sqrt();
    let root_t = t.sqrt();
    let d1 = sigma * root_t * 0.5;
    let call = f0 * (d1 * std::f64::consts::FRAC_1_SQRT_2).erf();
    let vega = if t.val() == 0. {
        T::zero()
    } else {
        f0 * d1.norm_pdf() * root_t * (sensitivity * 0.5 / sigma)
    };
    TrolleSchwartzUnspannedStochasticVolatilityAnalytics {
        spanned_futures_price: f0,
        integrated_unspanned_futures_variance: average * t,
        usv_effective_implied_volatility: sigma,
        usv_atm_futures_option_value: call,
        unspanned_variance_exposure_vega: vega,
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
    /// Magnitude of the subsequent reversal, in bps.
    pub subsequent_reversal_decay_bps: T,
    /// Net permanent financialization hedging price impact (in bps).
    pub net_permanent_hedging_price_impact_bps: T,
}

/// Pricing-date hedge scenario motivated by Henderson, Pearson & Wang (2015).
/// The impact slopes are scenario coefficients.
#[inline]
pub fn evaluate_henderson_pearson_wang_commodity_linked_note_hedging<T: Real>(
    spec: &HendersonPearsonWangClnHedgingSpec<T>,
) -> HendersonPearsonWangClnHedgingAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let fraction = |x: T| {
        if x.val() <= 1. {
            storage_quantity(x)
        } else {
            T::from_f64(f64::NAN)
        }
    };
    let n_cln = storage_quantity(spec.cln_issuance_notional_musd);
    let delta_n = fraction(spec.embedded_note_futures_delta);
    let m_depth = positive_quote(spec.futures_open_interest_depth_musd);
    let gamma_a = storage_quantity(spec.arbitrageur_risk_aversion_gamma);
    let sig_c = storage_quantity(spec.daily_commodity_volatility_sigma_c);
    let theta_rev = fraction(spec.post_pricing_reversal_fraction_theta);

    let q_share = ql_math::scaled_math::mul_ratio(delta_n, n_cln, m_depth);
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
/// *Journal of Finance* 50(1), 361–375) futures term-structure test of spot
/// commodity price mean reversion, using a log-OU scenario.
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
    let s = positive_quote(spec.spot_price);
    let level = positive_quote(spec.long_run_marginal_cost);
    let kappa = storage_quantity(spec.mean_reversion_speed);
    let sig = storage_quantity(spec.spot_volatility);
    let tau = storage_quantity(spec.maturity_years);

    let x = kappa * tau;
    let gap = ql_math::scaled_math::log_ratio(level, s);
    let convexity = sig * decay_ratio(x * 2.) * sig * 0.5;
    let basis_slope = kappa * decay_ratio(x) * gap + convexity;
    let elast = (-x).exp();
    let f_price = if x.val() < 0.5 {
        carried_price(s, basis_slope * tau)
    } else {
        carried_price(level, convexity * tau - elast * gap)
    };
    let sig_f = carried_price(sig, -x);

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
    /// Reserve value per barrel at the active-production trigger.
    pub reserve_waiting_option_value: T,
    /// Equilibrium futures price $F(t,\tau) = S_t e^{(r - \delta^*)\tau}$.
    pub equilibrium_futures_price: T,
    /// Volatility sensitivity of backwardation $\partial \delta^* / \partial \sigma_S > 0$.
    pub volatility_backwardation_sensitivity: T,
}

/// Infer the yield that places spot at the perpetual extraction trigger.
/// A finite implied yield requires spot above the extraction cost.
#[inline]
pub fn evaluate_litzenberger_rabinowitz_extraction_option_backwardation<T: Real>(
    spec: &LitzenbergerRabinowitzExtractionOptionSpec<T>,
) -> LitzenbergerRabinowitzExtractionOptionAnalytics<T> {
    let s = positive_quote(spec.spot_price);
    let cost = storage_quantity(spec.marginal_extraction_cost);
    let r = spec.risk_free_rate;
    let sig = storage_quantity(spec.spot_volatility);
    let waiting_opt = positive_quote(s - cost);

    // At indifference V(S) = S − K and β − 1 = K/(S − K).
    let d_delta_dsig = ql_math::scaled_math::mul_ratio(sig, cost, waiting_opt);
    let delta_star = r * (cost / s) + sig * d_delta_dsig * 0.5;
    let growth = storage_growth(s, r - delta_star, spec.maturity_years);
    let f_price = carried_price(s, growth);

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
    let spot = cfg.spot_price;
    let inv = positive_quote(cfg.reconstructed_world_inventory);
    let gamma = storage_quantity(cfg.scarcity_elasticity_gamma);
    let harvest = cfg.seasonal_harvest_amplitude;
    let tau = storage_quantity(cfg.maturity_years);

    let inv_scarcity = inv.pow(-gamma);
    let scarcity_shadow_convenience_yield =
        T::from_f64(0.038) * inv_scarcity + harvest * (T::one() + T::from_f64(0.35) * tau);
    let inventory_driven_spot_volatility = T::from_f64(0.14)
        * (T::one() + T::from_f64(0.28) * inv_scarcity + T::from_f64(0.45) * harvest.abs());
    let financing_storage_rate = T::from_f64(0.055);
    let net_carry = financing_storage_rate - scarcity_shadow_convenience_yield;
    let equilibrium_futures_price = carried_price(spot, storage_growth(spot, net_carry, tau));
    let backwardation_slope_bps =
        T::from_f64(10000.0) * (scarcity_shadow_convenience_yield - financing_storage_rate);

    GemanNguyenInventoryForwardCurveReport {
        scarcity_shadow_convenience_yield,
        inventory_driven_spot_volatility,
        equilibrium_futures_price,
        backwardation_slope_bps,
    }
}

/// Log-basis version of the Fama–French (1987) storage and forecast split.
/// Supply continuously compounded carry and warehousing costs over the
/// same horizon as the basis. The forecast regression has zero intercept.
///
/// Reference: Fama, E. F. & French, K. R. (1987), *"Commodity Futures Prices: Some
/// Evidence on Forecast Power, Premiums, and the Theory of Storage"*, *Journal of Business* 60(1), 55–73.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchCommodityStorageBasisConfig<T> {
    /// Log futures-spot basis $\ln(F_{t,T} / S_t)$.
    pub log_futures_spot_basis: T,
    /// Risk-free interest rate over contract horizon $R_{t,T}$.
    pub interest_rate_carry: T,
    /// Nonnegative physical marginal warehousing cost over the horizon.
    pub physical_warehousing_cost: T,
    /// Forecast slope on the log basis, from zero to one inclusive.
    pub spot_forecast_slope_beta: T,
    /// Retained for compatibility. A scarcity index alone cannot determine return variances.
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
    /// NaN because neither spot nor futures return variance is supplied.
    pub spot_to_futures_variance_ratio: T,
}

/// Evaluates the Fama–French (1987) commodity basis forecast power and theory of storage split.
#[inline(always)]
pub fn evaluate_fama_french_commodity_basis_storage_split<T: Real>(
    cfg: &FamaFrenchCommodityStorageBasisConfig<T>,
) -> FamaFrenchCommodityStorageBasisReport<T> {
    let basis = cfg.log_futures_spot_basis;
    let warehouse = storage_quantity(cfg.physical_warehousing_cost);
    let beta = cfg.spot_forecast_slope_beta;
    let beta = if beta.val() <= 1. {
        storage_quantity(beta)
    } else {
        T::from_f64(f64::NAN)
    };

    // The long futures premium is E[log S_T] − log F, so appreciation
    // less premium equals the original log basis.
    let marginal_convenience_yield_bps =
        net_storage_rate(cfg.interest_rate_carry, warehouse, basis) * 10_000.;
    let predicted_spot_appreciation_bps = beta * basis * 10_000.;
    let expected_futures_risk_premium_bps = (beta - T::one()) * basis * 10_000.;

    FamaFrenchCommodityStorageBasisReport {
        marginal_convenience_yield_bps,
        predicted_spot_appreciation_bps,
        expected_futures_risk_premium_bps,
        spot_to_futures_variance_ratio: T::from_f64(f64::NAN),
    }
}

/// Hump-shaped oil volatility after Chiarella, Kang, Nikitopoulos & Tô
/// (2013, *Energy Economics* 40, 989–1000), with an added long-run floor.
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
    /// Peak maturity, zero for a declining curve or infinity for an unattained supremum.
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
    let s0 = storage_quantity(cfg.short_spot_volatility_sigma0);
    let s1 = storage_quantity(cfg.hump_amplitude_sigma1);
    let s_inf = storage_quantity(cfg.long_run_volatility_floor);
    let kap = storage_quantity(cfg.reversion_decay_kappa);
    let tau = storage_quantity(cfg.futures_maturity_years);
    let peak = if [s0, s1, s_inf, kap].iter().any(|v| v.val().is_nan()) {
        S::from_f64(f64::NAN)
    } else if s1.val() == 0. {
        if kap.val() > 0. && s_inf.val() > s0.val() {
            S::from_f64(f64::INFINITY)
        } else {
            S::zero()
        }
    } else if kap.val() == 0. {
        S::from_f64(f64::INFINITY)
    } else {
        (S::one() / kap - (s0 - s_inf) / s1).max_val(S::zero())
    };
    let curve = |u: S| {
        let exponent = -kap * u;
        let wedge = s1 * carried_price(u, exponent);
        (
            carried_price(s0, exponent) - s_inf * exponent.exp_m1() + wedge,
            wedge,
        )
    };
    let (instant, wedge) = curve(tau);
    let mut rms = S::zero();
    integrate_loadings((kap * tau).val(), 1., |u, weight| {
        rms = ql_math::scaled_math::hypot(rms, curve(tau * u).0 * weight.sqrt());
    });
    ChiarellaKangNikitopoulosHumpVolReport {
        instantaneous_futures_volatility: instant,
        hump_peak_maturity_years: peak,
        hump_volatility_wedge: wedge,
        integrated_black_option_volatility: rms,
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
    /// Risk-neutral arithmetic drift of the equilibrium price (e.g. 0.025).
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
    /// Implied annualized roll yield `(S_0 - F(0, T)) / (T * S_0)` in %, undefined at zero spot.
    pub implied_roll_yield_pct: S,
}

/// Arithmetic mean reversion dS = α(L−S)dt + σₛ S dW, with E[L(t)] = L₀ exp(μt).
/// The 0.75-year scenario uses independent shocks and σₗ = 0.16 + 0.15 σₛ.
#[inline]
pub fn evaluate_pilipovic_two_factor_energy_forward<S: Real>(
    spec: &PilipovicTwoFactorEnergySpec<S>,
) -> PilipovicTwoFactorEnergyMetrics<S> {
    let s0 = storage_quantity(spec.spot_price);
    let l0 = storage_quantity(spec.equilibrium_long_term_price);
    let sig_s = storage_quantity(spec.spot_volatility);
    let a = storage_quantity(spec.spot_mean_reversion_speed) * 0.75;
    let b = spec.risk_neutral_equilibrium_drift * 0.75;
    let transient = carried_price(s0 - l0, -a);
    let short = carried_price(s0, -a);
    // Factor out the larger exponential, including the removable μ = −α case.
    let z = a + b;
    let (shift, gap) = if z.val() >= 0. { (b, z) } else { (-a, -z) };
    let equilibrium = carried_price(l0 * (a * decay_ratio(gap)), shift);
    let fwd_price = short + equilibrium;
    let sig_l = sig_s * 0.15 + 0.16;
    let fwd_vol = ql_math::scaled_math::hypot(
        sig_s * (short / fwd_price),
        sig_l * (equilibrium / fwd_price),
    );
    // At small drift, integrate the change in equilibrium from its initial
    // level. The roll can be nonzero even when F rounds to spot.
    let roll = if b.val().abs() <= 0.5 {
        (s0 - l0) * -(-a).exp_m1() - l0 * b * (a * exponential_b(-b, z, 1.))
    } else {
        s0 * -(-a).exp_m1() - equilibrium
    };
    let roll_yield_pct = roll / positive_quote(s0) * (100. / 0.75);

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

/// Independent Gaussian factors at 1.5 years with zero risk-neutral log drift.
/// The price integrates factor variances. Return volatility and its shares are instantaneous.
#[inline]
pub fn evaluate_cortazar_naranjo_multifactor_oil_futures<S: Real>(
    spec: &CortazarNaranjoGaussianOilSpec<S>,
) -> CortazarNaranjoGaussianOilMetrics<S> {
    let x = storage_quantity(spec.short_factor_reversion_kappa2) * 1.5;
    let y = S::from_f64(0.55 * 1.5);
    let sig1 = storage_quantity(spec.long_factor_volatility_sigma1);
    let transient = carried_price(spec.short_term_scarcity_factor_xi2, -x)
        + carried_price(spec.medium_term_curvature_factor_xi3, -y);
    let sig2 = S::from_f64(0.36);
    let sig3 = S::from_f64(0.18);
    let instant = ql_math::scaled_math::hypot(
        sig1,
        ql_math::scaled_math::hypot(sig2 * (-x).exp(), sig3 * (-y).exp()),
    );
    let variance =
        (sig1 * sig1 + sig2 * sig2 * decay_ratio(x * 2.) + sig3 * sig3 * decay_ratio(y * 2.)) * 1.5;
    let share = sig1 / instant;
    CortazarNaranjoGaussianOilMetrics {
        oil_futures_price: (spec.long_term_log_price_xi1 + transient + variance * 0.5).exp(),
        transient_curve_slope_factor: transient,
        futures_return_volatility: instant,
        long_term_variance_share: share * share,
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
    /// Log futures-to-forward convexity, ln(F_fut / F_fwd) in basis points.
    pub futures_forward_convexity_bps: S,
    /// European call option price on the commodity futures contract.
    pub futures_call_option_price: S,
}

/// Evaluates the Miltersen & Schwartz (1998) stochastic convenience-yield and interest-rate futures option.
#[inline]
pub fn evaluate_miltersen_schwartz_convenience_futures_option<S: Real>(
    spec: &MiltersenSchwartzFuturesOptionSpec<S>,
) -> MiltersenSchwartzFuturesOptionMetrics<S> {
    let t = spec.option_expiry.max_val(S::zero());
    let tf = spec.futures_maturity.max_val(t);
    let e = YieldLoading::new(spec.convenience_mean_reversion, t, tf);
    let f = YieldLoading::new(spec.rate_mean_reversion, t, tf);
    let bond = YieldLoading::new(spec.rate_mean_reversion, t, t);
    let product = integrated_b_product(e.x, f.x, 1.);
    let centered = product - decay_moment2(e.x) * decay_moment2(f.x);

    // Time-averaged variance of (sigma_s, -sigma_e B_e, sigma_f B_f).
    let unit = vol_unit([
        spec.spot_volatility,
        spec.convenience_yield_volatility,
        spec.interest_rate_volatility,
    ]);
    let s = in_units(spec.spot_volatility, unit);
    let se = in_units(spec.convenience_yield_volatility, unit);
    let sf = in_units(spec.interest_rate_volatility, unit);
    let a = se * e.mean;
    let b = sf * f.mean;
    let rho = spec.corr_convenience_rate;
    let u = spec.corr_spot_convenience;
    let v = spec.corr_spot_rate;
    let along_spot = s - u * a + v * b;
    let residual = (S::one() - u) * (S::one() + u) * a * a
        + (S::one() - v) * (S::one() + v) * b * b
        - (rho - u * v) * a * b * 2.;
    let dispersion =
        e.dispersion(se) + f.dispersion(sf) - rho * (se * e.scale) * (sf * f.scale) * centered * 2.;
    let mut variance = along_spot * along_spot + residual + dispersion;

    // Discounting to option expiry tilts the futures law by the bond loading.
    let mut convexity = t
        * sf
        * (bond.mean * (v * s - rho * a + b) - rho * se * e.scale * bond.scale * centered
            + sf * f.scale
                * t
                * (integrated_decay_square(f.x) - decay_moment2(f.x) * decay_moment2(f.x)));
    if variance.val() <= 1e-8 * (a.val() * a.val() + b.val() * b.val())
        && (a.val() != 0. || b.val() != 0.)
    {
        // Near a full hedge integrate the signed difference itself. Evaluate
        // B_f-B_e as a divided difference even at equal mean reversions.
        let (ke, kf) = (spec.convenience_mean_reversion, spec.rate_mean_reversion);
        let (low, high) = if ke.val() <= kf.val() {
            (ke, kf)
        } else {
            (kf, ke)
        };
        variance = S::zero();
        convexity = S::zero();
        integrate_loadings(low.val() * t.val(), 1., |fraction, weight| {
            let rem = t * fraction;
            let tau = (tf - t) + rem;
            let be = tau * decay_ratio(ke * tau);
            let diff = (ke - kf) * tau * tau * exponential_b(low * tau, (high - low) * tau, 1.);
            let signed = (sf - rho * se) * be + sf * diff + v * s;
            let cost = se * be;
            let perp = (S::one() - v) * (S::one() + v) * s * s
                + (S::one() - rho) * (S::one() + rho) * cost * cost
                - (u - v * rho) * s * cost * 2.;
            variance += (signed * signed + perp) * weight;
            convexity += t * sf * rem * decay_ratio(kf * rem) * signed * weight;
        });
    }
    let variance = variance.max_val(S::zero());
    let eff_vol = variance.sqrt() * unit;
    let int_var = variance * t * unit * unit;
    let conv_adj = convexity * unit * unit;
    let forward = spec.futures_price * (-conv_adj).exp();
    let call_val = black76_price(
        forward,
        spec.option_strike,
        eff_vol,
        t,
        (-spec.discount_rate * t).exp(),
        true,
    );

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
    /// Normalized aggregate inventory-to-consumption ratio $I_t / I^* \ge 0$.
    pub normalized_inventory_ratio: S,
    /// Physical warehouse cost rate $c_{\text{store}} \ge 0$ (annualized).
    pub physical_storage_cost_rate: S,
    /// Convenience yield scarcity asymptote $\psi_{\text{scarcity}} \ge 0$.
    pub scarcity_convenience_scale: S,
    /// Working curve steepness exponent $\alpha_{\text{work}} \ge 0$.
    pub working_curve_steepness: S,
    /// Annual continuously compounded financing rate.
    pub risk_free_rate: S,
    /// Futures maturity $T \ge 0$ (years).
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

/// Kaldor–Working scenario with exponential inventory decay. All rates
/// are annual decimals and the basis is in percentage points.
#[inline]
pub fn evaluate_kaldor_working_storage_curve_convenience_yield<S: Real>(
    spec: &KaldorWorkingStorageCurveSpec<S>,
) -> KaldorWorkingStorageCurveMetrics<S> {
    let inv = storage_quantity(spec.normalized_inventory_ratio);
    let decay = storage_quantity(spec.working_curve_steepness);
    let scale = storage_quantity(spec.scarcity_convenience_scale);
    let conv_yield = carried_price(scale, -decay * inv);
    let cost = storage_quantity(spec.physical_storage_cost_rate);
    let net_storage = net_storage_rate(spec.risk_free_rate, cost, conv_yield);
    let growth = storage_growth(spec.spot_price, net_storage, spec.maturity_years);

    KaldorWorkingStorageCurveMetrics {
        marginal_convenience_yield: conv_yield,
        working_net_storage_rate: net_storage,
        equilibrium_futures_price: carried_price(spec.spot_price, growth),
        futures_basis_pct: growth.exp_m1() * 100.,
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
    /// Normalized aggregate inventory level $I \ge 0$.
    pub inventory_level: S,
    /// Marginal physical storage cost slope $w_1 \ge 0$ (with fixed base outlay $w_0 = 0.02$).
    pub physical_storage_cost_slope: S,
    /// Inventory holder risk-aversion coefficient $\gamma_{\text{risk}} \ge 0$.
    pub inventory_risk_aversion: S,
    /// Spot price volatility $\sigma_S \ge 0$.
    pub spot_volatility: S,
    /// Scarcity convenience yield decay rate $\beta_I \ge 0$ (with $c_{\max} = 0.18$).
    pub convenience_decay_rate: S,
    /// Futures contract maturity $T$ (years with risk-free rate $r_f = 0.035$).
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

/// Brennan-style scenario with an inventory risk charge of `gamma * sigma² * I`.
/// All rates are annual decimals. Storage starts at 2%, funding is 3.5% and
/// the annual convenience yield starts at 18% with exponential inventory decay.
#[inline]
pub fn evaluate_brennan_supply_of_storage_convenience_yield<S: Real>(
    spec: &BrennanSupplyOfStorageSpec<S>,
) -> BrennanSupplyOfStorageMetrics<S> {
    let inv = storage_quantity(spec.inventory_level);
    let slope = storage_quantity(spec.physical_storage_cost_slope);
    let gamma = storage_quantity(spec.inventory_risk_aversion);
    let sigma = storage_quantity(spec.spot_volatility);
    let decay = storage_quantity(spec.convenience_decay_rate);
    let outlay_risk = S::from_f64(0.02) + (slope + gamma * sigma * sigma) * inv;
    let conv_yield = (-decay * inv).exp() * 0.18;
    let net_cost = outlay_risk + 0.035 - conv_yield;
    let growth = storage_growth(spec.spot_price, net_cost, spec.maturity_years);
    let f_eq = carried_price(spec.spot_price, growth);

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
    /// Commercial inventory stock level $I \ge 0$.
    pub commercial_inventory: S,
    /// Marginal convenience-yield scale parameter $\alpha_{\text{conv}} \ge 0$.
    pub convenience_scale_alpha: S,
    /// Marginal physical storage cost slope $c_1 \ge 0$ (with fixed cost $c_0 = 0.02$).
    pub storage_cost_slope: S,
    /// Speculator risk-bearing aversion $\gamma_{\text{spec}} \ge 0$ on unhedged stocks.
    pub speculator_risk_aversion: S,
    /// Spot price volatility $\sigma_S \ge 0$.
    pub spot_volatility: S,
    /// Futures maturity $T$ (years with risk-free rate $r_f = 0.035$).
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

/// Telser-style scenario with 35% unhedged inventory, a 2% storage intercept
/// and 3.5% funding. Annual basis equals funding plus storage less convenience
/// yield and the speculative premium `0.35 * gamma * sigma² * I`.
#[inline]
pub fn evaluate_telser_futures_trading_storage_equilibrium<S: Real>(
    spec: &TelserStorageFuturesEquilibriumSpec<S>,
) -> TelserStorageFuturesEquilibriumMetrics<S> {
    let inv = storage_quantity(spec.commercial_inventory);
    let alpha = storage_quantity(spec.convenience_scale_alpha);
    let slope = storage_quantity(spec.storage_cost_slope);
    let gamma = storage_quantity(spec.speculator_risk_aversion);
    let sigma = storage_quantity(spec.spot_volatility);
    let c_phys = slope * inv + 0.02;
    let y_conv = alpha / (inv + 0.25);
    let pi_spec = gamma * sigma * sigma * 0.35 * inv;
    let basis_rate = c_phys + 0.035 - y_conv - pi_spec;
    let growth = storage_growth(spec.spot_price, basis_rate, spec.maturity_years);
    let f_eq = carried_price(spec.spot_price, growth);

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
/// in crude oil price backwardations," *Energy Economics* 23(5), 533–548.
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
    let p_t = spec.spot_oil_price;
    let inv = positive_quote(spec.normalized_inventory_ratio);
    let sig_p = storage_quantity(spec.oil_price_volatility);
    let c_st = storage_quantity(spec.marginal_storage_cost_rate);

    let psi_ops = S::from_f64(0.055) / inv / inv;
    let psi_vol = S::from_f64(0.42) * sig_p * sig_p / inv;
    let psi_tot = psi_ops + psi_vol;
    let f_t = carried_price(
        p_t,
        storage_growth(p_t, c_st - psi_tot, spec.maturity_years),
    );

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

/// Aggregate inventory and hedging-pressure scenario. Frechette & Fackler
/// (1999) also consider the location of stocks, which is absent here.
#[inline]
pub fn evaluate_frechette_fackler_hedging_carry_backwardation<S: Real>(
    spec: &FrechetteFacklerBackwardationSpec<S>,
) -> FrechetteFacklerBackwardationMetrics<S> {
    let s0 = spec.spot_price;
    let carry = spec.full_carry_cost_rate;
    let stu = positive_quote(spec.stock_to_use_ratio);
    let h_short = spec.net_short_hedging_pressure;
    let t = storage_quantity(spec.maturity_years);

    let y_conv = (S::from_f64(0.015) + S::from_f64(0.002) / stu) / stu;
    let pi_hedge = S::from_f64(0.085) * h_short * decay_ratio(t * 1.5);
    let net_back = net_storage_rate(y_conv, pi_hedge, carry);
    let f_price = carried_price(s0, storage_growth(s0, -net_back, t));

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
    /// Current commercial inventory-to-consumption ratio $I_t / C_t \ge 0$.
    pub commercial_inventory_ratio: S,
    /// Annual physical storage cost plus interest, in decimal rates.
    pub full_physical_carry_rate: S,
    /// Working convenience-yield scarcity curvature parameter $\alpha_{\text{Work}} \ge 0$.
    pub working_scarcity_curvature: S,
    /// Calendar spread horizon $\Delta T \ge 0$ (years).
    pub calendar_spread_horizon_years: S,
}

/// Output metrics for [`evaluate_working_supply_of_storage_negative_cost_carry_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkingSupplyOfStorageMetrics<S: Real> {
    /// Marginal convenience yield implied by the Working curve $y_{\text{conv}}(I_t/C_t)$.
    pub marginal_convenience_yield: S,
    /// Fractional spread `(F - S) / S`, negative in backwardation.
    pub working_price_of_storage_pct: S,
    /// Equilibrium futures price $F_{0,\Delta T}$ along the Working storage curve.
    pub equilibrium_futures_price: S,
    /// Slope of the Working supply-of-storage curve $\partial(\text{Spread})/\partial(I_t/C_t) > 0$.
    pub storage_supply_curve_slope: S,
}

/// Working-style scenario with the annual convenience yield
/// `alpha * exp(-4.5 * I) + 0.015 / (I + 0.08)`. The slope refers to
/// the fractional spread, including the exponential carry factor.
#[inline]
pub fn evaluate_working_supply_of_storage_negative_cost_carry_curve<S: Real>(
    spec: &WorkingSupplyOfStorageSpec<S>,
) -> WorkingSupplyOfStorageMetrics<S> {
    let inv = storage_quantity(spec.commercial_inventory_ratio);
    let alpha = storage_quantity(spec.working_scarcity_curvature);
    let dt = spec.calendar_spread_horizon_years;
    let exponential = carried_price(alpha, inv * -4.5);
    let shifted = inv + 0.08;
    let hyperbolic = S::from_f64(0.015) / shifted;
    let conv_yield = exponential + hyperbolic;
    let net_carry = spec.full_physical_carry_rate - conv_yield;
    let growth = storage_growth(spec.spot_commodity_price, net_carry, dt);
    let f_eq = carried_price(spec.spot_commodity_price, growth);
    let price_of_storage_pct = growth.exp_m1();
    let curve_slope = carried_price(dt * (exponential * 4.5 + hyperbolic / shifted), growth);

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
    /// Signed excess market return, in decimal units.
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
    /// Idiosyncratic share of futures variance, between zero and one inclusive.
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
    let sig_c = storage_quantity(spec.commodity_standalone_volatility);
    let sig_m = positive_quote(spec.market_portfolio_volatility);
    let rho = spec.commodity_market_correlation;
    let rho = if rho.val().abs() <= 1. && rho.all_lanes_finite() {
        rho
    } else {
        S::from_f64(f64::NAN)
    };
    let erp = spec.market_excess_return;
    let h_imb = spec.residual_hedging_imbalance;

    let systematic_futures_capm_beta = ql_math::scaled_math::mul_ratio(rho, sig_c, sig_m);
    let systematic_capm_risk_premium_pct = systematic_futures_capm_beta * erp * S::from_f64(100.0);
    let idiosyncratic_variance_share = (S::one() - rho) * (S::one() + rho);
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
