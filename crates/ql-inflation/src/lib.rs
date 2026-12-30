use ql_ad::{Real, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::{decay_moment2, decay_ratio, exponential_b, integrated_b_product};
use ql_time::Date;
use ql_vol::{bachelier_price, black76_price};
use thiserror::Error;

pub mod spline_seasonality_lpi;
pub use spline_seasonality_lpi::*;

pub mod dated_seasonality;
pub use dated_seasonality::*;

pub mod dated_index;
pub use dated_index::*;

pub mod dated_zciis;
pub use dated_zciis::*;

pub mod dated_yoy_index;
pub use dated_yoy_index::*;
pub mod monthly_zero_curve;
pub use dated_zciis::ZciisSide as InflationSwapSide;
pub use monthly_zero_curve::*;

pub mod dated_yoy_swap;
pub use dated_yoy_swap::*;

pub mod monthly_yoy_curve;
pub use monthly_yoy_curve::*;

pub mod dated_yoy_capfloor;
pub use dated_yoy_capfloor::*;
pub mod dated_yoy_calibration;
pub use dated_yoy_calibration::*;

pub mod yoy_optionlet_stripper;
pub use yoy_optionlet_stripper::*;

pub mod cpi_premium_surface;
pub use cpi_premium_surface::*;

pub mod dated_cpi_option;
pub use dated_cpi_option::*;

pub mod dated_forward_cpi_option;
pub use dated_forward_cpi_option::*;

pub mod dated_cpi_coupon;
pub use dated_cpi_coupon::*;

pub mod cpi_vol_surface;
pub use cpi_vol_surface::*;

pub mod dodgson_kainth;
pub use dodgson_kainth::*;

pub mod dated_jy3f;
pub use dated_jy3f::*;

pub mod sv_jy_inflation;
pub use sv_jy_inflation::*;

pub type ZeroInflationFixings = MonthlyCpiHistory;
pub type MonthlyZeroInflationCurve<T = f64> = MonthlyZeroCurve<T>;

/// Calibration internals shared with the CPI linker helpers in ql-fixed-income.
#[doc(hidden)]
pub mod curve_calibration {
    use nalgebra::DMatrix;
    use ql_ad::{Dual, Real, TapeScope};
    use ql_curves::YieldTermStructure;
    use ql_time::Date;

    // A zero pricing residual is not evidence that every market quote identifies
    // a node. Roundoff can leave a nonzero LU pivot in a rank-deficient system.
    pub fn quote_lu(
        j: DMatrix<f64>,
    ) -> Option<nalgebra::FullPivLU<f64, nalgebra::Dyn, nalgebra::Dyn>> {
        if j.nrows() == 0 || !j.is_square() || !j.iter().all(|x| x.is_finite()) {
            return None;
        }
        let tol = f64::EPSILON * (j.nrows() as f64) * j.amax();
        let lu = j.full_piv_lu();
        let u = lu.u();
        (u.iter().all(|p| p.is_finite()) && u.diagonal().iter().all(|p| p.abs() > tol))
            .then_some(lu)
    }

    pub struct PrimalYieldCurve<'a, T: Real, D: YieldTermStructure<T> + ?Sized>(
        &'a D,
        std::marker::PhantomData<T>,
    );

    impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized> PrimalYieldCurve<'a, T, D> {
        pub fn new(inner: &'a D) -> Self {
            Self(inner, std::marker::PhantomData)
        }
    }

    impl<T: Real, D: YieldTermStructure<T> + ?Sized> YieldTermStructure<f64>
        for PrimalYieldCurve<'_, T, D>
    {
        fn reference_date(&self) -> Date {
            self.0.reference_date()
        }
        fn discount_factor(&self, t: f64) -> f64 {
            TapeScope::probe(|| self.0.discount_factor(t).val())
        }
        fn zero_rate(&self, t: f64) -> f64 {
            TapeScope::probe(|| self.0.zero_rate(t).val())
        }
        fn instantaneous_forward(&self, t: f64) -> f64 {
            TapeScope::probe(|| self.0.instantaneous_forward(t).val())
        }
    }

    fn valid_system(knots: &[f64], sensitivity: &DMatrix<f64>) -> bool {
        !knots.is_empty()
            && sensitivity.shape() == (knots.len(), knots.len())
            && knots
                .iter()
                .chain(sensitivity.iter())
                .all(|x| x.is_finite())
    }

    pub fn project_quote_seeds<const N: usize>(
        pillar_vals: &[f64],
        quote_sensitivity: &DMatrix<f64>,
        quotes: &[[f64; N]],
    ) -> Option<Vec<Dual<N>>> {
        let n = pillar_vals.len();
        if quotes.len() != n
            || !valid_system(pillar_vals, quote_sensitivity)
            || quotes.iter().flatten().any(|x| !x.is_finite())
        {
            return None;
        }
        pillar_vals
            .iter()
            .enumerate()
            .map(|(row, &val)| {
                let knot = Dual {
                    val,
                    d: std::array::from_fn(|k| {
                        (0..n).fold(0.0, |x, col| {
                            quote_sensitivity[(row, col)].mul_add(quotes[col][k], x)
                        })
                    }),
                };
                knot.all_lanes_finite().then_some(knot)
            })
            .collect()
    }

    /// Lift a solved square system. The residual callback returns the signed
    /// error and absolute tolerance. Its errors must be independent of the tape.
    pub fn lift_multivariate_ift_knots<T: Real, C, E>(
        primal_knots: &[f64],
        quote_sensitivity: &DMatrix<f64>,
        invalid_err: impl Fn() -> E,
        build: impl Fn(&[T]) -> Result<C, E>,
        residual_at: impl Fn(&C, usize) -> Result<(T, f64), E>,
    ) -> Result<C, E> {
        TapeScope::rollback_on_err(|| {
            if !valid_system(primal_knots, quote_sensitivity) {
                return Err(invalid_err());
            }
            let checked_residual = |curve: &C, i| {
                let (diff, tol) = residual_at(curve, i)?;
                if !diff.all_lanes_finite() || !tol.is_finite() || tol < 0. {
                    return Err(invalid_err());
                }
                Ok((diff, diff.val().abs() <= tol))
            };
            let n = primal_knots.len();
            let mut solved: Vec<T> = primal_knots.iter().map(|&v| T::from_f64(v)).collect();
            // Validate scalar fits once. Active fixed-Jacobian lifts need one pass per order.
            for _ in 0..T::derivative_order().max(1) {
                let c = build(&solved)?;
                let mut centered = Vec::with_capacity(n);
                let mut active = T::needs_second_order();
                let mut primal_ok = true;
                for i in 0..n {
                    let (diff, fits) = checked_residual(&c, i)?;
                    primal_ok &= fits;
                    let delta = diff - T::from_f64(diff.val());
                    active |= delta.has_nonzero_derivative_lanes();
                    centered.push(delta);
                }
                if !active {
                    if !primal_ok {
                        return Err(invalid_err());
                    }
                    return Ok(c);
                }
                for row in 0..n {
                    let mut step = T::zero();
                    for col in 0..n {
                        step =
                            centered[col].mul_add(T::from_f64(quote_sensitivity[(row, col)]), step);
                    }
                    solved[row] -= step;
                    if !solved[row].all_lanes_finite() {
                        return Err(invalid_err());
                    }
                }
            }
            let out = build(&solved)?;
            TapeScope::probe(|| {
                for i in 0..n {
                    if !checked_residual(&out, i)?.1 {
                        return Err(invalid_err());
                    }
                }
                Ok(())
            })?;
            Ok(out)
        })
    }
}
use curve_calibration::{
    PrimalYieldCurve, lift_multivariate_ift_knots, project_quote_seeds, quote_lu,
};

#[derive(Clone, Debug)]
pub struct CochraneFiscalTheoryPriceLevelSpec<T: Real = f64> {
    pub debt_maturities_years: Vec<T>,
    pub nominal_debt_face_values: Vec<T>,
    pub nominal_zero_yields: Vec<T>,
    pub real_zero_yields: Vec<T>,
    pub primary_real_surpluses: Vec<T>,
    pub terminal_surplus_growth_rate: T,
    pub fiscal_surplus_shock_fraction: T,
    pub expected_future_inflation_rise: T,
    pub inflation_risk_beta: T,
    pub inflation_volatility: T,
    pub tips_liquidity_spread: T,
}

#[derive(Clone, Copy, Debug)]
pub struct CochraneFiscalTheoryPriceLevelReport<T: Real = f64> {
    pub nominal_debt_market_value: T,
    pub real_surplus_present_value: T,
    pub equilibrium_price_level_p0: T,
    pub fiscal_valuation_identity_error: T,
    pub debt_portfolio_duration_years: T,
    pub short_debt_immediate_inflation_jump: T,
    pub long_debt_smoothed_inflation_jump: T,
    pub maturity_structure_shock_absorption_ratio: T,
    pub model_breakeven_inflation_10y: T,
    pub inflation_risk_premium_10y: T,
}

fn pow_usize<T: Real>(mut base: T, mut exp: usize) -> T {
    let mut result = T::one();
    while exp > 0 {
        if exp & 1 != 0 {
            result *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    result
}

pub fn evaluate_cochrane_ftpl_and_maturity_inflation_smoothing<T: Real>(
    s: &CochraneFiscalTheoryPriceLevelSpec<T>,
) -> CochraneFiscalTheoryPriceLevelReport<T> {
    let mut v = T::zero();
    let mut dur_num = T::zero();
    let mut debt_change = T::zero();
    for i in 0..s.debt_maturities_years.len() {
        let tau = s.debt_maturities_years[i];
        let b = *s.nominal_debt_face_values.get(i).unwrap_or(&T::zero());
        let y = *s.nominal_zero_yields.get(i).unwrap_or(&T::zero());
        let pv = b * (-y * tau).exp();
        v += pv;
        dur_num += tau * pv;
        let move_log = -s.expected_future_inflation_rise * tau;
        debt_change += if move_log.val().abs() <= 0.5 {
            pv * move_log.exp_m1()
        } else {
            b * (-(y + s.expected_future_inflation_rise) * tau).exp() - pv
        };
    }
    let h = s.primary_real_surpluses.len();
    let mut pv_s = T::zero();
    for (i, &sur) in s.primary_real_surpluses.iter().enumerate() {
        let r = *s.real_zero_yields.get(i).unwrap_or(&T::zero());
        pv_s += sur / pow_usize(T::one() + r, i + 1);
    }
    if h > 0 {
        let r = *s.real_zero_yields.get(h - 1).unwrap_or(&T::zero());
        let den = (r - s.terminal_surplus_growth_rate).max_val(T::from_f64(1e-4));
        let sh = s.primary_real_surpluses[h - 1];
        pv_s +=
            sh * (T::one() + s.terminal_surplus_growth_rate) / (den * pow_usize(T::one() + r, h));
    }
    // Keep the legacy fallback only for nonpositive bases. A change of
    // currency units cannot change the price level or debt duration.
    let base = |x: T| if x.val() > 0. { x } else { T::from_f64(1e-16) };
    let p0 = v / base(pv_s);
    let err = (p0 * pv_s - v).abs();
    let shock = s.fiscal_surplus_shock_fraction;
    let one_plus_shock = T::one() + shock;
    let debt_return = debt_change / v;
    let short = -shock / one_plus_shock;
    let long = (debt_return - shock) / one_plus_shock;
    let ratio = if shock.val() == 0. || one_plus_shock.val() == 0. {
        T::one() - long / short
    } else {
        debt_return / shock
    };
    let irp =
        T::from_f64(10.0) * s.inflation_risk_beta * s.inflation_volatility * s.inflation_volatility;
    let yn = *s.nominal_zero_yields.last().unwrap_or(&T::zero());
    let yr = *s.real_zero_yields.last().unwrap_or(&T::zero());
    CochraneFiscalTheoryPriceLevelReport {
        nominal_debt_market_value: v,
        real_surplus_present_value: pv_s,
        equilibrium_price_level_p0: p0,
        fiscal_valuation_identity_error: err,
        debt_portfolio_duration_years: dur_num / base(v),
        short_debt_immediate_inflation_jump: short,
        long_debt_smoothed_inflation_jump: long,
        maturity_structure_shock_absorption_ratio: ratio,
        model_breakeven_inflation_10y: yn - yr + irp - s.tips_liquidity_spread,
        inflation_risk_premium_10y: irp,
    }
}

#[derive(Debug, Error, Clone, Copy)]
pub enum InflationError {
    #[error("invalid seasonality factors")]
    InvalidSeasonality,
    #[error("invalid inflation curve")]
    InvalidCurve,
}

#[derive(Clone, Debug)]
pub struct BrigoMercurioInflationMarketModelSpec<T: Real = f64> {
    pub notional: T,
    pub base_cpi: T,
    pub payment_times: Vec<T>,
    pub forward_cpis: Vec<T>,
    pub nominal_forward_rates: Vec<T>,
    pub nominal_discount_factors: Vec<T>,
    pub forward_cpi_vols: Vec<T>,
    pub nominal_forward_vols: Vec<T>,
    pub inter_maturity_cpi_corr: T,
    pub nominal_cpi_corr: T,
    pub lpi_floor: T,
    pub lpi_cap: T,
    pub fixed_swap_rate: T,
}
#[derive(Clone, Debug)]
pub struct BrigoMercurioInflationMarketModelReport<T: Real = f64> {
    pub unadjusted_yoy_forwards: Vec<T>,
    pub convexity_adjusted_yoy_forwards: Vec<T>,
    pub total_yoy_convexity_adjustment_bps: T,
    pub yoy_effective_total_vols: Vec<T>,
    pub fimm_lpi_expected_rates: Vec<T>,
    pub unadjusted_lpi_swap_npv: T,
    pub fimm_convexity_adjusted_lpi_swap_npv: T,
    pub compounded_lpi_pension_terminal_index: T,
}

// Replicate a clipped rate from the OTM sides. This avoids subtracting
// a large intrinsic payoff and preserves a locked floor equal to the cap.
fn limited_rate<T: Real>(f: T, floor: T, cap: T, option: impl Fn(T, bool) -> T) -> T {
    if f.val() <= floor.val() {
        floor + (option(floor, true) - option(cap, true))
    } else if f.val() >= cap.val() {
        cap + (option(floor, false) - option(cap, false))
    } else {
        f + (option(floor, false) - option(cap, true))
    }
}

pub fn price_brigo_mercurio_yoy_and_lpi_market_model<T: Real>(
    s: &BrigoMercurioInflationMarketModelSpec<T>,
) -> BrigoMercurioInflationMarketModelReport<T> {
    let m = s.payment_times.len();
    let mut un = Vec::with_capacity(m);
    let mut adj = Vec::with_capacity(m);
    let mut vols = Vec::with_capacity(m);
    let mut lpi = Vec::with_capacity(m);
    let mut prev = s.base_cpi;
    let mut tprev = T::zero();
    let mut n_un = T::zero();
    let mut n_ad = T::zero();
    let mut terminal = s.base_cpi;
    let mut total = T::zero();
    for i in 0..m {
        let t = s.payment_times[i];
        let dt = (t - tprev).max_val(T::zero());
        let cpi = *s.forward_cpis.get(i).unwrap_or(&prev);
        let g = cpi / prev;
        let f = (cpi - prev) / prev;
        let si = *s.forward_cpi_vols.get(i).unwrap_or(&T::zero());
        let sip = if i == 0 {
            T::zero()
        } else {
            *s.forward_cpi_vols.get(i - 1).unwrap_or(&T::zero())
        };
        let sip2 = sip * sip;
        let si2 = si * si;
        let corr_si_sip = s.inter_maturity_cpi_corr * si * sip;
        let sn = *s.nominal_forward_vols.get(i).unwrap_or(&T::zero());
        let fnr = *s.nominal_forward_rates.get(i).unwrap_or(&T::zero());
        let dt_fnr = dt * fnr;
        let c = if i == 0 {
            T::zero()
        } else {
            tprev
                * (sip2 - corr_si_sip
                    + (dt_fnr / (T::one() + dt_fnr)) * sn * s.nominal_cpi_corr * (si - sip))
        };
        let ga = g * c.exp();
        let adjustment = g * c.exp_m1();
        total += adjustment * 10000.;
        let fa = f + adjustment;
        let v = if i == 0 {
            si.abs() * dt.sqrt()
        } else {
            let variance = tprev * (si2 + sip2 - corr_si_sip * 2.) + dt * si2;
            jy_total_vol(variance.max_val(T::zero()))
        };
        let lpi_rate = |gross: T, net: T| {
            limited_rate(net, s.lpi_floor, s.lpi_cap, |k, call| {
                ql_vol::black76_with_difference(gross, T::one() + k, net - k, v, T::one(), call)
            })
        };
        let lu = lpi_rate(g, f);
        let la = lpi_rate(ga, fa);
        un.push(f);
        adj.push(fa);
        vols.push(v);
        lpi.push(la);
        let df = *s.nominal_discount_factors.get(i).unwrap_or(&T::one());
        n_un += s.notional * df * dt * (lu - s.fixed_swap_rate);
        n_ad += s.notional * df * dt * (la - s.fixed_swap_rate);
        terminal *= T::one() + la;
        prev = cpi;
        tprev = t;
    }
    BrigoMercurioInflationMarketModelReport {
        unadjusted_yoy_forwards: un,
        convexity_adjusted_yoy_forwards: adj,
        total_yoy_convexity_adjustment_bps: total,
        yoy_effective_total_vols: vols,
        fimm_lpi_expected_rates: lpi,
        unadjusted_lpi_swap_npv: n_un,
        fimm_convexity_adjusted_lpi_swap_npv: n_ad,
        compounded_lpi_pension_terminal_index: terminal,
    }
}
#[derive(Clone, Copy, Debug)]
pub struct MultiplicativeSeasonality {
    pub factors: [f64; 12],
}
impl MultiplicativeSeasonality {
    pub fn new(factors: [f64; 12]) -> Result<Self, InflationError> {
        if factors.iter().any(|x| !x.is_finite() || *x <= 0.)
            || (factors.iter().product::<f64>() - 1.).abs() > 1e-6
        {
            return Err(InflationError::InvalidSeasonality);
        }
        Ok(Self { factors })
    }
    pub fn try_factor_for_month(&self, month: u8) -> Result<f64, InflationError> {
        if !(1..=12).contains(&month) {
            return Err(InflationError::InvalidSeasonality);
        }
        Ok(self.factors[(month - 1) as usize])
    }
    pub fn factor_for_month(&self, m: u8) -> f64 {
        self.factors[(m.clamp(1, 12) - 1) as usize]
    }
}
#[derive(Clone, Debug)]
pub struct ZeroInflationCurve<T: Real = f64> {
    pub base_date: Date,
    pub base_cpi: f64,
    pub pillar_times: Vec<f64>,
    pub zero_rates: Vec<T>,
    pub seasonality: Option<MultiplicativeSeasonality>,
}
impl<T: Real> ZeroInflationCurve<T> {
    pub fn new(
        base_date: Date,
        base_cpi: f64,
        pillar_times: Vec<f64>,
        zero_rates: Vec<T>,
        seasonality: Option<MultiplicativeSeasonality>,
    ) -> Self {
        assert_eq!(pillar_times.len(), zero_rates.len());
        Self {
            base_date,
            base_cpi,
            pillar_times,
            zero_rates,
            seasonality,
        }
    }
    fn z(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.pillar_times.len().min(self.zero_rates.len());
        if n == 0 {
            return T::zero();
        }
        // A zero curve is flat-extrapolated before its first quoted pillar.
        // Using the first interval's slope here creates an artificial shock
        // for lagged CPI dates just before the base pillar.
        let times = &self.pillar_times[..n];
        let rates = &self.zero_rates[..n];
        if t <= times[0] {
            return rates[0];
        }
        let i = if t >= times[n - 1] {
            n - 1
        } else {
            times.partition_point(|x| *x <= t) - 1
        };
        if i + 1 >= n {
            rates[i]
        } else {
            let w = (t - times[i]) / (times[i + 1] - times[i]);
            rates[i] + (rates[i + 1] - rates[i]) * w
        }
    }
    fn log_seasonality(&self, t: f64, target_month: Option<u8>) -> f64 {
        let Some(s) = &self.seasonality else {
            return 0.;
        };
        let m = target_month.unwrap_or_else(|| {
            self.base_date
                .add_months((t * 12.).round() as i32, false)
                .month()
        });
        let base = s.factor_for_month(self.base_date.month());
        let target = s.factor_for_month(m);
        if (target - base).abs() <= 0.5 * base {
            ((target - base) / base).ln_1p()
        } else {
            target.ln() - base.ln()
        }
    }

    fn log_growth(&self, t: f64, target_month: Option<u8>) -> T {
        if !t.is_finite() {
            return T::from_f64(f64::NAN);
        }
        self.z(t).ln_1p() * t + self.log_seasonality(t, target_month)
    }

    fn annual_log_returns(&self, start: usize, end: usize) -> impl Iterator<Item = (f64, T)> + '_ {
        let mut previous = self.log_growth(start as f64, None);
        (start..end).map(move |year| {
            let t = (year + 1) as f64;
            let growth = self.log_growth(t, None);
            let log_return = growth - previous;
            previous = growth;
            (t, log_return)
        })
    }

    pub fn forward_cpi(&self, t: f64, target_month: Option<u8>) -> T {
        T::from_f64(self.base_cpi) * self.log_growth(t, target_month).exp()
    }

    pub fn try_interpolated_cpi(
        cpi_lag3: T,
        cpi_lag2: T,
        day: u8,
        dim: u8,
    ) -> Result<T, InflationError> {
        if !(28..=31).contains(&dim)
            || day == 0
            || day > dim
            || !cpi_lag3.all_lanes_finite()
            || !cpi_lag2.all_lanes_finite()
            || cpi_lag3.val() <= 0.0
            || cpi_lag2.val() <= 0.0
        {
            return Err(InflationError::InvalidCurve);
        }
        Ok(Self::interpolated_cpi(cpi_lag3, cpi_lag2, day, dim))
    }
    pub fn interpolated_cpi(cpi_lag3: T, cpi_lag2: T, day: u8, dim: u8) -> T {
        if dim == 0 {
            return cpi_lag3;
        }
        cpi_lag3 + (cpi_lag2 - cpi_lag3) * (day.saturating_sub(1) as f64 / dim as f64)
    }
    /// Each quote pins its own zero rate after the ratio of seasonal factors is removed.
    pub fn bootstrap_with_seasonality(
        base: Date,
        base_cpi: f64,
        d: &impl YieldTermStructure<T>,
        quotes: &[(f64, T)],
        seasonality: Option<MultiplicativeSeasonality>,
    ) -> Result<Self, InflationError> {
        TapeScope::rollback_on_err(|| {
            if !base_cpi.is_finite()
                || base_cpi <= 0.0
                || quotes.is_empty()
                || quotes.iter().any(|(t, k)| {
                    !t.is_finite() || *t <= 0.0 || !k.all_lanes_finite() || k.val() <= -1.0
                })
                || quotes.windows(2).any(|w| w[1].0 <= w[0].0)
            {
                return Err(InflationError::InvalidCurve);
            }
            if let Some(s) = seasonality {
                MultiplicativeSeasonality::new(s.factors)?;
            }
            let mut curve = Self::new(
                base,
                base_cpi,
                Vec::with_capacity(quotes.len()),
                Vec::with_capacity(quotes.len()),
                seasonality,
            );
            for &(t, quote) in quotes {
                // (1+z)^t * S(t)/S(0) = (1+quote)^t. Work in net rates
                // so a small quoted inflation rate survives rounding at one.
                let shift = -curve.log_seasonality(t, None) / t;
                let rate = if shift == 0. {
                    quote
                } else {
                    quote.mul_add(T::from_f64(shift.exp()), T::from_f64(shift.exp_m1()))
                };
                if !rate.all_lanes_finite() || !(-0.99..=2.).contains(&rate.val()) {
                    return Err(InflationError::InvalidCurve);
                }
                curve.pillar_times.push(t);
                curve.zero_rates.push(rate);
                // Discount cancels in the solution. Keep the existing quote
                // identifiability and repricing checks off the caller's tape.
                let feasible = TapeScope::probe(|| {
                    let df = d.discount_factor(t);
                    let fixed = (quote.ln_1p() * t).exp();
                    let scale = df.val() * fixed.val();
                    let tolerance = 1e-12 * (1. + scale);
                    let slope = scale * t / (1. + rate.val());
                    let residual = df * (curve.forward_cpi(t, None) / base_cpi - fixed);
                    df.all_lanes_finite()
                        && df.val() > 0.
                        && fixed.all_lanes_finite()
                        && scale.is_finite()
                        && slope.is_finite()
                        && slope > tolerance
                        && residual.all_lanes_finite()
                        && residual.val().abs() <= tolerance
                });
                if !feasible {
                    return Err(InflationError::InvalidCurve);
                }
            }
            Ok(curve)
        })
    }

    pub fn to_ad<S: Real>(&self, nodes: &[S]) -> ZeroInflationCurve<S> {
        ZeroInflationCurve::new(
            self.base_date,
            self.base_cpi,
            self.pillar_times.clone(),
            nodes.to_vec(),
            self.seasonality,
        )
    }
}
fn growth_difference<T: Real>(floating: T, fixed: T) -> T {
    let gap = floating - fixed;
    if gap.val().abs() < 0.5 {
        fixed.exp() * gap.exp_m1()
    } else {
        floating.exp() - fixed.exp()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ZeroCouponInflationSwap {
    pub notional: f64,
    pub fixed_rate: f64,
    pub maturity_years: f64,
    pub target_month: Option<u8>,
    pub pay_fixed: bool,
}
impl ZeroCouponInflationSwap {
    pub fn npv<T: Real>(&self, d: &impl YieldTermStructure<T>, i: &ZeroInflationCurve<T>) -> T {
        let floating = i.log_growth(self.maturity_years, self.target_month);
        let fixed = T::from_f64(self.fixed_rate.ln_1p() * self.maturity_years);
        let x = d.discount_factor(self.maturity_years)
            * self.notional
            * growth_difference(floating, fixed);
        if self.pay_fixed { x } else { -x }
    }
    pub fn fair_rate<T: Real>(&self, i: &ZeroInflationCurve<T>) -> T {
        if self.maturity_years <= 0.0 {
            return T::zero();
        }
        (i.log_growth(self.maturity_years, self.target_month) / self.maturity_years).exp_m1()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct YearOnYearInflationSwap {
    pub notional: f64,
    pub fixed_rate: f64,
    pub maturity_years: usize,
    pub pay_fixed: bool,
}
impl YearOnYearInflationSwap {
    pub fn npv<T: Real>(&self, d: &impl YieldTermStructure<T>, i: &ZeroInflationCurve<T>) -> T {
        let mut x = T::zero();
        for (t, r) in i.annual_log_returns(0, self.maturity_years) {
            x += d.discount_factor(t) * (r.exp_m1() - self.fixed_rate);
        }
        let x = x * T::from_f64(self.notional);
        if self.pay_fixed { x } else { -x }
    }
}
#[derive(Clone, Debug)]
pub struct CalibratedInflationCurve {
    pub curve: ZeroInflationCurve<f64>,
    pub quotes: Vec<(f64, f64)>,
    pub sensitivities: nalgebra::DMatrix<f64>,
    pub discount: ql_curves::DiscountCurve<f64>,
}
impl CalibratedInflationCurve {
    pub fn bootstrap(
        base: Date,
        base_cpi: f64,
        d: ql_curves::DiscountCurve<f64>,
        quotes: &[(f64, f64)],
    ) -> Self {
        Self::bootstrap_with_seasonality(base, base_cpi, d, quotes, None)
            .expect("valid inflation quotes")
    }

    /// Bootstrap checked pillars and cache their diagonal quote sensitivities.
    pub fn bootstrap_with_seasonality(
        base: Date,
        base_cpi: f64,
        d: ql_curves::DiscountCurve<f64>,
        quotes: &[(f64, f64)],
        seasonality: Option<MultiplicativeSeasonality>,
    ) -> Result<Self, InflationError> {
        let curve = ZeroInflationCurve::bootstrap_with_seasonality(
            base,
            base_cpi,
            &d,
            quotes,
            seasonality,
        )?;
        let m = quotes.len();
        let mut sensitivities = nalgebra::DMatrix::zeros(m, m);
        for (i, &(t, _)) in quotes.iter().enumerate() {
            sensitivities[(i, i)] = (-curve.log_seasonality(t, None) / t).exp();
        }
        Ok(Self {
            curve,
            quotes: quotes.to_vec(),
            sensitivities,
            discount: d,
        })
    }
    pub fn value_and_par_inflation_delta<F>(&self, f: F) -> (f64, Vec<f64>)
    where
        F: Fn(&ZeroInflationCurve<TapeVar>) -> TapeVar,
    {
        let (value, pillar) = TapeScope::value_and_gradient(&self.curve.zero_rates, |vars| {
            f(&self.curve.to_ad(vars))
        });
        let q = self.sensitivities.transpose() * nalgebra::DVector::from_vec(pillar);
        (value, q.as_slice().to_vec())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum YoYInflationCapFloorType {
    Cap,
    Floor,
    Collar,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum YoYOptionletModel {
    Black,
    UnitDisplacedBlack,
    Bachelier,
}

#[derive(Copy, Clone, Debug)]
pub struct YoYInflationCapFloor<T: Real = f64> {
    pub notional: T,
    pub maturity_years: usize,
    pub cap_rate: Option<T>,
    pub floor_rate: Option<T>,
    pub gearing: T,
    pub spread: T,
    pub cap_floor_type: YoYInflationCapFloorType,
}

/// Three-factor Jarrow--Yildirim nominal/real/CPI Gaussian hybrid.
#[derive(Copy, Clone, Debug)]
pub struct JarrowYildirimParams<T: Real = f64> {
    pub a_nom: T,
    pub sigma_nom: T,
    pub a_real: T,
    pub sigma_real: T,
    pub sigma_cpi: T,
    pub rho_nom_real: T,
    pub rho_nom_cpi: T,
    pub rho_real_cpi: T,
}

fn jy_b<T: Real>(a: T, tau: f64) -> T {
    let t = tau.max(0.0);
    decay_ratio(a * t) * t
}
fn jy_quadrature<T: Real>(a_nom: T, a_real: T, tau: f64) -> (T, T, T) {
    let t = tau.max(0.0);
    (
        integrated_b_product(a_nom, a_nom, t),
        integrated_b_product(a_real, a_real, t),
        integrated_b_product(a_nom, a_real, t),
    )
}
fn jy_int_b<T: Real>(a: T, tau: f64) -> T {
    let t = tau.max(0.0);
    decay_moment2(a * t) * (t * t)
}
pub fn jarrow_yildirim_yoy_moments<T: Real>(
    p: &JarrowYildirimParams<T>,
    t_start: f64,
    t_end: f64,
) -> (T, T) {
    let t0 = t_start.max(0.0);
    let dt = (t_end - t0).max(0.0);
    if dt <= 0.0 {
        return (T::zero(), T::zero());
    }
    let bn = jy_b(p.a_nom, dt);
    let br = jy_b(p.a_real, dt);
    let sig_nom2 = p.sigma_nom * p.sigma_nom;
    let sig_real2 = p.sigma_real * p.sigma_real;
    let rho_nr_sig = p.rho_nom_real * p.sigma_nom * p.sigma_real;
    let rho_rc_sig = p.rho_real_cpi * p.sigma_real * p.sigma_cpi;
    let pre = if t0 > 0.0 {
        sig_nom2 * bn * bn * jy_b(p.a_nom * 2.0, t0)
            + sig_real2 * br * br * jy_b(p.a_real * 2.0, t0)
            - rho_nr_sig * bn * br * 2.0 * jy_b(p.a_nom + p.a_real, t0)
    } else {
        T::zero()
    };
    let (phi_nom, phi_real, psi) = jy_quadrature(p.a_nom, p.a_real, dt);
    let acc = p.sigma_cpi * p.sigma_cpi * dt + sig_nom2 * phi_nom + sig_real2 * phi_real
        - rho_nr_sig * psi * 2.0
        + p.rho_nom_cpi * p.sigma_nom * p.sigma_cpi * jy_int_b(p.a_nom, dt) * 2.0
        - rho_rc_sig * jy_int_b(p.a_real, dt) * 2.0;
    let var = (pre + acc).max_val(T::zero());
    let conv = if t0 > 0.0 {
        let integral = -sig_real2 * exponential_b(p.a_real, p.a_real, t0)
            + rho_rc_sig * jy_b(p.a_real, t0)
            + rho_nr_sig * exponential_b(p.a_real, p.a_nom, t0);
        br * integral
    } else {
        T::zero()
    };
    (conv, var)
}

fn jy_total_vol<T: Real>(variance: T) -> T {
    // At a deterministic fixing the sqrt derivative is singular.
    if variance.val() == 0. {
        T::zero()
    } else {
        variance.sqrt()
    }
}

fn jy_optionlet<T: Real>(forward: T, strike: T, gap: T, std_dev: T, cap: bool) -> T {
    // A centered derivative at a deterministic tie preserves cap-floor parity.
    if (forward.val() == 0. || std_dev.val() == 0.) && gap.val() == 0. {
        return gap * if cap { 0.5 } else { -0.5 };
    }
    ql_vol::black76_with_difference(forward, strike, gap, std_dev, T::one(), cap)
}

pub fn price_yoy_capfloor_jarrow_yildirim<T: Real>(
    instrument: &YoYInflationCapFloor<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    params: &JarrowYildirimParams<T>,
) -> (T, Vec<T>) {
    if instrument.maturity_years == 0
        || !instrument.gearing.val().is_finite()
        || instrument.gearing.val() < 0.0
        || !instrument.spread.val().is_finite()
    {
        return (T::zero(), Vec::new());
    }
    let mut cap_npv = T::zero();
    let mut floor_npv = T::zero();
    let mut fwds = Vec::with_capacity(instrument.maturity_years);
    let g = instrument.gearing;
    for (t1, log_ratio) in inflation.annual_log_returns(0, instrument.maturity_years) {
        let (conv, var) = jarrow_yildirim_yoy_moments(params, t1 - 1., t1);
        let growth = log_ratio + conv;
        let gross = growth.exp();
        let fwd = growth.exp_m1();
        fwds.push(fwd);
        let df = discount.discount_factor(t1);
        let st = jy_total_vol(var);
        let price_let = |k: T, cap| {
            // Scale the gross CPI ratio instead of dividing the strike by gearing.
            let net = k - instrument.spread;
            if net.val() == 0. && !net.has_nonzero_derivative_lanes() {
                g * jy_optionlet(gross, T::one(), fwd, st, cap)
            } else {
                jy_optionlet(g * gross, g + net, g.mul_add(fwd, -net), st, cap)
            }
        };
        if let Some(k) = instrument.cap_rate {
            cap_npv += instrument.notional * df * price_let(k, true);
        }
        if let Some(k) = instrument.floor_rate {
            floor_npv += instrument.notional * df * price_let(k, false);
        }
    }
    let npv = match instrument.cap_floor_type {
        YoYInflationCapFloorType::Cap => cap_npv,
        YoYInflationCapFloorType::Floor => floor_npv,
        YoYInflationCapFloorType::Collar => cap_npv - floor_npv,
    };
    (npv, fwds)
}

#[allow(clippy::too_many_arguments)]
fn yoy_optionlet<T: Real>(
    f: T,
    k: T,
    g: T,
    sigma: T,
    t: T,
    df: T,
    model: YoYOptionletModel,
    cap: bool,
) -> T {
    // Scale the law by gearing in payoff units. Dividing the strike by
    // a small gearing can overflow even with finite cash and derivatives.
    match model {
        YoYOptionletModel::Black if f.val() > 0. => black76_price(g * f, k, sigma, t, df, cap),
        YoYOptionletModel::UnitDisplacedBlack if f.val() > -1. => {
            df * ql_vol::black76_with_difference(
                g * (T::one() + f),
                g + k,
                g.mul_add(f, -k),
                sigma,
                t,
                cap,
            )
        }
        // Preserve the legacy Bachelier extension for nonpositive Black forwards.
        _ => bachelier_price(g * f, k, g * sigma, t, df, cap),
    }
}

pub fn price_yoy_inflation_capfloor<T: Real>(
    instrument: &YoYInflationCapFloor<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    vol: T,
    model: YoYOptionletModel,
) -> T {
    if instrument.maturity_years == 0
        || !instrument.gearing.val().is_finite()
        || instrument.gearing.val() < 0.0
        || !instrument.spread.val().is_finite()
        || !vol.val().is_finite()
        || vol.val() < 0.0
        || instrument
            .cap_rate
            .zip(instrument.floor_rate)
            .map(|(cap, floor)| cap.val() < floor.val())
            .unwrap_or(false)
    {
        return T::zero();
    }
    let mut cap = T::zero();
    let mut floor = T::zero();
    let g = instrument.gearing;
    for (year, log_ratio) in inflation.annual_log_returns(0, instrument.maturity_years) {
        let f = log_ratio.exp_m1();
        let t = T::from_f64(year);
        let df = discount.discount_factor(year);
        let option = |strike: T, call| {
            let k = strike - instrument.spread;
            if k.val() == 0. && !k.has_nonzero_derivative_lanes() {
                // At a fixed zero net strike the right gearing slope is the unit option.
                g * yoy_optionlet(f, T::zero(), T::one(), vol, t, df, model, call)
            } else if g.val() == 0. {
                let gap = g.mul_add(f, -k);
                df * (if call { gap } else { -gap }).max_val(T::zero())
            } else {
                yoy_optionlet(f, k, g, vol, t, df, model, call)
            }
        };
        if let Some(k) = instrument.cap_rate {
            cap += instrument.notional * option(k, true);
        }
        if let Some(k) = instrument.floor_rate {
            floor += instrument.notional * option(k, false);
        }
    }
    match instrument.cap_floor_type {
        YoYInflationCapFloorType::Cap => cap,
        YoYInflationCapFloorType::Floor => floor,
        YoYInflationCapFloorType::Collar => cap - floor,
    }
}

#[derive(Copy, Clone, Debug)]
pub struct LpiInflationSwapSpec<T: Real = f64> {
    pub notional: T,
    pub fixed_rate: T,
    pub floor_rate: T,
    pub cap_rate: T,
    pub maturity_years: usize,
    pub is_compounded_zero_coupon: bool,
    pub pay_fixed: bool,
}
pub fn lpi_inflation_swap_npv<T: Real>(
    s: &LpiInflationSwapSpec<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    vol: T,
    model: YoYOptionletModel,
) -> (T, T) {
    if s.maturity_years == 0
        || s.cap_rate.val() < s.floor_rate.val()
        || !vol.val().is_finite()
        || vol.val() < 0.0
    {
        return (T::zero(), T::zero());
    }
    let mut pv = T::zero();
    let mut annuity = T::zero();
    let mut weighted = T::zero();
    let mut log_ratio = T::zero();
    for (year, growth) in inflation.annual_log_returns(0, s.maturity_years) {
        let f = growth.exp_m1();
        let t = T::from_f64(year);
        let y = limited_rate(f, s.floor_rate, s.cap_rate, |k, call| {
            yoy_optionlet(f, k, T::one(), vol, t, T::one(), model, call)
        })
        .max_val(s.floor_rate)
        .min_val(s.cap_rate);
        if s.is_compounded_zero_coupon {
            log_ratio += y.ln_1p();
        } else {
            let df = discount.discount_factor(year);
            pv += df * (y - s.fixed_rate);
            annuity += df;
            weighted += df * y;
        }
    }
    let (npv, fair) = if s.is_compounded_zero_coupon {
        let t = s.maturity_years as f64;
        let x = growth_difference(log_ratio, s.fixed_rate.ln_1p() * t);
        (
            s.notional * discount.discount_factor(t) * x,
            (log_ratio / t).exp_m1(),
        )
    } else {
        let fair = if annuity.val() > 0. {
            weighted / annuity
        } else {
            T::zero()
        };
        (pv * s.notional, fair)
    };
    (if s.pay_fixed { npv } else { -npv }, fair)
}

#[derive(Copy, Clone, Debug)]
pub struct ZciisSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_rate: T,
    pub option_expiry_years: f64,
    pub swap_maturity_years: f64,
    pub target_month: Option<u8>,
    pub is_payer: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct YoYInflationSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_rate: T,
    pub option_expiry_years: f64,
    pub start_year: usize,
    pub end_year: usize,
    pub is_payer: bool,
}

pub fn price_zciis_swaption<T: Real>(
    spec: &ZciisSwaptionSpec<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    vol: T,
    model: YoYOptionletModel,
) -> (T, T) {
    let te = spec.option_expiry_years;
    let tm = spec.swap_maturity_years;
    if te <= 0.0 || tm <= 0.0 || te > tm || !vol.val().is_finite() || vol.val() < 0.0 {
        return (T::zero(), T::zero());
    }
    let z = (inflation.log_growth(tm, spec.target_month) / tm).exp_m1();
    let one_p_z = T::one() + z;
    let dz = z - spec.strike_rate;
    let comp_factor =
        if one_p_z.val() > 0.0 && (dz.val() / one_p_z.val()).abs() * tm.abs().max(1.0) <= 0.05 {
            // Binomial series of ((1+z)^m - (1+k)^m) / (z-k) = (1+z)^(m-1) * sum_{j>=0} c_j u^j,
            // avoiding O(eps / dz^3) Dual2 cancellation near ATM.
            let u = dz / one_p_z;
            let mut coeffs = [0.0_f64; 12];
            coeffs[0] = tm;
            for j in 1..coeffs.len() {
                coeffs[j] = -coeffs[j - 1] * (tm - j as f64) / (j as f64 + 1.0);
            }
            let mut poly = T::from_f64(coeffs[coeffs.len() - 1]);
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                poly = poly * u + c;
            }
            one_p_z.powf(tm - 1.0) * poly
        } else {
            (one_p_z.powf(tm) - (T::one() + spec.strike_rate).powf(tm)) / dz
        };
    let ann = spec.notional * comp_factor * discount.discount_factor(tm);
    (
        yoy_optionlet(
            z,
            spec.strike_rate,
            T::one(),
            vol,
            T::from_f64(te),
            ann,
            model,
            spec.is_payer,
        ),
        z,
    )
}

pub fn price_yoy_inflation_swaption<T: Real>(
    spec: &YoYInflationSwaptionSpec<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    vol: T,
    model: YoYOptionletModel,
) -> (T, T) {
    if spec.end_year <= spec.start_year
        || spec.option_expiry_years <= 0.0
        || spec.option_expiry_years > spec.start_year as f64 + 1e-12
        || !vol.val().is_finite()
        || vol.val() < 0.0
    {
        return (T::zero(), T::zero());
    }
    let mut ann = T::zero();
    let mut weighted = T::zero();
    for (year, growth) in inflation.annual_log_returns(spec.start_year, spec.end_year) {
        let df = discount.discount_factor(year);
        ann += df;
        weighted += df * growth.exp_m1();
    }
    let fwd = if ann.val() > 0. {
        weighted / ann
    } else {
        T::zero()
    };
    (
        yoy_optionlet(
            fwd,
            spec.strike_rate,
            T::one(),
            vol,
            T::from_f64(spec.option_expiry_years),
            spec.notional * ann,
            model,
            spec.is_payer,
        ),
        fwd,
    )
}

pub fn estimate_multiplicative_seasonality(
    observations: &[(u8, f64)],
) -> Result<MultiplicativeSeasonality, InflationError> {
    if observations.len() < 13
        || observations
            .iter()
            .any(|(m, x)| *m == 0 || *m > 12 || !x.is_finite() || *x <= 0.0)
    {
        return Err(InflationError::InvalidSeasonality);
    }
    let mut seen = [false; 13];
    let mut logs = Vec::with_capacity(observations.len() - 1);
    for w in observations.windows(2) {
        let g = (w[1].1 / w[0].1).ln();
        logs.push((w[1].0, g));
        seen[w[1].0 as usize] = true;
    }
    if (1..=12).any(|m| !seen[m]) {
        return Err(InflationError::InvalidSeasonality);
    }
    let mean = logs.iter().map(|(_, g)| *g).sum::<f64>() / logs.len() as f64;
    let mut gamma = [0.0; 12];
    let mut count = [0usize; 12];
    for (m, g) in logs {
        gamma[m as usize - 1] += g - mean;
        count[m as usize - 1] += 1;
    }
    for i in 0..12 {
        gamma[i] /= count[i].max(1) as f64;
    }
    let center = gamma.iter().sum::<f64>() / 12.0;
    let mut factors = [0.0; 12];
    for i in 0..12 {
        factors[i] = (gamma[i] - center).exp();
    }
    MultiplicativeSeasonality::new(factors)
}

#[derive(Copy, Clone, Debug)]
pub struct ZciisCapFloorSpec<T: Real = f64> {
    pub notional: T,
    pub maturity_years: f64,
    pub strike_annual_rate: T,
    pub target_month: Option<u8>,
    pub is_cap: bool,
}

#[derive(Copy, Clone, Debug)]
pub struct ZciisCapFloorValuation<T: Real> {
    pub npv: T,
    pub forward_cpi_ratio: T,
    pub strike_growth_factor: T,
    pub log_cpi_variance: T,
    pub implied_annual_inflation_forward: T,
}

pub fn price_zciis_capfloor_jarrow_yildirim<T: Real>(
    spec: &ZciisCapFloorSpec<T>,
    discount: &impl YieldTermStructure<T>,
    inflation: &ZeroInflationCurve<T>,
    params: &JarrowYildirimParams<T>,
) -> ZciisCapFloorValuation<T> {
    let t = spec.maturity_years.max(0.0);
    if t <= 0.0 {
        return ZciisCapFloorValuation {
            npv: T::zero(),
            forward_cpi_ratio: T::one(),
            strike_growth_factor: T::one(),
            log_cpi_variance: T::zero(),
            implied_annual_inflation_forward: T::zero(),
        };
    }
    let df = discount.discount_factor(t);
    let ln_f_ratio = inflation.log_growth(t, spec.target_month);
    let f_ratio = ln_f_ratio.exp();
    let ln_one_plus_k_t = spec.strike_annual_rate.ln_1p() * t;
    let k_tot = ln_one_plus_k_t.exp();
    let (_, var_cpi) = jarrow_yildirim_yoy_moments(params, 0.0, t);
    let undiscounted = jy_optionlet(
        f_ratio,
        k_tot,
        growth_difference(ln_f_ratio, ln_one_plus_k_t),
        jy_total_vol(var_cpi),
        spec.is_cap,
    );
    let imp_ann = (ln_f_ratio / t).exp_m1();
    ZciisCapFloorValuation {
        npv: spec.notional * df * undiscounted,
        forward_cpi_ratio: f_ratio,
        strike_growth_factor: k_tot,
        log_cpi_variance: var_cpi,
        implied_annual_inflation_forward: imp_ann,
    }
}

pub mod seasoned_cpi_premium;
pub use seasoned_cpi_premium::*;
