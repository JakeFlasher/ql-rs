use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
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

// A zero pricing residual is not evidence that every market quote identifies
// a node. Roundoff can leave a nonzero LU pivot in a rank-deficient system.
fn quote_lu(
    j: nalgebra::DMatrix<f64>,
) -> Option<nalgebra::linalg::FullPivLU<f64, nalgebra::Dyn, nalgebra::Dyn>> {
    if !j.iter().all(|x| x.is_finite()) {
        return None;
    }
    let tol = f64::EPSILON * (j.nrows() as f64) * j.amax();
    let lu = j.full_piv_lu();
    lu.u()
        .diagonal()
        .iter()
        .all(|p| p.abs() > tol)
        .then_some(lu)
}

pub(crate) struct PrimalYieldCurve<'a, T: Real, D: YieldTermStructure<T> + ?Sized>(
    &'a D,
    std::marker::PhantomData<T>,
);

impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized> PrimalYieldCurve<'a, T, D> {
    pub(crate) fn new(inner: &'a D) -> Self {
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
        self.0.discount_factor(t).val()
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.0.zero_rate(t).val()
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.0.instantaneous_forward(t).val()
    }
}

pub(crate) fn project_quote_seeds<const N: usize>(
    pillar_vals: &[f64],
    quote_sensitivity: &nalgebra::DMatrix<f64>,
    quotes: &[[f64; N]],
) -> Option<Vec<Dual<N>>> {
    let n = pillar_vals.len();
    if quotes.len() != n
        || quote_sensitivity.shape() != (n, n)
        || quotes.iter().flatten().any(|x| !x.is_finite())
    {
        return None;
    }
    Some(
        pillar_vals
            .iter()
            .enumerate()
            .map(|(row, &val)| Dual {
                val,
                d: std::array::from_fn(|k| {
                    (0..n).fold(0.0, |x, col| {
                        quote_sensitivity[(row, col)].mul_add(quotes[col][k], x)
                    })
                }),
            })
            .collect(),
    )
}

pub(crate) fn lift_multivariate_ift_knots<T: Real, C, E>(
    primal_knots: &[f64],
    quote_sensitivity: &nalgebra::DMatrix<f64>,
    invalid_err: impl Fn() -> E,
    build: impl Fn(&[T]) -> Result<C, E>,
    residual_at: impl Fn(&C, usize) -> Result<(T, f64), E>,
) -> Result<C, E> {
    TapeScope::rollback_on_err(|| {
        let n = primal_knots.len();
        let mut solved: Vec<T> = primal_knots.iter().map(|&v| T::from_f64(v)).collect();
        let passes = if T::needs_second_order() { 2 } else { 1 };
        for _ in 0..passes {
            let c = build(&solved)?;
            let mut centered = Vec::with_capacity(n);
            let mut active = T::needs_second_order();
            let mut primal_ok = true;
            for i in 0..n {
                let (diff, tol) = residual_at(&c, i)?;
                if !diff.all_lanes_finite() {
                    return Err(invalid_err());
                }
                if diff.val().abs() > tol {
                    primal_ok = false;
                }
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
                    step = centered[col].mul_add(T::from_f64(quote_sensitivity[(row, col)]), step);
                }
                solved[row] -= step;
            }
        }
        let out = build(&solved)?;
        for i in 0..n {
            let (diff, tol) = residual_at(&out, i)?;
            if !diff.all_lanes_finite() || diff.val().abs() > tol {
                return Err(invalid_err());
            }
        }
        Ok(out)
    })
}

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
    let mut vshock = T::zero();
    for i in 0..s.debt_maturities_years.len() {
        let tau = s.debt_maturities_years[i];
        let b = *s.nominal_debt_face_values.get(i).unwrap_or(&T::zero());
        let y = *s.nominal_zero_yields.get(i).unwrap_or(&T::zero());
        let pv = b * (-y * tau).exp();
        v += pv;
        dur_num += tau * pv;
        vshock += b * (-(y + s.expected_future_inflation_rise) * tau).exp();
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
    let p0 = v / pv_s.max_val(T::from_f64(1e-16));
    let err = (p0 * pv_s - v).abs();
    let shock = s.fiscal_surplus_shock_fraction;
    let one_plus_shock = T::one() + shock;
    let short = T::one() / one_plus_shock - T::one();
    let long = (vshock / v) / one_plus_shock - T::one();
    let ratio = T::one() - long / short;
    let irp =
        T::from_f64(10.0) * s.inflation_risk_beta * s.inflation_volatility * s.inflation_volatility;
    let yn = *s.nominal_zero_yields.last().unwrap_or(&T::zero());
    let yr = *s.real_zero_yields.last().unwrap_or(&T::zero());
    CochraneFiscalTheoryPriceLevelReport {
        nominal_debt_market_value: v,
        real_surplus_present_value: pv_s,
        equilibrium_price_level_p0: p0,
        fiscal_valuation_identity_error: err,
        debt_portfolio_duration_years: dur_num / v.max_val(T::from_f64(1e-16)),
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
    let kf = T::one() + s.lpi_floor;
    let kc = T::one() + s.lpi_cap;
    let inv_kf = T::one() / kf;
    let inv_kc = T::one() / kc;
    for i in 0..m {
        let t = s.payment_times[i];
        let dt = (t - tprev).max_val(T::from_f64(1e-8));
        let cpi = *s.forward_cpis.get(i).unwrap_or(&prev);
        let g = cpi / prev;
        let f = g - T::one();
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
        let fa = ga - T::one();
        let v = ((if i == 0 {
            T::zero()
        } else {
            tprev * (si2 + sip2 - T::from_f64(2.0) * corr_si_sip)
        }) + dt * si2)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let half_v2 = v * v * T::from_f64(0.5);
        let lpi_rate = |gg: T, ff: T| {
            let d1f = ((gg * inv_kf).ln() + half_v2) / v;
            let d2f = d1f - v;
            let put = kf * (-d2f).norm_cdf() - gg * (-d1f).norm_cdf();
            let d1c = ((gg * inv_kc).ln() + half_v2) / v;
            let d2c = d1c - v;
            let call = gg * d1c.norm_cdf() - kc * d2c.norm_cdf();
            ff + put - call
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
    let total = adj
        .iter()
        .zip(un.iter())
        .map(|(a, b)| (*a - *b) * 10000.0)
        .fold(T::zero(), |x, y| x + y);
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
    pub fn forward_cpi(&self, t: f64, target_month: Option<u8>) -> T {
        if !t.is_finite() {
            return T::from_f64(f64::NAN);
        }
        let mut out = T::from_f64(self.base_cpi)
            * (T::one() + self.z(t))
                .ln()
                .mul_add(T::from_f64(t), T::zero())
                .exp();
        if let Some(s) = &self.seasonality {
            let m = target_month.unwrap_or_else(|| {
                self.base_date
                    .add_months((t * 12.0).round() as i32, false)
                    .month()
            });
            out *= T::from_f64(s.factor_for_month(m) / s.factor_for_month(self.base_date.month()));
        }
        out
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
    fn pillar_residual(&self, maturity: f64, discount: T, fixed_growth: T) -> T {
        discount * (self.forward_cpi(maturity, None) / self.base_cpi - fixed_growth)
    }

    /// Solve scalar pillars, then lift their quote/discount jets sequentially.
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
            let mut scalar_curve = ZeroInflationCurve::new(
                base,
                base_cpi,
                quotes.iter().map(|(t, _)| *t).collect(),
                vec![0.02; quotes.len()],
                seasonality,
            );
            let mut slope_curve =
                scalar_curve.to_ad(&vec![Dual::<1>::from_value(0.02); quotes.len()]);
            let mut curve = scalar_curve.to_ad(&vec![T::from_f64(0.02); quotes.len()]);
            for (k, &(maturity, quote)) in quotes.iter().enumerate() {
                let discount = d.discount_factor(maturity);
                let fixed_growth = (T::one() + quote).powf(maturity);
                let swap_scale = discount.val().abs() * fixed_growth.val().abs();
                if !discount.all_lanes_finite()
                    || discount.val() <= 0.0
                    || !fixed_growth.all_lanes_finite()
                    || !swap_scale.is_finite()
                {
                    return Err(InflationError::InvalidCurve);
                }
                let tolerance = 1e-12 * (1.0 + swap_scale);
                let mut root = brent_solve(
                    |z| {
                        scalar_curve.zero_rates[k] = z;
                        scalar_curve.pillar_residual(maturity, discount.val(), fixed_growth.val())
                    },
                    -0.99,
                    2.0,
                    1e-14,
                    200,
                )
                .map_err(|_| InflationError::InvalidCurve)?;
                let mut value_and_slope = |z| {
                    slope_curve.zero_rates[k] = Dual::variable(z, 0);
                    slope_curve.pillar_residual(
                        maturity,
                        Dual::from_value(discount.val()),
                        Dual::from_value(fixed_growth.val()),
                    )
                };
                for _ in 0..2 {
                    let r = value_and_slope(root);
                    if !r.all_lanes_finite() || r.d[0].abs() <= tolerance {
                        return Err(InflationError::InvalidCurve);
                    }
                    root -= r.val / r.d[0];
                }
                let r = value_and_slope(root);
                if !r.all_lanes_finite() || r.d[0].abs() <= tolerance || r.val.abs() > tolerance {
                    return Err(InflationError::InvalidCurve);
                }
                scalar_curve.zero_rates[k] = root;
                slope_curve.zero_rates[k] = Dual::from_value(root);
                curve.zero_rates[k] = T::from_f64(root);
                // Center only the primal residual: two -r/f_z corrections give
                // exact first and second implicit jets, keeping earlier lifts live.
                for _ in 0..2 {
                    let residual = curve.pillar_residual(maturity, discount, fixed_growth);
                    curve.zero_rates[k] -= (residual - T::from_f64(residual.val())) / r.d[0];
                }
                let residual = curve.pillar_residual(maturity, discount, fixed_growth);
                if !curve.zero_rates[k].all_lanes_finite()
                    || !residual.all_lanes_finite()
                    || residual.val().abs() > tolerance
                {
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
        let ratio = i.forward_cpi(self.maturity_years, self.target_month) / T::from_f64(i.base_cpi);
        let fixed = (T::one() + self.fixed_rate).powf(self.maturity_years) - T::one();
        let n = T::from_f64(self.notional) * d.discount_factor(self.maturity_years);
        let x = n * (ratio - T::one() - fixed);
        if self.pay_fixed { x } else { -x }
    }
    pub fn fair_rate<T: Real>(&self, i: &ZeroInflationCurve<T>) -> T {
        if self.maturity_years <= 0.0 {
            return T::zero();
        }
        (i.forward_cpi(self.maturity_years, self.target_month) / T::from_f64(i.base_cpi))
            .powf(1. / self.maturity_years)
            - T::one()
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
        let mut prev = T::from_f64(i.base_cpi);
        for j in 1..=self.maturity_years {
            let cur = i.forward_cpi(j as f64, None);
            x += d.discount_factor(j as f64) * (cur / prev - T::one() - self.fixed_rate);
            prev = cur;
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

    /// Bootstrap checked pillars and cache their sequential IFT quote sensitivities.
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
        let mut jz = nalgebra::DMatrix::zeros(m, m);
        let ad_discount = d.to_ad_curve(
            &d.discounts
                .iter()
                .map(|&x| ql_ad::Dual::<1>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let ad_rates = curve
            .zero_rates
            .iter()
            .copied()
            .map(ql_ad::Dual::<1>::from_value)
            .collect::<Vec<_>>();
        let mut ad_curve = curve.to_ad(&ad_rates);
        for j in 0..m {
            ad_curve.zero_rates[j].d[0] = 1.0;
            for i in 0..m {
                let swap = ZeroCouponInflationSwap {
                    notional: 1.0,
                    fixed_rate: quotes[i].1,
                    maturity_years: quotes[i].0,
                    target_month: None,
                    pay_fixed: true,
                };
                jz[(i, j)] = swap.npv(&ad_discount, &ad_curve).d[0];
            }
            ad_curve.zero_rates[j].d[0] = 0.0;
        }
        let mut jk = nalgebra::DMatrix::zeros(m, m);
        for i in 0..m {
            let t = quotes[i].0;
            jk[(i, i)] = -d.discount_factor(t).val() * t * (1.0 + quotes[i].1).powf(t - 1.0) * 1.0;
        }
        let mut sensitivities = nalgebra::DMatrix::zeros(m, m);
        for col in 0..m {
            for row in 0..m {
                let prior: f64 = (0..row)
                    .map(|k| jz[(row, k)] * sensitivities[(k, col)])
                    .sum();
                sensitivities[(row, col)] = -(jk[(row, col)] + prior) / jz[(row, row)];
            }
        }
        let residual = &jz * &sensitivities + &jk;
        let inf_norm = |matrix: &nalgebra::DMatrix<f64>| {
            matrix
                .row_iter()
                .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
                .fold(0.0, f64::max)
        };
        let residual_norm = inf_norm(&residual);
        let quote_norm = inf_norm(&jk);
        if sensitivities
            .iter()
            .chain(residual.iter())
            .any(|x| !x.is_finite())
            || !residual_norm.is_finite()
            || !quote_norm.is_finite()
            || residual_norm > 1e-11 * (1.0 + quote_norm)
        {
            return Err(InflationError::InvalidCurve);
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
    let mut prev_cpi = inflation.forward_cpi(0.0, None);
    for y in 1..=instrument.maturity_years {
        let t0 = (y - 1) as f64;
        let t1 = y as f64;
        let cpi = inflation.forward_cpi(t1, None);
        let ratio = cpi / prev_cpi;
        prev_cpi = cpi;
        let (conv, var) = jarrow_yildirim_yoy_moments(params, t0, t1);
        let gross = ratio * conv.exp();
        fwds.push(gross - 1.0);
        let df = discount.discount_factor(t1);
        let st = jy_total_vol(var);
        let price_let = |k: T, cap| {
            // Scale the gross CPI ratio instead of dividing the strike by gearing.
            let net = k - instrument.spread;
            jy_optionlet(g * gross, g + net, g.mul_add(gross - 1., -net), st, cap)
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

fn yoy_optionlet<T: Real>(
    f: T,
    k: T,
    sigma: T,
    t: T,
    df: T,
    model: YoYOptionletModel,
    cap: bool,
) -> T {
    match model {
        YoYOptionletModel::Black => {
            if f.val() > 0.0 && k.val() <= 0.0 {
                // Under lognormal Black dynamics I_T > 0 a.s. when F > 0, so
                // any strike K <= 0 (including the 0% deflation floor) hits the
                // exact lognormal limit: cap = DF * (F - K), floor = 0.
                if cap { df * (f - k) } else { T::zero() }
            } else if f.val() <= 0.0 {
                // Black is undefined for non-positive forwards; fall back to
                // the Bachelier extension in that regime.
                bachelier_price(f, k, sigma, t, df, cap)
            } else {
                black76_price(f, k, sigma, t, df, cap)
            }
        }
        YoYOptionletModel::UnitDisplacedBlack => {
            let fd = f + T::one();
            let kd = k + T::one();
            if fd.val() > 0.0 && kd.val() <= 0.0 {
                if cap { df * (f - k) } else { T::zero() }
            } else if fd.val() <= 0.0 {
                bachelier_price(f, k, sigma, t, df, cap)
            } else {
                black76_price(fd, kd, sigma, t, df, cap)
            }
        }
        YoYOptionletModel::Bachelier => bachelier_price(f, k, sigma, t, df, cap),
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
    if instrument.gearing.val().abs() < 1e-14 {
        let mut cap = T::zero();
        let mut floor = T::zero();
        for j in 1..=instrument.maturity_years {
            let df = discount.discount_factor(j as f64);
            let spread = instrument.spread;
            if let Some(k) = instrument.cap_rate {
                cap += instrument.notional * df * (spread - k).max_val(T::zero());
            }
            if let Some(k) = instrument.floor_rate {
                floor += instrument.notional * df * (k - spread).max_val(T::zero());
            }
        }
        return match instrument.cap_floor_type {
            YoYInflationCapFloorType::Cap => cap,
            YoYInflationCapFloorType::Floor => floor,
            YoYInflationCapFloorType::Collar => cap - floor,
        };
    }
    let mut cap = T::zero();
    let mut floor = T::zero();
    let mut prev = T::from_f64(inflation.base_cpi);
    let g = instrument.gearing;
    let notional_g = instrument.notional * g;
    let k_cap_eff = instrument.cap_rate.map(|k| (k - instrument.spread) / g);
    let k_floor_eff = instrument.floor_rate.map(|k| (k - instrument.spread) / g);
    for j in 1..=instrument.maturity_years {
        let cur = inflation.forward_cpi(j as f64, None);
        let f = cur / prev - T::one();
        let df = discount.discount_factor(j as f64);
        let t = T::from_f64(j as f64);
        // The quoted option is on the un-geared YoY rate.  Rewriting
        // g(F-K)+s = g(F-(K-s)/g) keeps the option model and cap/floor
        // parity consistent for non-zero gearing and spread.
        if let Some(k) = k_cap_eff {
            cap += notional_g * yoy_optionlet(f, k, vol, t, df, model, true);
        }
        if let Some(k) = k_floor_eff {
            floor += notional_g * yoy_optionlet(f, k, vol, t, df, model, false);
        }
        prev = cur;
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
    if s.is_compounded_zero_coupon {
        let mut index_ratio = T::one();
        let mut prev_cpi = inflation.forward_cpi(0.0, None);
        for j in 1..=s.maturity_years {
            let j_years = j as f64;
            let t = T::from_f64(j_years);
            let cpi = inflation.forward_cpi(j_years, None);
            let f = cpi / prev_cpi - T::one();
            prev_cpi = cpi;
            let floorlet = yoy_optionlet(f, s.floor_rate, vol, t, T::one(), model, false);
            let caplet = yoy_optionlet(f, s.cap_rate, vol, t, T::one(), model, true);
            let y = (f + floorlet - caplet)
                .max_val(s.floor_rate)
                .min_val(s.cap_rate);
            index_ratio *= T::one() + y;
        }
        let t = s.maturity_years as f64;
        let fixed_ratio = (T::one() + s.fixed_rate).powf(t);
        let df = discount.discount_factor(t);
        let npv = s.notional * df * (index_ratio - fixed_ratio);
        let fair = index_ratio.powf(1.0 / t) - T::one();
        return (if s.pay_fixed { npv } else { -npv }, fair);
    }
    let mut pv = T::zero();
    let mut annuity = T::zero();
    let mut weighted = T::zero();
    let mut prev_cpi = inflation.forward_cpi(0.0, None);
    for j in 1..=s.maturity_years {
        let j_years = j as f64;
        let t = T::from_f64(j_years);
        let cpi = inflation.forward_cpi(j_years, None);
        let f = cpi / prev_cpi - T::one();
        prev_cpi = cpi;
        let floorlet = yoy_optionlet(f, s.floor_rate, vol, t, T::one(), model, false);
        let caplet = yoy_optionlet(f, s.cap_rate, vol, t, T::one(), model, true);
        let y = (f + floorlet - caplet)
            .max_val(s.floor_rate)
            .min_val(s.cap_rate);
        let df = discount.discount_factor(j_years);
        pv += df * (y - s.fixed_rate);
        annuity += df;
        weighted += df * y;
    }
    let fair = weighted / annuity.max_val(T::from_f64(1e-14));
    let npv = pv * s.notional;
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
    let ratio = inflation.forward_cpi(tm, spec.target_month) / T::from_f64(inflation.base_cpi);
    let z = ratio.powf(1.0 / tm) - T::one();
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
    let mut prev_cpi = inflation.forward_cpi(spec.start_year as f64, None);
    for y in (spec.start_year + 1)..=spec.end_year {
        let df = discount.discount_factor(y as f64);
        let cpi = inflation.forward_cpi(y as f64, None);
        let f = cpi / prev_cpi - T::one();
        ann += df;
        weighted += df * f;
        prev_cpi = cpi;
    }
    let fwd = weighted / ann.max_val(T::from_f64(1e-14));
    (
        yoy_optionlet(
            fwd,
            spec.strike_rate,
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
    let f_ratio = (inflation.forward_cpi(t, spec.target_month)
        / T::from_f64(inflation.base_cpi.max(1e-12)))
    .max_val(T::from_f64(1e-8));
    let ln_f_ratio = f_ratio.ln();
    let one_plus_k = (T::one() + spec.strike_annual_rate).max_val(T::from_f64(1e-6));
    let ln_one_plus_k_t = one_plus_k.ln() * t;
    let k_tot = ln_one_plus_k_t.exp();
    let (_, var_cpi) = jarrow_yildirim_yoy_moments(params, 0.0, t);
    let undiscounted = jy_optionlet(
        f_ratio,
        k_tot,
        f_ratio - k_tot,
        jy_total_vol(var_cpi),
        spec.is_cap,
    );
    let imp_ann = (ln_f_ratio / t).exp() - T::one();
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
