use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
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

pub mod yoy_optionlet_stripper;
pub use yoy_optionlet_stripper::*;

pub mod cpi_premium_surface;
pub use cpi_premium_surface::*;

pub mod dated_cpi_option;
pub use dated_cpi_option::*;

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
        let mut slope_curve = scalar_curve.to_ad(&vec![Dual::<1>::from_value(0.02); quotes.len()]);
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
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .curve
            .zero_rates
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let curve = self.curve.to_ad(&vars);
        let out = f(&curve);
        let adj = TapeScope::gradient_from(out);
        let pillar: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let _ = guard.stop();
        let q = &self.sensitivities.transpose() * nalgebra::DVector::from_vec(pillar);
        (out.val, q.iter().copied().collect())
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

// Compile-time Maclaurin coefficients; no factorial work in the hot paths.
const INV_FACTORIAL: [f64; 27] = {
    let mut c = [1.0; 27];
    let mut n = 2;
    while n < c.len() {
        c[n] = c[n - 1] / n as f64;
        n += 1;
    }
    c
};
const DECAY_RATIO_COEFFS: [f64; 25] = {
    let mut c = [1.0; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 1) as f64;
        n += 1;
    }
    c
};

fn lift_series<T: Real>(x: T, value: f64, coefficients: &[f64]) -> T {
    let second_order = T::needs_second_order();
    if !second_order && !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let (mut first, mut second) = (0.0, 0.0);
    for n in (1..coefficients.len()).rev() {
        first = first * x.val() + n as f64 * coefficients[n];
        if second_order && n >= 2 {
            second = second * x.val() + (n * (n - 1)) as f64 * coefficients[n];
        }
    }
    if !second_order {
        T::from_f64(value) + (x - x.val()) * first
    } else {
        T::lift_jet2(
            &[x],
            value,
            &ql_ad::Jet2Term {
                grad: [ql_ad::ScaledJetCoeff::from_f64(first)],
                hess: [[ql_ad::ScaledJetCoeff::from_f64(second)]],
            },
        )
    }
}

fn lift_kernel2<T: Real>(
    x: T,
    y: T,
    scalar: fn(f64, f64) -> f64,
    first: fn(ql_ad::Dual<2>, ql_ad::Dual<2>) -> ql_ad::Dual<2>,
    second: fn(ql_ad::Dual2<2>, ql_ad::Dual2<2>) -> ql_ad::Dual2<2>,
) -> T {
    let (x0, y0) = (x.val(), y.val());
    let value = scalar(x0, y0);
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() && !y.has_nonzero_derivative_lanes() {
            return T::from_f64(value);
        }
        let jet = first(ql_ad::Dual::variable(x0, 0), ql_ad::Dual::variable(y0, 1));
        T::from_f64(value) + (x - x0) * jet.d[0] + (y - y0) * jet.d[1]
    } else {
        let jet = second(ql_ad::Dual2::variable(x0, 0), ql_ad::Dual2::variable(y0, 1));
        T::lift_jet2(
            &[x, y],
            value,
            &ql_ad::Jet2Term {
                grad: jet.d1.map(ql_ad::ScaledJetCoeff::from_f64),
                hess: jet.d2.map(|row| row.map(ql_ad::ScaledJetCoeff::from_f64)),
            },
        )
    }
}

// Carry the rounding residual through (a * (hi + lo) + b) / c. The
// downward recurrence otherwise accumulates more than a few ulps at x=32.
fn moment_step(a: f64, hi: f64, lo: f64, b: f64, c: f64) -> (f64, f64) {
    let product = a * hi;
    let sum = product + b;
    let z = sum - product;
    let error = (product - (sum - z)) + (b - z);
    let tail = a.mul_add(hi, -product) + a * lo + error;
    let q = sum / c;
    let r = ((-q).mul_add(c, sum) + tail) / c;
    let value = q + r;
    (value, (q - value) + r)
}

// M_m(x) = integral_0^1 w^m exp(-x*w) dw, |x| <= 32. Two extra
// moments give exact local derivatives M'_m = -M_(m+1), M''_m = M_(m+2).
fn exponential_moment_values(x: f64) -> [f64; 28] {
    let ex = (-x).exp();
    let mut moments = [0.0; 28];
    let split = if x < 0.0 { (-x) as usize } else { 0 }.min(27);
    if x < 0.0 {
        moments[0] = -(-x).exp_m1() / x;
        let mut lo = 0.0;
        for m in 1..=split {
            (moments[m], lo) = moment_step(m as f64, moments[m - 1], lo, -ex, x);
        }
        if split == 27 {
            return moments;
        }
    }
    // Expansion about w=1. Its 96-term relative tail at |x|=32 is <1e-33;
    // for negative x the upward/downward split keeps each recurrence stable.
    let (mut top, mut lo) = (1.0, 0.0);
    for k in (1..=96).rev() {
        let d = (28 + k) as f64;
        (top, lo) = moment_step(x, top, lo, d, d);
    }
    (moments[27], lo) = moment_step(ex, top, lo, 0.0, 28.0);
    let stop = if x < 0.0 { split + 1 } else { 0 };
    for m in (stop + 1..=27).rev() {
        (moments[m - 1], lo) = moment_step(x, moments[m], lo, ex, m as f64);
    }
    moments
}

fn local_moment_jets<T: Real>(x: T) -> [T; 26] {
    let moments = exponential_moment_values(x.val());
    if !T::needs_second_order() {
        if !x.has_nonzero_derivative_lanes() {
            return std::array::from_fn(|m| T::from_f64(moments[m]));
        }
        let dx = x - x.val();
        std::array::from_fn(|m| T::from_f64(moments[m]) - dx * moments[m + 1])
    } else {
        std::array::from_fn(|m| {
            T::lift_jet2(
                &[x],
                moments[m],
                &ql_ad::Jet2Term {
                    grad: [ql_ad::ScaledJetCoeff::from_f64(-moments[m + 1])],
                    hess: [[ql_ad::ScaledJetCoeff::from_f64(moments[m + 2])]],
                },
            )
        })
    }
}

// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
pub(crate) fn decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        // Retain the original scalar division/Horner order for the primal.
        let mut p = 1.0;
        for n in (2..=25).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p, &DECAY_RATIO_COEFFS)
    } else {
        -(-x).exp_m1() / x
    }
}
const DECAY_MOMENT2_COEFFS: [f64; 25] = {
    let mut c = [0.5; 25];
    let mut n = 1;
    while n < c.len() {
        c[n] = -c[n - 1] / (n + 2) as f64;
        n += 1;
    }
    c
};
pub(crate) fn decay_moment2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut p = 1.0;
        for n in (3..=26).rev() {
            p = 1.0 - x.val() * p / n as f64;
        }
        lift_series(x, p * 0.5, &DECAY_MOMENT2_COEFFS)
    } else {
        (T::one() + (-x).exp_m1() / x) / x
    }
}
fn exponential_moments<T: Real>(x: T) -> [T; 26] {
    if x.val().abs() <= 32.0 {
        return local_moment_jets(x);
    }
    let neg_exp = |w: T| {
        if w.val() > 1500.0 {
            T::zero()
        } else {
            (-w).exp()
        }
    };
    let ex = neg_exp(x);
    let mut moments = [T::zero(); 26];
    moments[0] = decay_ratio(x);
    for m in 1..moments.len() {
        moments[m] = (moments[m - 1] * m as f64 - ex) / x;
    }
    moments
}
fn exponential_b<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    if x.val().abs() <= 32.0 && y.val().abs() <= 0.5 {
        lift_kernel2(
            x,
            y,
            exponential_b_kernel,
            exponential_b_kernel,
            exponential_b_kernel,
        ) * (t * t)
    } else if (x.val() > 8.0 && x.val() + y.val() > 4.0)
        || (x.val().abs() > 32.0 && y.val().abs() <= 0.5)
    {
        // Avoid divided-difference cancellation and underflowed moment coefficients.
        let one_minus_ex = if x.val() > 1500.0 {
            T::one()
        } else {
            -(-x).exp_m1()
        };
        let tail = if y.val() >= -0.5 {
            let x_ex = if x.val() > 1500.0 {
                T::zero()
            } else {
                x * (-x).exp()
            };
            x_ex * decay_ratio(y)
        } else if x.val() > 1500.0 && (x + y).val() > 1500.0 {
            T::zero()
        } else {
            // Combine the exponentials before the negative-y decay ratio can overflow.
            let ex = if x.val() > 1500.0 {
                T::zero()
            } else {
                (-x).exp()
            };
            let exy = if (x + y).val() > 1500.0 {
                T::zero()
            } else {
                (-(x + y)).exp()
            };
            (x * (ex - exy)) / y
        };
        (((one_minus_ex - tail) / x) / (x + y)) * (t * t)
    } else {
        (decay_ratio(x) - decay_ratio(x + y)) / y * (t * t)
    }
}
fn exponential_b_kernel<T: Real>(x: T, y: T) -> T {
    let moments = exponential_moments(x);
    let mut sum = T::zero();
    for n in (0..=24).rev() {
        sum = -y * sum + moments[n + 1] * INV_FACTORIAL[n + 1];
    }
    sum
}
fn integrated_b_product<T: Real>(a: T, b: T, t: f64) -> T {
    let (x, y) = (a * t, b * t);
    let sum = if x.val().abs().min(y.val().abs()) <= 0.5 && x.val().abs().max(y.val().abs()) <= 32.0
    {
        lift_kernel2(x, y, b_product_kernel, b_product_kernel, b_product_kernel)
    } else {
        // Keep wide-seeded quotients in T outside the bounded local kernel.
        b_product_kernel(x, y)
    };
    sum * (t * t * t)
}
fn b_product_kernel<T: Real>(mut x: T, mut y: T) -> T {
    if x.val().abs() > y.val().abs() {
        std::mem::swap(&mut x, &mut y);
    }
    if y.val().abs() <= 0.5 {
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let mut row = T::zero();
            for q in (0..=24 - p).rev() {
                row = -y * row + INV_FACTORIAL[q + 1] / (p + q + 3) as f64;
            }
            sum = -x * sum + row * INV_FACTORIAL[p + 1];
        }
        sum
    } else if x.val().abs() <= 0.5 {
        let moments = exponential_moments(y);
        let mut sum = T::zero();
        for p in (0..=24).rev() {
            let coefficient = (T::from_f64(1.0 / (p + 2) as f64) - moments[p + 1]) / y;
            sum = -x * sum + coefficient * INV_FACTORIAL[p + 1];
        }
        sum
    } else {
        ((T::one() - decay_ratio(x) - decay_ratio(y) + decay_ratio(x + y)) / x) / y
    }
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
        let integral = sig_real2 * exponential_b(p.a_real, p.a_real, t0)
            - rho_rc_sig * jy_b(p.a_real, t0)
            - rho_nr_sig
                * (jy_b(p.a_nom, dt) * jy_b(p.a_real, t0)
                    + (-p.a_nom * dt).exp() * exponential_b(p.a_real, p.a_nom, t0));
        br * integral
    } else {
        T::zero()
    };
    (conv, var)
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
        let st = var.sqrt();
        let price_let = |k_rate: T, omega: f64| {
            let omega_t = T::from_f64(omega);
            if g.val().abs() < 1e-14 {
                return (omega_t * (instrument.spread - k_rate)).max_val(T::zero());
            }
            let strike = ((k_rate - instrument.spread) / g + 1.0).max_val(T::from_f64(1e-8));
            let unit = if st.val() <= 1e-14 {
                (omega_t * (gross - strike)).max_val(T::zero())
            } else {
                let d1 = ((gross / strike).ln() + var * 0.5) / st;
                let d2 = d1 - st;
                omega_t * (gross * (omega_t * d1).norm_cdf() - strike * (omega_t * d2).norm_cdf())
            };
            g * unit
        };
        if let Some(k) = instrument.cap_rate {
            cap_npv += instrument.notional * df * price_let(k, 1.0);
        }
        if let Some(k) = instrument.floor_rate {
            floor_npv += instrument.notional * df * price_let(k, -1.0);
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
            // Black is undefined for non-positive inflation forwards/strikes;
            // use the continuous Bachelier extension in that regime.
            if f.val() <= 0.0 || k.val() <= 0.0 {
                bachelier_price(f, k, sigma, t, df, cap)
            } else {
                black76_price(f, k, sigma, t, df, cap)
            }
        }
        YoYOptionletModel::UnitDisplacedBlack => {
            let fd = f + T::one();
            let kd = k + T::one();
            if fd.val() <= 0.0 || kd.val() <= 0.0 {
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
    let comp_factor = if dz.val().abs() > 1e-7 {
        (one_p_z.powf(tm) - (T::one() + spec.strike_rate).powf(tm)) / dz
    } else {
        let p_tm_m2 = one_p_z.powf(tm - 2.0);
        let p_tm_m1 = p_tm_m2 * one_p_z;
        T::from_f64(tm) * p_tm_m1 - T::from_f64(0.5 * tm * (tm - 1.0)) * p_tm_m2 * dz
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
    let std = var_cpi.max_val(T::from_f64(1e-16)).sqrt();
    let d1 = ((f_ratio / k_tot).ln() + var_cpi * 0.5) / std;
    let d2 = d1 - std;
    let undiscounted = if spec.is_cap {
        f_ratio * d1.norm_cdf() - k_tot * d2.norm_cdf()
    } else {
        k_tot * (-d2).norm_cdf() - f_ratio * (-d1).norm_cdf()
    };
    let imp_ann = (ln_f_ratio / t).exp() - T::one();
    ZciisCapFloorValuation {
        npv: spec.notional * df * undiscounted,
        forward_cpi_ratio: f_ratio,
        strike_growth_factor: k_tot,
        log_cpi_variance: var_cpi,
        implied_annual_inflation_forward: imp_ann,
    }
}

#[cfg(test)]
mod checked_bootstrap_tests {
    use super::*;
    use ql_ad::Dual2;
    use ql_curves::{DiscountCurve, FlatForwardCurve};

    fn seasonality() -> MultiplicativeSeasonality {
        let mut factors = [1.0; 12];
        factors[3] = 1.02;
        factors[6] = 1.01;
        factors[11] = 1.0 / (1.02 * 1.01);
        MultiplicativeSeasonality::new(factors).unwrap()
    }

    fn exact_curve<T: Real>(base: Date, quotes: &[(f64, T)]) -> ZeroInflationCurve<T> {
        let seasonality = seasonality();
        let rates = quotes
            .iter()
            .map(|&(t, k)| {
                let month = base.add_months((t * 12.0).round() as i32, false).month();
                let factor = seasonality.factor_for_month(month)
                    / seasonality.factor_for_month(base.month());
                (T::one() + k) * factor.powf(-1.0 / t) - T::one()
            })
            .collect();
        ZeroInflationCurve::new(
            base,
            100.0,
            quotes.iter().map(|(t, _)| *t).collect(),
            rates,
            Some(seasonality),
        )
    }

    #[test]
    fn sequential_dual_and_dual2_lifts_match_exact_seasonal_curve() {
        let base = Date::from_ymd(2024, 1, 1).unwrap();
        let quotes = [(1.5, 0.021), (3.25, 0.026)];
        let q1: Vec<_> = quotes
            .iter()
            .enumerate()
            .map(|(i, &(t, k))| (t, Dual::<3>::variable(k, i)))
            .collect();
        let d1 = FlatForwardCurve::new(base, Dual::variable(0.02, 2));
        let curve1 = ZeroInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            &d1,
            &q1,
            Some(seasonality()),
        )
        .unwrap();
        let exact1 = exact_curve(base, &q1);
        let q2: Vec<_> = quotes
            .iter()
            .enumerate()
            .map(|(i, &(t, k))| (t, Dual2::<3>::variable(k, i)))
            .collect();
        let d2 = FlatForwardCurve::new(base, Dual2::variable(0.02, 2));
        let curve2 = ZeroInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            &d2,
            &q2,
            Some(seasonality()),
        )
        .unwrap();
        let exact2 = exact_curve(base, &q2);
        for t in [0.5, 1.5, 2.25, 3.25, 5.0] {
            let actual1 = curve1.forward_cpi(t, None);
            let expected1 = exact1.forward_cpi(t, None);
            let actual2 = curve2.forward_cpi(t, None);
            let expected2 = exact2.forward_cpi(t, None);
            assert!((actual1.val - expected1.val).abs() < 1e-12);
            assert!((actual2.val - expected2.val).abs() < 1e-12);
            for i in 0..3 {
                assert!((actual1.d[i] - expected1.d[i]).abs() < 1e-10);
                assert!((actual2.d1[i] - expected2.d1[i]).abs() < 1e-10);
                for j in 0..3 {
                    assert!((actual2.d2[i][j] - expected2.d2[i][j]).abs() < 1e-10);
                }
            }
        }
        for &(t, k) in &q2 {
            let residual =
                curve2.pillar_residual(t, d2.discount_factor(t), (Dual2::one() + k).powf(t));
            assert!(residual.val.abs() < 1e-12);
            assert!(residual.d1.iter().all(|x| x.abs() < 1e-11));
            assert!(residual.d2.iter().flatten().all(|x| x.abs() < 1e-11));
        }
        let discount = DiscountCurve::new(
            base,
            vec![1.5, 3.25],
            vec![(-0.03_f64).exp(), (-0.065_f64).exp()],
        );
        let calibrated = CalibratedInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            discount,
            &quotes,
            Some(seasonality()),
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (calibrated.sensitivities[(i, j)] - curve1.zero_rates[i].d[j]).abs() < 1e-12
                );
            }
        }
    }

    #[test]
    fn checked_bootstrap_rejects_invalid_and_unidentifiable_pillars() {
        let base = Date::from_ymd(2024, 1, 1).unwrap();
        let discount = FlatForwardCurve::new(base, 0.02);
        for quotes in [
            vec![],
            vec![(f64::NAN, 0.02)],
            vec![(f64::INFINITY, 0.02)],
            vec![(1.0, f64::NAN)],
            vec![(1.0, -1.0)],
            vec![(1.0, 0.02), (1.0, 0.03)],
            vec![(1e-14, 0.02)],
            vec![(1.0, 3.0)],
        ] {
            assert!(matches!(
                ZeroInflationCurve::bootstrap_with_seasonality(
                    base, 100.0, &discount, &quotes, None
                ),
                Err(InflationError::InvalidCurve)
            ));
        }
        for base_cpi in [0.0, f64::NAN] {
            assert!(matches!(
                ZeroInflationCurve::bootstrap_with_seasonality(
                    base,
                    base_cpi,
                    &discount,
                    &[(1.0, 0.02)],
                    None
                ),
                Err(InflationError::InvalidCurve)
            ));
        }
        let tiny_discount = FlatForwardCurve::new(base, 50.0);
        assert!(matches!(
            ZeroInflationCurve::bootstrap_with_seasonality(
                base,
                100.0,
                &tiny_discount,
                &[(1.0, 0.02)],
                None
            ),
            Err(InflationError::InvalidCurve)
        ));
        let mut invalid_quote = Dual2::<1>::variable(0.02, 0);
        invalid_quote.d2[0][0] = f64::NAN;
        let ad_discount = FlatForwardCurve::new(base, Dual2::from_value(0.02));
        assert!(matches!(
            ZeroInflationCurve::bootstrap_with_seasonality(
                base,
                100.0,
                &ad_discount,
                &[(1.0, invalid_quote)],
                None
            ),
            Err(InflationError::InvalidCurve)
        ));
    }
}

#[cfg(test)]
mod scalar_jet_tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope, TapeVar};

    fn close(actual: f64, expected: f64) {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 5e-13 * expected.abs().max(1e-300),
            "{actual:e} != {expected:e}"
        );
    }

    fn close_jet(actual: Dual2<2>, expected: Dual2<2>, relative: f64, absolute: f64) {
        let lanes = |jet: Dual2<2>| {
            std::iter::once(jet.val)
                .chain(jet.d1)
                .chain(jet.d2.into_iter().flatten())
        };
        for (actual, expected) in lanes(actual).zip(lanes(expected)) {
            assert!(
                actual.is_finite()
                    && (actual == expected
                        || (actual - expected).abs() < absolute + relative * expected.abs()),
                "{actual:e} != {expected:e} (relative {relative:e}, absolute {absolute:e})"
            );
        }
    }

    fn recorded_difference_jet(x: f64, y: f64, scale: f64) -> Dual2<2> {
        let _guard = TapeScope::guard_with_hessian();
        let inputs = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
        let output = kernel(inputs[0] * scale + x, inputs[1] * scale + y, 1);
        let (val, d1, d2) = TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
        Dual2 {
            val,
            d1: [d1[0], d1[1]],
            d2: [[d2[0][0], d2[0][1]], [d2[1][0], d2[1][1]]],
        }
    }

    #[test]
    fn local_series_preserve_legacy_primals_and_curved_seeds() {
        for k in -1000..=1000 {
            let x = k as f64 / 2000.0;
            let mut ratio = 1.0;
            for n in (2..=25).rev() {
                ratio = 1.0 - x * ratio / n as f64;
            }
            assert_eq!(decay_ratio(x).to_bits(), ratio.to_bits());
            let mut moment = 1.0;
            for n in (3..=26).rev() {
                moment = 1.0 - x * moment / n as f64;
            }
            assert_eq!(decay_moment2(x).to_bits(), (moment * 0.5).to_bits());
        }
        for x in [-0.5, -0.125, 0.0, 0.125, 0.5] {
            let unit = decay_ratio(Dual2::<1>::variable(x, 0));
            let first = decay_ratio(Dual::<1>::variable(x, 0));
            assert_eq!(unit.val.to_bits(), decay_ratio(x).to_bits());
            assert_eq!(first.val.to_bits(), unit.val.to_bits());
            close(first.d[0], unit.d1[0]);
            let curved = decay_ratio(Dual2 {
                val: x,
                d1: [0.0],
                d2: [[1e300]],
            });
            close(curved.d2[0][0], unit.d1[0] * 1e300);
            let scaled = decay_ratio(Dual2 {
                val: x,
                d1: [1e150],
                d2: [[0.0]],
            });
            close(scaled.d2[0][0], unit.d2[0][0] * 1e300);
        }
    }

    fn kernel<T: Real>(x: T, y: T, kind: usize) -> T {
        if kind == 0 {
            integrated_b_product(x, y, 1.0)
        } else {
            exponential_b(x, y, 1.0)
        }
    }

    #[test]
    fn local_bivariate_jets_match_integrals_and_backend_primals() {
        for (x, y) in [(8.0_f64, 1.0_f64), (9.0, -5.0), (32.0, 0.25), (40.0, -0.5)] {
            for neighbors in [
                [(x.next_down(), y), (x, y), (x.next_up(), y)],
                [(x, y.next_down()), (x, y), (x, y.next_up())],
            ] {
                let second = neighbors
                    .map(|(x, y)| kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), 1));
                let recorded = neighbors.map(|(x, y)| recorded_difference_jet(x, y, 1.0));
                for i in 0..3 {
                    close_jet(recorded[i], second[i], 0.0, 1e-14);
                }
                for jets in [second, recorded] {
                    close_jet(jets[0], jets[1], 0.0, 1e-14);
                    close_jet(jets[2], jets[1], 0.0, 1e-14);
                    close_jet(jets[0], jets[2], 0.0, 1e-14);
                }
            }
        }

        let check_reference = |actual: f64, expected: f64| {
            assert!(
                actual.is_finite() && (actual - expected).abs() < 1e-13 * expected.abs(),
                "{actual:e} != {expected:e}"
            );
        };

        // Independent 200-digit integrals: value, gradient, xx/xy/yy Hessian.
        for (kind, [x, y], expected, exact_primals) in [
            (
                0,
                [0.0, 0.0],
                [
                    0.3333333333333333,
                    -0.125,
                    -0.125,
                    0.06666666666666667,
                    0.05,
                    0.06666666666666667,
                ],
                true,
            ),
            (
                0,
                [0.25, -0.375],
                [
                    0.35114327639082904,
                    -0.12774868224786415,
                    -0.13877497964212732,
                    0.06700283268809935,
                    0.05381494169248341,
                    0.07624001101980897,
                ],
                true,
            ),
            (
                0,
                [0.125, 32.0],
                [
                    0.014963406336505993,
                    -0.004893741609078417,
                    -0.00046571021732913747,
                    0.002416696640991501,
                    0.00015284094286029904,
                    2.8929462590673365e-05,
                ],
                true,
            ),
            (
                0,
                [0.125, -32.0],
                [
                    70352496779.12737,
                    -33420874142.669083,
                    -66022444361.53072,
                    21405555071.779434,
                    31394845559.06741,
                    62092038695.07398,
                ],
                true,
            ),
            (
                0,
                [0.5, 0.5000000000000001],
                [
                    0.23297279071636548,
                    -0.07964588516439457,
                    -0.07964588516439457,
                    0.040183327342607926,
                    0.029103554363269907,
                    0.040183327342607926,
                ],
                true,
            ),
            (
                1,
                [0.0, 0.0],
                [
                    0.5,
                    -0.3333333333333333,
                    -0.16666666666666666,
                    0.25,
                    0.125,
                    0.08333333333333333,
                ],
                true,
            ),
            (
                1,
                [-32.0, 0.5],
                [
                    1894330641102.3872,
                    -1836641168870.672,
                    -844341971264.6993,
                    1782461519745.3303,
                    819368876057.3031,
                    523454423374.75616,
                ],
                true,
            ),
            (
                1,
                [32.0, -0.5],
                [
                    0.000992063492062958,
                    -6.249606323955932e-05,
                    -3.149407911282732e-05,
                    5.905628022611631e-06,
                    2.9838140426504553e-06,
                    1.999624070459825e-06,
                ],
                true,
            ),
            (
                1,
                [0.25, -0.375],
                [
                    0.48104201818728004,
                    -0.319206105828863,
                    -0.16705229352118997,
                    0.23874665632370348,
                    0.12532124421900645,
                    0.08559196098296128,
                ],
                true,
            ),
            // Mixed-sign tails must not form an overflowing decay ratio.
            (
                1,
                [720.0, -715.0],
                [
                    2.758930373584532e-4,
                    -5.367966952150183e-5,
                    -5.32965030529525e-5,
                    1.9588199062801503e-5,
                    1.9513130096152727e-5,
                    1.9439125429601114e-5,
                ],
                false,
            ),
            (
                1,
                [800.0, -795.0],
                [
                    2.4830491899394076e-4,
                    -4.8278402792728916e-5,
                    -4.796803497009503e-5,
                    1.7617061361032329e-5,
                    1.7556338723871664e-5,
                    1.7496391972742782e-5,
                ],
                false,
            ),
            (
                1,
                [1501.0, -1496.0],
                [
                    1.3234370861087018e-4,
                    -2.565671715760399e-5,
                    -2.5568548804551215e-5,
                    9.362010091485105e-6,
                    9.34486027480822e-6,
                    9.327827934934225e-6,
                ],
                false,
            ),
        ] {
            let expected = Dual2 {
                val: expected[0],
                d1: [expected[1], expected[2]],
                d2: [[expected[3], expected[4]], [expected[4], expected[5]]],
            };
            let value = kernel(x, y, kind);
            let first = kernel(Dual::<2>::variable(x, 0), Dual::variable(y, 1), kind);
            let second = kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), kind);
            let constant = kernel(TapeVar::from_f64(x), TapeVar::from_f64(y), kind);
            check_reference(value, expected.val);
            for primal in [first.val, second.val, constant.val] {
                if exact_primals {
                    assert_eq!(primal.to_bits(), value.to_bits());
                }
                check_reference(primal, expected.val);
            }
            close_jet(second, expected, 1e-13, 0.0);
            for i in 0..2 {
                check_reference(first.d[i], expected.d1[i]);
            }
            for hessian in [false, true] {
                let _guard = if hessian {
                    TapeScope::guard_with_hessian()
                } else {
                    TapeScope::guard()
                };
                let inputs = TapeScope::with_active(|t| [t.input(x), t.input(y)]);
                let output: TapeVar = kernel(inputs[0], inputs[1], kind);
                if exact_primals {
                    assert_eq!(output.val.to_bits(), value.to_bits());
                }
                check_reference(output.val, expected.val);
                let gradient = TapeScope::gradient_from(output);
                for i in 0..2 {
                    check_reference(gradient.gradient(inputs[i]), expected.d1[i]);
                }
                if hessian {
                    let (_, _, h) =
                        TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
                    for (a, b) in h.iter().flatten().zip(expected.d2.iter().flatten()) {
                        check_reference(*a, *b);
                    }
                }
            }
        }
    }

    #[test]
    fn local_lifts_and_large_argument_quotients_keep_extreme_seed_scale() {
        for kind in 0..2 {
            let unit = kernel(
                Dual2::<2>::variable(0.125, 0),
                Dual2::variable(0.375, 1),
                kind,
            );
            let curved = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [0.0],
                    d2: [[1e300]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [0.0],
                    d2: [[-2.5e299]],
                },
                kind,
            );
            close(curved.d2[0][0], (unit.d1[0] - 0.25 * unit.d1[1]) * 1e300);
            let scaled = kernel(
                Dual2 {
                    val: 0.125,
                    d1: [1e150],
                    d2: [[0.0]],
                },
                Dual2 {
                    val: 0.375,
                    d1: [-2.5e149],
                    d2: [[0.0]],
                },
                kind,
            );
            close(
                scaled.d2[0][0],
                (unit.d2[0][0] - 0.5 * unit.d2[0][1] + 0.0625 * unit.d2[1][1]) * 1e300,
            );
            for x in [0.0, 2.0] {
                let c = if kind == 0 {
                    if x == 0.0 {
                        0.5
                    } else {
                        (1.0 - decay_ratio(x)) / x
                    }
                } else {
                    decay_ratio(x)
                };
                let large = kernel(
                    Dual2::from_value(x),
                    Dual2 {
                        val: 1e150,
                        d1: [1e300],
                        d2: [[0.0]],
                    },
                    kind,
                );
                close(large.val, c * 1e-150);
                close(large.d1[0], -c);
                close(large.d2[0][0], 2.0 * c * 1e150);
            }
        }

        let large = Dual2 {
            val: 1e150,
            d1: [1e150],
            d2: [[1e300]],
        };
        let moment = decay_moment2(large);
        close(moment.val, 1e-150);
        close(moment.d1[0], -1e-150);
        close(moment.d2[0][0], -1.0);
        for (other, coefficient) in [(0.0, 0.5), (2.5, (1.0 - decay_ratio(2.5)) / 2.5)] {
            let product = integrated_b_product(large, Dual2::from_value(other), 1.0);
            close(product.val, coefficient * 1e-150);
            close(product.d1[0], -coefficient * 1e-150);
            close(product.d2[0][0], -coefficient);
        }
        let square = integrated_b_product(large, large, 1.0);
        close(square.val, 1e-300);
        close(square.d1[0], -2e-300);
        close(square.d2[0][0], -2e-150);

        // Divided-difference moments preserve wide derivative seeds without overflow or underflow.
        let expected = Dual2 {
            val: 1e-300,
            d1: [-2e-300, -1e-300],
            d2: [[6e-300, 3e-300], [3e-300, 2e-300]],
        };
        let recorded = [-1.0, 0.25, 0.5, 0.5_f64.next_up(), 2.5].map(|y| {
            let x = Dual2::<2> {
                val: 1e150,
                d1: [1e150, 0.0],
                d2: [[0.0; 2]; 2],
            };
            let y = Dual2::<2> {
                val: y,
                d1: [0.0, 1e150],
                d2: [[0.0; 2]; 2],
            };
            close_jet(kernel(x, y, 1), expected, 1e-13, 0.0);
            recorded_difference_jet(x.val, y.val, 1e150)
        });
        for jet in recorded {
            close_jet(jet, expected, 1e-13, 0.0);
        }
    }
}
