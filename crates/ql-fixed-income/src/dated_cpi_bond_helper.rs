//! `DatedCpiBondCurveHelper` (`CPIBondHelper`) discount-curve bootstrap helper and
//! piecewise zero-inflation (`MonthlyZeroCurve`) calibration from settled `DatedCpiBond` linkers.

use crate::{CpiBondDates, CpiBondPrincipal, DatedCpiBond, DatedCpiBondError};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{
    DiscountCurve, InterestRateError, SingleCurveHelper, SingleCurveJet2Evaluator,
    YieldTermStructure,
};
use ql_inflation::{
    CpiInterpolation, DatedCpiError, DatedMultiplicativeSeasonality, MonthlyCpiHistory,
    MonthlyZeroCurve, MonthlyZeroError, MonthlyZeroPillar, MonthlyZeroTerms, cpi_month_offset,
};
use ql_instruments::{DatedBondPrice, DatedFixedBondError};
use ql_time::{Date, DayCounter};
use std::{any::Any, sync::Arc};
use thiserror::Error;

/// Market quote convention for a settled [`DatedCpiBond`] linker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiBondMarketQuote<T = f64> {
    /// Clean or dirty price per 100 face in nominal currency (matching QuantLib `CPIBondHelper`).
    Nominal(DatedBondPrice<T>),
    /// Clean or dirty price per 100 real par (matching TIPS / UK linker convention and [`crate::CpiBondQuote::to_real`]).
    Real(DatedBondPrice<T>),
}

impl<T: Copy> CpiBondMarketQuote<T> {
    pub fn raw_value(self) -> T {
        match self {
            Self::Nominal(DatedBondPrice::Clean(x) | DatedBondPrice::Dirty(x))
            | Self::Real(DatedBondPrice::Clean(x) | DatedBondPrice::Dirty(x)) => x,
        }
    }

    pub fn is_clean(self) -> bool {
        matches!(
            self,
            Self::Nominal(DatedBondPrice::Clean(_)) | Self::Real(DatedBondPrice::Clean(_))
        )
    }

    pub fn is_real(self) -> bool {
        matches!(self, Self::Real(_))
    }

    pub fn map_value<U>(self, f: impl FnOnce(T) -> U) -> CpiBondMarketQuote<U> {
        match self {
            Self::Nominal(DatedBondPrice::Clean(x)) => {
                CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(f(x)))
            }
            Self::Nominal(DatedBondPrice::Dirty(x)) => {
                CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(f(x)))
            }
            Self::Real(DatedBondPrice::Clean(x)) => {
                CpiBondMarketQuote::Real(DatedBondPrice::Clean(f(x)))
            }
            Self::Real(DatedBondPrice::Dirty(x)) => {
                CpiBondMarketQuote::Real(DatedBondPrice::Dirty(f(x)))
            }
        }
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum CpiBondHelperError {
    #[error("invalid CPI bond curve helper terms, dates, or non-identifying linker ladder")]
    InvalidTerms,
    #[error("required future CPI projection curve was not supplied")]
    MissingInflationProjection,
    #[error("linker zero-inflation calibration did not converge")]
    NoConvergence,
    #[error("unrepresentable CPI bond helper quote or residual")]
    InvalidValue,
    #[error(transparent)]
    Bond(#[from] DatedCpiBondError),
    #[error(transparent)]
    FixedBond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
}

/// Binds a settled [`DatedCpiBond`] linker to a clean or dirty quote (in nominal or real
/// quote convention) to bootstrap an implied nominal or real [`DiscountCurve`].
///
/// Implements [`SingleCurveHelper`] with exact [`SingleCurveHelper::residual_curve_dual`],
/// [`SingleCurveHelper::residual_curve_jet2`], and [`SingleCurveHelper::boxed_jet2_evaluator`]
/// so [`ql_curves::CalibratedCurveSystem`] first-order DV01 and second-order `Dual2<2>` quote
/// Hessians work out of the box.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCpiBondCurveHelper {
    settlement: Date,
    latest_payment: Date,
    curve_clock: DayCounter,
    payments_per_100: Vec<(Date, f64)>,
    accrued_deduction: f64,
    quote: CpiBondMarketQuote<f64>,
    quote_scalar: f64,
}

/// Alias matching QuantLib's `CPIBondHelper` naming.
pub type CpiBondHelper = DatedCpiBondCurveHelper;

impl DatedCpiBondCurveHelper {
    /// Construct a helper bootstrapping an implied **nominal** [`DiscountCurve`] given fixed
    /// historical fixings and an optional [`MonthlyZeroCurve`] projection (matching QuantLib `CPIBondHelper`).
    pub fn try_new(
        bond: &DatedCpiBond,
        as_of: Date,
        settlement: Date,
        curve_clock: DayCounter,
        history: &MonthlyCpiHistory,
        cpi_curve: Option<&MonthlyZeroCurve<f64>>,
        quote: CpiBondMarketQuote<f64>,
    ) -> Result<Self, CpiBondHelperError> {
        let quote_scalar = quote.raw_value();
        if !quote_scalar.is_finite() {
            return Err(CpiBondHelperError::InvalidValue);
        }
        let forecast = |d: Date| -> Result<f64, CpiBondHelperError> {
            match cpi_curve {
                Some(c) => Ok(c.monthly_level(d)?),
                None => Err(CpiBondHelperError::MissingInflationProjection),
            }
        };
        let projected = bond.project_settlement(as_of, settlement, history, forecast)?;
        let flows = projected.cashflows();
        let latest_payment = flows
            .last()
            .ok_or(DatedCpiBondError::NotTradable)?
            .payment_date;
        let face = bond.terms().face;
        if !face.is_finite() || face <= 0. {
            return Err(CpiBondHelperError::InvalidTerms);
        }

        let unit_divisor = if quote.is_real() {
            let ir = bond.index_ratio(settlement, as_of, history, forecast)?;
            if !ir.is_finite() || ir <= 0. {
                return Err(CpiBondHelperError::InvalidValue);
            }
            ir
        } else {
            1.0
        };

        let mut payments_per_100 = Vec::with_capacity(flows.len());
        for flow in flows {
            if flow.amount == 0.0 && flow.payment_date != latest_payment {
                continue;
            }
            let amt = (flow.amount / face) * (100.0 / unit_divisor);
            if !amt.is_finite() {
                return Err(CpiBondHelperError::InvalidValue);
            }
            payments_per_100.push((flow.payment_date, amt));
        }

        let accrued_deduction = if quote.is_clean() {
            let acc = projected.accrued_per_100() / unit_divisor;
            if !acc.is_finite() {
                return Err(CpiBondHelperError::InvalidValue);
            }
            acc
        } else {
            0.0
        };

        Ok(Self {
            settlement,
            latest_payment,
            curve_clock,
            payments_per_100,
            accrued_deduction,
            quote,
            quote_scalar,
        })
    }

    /// Construct a helper bootstrapping an implied **real** [`DiscountCurve`] directly from
    /// the linker's real cashflows (requiring no inflation curve when `quote` is [`CpiBondMarketQuote::Real`]).
    pub fn try_new_real_curve(
        bond: &DatedCpiBond,
        as_of: Date,
        settlement: Date,
        curve_clock: DayCounter,
        history: &MonthlyCpiHistory,
        cpi_curve: Option<&MonthlyZeroCurve<f64>>,
        quote: CpiBondMarketQuote<f64>,
    ) -> Result<Self, CpiBondHelperError> {
        let quote_scalar = quote.raw_value();
        if !quote_scalar.is_finite() {
            return Err(CpiBondHelperError::InvalidValue);
        }
        if settlement < as_of || bond.terms().principal != CpiBondPrincipal::Full {
            return Err(CpiBondHelperError::InvalidTerms);
        }
        let real_bond = bond.real_bond();
        let face = real_bond.outstanding_face(settlement)?;
        let flows = real_bond.cashflows();
        let latest_payment = flows
            .last()
            .ok_or(DatedCpiBondError::NotTradable)?
            .payment_date;
        if latest_payment <= settlement {
            return Err(DatedCpiBondError::NotTradable.into());
        }

        let unit_multiplier = if quote.is_real() {
            1.0
        } else {
            let ir = bond.index_ratio(settlement, as_of, history, |d| match cpi_curve {
                Some(c) => Ok::<f64, CpiBondHelperError>(c.monthly_level(d)?),
                None => Err(CpiBondHelperError::MissingInflationProjection),
            })?;
            if !ir.is_finite() || ir <= 0. {
                return Err(CpiBondHelperError::InvalidValue);
            }
            ir
        };

        let mut payments_per_100 = Vec::new();
        for flow in &flows[flows.partition_point(|cf| cf.payment_date <= settlement)..] {
            if flow
                .coupon
                .and_then(|c| c.ex_coupon_date)
                .is_some_and(|ex| settlement >= ex)
            {
                continue;
            }
            let amt = (flow.amount / face) * (100.0 * unit_multiplier);
            if !amt.is_finite() {
                return Err(CpiBondHelperError::InvalidValue);
            }
            payments_per_100.push((flow.payment_date, amt));
        }
        if payments_per_100.is_empty() {
            return Err(DatedCpiBondError::NotTradable.into());
        }

        let accrued_deduction = if quote.is_clean() {
            let acc = real_bond.accrued_per_100(settlement)? * unit_multiplier;
            if !acc.is_finite() {
                return Err(CpiBondHelperError::InvalidValue);
            }
            acc
        } else {
            0.0
        };

        Ok(Self {
            settlement,
            latest_payment,
            curve_clock,
            payments_per_100,
            accrued_deduction,
            quote,
            quote_scalar,
        })
    }

    pub fn settlement_date(&self) -> Date {
        self.settlement
    }

    pub fn latest_payment_date(&self) -> Date {
        self.latest_payment
    }

    pub fn quote(&self) -> CpiBondMarketQuote<f64> {
        self.quote
    }

    pub fn implied_quote<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, CpiBondHelperError> {
        TapeScope::rollback_on_err(|| {
            let reference = curve.reference_date();
            if reference > self.settlement {
                return Err(CpiBondHelperError::InvalidTerms);
            }
            let df = |date: Date| -> Result<T, CpiBondHelperError> {
                let t = self.curve_clock.year_fraction(reference, date, None, None);
                if !t.is_finite() || t < 0.0 {
                    return Err(CpiBondHelperError::InvalidTerms);
                }
                let d = curve.discount_factor(t);
                if !d.all_lanes_finite() || d.val() <= 0.0 {
                    return Err(InterestRateError::InvalidFactor.into());
                }
                Ok(d)
            };
            let settlement_df = df(self.settlement)?;
            let mut dirty = T::zero();
            for &(date, amount) in &self.payments_per_100 {
                dirty += (df(date)? / settlement_df) * amount;
            }
            let value = dirty - self.accrued_deduction;
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(CpiBondHelperError::InvalidValue)
        })
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, CpiBondHelperError> {
        TapeScope::rollback_on_err(|| {
            let r = self.implied_quote(curve)? - self.quote_scalar;
            r.all_lanes_finite()
                .then_some(r)
                .ok_or(CpiBondHelperError::InvalidValue)
        })
    }
}

impl SingleCurveHelper for DatedCpiBondCurveHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_clock
            .year_fraction(reference_date, self.latest_payment, None, None)
    }

    fn quote_value(&self) -> f64 {
        self.quote_scalar
    }

    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
        self.residual(curve).unwrap_or(f64::NAN)
    }

    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(curve)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }

    fn residual_curve_jet2(
        &self,
        curve: &DiscountCurve<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(curve) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }

    fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_curve_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }

    fn residual_yts(&self, curve: &dyn YieldTermStructure<f64>) -> Option<f64> {
        Some(self.residual(&curve).unwrap_or(f64::NAN))
    }

    fn residual_yts_dual(&self, curve: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
        Some(
            self.residual(&curve)
                .unwrap_or_else(|_| Dual::from_value(f64::NAN)),
        )
    }

    fn residual_yts_jet2(
        &self,
        curve: &dyn YieldTermStructure<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(&curve) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }

    fn boxed_yts_jet2_evaluator(&self) -> Option<ql_curves::SingleCurveYtsJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_yts_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }
}

// =============================================================================
// Linker-Implied Zero-Inflation Curve Bootstrap (`bootstrap_cpi_curve_from_linkers`)
// =============================================================================

struct PrimalYieldAdapter<'a, T: Real, D: YieldTermStructure<T> + ?Sized>(
    &'a D,
    std::marker::PhantomData<T>,
);

impl<T: Real, D: YieldTermStructure<T> + ?Sized> YieldTermStructure<f64>
    for PrimalYieldAdapter<'_, T, D>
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

struct FrozenScalarDiscount<'a>(&'a dyn YieldTermStructure<f64>);

impl<T: Real> YieldTermStructure<T> for FrozenScalarDiscount<'_> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        T::from_f64(self.0.instantaneous_forward(t))
    }
}

fn checked_lu(
    j: DMatrix<f64>,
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

fn resolve_linker_pillar(
    bond: &DatedCpiBond,
    mode: MonthlyZeroPillar,
) -> Result<(Date, Date), CpiBondHelperError> {
    let end = *bond
        .observations()
        .last()
        .ok_or(CpiBondHelperError::InvalidTerms)?;
    let left = end.first_month();
    let latest = if bond.terms().interpolation == CpiInterpolation::Linear {
        cpi_month_offset(left, 1)?
    } else {
        left
    };
    let pillar = match mode {
        MonthlyZeroPillar::LastUsed => end.latest_month(),
        MonthlyZeroPillar::Dominant => {
            if end.second_month().is_some_and(|(_, w)| w > 0.5) {
                latest
            } else {
                left
            }
        }
    };
    Ok((pillar, latest))
}

/// Settled [`DatedCpiBond`] quote helper for calibrating a piecewise [`MonthlyZeroCurve`].
#[derive(Clone, Debug)]
pub struct DatedCpiLinkerQuote<T: Real = f64> {
    bond: DatedCpiBond,
    settlement: Date,
    quote: CpiBondMarketQuote<T>,
    pillar: Date,
    latest: Date,
}

impl<T: Real> DatedCpiLinkerQuote<T> {
    pub fn new(
        bond: DatedCpiBond,
        settlement: Date,
        quote: CpiBondMarketQuote<T>,
        mode: MonthlyZeroPillar,
    ) -> Result<Self, CpiBondHelperError> {
        TapeScope::rollback_on_err(|| {
            let q = quote.raw_value();
            if !q.all_lanes_finite() || q.val() <= 0.0 {
                return Err(CpiBondHelperError::InvalidTerms);
            }
            if settlement < bond.terms().issue_date
                || bond
                    .real_cashflows()
                    .last()
                    .is_none_or(|f| f.payment_date <= settlement)
            {
                return Err(DatedCpiBondError::NotTradable.into());
            }
            let (pillar, latest) = resolve_linker_pillar(&bond, mode)?;
            Ok(Self {
                bond,
                settlement,
                quote,
                pillar,
                latest,
            })
        })
    }

    pub fn bond(&self) -> &DatedCpiBond {
        &self.bond
    }
    pub fn settlement_date(&self) -> Date {
        self.settlement
    }
    pub fn quote(&self) -> CpiBondMarketQuote<T> {
        self.quote
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    pub fn implied_quote<D: YieldTermStructure<T> + ?Sized>(
        &self,
        cpi_curve: &MonthlyZeroCurve<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        nominal_discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, CpiBondHelperError> {
        TapeScope::rollback_on_err(|| {
            let book = as_of.max(nominal_discount.reference_date());
            if self.settlement < book {
                return Err(CpiBondHelperError::InvalidTerms);
            }
            let dates = CpiBondDates {
                book,
                settlement: self.settlement,
                include_book_date_cash: false,
            };
            let v = self.bond.price(
                as_of,
                history,
                nominal_discount,
                discount_clock,
                dates,
                |d| Ok::<T, CpiBondHelperError>(cpi_curve.monthly_level(d)?),
            )?;
            let nom_q = v.nominal_quote.ok_or(DatedCpiBondError::NotTradable)?;
            let imp = match self.quote {
                CpiBondMarketQuote::Nominal(DatedBondPrice::Clean(_)) => nom_q.clean_per_100,
                CpiBondMarketQuote::Nominal(DatedBondPrice::Dirty(_)) => nom_q.dirty_per_100,
                CpiBondMarketQuote::Real(DatedBondPrice::Clean(_)) => {
                    let ir = self
                        .bond
                        .index_ratio(self.settlement, as_of, history, |d| {
                            Ok::<T, CpiBondHelperError>(cpi_curve.monthly_level(d)?)
                        })?;
                    nom_q.to_real(ir)?.clean_per_100
                }
                CpiBondMarketQuote::Real(DatedBondPrice::Dirty(_)) => {
                    let ir = self
                        .bond
                        .index_ratio(self.settlement, as_of, history, |d| {
                            Ok::<T, CpiBondHelperError>(cpi_curve.monthly_level(d)?)
                        })?;
                    nom_q.to_real(ir)?.dirty_per_100
                }
            };
            imp.all_lanes_finite()
                .then_some(imp)
                .ok_or(CpiBondHelperError::InvalidValue)
        })
    }
}

/// Calibrated `f64` zero-inflation curve from ordered linker quotes with cached IFT Jacobian inverse.
#[derive(Clone, Debug)]
pub struct CalibratedLinkerCpiCurve {
    pub curve: MonthlyZeroCurve<f64>,
    /// $d(\text{non-base raw rate knots}) / d(\text{linker market quotes})$, in supplied pillar order.
    pub quote_sensitivity: DMatrix<f64>,
}

impl CalibratedLinkerCpiCurve {
    pub fn with_quote_seeds<const N: usize>(
        &self,
        quotes: &[[f64; N]],
    ) -> Result<MonthlyZeroCurve<Dual<N>>, CpiBondHelperError> {
        let data = self.curve.rates();
        let n = data.len() - 1;
        if quotes.len() != n
            || self.quote_sensitivity.shape() != (n, n)
            || quotes.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(CpiBondHelperError::InvalidTerms);
        }
        let pillar_rates: Vec<Dual<N>> = data[1..]
            .iter()
            .enumerate()
            .map(|(row, &val)| Dual {
                val,
                d: std::array::from_fn(|k| {
                    (0..n).fold(0.0, |acc, col| {
                        self.quote_sensitivity[(row, col)].mul_add(quotes[col][k], acc)
                    })
                }),
            })
            .collect();
        let base_rate = Dual {
            val: data[0],
            d: pillar_rates[0].d,
        };
        let rates = std::iter::once(base_rate).chain(pillar_rates).collect();
        Ok(MonthlyZeroCurve::new_with_seasonality(
            self.curve.terms().clone(),
            self.curve.dates().to_vec(),
            rates,
            self.curve.dated_seasonality().cloned(),
        )?)
    }

    pub fn fit(
        terms: MonthlyZeroTerms,
        as_of: Date,
        history: &MonthlyCpiHistory,
        nominal_discount: &dyn YieldTermStructure<f64>,
        discount_clock: &DayCounter,
        helpers: &[DatedCpiLinkerQuote<f64>],
    ) -> Result<Self, CpiBondHelperError> {
        Self::fit_with_seasonality(
            terms,
            as_of,
            history,
            nominal_discount,
            discount_clock,
            helpers,
            None,
        )
    }

    pub fn fit_with_seasonality(
        terms: MonthlyZeroTerms,
        as_of: Date,
        history: &MonthlyCpiHistory,
        nominal_discount: &dyn YieldTermStructure<f64>,
        discount_clock: &DayCounter,
        helpers: &[DatedCpiLinkerQuote<f64>],
        seasonality: Option<DatedMultiplicativeSeasonality>,
    ) -> Result<Self, CpiBondHelperError> {
        let n = helpers.len();
        if n == 0
            || helpers
                .iter()
                .any(|h| &h.bond.terms().index != history.index())
            || helpers[0].pillar <= terms.base_month
            || helpers.windows(2).any(|w| w[0].pillar >= w[1].pillar)
            || history
                .index()
                .historical_level(terms.base_month, as_of, history)?
                != Some(terms.base_cpi)
        {
            return Err(CpiBondHelperError::InvalidTerms);
        }

        let dates: Vec<Date> = std::iter::once(terms.base_month)
            .chain(helpers.iter().map(|h| h.pillar))
            .collect();
        let build_curve = |rates: &[f64]| -> Result<MonthlyZeroCurve<f64>, CpiBondHelperError> {
            Ok(MonthlyZeroCurve::new_with_seasonality(
                terms.clone(),
                dates.clone(),
                std::iter::once(rates[0])
                    .chain(rates.iter().copied())
                    .collect(),
                seasonality.clone(),
            )?)
        };

        let eval_residuals =
            |c: &MonthlyZeroCurve<f64>| -> Result<(DVector<f64>, f64), CpiBondHelperError> {
                let mut v = Vec::with_capacity(n);
                let mut max_rel = 0.0_f64;
                for h in helpers {
                    let q = h.quote.raw_value();
                    let imp =
                        h.implied_quote(c, as_of, history, nominal_discount, discount_clock)?;
                    let diff = imp - q;
                    if !diff.is_finite() {
                        return Err(CpiBondHelperError::InvalidValue);
                    }
                    max_rel = max_rel.max(diff.abs() / (1.0 + q.abs()));
                    v.push(diff);
                }
                Ok((DVector::from_vec(v), max_rel))
            };

        let frozen_disc = FrozenScalarDiscount(nominal_discount);
        let dual_helpers: Vec<DatedCpiLinkerQuote<Dual<1>>> = helpers
            .iter()
            .map(|h| DatedCpiLinkerQuote {
                bond: h.bond.clone(),
                settlement: h.settlement,
                quote: h.quote.map_value(Dual::from_value),
                pillar: h.pillar,
                latest: h.latest,
            })
            .collect();

        let mut rates = DVector::from_element(n, 0.02);
        let conv_tol = 64.0 * f64::EPSILON;
        for _ in 0..64 {
            let c = build_curve(rates.as_slice())?;
            let (residual, rel_err) = eval_residuals(&c)?;
            let mut j = DMatrix::zeros(n, n);
            for k in 0..n {
                let nodes: Vec<Dual<1>> = rates
                    .iter()
                    .enumerate()
                    .map(|(i, &val)| Dual {
                        val,
                        d: [f64::from(i == k)],
                    })
                    .collect();
                let trial = MonthlyZeroCurve::new_with_seasonality(
                    terms.clone(),
                    dates.clone(),
                    std::iter::once(nodes[0]).chain(nodes).collect(),
                    seasonality.clone(),
                )?;
                for (i, dh) in dual_helpers.iter().enumerate() {
                    j[(i, k)] = dh
                        .implied_quote(&trial, as_of, history, &frozen_disc, discount_clock)?
                        .d[0];
                }
            }
            let lu = checked_lu(j).ok_or(CpiBondHelperError::InvalidTerms)?;
            if rel_err <= conv_tol {
                let inv = lu.try_inverse().ok_or(CpiBondHelperError::InvalidTerms)?;
                if inv.iter().any(|x| !x.is_finite()) {
                    return Err(CpiBondHelperError::InvalidTerms);
                }
                return Ok(Self {
                    curve: c,
                    quote_sensitivity: inv,
                });
            }
            let step = lu
                .solve(&residual)
                .ok_or(CpiBondHelperError::InvalidTerms)?;
            let mut scale = 1.0;
            let mut improved = None;
            for _ in 0..44 {
                let candidate = &rates - scale * &step;
                if let Ok(next) = build_curve(candidate.as_slice())
                    && let Ok((_, next_rel)) = eval_residuals(&next)
                    && next_rel < rel_err
                {
                    improved = Some(candidate);
                    break;
                }
                scale *= 0.5;
            }
            match improved {
                Some(next) => rates = next,
                None if rel_err <= 1e-12 => {
                    let inv = lu.try_inverse().ok_or(CpiBondHelperError::InvalidTerms)?;
                    if inv.iter().any(|x| !x.is_finite()) {
                        return Err(CpiBondHelperError::InvalidTerms);
                    }
                    return Ok(Self {
                        curve: c,
                        quote_sensitivity: inv,
                    });
                }
                None => return Err(CpiBondHelperError::NoConvergence),
            }
        }
        Err(CpiBondHelperError::NoConvergence)
    }
}

/// Calibrate a piecewise [`MonthlyZeroCurve`] (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`) from
/// ordered [`DatedCpiBond`] linker quotes given a nominal discount curve, solving primal knots
/// to machine precision and lifting exact first- and second-order multivariate IFT sensitivities.
pub fn bootstrap_cpi_curve_from_linkers<T: Real, D: YieldTermStructure<T> + ?Sized>(
    terms: MonthlyZeroTerms,
    as_of: Date,
    history: &MonthlyCpiHistory,
    nominal_discount: &D,
    discount_clock: &DayCounter,
    helpers: &[DatedCpiLinkerQuote<T>],
    seasonality: Option<DatedMultiplicativeSeasonality>,
) -> Result<MonthlyZeroCurve<T>, CpiBondHelperError> {
    TapeScope::rollback_on_err(|| {
        if helpers.is_empty() {
            return Err(CpiBondHelperError::InvalidTerms);
        }
        let scalar_helpers: Vec<DatedCpiLinkerQuote<f64>> = helpers
            .iter()
            .map(|h| DatedCpiLinkerQuote {
                bond: h.bond.clone(),
                settlement: h.settlement,
                quote: h.quote.map_value(Real::val),
                pillar: h.pillar,
                latest: h.latest,
            })
            .collect();
        let primal_disc = PrimalYieldAdapter(nominal_discount, std::marker::PhantomData);
        let cal = CalibratedLinkerCpiCurve::fit_with_seasonality(
            terms,
            as_of,
            history,
            &primal_disc,
            discount_clock,
            &scalar_helpers,
            seasonality,
        )?;

        let primal_knots = &cal.curve.rates()[1..];
        let n = primal_knots.len();
        let mut solved: Vec<T> = primal_knots.iter().map(|&v| T::from_f64(v)).collect();
        let passes = if T::needs_second_order() { 2 } else { 1 };
        let build = |s: &[T]| -> Result<MonthlyZeroCurve<T>, CpiBondHelperError> {
            Ok(MonthlyZeroCurve::new_with_seasonality(
                cal.curve.terms().clone(),
                cal.curve.dates().to_vec(),
                std::iter::once(s[0]).chain(s.iter().copied()).collect(),
                cal.curve.dated_seasonality().cloned(),
            )?)
        };

        for _ in 0..passes {
            let c = build(&solved)?;
            let mut centered = Vec::with_capacity(n);
            let mut active = T::needs_second_order();
            for h in helpers {
                let imp = h.implied_quote(&c, as_of, history, nominal_discount, discount_clock)?;
                let diff = imp - h.quote.raw_value();
                if !diff.all_lanes_finite() {
                    return Err(CpiBondHelperError::InvalidValue);
                }
                let delta = diff - T::from_f64(diff.val());
                active |= delta.has_nonzero_derivative_lanes();
                centered.push(delta);
            }
            if !active {
                return Ok(c);
            }
            for row in 0..n {
                let mut step = T::zero();
                for col in 0..n {
                    step =
                        centered[col].mul_add(T::from_f64(cal.quote_sensitivity[(row, col)]), step);
                }
                solved[row] -= step;
            }
        }

        let out = build(&solved)?;
        for h in helpers {
            let q = h.quote.raw_value();
            let imp = h.implied_quote(&out, as_of, history, nominal_discount, discount_clock)?;
            let diff = imp - q;
            let tol = 1e-11 * (1.0 + q.val().abs());
            if !diff.all_lanes_finite() || diff.val().abs() > tol {
                return Err(CpiBondHelperError::InvalidValue);
            }
        }
        Ok(out)
    })
}
