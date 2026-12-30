//! Forward amounts and mark-dependent ownership on a bond cash source.
use super::{BondForwardSide, DatedBondForwardError};
use crate::cashflow_analytics::{solve_cashflow_rate, try_lift_cashflow_rate};
use crate::{BondIncomeDate, BondIncomeKind, BondIncomeSource, DatedBondPrice};
use ql_ad::{Dual2, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{CashflowDiscount, Compounding, InterestRate, YieldTermStructure};
use ql_math::newton_solve;
use ql_time::{Date, DayCounter};
use thiserror::Error;

/// Nominal and real quotes are per 100 outstanding at their own settlement.
/// BookedCash is the actual agreed nominal currency amount, not price points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BondForwardQuote<T: Real = f64> {
    Nominal(DatedBondPrice<T>),
    Real(DatedBondPrice<T>),
    BookedCash(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedBondForwardValue<T: Real = f64> {
    /// Nominal spot and retained income in common repo units at the reporting date.
    pub spot_value: T,
    pub spot_income: T,
    /// Nominal currency due at the forward cash date.
    pub forward_value: T,
    /// Nominal dirty per 100 of the delivered face.
    pub dirty_forward_price: T,
    /// Break-even quote in the input strike's units (cash, nominal or real, clean/dirty).
    pub fair_strike: T,
    pub npv: T,
}

#[derive(Debug, Error, PartialEq)]
pub enum ProjectedBondForwardError<E> {
    #[error(transparent)]
    Forward(#[from] DatedBondForwardError),
    #[error("bond cash projection failed: {0}")]
    Source(E),
    #[error("no real/nominal price conversion for this bond")]
    UnsupportedRealQuote,
    #[error("invalid outstanding face or price conversion ratio")]
    InvalidScale,
    #[error("past spot requires originally booked nominal dirty price or currency cash")]
    UnbookedSpot,
}
type PResult<A, E> = std::result::Result<A, ProjectedBondForwardError<E>>;
type BResult<A> = std::result::Result<A, DatedBondForwardError>;
fn finite<T: Real>(x: T) -> BResult<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(DatedBondForwardError::NonFinite)
}
fn points<T: Real>(cash: T, face: f64) -> T {
    let factor = 100. / face;
    if factor.is_finite() {
        cash * factor
    } else {
        (cash / face) * 100.
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedBondForward {
    value: Date,
    maturity: Date,
    settlement: Date,
}
impl ProjectedBondForward {
    pub fn try_new(
        value_date: Date,
        maturity_date: Date,
        underlying_settlement_date: Option<Date>,
    ) -> BResult<Self> {
        let settlement = underlying_settlement_date.unwrap_or(maturity_date);
        if maturity_date < value_date || settlement < maturity_date {
            return Err(DatedBondForwardError::InvalidDates);
        }
        Ok(Self {
            value: value_date,
            maturity: maturity_date,
            settlement,
        })
    }
    pub fn value_date(&self) -> Date {
        self.value
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity
    }
    pub fn underlying_settlement_date(&self) -> Date {
        self.settlement
    }
    fn check_vintage<T: Real, S: BondIncomeSource<T> + ?Sized>(
        &self,
        src: &S,
        spot: Option<BondForwardQuote<T>>,
    ) -> PResult<(), S::Error> {
        if src.valuation_date().is_some_and(|at| at > self.value)
            && !matches!(
                spot,
                Some(
                    BondForwardQuote::BookedCash(_)
                        | BondForwardQuote::Nominal(DatedBondPrice::Dirty(_))
                )
            )
        {
            return Err(ProjectedBondForwardError::UnbookedSpot);
        }
        Ok(())
    }
    fn face<T: Real, S: BondIncomeSource<T> + ?Sized>(
        &self,
        src: &S,
        d: Date,
    ) -> PResult<f64, S::Error> {
        let face = src
            .outstanding_face(d)
            .map_err(ProjectedBondForwardError::Source)?;
        if face.is_finite() && face > 0. {
            Ok(face)
        } else {
            Err(ProjectedBondForwardError::InvalidScale)
        }
    }
    fn marks<T: Real, S: BondIncomeSource<T> + ?Sized>(
        &self,
        src: &mut S,
        include_delivered: bool,
    ) -> PResult<Vec<Mark<T>>, S::Error> {
        let mut rows = Vec::new();
        for (i, d) in src.cash_dates().into_iter().enumerate() {
            match d.kind {
                BondIncomeKind::Coupon {
                    ex_coupon_date: Some(ex),
                    ..
                } if ex > d.payment_date => return Err(DatedBondForwardError::InvalidDates.into()),
                BondIncomeKind::Principal { face_repaid }
                    if !face_repaid.is_finite() || face_repaid <= 0. =>
                {
                    return Err(ProjectedBondForwardError::InvalidScale);
                }
                _ => {}
            }
            let retained = !owned(d, self.settlement);
            if owned(d, self.value) && (include_delivered || retained) {
                rows.push((i, d, retained));
            }
        }
        // Keep the fixed-bond order (coupon then principal at a shared date)
        // while retaining the source's original integer handles.
        rows.sort_by_key(|(_, d, _)| {
            (
                d.payment_date,
                matches!(d.kind, BondIncomeKind::Principal { .. }),
            )
        });
        rows.into_iter()
            .map(|(i, d, retained)| {
                Ok(Mark {
                    date: d.payment_date,
                    retained,
                    amount: finite(
                        src.amount_at(i)
                            .map_err(ProjectedBondForwardError::Source)?,
                    )?,
                })
            })
            .collect()
    }
    pub(crate) fn report_date(
        &self,
        repo_origin: Date,
        income_origin: Date,
        date: Option<Date>,
    ) -> BResult<Date> {
        let n = date.unwrap_or(repo_origin);
        // The income curve prices retained cash at value, not at the report date.
        if self.value < repo_origin || self.value < income_origin || n < repo_origin {
            return Err(DatedBondForwardError::InvalidDates);
        }
        Ok(n)
    }
    /// Revalue spot from the source's current nominal cash, its own discount
    /// curve, and original ownership. Do not use a later mark to buy a bond in the past.
    #[allow(clippy::too_many_arguments)]
    pub fn price_multi_curve<
        T: Real,
        S: BondIncomeSource<T> + ?Sized,
        B: YieldTermStructure<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        source: &mut S,
        side: BondForwardSide,
        strike: BondForwardQuote<T>,
        bond_discount: &B,
        bond_clock: &DayCounter,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> PResult<ProjectedBondForwardValue<T>, S::Error> {
        TapeScope::rollback_on_err(|| {
            let n = self.report_date(
                repo_discount.reference_date(),
                income_discount.reference_date(),
                npv_date,
            )?;
            let cash = self.curve_cash(source, strike, bond_discount, bond_clock)?;
            Ok(self.price_marked(
                side,
                &cash,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                n,
            )?)
        })
    }

    pub(crate) fn curve_cash<
        T: Real,
        S: BondIncomeSource<T> + ?Sized,
        B: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        source: &mut S,
        strike: BondForwardQuote<T>,
        bond: &B,
        clock: &DayCounter,
    ) -> PResult<ForwardCash<T>, S::Error> {
        self.check_vintage(source, None)?;
        if self.value < bond.reference_date() {
            return Err(DatedBondForwardError::InvalidDates.into());
        }
        self.face(source, self.value)?;
        let mut rows = self.marks(source, true)?;
        let disc =
            CashflowDiscount::new(bond, clock, self.value).map_err(DatedBondForwardError::from)?;
        // Separate delivered cash from retained cash at purchase. The
        // latter may cancel exactly against the income-curve valuation.
        let (mut spot, mut delivered, mut retained) = (T::zero(), T::zero(), T::zero());
        for row in &rows {
            let pv = disc.at(row.date).map_err(DatedBondForwardError::from)? * row.amount;
            spot += pv;
            if row.retained {
                retained += pv;
            } else {
                delivered += pv;
            }
        }
        rows.retain(|row| row.retained);
        let face = self.face(source, self.settlement)?;
        Ok(ForwardCash {
            spot: InvoiceCash::stated(finite(delivered)?),
            purchase_income: finite(retained)?,
            gross: finite(spot)?,
            strike: invoice(source, strike, self.settlement, face)?,
            face,
            rows,
        })
    }

    /// Reuse a stated spot quote or booked cash instead of repricing the full
    /// bond. Only retained cash is marked. Past booked positions still need
    /// their observed cash and curves covering their contractual value date.
    #[allow(clippy::too_many_arguments)]
    pub fn price_from_spot_quote<
        T: Real,
        S: BondIncomeSource<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        source: &mut S,
        side: BondForwardSide,
        strike: BondForwardQuote<T>,
        spot_quote: BondForwardQuote<T>,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> PResult<ProjectedBondForwardValue<T>, S::Error> {
        TapeScope::rollback_on_err(|| {
            let n = self.report_date(
                repo_discount.reference_date(),
                income_discount.reference_date(),
                npv_date,
            )?;
            let cash = self.quoted_cash(source, spot_quote, strike, false)?;
            Ok(self.price_marked(
                side,
                &cash,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                n,
            )?)
        })
    }

    pub(crate) fn quoted_cash<T: Real, S: BondIncomeSource<T> + ?Sized>(
        &self,
        src: &mut S,
        spot: BondForwardQuote<T>,
        strike: BondForwardQuote<T>,
        require_repo: bool,
    ) -> PResult<ForwardCash<T>, S::Error> {
        self.check_vintage(src, Some(spot))?;
        let initial = self.face(src, self.value)?;
        // Repo inversion checks both invoices before requesting retained
        // income. Ordinary pricing reads income before delivery fixings.
        let (spot, face, strike, rows) = if require_repo {
            let face = self.face(src, self.settlement)?;
            let spot = invoice(src, spot, self.value, initial)?.cash;
            let strike = invoice(src, strike, self.settlement, face)?;
            self.check_repo(spot.total(), strike.cash.total())?;
            (spot, face, strike, self.marks(src, false)?)
        } else {
            let spot = invoice(src, spot, self.value, initial)?.cash;
            let rows = self.marks(src, false)?;
            let face = self.face(src, self.settlement)?;
            (
                spot,
                face,
                invoice(src, strike, self.settlement, face)?,
                rows,
            )
        };
        Ok(ForwardCash {
            spot,
            purchase_income: T::zero(),
            gross: spot.total(),
            strike,
            face,
            rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_marked<
        T: Real,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: BondForwardSide,
        cash: &ForwardCash<T>,
        repo: &R,
        repo_dc: &DayCounter,
        income: &I,
        inc_dc: &DayCounter,
        n: Date,
    ) -> BResult<ProjectedBondForwardValue<T>> {
        let spot = cash.spot;
        let strike = &cash.strike;
        let retained = pv(&cash.rows, self.value, income, inc_dc)?;
        let income_adjustment = retained - cash.purchase_income;
        let r = CashflowDiscount::new(repo, repo_dc, self.value)?;
        let maturity = r.at(self.maturity)?;
        let report = r.at(n)?;
        let forward_value = finite(spot.less(income_adjustment) / maturity)?;
        let dirty_forward_price = finite(points(forward_value, cash.face))?;
        let fair_strike = finite(strike.scale.map_or(forward_value, |k| {
            (dirty_forward_price - strike.accrued) / k
        }))?;
        let sign = if side == BondForwardSide::Long {
            1.
        } else {
            -1.
        };
        Ok(ProjectedBondForwardValue {
            spot_value: finite(cash.gross / report)?,
            spot_income: finite(retained / report)?,
            forward_value,
            dirty_forward_price,
            fair_strike,
            // The reported outright price can round to the strike even when
            // a small retained payment leaves real cash to settle.
            npv: finite(
                (((-strike.cash.quoted).mul_add(maturity, spot.quoted) - income_adjustment)
                    + (-strike.cash.accrued).mul_add(maturity, spot.accrued)
                    + (-T::from_f64(strike.cash.low.to_f64()))
                        .mul_add(maturity, T::from_f64(spot.low.to_f64())))
                    / report
                    * sign,
            )?,
        })
    }

    fn check_repo<T: Real>(&self, spot: T, forward: T) -> BResult<()> {
        if spot.val() <= 0. || forward.val() <= 0. || self.maturity <= self.value {
            return Err(DatedBondForwardError::InvalidRepoTarget);
        }
        Ok(())
    }

    pub(crate) fn marked_repo<T: Real>(
        &self,
        cash: &ForwardCash<T>,
        clock: DayCounter,
        compounding: Compounding,
    ) -> BResult<T> {
        self.check_repo(cash.gross, cash.strike.cash.total())?;
        same_repo(
            self.value,
            self.maturity,
            cash.full_spot(),
            cash.strike.cash,
            &cash.rows,
            clock,
            compounding,
        )
    }

    pub(crate) fn marked_yield<T: Real>(
        &self,
        cash: &ForwardCash<T>,
        retained: T,
        clock: DayCounter,
        compounding: Compounding,
    ) -> BResult<T> {
        self.check_repo(cash.gross, cash.strike.cash.total())?;
        let tau = clock.year_fraction(self.value, self.maturity, None, None);
        held_repo(
            cash.full_spot(),
            cash.strike.cash,
            retained,
            tau,
            clock,
            compounding,
        )
    }

    /// One repo rate for both terminal proceeds and every retained payment.
    /// Nonnegative retained cash is required for the monotone inversion.
    pub fn implied_repo_rate<T: Real, S: BondIncomeSource<T> + ?Sized>(
        &self,
        source: &mut S,
        spot: BondForwardQuote<T>,
        forward: BondForwardQuote<T>,
        clock: DayCounter,
        compounding: Compounding,
    ) -> PResult<T, S::Error> {
        TapeScope::rollback_on_err(|| {
            let cash = self.quoted_cash(source, spot, forward, true)?;
            Ok(self.marked_repo(&cash, clock, compounding)?)
        })
    }
    /// Hold the independently discounted value-date income fixed while
    /// implying the financing yield on the net spot outlay.
    #[allow(clippy::too_many_arguments)]
    pub fn implied_yield_with_income<
        T: Real,
        S: BondIncomeSource<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        source: &mut S,
        spot: BondForwardQuote<T>,
        forward: BondForwardQuote<T>,
        income: &I,
        income_clock: &DayCounter,
        clock: DayCounter,
        compounding: Compounding,
    ) -> PResult<T, S::Error> {
        TapeScope::rollback_on_err(|| {
            if self.value < income.reference_date() {
                return Err(DatedBondForwardError::InvalidDates.into());
            }
            let cash = self.quoted_cash(source, spot, forward, true)?;
            let retained = pv(&cash.rows, self.value, income, income_clock)?;
            Ok(self.marked_yield(&cash, retained, clock, compounding)?)
        })
    }
}
// With no retained payments the two repo definitions have this same closed form.
fn held_repo<T: Real>(
    s: InvoiceCash<T>,
    f: InvoiceCash<T>,
    retained: T,
    tau: f64,
    clock: DayCounter,
    compounding: Compounding,
) -> BResult<T> {
    let net = s.less(retained);

    if net.val() <= 0. || !net.all_lanes_finite() || !tau.is_finite() || tau <= 0. {
        return Err(DatedBondForwardError::InvalidRepoTarget);
    }
    let change =
        ((f.quoted - s.quoted) + retained) + (f.accrued - s.accrued) + (f.low - s.low).to_f64();
    let log = if change.val().abs() <= 0.5 * net.val() {
        (change / net).ln_1p()
    } else {
        f.total().ln() - net.ln()
    };
    let unavailable = DatedBondForwardError::NoImpliedRepoRate;
    // A valid convention does not guarantee a representable quoted rate.
    // For example, a simple rate one ulp from -1/t can miss a tiny
    // positive repayment factor by hundreds of orders of magnitude.
    InterestRate::try_new(0., clock.clone(), compounding).map_err(DatedBondForwardError::from)?;
    let continuous = InterestRate::try_new(log / tau, clock.clone(), Compounding::Continuous)
        .map_err(DatedBondForwardError::from)?;
    let fitted = continuous
        .equivalent_rate(compounding, T::from_f64(tau))
        .map_err(|_| unavailable.clone())?
        .rate();
    let back = InterestRate::try_new(fitted.val(), clock, compounding)
        .and_then(|ir| ir.equivalent_rate(Compounding::Continuous, tau))
        .map_err(|_| unavailable.clone())?
        .rate()
        * tau;
    let tol = 1e-10 * log.val().abs().min(1.) + 4. * f64::from_bits(1);
    if !fitted.all_lanes_finite() || !back.is_finite() || (back - log.val()).abs() > tol {
        return Err(unavailable);
    }
    Ok(fitted)
}
#[derive(Clone, Copy)]
struct Mark<T> {
    date: Date,
    amount: T,
    retained: bool,
}
fn owned(d: BondIncomeDate, on: Date) -> bool {
    let ex = match d.kind {
        BondIncomeKind::Coupon { ex_coupon_date, .. } => ex_coupon_date,
        BondIncomeKind::Principal { .. } => None,
    };
    super::owned_on(d.payment_date, ex, on)
}
fn pv<T: Real, C: YieldTermStructure<T> + ?Sized>(
    rows: &[Mark<T>],
    at: Date,
    curve: &C,
    clock: &DayCounter,
) -> BResult<T> {
    let d = CashflowDiscount::new(curve, clock, at)?;
    let mut value = T::zero();
    for r in rows {
        value += d.at(r.date)? * r.amount;
    }
    finite(value)
}

// Clean consideration and accrued interest stay separate *active* cash
// amounts. Equal principal can cancel between trades in both PV and risk.
// A residual corrects the separately rounded primals of the unit conversions.
#[derive(Clone, Copy)]
struct InvoiceCash<T> {
    quoted: T,
    accrued: T,
    low: Wide,
}
impl<T: Real> InvoiceCash<T> {
    fn stated(quoted: T) -> Self {
        Self {
            quoted,
            accrued: T::zero(),
            low: Wide::ZERO,
        }
    }
    fn less(self, retained: T) -> T {
        let net = if self.quoted.val().abs() >= self.accrued.val().abs() {
            (self.quoted - retained) + self.accrued
        } else {
            (self.accrued - retained) + self.quoted
        };
        net + self.low.to_f64()
    }
    fn total(self) -> T {
        self.less(T::zero())
    }
    fn normalized(self, n: f64) -> Self {
        let (quoted, accrued) = (self.quoted / n, self.accrued / n);
        let of = Wide::from_f64;
        let low = (of(self.quoted.val()) / n - of(quoted.val()))
            + (of(self.accrued.val()) / n - of(accrued.val()))
            + self.low / n;
        Self {
            quoted,
            accrued,
            low,
        }
    }
    fn detached<U: Real>(self) -> InvoiceCash<U> {
        InvoiceCash {
            quoted: U::from_f64(self.quoted.val()),
            accrued: U::from_f64(self.accrued.val()),
            low: self.low,
        }
    }
}
// Terms for reporting a break-even strike in the input quote convention.
struct Invoice<T> {
    cash: InvoiceCash<T>,
    scale: Option<T>,
    accrued: T,
}
pub(crate) struct ForwardCash<T> {
    spot: InvoiceCash<T>,
    purchase_income: T,
    gross: T,
    strike: Invoice<T>,
    face: f64,
    rows: Vec<Mark<T>>,
}

impl<T: Real> ForwardCash<T> {
    fn full_spot(&self) -> InvoiceCash<T> {
        // Curve purchases split the price into delivery and retained cash.
        // Market quotes split it into quoted consideration and accrued.
        InvoiceCash {
            accrued: self.spot.accrued + self.purchase_income,
            ..self.spot
        }
    }
}

fn invoice<T: Real, S: BondIncomeSource<T> + ?Sized>(
    src: &mut S,
    quote: BondForwardQuote<T>,
    date: Date,
    n: f64,
) -> PResult<Invoice<T>, S::Error> {
    let (price, scale) = match quote {
        BondForwardQuote::BookedCash(x) => {
            return Ok(Invoice {
                cash: InvoiceCash::stated(finite(x)?),
                scale: None,
                accrued: T::zero(),
            });
        }
        BondForwardQuote::Nominal(q) => (q, T::one()),
        BondForwardQuote::Real(q) => {
            let k = src
                .nominal_per_real(date)
                .map_err(ProjectedBondForwardError::Source)?
                .ok_or(ProjectedBondForwardError::UnsupportedRealQuote)?;
            if !k.all_lanes_finite() || k.val() <= 0. {
                return Err(ProjectedBondForwardError::InvalidScale);
            }
            (q, k)
        }
    };
    let (p, ai) = match price {
        DatedBondPrice::Clean(p) => (
            p,
            finite(
                src.accrued_per_100(date)
                    .map_err(ProjectedBondForwardError::Source)?,
            )?,
        ),
        DatedBondPrice::Dirty(p) => (p, T::zero()),
    };
    let of = Wide::from_f64;
    let unit = of(n) / 100.;
    let principal = of(p.val()) * scale.val() * unit;
    let accrued = of(ai.val()) * unit;
    let value = finite(T::lift_jet2_fn(
        &[p, scale],
        principal.to_f64(),
        |i| {
            if i == 0 {
                unit * scale.val()
            } else {
                unit * p.val()
            }
        },
        |i, j| if i == j { Wide::ZERO } else { unit },
    ))?;
    let money_ai = finite(T::lift_jet2_fn(
        &[ai],
        accrued.to_f64(),
        |_| unit,
        |_, _| Wide::ZERO,
    ))?;
    let low = (principal - of(value.val())) + (accrued - of(money_ai.val()));
    Ok(Invoice {
        cash: InvoiceCash {
            quoted: value,
            accrued: money_ai,
            low,
        },
        scale: Some(scale),
        accrued: ai,
    })
}

// Project every retained coupon only once, then detach scalar trial rates.
// The final implicit lift keeps all coupon, accrued and invoice market lanes.
fn same_repo<T: Real>(
    value: Date,
    maturity: Date,
    spot: InvoiceCash<T>,
    forward: InvoiceCash<T>,
    rows: &[Mark<T>],
    day_counter: DayCounter,
    compounding: Compounding,
) -> BResult<T> {
    use DatedBondForwardError::{InvalidRepoTarget, NoImpliedRepoRate};
    let t_mat = day_counter.year_fraction(value, maturity, None, None);
    if !t_mat.is_finite() || t_mat <= 0. {
        return Err(InvalidRepoTarget);
    }
    let _ = InterestRate::try_new(0., day_counter.clone(), compounding)?;
    if rows
        .iter()
        .all(|r| r.amount.val() == 0. && !r.amount.has_nonzero_derivative_lanes())
    {
        return held_repo(spot, forward, T::zero(), t_mat, day_counter, compounding);
    }
    let norm = spot
        .total()
        .val()
        .max(forward.total().val())
        .max(rows.iter().map(|r| r.amount.val()).fold(0., f64::max));
    // A power-of-two unit leaves equal purchased and retained coupon
    // amounts identical after normalization.
    let norm = f64::from_bits(norm.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let (sn, fnorm) = (spot.normalized(norm), forward.normalized(norm));
    let (sn0, fn0) = (sn.detached::<f64>(), fnorm.detached::<f64>());
    let mut terms = Vec::with_capacity(rows.len());
    for r in rows {
        if r.amount.val() < 0. {
            return Err(InvalidRepoTarget);
        }
        if r.amount.val() == 0. && !r.amount.has_nonzero_derivative_lanes() {
            continue;
        }
        let tm = day_counter.year_fraction(value, r.date, None, None);
        if !tm.is_finite() || tm < 0. {
            return Err(DatedBondForwardError::InvalidDates);
        }
        terms.push((tm, r.amount / norm));
    }
    let residual_scalar = |r: f64| -> BResult<f64> {
        let ir = InterestRate::try_new(r, day_counter.clone(), compounding)?;
        let mut inc = 0.;
        for &(t_i, amt) in &terms {
            inc += amt.val() * ir.discount_factor(t_i)?;
        }
        let (df, change) = discount_change(&ir, t_mat)?;
        finite(cash_error(sn0, fn0, inc, df, change))
    };
    let jet_at = |r: f64| -> BResult<Dual2<1>> {
        let ir = InterestRate::try_new(Dual2::variable(r, 0), day_counter.clone(), compounding)?;
        let mut inc = Dual2::zero();
        for &(t_i, amt) in &terms {
            inc += ir.discount_factor(Dual2::from_value(t_i))? * amt.val();
        }
        let (df, change) = discount_change(&ir, Dual2::from_value(t_mat))?;
        Ok(cash_error(sn.detached(), fnorm.detached(), inc, df, change))
    };
    let at_zero = residual_scalar(0.0)?;
    let root = if at_zero == 0.0 {
        0.0
    } else {
        let (brent_root, (a, b)) =
            solve_cashflow_rate(at_zero, true, None, NoImpliedRepoRate, residual_scalar)?;
        // Optional safeguarded Newton polish inside the verified bracket.
        newton_solve(
            |x| {
                jet_at(x)
                    .map(|j| (j.val, j.d1[0]))
                    .unwrap_or((f64::NAN, f64::NAN))
            },
            brent_root,
            1e-15,
            8,
        )
        .ok()
        .filter(|&x| x >= a && x <= b)
        .unwrap_or(brent_root)
    };

    let ir = InterestRate::try_new(
        Dual2::<1>::variable(root, 0),
        day_counter.clone(),
        compounding,
    )?;
    let (mat_jet, change) = discount_change(&ir, Dual2::from_value(t_mat))?;
    let mut inc_val = T::zero();
    let mut inc_d1 = T::zero();
    let mut inc_d2 = 0.0;
    for &(t_i, amt) in &terms {
        let d_jet = ir.discount_factor(Dual2::from_value(t_i))?;
        inc_val += amt * d_jet.val;
        inc_d1 += amt * d_jet.d1[0];
        inc_d2 += amt.val() * d_jet.d2[0][0];
    }
    // Single extra Newton correction if within machine roundoff.
    let res_t = cash_error(
        sn,
        fnorm,
        inc_val,
        T::from_f64(mat_jet.val),
        T::from_f64(change.val),
    );
    let f0 = res_t.val();
    let fx = (fnorm.quoted * mat_jet.d1[0] + inc_d1)
        + fnorm.accrued * mat_jet.d1[0]
        + fnorm.low.to_f64() * mat_jet.d1[0];
    let f1_0 = fx.val();
    let f2_0 = (fn0.quoted * mat_jet.d2[0][0] + inc_d2)
        + fn0.accrued * mat_jet.d2[0][0]
        + fn0.low.to_f64() * mat_jet.d2[0][0];
    if !(f1_0 < 0. && f1_0.is_finite() && f2_0.is_finite())
        || f0.abs() > 1e-10 * sn0.total().abs() + 4. * f64::from_bits(1)
    {
        return Err(NoImpliedRepoRate);
    }
    let scale = f1_0.abs();
    try_lift_cashflow_rate(
        0.,
        || res_t / scale,
        fx / scale,
        f2_0 / scale,
        |shift| {
            let ir = InterestRate::try_new(shift + root, day_counter.clone(), compounding)?;
            let mut income = T::zero();
            for &(t, amount) in &terms {
                income += amount * ir.discount_factor(T::from_f64(t))?;
            }
            let (df, change) = discount_change(&ir, T::from_f64(t_mat))?;
            Ok(cash_error(sn, fnorm, income, df, change) / scale)
        },
        |_| NoImpliedRepoRate,
    )
    .map(|shift| shift + root)
}

// Around par, D can round to one. The curve's own continuously equivalent
// rate gives D−1 without reimplementing its compounding/domain conventions.
fn discount_change<T: Real>(ir: &InterestRate<T>, t: T) -> BResult<(T, T)> {
    let df = ir.discount_factor(t)?;
    let delta = if (df.val() - 1.).abs() < 0.5 {
        (-ir.equivalent_rate(Compounding::Continuous, t)?.rate() * t).exp_m1()
    } else {
        df - 1.
    };
    Ok((df, delta))
}
fn cash_error<T: Real>(s: InvoiceCash<T>, f: InvoiceCash<T>, income: T, df: T, change: T) -> T {
    if (df.val() - 1.).abs() < 0.5 {
        f.quoted.mul_add(change, (f.quoted - s.quoted) + income)
            + f.accrued.mul_add(change, f.accrued - s.accrued)
            + T::from_f64(f.low.to_f64()).mul_add(change, T::from_f64((f.low - s.low).to_f64()))
    } else {
        f.quoted.mul_add(df, income - s.quoted)
            + f.accrued.mul_add(df, -s.accrued)
            + T::from_f64(f.low.to_f64()).mul_add(df, T::from_f64(-s.low.to_f64()))
    }
}
