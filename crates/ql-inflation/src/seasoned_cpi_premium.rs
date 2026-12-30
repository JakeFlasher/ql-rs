//! Known-base CPI premium transfer and a common dispersion-scale quote on a dated payment.
use crate::dated_zciis::CpiProjection;
use crate::{
    CpiMonthDeviation, CpiMonthQuote, CpiObservation, CpiPremiumError, CpiPremiumSurface,
    DatedCpiError, DatedCpiOption, DatedCpiOptionError, MonthlyCpiHistory, PrimalYieldCurve,
};
use ql_ad::{Dual, Jet2Term, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FrozenDiscount, SwapValuationDates, YieldTermStructure,
};
use ql_math::scaled_math::log_ratio;
use ql_math::{MathError, try_brent_solve};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SeasonedCpiError {
    #[error("invalid CPI market, scale bounds or target")]
    InvalidTerms,
    #[error(
        "no exact donor pillar with matching index, terminal CPI observation, payment and discount"
    )]
    IncompatiblePillar,
    #[error("premium is unattainable at any finite common scale")]
    Unattainable,
    #[error("premium is outside the configured finite scale range")]
    OutsideRange,
    #[error("implied scale has no finite positive local price sensitivity")]
    WeakIdentification,
    #[error("unrepresentable scale, sensitivity, or original cash residual")]
    Numerical,
    #[error("dated premium evaluation budget exhausted")]
    WorkLimit,
    #[error(transparent)]
    Trade(#[from] DatedCpiOptionError),
    #[error(transparent)]
    Observation(#[from] DatedCpiError),
    #[error(transparent)]
    Premium(#[from] CpiPremiumError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

type Result<V> = std::result::Result<V, SeasonedCpiError>;
fn months(o: CpiObservation) -> impl Iterator<Item = (Date, f64)> {
    let next = o.second_month();
    std::iter::once((o.first_month(), 1. - next.map_or(0., |p| p.1))).chain(next)
}

// Convert a quoted premium into reported currency. Its separate adjusted
// notionals may overflow even though the final payment and risk are finite.
pub(crate) fn transfer_premium<T: Real>(
    premium: T,
    quoted_face: f64,
    face: T,
    reference: T,
    base: T,
    report: T,
) -> T {
    let (p, n, r, b, d) = (
        premium.val(),
        face.val(),
        reference.val(),
        base.val(),
        report.val(),
    );
    let a = Wide::from_f64(1.) / quoted_face / b / d;
    let c = a * r;
    let value = c * p * n;
    let [vp, vn, vr, vb, vd] = [c * n, c * p, a * p * n, -value / b, -value / d];
    let h = Jet2Term {
        grad: [vp, vn, vr, vb, vd],
        hess: [
            [Wide::ZERO, c, a * n, -vp / b, -vp / d],
            [c, Wide::ZERO, a * p, -vn / b, -vn / d],
            [a * n, a * p, Wide::ZERO, -vr / b, -vr / d],
            [-vp / b, -vn / b, -vr / b, -vb * 2. / b, -vb / d],
            [-vp / d, -vn / d, -vr / d, -vb / d, -vd * 2. / d],
        ],
    };
    let mut pv = T::lift_jet2(
        &[premium, face, reference, base, report],
        value.to_f64(),
        &h,
    );
    // Complete higher orders of pv * base * report = premium * face * reference / quoted_face.
    // Keep both sides scaled until after their subtraction.
    for _ in 2..T::derivative_order() {
        let r = T::sum_products(&[
            (a, [premium, face, reference]),
            (Wide::from_f64(-1.) / b / d, [pv, base, report]),
        ]);
        pv += r - r.val();
    }
    pv
}

impl<T: Real> CpiProjection<T> {
    pub(crate) fn log_growth_to(self, end: Self) -> T {
        if (end.level.val() - self.level.val()).abs() <= 0.5 * self.level.val() {
            self.growth_to(end).net.ln_1p()
        } else {
            log_ratio(end.level, self.level)
        }
    }
}

/// Transfer an original, unit-notional market pillar to a different known base, annual
/// strike and face at the surface information date. The exact weighted terminal CPI and
/// its payment date must be shared; there is no change of payment measure. The common
/// nominal curve may translate the resulting PV into another reporting date's units.
/// Live smile risk uses the donor quotes, forward and discount; reporting numeraire
/// risk uses the supplied curve. Same-date discounts are checked at their market levels.
pub fn price_seasoned_cpi_from_pillar<T: Real, D: YieldTermStructure<T> + ?Sized>(
    trade: &DatedCpiOption<T>,
    surface: &CpiPremiumSurface<T>,
    standard_maturity: Date,
    history: &MonthlyCpiHistory,
    dates: SwapValuationDates,
    discount: &D,
    discount_clock: &DayCounter,
) -> Result<T> {
    TapeScope::rollback_on_err(|| {
        let b = surface.basis();
        let at = b.reference_date;
        if !dates.valid(at, discount.reference_date()) {
            return Err(SeasonedCpiError::InvalidTerms);
        }
        if !dates.entitled(trade.payment()) {
            return Ok(T::zero());
        }
        let donor = surface
            .pillar_term(standard_maturity)
            .ok_or(SeasonedCpiError::IncompatiblePillar)?;
        let end = CpiObservation::resolve(standard_maturity, b.lag_months, b.interpolation)?;
        if trade.index() != &b.index
            || donor.payment != trade.payment()
            || !months(end).eq(months(trade.observation()))
        {
            return Err(SeasonedCpiError::IncompatiblePillar);
        }
        let d = CashflowDiscount::new(discount, discount_clock, at)?;
        let dp = d.at(donor.payment)?;
        // Check the observed discount snapshot, not its tangent coordinates.
        // The donor quotes/forward/discount carry their own market lanes; this
        // curve supplies the reporting numeraire (and prices fully published cash).
        if (dp.val() - donor.payment_discount.val()).abs() > 32. * f64::EPSILON * dp.val() {
            return Err(SeasonedCpiError::IncompatiblePillar);
        }
        let mut fixed = true;
        for (m, _) in months(end) {
            fixed &= b.index.historical_level(m, at, history)?.is_some();
        }
        if fixed {
            // With publication complete there is no remaining option value to interpolate.
            return Ok(trade
                .price(
                    history,
                    at,
                    dates,
                    discount,
                    discount_clock,
                    T::zero(),
                    |_| Err(DatedCpiOptionError::InvalidTerms),
                )?
                .npv);
        }
        let base = trade.base_projection(at, history)?;
        let anchor = CpiObservation::resolve(b.start_date, b.lag_months, b.interpolation)?;
        let reference = CpiProjection::observe(anchor, &b.index, at, history, |_| {
            Err(DatedCpiOptionError::UnknownBase)
        })?;
        let years = b
            .strike_clock
            .year_fraction(b.start_date, standard_maturity, None, None);
        let same = reference.log_growth_to(base);
        let strike =
            if years == trade.years() && same.val() == 0. && !same.has_nonzero_derivative_lanes() {
                trade.annual_strike()
            } else {
                ((same + trade.annual_strike().ln_1p() * trade.years()) / years).exp_m1()
            };
        let p = surface.unit_premiums(donor, strike)?;
        let unit = if trade.is_cap() { p.cap } else { p.floor };
        let report = d.at(dates.npv_date)?;
        let v = transfer_premium(
            unit,
            1.,
            trade.notional(),
            reference.level,
            base.level,
            report,
        );
        v.all_lanes_finite()
            .then_some(v)
            .ok_or(SeasonedCpiError::Numerical)
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiScaleOptions {
    /// Search domain `[0, max_scale]`. Shape quotes are *total* month deviations.
    pub max_scale: f64,
    /// Absolute tolerance on the original nominal PV, not a per-unit option rate.
    pub absolute_pv_tolerance: f64,
    /// Includes detached valuations, local scale vega and any risk-carrying repricings.
    pub max_evaluations: usize,
}
impl Default for CpiScaleOptions {
    fn default() -> Self {
        Self {
            max_scale: 16.,
            absolute_pv_tolerance: 1e-8,
            max_evaluations: 128,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiScaleFit<T: Real = f64> {
    /// Strict interior solution with a finite positive local scale vega.
    Identified { scale: T, repriced_pv: T },
    /// A reported endpoint, not a differentiable two-sided implied scale.
    Boundary { scale: f64, repriced_pv: f64 },
    /// Constant-price region in the configured domain; any finite endpoint is rounded.
    Unidentified {
        lower: f64,
        upper: f64,
        repriced_pv: f64,
    },
}

#[derive(Clone, Copy)]
struct Month<T: Real> {
    date: Date,
    w: f64,
    quote: CpiMonthQuote<T>,
    published: bool,
}
fn dev<T: Real>(v: CpiMonthDeviation<T>) -> (bool, T) {
    match v {
        CpiMonthDeviation::Black(x) => (true, x),
        CpiMonthDeviation::Normal(x) => (false, x),
    }
}
fn scaled<T: Real, U: Real>(
    m: &[Month<T>],
    date: Date,
    s: U,
    map: impl Fn(T) -> U,
) -> std::result::Result<CpiMonthQuote<U>, DatedCpiOptionError> {
    let q = m
        .iter()
        .find(|q| q.date == date && !q.published)
        .ok_or(DatedCpiOptionError::InvalidTerms)?
        .quote;
    let (b, x) = dev(q.deviation);
    let y = map(x) * s;
    Ok(CpiMonthQuote {
        forward: map(q.forward),
        deviation: if b {
            CpiMonthDeviation::Black(y)
        } else {
            CpiMonthDeviation::Normal(y)
        },
    })
}
// Intrinsic plateau endpoints and the undiscounted Black upper bound. Only
// unreleased months with nonzero shape contribute to the random part.
struct Support {
    plateau: f64,
    limit: Wide,
}
fn support<T: Real>(
    m: &[Month<T>],
    base: f64,
    log_strike: f64,
    corr: f64,
    call: bool,
) -> Result<Support> {
    let mut fixed = Wide::ZERO;
    let mut rnd = Vec::new();
    let mut regime = None;
    for x in m {
        let (b, s) = dev(x.quote.deviation);
        let level = Wide::from_f64(x.quote.forward.val()) * x.w / base;
        if x.published || s.val() == 0. {
            fixed = fixed + level;
        } else {
            if regime.replace(b).is_some_and(|p| b != p) {
                return Err(DatedCpiOptionError::MixedVolatility.into());
            }
            rnd.push((level, s.val(), x.w));
        }
    }
    let constant = Support {
        plateau: f64::INFINITY,
        limit: Wide::ZERO,
    };
    let Some(black) = regime else {
        return Ok(constant);
    };
    let pair = rnd.len() == 2;
    if pair && (!corr.is_finite() || corr.abs() > 1.) {
        return Err(SeasonedCpiError::InvalidTerms);
    }
    if !black {
        if pair
            && corr == -1.
            && (Wide::from_f64(rnd[0].1) * rnd[0].2 - Wide::from_f64(rnd[1].1) * rnd[1].2).is_zero()
        {
            return Ok(constant);
        }
        return Ok(Support {
            plateau: 0.,
            limit: Wide::from_f64(f64::INFINITY),
        });
    }
    let h = if log_strike.abs() < 0.5 {
        (Wide::from_f64(1.) - fixed) + Wide::from_f64(log_strike.exp_m1())
    } else {
        Wide::from_f64(log_strike.exp()) - fixed
    };
    if h.hi <= 0. {
        return Ok(constant);
    }
    let limit = if call {
        rnd.iter().fold(Wide::ZERO, |sum, x| sum + x.0)
    } else {
        h
    };
    let mut plateau = 0.;
    if pair && corr == -1. {
        // inf_z of A exp(λs·z−λ²s²/2)+B exp(−λt·z−λ²t²/2) is
        // (A/p)^p (B/(1−p))^(1−p) exp(−λ²st/2), p=t/(s+t).
        let (a, s, _) = rnd[0];
        let (b, t, _) = rnd[1];
        let norm = s.max(t);
        let p = (t / norm) / (s / norm + t / norm);
        let q = (s / norm) / (s / norm + t / norm);
        let (a, b, h) = (a.to_f64(), b.to_f64(), h.to_f64());
        if p == 0. || q == 0. || a <= 0. || b <= 0. || h <= 0. {
            return Err(SeasonedCpiError::Numerical);
        }
        let log_gap = p * (log_ratio(a, h) - p.ln()) + q * (log_ratio(b, h) - q.ln());
        if !log_gap.is_finite() {
            return Err(SeasonedCpiError::Numerical);
        }
        if log_gap > 0. {
            plateau = (2. * log_gap).sqrt() / s.sqrt() / t.sqrt();
        }
    }
    Ok(Support { plateau, limit })
}

fn spend(left: &mut usize) -> Result<()> {
    *left = left.checked_sub(1).ok_or(SeasonedCpiError::WorkLimit)?;
    Ok(())
}

/// Fit one multiplier on the supplied remaining monthly total deviations to the
/// original booked PV. Forwards and correlation are supplied payment-measure marks;
/// one interpolated-index quote does not determine two smiles or their correlation.
/// Published months are immutable, and the callback is used once per live month.
#[allow(clippy::too_many_arguments)]
pub fn fit_seasoned_cpi_scale<T: Real, D: YieldTermStructure<T> + ?Sized>(
    trade: &DatedCpiOption<T>,
    target_pv: T,
    history: &MonthlyCpiHistory,
    as_of: Date,
    dates: SwapValuationDates,
    discount: &D,
    discount_clock: &DayCounter,
    correlation: T,
    mut shape: impl FnMut(Date) -> std::result::Result<CpiMonthQuote<T>, DatedCpiOptionError>,
    options: CpiScaleOptions,
) -> Result<CpiScaleFit<T>> {
    TapeScope::rollback_on_err(|| {
        use SeasonedCpiError as E;
        if !target_pv.all_lanes_finite()
            || !dates.valid(as_of, discount.reference_date())
            || !options.max_scale.is_finite()
            || options.max_scale <= 0.
            || !options.absolute_pv_tolerance.is_finite()
            || options.absolute_pv_tolerance <= 0.
            || options.max_evaluations == 0
        {
            return Err(E::InvalidTerms);
        }
        let target = target_pv.val();
        if target < 0. {
            return Err(E::Unattainable);
        }
        if !dates.entitled(trade.payment()) {
            return if target == 0. {
                Ok(CpiScaleFit::Unidentified {
                    lower: 0.,
                    upper: options.max_scale,
                    repriced_pv: 0.,
                })
            } else {
                Err(E::Unattainable)
            };
        }
        let base = trade.known_base(as_of, history)?;
        let mut m = Vec::with_capacity(2);
        for (date, w) in months(trade.observation()) {
            let known = trade.index().historical_level(date, as_of, history)?;
            let quote = if let Some(v) = known {
                CpiMonthQuote {
                    forward: T::from_f64(v),
                    deviation: CpiMonthDeviation::Normal(T::zero()),
                }
            } else {
                shape(date)?
            };
            let (_, v) = dev(quote.deviation);
            if !quote.forward.all_lanes_finite()
                || quote.forward.val() <= 0.
                || !v.all_lanes_finite()
                || v.val() < 0.
            {
                return Err(E::InvalidTerms);
            }
            m.push(Month {
                date,
                w,
                quote,
                published: known.is_some(),
            });
        }
        let law = support(
            &m,
            base.val(),
            trade.annual_strike().val().ln_1p() * trade.years(),
            correlation.val(),
            trade.is_cap(),
        )?;
        let plain = trade.map_values(|x| x.val());
        let dc = PrimalYieldCurve::new(discount);
        let cash = |s: f64, left: &mut usize| -> Result<f64> {
            spend(left)?;
            Ok(plain
                .price(
                    history,
                    as_of,
                    dates,
                    &dc,
                    discount_clock,
                    correlation.val(),
                    |d| scaled(&m, d, s, |x| x.val()),
                )?
                .npv)
        };
        let mut left = options.max_evaluations;
        let p0 = cash(0., &mut left)?;
        if target < p0 {
            return Err(E::Unattainable);
        }
        if target == p0 {
            return if law.plateau > 0. {
                Ok(CpiScaleFit::Unidentified {
                    lower: 0.,
                    upper: law.plateau.min(options.max_scale),
                    repriced_pv: p0,
                })
            } else {
                Ok(CpiScaleFit::Boundary {
                    scale: 0.,
                    repriced_pv: p0,
                })
            };
        }
        if law.limit.hi.is_finite() {
            let df =
                CashflowDiscount::new(&dc, discount_clock, dates.npv_date)?.at(trade.payment())?;
            let limit = law.limit * df * trade.notional().val();
            if (Wide::from_f64(target) - limit).hi >= 0. {
                return Err(E::Unattainable);
            }
        }
        if law.plateau >= options.max_scale {
            return Err(E::OutsideRange);
        }
        let (mut lo, mut pl) = (0., p0);
        let mut hi = options.max_scale.min(1.);
        let ph = loop {
            let p = cash(hi, &mut left)?;
            if p >= target {
                break p;
            }
            if hi == options.max_scale {
                return Err(E::OutsideRange);
            }
            lo = hi;
            pl = p;
            hi = (2. * hi).min(options.max_scale);
        };
        let root = if ph == target {
            hi
        } else {
            let budget = left.saturating_add(2);
            try_brent_solve(
                |x| {
                    let p = if x == lo {
                        pl
                    } else if x == hi {
                        ph
                    } else {
                        cash(x, &mut left)?
                    };
                    Ok(p - target)
                },
                lo,
                hi,
                0.,
                budget,
                |e| match e {
                    MathError::MaxIterations => E::WorkLimit,
                    _ => E::Numerical,
                },
            )?
        };
        if root <= 0. || root < law.plateau {
            return Err(E::Numerical);
        }
        if root == options.max_scale && ph == target {
            return Ok(CpiScaleFit::Boundary {
                scale: root,
                repriced_pv: ph,
            });
        }

        // Only the local scale lane is seeded here; keep every trade and discount
        // convention, including the original reporting numeraire, in the same engine.
        spend(&mut left)?;
        let vd = trade.map_values(|x| Dual::<1>::from_value(x.val()));
        let z = Dual::variable(root, 0);
        let v = vd
            .price(
                history,
                as_of,
                dates,
                &FrozenDiscount(&dc),
                discount_clock,
                Dual::from_value(correlation.val()),
                |d| scaled(&m, d, z, |x| Dual::from_value(x.val())),
            )?
            .npv;
        let vega = v.d[0];
        if !vega.is_finite() || vega <= 0. {
            return Err(E::WeakIdentification);
        }
        if (v.val - target).abs() > options.absolute_pv_tolerance {
            return Err(E::Numerical);
        }
        let mut reprice = |at: T| -> Result<T> {
            spend(&mut left)?;
            Ok(trade
                .price(
                    history,
                    as_of,
                    dates,
                    discount,
                    discount_clock,
                    correlation,
                    |d| scaled(&m, d, at, |x| x),
                )?
                .npv)
        };
        let s = ql_ad::try_ift_lift_1d_fallible(
            root,
            vega,
            |at| {
                let r = reprice(at)? - target_pv;
                Ok(r - r.val())
            },
            |_| E::Numerical,
        )?;
        let repriced_pv = reprice(s)?;
        if (repriced_pv.val() - target).abs() > options.absolute_pv_tolerance {
            return Err(E::Numerical);
        }
        Ok(CpiScaleFit::Identified {
            scale: s,
            repriced_pv,
        })
    })
}
