//! Joint feasibility of all dated coupon premiums on a common strike grid.
use super::{
    bounds::{MarginalCash, lower_support, marginal},
    global_geometry::{Form, Interval, Rat, Set, Work, finite, project, rat},
    *,
};
use num_traits::{Signed, Zero};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalYoyOptions {
    pub calibration: DatedYoyCalibrationOptions,
    /// Total exact half-plane work (including face and witness checks).
    pub max_work: usize,
}
impl Default for GlobalYoyOptions {
    fn default() -> Self {
        Self {
            calibration: Default::default(),
            max_work: 2_000_000,
        }
    }
}
#[derive(Debug, Error)]
pub enum GlobalYoyError {
    #[error("no integrable joint set of coupon marginals matches the quoted book")]
    Infeasible,
    #[error("new live observations must have strictly increasing, positive-expiry months")]
    UnsupportedStep,
    #[error("the payoff law is feasible, but no witness respects the dated index's forward domain")]
    NoDatedWitness,
    #[error("exact projection work budget exhausted")]
    WorkLimit,
    #[error("no numerically representable dated witness or quote")]
    Numerical,
    #[error(transparent)]
    Market(#[from] DatedYoyCalibrationError),
}
/// Finite limits are rounded to binary64; a limiting tail moment is not an attainable atom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalYoyBand {
    pub lower: f64,
    pub upper: f64,
    pub lower_attained: bool,
    pub upper_attained: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalYoyOrigin {
    /// An actual shared-strike pair, conditional on preceding fixings.
    Parity,
    /// Explicit assumption supplied in the corresponding quote slice.
    Selected,
    /// Pinned on a constrained face: no unrestricted market derivative of this rate.
    ConstraintBoundary,
    /// One member of a non-singleton family, not a quoted forward.
    Representative,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalYoyForward {
    pub row: usize,
    pub month: Date,
    /// Globally sharp band for this row's annuity-weighted live forward block
    /// (equals the individual month's forward band when the row has one live month).
    pub band: GlobalYoyBand,
    pub chosen: f64,
    pub origin: GlobalYoyOrigin,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalYoyPriceScope {
    Global,
    WitnessConditional,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalYoyPriceRange {
    pub cash: GlobalYoyBand,
    pub scope: GlobalYoyPriceScope,
    pub work: usize,
    pub used_quote_roundoff: bool,
}

#[derive(Clone)]
struct Period {
    eq: Set,
    law: Set,
    weight: Rat,
    months: Vec<Date>,
    known: Vec<(Rat, Rat)>,
    points: Vec<(f64, Form, Form)>,
    end_payoffs: Vec<(Form, Form)>,
    singleton: bool,
    eps: Rat,
    paired: bool,
}
fn mean() -> Form {
    Form::var(1).minus(&Form::var(0))
}
fn attach_shape(
    s: &mut Set,
    points: Vec<(f64, Form, Form)>,
    weight: &Rat,
    support: YoyRateSupport,
    eps: &Rat,
) {
    let l =
        lower_support(support).map(|(x, open)| (x, open, mean().minus(&Form::n(weight * rat(x)))));
    s.shape(marginal(points, l), eps);
}
#[derive(Clone)]
struct Quote {
    cap: bool,
    amount: Rat,
}
impl Quote {
    fn sides(&self, cum: Form, a: &Rat, k: f64) -> (Form, Form) {
        let diff = cum.minus(&Form::n(a * rat(k)));
        let p = Form::n(self.amount.clone());
        if self.cap {
            (p.clone(), p.minus(&diff))
        } else {
            (p.plus(&diff), p)
        }
    }
}

/// A jointly feasible price-marked witness and marginal projections of the full
/// book conditional on any caller-supplied forward marks, not a Cartesian box.
/// Omit these marks for price-only identification. Witness risk treats model-free representative
/// and constraint-boundary rates as fixed inputs; observed parity and supplied
/// forward marks retain their native quote/discount risk.
pub struct GlobalDatedYoyFit<T: Real = f64> {
    pub forwards: Vec<GlobalYoyForward>,
    pub witness: DatedYoyFit<T>,
    /// True if some displayed fixing had to be held fixed on a constrained
    /// face or chosen within a range. Such risks do not differentiate a
    /// purported unique global selection. Volatility endpoints are separately tagged.
    pub conditional_witness_risk: bool,
    pub work: usize,
    /// Forward-independent or propagated price defects of ordinary input rounding
    /// were reconciled within the user's monetary tolerance during projection.
    /// In that case the result is not a claim about literal sub-roundoff inconsistencies.
    /// The witness supplies its actual residuals in original currency.
    pub used_quote_roundoff: bool,
    grid: Vec<f64>,
    periods: Vec<Period>,
    front: Vec<Interval>,
    back: Vec<Interval>,
    chosen: Vec<Rat>,
    support: YoyRateSupport,
}
impl<T: Real> std::fmt::Debug for GlobalDatedYoyFit<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalDatedYoyFit")
            .field("forwards", &self.forwards)
            .field("witness", &self.witness)
            .field("work", &self.work)
            .finish_non_exhaustive()
    }
}
type G<V> = std::result::Result<V, GlobalYoyError>;

fn legs<T: Real, D: YieldTermStructure<T> + ?Sized>(
    market: &[DatedYoyQuoteSlice<'_, T>],
    ks: &[f64],
    book: &Book<'_, T, D>,
    support: YoyRateSupport,
    tol: f64,
) -> G<Vec<Period>> {
    let inputs = resolve_market(market, ks)?;
    let disc = CashflowDiscount::new(book.d, book.dc, book.dates.npv_date).map_err(E::from)?;
    let empty = DatedYoyFit {
        strikes: ks.to_vec(),
        rows: vec![],
        fixings: vec![],
    };
    let mut before = 0;
    let mut total = Rat::zero();
    let mut known_px = vec![(Rat::zero(), Rat::zero()); ks.len()];
    let mut prev: Vec<Quote> = vec![];
    let mut periods = vec![];
    let mut last_month = None;
    for (m, input) in market.iter().zip(inputs) {
        let rows = m.trade.optionlets();
        let index = m.trade.index();
        let mut a = Rat::zero();
        let mut known = vec![];
        let mut known_cash = vec![];
        let mut months = vec![];
        for (row, w, f) in observations(
            &rows[before..],
            index,
            book.date,
            book.history,
            book.dates,
            &disc,
        )? {
            if let Some(y) = f {
                known.push(row);
                known_cash.push((rat(w.val()), rat(y.val())));
            } else {
                let d = row.observation.first_month();
                let prev_month = months.last().copied().or(last_month);
                if prev_month.is_some_and(|p| d <= p) {
                    return Err(GlobalYoyError::UnsupportedStep);
                }
                // A zero volatility clock with a still-unpublished fixing is not
                // an arbitrary marginal-law distribution (the model uses intrinsic).
                let expiry = book.vc.year_fraction(book.base, d, None, None);
                if d <= book.base || !expiry.is_finite() || expiry <= 0. {
                    return Err(GlobalYoyError::UnsupportedStep);
                }
                months.push(d);
                a += rat(w.val());
            }
        }
        let sum = &total + &a;
        for (p, &k) in known_px.iter_mut().zip(ks) {
            p.0 += rat(book.price(index, &known, &empty, k, true)?.val());
            p.1 += rat(book.price(index, &known, &empty, k, false)?.val());
        }
        let mut eq = Set::default();
        if months.is_empty() {
            if m.selected_forward.is_some() {
                return Err(E::InvalidInput.into());
            }
            eq.equal(mean(), &Rat::zero());
        } else if let Some(v) = m.selected_forward {
            eq.equal(mean().minus(&Form::n(&a * rat(v.val()))), &Rat::zero());
        }
        let level = m.quotes.iter().map(|q| q.pv.val()).fold(0., f64::max);
        let eps = rat(tol.min(level * 64. * f64::EPSILON));
        let mut anchor: Option<Rat> = None;
        let mut qs: Vec<Option<Quote>> = vec![None; ks.len()];
        for &i in &input.order {
            let k = rat(ks[i]);
            let c = input.quotes[i].cap.map(|v| rat(v.val()) - &known_px[i].0);
            let p = input.quotes[i].floor.map(|v| rat(v.val()) - &known_px[i].1);
            if let (Some(c), Some(p)) = (&c, &p) {
                let y = c - p + &sum * &k;
                if let Some(known) = &anchor {
                    if (&y - known).abs() > rat(tol) {
                        return Err(E::Parity.into());
                    }
                } else {
                    eq.equal(Form::var(1).minus(&Form::n(y.clone())), &eps);
                    anchor = Some(y);
                }
            }
            qs[i] = Some(match (c, p) {
                (Some(c), Some(p)) if p < c => Quote {
                    cap: false,
                    amount: p,
                },
                (Some(c), _) => Quote {
                    cap: true,
                    amount: c,
                },
                (_, Some(p)) => Quote {
                    cap: false,
                    amount: p,
                },
                _ => return Err(E::QuoteGrid.into()),
            });
        }
        let quotes: Vec<_> = qs.into_iter().map(Option::unwrap).collect();
        let mut points = vec![];
        let mut end_payoffs = vec![];
        for (i, &k) in ks.iter().enumerate() {
            let (mut c, mut p) = quotes[i].sides(Form::var(1), &sum, k);
            end_payoffs.push((
                c.plus(&Form::n(known_px[i].0.clone())),
                p.plus(&Form::n(known_px[i].1.clone())),
            ));
            if !prev.is_empty() {
                let (pc, pp) = prev[i].sides(Form::var(0), &total, k);
                c = c.minus(&pc);
                p = p.minus(&pp);
            }
            if months.is_empty() {
                eq.equal(c.clone(), &eps);
                eq.equal(p.clone(), &eps);
            }
            points.push((k, c, p));
        }
        let mut law = eq.clone();
        if !months.is_empty() {
            attach_shape(&mut law, points.clone(), &a, support, &eps);
        }
        if let Some(&last) = months.last() {
            last_month = Some(last);
        }
        periods.push(Period {
            eq,
            law,
            weight: a,
            months,
            known: known_cash,
            eps,
            points,
            end_payoffs,
            singleton: false,
            paired: anchor.is_some(),
        });
        before = rows.len();
        total = sum;
        prev = quotes;
    }
    Ok(periods)
}
fn backwards(ps: &[Period], native: bool, w: &mut Work) -> G<Vec<Interval>> {
    let mut back = vec![Interval::full(); ps.len() + 1];
    for j in (0..ps.len()).rev() {
        let mut s = ps[j].law.clone();
        s.attach(&back[j + 1], Form::var(1));
        if native && !ps[j].months.is_empty() {
            s.strict(mean().plus(&Form::n(ps[j].weight.clone())));
        }
        back[j] = project(&s, &Form::var(0), w)?;
    }
    Ok(back)
}

/// Determine full-book ranges on one common original strike grid and price a
/// compatible path. A new tenor may add known cash and zero or more strictly
/// increasing, positive-expiry live fixing months; when a step adds multiple
/// live months, its aggregate marginal law is solved over the block's total
/// live annuity and distributed identically across those months in the witness.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_global_dated_yoy<T: Real, D: YieldTermStructure<T> + ?Sized>(
    market: &[DatedYoyQuoteSlice<'_, T>],
    as_of: Date,
    history: YoyHistory<'_>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    model: YoyVolModel<T>,
    vol_base_date: Date,
    vol_clock: &DayCounter,
    options: GlobalYoyOptions,
) -> G<GlobalDatedYoyFit<T>> {
    TapeScope::rollback_on_err(|| {
        if market.is_empty()
            || !dates.valid(as_of, discount.reference_date())
            || !options.calibration.pv_tolerance.is_finite()
            || options.calibration.pv_tolerance < 0.
        {
            return Err(E::InvalidInput.into());
        }
        if options.max_work == 0 {
            return Err(GlobalYoyError::WorkLimit);
        }
        let mut w = Work {
            limit: options.max_work,
            spent: 0,
            rounded: false,
        };
        for m in market {
            w.take(m.quotes.len())?;
        }
        let mut ks: Vec<_> = market[0]
            .quotes
            .iter()
            .map(|q| canonical(q.strike))
            .collect();
        ks.sort_by(f64::total_cmp);
        ks.dedup();
        if ks.is_empty() {
            return Err(E::QuoteGrid.into());
        }
        let support = effective_support(options.calibration.support, model)?;
        let book = Book {
            date: as_of,
            history,
            d: discount,
            dc: discount_clock,
            dates,
            model,
            base: vol_base_date,
            vc: vol_clock,
        };
        // The exact projection needs only primal cash. The live witness
        // below records the pricing and fixing risks once.
        let mut ps = TapeScope::probe(|| {
            legs(
                market,
                &ks,
                &book,
                support,
                options.calibration.pv_tolerance,
            )
        })?;
        let mut front = vec![Interval::point(Rat::zero())];
        for (j, p) in ps.iter().enumerate() {
            let mut s = p.law.clone();
            s.attach(&front[j], Form::var(0));
            front.push(project(&s, &Form::var(1), &mut w)?);
        }
        let back = backwards(&ps, false, &mut w)?;
        let mut singletons = vec![false; ps.len()];
        let mut all = vec![];
        let mut need_native = false;
        for (j, p) in ps.iter().enumerate() {
            if !p.months.is_empty() {
                let mut s = p.law.clone();
                s.attach(&front[j], Form::var(0));
                s.attach(&back[j + 1], Form::var(1));
                let band = project(&s, &mean(), &mut w)?;
                if band.lo.value.as_ref().is_none_or(|v| v <= &(-&p.weight)) {
                    need_native = true;
                }
                singletons[j] = band.singleton();
                all.push(band);
            }
        }
        let real = if need_native {
            Some(backwards(&ps, true, &mut w).map_err(|e| {
                if matches!(e, GlobalYoyError::Infeasible) {
                    GlobalYoyError::NoDatedWitness
                } else {
                    e
                }
            })?)
        } else {
            None
        };
        let suffix = real.as_ref().unwrap_or(&back);
        let mut chosen = vec![Rat::zero()];
        let mut forwards = vec![];
        let mut inputs = vec![];
        let mut bands = all.into_iter();
        for (j, (p, m)) in ps.iter().zip(market).enumerate() {
            let x = &chosen[j];
            let mut s = p.law.clone();
            s.attach(&Interval::point(x.clone()), Form::var(0));
            s.attach(&suffix[j + 1], Form::var(1));
            if need_native && !p.months.is_empty() {
                s.strict(mean().plus(&Form::n(p.weight.clone())));
            }
            let feasible = project(&s, &Form::var(1), &mut w).map_err(|e| {
                if need_native && matches!(e, GlobalYoyError::Infeasible) {
                    GlobalYoyError::NoDatedWitness
                } else {
                    e
                }
            })?;
            let y = feasible.pick(x, &(&p.weight / rat(32.)));
            let mut selected = m.selected_forward;
            if !p.months.is_empty() {
                let mut iv = bands.next().unwrap();
                let tight = iv.singleton();
                for cut in [&mut iv.lo, &mut iv.hi] {
                    if let Some(v) = &mut cut.value {
                        *v /= &p.weight;
                    }
                }
                let f = finite(&((&y - x) / &p.weight))?;
                if f <= -1. {
                    return Err(GlobalYoyError::Numerical);
                }
                let origin = if p.paired {
                    GlobalYoyOrigin::Parity
                } else if selected.is_some() {
                    GlobalYoyOrigin::Selected
                } else if tight {
                    GlobalYoyOrigin::ConstraintBoundary
                } else {
                    GlobalYoyOrigin::Representative
                };
                if !p.paired && selected.is_none() {
                    selected = Some(T::from_f64(f));
                }
                let band = iv.view()?;
                for &month in &p.months {
                    forwards.push(GlobalYoyForward {
                        row: j,
                        month,
                        band,
                        chosen: f,
                        origin,
                    });
                }
            }
            chosen.push(y);
            inputs.push(DatedYoyQuoteSlice {
                trade: m.trade,
                quotes: m.quotes,
                selected_forward: selected,
            });
        }
        for (p, single) in ps.iter_mut().zip(singletons) {
            p.singleton = single;
        }
        let DatedYoyCalibration::Fitted(witness) = calibrate_dated_yoy_impl(
            &inputs,
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            model,
            vol_base_date,
            vol_clock,
            options.calibration,
            true,
        )?
        else {
            return Err(GlobalYoyError::Numerical);
        };
        debug_assert_eq!(forwards.len(), witness.fixings.len());
        for (f, n) in forwards.iter_mut().zip(&witness.fixings) {
            debug_assert_eq!(f.month, n.month);
            f.chosen = n.forward.val();
        }
        let conditional_witness_risk = forwards.iter().any(|f| {
            matches!(
                f.origin,
                GlobalYoyOrigin::ConstraintBoundary | GlobalYoyOrigin::Representative
            )
        });
        Ok(GlobalDatedYoyFit {
            conditional_witness_risk,
            forwards,
            witness,
            work: w.spent,
            used_quote_roundoff: w.rounded,
            grid: ks,
            periods: ps,
            front,
            back,
            chosen,
            support,
        })
    })
}

impl<T: Real> GlobalDatedYoyFit<T> {
    fn attach_market(&self, row: usize, s: &mut Set, conditional: bool) {
        if conditional {
            s.attach(&Interval::point(self.chosen[row].clone()), Form::var(0));
            s.attach(&Interval::point(self.chosen[row + 1].clone()), Form::var(1));
        } else {
            s.attach(&self.front[row], Form::var(0));
            s.attach(&self.back[row + 1], Form::var(1));
        }
    }
    fn coupon_range(
        &self,
        row: usize,
        k: f64,
        call: bool,
        conditional: bool,
        w: &mut Work,
    ) -> G<Interval> {
        let p = self.periods.get(row).ok_or(E::InvalidInput)?;
        if p.months.is_empty() || !k.is_finite() {
            return Err(E::InvalidInput.into());
        }
        let i = self.grid.binary_search_by(|v| v.total_cmp(&canonical(k)));
        let (mut s, obj) = match i {
            Ok(i) => (
                p.law.clone(),
                if call {
                    p.points[i].1.clone()
                } else {
                    p.points[i].2.clone()
                },
            ),
            Err(i) => {
                let c = Form::var(2);
                let put = c.minus(&mean()).plus(&Form::n(&p.weight * rat(k)));
                let mut pts = p.points.clone();
                pts.insert(i, (k, c.clone(), put.clone()));
                let mut set = p.eq.clone();
                attach_shape(&mut set, pts, &p.weight, self.support, &p.eps);
                (set, if call { c } else { put })
            }
        };
        self.attach_market(row, &mut s, conditional);
        project(&s, &obj, w)
    }

    /// Globally sharp original-currency price range for the *newly live
    /// coupon(s)* of this input row, including additional unquoted strikes.
    pub fn coupon_price_band(
        &self,
        row: usize,
        strike: f64,
        is_cap: bool,
        max_work: usize,
    ) -> G<GlobalYoyPriceRange> {
        if max_work == 0 {
            return Err(GlobalYoyError::WorkLimit);
        }
        let mut w = Work {
            limit: max_work,
            spent: 0,
            rounded: self.used_quote_roundoff,
        };
        let r = self.coupon_range(row, strike, is_cap, false, &mut w)?;
        Ok(GlobalYoyPriceRange {
            cash: r.view()?,
            scope: GlobalYoyPriceScope::Global,
            work: w.spent,
            used_quote_roundoff: w.rounded,
        })
    }

    /// Cumulative term premium. On-grid queries, or a single live coupon,
    /// have full-book bounds. At an extra strike with several undetermined
    /// means we return only the range *conditional on the compatible rational
    /// witness*. Displayed rates and prices are binary64 presentations of this path.
    pub fn term_price_band(
        &self,
        row: usize,
        strike: f64,
        is_cap: bool,
        max_work: usize,
    ) -> G<GlobalYoyPriceRange> {
        if row >= self.periods.len() || !strike.is_finite() {
            return Err(E::InvalidInput.into());
        }
        if max_work == 0 {
            return Err(GlobalYoyError::WorkLimit);
        }
        let mut w = Work {
            limit: max_work,
            spent: 0,
            rounded: self.used_quote_roundoff,
        };
        let ps = &self.periods[..=row];
        let k = rat(strike);
        let (mut scope, mut r) = (GlobalYoyPriceScope::Global, Interval::point(Rat::zero()));
        if let Ok(i) = self
            .grid
            .binary_search_by(|v| v.total_cmp(&canonical(strike)))
        {
            let p = &ps[row];
            let mut s = p.law.clone();
            self.attach_market(row, &mut s, false);
            let pair = &p.end_payoffs[i];
            r = project(&s, if is_cap { &pair.0 } else { &pair.1 }, &mut w)?;
        } else {
            let several = ps.iter().filter(|p| !p.months.is_empty()).count() > 1;
            if several && ps.iter().any(|p| !p.months.is_empty() && !p.singleton) {
                scope = GlobalYoyPriceScope::WitnessConditional;
            }
            for (j, p) in ps.iter().enumerate() {
                if !p.months.is_empty() {
                    r = r.add(&self.coupon_range(j, strike, is_cap, several, &mut w)?);
                }
                let known = p
                    .known
                    .iter()
                    .map(|(a, f)| {
                        let d = if is_cap { f - &k } else { &k - f };
                        a * d.max(Rat::zero())
                    })
                    .sum::<Rat>();
                r = r.add(&Interval::point(known));
            }
        }
        Ok(GlobalYoyPriceRange {
            cash: r.view()?,
            scope,
            work: w.spent,
            used_quote_roundoff: w.rounded,
        })
    }
}
