use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceCashBand {
    pub lower: f64,
    pub upper: f64,
    pub lower_witness: f64,
    pub upper_witness: f64,
    pub lower_attainment: StripAttainment,
    pub upper_attainment: StripAttainment,
}
impl VarianceCashBand {
    fn point(x: f64) -> Self {
        Self {
            lower: x,
            upper: x,
            lower_witness: x,
            upper_witness: x,
            lower_attainment: StripAttainment::Attained,
            upper_attainment: StripAttainment::Attained,
        }
    }
    fn from_bounds(s: &LogVarianceRange, a: &Q, b: &Q) -> Res<Self> {
        let (l, r) = if a.is_positive() {
            (&s.minimum, &s.maximum)
        } else {
            (&s.maximum, &s.minimum)
        };
        let val = |v: &Q, up| rounded(&(a * v + b), up);
        Ok(Self {
            lower: l
                .bound
                .as_ref()
                .map(|x| val(x, false))
                .transpose()?
                .unwrap_or(f64::NEG_INFINITY),
            upper: r
                .bound
                .as_ref()
                .map(|x| val(x, true))
                .transpose()?
                .unwrap_or(f64::INFINITY),
            lower_witness: val(&l.witness_bound, true)?,
            upper_witness: val(&r.witness_bound, false)?,
            lower_attainment: l.attainment,
            upper_attainment: r.attainment,
        })
    }
}
#[derive(Clone, Debug)]
pub struct DatedVarianceStripValue {
    pub remaining: Option<LogVarianceRange>,
    pub lower_hedge: Option<IssuedVarianceHedge>,
    pub upper_hedge: Option<IssuedVarianceHedge>,
    pub fair_variance: Option<VarianceCashBand>,
    pub payment_amount: VarianceCashBand,
    pub npv: VarianceCashBand,
}
impl DatedVarianceSwap<f64> {
    /// Bounds for the original signed position. Tolerance applies to NPV in
    /// reporting currency, not to an arbitrary quadrature weight or annualized rate.
    #[allow(clippy::too_many_arguments)]
    pub fn price_from_premium_strips(
        &self,
        asof: Date,
        dates: SwapValuationDates,
        discount: &EquityDiscountCurve,
        history: VarianceHistory<'_, f64>,
        start_strip: Option<&DatedVariancePremiumStrip>,
        end_strip: Option<&DatedVariancePremiumStrip>,
        accuracy: VarianceStripAccuracy,
    ) -> Res<DatedVarianceStripValue> {
        if !dates.valid(asof, discount.reference_date())
            || !accuracy.absolute_tolerance.is_finite()
            || accuracy.absolute_tolerance <= 0.
        {
            return Err(Error::Input);
        }
        let (start, end) = match &self.observations {
            VarianceObservations::Continuous { start, end } => (*start, *end),
            VarianceObservations::Sampled(v) => (v[0], v[v.len() - 1]),
        };
        if !dates.entitled(self.payment) || asof >= end {
            let v = self
                .price(
                    asof,
                    dates,
                    discount,
                    &crate::VarianceSwapMarket {
                        spot: None,
                        dynamics: None,
                        history,
                        financing: None,
                        dividend_yield: None,
                        todays_close: crate::VarianceTodayClose::BookedOnly,
                    },
                )
                .map_err(|_| Error::Window)?;
            return Ok(DatedVarianceStripValue {
                remaining: None,
                lower_hedge: None,
                upper_hedge: None,
                fair_variance: v.fair_variance.map(VarianceCashBand::point),
                payment_amount: VarianceCashBand::point(v.payment_amount),
                npv: VarianceCashBand::point(v.npv),
            });
        }
        if !matches!(self.observations, VarianceObservations::Continuous { .. }) {
            return Err(Error::Window);
        }
        let b = end_strip.ok_or(Error::Window)?;
        if b.basis.as_of != asof
            || b.basis.index != self.index
            || b.basis.fixing != end
            || (start > asof) != start_strip.is_some()
            || start_strip.is_some_and(|p| p.basis.fixing != start)
        {
            return Err(Error::Window);
        }
        let accrued = if start < asof {
            match history {
                VarianceHistory::QuadraticVariation {
                    index,
                    from,
                    through,
                    variation,
                } if index == &self.index
                    && from == start
                    && through == asof
                    && variation.is_finite()
                    && variation >= 0. =>
                {
                    q(variation)
                }
                _ => return Err(Error::Window),
            }
        } else {
            Q::zero()
        };
        use crate::VarianceTradeQuote::*;
        let (s, i) = match self.quote {
            Decimal {
                strike,
                signed_notional,
            } => (q(signed_notional), -q(signed_notional) * q(strike)),
            VariancePoints {
                strike_points,
                signed_notional_per_point: n,
            } => (q(n) * q(1e4), -q(n) * q(strike_points)),
            VolatilityVega {
                strike_vol_points: p,
                signed_vega: n,
            } => (q(5000.) * q(n) / q(p), -q(n) * q(p) / two()),
        };
        let df = factor(discount, dates.npv_date, self.payment)?;
        let first = start_strip
            .map(|s| Funding::new(s, dates.npv_date, discount))
            .transpose()?;
        let last = Funding::new(b, dates.npv_date, discount)?;
        let annual = binary(self.annualizer)?;
        let a = s * &annual;
        let b0 = &a * &accrued + i;
        if df <= Q::zero() {
            return Err(Error::Numerical);
        }
        let tol = q(accuracy.absolute_tolerance) / (&df * a.abs());
        let res = solve::bounds(start_strip, b, tol * q(0.9), accuracy)?;
        let issued = |ex: &LogVarianceExtreme| -> Res<Option<IssuedVarianceHedge>> {
            let Some(rule) = &ex.hedge else {
                return Ok(None);
            };
            let scale = &a * &df;
            let (last, cost) = last.holdings(&rule.end, rule.sign, &scale)?;
            let previous = first
                .as_ref()
                .map(|m| m.holdings(&rule.start, rule.sign, &scale))
                .transpose()?;
            let mark = &b0 * &df
                + cost
                + previous
                    .as_ref()
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
            Ok(Some(IssuedVarianceHedge {
                first: previous.map(|p| p.0),
                last,
                swap_payment: self.payment,
                fixed_cash_at_swap_payment: display(&b0)?,
                original_npv: display(&mark)?,
                monitor_from: asof.max(start),
                monitor_until: end,
                reset_forward: start_strip.map(|s| s.basis.forward),
                exposure: a.clone(),
                rule: rule.clone(),
            }))
        };
        let (lo, hi) = if a.is_positive() {
            (&res.minimum, &res.maximum)
        } else {
            (&res.maximum, &res.minimum)
        };
        let npv = VarianceCashBand::from_bounds(&res, &(&a * &df), &(&b0 * &df))?;
        if npv.lower.is_finite() && npv.lower_witness - npv.lower > accuracy.absolute_tolerance
            || npv.upper.is_finite() && npv.upper - npv.upper_witness > accuracy.absolute_tolerance
        {
            return Err(Error::Resolution);
        }
        Ok(DatedVarianceStripValue {
            lower_hedge: issued(lo)?,
            upper_hedge: issued(hi)?,
            fair_variance: Some(VarianceCashBand::from_bounds(
                &res,
                &annual,
                &(&accrued * &annual),
            )?),
            payment_amount: VarianceCashBand::from_bounds(&res, &a, &b0)?,
            npv,
            remaining: Some(res),
        })
    }
}

/// Original instruments and quantities. A unit of the index leg pays the
/// observed fixing in currency on the option payment date.
#[derive(Clone, Debug)]
pub struct DatedStripHoldings {
    pub fixing: Date,
    pub payment: Date,
    pub cash: f64,
    pub index_units: f64,
    pub option_positions: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct IssuedVarianceHedge {
    pub first: Option<DatedStripHoldings>,
    pub last: DatedStripHoldings,
    pub swap_payment: Date,
    pub fixed_cash_at_swap_payment: f64,
    /// Mark of these holdings using the original input premiums.
    pub original_npv: f64,
    pub monitor_from: Date,
    pub monitor_until: Date,
    reset_forward: Option<f64>,
    exposure: Q,
    rule: StripHedge,
}
impl IssuedVarianceHedge {
    /// Calendar hedge in payment-date currency per move of S/F; monitor this
    /// normalized stock, not the unadjusted spot. Convert to time-t shares by
    /// multiplying by D(t,payment)/F(t) on the specified carry scenario.
    /// For an observed index fixing use `reset_strategy_at_price`, not a rounded S/F.
    pub fn reset_strategy(&self, normalized_fixing: f64) -> Res<StripResetStrategy> {
        self.rule
            .strategy(stock_ratio(normalized_fixing, 1.)?, &self.exposure)
    }
    /// For an outstanding forward reset, use the original index fixing. This
    /// preserves equality at a traded strike before division by its forward.
    pub fn reset_strategy_at_price(&self, fixing: f64) -> Res<StripResetStrategy> {
        let f = self.reset_forward.ok_or(Error::Window)?;
        self.rule.strategy(stock_ratio(fixing, f)?, &self.exposure)
    }
    /// In addition to the reset hedge, continuously hold this exposure on the
    /// monitored window: QV = −2 log(X_end/X_start) + 2∫dX/X.
    pub fn log_replication_holding(&self, normalized_price: f64) -> Res<f64> {
        if normalized_price <= 0. || !normalized_price.is_finite() {
            return Err(Error::Input);
        }
        display(&(two() * &self.exposure / q(normalized_price)))
    }
}
fn factor(d: &EquityDiscountCurve, report: Date, pay: Date) -> Res<Q> {
    let (a, b) = variance_discount_parts(d, report, pay).map_err(|_| Error::Window)?;
    if !b.is_finite() || b <= 0. {
        return Err(Error::Numerical);
    }
    Ok(binary(a)? * q(b))
}
struct Funding<'a> {
    strip: &'a DatedVariancePremiumStrip,
    df_pay: Q,
    df_quote: Q,
}
impl<'a> Funding<'a> {
    fn new(m: &'a DatedVariancePremiumStrip, report: Date, d: &EquityDiscountCurve) -> Res<Self> {
        let df = factor(d, m.basis.premium_npv_date, m.basis.payment)?;
        if (&df - &m.discount).abs() > q(32. * f64::EPSILON) * &m.discount {
            return Err(Error::Window);
        }
        Ok(Self {
            strip: m,
            df_pay: factor(d, report, m.basis.payment)?,
            df_quote: factor(d, report, m.basis.premium_npv_date)?,
        })
    }
    fn holdings(&self, p: &Portfolio, sign: i32, scale: &Q) -> Res<(DatedStripHoldings, Q)> {
        let m = self.strip;
        let (c, stock, options) = m.quantities(p, sign)?;
        let mult = scale / &self.df_pay;
        let cash = c * &mult;
        let index = stock * &mult / q(m.basis.forward);
        let mut cost = (&cash + &index * q(m.basis.forward)) * &self.df_pay;
        let units = options
            .iter()
            .zip(&m.quotes)
            .map(|(v, z)| {
                let u = v * &mult;
                cost += &u * q(z.terms.pv) * &self.df_quote;
                display(&u)
            })
            .collect::<Res<_>>()?;
        Ok((
            DatedStripHoldings {
                cash: display(&cash)?,
                index_units: display(&index)?,
                option_positions: units,
                fixing: m.basis.fixing,
                payment: m.basis.payment,
            },
            cost,
        ))
    }
}
