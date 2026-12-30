//! Checked reduced-state quote risk and proposal-only legal-set search.
use super::*;
use nalgebra::{DMatrix, DVector};
use ql_ad::Dual2;
use ql_time::Date;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleQuoteRiskScope {
    FrozenSurrogateInitialStateQuotePullback,
}
/// Dynamic second-order jet; Hessian entries are unscaled derivatives.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteJet {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}
impl ConvertibleQuoteJet {
    fn zero(value: f64, n: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; n],
            hessian: vec![vec![0.0; n]; n],
        }
    }
    pub fn validate(&self, n: usize) -> Result<(), AscotXvaError> {
        if !self.value.is_finite()
            || self.gradient.len() != n
            || self.hessian.len() != n
            || self.gradient.iter().any(|x| !x.is_finite())
            || self
                .hessian
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
            || (0..n).any(|a| (0..n).any(|b| self.hessian[a][b] != self.hessian[b][a]))
        {
            return Err(netting_input(
                "invalid quote jet shape, symmetry or finite lanes",
            ));
        }
        Ok(())
    }
    pub fn desk_units(&self, units: &[f64]) -> Result<Self, AscotXvaError> {
        self.validate(units.len())?;
        if units.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(netting_input("invalid quote units"));
        }
        let mut out = self.clone();
        for a in 0..units.len() {
            out.gradient[a] *= units[a];
            for b in a..units.len() {
                out.hessian[a][b] = quote_unit_product(units[a], units[b], out.hessian[a][b]);
                out.hessian[b][a] = out.hessian[a][b];
            }
        }
        out.validate(units.len())?;
        Ok(out)
    }
}
// Keep each caller's multiplication order unless the intermediate
// product loses its scale before the final unit conversion.
pub(super) fn quote_unit_product(a: f64, b: f64, c: f64) -> f64 {
    let p = a * b;
    if p.is_normal() || a == 0.0 || b == 0.0 {
        p * c
    } else {
        (ql_ad::ScaledJetCoeff::from_f64(a) * b * c).to_f64()
    }
}

/// All diagonal and off-diagonal block pairs are evaluated, including when dim > N.
pub fn convertible_quote_jets<const N: usize>(
    values: &[f64],
    evaluate: impl Fn(&[Dual2<N>]) -> Result<Vec<Dual2<N>>, AscotXvaError>,
) -> Result<Vec<ConvertibleQuoteJet>, AscotXvaError> {
    if N < 2 || values.is_empty() || values.iter().any(|x| !x.is_finite()) {
        return Err(netting_input(
            "quote jets require finite coordinates and at least two lanes",
        ));
    }
    let dim = values.len();
    let width = N / 2;
    let blocks = dim.div_ceil(width);
    let mut out = Vec::<ConvertibleQuoteJet>::new();
    for i in 0..blocks {
        for j in i..blocks {
            let mut active = (i * width..((i + 1) * width).min(dim)).collect::<Vec<_>>();
            if i != j {
                active.extend(j * width..((j + 1) * width).min(dim));
            }
            let mut x = values
                .iter()
                .map(|x| Dual2::from_value(*x))
                .collect::<Vec<_>>();
            for (lane, &coordinate) in active.iter().enumerate() {
                x[coordinate] = Dual2::try_variable(values[coordinate], lane)
                    .ok_or(netting_input("quote AD seed out of bounds"))?;
            }
            let y = evaluate(&x)?;
            if y.is_empty() || y.iter().any(|y| !y.finite()) {
                return Err(netting_input("nonfinite quote residual jet"));
            }
            if out.is_empty() {
                out = y
                    .iter()
                    .map(|v| ConvertibleQuoteJet::zero(v.val, dim))
                    .collect();
            }
            if out.len() != y.len() {
                return Err(netting_input("quote output dimension changed"));
            }
            for (o, y) in out.iter_mut().zip(y) {
                if o.value.to_bits() != y.val.to_bits() {
                    return Err(netting_input("seed-dependent quote residual value"));
                }
                for (a, &ia) in active.iter().enumerate() {
                    o.gradient[ia] = y.d1[a];
                    for (b, &ib) in active.iter().enumerate().skip(a) {
                        o.hessian[ia][ib] = y.d2[a][b];
                        o.hessian[ib][ia] = y.d2[a][b];
                    }
                }
            }
        }
    }
    Ok(out)
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuotePullback {
    /// Generic algebraic IFTs may be unbound; desk installation requires both fields.
    pub as_of: Option<Date>,
    pub currency: Option<ccb::Currency>,
    pub scope: ConvertibleQuoteRiskScope,
    pub quote_ids: Vec<String>,
    pub quote_values: Vec<f64>,
    pub quote_units: Vec<f64>,
    /// Calibrated coordinates kappa(q), followed separately by theta=phi(kappa,q).
    pub calibration: Vec<ConvertibleQuoteJet>,
    pub states: Vec<ConvertibleQuoteJet>,
    pub scaled_condition: f64,
    pub max_scaled_residual: f64,
}
impl ConvertibleQuotePullback {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let n = self.quote_ids.len();
        if n == 0
            || self.as_of.is_some() != self.currency.is_some()
            || self.quote_values.len() != n
            || self.quote_units.len() != n
            || self.calibration.is_empty()
            || self.states.is_empty()
            || !self.scaled_condition.is_finite()
            || self.scaled_condition < 1.0
            || self.scaled_condition > 1e12
            || !self.max_scaled_residual.is_finite()
            || self.max_scaled_residual < 0.0
            || self.max_scaled_residual > 1e-10
            || self.quote_values.iter().any(|x| !x.is_finite())
            || self.quote_units.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || self
                .quote_ids
                .iter()
                .enumerate()
                .any(|(i, id)| id.trim().is_empty() || self.quote_ids[..i].contains(id))
        {
            return Err(netting_input(
                "invalid quote pullback registry or diagnostics",
            ));
        }
        for jet in self.calibration.iter().chain(&self.states) {
            jet.validate(n)?;
        }
        Ok(())
    }
    /// Pull back an already-computed scalar primitive channel, not a newly quote-defined margin.
    pub fn pullback<const F: usize>(
        &self,
        primitive: Dual2<F>,
    ) -> Result<ConvertibleQuoteJet, AscotXvaError> {
        self.validate()?;
        if self.states.len() != F || !primitive.finite() {
            return Err(netting_input("primitive quote pullback shape/lanes"));
        }
        let f = ConvertibleQuoteJet {
            value: primitive.val,
            gradient: primitive.d1.to_vec(),
            hessian: primitive.d2.iter().map(|r| r.to_vec()).collect(),
        };
        compose(&f, &self.states)
    }
    pub fn summary_channels(
        &self,
        primitive: &ConvertibleCrossFactorCurvatureSummary,
    ) -> Result<[ConvertibleQuoteJet; 10], AscotXvaError> {
        self.validate()?;
        primitive.validate()?;
        if primitive.factors.len() != self.states.len() {
            return Err(netting_input("quote summary factor shape"));
        }
        let jets = (0..10)
            .map(|channel| {
                compose(
                    &ConvertibleQuoteJet {
                        value: primitive.values[channel],
                        gradient: primitive.gradients.iter().map(|g| g[channel]).collect(),
                        hessian: primitive
                            .hessians
                            .iter()
                            .map(|r| r.iter().map(|h| h[channel]).collect())
                            .collect(),
                    },
                    &self.states,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(jets.try_into().unwrap())
    }
    pub fn channels<const F: usize>(
        &self,
        channels: [Dual2<F>; 10],
    ) -> Result<[ConvertibleQuoteJet; 10], AscotXvaError> {
        let v = channels
            .into_iter()
            .map(|x| self.pullback(x))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(v.try_into().unwrap())
    }
}
fn compose(
    f: &ConvertibleQuoteJet,
    map: &[ConvertibleQuoteJet],
) -> Result<ConvertibleQuoteJet, AscotXvaError> {
    f.validate(map.len())?;
    let n = map[0].gradient.len();
    let mut out = ConvertibleQuoteJet::zero(f.value, n);
    for a in 0..n {
        out.gradient[a] = (0..map.len())
            .map(|i| f.gradient[i] * map[i].gradient[a])
            .sum();
        for b in a..n {
            out.hessian[a][b] = (0..map.len())
                .map(|i| {
                    f.gradient[i] * map[i].hessian[a][b]
                        + (0..map.len())
                            .map(|j| f.hessian[i][j] * map[i].gradient[a] * map[j].gradient[b])
                            .sum::<f64>()
                })
                .sum();
            out.hessian[b][a] = out.hessian[a][b];
        }
    }
    out.validate(n)?;
    Ok(out)
}
/// Exact square-system IFT at an already calibrated root. One row/column-scaled
/// checked LU serves every T/U RHS. No pseudo-inverse or solver-iteration AD.
pub fn implicit_convertible_quote_pullback<const N: usize>(
    kappa: &[f64],
    quote_ids: &[String],
    quotes: &[f64],
    units: &[f64],
    residual: impl Fn(&[Dual2<N>], &[Dual2<N>]) -> Result<Vec<Dual2<N>>, AscotXvaError>,
    state_map: impl Fn(&[Dual2<N>], &[Dual2<N>]) -> Result<Vec<Dual2<N>>, AscotXvaError>,
) -> Result<ConvertibleQuotePullback, AscotXvaError> {
    let (m, n) = (kappa.len(), quotes.len());
    if m == 0 || n == 0 {
        return Err(netting_input("empty calibration"));
    }
    let all = kappa.iter().chain(quotes).copied().collect::<Vec<_>>();
    let r = convertible_quote_jets::<N>(&all, |x| residual(&x[..m], &x[m..]))?;
    if r.len() != m {
        return Err(netting_input("underidentified or nonsquare calibration"));
    }
    let j = DMatrix::from_fn(m, m, |i, j| r[i].gradient[j]);
    let row = (0..m)
        .map(|i| {
            (0..m)
                .map(|c| {
                    let x = j_value(&j, i, c);
                    x * x
                })
                .sum::<f64>()
                .sqrt()
        })
        .collect::<Vec<_>>();
    if row.iter().any(|x| !x.is_finite() || *x == 0.0) {
        return Err(netting_input("singular quote calibration"));
    }
    let column = (0..m)
        .map(|k| {
            (0..m)
                .map(|i| (j[(i, k)] / row[i]).abs())
                .fold(0.0_f64, f64::max)
        })
        .collect::<Vec<_>>();
    if column.contains(&0.0) {
        return Err(netting_input("singular quote calibration"));
    }
    let a = DMatrix::from_fn(m, m, |i, k| j[(i, k)] / row[i] / column[k]);
    let lu = a.clone().lu();
    let inv = lu
        .solve(&DMatrix::identity(m, m))
        .ok_or(netting_input("singular quote calibration"))?;
    let norm = |a: &DMatrix<f64>| {
        (0..m)
            .map(|i| (0..m).map(|k| a[(i, k)].abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
    };
    let condition = norm(&a) * norm(&inv);
    if !condition.is_finite() || condition > 1e12 {
        return Err(netting_input("ill-conditioned quote calibration"));
    }
    let mut error = r
        .iter()
        .enumerate()
        .map(|(i, r)| r.value.abs() / row[i])
        .fold(0.0_f64, f64::max);
    if error > 1e-10 {
        return Err(netting_input("quote calibration is not a root"));
    }
    let mut solve = |rhs: DVector<f64>| -> Result<DVector<f64>, AscotXvaError> {
        let scaled = DVector::from_fn(m, |i, _| rhs[i] / row[i]);
        let z = lu
            .solve(&scaled)
            .ok_or(netting_input("singular quote calibration"))?;
        let backward = (&a * &z - &scaled).amax() / (1.0 + norm(&a) * z.amax() + scaled.amax());
        error = error.max(backward);
        let x = DVector::from_fn(m, |i, _| z[i] / column[i]);
        if !backward.is_finite() || backward > 1e-11 || x.iter().any(|x| !x.is_finite()) {
            return Err(netting_input("quote IFT solve residual/overflow"));
        }
        Ok(x)
    };
    // A small residual can still be a material displacement when the system
    // is stiff.  Check the actual Newton correction in kappa units instead of
    // comparing an unscaled residual to an absolute constant.  Because the
    // same row scaling is applied to `rhs` and `J`, multiplying any residual
    // equation by 2^k leaves this correction unchanged.
    let correction = solve(DVector::from_iterator(m, r.iter().map(|x| x.value)))?;
    let max_newton_step = correction.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if !max_newton_step.is_finite() || max_newton_step > 1e-10 {
        return Err(netting_input("quote calibration is not a root"));
    }
    let mut map = kappa
        .iter()
        .map(|&v| ConvertibleQuoteJet::zero(v, n))
        .collect::<Vec<_>>();
    for a in 0..n {
        let t = solve(DVector::from_fn(m, |i, _| -r[i].gradient[m + a]))?;
        for i in 0..m {
            map[i].gradient[a] = t[i];
        }
    }
    let tangent = |i: usize, a: usize, map: &[ConvertibleQuoteJet]| {
        if i < m {
            map[i].gradient[a]
        } else {
            f64::from(i == m + a)
        }
    };
    for a in 0..n {
        for b in a..n {
            let rhs = DVector::from_fn(m, |i, _| {
                -(0..m + n)
                    .map(|k| {
                        (0..m + n)
                            .map(|l| r[i].hessian[k][l] * tangent(k, a, &map) * tangent(l, b, &map))
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            });
            let u = solve(rhs)?;
            for i in 0..m {
                map[i].hessian[a][b] = u[i];
                map[i].hessian[b][a] = u[i];
            }
        }
    }
    let phi = convertible_quote_jets::<N>(&all, |x| state_map(&x[..m], &x[m..]))?;
    let mut full = map.clone();
    for (a, &q) in quotes.iter().enumerate() {
        let mut x = ConvertibleQuoteJet::zero(q, n);
        x.gradient[a] = 1.0;
        full.push(x);
    }
    let states = phi
        .iter()
        .map(|x| compose(x, &full))
        .collect::<Result<Vec<_>, _>>()?;
    let out = ConvertibleQuotePullback {
        as_of: None,
        currency: None,
        scope: ConvertibleQuoteRiskScope::FrozenSurrogateInitialStateQuotePullback,
        quote_ids: quote_ids.to_vec(),
        quote_values: quotes.to_vec(),
        quote_units: units.to_vec(),
        calibration: map,
        states,
        scaled_condition: condition.max(1.0),
        max_scaled_residual: error,
    };
    out.validate()?;
    Ok(out)
}
fn j_value(j: &DMatrix<f64>, i: usize, k: usize) -> f64 {
    j[(i, k)].abs()
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteCreditCurve {
    pub issuer_id: String,
    pub times: Vec<f64>,
    pub recovery: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleMarketQuoteInstrument {
    EquitySpot {
        equity: usize,
    },
    Deposit {
        maturity: f64,
        accrual: f64,
    },
    /// Single discount/forward curve, with resolved year-fraction schedule.
    ParIrs {
        payments: Vec<(f64, f64)>,
    },
    ParCds {
        credit_curve: usize,
        payments: Vec<(f64, f64)>,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarketQuoteCalibration {
    pub as_of: Date,
    pub currency: ccb::Currency,
    pub equity_ids: Vec<String>,
    pub discount_times: Vec<f64>,
    pub credit_curves: Vec<ConvertibleQuoteCreditCurve>,
    pub quote_ids: Vec<String>,
    pub instruments: Vec<ConvertibleMarketQuoteInstrument>,
}
impl ConvertibleMarketQuoteCalibration {
    pub fn dimension(&self) -> usize {
        self.equity_ids.len()
            + self.discount_times.len()
            + self
                .credit_curves
                .iter()
                .map(|c| c.times.len())
                .sum::<usize>()
    }
    pub fn quote_units(&self) -> Vec<f64> {
        self.instruments
            .iter()
            .map(|x| {
                if matches!(x, ConvertibleMarketQuoteInstrument::EquitySpot { .. }) {
                    1.0
                } else {
                    1e-4
                }
            })
            .collect()
    }
    pub fn quotes<T: SensitivityImScalar>(&self, k: &[T]) -> Result<Vec<T>, AscotXvaError> {
        let good_times = |ts: &[f64]| {
            !ts.is_empty()
                && ts.iter().all(|t| t.is_finite() && *t > 0.0)
                && ts.windows(2).all(|w| w[1] > w[0])
        };
        let ne = self.equity_ids.len();
        let nd = self.discount_times.len();
        if k.len() != self.dimension()
            || k.iter().any(|x| !x.finite())
            || !good_times(&self.discount_times)
            || k[..ne + nd].iter().any(|x| x.val() <= 0.0)
            || k[ne + nd..].iter().any(|x| x.val() < 0.0)
            || self
                .credit_curves
                .iter()
                .any(|c| !good_times(&c.times) || !(0.0..=1.0).contains(&c.recovery))
            || self.instruments.len() != self.quote_ids.len()
        {
            return Err(netting_input(
                "invalid quote curve coordinates or schedules",
            ));
        }
        let disc = DiscountCurve::new(
            self.as_of,
            self.discount_times.clone(),
            k[ne..ne + nd].to_vec(),
        );
        let mut offset = ne + nd;
        let credit = self
            .credit_curves
            .iter()
            .map(|c| {
                let x = ql_credit::SurvivalProbabilityCurve::new(
                    self.as_of,
                    c.times.clone(),
                    k[offset..offset + c.times.len()].to_vec(),
                );
                offset += c.times.len();
                x
            })
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        for instrument in &self.instruments {
            let schedule = match instrument {
                ConvertibleMarketQuoteInstrument::ParIrs { payments }
                | ConvertibleMarketQuoteInstrument::ParCds { payments, .. } => Some(payments),
                _ => None,
            };
            if schedule.is_some_and(|p| {
                !good_times(&p.iter().map(|x| x.0).collect::<Vec<_>>())
                    || p.iter().any(|x| !x.1.is_finite() || x.1 <= 0.0)
            }) {
                return Err(netting_input("invalid par quote payment schedule"));
            }
            let q = match instrument {
                ConvertibleMarketQuoteInstrument::EquitySpot { equity } => *k
                    .get(*equity)
                    .filter(|_| *equity < ne)
                    .ok_or(netting_input("unknown quote equity"))?,
                ConvertibleMarketQuoteInstrument::Deposit { maturity, accrual } => {
                    if !maturity.is_finite()
                        || *maturity <= 0.0
                        || !accrual.is_finite()
                        || *accrual <= 0.0
                    {
                        return Err(netting_input("invalid deposit convention"));
                    }
                    (T::one() / disc.discount_factor(*maturity) - T::one()) / *accrual
                }
                ConvertibleMarketQuoteInstrument::ParIrs { payments } => {
                    let annuity = payments
                        .iter()
                        .fold(T::zero(), |s, (t, w)| s + disc.discount_factor(*t) * *w);
                    (T::one() - disc.discount_factor(payments.last().unwrap().0)) / annuity
                }
                ConvertibleMarketQuoteInstrument::ParCds {
                    credit_curve,
                    payments,
                } => {
                    let curve = credit
                        .get(*credit_curve)
                        .ok_or(netting_input("unknown quote credit curve"))?;
                    // Fixed nonzero coupon avoids the engine's zero-coupon annuity division.
                    let cds = ql_credit::CreditDefaultSwap {
                        side: ql_credit::ProtectionSide::Buyer,
                        notional: 1.0,
                        running_spread: 0.01,
                        recovery_rate: self.credit_curves[*credit_curve].recovery,
                        payment_times: payments.iter().map(|x| x.0).collect(),
                        accrual_fractions: payments.iter().map(|x| x.1).collect(),
                    };
                    ql_credit::IsdaCdsEngine::price(&cds, &disc, curve).fair_spread
                }
            };
            if !q.finite() {
                return Err(netting_input("nonfinite market quote"));
            }
            out.push(q);
        }
        Ok(out)
    }
    pub fn pullback<const N: usize>(
        &self,
        k: &[f64],
        q: &[f64],
        state_map: impl Fn(&[Dual2<N>], &[Dual2<N>]) -> Result<Vec<Dual2<N>>, AscotXvaError>,
    ) -> Result<ConvertibleQuotePullback, AscotXvaError> {
        if q.len() != self.instruments.len() {
            return Err(netting_input("quote registry dimension mismatch"));
        }
        let mut result = implicit_convertible_quote_pullback(
            k,
            &self.quote_ids,
            q,
            &self.quote_units(),
            |k, q| {
                Ok(self
                    .quotes(k)?
                    .into_iter()
                    .zip(q)
                    .map(|(v, q)| v - *q)
                    .collect())
            },
            state_map,
        )?;
        result.as_of = Some(self.as_of);
        result.currency = Some(self.currency.clone());
        Ok(result)
    }
}

/// A zero-upfront, physically specified equity forward. Strike is calibrated by
/// the constructor; subsequent states use frozen deterministic carry/discount curves.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleAtParQuoteHedge {
    pub id: String,
    pub netting_set_id: String,
    pub equity_id: String,
    pub maturity: f64,
    pub execution: ConvertibleHedgeExecutionCost,
    strike: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleAtParQuoteHedgeAxis {
    pub hedge: ConvertibleAtParQuoteHedge,
    pub quantities: Vec<f64>,
}
fn forward_terms<T: SensitivityImScalar>(
    p: &PreparedHybridCbModel,
    q: [T; 3],
    time: f64,
    end: f64,
    strike: f64,
    retained: f64,
) -> (T, [T; 3]) {
    let tau = (end - time).max(0.0);
    let b = |dt| ccb::hybrid_amc::hw_b_kernel(p.model().rate_mean_reversion, dt);
    let discount = |at: f64| {
        (-q[1] * b(at - time)).exp()
            * (p.market().discount_factor(at) / p.market().discount_factor(time))
    };
    // The local state is the pre-jump stock. A full default leaves a cash
    // obligation with zero equity exposure, including at a zero hedge lot.
    let delta = retained * (-p.market().average_borrow_rate(time, end) * tau).exp();
    let stock = q[0].exp() * delta;
    let end_df = discount(end);
    let mut value = stock - end_df * strike;
    let mut rate = end_df * (strike * b(tau));
    for div in &p.market().dividends {
        let at = (div.date - p.contract().valuation_date) as f64 / 365.0;
        if at > time && at <= end {
            let flow = div.amount * (-p.market().average_borrow_rate(at, end) * (end - at)).exp();
            let df = discount(at);
            value -= df * flow;
            rate += df * (flow * b(at - time));
        }
    }
    (value, [stock, rate, T::from_f64(delta)])
}
pub fn calibrate_convertible_at_par_quote_hedge<const F: usize>(
    cache: &PreparedConvertibleCrossFactorCache<'_, F>,
    id: &str,
    equity_id: &str,
    maturity: f64,
    execution: ConvertibleHedgeExecutionCost,
) -> Result<ConvertibleAtParQuoteHedge, AscotXvaError> {
    let i = cache
        .equity_representative(equity_id)
        .ok_or(netting_input("unknown forward equity"))?;
    let t = &cache.owner.trades[i];
    if id.trim().is_empty()
        || !execution.validate()
        || !maturity.is_finite()
        || maturity <= 0.0
        || !cache.owner.times.contains(&maturity)
        || maturity > *t.prepared.times().last().unwrap()
    {
        return Err(netting_input("invalid at-par hedge maturity/fees"));
    }
    let p = t.prepared;
    let pre = forward_terms(p, [p.market().spot.ln(), 0.0, 0.0], 0.0, maturity, 0.0, 1.).0;
    let strike = pre / p.market().discount_factor(maturity);
    if !strike.is_finite() {
        return Err(netting_input("at-par hedge calibration overflow"));
    }
    Ok(ConvertibleAtParQuoteHedge {
        id: id.into(),
        netting_set_id: cache.owner.config.csa.netting_set_id.into(),
        equity_id: equity_id.into(),
        maturity,
        execution,
        strike,
    })
}
fn add_quote_hedges<T: SensitivityImScalar, const F: usize>(
    cache: &PreparedConvertibleCrossFactorCache<'_, F>,
    tape: &mut [LedgerNode<T>],
    law: &CrossFactorLedgerPath<T>,
    path: usize,
    hedges: &[(&ConvertibleAtParQuoteHedge, f64)],
) -> Result<(), AscotXvaError> {
    for &(h, quantity) in hedges {
        let i = cache
            .equity_representative(&h.equity_id)
            .ok_or(netting_input("unbound at-par hedge"))?;
        let t = &cache.owner.trades[i];
        let e = cache.owner.equity_indices[i];
        let retained = |sim: usize| {
            if cache.owner.paths[path][sim].issuer_defaulted[cache.owner.issuer_indices[i]] {
                1.0 - t.prepared.model().default_stock_jump_fraction
            } else {
                1.0
            }
        };
        let mut paid = T::zero();
        let mut previous = -1.0;
        for (k, node) in tape.iter_mut().enumerate() {
            let sim = cache.owner.mark_indices[k];
            let time = cache.owner.times[sim];
            if previous < h.maturity && time >= h.maturity {
                let at = cache
                    .owner
                    .times
                    .iter()
                    .position(|x| *x == h.maturity)
                    .unwrap();
                paid += (law.states[at][e][0].exp() * retained(at) - h.strike) * law.discounts[at];
            }
            let (value, [log_delta, rate, delta]) = if time < h.maturity {
                forward_terms(
                    t.prepared,
                    law.states[sim][e],
                    time,
                    h.maturity,
                    h.strike,
                    retained(sim),
                )
            } else {
                (T::zero(), [T::zero(); 3])
            };
            let factors = cache
                .mapping
                .iter()
                .map(|f| match f {
                    ConvertibleImFactorMapping::EquityLogSpot(id) if id == t.equity_id => log_delta,
                    ConvertibleImFactorMapping::EquitySpotDelta(id) if id == t.equity_id => delta,
                    ConvertibleImFactorMapping::DomesticRateState => rate,
                    _ => T::zero(),
                })
                .collect();
            node.add_scaled(
                &LedgerNode {
                    value,
                    paid,
                    factors,
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: false,
                },
                T::from_f64(quantity),
            );
            previous = time;
        }
    }
    if tape
        .iter()
        .any(|n| !n.value.finite() || !n.paid.finite() || n.factors.iter().any(|v| !v.finite()))
    {
        return Err(netting_input("quote hedge tape overflow"));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleNovationLeg {
    pub source_set: String,
    pub source_trade: String,
    pub destination_set: String,
    /// A bound copy of the same claim/state, often with zero original face.
    pub destination_trade: String,
    /// Positive x transfers the source's signed face to the destination. No execution occurs.
    pub face_quantities: Vec<f64>,
    pub execution: ConvertibleHedgeExecutionCost,
}
pub struct ConvertibleQuoteNovationRequest<'a> {
    pub compression: ConvertibleCompressionRequest<'a>,
    pub novations: &'a [ConvertibleNovationLeg],
    pub hedges: &'a [ConvertibleAtParQuoteHedgeAxis],
    /// Scene-major, then legal-set order; states match each cache's factor order.
    pub pullbacks: &'a [ConvertibleQuotePullback],
}
pub struct PreparedConvertibleQuoteNovationGrid<'a, const F: usize> {
    scenes: &'a [ConvertibleCompressionHedgeScenario<'a, F>],
    legs: Vec<ConvertibleCompressionLeg>,
    groups: Vec<ConvertibleCompressionGroup>,
    limits: Vec<ConvertibleStressLimit>,
    weights: Vec<(usize, f64)>,
    novations: Vec<ConvertibleNovationLeg>,
    hedges: Vec<ConvertibleAtParQuoteHedgeAxis>,
    bindings: Vec<(usize, usize)>,
    routes: Vec<((usize, usize), (usize, usize))>,
    hedge_sets: Vec<usize>,
    pullbacks: Vec<ConvertibleQuotePullback>,
    radices: Vec<usize>,
    suffix: Vec<usize>,
    total: usize,
    budget: usize,
}
fn equivalent(
    a: &ConvertibleNettingSetTradeSpec<'_>,
    b: &ConvertibleNettingSetTradeSpec<'_>,
) -> bool {
    a.prepared.contract() == b.prepared.contract()
        && a.prepared.market() == b.prepared.market()
        && a.prepared.model() == b.prepared.model()
        && a.equity_id == b.equity_id
        && a.issuer_id == b.issuer_id
        && a.payoff == b.payoff
}
pub fn prepare_convertible_quote_novation_grid<'a, const F: usize>(
    scenes: &'a [ConvertibleCompressionHedgeScenario<'a, F>],
    r: &ConvertibleQuoteNovationRequest<'_>,
) -> Result<PreparedConvertibleQuoteNovationGrid<'a, F>, AscotXvaError> {
    // Reuse the legal-book, compression-group and limit validation.
    let empty = ConvertibleCompressionHedgeRequest {
        compression: ConvertibleCompressionRequest {
            legs: r.compression.legs,
            groups: r.compression.groups,
            limits: r.compression.limits,
            scenario_weights: r.compression.scenario_weights,
            max_evaluations: r.compression.max_evaluations,
        },
        hedges: &[],
    };
    let _ = prepare_convertible_compression_and_hedge_grid(scenes, &empty)?;
    let sets = scenes[0].sets;
    let ns = sets.len();
    if r.pullbacks.len() != scenes.len() * ns || r.novations.len() > 12 || r.hedges.len() > 12 {
        return Err(netting_input("quote proposal dimensions"));
    }
    for (i, p) in r.pullbacks.iter().enumerate() {
        p.validate()?;
        if p.states.len() != F
            || p.quote_ids != r.pullbacks[0].quote_ids
            || p.quote_units != r.pullbacks[0].quote_units
        {
            return Err(netting_input("quote proposal factor/registry mismatch"));
        }
        let set = &scenes[i / ns].sets[i % ns];
        if p.as_of
            .is_some_and(|date| date != set.owner.trades[0].prepared.contract().valuation_date)
            || p.currency
                .as_ref()
                .is_some_and(|currency| currency != set.owner.config.csa.currency)
        {
            return Err(netting_input(
                "quote map date/currency differs from legal book",
            ));
        }

        for (j, f) in set.factors.iter().enumerate() {
            let base = match f {
                ConvertibleCrossFactor::EquitySpot { equity_id } => {
                    set.owner
                        .trades
                        .iter()
                        .find(|t| t.equity_id == equity_id)
                        .unwrap()
                        .prepared
                        .market()
                        .spot
                }
                _ => 0.0,
            };
            if (p.states[j].value - base).abs() > 1e-10 * (1.0 + base.abs()) {
                return Err(netting_input(
                    "quote map does not anchor frozen initial states",
                ));
            }
        }
    }
    let binding = |s: &str, t: &str| -> Result<(usize, usize), AscotXvaError> {
        let i = sets
            .iter()
            .position(|x| x.owner.config.csa.netting_set_id == s)
            .ok_or(netting_input("unknown proposal set"))?;
        let j = sets[i]
            .owner
            .trades
            .iter()
            .position(|x| x.trade_id == t)
            .ok_or(netting_input("unknown proposal trade"))?;
        Ok((i, j))
    };
    let bindings = r
        .compression
        .legs
        .iter()
        .map(|l| binding(&l.netting_set_id, &l.trade_id))
        .collect::<Result<Vec<_>, _>>()?;
    let mut routes = Vec::new();
    for l in r.novations {
        let (a, b) = (
            binding(&l.source_set, &l.source_trade)?,
            binding(&l.destination_set, &l.destination_trade)?,
        );
        if a.0 == b.0
            || l.face_quantities.is_empty()
            || l.face_quantities.iter().any(|q| !nonnegative(*q))
            || !l.execution.validate()
        {
            return Err(netting_input("invalid coupled novation quantities"));
        }
        for scene in scenes {
            if !equivalent(
                &scene.sets[a.0].owner.trades[a.1],
                &scene.sets[b.0].owner.trades[b.1],
            ) {
                return Err(netting_input(
                    "novation must preserve claim, market, payoff and entity laws",
                ));
            }
        }
        routes.push((a, b));
    }
    let mut hedge_sets = Vec::new();
    for (i, h) in r.hedges.iter().enumerate() {
        let s = sets
            .iter()
            .position(|s| s.owner.config.csa.netting_set_id == h.hedge.netting_set_id)
            .ok_or(netting_input("unknown quote hedge set"))?;
        if h.quantities.is_empty()
            || h.quantities.iter().any(|q| !q.is_finite())
            || r.hedges[..i].iter().any(|p| p.hedge.id == h.hedge.id)
        {
            return Err(netting_input("invalid quote hedge axis"));
        }
        let calibrated = calibrate_convertible_at_par_quote_hedge(
            &sets[s],
            &h.hedge.id,
            &h.hedge.equity_id,
            h.hedge.maturity,
            h.hedge.execution,
        )?;
        if calibrated != h.hedge {
            return Err(netting_input("hedge is not at par in the base market"));
        }
        if scenes
            .iter()
            .any(|scene| !scene.sets[s].owner.times.contains(&h.hedge.maturity))
        {
            return Err(netting_input("missing hedge settlement node"));
        }
        hedge_sets.push(s);
    }
    let radices = r
        .compression
        .legs
        .iter()
        .map(|l| l.max_removed_lots as usize + 1)
        .chain(r.novations.iter().map(|l| l.face_quantities.len()))
        .chain(r.hedges.iter().map(|l| l.quantities.len()))
        .collect::<Vec<_>>();
    let mut suffix = vec![1usize; radices.len() + 1];
    for i in (0..radices.len()).rev() {
        suffix[i] = suffix[i + 1]
            .checked_mul(radices[i])
            .ok_or(netting_input("quote grid cardinality overflow"))?;
    }
    let total = suffix[0];
    Ok(PreparedConvertibleQuoteNovationGrid {
        scenes,
        legs: r.compression.legs.to_vec(),
        groups: r.compression.groups.to_vec(),
        limits: r.compression.limits.to_vec(),
        weights: r
            .compression
            .scenario_weights
            .iter()
            .map(|(id, w)| (scenes.iter().position(|s| s.scenario_id == id).unwrap(), *w))
            .collect(),
        novations: r.novations.to_vec(),
        hedges: r.hedges.to_vec(),
        bindings,
        routes,
        hedge_sets,
        pullbacks: r.pullbacks.to_vec(),
        radices,
        suffix,
        total,
        budget: total.min(r.compression.max_evaluations),
    })
}
/// A finite binary64 enclosure. Undefined or overflowing arithmetic is never a bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConvertibleCertifiedInterval {
    Enclosure { lower: f64, upper: f64 },
    Uncertified,
}
use ConvertibleCertifiedInterval::{Enclosure, Uncertified};
impl ConvertibleCertifiedInterval {
    pub fn new(lower: f64, upper: f64) -> Self {
        if lower.is_finite() && upper.is_finite() && lower <= upper {
            Enclosure { lower, upper }
        } else {
            Uncertified
        }
    }
    fn validated(self) -> Self {
        match self {
            Enclosure { lower, upper } => Self::new(lower, upper),
            Uncertified => Uncertified,
        }
    }
    pub fn point(x: f64) -> Self {
        Self::new(x, x)
    }
    fn rounded(lower: f64, upper: f64) -> Self {
        if !lower.is_finite() || !upper.is_finite() {
            Uncertified
        } else {
            Self::new(lower.next_down(), upper.next_up())
        }
    }
    pub fn plus(self, b: Self) -> Self {
        match (self.validated(), b.validated()) {
            (Enclosure { lower: a, upper: c }, Enclosure { lower: b, upper: d }) => {
                Self::rounded(a + b, c + d)
            }
            _ => Uncertified,
        }
    }
    pub fn minus(self, b: Self) -> Self {
        match (self.validated(), b.validated()) {
            (Enclosure { lower: a, upper: c }, Enclosure { lower: b, upper: d }) => {
                Self::rounded(a - d, c - b)
            }
            _ => Uncertified,
        }
    }
    pub fn times(self, b: Self) -> Self {
        match (self.validated(), b.validated()) {
            (Enclosure { lower: a, upper: c }, Enclosure { lower: b, upper: d }) => {
                let corners = [a * b, a * d, c * b, c * d];
                if corners.iter().any(|x| !x.is_finite()) {
                    return Uncertified;
                }
                Self::rounded(
                    corners.into_iter().fold(f64::INFINITY, f64::min),
                    corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
                )
            }
            _ => Uncertified,
        }
    }
    fn hull(self, b: Self) -> Self {
        match (self.validated(), b.validated()) {
            (Enclosure { lower: a, upper: c }, Enclosure { lower: b, upper: d }) => {
                Self::new(a.min(b), c.max(d))
            }
            _ => Uncertified,
        }
    }
    fn finite(self) -> bool {
        matches!(self.validated(), Enclosure { .. })
    }
    fn contains(self, x: f64) -> bool {
        matches!(self.validated(),Enclosure{lower,upper} if lower<=x&&x<=upper)
    }
}
type Interval = ConvertibleCertifiedInterval;
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteSearchError {
    pub rank: usize,
    pub scene: Option<usize>,
    pub set: Option<usize>,
    pub cause: AscotXvaError,
}
impl std::fmt::Display for ConvertibleQuoteSearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "quote grid rank {} scene {:?} set {:?}: {}",
            self.rank, self.scene, self.set, self.cause
        )
    }
}
impl std::error::Error for ConvertibleQuoteSearchError {}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteNovationSetReport {
    pub scene_id: String,
    pub counterparty_id: String,
    pub trade_ids: Vec<String>,
    pub original_bindings: Vec<ConvertibleNettingTradeBinding>,
    pub remaining_face: Vec<f64>,
    pub primitive: ConvertibleCrossFactorCurvatureSummary,
    pub quotes: [ConvertibleQuoteJet; 10],
    pub desk_quotes: [ConvertibleQuoteJet; 10],
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteNovationWinner {
    pub rank: usize,
    pub indices: Vec<usize>,
    pub objective: f64,
    pub settlement_cash: f64,
    pub execution_fees: f64,
    pub compressed_gross: f64,
    pub novated_gross: f64,
    pub hedge_quantities: Vec<f64>,
    pub limits: Vec<f64>,
    pub sets: Vec<ConvertibleQuoteNovationSetReport>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteNovationReport {
    pub scope: ConvertibleQuoteRiskScope,
    pub legs: Vec<ConvertibleCompressionLeg>,
    pub novations: Vec<ConvertibleNovationLeg>,
    pub hedges: Vec<ConvertibleAtParQuoteHedgeAxis>,
    pub status: HedgeSearchStatus,
    pub total_points: usize,
    pub canonical_points: usize,
    pub priced_leaves: usize,
    pub pruned_points: usize,
    pub local_cells: usize,
    pub bounds: usize,
    pub enclosure_checks: usize,
    /// None if pruning leaves the feasible count unknown.
    pub feasible_points: Option<usize>,
    pub replayed: bool,
    pub pullbacks: Vec<ConvertibleQuotePullback>,
    pub winner: Option<ConvertibleQuoteNovationWinner>,
}
impl ConvertibleQuoteNovationReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.canonical_points == 0
            || self.canonical_points > self.total_points
            || self.priced_leaves.checked_add(self.pruned_points) != Some(self.canonical_points)
            || self.pullbacks.is_empty()
        {
            return Err(netting_input("invalid quote search counts"));
        }
        let mut radices = Vec::new();
        for l in &self.legs {
            if !l.face_per_lot.is_finite()
                || l.face_per_lot <= 0.0
                || !l.cash_price_per_face.is_finite()
                || !l.execution.validate()
            {
                return Err(netting_input("invalid reported compression terms"));
            }
            radices.push(
                usize::try_from(l.max_removed_lots)
                    .ok()
                    .and_then(|x| x.checked_add(1))
                    .ok_or(netting_input("reported lot overflow"))?,
            );
        }
        for l in &self.novations {
            if l.face_quantities.is_empty()
                || l.face_quantities.iter().any(|x| !nonnegative(*x))
                || !l.execution.validate()
            {
                return Err(netting_input("invalid reported novation terms"));
            }
            radices.push(l.face_quantities.len());
        }
        for h in &self.hedges {
            if h.quantities.is_empty()
                || h.quantities.iter().any(|x| !x.is_finite())
                || !h.hedge.execution.validate()
            {
                return Err(netting_input("invalid reported hedge terms"));
            }
            radices.push(h.quantities.len());
        }
        if radices.iter().try_fold(1usize, |n, r| n.checked_mul(*r)) != Some(self.total_points) {
            return Err(netting_input("reported grid cardinality mismatch"));
        }
        let expected_status = if self.canonical_points < self.total_points {
            HedgeSearchStatus::BudgetLimitedBestFound
        } else if self.winner.is_some() {
            HedgeSearchStatus::GlobalGridOptimum
        } else {
            HedgeSearchStatus::InfeasibleGrid
        };
        if self.status != expected_status
            || self
                .feasible_points
                .is_some_and(|n| n > self.priced_leaves || (n > 0) != self.winner.is_some())
            || (self.pruned_points > 0 && (self.winner.is_none() || self.feasible_points.is_some()))
            || self.priced_leaves == 0
        {
            return Err(netting_input("quote search status/feasibility mismatch"));
        }
        for p in &self.pullbacks {
            p.validate()?;
        }
        if let Some(w) = &self.winner {
            if w.rank >= self.canonical_points
                || [
                    w.objective,
                    w.settlement_cash,
                    w.execution_fees,
                    w.compressed_gross,
                    w.novated_gross,
                ]
                .iter()
                .chain(&w.hedge_quantities)
                .chain(&w.limits)
                .any(|x| !x.is_finite())
                || w.sets.len() != self.pullbacks.len()
            {
                return Err(netting_input("invalid quote proposal winner"));
            }
            if w.indices.len() != radices.len()
                || w.indices.iter().zip(&radices).any(|(i, n)| i >= n)
                || w.indices
                    .iter()
                    .zip(&radices)
                    .fold(0, |rank, (i, n)| rank * n + i)
                    != w.rank
                || w.hedge_quantities.len() != self.hedges.len()
                || self.hedges.iter().enumerate().any(|(i, h)| {
                    h.quantities[w.indices[self.legs.len() + self.novations.len() + i]].to_bits()
                        != w.hedge_quantities[i].to_bits()
                })
                || !nonnegative(w.compressed_gross)
                || !nonnegative(w.novated_gross)
            {
                return Err(netting_input("reported winner decision/rank mismatch"));
            }
            for (s, p) in w.sets.iter().zip(&self.pullbacks) {
                s.primitive.validate()?;
                if s.trade_ids.len() != s.remaining_face.len()
                    || s.remaining_face.iter().any(|x| !x.is_finite())
                    || s.counterparty_id.trim().is_empty()
                    || s.original_bindings.len() != s.trade_ids.len()
                    || s.original_bindings.iter().zip(&s.trade_ids).any(|(b, id)| {
                        &b.trade_id != id
                            || !b.signed_face_notional.is_finite()
                            || b.contract.valuation_date != s.primitive.as_of
                            || b.market.valuation_date != s.primitive.as_of
                            || b.contract.spec.spec.currency != s.primitive.currency
                            || b.market.currency != s.primitive.currency
                    })
                {
                    return Err(netting_input("invalid quote winner legal binding"));
                }
                let expected = p.summary_channels(&s.primitive)?;
                for ((q, desk), expected) in s.quotes.iter().zip(&s.desk_quotes).zip(expected) {
                    q.validate(p.quote_ids.len())?;
                    desk.validate(p.quote_ids.len())?;
                    if q != &expected || desk != &expected.desk_units(&p.quote_units)? {
                        return Err(netting_input("quote proposal channel/map inconsistency"));
                    }
                }
            }
        }
        Ok(())
    }
    /// Only search/work counters may differ. Debug uses round-trippable binary64
    /// formatting, including signed zero; all numeric lanes are validated finite.
    pub fn financial_bits_equal(&self, other: &Self) -> bool {
        self.validate().is_ok()
            && other.validate().is_ok()
            && self.scope == other.scope
            && self.status == other.status
            && self.total_points == other.total_points
            && self.canonical_points == other.canonical_points
            && format!(
                "{:?}{:?}{:?}{:?}{:?}",
                self.legs, self.novations, self.hedges, self.pullbacks, self.winner
            ) == format!(
                "{:?}{:?}{:?}{:?}{:?}",
                other.legs, other.novations, other.hedges, other.pullbacks, other.winner
            )
    }

    /// Reconstruct cash and inventory, then reprice the selected decision
    /// on the supplied grid, including margin paths and sensitivities.
    /// This check does not repeat the search for a better decision.
    pub fn validate_against_grid<const F: usize>(
        &self,
        grid: &PreparedConvertibleQuoteNovationGrid<'_, F>,
    ) -> Result<(), AscotXvaError> {
        self.validate_layout(grid)?;
        if let Some(winner) = &self.winner {
            let ns = grid.scenes[0].sets.len();
            for (i, set) in winner.sets.iter().enumerate() {
                let expected =
                    grid.winner_primitive(i / ns, i % ns, &winner.indices, &set.remaining_face)?;
                if set.primitive != expected {
                    return Err(netting_input("quote winner differs from selected decision"));
                }
            }
        }
        Ok(())
    }

    fn validate_layout<const F: usize>(
        &self,
        grid: &PreparedConvertibleQuoteNovationGrid<'_, F>,
    ) -> Result<(), AscotXvaError> {
        self.validate()?;
        if self.total_points != grid.total
            || self.canonical_points != grid.budget
            || self.legs != grid.legs
            || self.novations != grid.novations
            || self.hedges != grid.hedges
            || self.pullbacks != grid.pullbacks
        {
            return Err(netting_input("quote report/grid mismatch"));
        }
        let Some(winner) = &self.winner else {
            return Ok(());
        };
        let finance = grid.finance(&winner.indices);
        let fees = grid.execution_fees(&winner.indices, finance.fees);
        if !finance.feasible
            || !finance.finite
            || winner.settlement_cash.to_bits() != finance.cash.to_bits()
            || winner.compressed_gross.to_bits() != finance.compressed.to_bits()
            || winner.novated_gross.to_bits() != finance.novated.to_bits()
            || winner.execution_fees.to_bits() != fees.to_bits()
        {
            return Err(netting_input(
                "quote winner cash/inventory reconstruction mismatch",
            ));
        }
        let ns = finance.remaining.len();
        let mut cells = Vec::with_capacity(winner.sets.len());
        for (i, set) in winner.sets.iter().enumerate() {
            let scene = &grid.scenes[i / ns];
            let cached = &scene.sets[i % ns];
            let owner = cached.owner;
            let cfg = &owner.config;
            let expected = &finance.remaining[i % ns];
            if set.scene_id != scene.scenario_id
                || set.counterparty_id != cfg.csa.counterparty_id
                || set.primitive.netting_set_id != cfg.csa.netting_set_id
                || set.primitive.factors != cached.factors
                || set.primitive.times != cfg.horizon_times[..cfg.exposure_horizon_count]
                || !set
                    .remaining_face
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits()))
                || set
                    .original_bindings
                    .iter()
                    .zip(&owner.trades)
                    .any(|(b, t)| !b.matches_trade(t))
            {
                return Err(netting_input(
                    "quote winner legal set or inventory mismatch",
                ));
            }
            cells.push(QuoteCell {
                values: set.primitive.values,
                posted: set.primitive.expected_posted_im.clone(),
                gross: expected.iter().map(|x| x.abs()).sum(),
            });
        }
        let mut limits = Vec::new();
        let (objective, feasible) = grid
            .score(
                winner.rank,
                finance.cash,
                fees,
                &mut vec![[0.0; 10]; grid.scenes.len()],
                &mut limits,
                |sc, s| Ok(&cells[sc * ns + s]),
            )
            .map_err(|e| e.cause)?;
        if !feasible
            || objective.to_bits() != winner.objective.to_bits()
            || !winner
                .limits
                .iter()
                .map(|x| x.to_bits())
                .eq(limits.iter().map(|x| x.to_bits()))
        {
            return Err(netting_input("quote winner objective or limits mismatch"));
        }
        Ok(())
    }
}

#[derive(Clone)]
struct QuoteCell {
    values: [f64; 10],
    posted: Vec<f64>,
    gross: f64,
}
#[derive(Clone)]
struct QuoteEnvelope {
    net: Interval,
    absolute_primitives: Interval,
    values: [Interval; 10],
    posted: Vec<Interval>,
    gross: Interval,
}
impl QuoteEnvelope {
    fn cell(c: &Result<QuoteCell, AscotXvaError>, n: usize) -> Self {
        match c {
            Ok(c) => Self {
                net: Interval::point(c.values[8] - c.values[7]),
                absolute_primitives: [0, 1, 2, 3, 4, 6, 7]
                    .into_iter()
                    .fold(Interval::point(0.0), |a, i| {
                        a.plus(Interval::point(c.values[i].abs()))
                    }),
                values: c.values.map(Interval::point),
                posted: c.posted.iter().map(|x| Interval::point(*x)).collect(),
                gross: Interval::point(c.gross),
            },
            Err(_) => Self {
                net: Uncertified,
                absolute_primitives: Uncertified,
                values: [Uncertified; 10],
                posted: vec![Uncertified; n],
                gross: Uncertified,
            },
        }
    }
    fn hull(&self, b: &Self) -> Self {
        Self {
            net: self.net.hull(b.net),
            absolute_primitives: self.absolute_primitives.hull(b.absolute_primitives),
            values: std::array::from_fn(|i| self.values[i].hull(b.values[i])),
            posted: self
                .posted
                .iter()
                .zip(&b.posted)
                .map(|(a, b)| a.hull(*b))
                .collect(),
            gross: self.gross.hull(b.gross),
        }
    }
}
struct QuoteTable {
    dependencies: Vec<usize>,
    radices: Vec<usize>,
    cells: Vec<Result<QuoteCell, AscotXvaError>>,
    levels: Vec<Vec<QuoteEnvelope>>,
}
impl QuoteTable {
    fn index(&self, indices: &[usize]) -> usize {
        self.dependencies
            .iter()
            .zip(&self.radices)
            .fold(0, |n, (&i, &r)| n * r + indices[i])
    }
    fn envelope(&self, indices: &[usize], depth: usize) -> &QuoteEnvelope {
        let mut index = 0;
        let mut n = 0;
        for (&i, &r) in self.dependencies.iter().zip(&self.radices) {
            if i >= depth {
                break;
            }
            index = index * r + indices[i];
            n += 1;
        }
        &self.levels[n][index]
    }
}
struct QuoteFinance {
    remaining: Vec<Vec<f64>>,
    cash: f64,
    fees: f64,
    compressed: f64,
    novated: f64,
    feasible: bool,
    finite: bool,
}
impl<const F: usize> PreparedConvertibleQuoteNovationGrid<'_, F> {
    fn outer_count(&self) -> usize {
        self.legs.len() + self.novations.len()
    }
    fn finance(&self, indices: &[usize]) -> QuoteFinance {
        let original = self.scenes[0]
            .sets
            .iter()
            .map(|s| {
                s.owner
                    .trades
                    .iter()
                    .map(|t| t.signed_face_notional)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut used = empty_orders(&original);
        let mut incoming = BTreeMap::<_, Vec<f64>>::new();
        let (mut cash, mut fees, mut compressed, mut novated) = (0.0, 0.0, 0.0, 0.0);
        let mut unwinds = Vec::new();
        for (i, l) in self.legs.iter().enumerate() {
            let (s, t) = self.bindings[i];
            let face = indices[i] as f64 * l.face_per_lot * original[s][t].signum();
            used[s][t].add(face);
            let settlement = face * l.cash_price_per_face;
            cash += settlement;
            fees += l.execution.at(-face);
            compressed += face.abs();
            unwinds.push(ConvertibleUnwindInstruction {
                netting_set_id: l.netting_set_id.clone(),
                trade_id: l.trade_id.clone(),
                signed_face_removed: face,
                settlement_cash: settlement,
            });
        }
        for (i, l) in self.novations.iter().enumerate() {
            let (a, b) = self.routes[i];
            let face =
                l.face_quantities[indices[self.legs.len() + i]] * original[a.0][a.1].signum();
            used[a.0][a.1].add(face);
            incoming.entry(b).or_default().push(face);
            fees += l.execution.at(face);
            novated += face.abs();
        }
        let (mut remaining, capacity) = retained_positions(&used, &original);
        let feasible = capacity && self.groups.iter().all(|g| preserves_claim(g, &unwinds));
        // A receipt cannot finance an otherwise infeasible order. Apply
        // the receipts only after checking outgoing faces against the source.
        let mut finite = [cash, fees, compressed, novated]
            .iter()
            .chain(used.iter().flatten().map(|o| &o.total))
            .all(|v| v.is_finite());
        for ((s, t), receipts) in incoming {
            finite &= receipts.iter().sum::<f64>().is_finite();
            remaining[s][t] = used[s][t].remaining(original[s][t], &receipts);
        }
        finite &= remaining.iter().flatten().all(|v| v.is_finite());
        QuoteFinance {
            remaining,
            cash,
            fees,
            compressed,
            novated,
            feasible,
            finite,
        }
    }
    fn execution_fees(&self, indices: &[usize], initial: f64) -> f64 {
        self.hedges
            .iter()
            .enumerate()
            .fold(initial, |fees, (i, h)| {
                fees + h
                    .hedge
                    .execution
                    .at(h.quantities[indices[self.outer_count() + i]])
            })
    }

    /// Use the same legal-set order to score leaves and reconstruct reports.
    fn score<'a>(
        &self,
        rank: usize,
        cash: f64,
        fees: f64,
        values: &mut [[f64; 10]],
        limits: &mut Vec<f64>,
        cell: impl Fn(usize, usize) -> Result<&'a QuoteCell, AscotXvaError>,
    ) -> Result<(f64, bool), ConvertibleQuoteSearchError> {
        let g = self;
        values.fill([0.0; 10]);
        for (sc, scene) in g.scenes.iter().enumerate() {
            for (s, _) in scene.sets.iter().enumerate() {
                let c =
                    cell(sc, s).map_err(|e| QuoteSearch::<F>::error(rank, Some(sc), Some(s), e))?;
                for (v, x) in values[sc].iter_mut().zip(c.values) {
                    *v += x;
                }
            }
            super::cross_factor::identities(&mut values[sc]);
        }
        let mut feasible = true;
        limits.clear();
        for l in &g.limits {
            let sc = g
                .scenes
                .iter()
                .position(|s| s.scenario_id == l.scenario_id)
                .unwrap();
            let mut v = 0.0;
            for (s, set) in g.scenes[sc].sets.iter().enumerate().filter(|(_, s)| {
                l.netting_set_id
                    .as_ref()
                    .is_none_or(|id| id == s.owner.config.csa.netting_set_id)
            }) {
                let c =
                    cell(sc, s).map_err(|e| QuoteSearch::<F>::error(rank, Some(sc), Some(s), e))?;
                v += match l.metric {
                    ConvertibleStressLimitMetric::TotalXvaCost => c.values[8],
                    ConvertibleStressLimitMetric::GrossFace => c.gross,
                    ConvertibleStressLimitMetric::PostedIm { time } => {
                        c.posted[set
                            .owner
                            .config
                            .horizon_times
                            .iter()
                            .position(|x| *x == time)
                            .unwrap()]
                    }
                    _ => unreachable!(),
                };
            }
            if !v.is_finite() {
                return Err(QuoteSearch::<F>::error(
                    rank,
                    Some(sc),
                    None,
                    netting_input("quote proposal limit overflow"),
                ));
            }
            feasible &= l.lower.is_none_or(|b| v >= b) && l.upper.is_none_or(|b| v <= b);
            limits.push(v);
        }
        let objective = g
            .weights
            .iter()
            .map(|&(sc, w)| w * (values[sc][8] - values[sc][7]))
            .sum::<f64>()
            - cash
            + 0.0
            + fees;
        if !objective.is_finite() {
            return Err(QuoteSearch::<F>::error(
                rank,
                None,
                None,
                netting_input("quote proposal objective overflow"),
            ));
        }
        Ok((objective, feasible))
    }
    fn hedges_for(&self, s: usize, indices: &[usize]) -> Vec<(&ConvertibleAtParQuoteHedge, f64)> {
        self.hedges
            .iter()
            .enumerate()
            .filter(|(i, _)| self.hedge_sets[*i] == s)
            .map(|(i, h)| (&h.hedge, h.quantities[indices[self.outer_count() + i]]))
            .collect()
    }

    fn winner_primitive(
        &self,
        scene: usize,
        s: usize,
        indices: &[usize],
        remaining: &[f64],
    ) -> Result<ConvertibleCrossFactorCurvatureSummary, AscotXvaError> {
        let set = &self.scenes[scene].sets[s];
        let hedges = self.hedges_for(s, indices);
        let report = set.report_augmented(remaining, &[], &|t, l, p| {
            add_quote_hedges(set, t, l, p, &hedges)
        })?;
        Ok(report.to_summary())
    }

    fn tables(&self, envelopes: bool) -> (Vec<QuoteTable>, usize) {
        let mut tables = Vec::new();
        let mut count = 0;
        for scene in self.scenes {
            for (s, set) in scene.sets.iter().enumerate() {
                let dependencies = (0..self.radices.len())
                    .filter(|&i| {
                        if i < self.legs.len() {
                            self.bindings[i].0 == s
                        } else if i < self.outer_count() {
                            let (a, b) = self.routes[i - self.legs.len()];
                            a.0 == s || b.0 == s
                        } else {
                            self.hedge_sets[i - self.outer_count()] == s
                        }
                    })
                    .collect::<Vec<_>>();
                let radices = dependencies
                    .iter()
                    .map(|&i| self.radices[i].min((self.budget - 1) / self.suffix[i + 1] + 1))
                    .collect::<Vec<_>>();
                let n = radices.iter().product();
                let mut cells = Vec::new();
                let mut memo =
                    BTreeMap::<(Vec<u64>, Vec<usize>), Result<QuoteCell, AscotXvaError>>::new();
                let mut indices = vec![0; self.radices.len()];
                for rank in 0..n {
                    let mut rank = rank;
                    for (&axis, &r) in dependencies.iter().zip(&radices).rev() {
                        indices[axis] = rank % r;
                        rank /= r;
                    }
                    let finance = self.finance(&indices);
                    let hedges = self.hedges_for(s, &indices);
                    let key = (
                        finance.remaining[s].iter().map(|x| x.to_bits()).collect(),
                        dependencies
                            .iter()
                            .filter(|&&i| i >= self.outer_count())
                            .map(|&i| indices[i])
                            .collect(),
                    );
                    let cell = memo
                        .entry(key)
                        .or_insert_with(|| {
                            count += 1;
                            let run = set.run_scalar_augmented(
                                &finance.remaining[s],
                                &[],
                                &|t, l, p| add_quote_hedges(set, t, l, p, &hedges),
                            )?;
                            let mut values = [0.0; 10];
                            for row in &run.paths {
                                for k in 0..10 {
                                    values[k] += row[k] / run.paths.len() as f64;
                                }
                            }
                            super::cross_factor::identities(&mut values);
                            if values.iter().any(|x| !x.is_finite()) {
                                return Err(netting_input("local quote score overflow"));
                            }
                            Ok(QuoteCell {
                                values,
                                posted: run.profiles[0].clone(),
                                gross: finance.remaining[s].iter().map(|q| q.abs()).sum(),
                            })
                        })
                        .clone();
                    cells.push(cell);
                }
                let mut levels = vec![Vec::new(); dependencies.len() + 1];
                if envelopes {
                    levels[dependencies.len()] = cells
                        .iter()
                        .map(|c| QuoteEnvelope::cell(c, set.owner.config.exposure_horizon_count))
                        .collect();
                    for depth in (0..dependencies.len()).rev() {
                        levels[depth] = levels[depth + 1]
                            .chunks(radices[depth])
                            .map(|chunk| chunk[1..].iter().fold(chunk[0].clone(), |a, b| a.hull(b)))
                            .collect();
                    }
                }
                tables.push(QuoteTable {
                    dependencies,
                    radices,
                    cells,
                    levels,
                });
            }
        }
        (tables, count)
    }
}
fn interval_identities(v: &mut [Interval; 10]) {
    v[5] = v[2].minus(v[3]).plus(v[4]);
    v[8] = v[0].minus(v[1]).plus(v[5]).plus(v[6]);
    v[9] = v[7].minus(v[8]);
}
struct QuoteSearch<'g, 'a, const F: usize> {
    g: &'g PreparedConvertibleQuoteNovationGrid<'a, F>,
    tables: Vec<QuoteTable>,
    report: ConvertibleQuoteNovationReport,
    best: Option<QuoteBest>,
    feasible: usize,
    verify: bool,
    values: Vec<[f64; 10]>,
    limit_values: Vec<f64>,
}
struct QuoteBest {
    rank: usize,
    indices: Vec<usize>,
    objective: f64,
    compressed: f64,
    novated: f64,
    fees: f64,
    limits: Vec<f64>,
}
/// Lower cost, then more compression, less novation and earlier caller rank.
pub(super) fn quote_order_key(
    objective: f64,
    compressed: f64,
    novated: f64,
    rank: usize,
) -> (f64, f64, f64, usize) {
    (objective, -compressed, novated, rank)
}
impl<const F: usize> QuoteSearch<'_, '_, F> {
    fn error(
        rank: usize,
        scene: Option<usize>,
        set: Option<usize>,
        cause: AscotXvaError,
    ) -> ConvertibleQuoteSearchError {
        ConvertibleQuoteSearchError {
            rank,
            scene,
            set,
            cause,
        }
    }
    /// Every potentially erroring arithmetic node is enclosed, not just the objective.
    fn bound(&self, indices: &[usize], depth: usize, finance: &QuoteFinance) -> Interval {
        if !finance.finite {
            return Uncertified;
        }
        let g = self.g;
        let ns = g.scenes[0].sets.len();
        let mut fees = Interval::point(finance.fees);
        for (i, h) in g.hedges.iter().enumerate() {
            let axis = g.outer_count() + i;
            let x = if axis < depth {
                Interval::point(h.hedge.execution.at(h.quantities[indices[axis]]))
            } else {
                let mut v = Interval::point(h.hedge.execution.at(h.quantities[0]));
                for q in &h.quantities[1..] {
                    v = v.hull(Interval::point(h.hedge.execution.at(*q)));
                }
                v
            };
            fees = fees.plus(x);
        }
        if !fees.finite() {
            return Uncertified;
        }
        let mut values = vec![[Interval::point(0.0); 10]; g.scenes.len()];
        for (sc, scene) in g.scenes.iter().enumerate() {
            for (s, _) in scene.sets.iter().enumerate() {
                let e = self.tables[sc * ns + s].envelope(indices, depth);
                for (v, x) in values[sc].iter_mut().zip(e.values) {
                    *v = v.plus(x);
                }
            }
            interval_identities(&mut values[sc]);
        }
        if values.iter().flatten().any(|x| !x.finite()) {
            return Uncertified;
        }
        for l in &g.limits {
            let sc = g
                .scenes
                .iter()
                .position(|s| s.scenario_id == l.scenario_id)
                .unwrap();
            let mut v = Interval::point(0.0);
            for (s, set) in g.scenes[sc].sets.iter().enumerate().filter(|(_, s)| {
                l.netting_set_id
                    .as_ref()
                    .is_none_or(|id| id == s.owner.config.csa.netting_set_id)
            }) {
                let e = self.tables[sc * ns + s].envelope(indices, depth);
                v = v.plus(match l.metric {
                    ConvertibleStressLimitMetric::TotalXvaCost => e.values[8],
                    ConvertibleStressLimitMetric::GrossFace => e.gross,
                    ConvertibleStressLimitMetric::PostedIm { time } => {
                        e.posted[set
                            .owner
                            .config
                            .horizon_times
                            .iter()
                            .position(|x| *x == time)
                            .unwrap()]
                    }
                    _ => return Uncertified,
                });
            }
            if !v.finite() {
                return Uncertified;
            }
        }
        let mut objective = Interval::point(0.0);
        for &(sc, w) in &g.weights {
            let original = values[sc][8].minus(values[sc][7]);
            let mut net = Interval::point(0.0);
            let mut absolute = Interval::point(0.0);
            for s in 0..ns {
                let e = self.tables[sc * ns + s].envelope(indices, depth);
                net = net.plus(e.net);
                absolute = absolute.plus(e.absolute_primitives);
            }
            // Both expression trees are linear in the seven primitive cash channels.
            // Bound their rounding difference by gamma_m * sum |primitive| plus
            // m minimum subnormals. m=16*(sets+1) exceeds the combined node count;
            // epsilon (not epsilon/2) also covers gradual underflow conservatively.
            // The baseline-order enclosure above still certifies every intermediate.
            let m = 16.0 * (ns as f64 + 1.0);
            let epsilon = m * f64::EPSILON;
            let tighter = if epsilon < 0.5 {
                let gamma = (epsilon / (1.0 - epsilon)).next_up();
                match absolute
                    .times(Interval::point(gamma))
                    .plus(Interval::point((m * f64::from_bits(1)).next_up()))
                {
                    Enclosure { upper, .. } => net.plus(Interval::new(-upper, upper)),
                    _ => Uncertified,
                }
            } else {
                Uncertified
            };
            let score = match (original, tighter) {
                (Enclosure { lower: a, upper: b }, Enclosure { lower: c, upper: d }) => {
                    Interval::new(a.max(c), b.min(d))
                }
                _ => original,
            };
            objective = objective.plus(Interval::point(w).times(score));
        }
        objective
            .minus(Interval::point(finance.cash))
            .plus(Interval::point(0.0))
            .plus(fees)
    }
    fn leaf(
        &mut self,
        rank: usize,
        indices: &[usize],
        finance: &QuoteFinance,
    ) -> Result<Option<f64>, ConvertibleQuoteSearchError> {
        self.report.priced_leaves += 1;
        let g = self.g;
        let ns = g.scenes[0].sets.len();
        let fees = g.execution_fees(indices, finance.fees);
        if !finance.finite || !fees.is_finite() {
            return Err(Self::error(
                rank,
                None,
                None,
                netting_input("quote proposal cash/fee overflow"),
            ));
        }
        if !finance.feasible {
            return Ok(None);
        }
        let limits = &mut self.limit_values;
        let (objective, feasible) = g.score(
            rank,
            finance.cash,
            fees,
            &mut self.values,
            limits,
            |sc, s| {
                let table = &self.tables[sc * ns + s];
                table.cells[table.index(indices)]
                    .as_ref()
                    .map_err(Clone::clone)
            },
        )?;
        if feasible {
            self.feasible += 1;
            let improve = self.best.as_ref().is_none_or(|b| {
                quote_order_key(objective, finance.compressed, finance.novated, rank)
                    < quote_order_key(b.objective, b.compressed, b.novated, b.rank)
            });
            if improve {
                self.best = Some(QuoteBest {
                    rank,
                    indices: indices.to_vec(),
                    objective,
                    compressed: finance.compressed,
                    novated: finance.novated,
                    fees,
                    limits: limits.clone(),
                });
            }
        }
        Ok(Some(objective))
    }
    fn visit(
        &mut self,
        rank: usize,
        depth: usize,
        indices: &mut [usize],
        finance: &QuoteFinance,
        bnb: bool,
    ) -> Result<(), ConvertibleQuoteSearchError> {
        if rank >= self.g.budget {
            return Ok(());
        }
        if depth == indices.len() {
            self.leaf(rank, indices, finance)?;
            return Ok(());
        }
        if bnb {
            self.report.bounds += 1;
            let bound = self.bound(indices, depth, finance);
            if !bound.finite() {
                self.report.replayed = true;
            }
            if self.verify {
                let end = (rank + self.g.suffix[depth]).min(self.g.budget);
                let mut copy = indices.to_vec();
                for r in rank..end {
                    decode_quote_rank(r, &self.g.radices, &mut copy);
                    let before = self.report.priced_leaves;
                    let objective = self.leaf(r, &copy, finance)?;
                    self.report.priced_leaves = before; // verification is outside timed search
                    if let Some(v) = objective
                        && bound.finite()
                    {
                        assert!(bound.contains(v), "rank {r}: {v} outside {bound:?}");
                        self.report.enclosure_checks += 1;
                    }
                }
            }
            if let (Enclosure { lower, .. }, Some(best)) = (bound, &self.best)
                && lower > best.objective
            {
                self.report.pruned_points += self.g.suffix[depth].min(self.g.budget - rank);
                return Ok(());
            }
        }
        for i in 0..self.g.radices[depth] {
            indices[depth] = i;
            self.visit(
                rank + i * self.g.suffix[depth + 1],
                depth + 1,
                indices,
                finance,
                bnb,
            )?;
        }
        Ok(())
    }
}
pub(super) fn decode_quote_rank(mut rank: usize, radices: &[usize], indices: &mut [usize]) {
    for (i, &r) in radices.iter().enumerate().rev() {
        indices[i] = rank % r;
        rank /= r;
    }
}
pub fn solve_convertible_quote_novation_exhaustive<const F: usize>(
    grid: &PreparedConvertibleQuoteNovationGrid<'_, F>,
) -> Result<ConvertibleQuoteNovationReport, ConvertibleQuoteSearchError> {
    solve_quote_grid(grid, false, false)
}
pub fn solve_convertible_quote_novation_bnb<const F: usize>(
    grid: &PreparedConvertibleQuoteNovationGrid<'_, F>,
) -> Result<ConvertibleQuoteNovationReport, ConvertibleQuoteSearchError> {
    solve_quote_grid(grid, true, false)
}
/// Expensive, untimed discrete enclosure oracle using the same leaf evaluator.
pub fn verify_convertible_quote_novation_enclosures<const F: usize>(
    grid: &PreparedConvertibleQuoteNovationGrid<'_, F>,
) -> Result<ConvertibleQuoteNovationReport, ConvertibleQuoteSearchError> {
    solve_quote_grid(grid, true, true)
}
fn solve_quote_grid<const F: usize>(
    g: &PreparedConvertibleQuoteNovationGrid<'_, F>,
    bnb: bool,
    verify: bool,
) -> Result<ConvertibleQuoteNovationReport, ConvertibleQuoteSearchError> {
    let (tables, local_cells) = g.tables(bnb);
    let report = ConvertibleQuoteNovationReport {
        scope: ConvertibleQuoteRiskScope::FrozenSurrogateInitialStateQuotePullback,
        legs: g.legs.clone(),
        novations: g.novations.clone(),
        hedges: g.hedges.clone(),
        status: HedgeSearchStatus::InfeasibleGrid,
        total_points: g.total,
        canonical_points: g.budget,
        priced_leaves: 0,
        pruned_points: 0,
        local_cells,
        bounds: 0,
        enclosure_checks: 0,
        feasible_points: None,
        replayed: false,
        pullbacks: g.pullbacks.clone(),
        winner: None,
    };
    let mut search = QuoteSearch {
        g,
        tables,
        report,
        best: None,
        feasible: 0,
        verify,
        values: vec![[0.0; 10]; g.scenes.len()],
        limit_values: Vec::with_capacity(g.limits.len()),
    };
    let outer = g.outer_count();
    let width = g.suffix[outer];
    let mut indices = vec![0; g.radices.len()];
    for start in (0..g.budget).step_by(width) {
        decode_quote_rank(start, &g.radices, &mut indices);
        let finance = g.finance(&indices);
        search.visit(start, outer, &mut indices, &finance, bnb)?;
    }
    if let Some(best) = search.best {
        let finance = g.finance(&best.indices);
        let mut sets = Vec::new();
        for (sc, scene) in g.scenes.iter().enumerate() {
            for (s, set) in scene.sets.iter().enumerate() {
                let error = |e| QuoteSearch::<F>::error(best.rank, Some(sc), Some(s), e);
                let primitive = g
                    .winner_primitive(sc, s, &best.indices, &finance.remaining[s])
                    .map_err(error)?;
                let map = &g.pullbacks[sc * scene.sets.len() + s];
                let quotes = map.summary_channels(&primitive).map_err(error)?;
                let desk = quotes
                    .iter()
                    .map(|q| q.desk_units(&map.quote_units))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(error)?;
                sets.push(ConvertibleQuoteNovationSetReport {
                    scene_id: scene.scenario_id.into(),
                    counterparty_id: set.owner.config.csa.counterparty_id.into(),
                    trade_ids: set.owner.trades.iter().map(|t| t.trade_id.into()).collect(),
                    original_bindings: set
                        .owner
                        .trades
                        .iter()
                        .map(|t| t.binding(t.signed_face_notional))
                        .collect(),
                    remaining_face: finance.remaining[s].clone(),
                    primitive,
                    quotes,
                    desk_quotes: desk.try_into().unwrap(),
                });
            }
        }
        search.report.winner = Some(ConvertibleQuoteNovationWinner {
            rank: best.rank,
            hedge_quantities: g
                .hedges
                .iter()
                .enumerate()
                .map(|(i, h)| h.quantities[best.indices[outer + i]])
                .collect(),
            indices: best.indices,
            objective: best.objective,
            settlement_cash: finance.cash,
            execution_fees: best.fees,
            compressed_gross: finance.compressed,
            novated_gross: finance.novated,
            limits: best.limits,
            sets,
        });
    }
    search.report.status = if g.budget < g.total {
        HedgeSearchStatus::BudgetLimitedBestFound
    } else if search.report.winner.is_some() {
        HedgeSearchStatus::GlobalGridOptimum
    } else {
        HedgeSearchStatus::InfeasibleGrid
    };
    search.report.feasible_points = if search.report.pruned_points == 0 && !verify {
        Some(search.feasible)
    } else {
        None
    };
    search
        .report
        .validate_layout(g)
        .map_err(|e| QuoteSearch::<F>::error(0, None, None, e))?;
    Ok(search.report)
}
