use super::{tree::Transition, *};

#[derive(Default, Copy, Clone)]
pub(super) struct Mark {
    pub coupon: f64,
    pub detach: f64,
    pub put: Option<f64>,
    pub start: Option<(Option<f64>, bool)>,
    pub end: Option<(f64, bool)>,
}
impl Mark {
    pub fn empty(self) -> bool {
        self.coupon == 0.
            && self.detach == 0.
            && self.put.is_none()
            && self.start.is_none()
            && self.end.is_none()
    }
}
pub(super) struct Layer {
    pub date: Option<Date>,
    pub time: f64,
    pub exercise: bool,
    pub width: usize,
    pub base: f64,
    pub reserve: f64,
    pub rf: f64,
    pub spread: f64,
    pub variance: f64,
}
impl Layer {
    pub fn stock(&self, j: usize, h: f64) -> Result<f64, E> {
        checked(self.base * ((j as f64 - self.width as f64) * h).exp() + self.reserve)
    }
}
pub(super) struct Grid {
    pub layers: Vec<Layer>,
    pub edges: Vec<Transition>,
    pub h: f64,
}
impl Grid {
    pub fn new(
        tr: &DatedConvertible,
        dates: ConvertibleDates,
        m: &ConvertibleMarket<'_>,
        resolution: usize,
    ) -> Result<Self, E> {
        const LIMIT: usize = 4096;
        if !(1..=LIMIT).contains(&resolution) {
            return Err(E::Terms("requested step count outside 1..=4096"));
        }
        let a = dates.valuation;
        let end = tr.maturity;
        let eq = m.equity;
        let mut ds = BTreeSet::from([a, end, dates.settlement]);
        let mut add = |d: Date| {
            if a <= d && d <= end {
                ds.insert(d);
            }
        };
        for c in [&eq.risk_free, &eq.carry, m.spread_discount] {
            for &d in c.knot_dates() {
                add(d);
            }
        }
        for &d in eq.variance.knot_dates() {
            add(d);
        }
        for f in tr.bond.cashflows() {
            add(f.payment_date);
            if let Some(d) = f.coupon.and_then(|c| c.ex_coupon_date) {
                add(d);
            }
        }
        for c in &tr.calls {
            add(c.notice);
            add(c.redemption);
        }
        for p in &tr.puts {
            add(p.date);
        }
        match &tr.exercise {
            ConvertibleExercise::European(d) => add(*d),
            ConvertibleExercise::Bermudan(d) => d.iter().copied().for_each(&mut add),
            ConvertibleExercise::American { from, to } => {
                add(*from);
                add(*to);
            }
        }
        let mut div = BTreeMap::<Date, f64>::new();
        for &(d, x) in m.cash_dividends {
            if d < a || d > end {
                continue;
            }
            if !x.is_finite() || x < 0. {
                return Err(E::Terms("invalid in-horizon cash dividend"));
            }
            add(d);
            *div.entry(d).or_default() += x;
        }
        let ds: Vec<_> = ds.into_iter().collect();
        // The fixed reserve grows at the same deterministic forward carry as the
        // residual stock, then drops by cash on ex-date (escrow model, not a spot-jump solver).
        let growth = |lo, hi| {
            Ok::<_, E>(
                eq.carry.relative_discount(lo, hi)? / eq.risk_free.relative_discount(lo, hi)?,
            )
        };
        let mut reserve = vec![0.; ds.len()];
        for i in (1..ds.len()).rev() {
            reserve[i - 1] = checked(
                (reserve[i] + div.get(&ds[i]).copied().unwrap_or(0.)) / growth(ds[i - 1], ds[i])?,
            )?;
        }
        let s = m.spot
            - if m.spot_side == EquitySpotSide::Cum {
                div.get(&a).copied().unwrap_or(0.)
            } else {
                0.
            };
        let mut base = s - reserve[0];
        if !base.is_finite() || base <= 0. {
            return Err(E::Terms("nonpositive spot net of the dividend reserve"));
        }
        let var = eq.variance.variance_increment(a, end)?;
        let days = f64::from(end - a);
        let h = 2. * (0.5 * ((var / resolution as f64).exp_m1() * 3.).sqrt()).asinh();
        if !h.is_finite() || var > 0. && h == 0. {
            return Err(E::Numerical);
        }
        let layer = |time: f64,
                     date: Option<Date>,
                     width: usize,
                     base: f64,
                     reserve: f64,
                     risk: (f64, f64, f64)| {
            let exercise = match &tr.exercise {
                ConvertibleExercise::European(d) => date == Some(*d),
                ConvertibleExercise::Bermudan(ds) => {
                    date.is_some_and(|d| ds.binary_search(&d).is_ok())
                }
                ConvertibleExercise::American { from, to } => {
                    time >= f64::from(from.days()) && time <= f64::from(to.days())
                }
            };
            Layer {
                time,
                date,
                exercise,
                width,
                base,
                reserve,
                rf: risk.0,
                spread: risk.1,
                variance: risk.2,
            }
        };
        let mut layers = vec![layer(
            f64::from(a.days()),
            Some(a),
            0,
            base,
            reserve[0],
            (1., 1., 0.),
        )];
        let mut edges = vec![];
        let mut width = 0;
        for (i, w) in ds.windows(2).enumerate() {
            let (lo, hi) = (w[0], w[1]);
            let delta = f64::from(hi - lo);
            let v = eq.variance.variance_increment(lo, hi)?;
            let portion = if var == 0. { 0. } else { v / var };
            let n = (resolution as f64 * (delta / days).max(portion))
                .ceil()
                .max(1.) as usize;
            if edges.len() + n > 8192 {
                return Err(E::Terms("too many mandatory and refinement steps"));
            }
            let rf = eq.risk_free.relative_discount(lo, hi)?;
            let spread = m.spread_discount.relative_discount(lo, hi)?;
            if spread > 1. + 2e-15 {
                return Err(E::Terms("increasing spread discount"));
            }
            let growth = growth(lo, hi)?;
            let dt = 1. / n as f64;
            let r0 = eq.risk_free.relative_discount(a, lo)?;
            let c0 = m.spread_discount.relative_discount(a, lo)?;
            let v0 = eq.variance.variance_increment(a, lo)?;
            let r = rf.powf(dt);
            let c = spread.powf(dt);
            let vv = v * dt;
            if vv == 0. && v > 0. {
                return Err(E::Numerical);
            }
            for k in 1..=n {
                let trans = Transition::new(h, vv, r, c)?;
                width += usize::from(trans.stochastic());
                edges.push(trans);
                let f = k as f64 * dt;
                let finish = k == n;
                let g = if finish { growth } else { growth.powf(f) };
                layers.push(layer(
                    if finish {
                        f64::from(hi.days())
                    } else {
                        f64::from(lo.days()) + delta * f
                    },
                    finish.then_some(hi),
                    width,
                    checked(base * g)?,
                    if finish {
                        reserve[i + 1]
                    } else {
                        checked(reserve[i] * g)?
                    },
                    (
                        checked(r0 * rf.powf(f))?,
                        checked(c0 * spread.powf(f))?,
                        checked(v0 + v * f)?,
                    ),
                ));
            }
            base = checked(base * growth)?;
        }
        Ok(Self { layers, edges, h })
    }
}
