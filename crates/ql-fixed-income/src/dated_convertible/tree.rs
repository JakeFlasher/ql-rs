use super::DatedConvertibleError as E;
/// The *values* of eventual cash and share deliveries, not stopping probabilities.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Balance {
    pub cash: f64,
    pub equity: f64,
}
impl Balance {
    pub fn cash(x: f64) -> Self {
        Self {
            cash: x,
            equity: 0.,
        }
    }
    pub fn shares(x: f64) -> Self {
        Self {
            cash: 0.,
            equity: x,
        }
    }
    pub fn total(self) -> f64 {
        self.cash + self.equity
    }
    pub fn better(self, other: Self) -> Self {
        if other.total() > self.total() {
            other
        } else {
            self
        }
    }
    pub fn cap(self, other: Self) -> Self {
        if other.total() < self.total() {
            other
        } else {
            self
        }
    }
    pub fn check(self) -> Result<Self, E> {
        if self.cash.is_finite() && self.equity.is_finite() && self.total().is_finite() {
            Ok(self)
        } else {
            Err(E::Numerical)
        }
    }
}
/// Recombining multipliers (exp(-h),1,exp(h)) about the exact date forward.
/// Weights preserve E[M]=1 and E[M²]=exp(incremental Black variance).
pub(super) struct Transition {
    minus: f64,
    mid: f64,
    plus: f64,
    cash_df: f64,
    stock_df: f64,
}
impl Transition {
    pub fn new(h: f64, v: f64, rf: f64, spread: f64) -> Result<Self, E> {
        let (l, m, u) = if v == 0. {
            (0., 1., 0.)
        } else {
            let a = h.exp_m1();
            let b = -(-h).exp_m1();
            let n = v.exp_m1() / (a + b);
            let (l, u) = (n / b, n / a);
            (l, 1. - (l + u), u)
        };
        let cash = rf * spread;
        if ![l, m, u].iter().all(|p| (0.0..=1.).contains(p))
            || !rf.is_finite()
            || rf <= 0.
            || !cash.is_finite()
            || cash <= 0.
        {
            return Err(E::Numerical);
        }
        Ok(Self {
            minus: l,
            mid: m,
            plus: u,
            cash_df: cash,
            stock_df: rf,
        })
    }
    pub fn stochastic(&self) -> bool {
        self.plus > 0. || self.minus > 0.
    }
    pub fn back(&self, xs: &mut Vec<Balance>) -> Result<(), E> {
        if !self.stochastic() {
            for x in xs {
                *x = Balance {
                    cash: x.cash * self.cash_df,
                    equity: x.equity * self.stock_df,
                }
                .check()?;
            }
            return Ok(());
        }
        let n = xs.len() - 2;
        for j in 0..n {
            let (d, m, u) = (xs[j], xs[j + 1], xs[j + 2]);
            xs[j] = Balance {
                cash: (self.minus * d.cash + self.mid * m.cash + self.plus * u.cash) * self.cash_df,
                equity: (self.minus * d.equity + self.mid * m.equity + self.plus * u.equity)
                    * self.stock_df,
            }
            .check()?;
        }
        xs.truncate(n);
        Ok(())
    }
}
/// Exact conditional split of a terminal cash-or-shares payoff under the escrow model.
/// A *whole* decision-free interval can be collapsed; rolling a terminal digital on
/// the discrete mesh otherwise produces erroneous bump risk even as total PV converges.
#[derive(Copy, Clone)]
pub(super) struct Redemption {
    pub end: usize,
    pub cash: f64,
    pub irrevocable: f64,
    pub shares: f64,
}
impl Redemption {
    pub fn values(self, g: &super::Grid, i: usize, out: &mut [Balance]) -> Result<(), E> {
        use ql_math::norm_cdf;
        let a = &g.layers[i];
        let b = &g.layers[self.end];
        let rf = b.rf / a.rf;
        let risky = rf * (b.spread / a.spread);
        let std = (b.variance - a.variance).max(0.).sqrt();
        for (j, v) in out.iter_mut().enumerate() {
            let free = self.shares * b.base * ((j as f64 - a.width as f64) * g.h).exp();
            let reserve = self.shares * b.reserve;
            let k = self.cash - reserve;
            let mut value = if self.shares == 0. {
                Balance::cash(self.cash * risky)
            } else if std == 0. {
                // Use the event's stock level before multiplying by shares.
                // Splitting the reserve first can turn a cash tie into conversion.
                let conversion = self.shares * b.stock(j + b.width - a.width, g.h)?;
                if conversion > self.cash {
                    Balance::shares(conversion * rf)
                } else {
                    Balance::cash(self.cash * risky)
                }
            } else if k <= 0. {
                Balance::shares((free + reserve) * rf)
            } else {
                let log = if (free - k).abs() < 0.5 * k {
                    ((free - k) / k).ln_1p()
                } else {
                    free.ln() - k.ln()
                };
                let d2 = log / std - 0.5 * std;
                Balance {
                    cash: self.cash * norm_cdf(-d2) * risky,
                    equity: (free * norm_cdf(d2 + std) + reserve * norm_cdf(d2)) * rf,
                }
            };
            value.cash += self.irrevocable * risky;
            *v = value.check()?;
        }
        Ok(())
    }
}
