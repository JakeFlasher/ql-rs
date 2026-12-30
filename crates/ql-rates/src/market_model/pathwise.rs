//! Joint coupon accounting and first-order pathwise sensitivities.
use super::{MarketMcEstimate, MarketModelDriver, MarketModelError, MarketModelPath, TenorPayment};
use ql_ad::{Dual, Real};
use ql_math::{PhiloxRng, sample_moments::OrderedSum};
use ql_mc::MonteCarloMoments;

type Result<T> = std::result::Result<T, MarketModelError>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardCouponKind {
    Forward,
    Caplet,
    Floorlet,
}

/// Cash per unit face is accrual × the stipulated function of the rate
/// fixed at the tenor index. Signed face allows short positions.
#[derive(Clone, Copy, Debug)]
pub struct ForwardCoupon<T: Real = f64> {
    pub fixing: usize,
    pub payment: TenorPayment,
    pub face: T,
    pub accrual: f64,
    pub strike: T,
    pub kind: ForwardCouponKind,
}

impl<T: Real> ForwardCoupon<T> {
    fn valid(&self) -> bool {
        self.accrual.is_finite()
            && self.accrual > 0.
            && self.strike.all_lanes_finite()
            && self.face.all_lanes_finite()
    }
    /// Conditional, deflated value on a fixing date, also usable at T₀=0
    /// without constructing a simulation for a rate which is already fixed.
    pub fn fixing_pv(&self, path: &MarketModelPath<'_, T>) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.valid() {
                return Err(MarketModelError::Domain);
            }
            self.payment.validate(path.rate_times(), self.fixing)?;
            if self.fixing >= path.forwards().len() || path.rate_times()[self.fixing] != path.time()
            {
                return Err(MarketModelError::Index);
            }
            self.value(path)
        })
    }
    fn value(&self, path: &MarketModelPath<'_, T>) -> Result<T> {
        let d = path.forwards()[self.fixing] - self.strike;
        let x = match self.kind {
            ForwardCouponKind::Forward => d,
            side => {
                if d.val() == 0.
                    && d.has_nonzero_derivative_lanes()
                    && (self.face.val() != 0.
                        || T::needs_second_order() && self.face.has_nonzero_derivative_lanes())
                {
                    return Err(MarketModelError::UndefinedRisk);
                }
                (if side == ForwardCouponKind::Caplet {
                    d
                } else {
                    -d
                })
                .max_val(T::zero())
            }
        };
        let base = x.val() * self.face.val();
        if (base.is_normal() && (base * self.accrual).is_normal())
            || (base == 0. && (x.val() == 0. || self.face.val() == 0.))
        {
            let cash = x * self.face * self.accrual;
            if cash.all_lanes_finite() {
                return self.payment.pv(path, self.fixing, cash);
            }
        }
        let face = if self.kind == ForwardCouponKind::Floorlet {
            -self.face
        } else {
            self.face
        };
        self.payment.scaled_coupon_pv(
            path,
            self.fixing,
            face,
            self.strike,
            self.accrual,
            self.accrual,
        )
    }
}
pub struct MarketCouponBook<T: Real> {
    pub(super) coupons: Vec<ForwardCoupon<T>>,
    order: Vec<usize>,
}
impl<T: Real> MarketCouponBook<T> {
    pub fn new(coupons: Vec<ForwardCoupon<T>>) -> Result<Self> {
        if coupons.is_empty() {
            return Err(MarketModelError::Shape);
        }
        if coupons.iter().any(|c| !c.valid()) {
            return Err(MarketModelError::Domain);
        }
        let mut order: Vec<_> = (0..coupons.len()).collect();
        order.sort_by_key(|&j| coupons[j].fixing);
        Ok(Self { coupons, order })
    }
    fn events(
        &self,
        initial: &MarketModelPath<'_, T>,
        driver: MarketModelDriver<'_, T>,
    ) -> Result<Vec<usize>> {
        let tenor = driver.grid().tenor();
        if initial.time() != 0.
            || initial.rate_times() != tenor
            || initial.accruals() != driver.accruals()
        {
            return Err(MarketModelError::Shape);
        }
        let grid = driver.grid().observations();
        self.order
            .iter()
            .map(|&j| {
                let c = self.coupons[j];
                if c.fixing >= tenor.len() - 1 {
                    return Err(MarketModelError::Index);
                }
                c.payment.validate(tenor, c.fixing)?;
                let t = tenor[c.fixing];
                if t == 0. {
                    Ok(0)
                } else {
                    grid.binary_search_by(|u| u.total_cmp(&t))
                        .map(|h| h + 1)
                        .map_err(|_| MarketModelError::Index)
                }
            })
            .collect()
    }
    fn visit(
        &self,
        initial: &MarketModelPath<'_, T>,
        driver: MarketModelDriver<'_, T>,
        events: &[usize],
        out: &mut [T],
        mut advance: impl FnMut(
            &mut MarketModelPath<'_, T>,
            MarketModelDriver<'_, T>,
            usize,
        ) -> Result<()>,
    ) -> Result<()> {
        let mut path = initial.clone();
        let mut h = 0;
        for (&idx, &node) in self.order.iter().zip(events) {
            while h < node {
                advance(&mut path, driver, h)?;
                h += 1;
            }
            let c = self.coupons[idx];
            out[idx] = c.value(&path)?;
        }
        Ok(())
    }
    /// Deflated path contributions in original coupon order. Supply one row of
    /// independent standard normals per interval through the final required fixing.
    pub fn path_values(
        &self,
        initial: &MarketModelPath<'_, T>,
        driver: MarketModelDriver<'_, T>,
        normals: &[Vec<f64>],
    ) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let events = self.events(initial, driver)?;
            if normals.len() != *events.last().unwrap() {
                return Err(MarketModelError::Shape);
            }
            let mut out = vec![T::zero(); self.coupons.len()];
            self.visit(initial, driver, &events, &mut out, |p, d, h| {
                d.advance(p, h, &normals[h])
            })?;
            Ok(out)
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CouponRisk<const N: usize> {
    pub price: MarketMcEstimate,
    /// Estimates of the seeded parameter derivatives, not derivatives of the price SE.
    pub directions: [MarketMcEstimate; N],
}
pub struct CouponBookRisk<const N: usize> {
    pub coupons: Vec<CouponRisk<N>>,
    /// Uses common-path totals; standard errors include cross-coupon covariance.
    pub total: CouponRisk<N>,
}
#[derive(Clone)]
struct RiskSamples<const N: usize> {
    price: MonteCarloMoments,
    risk: [MonteCarloMoments; N],
}
impl<const N: usize> RiskSamples<N> {
    fn push(&mut self, v: Dual<N>) -> Result<()> {
        self.price
            .push(v.val)
            .map_err(|_| MarketModelError::Numerical)?;
        for (s, x) in self.risk.iter_mut().zip(v.d) {
            s.push(x).map_err(|_| MarketModelError::Numerical)?;
        }
        Ok(())
    }
    fn finish(self) -> Result<CouponRisk<N>> {
        let price = MarketMcEstimate::from_moments(&self.price)?;
        let mut directions = [price; N];
        for (s, d) in self.risk.iter().zip(&mut directions) {
            *d = MarketMcEstimate::from_moments(s)?;
        }
        Ok(CouponRisk { price, directions })
    }
}
impl<const N: usize> MarketCouponBook<Dual<N>> {
    /// First-order pathwise risk of continuous coupon payoffs under the
    /// time-discrete driver. Seeds may act on forwards, roots, shifts, D(0,T₀)
    /// or terms. No differentiation of digital or stopping decisions is implied.
    pub fn price_with_risk(
        &self,
        initial: &MarketModelPath<'_, Dual<N>>,
        driver: MarketModelDriver<'_, Dual<N>>,
        paths: usize,
        seed: u64,
    ) -> Result<CouponBookRisk<N>> {
        if paths < 2 {
            return Err(MarketModelError::Domain);
        }
        let events = self.events(initial, driver)?;
        let offsets = driver.philox_offsets(*events.last().unwrap())?;
        let rng = PhiloxRng::new(seed);
        let fresh = RiskSamples {
            price: MonteCarloMoments::default(),
            risk: [MonteCarloMoments::default(); N],
        };
        let mut stats = vec![fresh.clone(); self.coupons.len()];
        let mut total = fresh;
        let mut values = vec![Dual::zero(); self.coupons.len()];
        let mut z = Vec::new();
        for p in 0..paths {
            self.visit(initial, driver, &events, &mut values, |state, d, h| {
                d.advance_philox(state, h, &rng, p as u64, offsets[h], &mut z)
            })?;
            // A flat net price can have a nonzero delta, and a nonzero
            // price can hide cancellation in only one derivative direction.
            let mut price = OrderedSum::default();
            let mut directions = [OrderedSum::default(); N];
            for (&v, st) in values.iter().zip(&mut stats) {
                st.push(v)?;
                price.add(v.val);
                for (sum, d) in directions.iter_mut().zip(v.d) {
                    sum.add(d);
                }
            }
            total.push(Dual {
                val: price.value(),
                d: directions.map(|x| x.value()),
            })?;
        }
        Ok(CouponBookRisk {
            coupons: stats
                .into_iter()
                .map(RiskSamples::finish)
                .collect::<Result<_>>()?,
            total: total.finish()?,
        })
    }
}
