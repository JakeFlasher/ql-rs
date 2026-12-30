//! Conventional OAS is the difference of two maturity zero rates, not the
//! quoted rate applied independently to every coupon. The rollback always
//! uses a continuous spread per model year from settlement to each payment.
use crate::{
    BondCallPut, CallableBondMarket, CallableBondValue, DatedCallableBond, DatedCallableBondError,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{CashflowDiscount, Compounding, DatedCashflowError, YieldTermStructure};
use ql_instruments::DatedBondPrice;
use ql_math::{MathError, try_brent_solve};
use ql_models::HullWhite1F;
use ql_time::{Date, DayCounter, Frequency};
use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub struct CallableOasConvention<'a> {
    /// The curve reference gives a spot zero-rate quote; settlement selects a
    /// forward-starting zero-rate quote. Either uses actual contractual maturity.
    pub quote_start: Date,
    pub quote_clock: &'a DayCounter,
    pub compounding: Compounding,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallableOasRisk<T: Real = f64> {
    pub quoted_oas_duration: T,
    pub quoted_oas_convexity: T,
    pub frozen_model_spread_curve_duration: T,
    pub frozen_model_spread_curve_convexity: T,
}
#[derive(Debug, Error)]
pub enum CallableOasError {
    #[error("invalid OAS dates, clock, compounding, bracket, bump or market price")]
    InvalidInput,
    #[error("inadmissible or nonfinite spread or price")]
    Numerical,
    #[error("no locally identified decreasing spread-price relation")]
    Unidentified,
    #[error("OAS risk is not smooth across the fitted exercise boundary")]
    ExerciseKink,
    #[error(transparent)]
    Bond(#[from] DatedCallableBondError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Solve(#[from] MathError),
}
type E = CallableOasError;
fn finite<T: Real>(x: T) -> Result<T, E> {
    x.all_lanes_finite().then_some(x).ok_or(E::Numerical)
}
struct QuoteScale<T: Real> {
    tm: f64,
    tq: f64,
    base: Option<(f64, T)>,
}
impl<T: Real> QuoteScale<T> {
    fn model(&self, q: T) -> Result<T, E> {
        finite(q)?;
        if let Some((n, base)) = self.base {
            // base is quoted growth per compounding interval; the equivalent
            // terminal growth ratio is (1 + q*tq/(n*base))^n.
            let x = (q / base) * (self.tq / n);
            if x.val() <= -1. {
                return Err(E::Numerical);
            }
            finite(x.ln_1p() * (n / self.tm))
        } else {
            finite(q * (self.tq / self.tm))
        }
    }
    fn quote(&self, s: T) -> Result<T, E> {
        finite(s)?;
        if let Some((n, base)) = self.base {
            let q = finite((s * (self.tm / n)).exp_m1() * base * (n / self.tq))?;
            // A finite quote can round to its unattainable lower bound.
            TapeScope::probe(|| self.model(q).map(|_| ()))?;
            Ok(q)
        } else {
            finite(s * (self.tm / self.tq))
        }
    }
}
impl CallableOasConvention<'_> {
    fn scale<T: Real>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        mat: Date,
    ) -> Result<QuoteScale<T>, E> {
        let start = self.quote_start;
        if start < curve.reference_date() || start >= mat {
            return Err(E::InvalidInput);
        }
        let t = |d| ql_curves::curve_time(m.model_clock, m.as_of, d);
        let tm = t(mat) - t(start);
        let tq = self.quote_clock.year_fraction(start, mat, None, None);
        if ![tm, tq].iter().all(|&x| x.is_finite() && x > 0.) {
            return Err(E::InvalidInput);
        }
        let n = match self.compounding {
            Compounding::Continuous => None,
            Compounding::Simple => Some(1.),
            Compounding::Compounded(f)
                if !matches!(f, Frequency::NoFrequency | Frequency::Once) =>
            {
                Some(f64::from(f.periods_per_year()) * tq)
            }
            _ => return Err(E::InvalidInput),
        };
        let base = if let Some(n) = n {
            let df = CashflowDiscount::new(curve, m.curve_clock, start)?.at(mat)?;
            let b = finite((-df.ln() / n).exp())?;
            if b.val() <= 0. {
                return Err(E::Numerical);
            }
            Some((n, b))
        } else {
            None
        };
        Ok(QuoteScale { tm, tq, base })
    }
    pub fn model_spread<T: Real>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        maturity: Date,
        quote: T,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| self.scale(m, curve, maturity)?.model(quote))
    }
    pub fn quoted_spread<T: Real>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        maturity: Date,
        model_spread: T,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| self.scale(m, curve, maturity)?.quote(model_spread))
    }
    pub fn price<T: Real>(
        &self,
        bond: &DatedCallableBond<T>,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        quote: T,
    ) -> Result<CallableBondValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            let s = self.scale(m, curve, bond.maturity())?.model(quote)?;
            Ok(bond.price(m, curve, s)?)
        })
    }

    /// Solve on the specified continuous model-spread bracket; select a locally
    /// decreasing branch. No global uniqueness is promised for signed cashflows.
    /// On a stable exercise branch, implicit jets include market price, model,
    /// curve and contractual strike sensitivities. A resolvable spread-direction
    /// kink is reported instead of a spurious smooth inverse.
    pub fn implied<T: Real>(
        &self,
        bond: &DatedCallableBond<T>,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        target: DatedBondPrice<T>,
        model_bracket: [f64; 2],
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| self.implied_inner(bond, m, curve, target, model_bracket))
    }

    fn implied_inner<T: Real>(
        &self,
        bond: &DatedCallableBond<T>,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        target: DatedBondPrice<T>,
        model_bracket: [f64; 2],
    ) -> Result<T, E> {
        let [lo, hi] = model_bracket;
        let target_value = match target {
            DatedBondPrice::Dirty(x) => x,
            DatedBondPrice::Clean(x) => {
                x + bond
                    .bond()
                    .accrued_per_100(m.settlement)
                    .map_err(DatedCallableBondError::from)?
            }
        };
        if !(lo.is_finite()
            && hi.is_finite()
            && lo < hi
            && target_value.all_lanes_finite()
            && target_value.val() > 0.)
        {
            return Err(E::InvalidInput);
        }
        let scale = self.scale(m, curve, bond.maturity())?;
        type D = Dual<1>;
        let freeze = |x: T| D::from_value(x.val());
        let right = |r: &BondCallPut<T>| {
            let price = |k| match k {
                DatedBondPrice::Clean(x) => DatedBondPrice::Clean(freeze(x)),
                DatedBondPrice::Dirty(x) => DatedBondPrice::Dirty(freeze(x)),
            };
            BondCallPut {
                notice: r.notice,
                redemption: r.redemption,
                call: r.call.map(price),
                put: r.put.map(price),
                coupon: r.coupon,
                state: r.state,
            }
        };
        let frozen = DatedCallableBond::new(
            bond.bond().clone(),
            bond.rights().iter().map(right).collect(),
        )?;
        let ym = MarketCurve {
            curve,
            map: freeze,
            shift: 0.,
        };
        let mm = CallableBondMarket {
            as_of: m.as_of,
            settlement: m.settlement,
            model: HullWhite1F {
                a: freeze(m.model.a),
                sigma: freeze(m.model.sigma),
            },
            model_clock: m.model_clock,
            curve_clock: m.curve_clock,
            grid: m.grid,
        };
        let eval = |x: f64| -> Result<D, E> {
            // The frozen curve can still call into a live reverse-mode curve.
            TapeScope::probe(|| {
                let v = frozen.price(mm, &ym, D::variable(x, 0))?;
                Ok(v.dirty_per_100)
            })
        };
        let lhs = eval(lo)?.val;
        let rhs = eval(hi)?.val;
        if lhs == rhs && lhs == target_value.val() {
            return Err(E::Unidentified);
        }
        if lhs < target_value.val() || rhs > target_value.val() {
            return Err(E::Solve(MathError::NotBracketed));
        }
        let root = try_brent_solve(
            |x| eval(x).map(|v| v.val - target_value.val()),
            lo,
            hi,
            4. * f64::EPSILON,
            128,
            E::Solve,
        )?;
        let v = eval(root)?;
        let slope = v.d[0];
        if !slope.is_finite() || slope >= -(f64::EPSILON * target_value.val() / (1. + root.abs())) {
            return Err(E::Unidentified);
        }
        // Only a numerical neighbourhood is tested: tangential ties in other
        // market directions are not certified differentiable.
        let h = 512. * f64::EPSILON * (1. + root.abs());
        for x in [root - h, root + h] {
            let nearby = eval(x)?.d[0];
            if (nearby - slope).abs() > 1e-7 * slope.abs() {
                return Err(E::ExerciseKink);
            }
        }
        let mut s = T::from_f64(root);
        // The Newton map with the exact primal slope has zero iterate derivative.
        // Two corrections recover the first and second implicit jets at a root.
        for _ in 0..2 {
            let v = bond.price(m, curve, s)?;
            let residual = v.dirty_per_100 - target_value;
            s = finite(s - residual / slope)?;
        }
        let q = scale.quote(s)?;
        let px = TapeScope::probe(|| -> Result<f64, E> {
            Ok(bond.price(m, curve, scale.model(q)?)?.dirty_per_100.val())
        })?;
        if px <= 0.
            || (px - target_value.val()).abs() > 256. * f64::EPSILON * (1. + target_value.val())
        {
            return Err(E::Numerical);
        }
        Ok(q)
    }

    /// Dirty-price-normalized central differences. The curve bump is a parallel
    /// continuous zero shift per *curve* year holding the continuous model
    /// spread fixed, not a bump of the quoted OAS. Both reoptimize exercise.
    pub fn effective_risk<T: Real>(
        &self,
        bond: &DatedCallableBond<T>,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        quote: T,
        bump: f64,
    ) -> Result<CallableOasRisk<T>, E> {
        TapeScope::rollback_on_err(|| self.effective_risk_inner(bond, m, curve, quote, bump))
    }

    fn effective_risk_inner<T: Real>(
        &self,
        bond: &DatedCallableBond<T>,
        m: CallableBondMarket<'_, T>,
        curve: &dyn YieldTermStructure<T>,
        quote: T,
        bump: f64,
    ) -> Result<CallableOasRisk<T>, E> {
        if !bump.is_finite()
            || bump <= 0.
            || quote.val() + bump == quote.val()
            || quote.val() - bump == quote.val()
        {
            return Err(E::InvalidInput);
        }
        let scale = self.scale(m, curve, bond.maturity())?;
        let s = scale.model(quote)?;
        let base = bond.price(m, curve, s)?.dirty_per_100;
        if base.val() <= 0. {
            return Err(E::InvalidInput);
        }
        let prices = |up: T, down: T| -> Result<_, E> {
            let duration = finite((down - up) / base / bump / 2.)?;
            let convexity = finite(((up - base) + (down - base)) / base / bump / bump)?;
            Ok((duration, convexity))
        };
        let by_quote = |h| -> Result<_, E> {
            Ok(bond.price(m, curve, scale.model(quote + h)?)?.dirty_per_100)
        };
        let by_curve = |h| -> Result<_, E> {
            Ok(bond
                .price(
                    m,
                    &MarketCurve {
                        curve,
                        map: |x| x,
                        shift: h,
                    },
                    s,
                )?
                .dirty_per_100)
        };
        let (quoted_oas_duration, quoted_oas_convexity) =
            prices(by_quote(bump)?, by_quote(-bump)?)?;
        let (frozen_model_spread_curve_duration, frozen_model_spread_curve_convexity) =
            prices(by_curve(bump)?, by_curve(-bump)?)?;
        Ok(CallableOasRisk {
            quoted_oas_duration,
            quoted_oas_convexity,
            frozen_model_spread_curve_duration,
            frozen_model_spread_curve_convexity,
        })
    }
}
struct MarketCurve<'a, T: Real, U: Real> {
    curve: &'a dyn YieldTermStructure<T>,
    map: fn(T) -> U,
    shift: f64,
}
impl<T: Real, U: Real> YieldTermStructure<U> for MarketCurve<'_, T, U> {
    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, t: f64) -> U {
        (self.map)(self.curve.discount_factor(t)) * (-self.shift * t).exp()
    }
    fn zero_rate(&self, t: f64) -> U {
        (self.map)(self.curve.zero_rate(t)) + self.shift
    }
    fn instantaneous_forward(&self, t: f64) -> U {
        (self.map)(self.curve.instantaneous_forward(t)) + self.shift
    }
    fn integration_knots(&self) -> &[f64] {
        self.curve.integration_knots()
    }
}
