use super::{ForwardStep, MarketModelError, TenorCurve};
use ql_ad::Real;
use ql_vol::OptionletModel;
use std::ops::Range;

/// Single-curve physically settled European swaption per unit notional.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrozenSwaption<T> {
    pub swap_rate: T,
    pub annuity_pv: T,
    /// Total deviation in the chosen quote coordinates, not annual volatility.
    pub std_dev: T,
    pub npv: T,
}

impl<T: Real> TenorCurve<T> {
    /// Freeze dS/dF at the supplied curve for all steps. Supply exactly the
    /// independent-increment roots covering valuation to exercise; exercise
    /// must not be later than the start reset. The projection preserves local
    /// variance, not the full stochastic annuity or future smile.
    pub fn frozen_swaption(
        &self,
        span: Range<usize>,
        steps_to_exercise: &[ForwardStep<T>],
        model: OptionletModel<T>,
        strike: T,
        payer: bool,
        discount_to_first: T,
    ) -> Result<FrozenSwaption<T>, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            use MarketModelError::{Domain, Index, Numerical, Shape, UndefinedRisk};
            if !discount_to_first.all_lanes_finite() || discount_to_first.val() <= 0.0 {
                return Err(Domain);
            }
            let swap_rate = self.swap_rate(span.start, span.end)?;
            let shift = match model {
                OptionletModel::Normal => None,
                OptionletModel::ShiftedLognormal { shift } => Some(shift),
            };
            let mut previous = 0;
            let mut loadings = Vec::new();
            for step in steps_to_exercise {
                if step.accruals() != self.accruals() {
                    return Err(Shape);
                }
                if !(previous..=span.start).contains(&step.first_alive()) {
                    return Err(Index);
                }
                previous = step.first_alive();
                loadings.extend(self.swap_factor_root(
                    span.start,
                    span.end,
                    step.factors(),
                    step.factor_root(),
                    step.dynamics(),
                    shift,
                )?);
            }
            let scale = loadings.iter().fold(0.0_f64, |r, x| r.max(x.val().abs()));
            let std_dev = if scale > 0.0 {
                let scaled = loadings
                    .iter()
                    .fold(0.0_f64, |r, x| r.hypot(x.val() / scale));
                let radius = scale * scaled;
                let unit = |x: T| (x.val() / scale) / scaled;
                if !radius.is_finite() {
                    return Err(Numerical);
                }
                // The Hessian of ||x|| is the perpendicular projector / ||x||.
                // Center the jet instead of differentiating squares of x/||x||:
                // their second derivatives alone can overflow even on a radial move.
                let radial = loadings
                    .iter()
                    .fold(T::zero(), |l, &x| l + (x - x.val()) * unit(x));
                let mut norm = radial + radius;
                if T::needs_second_order() {
                    let root = radius.sqrt();
                    for &x in &loadings {
                        let perpendicular = ((x - x.val()) - radial * unit(x)) / root;
                        norm += (perpendicular * 0.5) * perpendicular;
                    }
                }
                norm
            } else {
                // The norm at the origin and intrinsic value across its strike
                // have no unique joint risk; a primal zero is not a constant jet.
                if loadings.iter().any(Real::has_nonzero_derivative_lanes)
                    || (swap_rate.val() == strike.val()
                        && (swap_rate - strike).has_nonzero_derivative_lanes())
                {
                    return Err(UndefinedRisk);
                }
                T::zero()
            };
            if !std_dev.all_lanes_finite() {
                return Err(Numerical);
            }
            let annuity_pv = self.annuity(span.start, span.end, 0)? * discount_to_first;
            let unit = model
                .unit_price(swap_rate, strike, 1.0, std_dev, payer)
                .map_err(|e| {
                    if matches!(e, ql_vol::OptionletError::Numerical) {
                        Numerical
                    } else {
                        Domain
                    }
                })?;
            let npv = annuity_pv * unit;
            if annuity_pv.val() <= 0.0 || !annuity_pv.all_lanes_finite() || !npv.all_lanes_finite()
            {
                return Err(Numerical);
            }
            Ok(FrozenSwaption {
                swap_rate,
                annuity_pv,
                std_dev,
                npv,
            })
        })
    }
}
