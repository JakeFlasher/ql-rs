use super::{ErrKind, Result, Term, finite, w};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
/// Positive amount receives realized variance. A variance point is 0.0001
/// of decimal variance; a volatility point is 0.01 of decimal volatility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VarianceTradeQuote<T: Real = f64> {
    Decimal {
        strike: T,
        signed_notional: T,
    },
    VariancePoints {
        strike_points: T,
        signed_notional_per_point: T,
    },
    /// Fixed *inception* vega cash per vol point. Not a time-varying vega hedge.
    VolatilityVega {
        strike_vol_points: T,
        signed_vega: T,
    },
}

impl<T: Real> VarianceTradeQuote<T> {
    pub(super) fn validate(self) -> Result<()> {
        let (strike, notional) = match self {
            VarianceTradeQuote::Decimal {
                strike,
                signed_notional,
            } => (strike, signed_notional),
            VarianceTradeQuote::VariancePoints {
                strike_points,
                signed_notional_per_point,
            } => (strike_points, signed_notional_per_point),
            VarianceTradeQuote::VolatilityVega {
                strike_vol_points,
                signed_vega,
            } if strike_vol_points.val() > 0. => (strike_vol_points, signed_vega),
            _ => return Err(ErrKind::Terms),
        };
        if !strike.all_lanes_finite()
            || strike.val() < 0.
            || !notional.all_lanes_finite()
            || notional.val() == 0.
        {
            return Err(ErrKind::Terms);
        }
        Ok(())
    }
    pub(super) fn unit_scale(self) -> Wide {
        match self {
            VarianceTradeQuote::Decimal {
                signed_notional: n, ..
            } => w(n.val().abs()),
            VarianceTradeQuote::VariancePoints {
                signed_notional_per_point: n,
                ..
            } => w(n.val().abs()) * 1e4,
            VarianceTradeQuote::VolatilityVega {
                strike_vol_points: p,
                signed_vega: n,
            } => w(n.val().abs()) * 5000. / p.val(),
        }
    }
    pub(super) fn amount(self, fixed: &[Term<T>], k: Wide, d: T) -> Result<T> {
        self.payoff_amount(fixed, k, d, true)
    }
    pub(super) fn payoff_amount(
        self,
        fixed: &[Term<T>],
        k: Wide,
        d: T,
        subtract_original_strike: bool,
    ) -> Result<T> {
        let one = T::one();
        match self {
            VarianceTradeQuote::VolatilityVega {
                strike_vol_points: p,
                signed_vega: n,
            } => {
                // Expand 1/p at the original strike. Its individual derivatives
                // need not fit f64. The fixed and floating values share the
                // same denominator, while no reciprocal is needed for the
                // fixed leg's −vega/2 strike slope or its zero curvature.
                let p0 = T::from_f64(p.val());
                let dp = p - p0;
                let iw = w(1.) / w(p.val());
                let split = |c: Wide| {
                    let scale = w(1.).scale_exp2(c.exp2);
                    (scale, T::from_f64(c.scale_exp2(-c.exp2).to_f64()))
                };
                let (c0, g0) = split(iw);
                let (c1, g1) = split(-iw * iw);
                let (c2, g2) = split(iw * iw * iw);
                let active = p.has_nonzero_derivative_lanes();
                let mut terms = Vec::new();
                for &(c, [a, b]) in fixed {
                    let coeff = c * k * 5000.;
                    terms.push((coeff * c0, [a, b, n, d, g0, one, one]));
                    if active {
                        terms.push((coeff * c1, [a, b, n, d, g1, dp, one]));
                        terms.push((coeff * c2, [a, b, n, d, g2, dp, dp]));
                    }
                }
                if subtract_original_strike {
                    terms.push((k * c0 * -0.5, [p0, p0, n, d, g0, one, one]));
                    if active {
                        terms.push((k * -0.5, [dp, n, d, one, one, one, one]));
                    }
                }
                finite(sum_products(&terms))
            }
            quote => {
                let (unit, strike, n) = match quote {
                    VarianceTradeQuote::Decimal {
                        strike,
                        signed_notional,
                    } => (1., strike, signed_notional),
                    VarianceTradeQuote::VariancePoints {
                        strike_points,
                        signed_notional_per_point,
                    } => (1e4, strike_points, signed_notional_per_point),
                    _ => unreachable!(),
                };
                let mut terms: Vec<_> = fixed
                    .iter()
                    .map(|(c, [a, b])| (*c * k * unit, [*a, *b, n, d]))
                    .collect();
                if subtract_original_strike {
                    terms.push((-k, [strike, n, d, one]));
                }
                finite(sum_products(&terms))
            }
        }
    }
}
