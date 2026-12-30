//! Multi-asset spread options (`max(±(S_1 - S_2 - K), 0)`) following QuantLib `156c70ecb`,
//! with both scalar and dated term-structure ([`DatedEquityMarket`]) entry points generic over `T: Real`:
//! - [`BjerksundStenslandSpreadEngine`]: Bjerksund & Stensland (2014) closed-form curved-boundary
//!   spread option formula (`bjerksundstenslandspreadengine.cpp`).
//! - [`OperatorSplittingSpreadEngine`]: Chi-Fai Lo / Li, Deng & Zhou first- and second-order
//!   operator-splitting analytical approximation (`operatorsplittingspreadengine.cpp`).
//! - [`PearsonSpreadEngine`]: Conditional Black76 integration with analytical rank-one limits.
//! - [`GaussianCopulaSpreadEngine`]: Nested Gauss–Hermite Gaussian copula quadrature over flat
//!   or marginal implied-volatility smile slices (SVI, SABR, or tabulated Black smile via
//!   Breeden–Litzenberger quantile spline with IFT AD lifting, `gaussiancopulaspreadengine.cpp`).
//!
//! Closed-form approximations preserve parity and the intrinsic floor.
//! Singular projections and estimates above the cash-and-share bound
//! use the shared conditional law. The analytical rank-one reduction
//! differentiates simple crossings from inside the correlation interval.

use ql_ad::{Jet1, Real, ScaledJetCoeff, TapeScope};
use ql_instruments::{DatedEquityMarket, DatedEquityMarketError, OptionType};
use ql_math::quadrature::gauss_legendre;
use ql_math::scaled_math::{frexp, log_ratio, scalbn, scaled_exp, scaled_exp_m1};
use ql_math::{correlated_difference_std_dev, inv_norm_cdf_f64, probabilist_gauss_hermite};
use ql_time::Date;
use ql_vol::black76_price_with_difference;
use thiserror::Error;

const INV_SQRT_2PI_F64: f64 = 0.398_942_280_401_432_7;

/// Errors returned by the multi-asset spread option engine suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SpreadEngineError {
    #[error("invalid spread option input: {0}")]
    InvalidInput(&'static str),
    #[error("smile marginal risk-neutral quantile inversion failed: {0}")]
    SmileQuantile(&'static str),
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
}

/// Scalar two-asset Black–Scholes spread option specification (`max(±(S_1(T) - S_2(T) - K), 0)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadOptionScalarSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot1: T,
    pub spot2: T,
    pub strike: T,
    pub rate: T,
    pub div_yield1: T,
    pub div_yield2: T,
    pub vol1: T,
    pub vol2: T,
    pub correlation: T,
    pub expiry: T,
}

/// Forward-measure spread inputs `(f1, f2, strike, variance1, variance2, correlation, df)`.
/// Supply total log variances and the terminal Gaussian correlation.
/// For right vegas at a fixed leg, use a volatility in [`SpreadOptionScalarSpec`].
/// A zero total variance with active risk can be singular and returns an error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadForwardInputs<T: Real = f64> {
    pub option_type: OptionType,
    pub forward1: T,
    pub forward2: T,
    pub strike: T,
    pub variance1: T,
    pub variance2: T,
    pub correlation: T,
    pub discount: T,
}

impl<T: Real> SpreadOptionScalarSpec<T> {
    pub fn to_forward_inputs(&self) -> Result<SpreadForwardInputs<T>, SpreadEngineError> {
        self.resolve(self.rate)
    }

    fn resolve(&self, rate: T) -> Result<SpreadForwardInputs<T>, SpreadEngineError> {
        let vals = [
            self.spot1,
            self.spot2,
            self.strike,
            self.rate,
            self.div_yield1,
            self.div_yield2,
            self.vol1,
            self.vol2,
            self.correlation,
            self.expiry,
        ];
        if vals.iter().any(|v| !v.all_lanes_finite()) {
            return Err(SpreadEngineError::InvalidInput(
                "all scalar spread option parameters must be finite",
            ));
        }
        if self.spot1.val() <= 0.0
            || self.spot2.val() <= 0.0
            || self.vol1.val() < 0.0
            || self.vol2.val() < 0.0
            || self.correlation.val().abs() > 1.0
            || self.expiry.val() < 0.0
        {
            return Err(SpreadEngineError::InvalidInput(
                "spread option requires positive spots, non-negative vols/expiry, and |correlation| <= 1",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let variance = |vol: T| {
                if (vol.val() * vol.val()).is_normal() {
                    vol * vol * self.expiry
                } else {
                    vol * self.expiry * vol
                }
            };
            let inputs = SpreadForwardInputs {
                option_type: self.option_type,
                forward1: carry_forward(self.spot1, (rate - self.div_yield1) * self.expiry),
                forward2: carry_forward(self.spot2, (rate - self.div_yield2) * self.expiry),
                strike: self.strike,
                variance1: variance(self.vol1),
                variance2: variance(self.vol2),
                correlation: self.correlation,
                discount: (-rate * self.expiry).exp(),
            };
            validate_forward_inputs(&inputs)?;
            Ok(inputs)
        })
    }

    fn price_with(
        &self,
        pearson: PearsonSpreadEngine,
        price: impl FnOnce(&SpreadForwardInputs<T>) -> Result<T, SpreadEngineError>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            // Exchange options depend on prepaid spots. Subtracting either
            // yield from a common rate first can erase the entire spread.
            let exchange = self.strike.val() == 0.;
            let rate = if exchange { T::zero() } else { self.rate };
            let mut inp = self.resolve(rate)?;
            if exchange && self.strike.has_nonzero_derivative_lanes() {
                inp.strike = carry_forward(self.strike, -self.rate * self.expiry);
            }
            if self.expiry.val() > 0.
                && self.vol1.val() > 0.
                && inp.common_shock(self.vol1, self.vol2)
            {
                return inp.price_common_shock(
                    (self.spot1, rate, self.div_yield1),
                    (self.spot2, rate, self.div_yield2),
                    self.expiry,
                    self.vol1 * self.expiry.sqrt(),
                );
            }
            if self.expiry.val() > 0. && inp.is_single_factor() {
                let t = self.expiry.sqrt();
                let s1 = self.vol1 * t;
                let s2 = if self.vol1.same_value_and_risk(&self.vol2) {
                    s1
                } else {
                    self.vol2 * t
                };
                if s1.val() > 0. && s2.val() > 0. && !inp.is_exchange() {
                    // The standard deviations survived squaring underflow.
                    return pearson.integrate_conditional_stdevs(&inp, s1, s2);
                }
                let d = inp.growth_gap(
                    (self.spot1, rate, self.div_yield1),
                    (self.spot2, rate, self.div_yield2),
                    self.expiry,
                );
                return inp.single_factor(s1, s2, d);
            }
            price(&inp)
        })
    }
}

/// Dated two-asset spread option specification over paired [`DatedEquityMarket`] curves
/// sharing the discounting curve, with `as_of`, `expiry`, and delayed `payment` date.
/// From expiry through payment the two spot arguments are the observed expiry fixings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSpreadOptionSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub strike: T,
    /// Correlation of the two terminal Gaussian shocks. Resolve any
    /// time-varying instantaneous covariances before supplying this quote.
    pub correlation: T,
    pub expiry: Date,
    pub payment: Date,
}

enum DatedVariances<T> {
    Curves,
    Flat(T, T),
    Smiles,
}

impl<T: Real> DatedSpreadOptionSpec<T> {
    pub fn new(
        option_type: OptionType,
        strike: T,
        correlation: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite()
                || !correlation.all_lanes_finite()
                || correlation.val().abs() > 1.0
                || expiry > payment
            {
                return Err(SpreadEngineError::InvalidInput(
                    "invalid DatedSpreadOptionSpec strike, correlation, or dates",
                ));
            }
            Ok(Self {
                option_type,
                strike,
                correlation,
                expiry,
                payment,
            })
        })
    }

    fn price_with(
        &self,
        as_of: Date,
        [spot1, spot2]: [T; 2],
        [market1, market2]: [&DatedEquityMarket<T>; 2],
        source: DatedVariances<T>,
        price: impl FnOnce(&SpreadForwardInputs<T>) -> Result<T, SpreadEngineError>,
    ) -> Result<T, SpreadEngineError> {
        if ![spot1, spot2, self.strike, self.correlation]
            .iter()
            .all(|v| v.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || self.correlation.val().abs() > 1.0
            || self.expiry > self.payment
        {
            return Err(SpreadEngineError::InvalidInput(
                "invalid dated spread valuation inputs",
            ));
        }
        if as_of > self.payment {
            return Ok(T::zero());
        }
        TapeScope::rollback_on_err(|| {
            let funding = |to| -> Result<[T; 2], SpreadEngineError> {
                let x = market1.risk_free.log_discount_change(as_of, to)?;
                let y = market2.risk_free.log_discount_change(as_of, to)?;
                if (x.val() - y.val()).abs() > 1e-10 {
                    return Err(SpreadEngineError::InvalidInput(
                        "markets must share the risk-free curve at expiry and payment",
                    ));
                }
                Ok([x, y])
            };
            let payment = funding(self.payment)?;
            let discount = payment[0].exp();
            if !discount.all_lanes_finite() || discount.val() <= 0. {
                return Err(SpreadEngineError::InvalidInput("invalid payment discount"));
            }
            if as_of >= self.expiry {
                let d = gap(spot1, spot2, self.strike);
                return checked_spread(
                    discount * (if self.option_type.is_call() { d } else { -d }).max_val(T::zero()),
                );
            }
            // Offsetting log factors may have no representable ratio if
            // they are exponentiated separately.
            let [r1, r2] = if self.expiry == self.payment {
                payment
            } else {
                funding(self.expiry)?
            };
            let c1 = market1.carry.log_discount_change(as_of, self.expiry)?;
            let c2 = market2.carry.log_discount_change(as_of, self.expiry)?;
            let (variance1, variance2) = match source {
                DatedVariances::Curves => (
                    market1.variance.variance_increment(as_of, self.expiry)?,
                    market2.variance.variance_increment(as_of, self.expiry)?,
                ),
                DatedVariances::Flat(x, y) => (x, y),
                DatedVariances::Smiles => (T::zero(), T::zero()),
            };
            let inp = SpreadForwardInputs {
                option_type: self.option_type,
                forward1: carry_forward(spot1, c1 - r1),
                forward2: carry_forward(spot2, c2 - r2),
                strike: self.strike,
                variance1,
                variance2,
                correlation: self.correlation,
                discount,
            };
            if !matches!(source, DatedVariances::Smiles)
                && variance1.val() > 0.
                && inp.common_shock(variance1, variance2)
            {
                validate_forward_inputs(&inp)?;
                return inp.price_common_shock(
                    (spot1, c1, r1),
                    (spot2, c2, r2),
                    T::one(),
                    variance1.sqrt(),
                );
            }
            if !matches!(source, DatedVariances::Smiles) && inp.is_single_factor() {
                validate_forward_inputs(&inp)?;
                let d = inp.growth_gap((spot1, c1, r1), (spot2, c2, r2), T::one());
                return inp.variance_limit(d);
            }
            price(&inp)
        })
    }
}

fn carry_forward<T: Real>(spot: T, growth: T) -> T {
    if growth.val().abs() < 700. {
        spot * growth.exp()
    } else {
        let scale = scaled_exp(ScaledJetCoeff::from_f64(growth.val()));
        T::sum_products(&[(scale, [spot, (growth - growth.val()).exp()])])
    }
}

fn validate_forward_inputs<T: Real>(inp: &SpreadForwardInputs<T>) -> Result<(), SpreadEngineError> {
    if ![
        inp.forward1,
        inp.forward2,
        inp.strike,
        inp.variance1,
        inp.variance2,
        inp.correlation,
        inp.discount,
    ]
    .iter()
    .all(|v| v.all_lanes_finite())
        || inp.forward1.val() <= 0.0
        || inp.forward2.val() <= 0.0
        || inp.variance1.val() < 0.0
        || inp.variance2.val() < 0.0
        || inp.correlation.val().abs() > 1.0
        || inp.discount.val() <= 0.0
    {
        return Err(SpreadEngineError::InvalidInput(
            "invalid SpreadForwardInputs",
        ));
    }
    Ok(())
}

// Assign a common power-of-two currency unit to extreme levels. This
// preserves moneyness in high-degree corrections and absolute quadrature tests.
pub(super) fn basket_unit(level: f64) -> f64 {
    if level > 0. && level.is_finite() && !(1e-6..=1e8).contains(&level) {
        scalbn(1., (frexp(level).1 - 7).max(-1022))
    } else {
        1.
    }
}

fn checked_spread<T: Real>(pv: T) -> Result<T, SpreadEngineError> {
    if !pv.all_lanes_finite() {
        return Err(SpreadEngineError::InvalidInput("non-finite spread price"));
    }
    Ok(pv.max_val(T::zero()))
}

fn gap<T: Real>(a: T, b: T, k: T) -> T {
    if a.same_value_and_risk(&b) {
        return -k;
    }
    let mut total = ql_math::sample_moments::OrderedSum::default();
    total.add(a);
    total.add(-b);
    total.add(-k);
    total.value()
}

// Each triple is (spot, financing rate, yield). Keep both quantities
// separate from the spot products until after subtracting the short leg.
pub(super) fn weighted_growth_gap<T: Real>(
    (a, x, r): (T, T, T),
    (b, y, q): (T, T, T),
    [wa, wb]: [T; 2],
    t: T,
    strike: T,
) -> T {
    // Resolve small differences before rounding either net carry or forward.
    let w = ScaledJetCoeff::from_f64;
    let growth = |x: T, r: T| scaled_exp((w(x.val()) - w(r.val())) * t.val());
    let variation = |x: T, r: T| {
        let g = (x - r) * t;
        (g - g.val()).exp()
    };
    let a = [a, variation(x, r), wa];
    let b = [b, variation(y, q), wb];
    let h = ((w(x.val()) - w(y.val())) - (w(r.val()) - w(q.val()))) * t.val();
    // Factor out the smaller exponential. Even two very close carry
    // factors can then differ by much less than one ulp of either level.
    let (base, extra) = if h.hi < 0. {
        let base = growth(x, r);
        (base, (-base * scaled_exp_m1(-h), b))
    } else {
        let base = growth(y, q);
        (base, (base * scaled_exp_m1(h), a))
    };
    T::sum_products(&[
        (base, a),
        (-base, b),
        extra,
        (-w(1.), [strike, T::one(), T::one()]),
    ])
}

impl<T: Real> SpreadForwardInputs<T> {
    fn is_exchange(&self) -> bool {
        self.strike.val() == 0. && !self.strike.has_nonzero_derivative_lanes()
    }

    fn is_single_factor(&self) -> bool {
        self.variance1.val() == 0. || self.variance2.val() == 0. || self.is_exchange()
    }

    fn common_shock(&self, x: T, y: T) -> bool {
        self.strike.val() != 0.
            && self.correlation.val() == 1.
            && !self.correlation.has_nonzero_derivative_lanes()
            && x.same_value_and_risk(&y)
    }

    // Both terminal legs are the same mean-one lognormal times their
    // respective forwards. Combine their carries before rounding either leg.
    fn price_common_shock(
        &self,
        x: (T, T, T),
        y: (T, T, T),
        t: T,
        sd: T,
    ) -> Result<T, SpreadEngineError> {
        let f = weighted_growth_gap(x, y, [T::one(); 2], t, T::zero());
        let d = self.growth_gap(x, y, t);
        let negative = f.val() < 0.;
        let sign = if negative { -1. } else { 1. };
        checked_spread(black76_price_with_difference(
            f * sign,
            self.strike * sign,
            d * sign,
            sd,
            T::one(),
            self.discount,
            self.option_type.is_call() != negative,
        ))
    }

    // Each tuple gives the spot and the two rates in its net carry.
    fn growth_gap(&self, (a, x, r): (T, T, T), (b, y, q): (T, T, T), t: T) -> T {
        if a.same_value_and_risk(&b) && x.same_value_and_risk(&y) && r.same_value_and_risk(&q) {
            return -self.strike;
        }
        let d = gap(self.forward1, self.forward2, self.strike);
        if d.val().abs() > 1e-4 * self.forward1.val().max(self.forward2.val()) {
            return d;
        }
        weighted_growth_gap((a, x, r), (b, y, q), [T::one(); 2], t, self.strike)
    }

    fn joint_value(&self, u: T, v: T) -> Result<T, SpreadEngineError> {
        let value = ql_vol::lognormal_spread_price(
            [self.forward1, self.forward2],
            [u, v],
            self.correlation,
            self.strike,
            self.option_type.is_call(),
        )
        .map_err(|e| {
            SpreadEngineError::InvalidInput(match e {
                ql_vol::TwoAssetError::UndefinedRisk => {
                    "undefined spread risk on a singular exercise boundary"
                }
                ql_vol::TwoAssetError::NoConvergence => "joint spread integration did not converge",
                _ => "joint spread valuation failed",
            })
        })?;
        checked_spread(self.discount * value)
    }

    fn flat_limit(&self) -> Result<Option<T>, SpreadEngineError> {
        if self.is_single_factor() {
            return self
                .variance_limit(gap(self.forward1, self.forward2, self.strike))
                .map(Some);
        }
        // A zero active strike needs the exchange digital and density.
        // At rank one, differentiate the moving exercise roots, not a
        // sampled max with identically zero curvature between nodes.
        if self.strike.val() == 0. || self.correlation.val().abs() == 1. {
            return self
                .joint_value(self.variance1.sqrt(), self.variance2.sqrt())
                .map(Some);
        }
        Ok(None)
    }

    fn variance_limit(&self, gap: T) -> Result<T, SpreadEngineError> {
        let (x, y) = (self.variance1, self.variance2);
        // d√w/dw at zero cannot be recovered from a zero sqrt lane.
        if (gap.val() == 0. || x.val() > 0. || y.val() > 0.)
            && [x, y]
                .iter()
                .any(|w| w.val() == 0. && w.has_nonzero_derivative_lanes())
        {
            return Err(SpreadEngineError::InvalidInput(
                "zero total variance risk requires a volatility quote",
            ));
        }
        let u = x.sqrt();
        let v = if x.same_value_and_risk(&y) {
            u
        } else {
            y.sqrt()
        };
        self.single_factor(u, v, gap)
    }

    // One fixed underlying or exchange. Keep the active *standard deviation*
    // so the right derivative at zero survives the variance conversion.
    fn single_factor(&self, u: T, v: T, gap: T) -> Result<T, SpreadEngineError> {
        let call = self.option_type.is_call();
        let (a, b, k) = (self.forward1, self.forward2, self.strike);
        if u.val() == 0. && v.val() == 0. {
            if gap.val() == 0. && [gap, u, v].iter().any(Real::has_nonzero_derivative_lanes) {
                return Err(SpreadEngineError::InvalidInput(
                    "undefined spread risk at a deterministic tie",
                ));
            }
            return checked_spread(
                self.discount * (if call { gap } else { -gap }).max_val(T::zero()),
            );
        }
        if !(a.val() - k.val()).is_finite() || !(b.val() + k.val()).is_finite() {
            return self.joint_value(u, v);
        }
        let (f, strike, sd, side, fixed) = if v.val() == 0. {
            (a, b + k, u, call, v)
        } else if u.val() == 0. {
            (b, a - k, v, !call, u)
        } else {
            if self.correlation.val() == 1.
                && u.val() == v.val()
                && gap.val() == 0.
                && (self.correlation.has_nonzero_derivative_lanes()
                    || gap.has_nonzero_derivative_lanes()
                    || !u.same_value_and_risk(&v))
            {
                return Err(SpreadEngineError::InvalidInput(
                    "undefined spread risk at a deterministic exchange tie",
                ));
            }
            (
                a,
                b,
                correlated_difference_std_dev(u, v, self.correlation),
                call,
                T::zero(),
            )
        };
        let d = if side == call { gap } else { -gap };
        if fixed.has_nonzero_derivative_lanes() && strike.val() > 0. {
            // Hold the exact Black primal. The joint law transports the
            // moving exercise boundary through every active derivative order.
            let p = black76_price_with_difference(
                f.val(),
                strike.val(),
                d.val(),
                sd.val(),
                1.,
                self.discount.val(),
                side,
            );
            let active = self.joint_value(u, v)?;
            return checked_spread(T::from_f64(p) + (active - active.val()));
        }
        checked_spread(black76_price_with_difference(
            f,
            strike,
            d,
            sd,
            T::one(),
            self.discount,
            side,
        ))
    }
}

fn singular_projection<T: Real>(inp: &SpreadForwardInputs<T>) -> bool {
    let rho = inp.correlation.val();
    if (1. - rho) * (1. + rho) > 1e-12 {
        return false;
    }
    let (a, b, k) = (inp.forward1.val(), inp.forward2.val(), inp.strike.val());
    let (u, v) = (inp.variance1.val().sqrt(), inp.variance2.val().sqrt());
    let small = |x, y| correlated_difference_std_dev(x, y, rho) <= 0.01 * u.hypot(v);
    let ratio = -k / b;
    (ratio < 0.35 && small(u, v * (b / (b + k)))) || (ratio > 0.15 && small(v, u * (a / (a - k))))
}

#[inline]
fn blend_negative_strike_smootherstep<T: Real, F>(inp: &SpreadForwardInputs<T>, eval_anchor: F) -> T
where
    F: Fn(T, T, T, OptionType, T, T, T, T) -> T,
{
    let (f1, f2, k, option_type, variance1, variance2, rho, df) = (
        inp.forward1,
        inp.forward2,
        inp.strike,
        inp.option_type,
        inp.variance1,
        inp.variance2,
        inp.correlation,
        inp.discount,
    );
    let neg_k_over_f2 = -k / f2;
    if neg_k_over_f2.val() <= 0.15 {
        return eval_anchor(f1, f2, k, option_type, variance1, variance2, rho, df);
    }
    let eval_swapped = || {
        let side = if option_type.is_call() {
            OptionType::Put
        } else {
            OptionType::Call
        };
        eval_anchor(f2, f1, -k, side, variance2, variance1, rho, df)
    };
    if neg_k_over_f2.val() >= 0.35 {
        return eval_swapped();
    }
    let u = ((neg_k_over_f2 - 0.15) / 0.20)
        .max_val(T::zero())
        .min_val(T::one());
    let u2 = u * u;
    let w = u2 * u * (T::from_f64(10.0) - u * 15.0 + u2 * 6.0);
    let unswapped = eval_anchor(f1, f2, k, option_type, variance1, variance2, rho, df);
    let swapped = eval_swapped();
    unswapped * (T::one() - w) + swapped * w
}

fn price_approximation<T: Real>(
    inp: &SpreadForwardInputs<T>,
    approximate: impl FnOnce(&SpreadForwardInputs<T>) -> T,
) -> Result<T, SpreadEngineError> {
    TapeScope::rollback_on_err(|| {
        validate_forward_inputs(inp)?;
        if let Some(v) = inp.flat_limit()? {
            return Ok(v);
        }
        if inp.variance1.val().max(inp.variance2.val()) < 1e-14 || singular_projection(inp) {
            // Both expansions lose resolution at a vanishing projected deviation.
            return inp.joint_value(inp.variance1.sqrt(), inp.variance2.sqrt());
        }
        let unit = basket_unit(
            inp.forward1
                .val()
                .max(inp.forward2.val())
                .max(inp.strike.val().abs()),
        );
        // Both approximations share the same correction on calls and
        // puts. Enforce the intrinsic floor once on the cheaper side.
        let attempt = TapeScope::rollback_on_err(|| {
            let mut scaled = *inp;
            if unit != 1. {
                scaled.forward1 *= T::from_f64(unit.recip());
                scaled.forward2 *= T::from_f64(unit.recip());
                scaled.strike *= T::from_f64(unit.recip());
            }
            let d = gap(scaled.forward1, scaled.forward2, scaled.strike);
            let call = d.val() <= 0.;
            scaled.option_type = if call {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let time_value = approximate(&scaled);
            let cap = if call {
                scaled.forward1.val() + (-scaled.strike.val()).max(0.)
            } else {
                scaled.forward2.val() + scaled.strike.val().max(0.)
            };
            if !time_value.all_lanes_finite() || time_value.val() > cap * scaled.discount.val() {
                return Err(());
            }
            let time_value = time_value.max_val(T::zero());
            let value = if call == inp.option_type.is_call() {
                time_value
            } else {
                time_value + (if call { -d } else { d }) * scaled.discount
            };
            Ok(value * unit)
        });
        match attempt {
            Ok(p) => checked_spread(p),
            Err(()) => inp.joint_value(inp.variance1.sqrt(), inp.variance2.sqrt()),
        }
    })
}

// =============================================================================
// 1. BjerksundStenslandSpreadEngine (`bjerksundstenslandspreadengine.cpp`)
// =============================================================================

/// Bjerksund & Stensland (2014) closed-form curved-boundary spread option engine
/// (`QuantLib::BjerksundStenslandSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BjerksundStenslandSpreadEngine;

impl BjerksundStenslandSpreadEngine {
    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        price_approximation(inp, Self::calc_core)
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        spec.price_with(PearsonSpreadEngine::default(), |inp| {
            self.price_forwards(inp)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        spec.price_with(
            as_of,
            [spot1, spot2],
            [market1, market2],
            DatedVariances::Curves,
            |inp| self.price_forwards(inp),
        )
    }

    fn calc_core<T: Real>(inp: &SpreadForwardInputs<T>) -> T {
        blend_negative_strike_smootherstep(inp, Self::calc_positive_anchor)
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_positive_anchor<T: Real>(
        f1: T,
        f2: T,
        k: T,
        option_type: OptionType,
        variance1: T,
        variance2: T,
        rho: T,
        df: T,
    ) -> T {
        let cp = if option_type.is_call() { 1.0 } else { -1.0 };
        let a = f2 + k;
        let b = f2 / a;
        let sigma1 = variance1.sqrt();
        let sigma2 = variance2.sqrt();
        let stdev = correlated_difference_std_dev(sigma1, b * sigma2, rho);
        let lfa = log_ratio(f1, a);

        let d1 =
            (lfa + variance1 * 0.5 + b * b * variance2 * 0.5 - b * rho * sigma1 * sigma2) / stdev;
        let d2 = (lfa - variance1 * 0.5 + variance2 * b * (b * 0.5 - 1.0) + rho * sigma1 * sigma2)
            / stdev;
        let d3 = (lfa - variance1 * 0.5 + b * b * variance2 * 0.5) / stdev;

        df * cp * (f1 * (d1 * cp).norm_cdf() - f2 * (d2 * cp).norm_cdf() - k * (d3 * cp).norm_cdf())
    }
}

// =============================================================================
// 2. OperatorSplittingSpreadEngine (`operatorsplittingspreadengine.cpp`)
// =============================================================================

/// Order of the operator-splitting analytical expansion (`OperatorSplittingSpreadEngine::Order`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OperatorSplittingOrder {
    First,
    #[default]
    Second,
}

/// Chi-Fai Lo (2015) / Li, Deng & Zhou (2008) analytical operator-splitting spread option engine
/// (`QuantLib::OperatorSplittingSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperatorSplittingSpreadEngine {
    pub order: OperatorSplittingOrder,
}

impl OperatorSplittingSpreadEngine {
    pub fn new(order: OperatorSplittingOrder) -> Self {
        Self { order }
    }

    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        price_approximation(inp, |inp| self.calc_core(inp))
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        spec.price_with(PearsonSpreadEngine::default(), |inp| {
            self.price_forwards(inp)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        spec.price_with(
            as_of,
            [spot1, spot2],
            [market1, market2],
            DatedVariances::Curves,
            |inp| self.price_forwards(inp),
        )
    }

    fn calc_core<T: Real>(&self, inp: &SpreadForwardInputs<T>) -> T {
        blend_negative_strike_smootherstep(inp, |af1, af2, ak, aopt, av1, av2, arho, adf| {
            self.calc_positive_anchor(af1, af2, ak, aopt, av1, av2, arho, adf)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_positive_anchor<T: Real>(
        &self,
        f1: T,
        f2: T,
        k: T,
        option_type: OptionType,
        variance1: T,
        variance2: T,
        rho: T,
        df: T,
    ) -> T {
        let r2 = f2 + k;
        let vol1 = variance1.sqrt();
        let vol2 = variance2.sqrt();
        let sig2 = vol2 * f2 / r2;
        let carry = rho * vol1;
        let residual = (T::one() - rho) * (T::one() + rho) * variance1;
        let e = carry - sig2;
        let sig_m = (e * e + residual).sqrt();
        let log = if sig_m.val() < 0.01 {
            log_ratio(f1, r2)
        } else {
            f1.ln() - r2.ln()
        };
        let d1 = log / sig_m + sig_m * 0.5;
        let d2 = d1 - sig_m;
        // The correction is the same on both sides. Compute the base
        // option directly to preserve an out-of-the-money put.
        let cp = if option_type.is_call() { 1. } else { -1. };
        let kirk = if sig_m.val() > 1e-4 && cp * d1.val() > -6. {
            df * cp * (f1 * (d1 * cp).norm_cdf() - r2 * (d2 * cp).norm_cdf())
        } else {
            black76_price_with_difference(
                f1,
                r2,
                gap(f1, f2, k),
                sig_m,
                T::one(),
                df,
                option_type.is_call(),
            )
        };
        let share = k / r2;
        if self.order == OperatorSplittingOrder::First {
            let first = Self::correction(log, sig2, share, vol2, carry, residual);
            return kirk + df * k * first * 0.5;
        }

        // QuantLib's splitting operator in u=log(F1/R2), v=log(R2).
        // L=(e*a ∂u + a²/2 ∂v)(∂v−1), a=vol2*(1−K/R2), e=rho*vol1−a.
        // Apply L to the first correction in one mixed derivative. The
        // coefficients of the outer direction are fixed for this application.
        type Mixed<S> = Jet1<Jet1<S>>;
        let constant = |x| Mixed::constant(Jet1::constant(x));
        let du = e * sig2;
        let dv = sig2 * sig2 * 0.5;
        let u = Mixed {
            v: Jet1::constant(log),
            dv: Jet1::constant(du),
        };
        // Both K/R2 and a have second v-derivative opposite their first.
        let shifted = |value: T, slope: T| Mixed {
            v: Jet1 {
                v: value,
                dv: slope,
            },
            dv: Jet1 {
                v: slope * dv,
                dv: -slope * dv,
            },
        };
        let term = Self::correction(
            u,
            shifted(sig2, vol2 * share),
            shifted(share, -share),
            constant(vol2),
            constant(carry),
            constant(residual),
        );
        let second = term.dv.dv - term.dv.v;
        kirk + df * k * (term.v.v * 0.5 + second * 0.125)
    }

    // L applied to Kirk, divided by discount and strike. Keep the two
    // contributions to the effective variance separate at e=0.
    fn correction<T: Real>(u: T, a: T, share: T, vol2: T, carry: T, residual: T) -> T {
        let e = carry - a;
        let variance = e * e + residual;
        let sd = variance.sqrt();
        let d1 = u / sd + sd * 0.5;
        let d2 = d1 - sd;
        let q = e / sd;
        let w = q * q;
        a * vol2
            * d2.norm_pdf()
            * (d2 * w + (a * vol2 * share / sd) * (w * d1 * d2 + residual / variance) * 0.5)
    }
}

// =============================================================================
// 3. PearsonSpreadEngine (`pearsonspreadengine.cpp`)
// =============================================================================

/// Quadrature rule selection for [`PearsonSpreadEngine`].
///
/// The default changed from the truncated Lobatto rule to `Automatic`.
/// To keep the old rule select `AdaptiveGaussLobatto` with `tolerance = 1e-10`,
/// `max_evaluations = 5000` and `n_std = 8.0`. Exhaustive matches must include
/// `Automatic`. All settings are validated before analytical reductions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PearsonQuadrature {
    /// Integrate the conditional law over the relevant exercise regions
    /// using the shared [`ql_vol::TwoAssetIntegration`] controls.
    #[default]
    Automatic,
    /// Adaptive 4/7-point Gauss–Lobatto–Kronrod over $[-n_{\text{std}}, n_{\text{std}}]$
    /// matching QuantLib `PearsonSpreadEngine` (`pearsonspreadengine.cpp`).
    /// Exhausting the caller-specified evaluation budget returns an error.
    AdaptiveGaussLobatto {
        tolerance: f64,
        max_evaluations: usize,
        n_std: f64,
    },
    /// Fixed $N$-point Gauss–Legendre over $[-n_{\text{std}}, n_{\text{std}}]$.
    GaussLegendre { order: usize, n_std: f64 },
    /// Fixed $N$-point probabilist Gauss–Hermite over $(-\infty, \infty)$.
    GaussHermite { order: usize },
}

fn valid_order(n: usize) -> bool {
    n >= 4 && n.checked_mul(n).is_some()
}

impl PearsonQuadrature {
    fn validate(self) -> Result<(), SpreadEngineError> {
        let positive = |x: f64| x.is_finite() && x > 0.;
        let valid = match self {
            Self::Automatic => true,
            Self::AdaptiveGaussLobatto {
                tolerance,
                max_evaluations,
                n_std,
            } => positive(tolerance) && max_evaluations >= 16 && positive(n_std),
            Self::GaussLegendre { order, n_std } => valid_order(order) && positive(n_std),
            Self::GaussHermite { order } => valid_order(order),
        };
        if !valid {
            return Err(SpreadEngineError::InvalidInput(
                "invalid Pearson quadrature settings",
            ));
        }
        Ok(())
    }
}

/// Pearson (1995) conditional Black76 spread approach. Analytical
/// exchange, fixed-leg and rank-one reductions precede numerical integration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PearsonSpreadEngine {
    pub quadrature: PearsonQuadrature,
}

impl PearsonSpreadEngine {
    pub fn new(quadrature: PearsonQuadrature) -> Self {
        Self { quadrature }
    }

    pub fn with_gauss_legendre(order: usize, n_std: f64) -> Self {
        Self {
            quadrature: PearsonQuadrature::GaussLegendre { order, n_std },
        }
    }

    pub fn with_gauss_hermite(order: usize) -> Self {
        Self {
            quadrature: PearsonQuadrature::GaussHermite { order },
        }
    }

    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        self.quadrature.validate()?;
        TapeScope::rollback_on_err(|| self.price_inner(inp))
    }

    fn price_inner<T: Real>(&self, inp: &SpreadForwardInputs<T>) -> Result<T, SpreadEngineError> {
        validate_forward_inputs(inp)?;
        if let Some(v) = inp.flat_limit()? {
            return Ok(v);
        }
        self.integrate_conditional_stdevs(inp, inp.variance1.sqrt(), inp.variance2.sqrt())
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        self.quadrature.validate()?;
        spec.price_with(*self, |inp| self.price_inner(inp))
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        self.quadrature.validate()?;
        spec.price_with(
            as_of,
            [spot1, spot2],
            [market1, market2],
            DatedVariances::Curves,
            |inp| self.price_inner(inp),
        )
    }

    fn integrate_conditional_stdevs<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
        sigma1: T,
        sigma2: T,
    ) -> Result<T, SpreadEngineError> {
        let ([f1, f2], strike, cash_unit) = ql_vol::scaled_spread_inputs(
            [inp.forward1, inp.forward2],
            inp.strike,
            inp.correlation.val().abs() < 1.,
        );
        let v1 = inp.variance1;
        let v2 = inp.variance2;
        let rho = inp.correlation;
        let setup = || {
            let one_minus_rho2 = (T::one() - rho) * (T::one() + rho);
            let sigma1_cond = sigma1 * one_minus_rho2.sqrt();
            let half_rho2_v1 = rho * rho * v1 * 0.5;
            let half_v2 = v2 * 0.5;
            let is_call = inp.option_type.is_call();

            let centered = sigma1.val().max(sigma2.val()) < 1e-4;
            let initial_gap = gap(f1, f2, strike);
            move |z: f64| -> T {
                let x2 = sigma2 * z - half_v2;
                let x1 = rho * sigma1 * z - half_rho2_v1;
                let eff_k = f2 * x2.exp() + strike;
                let f1_cond = f1 * x1.exp();
                let d = if centered {
                    initial_gap + (f1 * x1.exp_m1() - f2 * x2.exp_m1())
                } else {
                    f1_cond - eff_k
                };
                if sigma1_cond.val() == 0. && !sigma1_cond.has_nonzero_derivative_lanes() {
                    return (if is_call { d } else { -d }).max_val(T::zero());
                }
                black76_price_with_difference(
                    f1_cond,
                    eff_k,
                    d,
                    sigma1_cond,
                    T::one(),
                    T::one(),
                    is_call,
                )
            }
        };

        let undiscounted = match self.quadrature {
            PearsonQuadrature::Automatic => return inp.joint_value(sigma1, sigma2),
            PearsonQuadrature::AdaptiveGaussLobatto {
                tolerance,
                max_evaluations,
                n_std,
            } => {
                let cond_payoff = setup();
                let scale = gap(f1.val(), f2.val(), strike.val())
                    .abs()
                    .max(f1.val() * sigma1.val())
                    .max(f2.val() * sigma2.val());
                let unit = basket_unit(scale);
                let f_phi = |z: f64| -> T {
                    let phi_z = INV_SQRT_2PI_F64 * (-0.5 * z * z).exp();
                    cond_payoff(z) * (phi_z * unit.recip())
                };
                ql_math::gauss_lobatto_integrate(f_phi, -n_std, n_std, tolerance, max_evaluations)
                    .map_err(|e| {
                    SpreadEngineError::InvalidInput(match e {
                        ql_math::MathError::MaxIterations => {
                            "Pearson Gauss-Lobatto integration did not converge"
                        }
                        _ => "invalid Pearson Gauss-Lobatto integrand",
                    })
                })? * unit
            }
            PearsonQuadrature::GaussLegendre { order, n_std } => {
                let rule = gauss_legendre(order);
                let cond_payoff = setup();
                let mut acc = T::zero();
                for (&xi, &wi) in rule.nodes().iter().zip(rule.weights().iter()) {
                    let z = n_std * xi;
                    let phi_z = INV_SQRT_2PI_F64 * (-0.5 * z * z).exp();
                    acc += cond_payoff(z) * (n_std * wi * phi_z);
                }
                acc
            }
            PearsonQuadrature::GaussHermite { order } => {
                let rule = probabilist_gauss_hermite(order)
                    .map_err(|_| SpreadEngineError::InvalidInput("GaussHermite rule failed"))?;
                rule.integrate_weighted(setup())
            }
        };

        checked_spread(inp.discount * undiscounted * cash_unit)
    }
}

// =============================================================================
// 4. GaussianCopulaSpreadEngine (`gaussiancopulaspreadengine.cpp`)
// =============================================================================

/// Marginal smile parameterization for [`GaussianCopulaSpreadEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum SpreadMarginalSmile<T: Real = f64> {
    /// Flat Black total variance $w = \sigma^2 T$ (`AtmSmileSection` with constant vol).
    FlatVariance { total_variance: T },
    /// Gatheral SVI total-variance parameterization in log-moneyness $k = \ln(K / F)$:
    /// $w(k) = a + b \left(\rho_{\text{svi}} (k - m) + \sqrt{(k - m)^2 + \sigma_{\text{svi}}^2}\right)$
    /// (matching `QuantLib::SviSmileSection`).
    Svi { a: T, b: T, sigma: T, rho: T, m: T },
    /// Hagan (2002) lognormal SABR implied volatility slice over horizon `expiry`
    /// (`alpha > 0`, `0 <= beta <= 1`, `|rho| < 1`, `nu >= 0`, `expiry > 0`).
    /// Note: [`Self::total_variance_at`] evaluates the normalized unit-forward slice (`F = 1.0`),
    /// whereas [`GaussianCopulaSpreadEngine`] evaluates each leg's SABR slice at its actual forward `F`.
    Sabr {
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
        expiry: T,
    },
    /// Piecewise linear total variance. Upward slope jumps imply probability atoms.
    TabulatedTotalVariance {
        log_moneyness: Vec<f64>,
        total_variance: Vec<T>,
    },
}

impl<T: Real> SpreadMarginalSmile<T> {
    /// Evaluate Black total variance at log-moneyness x = ln(K/F).
    /// SABR uses a unit forward here and the traded forward in the copula engine.
    pub fn total_variance_at(&self, x: T) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            self.validate(T::one())?;
            if !x.all_lanes_finite() {
                return Err(SpreadEngineError::InvalidInput("non-finite log-moneyness"));
            }
            let w = self.variance_and_slope(T::one(), x, |p| p).0;
            if !w.all_lanes_finite() || w.val() < 0. {
                return Err(SpreadEngineError::InvalidInput(
                    "negative or non-finite smile total variance",
                ));
            }
            Ok(w)
        })
    }

    fn validate(&self, forward: T) -> Result<(), SpreadEngineError> {
        use SpreadEngineError::InvalidInput;
        match self {
            Self::FlatVariance { total_variance: w } => {
                if !w.all_lanes_finite() || w.val() < 0. {
                    return Err(InvalidInput("invalid flat total variance"));
                }
            }
            Self::Svi {
                a,
                b,
                sigma,
                rho,
                m,
            } => {
                ql_vol::AdSviSmile::try_new(forward, T::one(), *a, *b, *rho, *m, *sigma)
                    .map_err(|_| InvalidInput("invalid SVI smile parameters"))?;
            }
            Self::Sabr {
                alpha,
                beta,
                rho,
                nu,
                expiry,
            } => validate_sabr_params(forward, *alpha, *beta, *rho, *nu, *expiry)?,
            Self::TabulatedTotalVariance {
                log_moneyness: xs,
                total_variance: ys,
            } => {
                if xs.len() < 2
                    || xs.len() != ys.len()
                    || xs.iter().any(|k| !k.is_finite())
                    || xs.windows(2).any(|w| w[0] >= w[1])
                    || ys.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
                {
                    return Err(InvalidInput("invalid TabulatedTotalVariance knots"));
                }
            }
        }
        Ok(())
    }

    // One expression for f64 bracket probes, the exact scalar slope, and
    // the live implicit residual. The projection never clones the knot grid.
    fn variance_and_slope<S: Real>(&self, forward: S, x: S, project: impl Fn(T) -> S) -> (S, S) {
        match self {
            Self::FlatVariance { total_variance } => (project(*total_variance), S::zero()),
            Self::Svi {
                a,
                b,
                sigma,
                rho,
                m,
            } => {
                let t = ql_vol::raw_svi_terms(
                    x,
                    project(*a),
                    project(*b),
                    project(*rho),
                    project(*m),
                    project(*sigma),
                );
                (t.w, t.wp)
            }
            Self::Sabr {
                alpha,
                beta,
                rho,
                nu,
                expiry,
            } => {
                let c = |p| Jet1::<S>::constant(project(p));
                let vol = hagan_sabr_vol_log_moneyness(
                    Jet1::constant(forward),
                    Jet1::variable(x),
                    c(*alpha),
                    c(*beta),
                    c(*rho),
                    c(*nu),
                    c(*expiry),
                );
                if vol.v.val() < 0. {
                    return (S::from_f64(f64::NAN), S::from_f64(f64::NAN));
                }
                let w = vol * vol * c(*expiry);
                (w.v, w.dv)
            }
            Self::TabulatedTotalVariance {
                log_moneyness: xs,
                total_variance: ys,
            } => {
                let i = xs.partition_point(|&k| k <= x.val()).clamp(1, xs.len() - 1) - 1;
                let (lo, hi) = (project(ys[i]), project(ys[i + 1]));
                let slope = (hi - lo) / (xs[i + 1] - xs[i]);
                // Anchor at the nearer knot so a small quoted endpoint
                // survives a steep variance slope.
                let value = if x.val() - xs[i] <= xs[i + 1] - x.val() {
                    (x - xs[i]).mul_add(slope, lo)
                } else {
                    (x - xs[i + 1]).mul_add(slope, hi)
                };
                (value, slope)
            }
        }
    }

    // Breeden–Litzenberger. The slope of the put in strike is
    // Φ(−d2) + φ(d2) d√w/dx. Compute the upper tail directly.
    fn tail<S: Real>(&self, forward: S, x: S, left: bool, project: impl Fn(T) -> S) -> S {
        let (w, wp) = self.variance_and_slope(forward, x, project);
        if w.val() <= 0. {
            return S::from_f64(f64::NAN);
        }
        let s = w.sqrt();
        let z = x / s + s * 0.5;
        let sign = if left { 1. } else { -1. };
        (wp / s * (0.5 * sign)).mul_add(z.norm_pdf(), (z * sign).norm_cdf())
    }
}

fn validate_sabr_params<T: Real>(
    forward: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    expiry: T,
) -> Result<(), SpreadEngineError> {
    if ![forward, alpha, beta, rho, nu, expiry]
        .iter()
        .all(|v| v.all_lanes_finite())
        || forward.val() <= 0.0
        || alpha.val() <= 0.0
        || beta.val() < 0.0
        || beta.val() > 1.0
        || rho.val().abs() >= 1.0
        || nu.val() < 0.0
        || expiry.val() <= 0.0
    {
        return Err(SpreadEngineError::InvalidInput(
            "invalid Sabr parameters (requires forward > 0, alpha > 0, 0 <= beta <= 1, |rho| < 1, nu >= 0, expiry > 0)",
        ));
    }
    Ok(())
}

fn hagan_sabr_vol_log_moneyness<T: Real>(
    forward: T,
    log_k_over_f: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    expiry: T,
) -> T {
    let one_m_beta = T::one() - beta;
    let fk_pow = forward.pow(one_m_beta) * (one_m_beta * log_k_over_f * 0.5).exp();
    let fk_pow2 = fk_pow * fk_pow;
    let log_fk = -log_k_over_f; // ln(F / K)
    let log2 = log_fk * log_fk;
    let log4 = log2 * log2;
    let omb2 = one_m_beta * one_m_beta;
    let denom_corr = T::one() + omb2 * log2 / 24.0 + omb2 * omb2 * log4 / 1920.0;

    let z = (nu / alpha) * fk_pow * log_fk;
    let z_over_chi = ql_vol::sabr_z_over_chi(z, rho);
    // Hagan (2002) Eq. (2.17a) / QuantLib `sabr.cpp:61-64` O(T) expansion factor:
    let time_corr = T::one()
        + expiry
            * (omb2 * alpha * alpha / (fk_pow2 * 24.0)
                + rho * beta * nu * alpha / (fk_pow * 4.0)
                + (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0);
    (alpha / (fk_pow * denom_corr)) * z_over_chi * time_corr
}

/// Smile-aware Gaussian copula spread option specification.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianCopulaSpreadSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub forward1: T,
    pub forward2: T,
    pub strike: T,
    pub smile1: SpreadMarginalSmile<T>,
    pub smile2: SpreadMarginalSmile<T>,
    pub correlation: T,
    pub discount: T,
}

/// Gaussian copula spread option engine with smile-implied marginals
/// (`QuantLib::GaussianCopulaSpreadEngine` in `gaussiancopulaspreadengine.cpp`).
/// The finite Hermite rule is normalized to both forwards. Its derivatives
/// describe the discrete approximation, including its sampled payoff kinks.
/// Parameterized smiles use the selected interpolation grid even if the
/// supplied parameters give constant variance. Marginal quantiles outside
/// that grid are held at their boundary values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCopulaSpreadEngine {
    pub n_points: usize,
    pub n_smile_strikes: usize,
    pub smile_n_std: f64,
}

impl Default for GaussianCopulaSpreadEngine {
    fn default() -> Self {
        Self {
            n_points: 64,
            n_smile_strikes: 201,
            smile_n_std: 6.0,
        }
    }
}

impl GaussianCopulaSpreadEngine {
    pub fn new(n_points: usize) -> Self {
        Self {
            n_points: n_points.max(4),
            ..Self::default()
        }
    }

    pub fn with_smile_grid(mut self, n_smile_strikes: usize, smile_n_std: f64) -> Self {
        self.n_smile_strikes = n_smile_strikes.max(16);
        self.smile_n_std = smile_n_std.max(2.5);
        self
    }

    fn validate_order(&self) -> Result<(), SpreadEngineError> {
        if !valid_order(self.n_points) {
            return Err(SpreadEngineError::InvalidInput(
                "invalid Gaussian copula quadrature order",
            ));
        }
        Ok(())
    }

    /// Price from explicit marginal smiles (`FlatVariance`, `Svi`, `Sabr`, or `TabulatedTotalVariance`).
    pub fn price<T: Real>(
        &self,
        spec: &GaussianCopulaSpreadSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| self.price_inner(spec))
    }

    /// Price from forward-measure flat-variance inputs.
    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            self.price_inner(&GaussianCopulaSpreadSpec {
                option_type: inp.option_type,
                forward1: inp.forward1,
                forward2: inp.forward2,
                strike: inp.strike,
                smile1: SpreadMarginalSmile::FlatVariance {
                    total_variance: inp.variance1,
                },
                smile2: SpreadMarginalSmile::FlatVariance {
                    total_variance: inp.variance2,
                },
                correlation: inp.correlation,
                discount: inp.discount,
            })
        })
    }

    /// Price from scalar Black–Scholes inputs.
    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        self.validate_order()?;
        spec.price_with(PearsonSpreadEngine::default(), |inp| {
            self.price_forwards(inp)
        })
    }

    /// Price over paired [`DatedEquityMarket`] term structures (with optional marginal smile overrides).
    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        self.validate_order()?;
        spec.price_with(
            as_of,
            [spot1, spot2],
            [market1, market2],
            DatedVariances::Curves,
            |inp| self.price_forwards(inp),
        )
    }

    /// Price over paired [`DatedEquityMarket`] curves with explicit marginal volatility smiles at `expiry`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated_with_smiles<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
        smile1: SpreadMarginalSmile<T>,
        smile2: SpreadMarginalSmile<T>,
    ) -> Result<T, SpreadEngineError> {
        self.validate_order()?;
        let source = match (&smile1, &smile2) {
            (
                SpreadMarginalSmile::FlatVariance { total_variance: x },
                SpreadMarginalSmile::FlatVariance { total_variance: y },
            ) => DatedVariances::Flat(*x, *y),
            _ => DatedVariances::Smiles,
        };
        spec.price_with(as_of, [spot1, spot2], [market1, market2], source, |inp| {
            self.price_inner(&GaussianCopulaSpreadSpec {
                option_type: spec.option_type,
                forward1: inp.forward1,
                forward2: inp.forward2,
                strike: inp.strike,
                smile1,
                smile2,
                correlation: spec.correlation,
                discount: inp.discount,
            })
        })
    }

    fn price_inner<T: Real>(
        &self,
        spec: &GaussianCopulaSpreadSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        if ![
            spec.forward1,
            spec.forward2,
            spec.strike,
            spec.correlation,
            spec.discount,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || spec.forward1.val() <= 0.0
            || spec.forward2.val() <= 0.0
            || spec.correlation.val().abs() > 1.0
            || spec.discount.val() <= 0.0
        {
            return Err(SpreadEngineError::InvalidInput(
                "invalid GaussianCopulaSpreadSpec inputs",
            ));
        }

        self.validate_order()?;
        for (f, smile) in [(spec.forward1, &spec.smile1), (spec.forward2, &spec.smile2)] {
            smile.validate(f)?;
            if !matches!(smile, SpreadMarginalSmile::FlatVariance { .. })
                && (self.n_smile_strikes < 16
                    || !self.smile_n_std.is_finite()
                    || self.smile_n_std <= 0.)
            {
                return Err(SpreadEngineError::InvalidInput(
                    "invalid smile interpolation grid",
                ));
            }
        }
        let mut centered = false;
        // A live shape parameter, such as b=0 in SVI, can still move
        // the digital. Keep the same grid with or without active lanes.
        if let (
            SpreadMarginalSmile::FlatVariance { total_variance: v },
            SpreadMarginalSmile::FlatVariance { total_variance: w },
        ) = (&spec.smile1, &spec.smile2)
        {
            let inp = SpreadForwardInputs {
                option_type: spec.option_type,
                forward1: spec.forward1,
                forward2: spec.forward2,
                strike: spec.strike,
                variance1: *v,
                variance2: *w,
                correlation: spec.correlation,
                discount: spec.discount,
            };
            validate_forward_inputs(&inp)?;
            if let Some(p) = inp.flat_limit()? {
                return Ok(p);
            }
            centered = v.val().max(w.val()) < 1e-8;
        }
        let rule = probabilist_gauss_hermite(self.n_points)
            .map_err(|_| SpreadEngineError::InvalidInput("GaussHermite quadrature failed"))?;
        let qmap1 = MarginalQuantileMap::build(
            spec.forward1,
            &spec.smile1,
            self.n_smile_strikes,
            self.smile_n_std,
        )?;
        let qmap2 = MarginalQuantileMap::build(
            spec.forward2,
            &spec.smile2,
            self.n_smile_strikes,
            self.smile_n_std,
        )?;

        let rho = spec.correlation;
        if rho.val().abs() == 1. && rho.has_nonzero_derivative_lanes() {
            return Err(SpreadEngineError::InvalidInput(
                "undefined copula correlation risk at rank one",
            ));
        }
        let rho_comp = ((T::one() - rho) * (T::one() + rho)).sqrt();
        let is_call = spec.option_type.is_call();

        let s1 = |z| qmap1.ratio(T::from_f64(z), centered);
        let s2 = |x: f64, y: f64| qmap2.ratio(rho * x + rho_comp * y, centered);
        // A truncated inverse smile need not have unit mean on this grid.
        // Match each supplied forward under the same Gaussian weights
        // used by both payoffs, including the conditional second leg.
        let ([a, b], k, unit) = ql_vol::scaled_spread_inputs(
            [spec.forward1, spec.forward2],
            spec.strike,
            rho.val().abs() < 1.,
        );
        let (f1, f2, offset) = if centered {
            (a, b, gap(a, b, k))
        } else {
            let mean1 = rule.integrate_weighted(s1);
            let mean2 = if let MarginalQuantileMap::Flat { half_var, std } = qmap2 {
                let moment =
                    |loading: T| rule.integrate_weighted(|z| (loading * z - half_var * 0.5).exp());
                moment(std * rho) * moment(std * rho_comp)
            } else {
                rule.integrate_weighted(|x| rule.integrate_weighted(|y| s2(x, y)))
            };
            if mean1.val() <= 0. || mean2.val() <= 0. {
                return Err(SpreadEngineError::InvalidInput("zero copula marginal mean"));
            }
            (a / mean1, b / mean2, -k)
        };
        let sum = rule.integrate_weighted(|z1| {
            let a = f1 * s1(z1);
            rule.integrate_weighted(|z2| {
                let diff = a - f2 * s2(z1, z2) + offset;
                if !diff.all_lanes_finite() {
                    return T::from_f64(f64::NAN);
                }
                (if is_call { diff } else { -diff }).max_val(T::zero())
            })
        });
        checked_spread(spec.discount * sum * unit)
    }
}

// Map the Gaussian node to a terminal price relative to the quoted forward.
enum MarginalQuantileMap<T: Real> {
    Flat {
        half_var: T,
        std: T,
    },
    SmileSpline {
        z_knots: Vec<f64>,
        x_knots: Vec<T>,
        m_slopes: Vec<T>,
    },
}

impl<T: Real> MarginalQuantileMap<T> {
    fn build(
        forward: T,
        smile: &SpreadMarginalSmile<T>,
        n_strikes: usize,
        n_std: f64,
    ) -> Result<Self, SpreadEngineError> {
        if let SpreadMarginalSmile::FlatVariance { total_variance: w } = smile {
            if w.val() == 0. && w.has_nonzero_derivative_lanes() {
                return Err(SpreadEngineError::InvalidInput(
                    "zero total variance risk requires a volatility quote",
                ));
            }
            return Ok(Self::Flat {
                half_var: *w * 0.5,
                std: w.sqrt(),
            });
        }
        let mut z_knots = Vec::new();
        let mut x_knots = Vec::new();
        z_knots
            .try_reserve_exact(n_strikes)
            .and_then(|_| x_knots.try_reserve_exact(n_strikes))
            .map_err(|_| SpreadEngineError::InvalidInput("smile grid allocation failed"))?;
        use SpreadEngineError::SmileQuantile;
        let f = forward.val();
        let w = smile.variance_and_slope(f, 0., Real::val).0;
        if !w.is_finite() || w <= 0. {
            return Err(SmileQuantile(
                "smile ATM variance must be strictly positive",
            ));
        }
        let butterfly =
            SmileQuantile("negative Breeden-Litzenberger density (butterfly arbitrage)");
        let unusable = SmileQuantile("unusable smile probability");
        let probe = |x: f64, left: bool| {
            smile.tail(Jet1::<f64>::constant(f), Jet1::variable(x), left, |v| {
                Jet1::constant(v.val())
            })
        };
        let quantile = |x: f64| -> Result<f64, SpreadEngineError> {
            let left = x <= 0.;
            let p = probe(x, left);
            if p.v < 0. || p.v > 1. || (if left { p.dv } else { -p.dv }) < 0. {
                return Err(butterfly);
            }
            if !(p.v > 0. && p.v < 1.) || !p.dv.is_finite() {
                return Err(unusable);
            }
            let z = inv_norm_cdf_f64(p.v);
            Ok(if left { z } else { -z })
        };
        let atm = quantile(0.)?;
        let edge = |target: f64| -> Result<f64, SpreadEngineError> {
            let dir = if target > atm { 1. } else { -1. };
            let mut step = 0.5 * w.sqrt();
            let (mut x, mut z) = (0., atm);
            for _ in 0..200 {
                let next = x + dir * step;
                if next == x {
                    break;
                }
                match quantile(next) {
                    Ok(t) if (t - target) * dir >= 0. => return Ok(next),
                    Ok(t) if (t - z) * dir < -1e-12 => return Err(butterfly),
                    Ok(t) => {
                        x = next;
                        z = t;
                        step *= 2.;
                    }
                    Err(e) if e == unusable => step *= 0.5,
                    Err(e) => return Err(e),
                }
            }
            Err(SmileQuantile("could not bracket smile quantile range"))
        };
        let (lo, hi) = (edge(-n_std)?, edge(n_std)?);
        if lo >= hi {
            return Err(unusable);
        }
        // Include both one-sided digital probabilities at every slope jump.
        let n = n_strikes.clamp(101, 201);
        let mut xs: Vec<_> = (0..n)
            .map(|i| lo + (hi - lo) * (i as f64 / (n - 1) as f64))
            .collect();
        xs[n - 1] = hi;
        if let SpreadMarginalSmile::TabulatedTotalVariance { log_moneyness, .. } = smile {
            for &k in &log_moneyness[1..log_moneyness.len() - 1] {
                if k > lo && k <= hi {
                    xs.extend([k.next_down(), k]);
                }
            }
            xs.sort_by(f64::total_cmp);
            xs.dedup();
        }
        let zs = xs
            .iter()
            .map(|&x| quantile(x))
            .collect::<Result<Vec<_>, _>>()?;
        if zs.windows(2).any(|z| z[1] + 1e-12 < z[0]) {
            return Err(butterfly);
        }
        for i in 0..n_strikes {
            let z = n_std * (2. * (i as f64 / (n_strikes - 1) as f64) - 1.);
            let j = zs.partition_point(|&v| v < z).clamp(1, xs.len() - 1);
            let (a, b) = (xs[j - 1], xs[j]);
            // Positive jumps give a genuine atom at the tabulated strike.
            let knot = if a.next_up() == b {
                T::from_f64(b)
            } else {
                let x = ql_math::try_brent_solve(
                    |x| quantile(x).map(|q| q - z),
                    a,
                    b,
                    0.,
                    96,
                    |_| SmileQuantile("smile quantile inversion failed"),
                )?;
                if T::derivative_order() == 0 {
                    T::from_f64(x)
                } else {
                    let left = x <= 0.;
                    let slope = probe(x, left).dv;
                    ql_ad::try_ift_lift_1d_iterated(x, slope, |root| {
                        let p = smile.tail(forward, root, left, |v| v);
                        p - p.val()
                    })
                    .map_err(|_| SmileQuantile("IFT quantile knot lift failed"))?
                }
            };
            z_knots.push(z);
            x_knots.push(knot);
        }

        let m_slopes = build_monotone_slopes_generic(&z_knots, &x_knots);
        Ok(Self::SmileSpline {
            z_knots,
            x_knots,
            m_slopes,
        })
    }

    #[inline]
    fn ratio(&self, z: T, centered: bool) -> T {
        match self {
            Self::Flat { half_var, std } => {
                let x = -*half_var + *std * z;
                if centered { x.exp_m1() } else { x.exp() }
            }
            Self::SmileSpline {
                z_knots,
                x_knots,
                m_slopes,
            } => {
                let n = z_knots.len();
                let z_clamped = z
                    .max_val(T::from_f64(z_knots[0]))
                    .min_val(T::from_f64(z_knots[n - 1]));
                let zv = z_clamped.val();
                let idx = z_knots.partition_point(|&zk| zk <= zv).clamp(1, n - 1) - 1;
                let h = z_knots[idx + 1] - z_knots[idx];
                let t = (z_clamped - z_knots[idx]) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = t3 * 2.0 - t2 * 3.0 + 1.0;
                let h10 = t3 - t2 * 2.0 + t;
                let h01 = -t3 * 2.0 + t2 * 3.0;
                let h11 = t3 - t2;
                let log_m = h00 * x_knots[idx]
                    + h10 * m_slopes[idx] * h
                    + h01 * x_knots[idx + 1]
                    + h11 * m_slopes[idx + 1] * h;
                log_m.exp()
            }
        }
    }
}

fn build_monotone_slopes_generic<T: Real>(zs: &[f64], xs: &[T]) -> Vec<T> {
    let n = zs.len();
    let mut h = vec![0.0; n - 1];
    let mut sec = vec![T::zero(); n - 1];
    for i in 0..n - 1 {
        h[i] = (zs[i + 1] - zs[i]).max(1e-30);
        sec[i] = (xs[i + 1] - xs[i]) / h[i];
    }

    let mut m = vec![T::zero(); n];
    m[0] = sec[0];
    m[n - 1] = sec[n - 2];
    for i in 1..n - 1 {
        if sec[i - 1].val() * sec[i].val() <= 0.0 {
            m[i] = T::zero();
        } else {
            // Brodlie / Steffen harmonic weighted mean: C^1 monotone AND smooth in `T: Real`!
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (sec[i - 1] * sec[i] * (w1 + w2)) / (sec[i] * w1 + sec[i - 1] * w2);
        }
    }
    m
}
