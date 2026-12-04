//! Cash-settled foreign equity options under deterministic funding, proportional
//! dividend yields and joint lognormal increments. For direct FX (domestic per
//! foreign), foreign equity grows at Dq/Df × exp(−integrated stock–FX covariance)
//! under the domestic measure. Conversion is fixed, not spot FX at expiry.
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityFixings, EquityReturnType,
    EquityVarianceCurve, OptionType,
};
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p};
use ql_mc::{EquityCovariance, EquityPathError, integrated_equity_covariance};
use ql_time::Date;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantoFxQuote {
    DomesticPerForeign,
    ForeignPerDomestic,
}
impl QuantoFxQuote {
    fn sign(self) -> f64 {
        match self {
            Self::DomesticPerForeign => 1.,
            Self::ForeignPerDomestic => -1.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantoStrike {
    /// Foreign currency per share.
    Fixed(f64),
    Forward {
        reset: Date,
        moneyness: f64,
    },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantoAmount {
    /// Convert the foreign payoff on this many shares at the contractual rate.
    FixedFxShares {
        shares: f64,
        fixed_rate: f64,
        quote: QuantoFxQuote,
    },
    /// Domestic notional times the option on S(expiry)/S(reset). Requires a forward strike.
    DomesticPerformance { notional: f64 },
}
#[derive(Clone, Debug)]
pub struct DatedQuanto {
    index: DatedEquityIndex,
    foreign: String,
    domestic: String,
    strike: QuantoStrike,
    expiry: Date,
    payment: Date,
    side: OptionType,
    amount: QuantoAmount,
}

#[derive(Clone, Copy, Debug)]
pub struct QuantoProjection<'a> {
    pub foreign_funding: &'a EquityDiscountCurve,
    pub foreign_dividends: &'a EquityDiscountCurve,
    pub equity_variance: &'a EquityVarianceCurve,
    pub fx_variance: &'a EquityVarianceCurve,
    /// Orientation of the FX log-return driver in the submitted covariance.
    /// Independent of how the contract's fixed conversion was quoted.
    pub quote: QuantoFxQuote,
    /// Row order: foreign equity, quoted FX. Integrated quotes are per
    /// outstanding observation interval (including a future reset).
    pub covariance: EquityCovariance<'a>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct QuantoMarket<'a> {
    pub spot: Option<f64>,
    pub domestic_discount: Option<&'a EquityDiscountCurve>,
    pub projection: Option<QuantoProjection<'a>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuantoRisk {
    /// Domestic PV per unit of current foreign equity price, fixings held fixed.
    pub spot_delta: f64,
    /// Deltas per unit of *integrated* equity/quoted-FX log covariance before
    /// the future reset and on the residual option interval. A correlation bump
    /// with disjoint variance supports changes neither covariance nor PV.
    pub pre_reset_covariance_delta: f64,
    pub residual_covariance_delta: f64,
    /// Per integrated equity variance, holding both integrated covariances fixed.
    /// A volatility or correlation bucket bump must re-integrate the joint inputs.
    /// At a singular joint law, bump only along admissible covariance directions.
    pub residual_variance_delta: f64,
    /// Per unit of the *contractual* fixed quote as supplied. Live FX spot delta is zero.
    pub fixed_rate_delta: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuantoPrice {
    /// Total domestic cash present value.
    pub pv: f64,
    /// None at a live deterministic strike kink or if a derivative is not representable.
    pub risk: Option<QuantoRisk>,
}
#[derive(Debug, Error)]
pub enum QuantoError {
    #[error("invalid quanto terms, units, dates or equity index")]
    Terms,
    #[error("missing or invalid required market input")]
    Market,
    #[error("missing equity fixing on {0}")]
    MissingFixing(Date),
    #[error("unrepresentable quanto cash")]
    Numerical,
    #[error(transparent)]
    Curve(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Joint(#[from] EquityPathError),
}
type Result<T> = std::result::Result<T, QuantoError>;
fn w(x: f64) -> Wide {
    Wide::from_f64(x)
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.
}

impl DatedQuanto {
    /// Currencies are (foreign equity unit, domestic settlement unit); dates
    /// are (equity expiry, domestic payment). No FX reset or stochastic carry.
    pub fn new(
        index: DatedEquityIndex,
        currencies: (&str, &str),
        strike: QuantoStrike,
        dates: (Date, Date),
        side: OptionType,
        amount: QuantoAmount,
    ) -> Result<Self> {
        let (foreign, domestic) = currencies;
        let (expiry, payment) = dates;
        if [foreign, domestic]
            .iter()
            .any(|&s| s.is_empty() || s != s.trim())
            || foreign.eq_ignore_ascii_case(domestic)
            || index.return_type() != EquityReturnType::Price
            || expiry > payment
            || !index.is_valid_fixing_date(expiry)
            || match strike {
                QuantoStrike::Fixed(k) => {
                    !k.is_finite()
                        || k < 0.
                        || matches!(amount, QuantoAmount::DomesticPerformance { .. })
                }
                QuantoStrike::Forward { reset, moneyness } => {
                    !moneyness.is_finite()
                        || moneyness < 0.
                        || reset > expiry
                        || !index.is_valid_fixing_date(reset)
                }
            }
            || match amount {
                QuantoAmount::FixedFxShares {
                    shares, fixed_rate, ..
                } => !positive(shares) || !positive(fixed_rate),
                QuantoAmount::DomesticPerformance { notional } => !positive(notional),
            }
        {
            return Err(QuantoError::Terms);
        }
        Ok(Self {
            index,
            foreign: foreign.into(),
            domestic: domestic.into(),
            strike,
            expiry,
            payment,
            side,
            amount,
        })
    }
    pub fn currencies(&self) -> (&str, &str) {
        (&self.foreign, &self.domestic)
    }

    /// Use a published fixing on today's reset/expiry before using today's spot;
    /// never read future history or forecast an already missed observation.
    /// Settled cash needs no market; fixed unpaid cash needs only domestic discounting.
    pub fn price(
        &self,
        as_of: Date,
        market: &QuantoMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
    ) -> Result<QuantoPrice> {
        let zero = QuantoPrice {
            pv: 0.,
            risk: Some(QuantoRisk::default()),
        };
        if as_of > self.payment || as_of == self.payment && !include_payment_today {
            return Ok(zero);
        }
        if history.index() != &self.index {
            return Err(QuantoError::Terms);
        }
        let spot = || {
            market
                .spot
                .filter(|&s| positive(s))
                .ok_or(QuantoError::Market)
        };
        let observation = |d: Date| -> Result<(f64, bool)> {
            if let Some(x) = history.get(d) {
                Ok((x, false))
            } else if d == as_of {
                Ok((spot()?, true))
            } else {
                Err(QuantoError::MissingFixing(d))
            }
        };
        let (shares, notional) = match self.amount {
            QuantoAmount::DomesticPerformance { notional } => (false, w(notional)),
            QuantoAmount::FixedFxShares {
                shares,
                fixed_rate,
                quote,
            } => (
                true,
                match quote {
                    QuantoFxQuote::DomesticPerForeign => w(shares) * fixed_rate,
                    QuantoFxQuote::ForeignPerDomestic => w(shares) / fixed_rate,
                },
            ),
        };
        let (reset, k) = match self.strike {
            QuantoStrike::Fixed(k) => (None, k),
            QuantoStrike::Forward { reset, moneyness } => (Some(reset), moneyness),
        };
        let call = self.side.is_call();
        let same = reset == Some(self.expiry);
        let locks_nothing = if call { k >= 1. } else { k <= 1. };
        if (same && locks_nothing) || (!call && k == 0.) {
            return Ok(zero);
        }
        let discount_log = || -> Result<Wide> {
            Ok(if as_of == self.payment {
                Wide::ZERO
            } else {
                w(market
                    .domestic_discount
                    .ok_or(QuantoError::Market)?
                    .log_discount_change(as_of, self.payment)?)
            })
        };
        if same && !shares {
            let pv = notional * scaled_exp(discount_log()?) * (if call { 1. - k } else { k - 1. });
            return self.report(pv, Wide::ZERO, Wide::ZERO, Wide::ZERO, Wide::ZERO, false);
        }

        let future = reset.filter(|&d| d > as_of);
        let residual = self.expiry > as_of && !same;
        let increments = if self.expiry > as_of {
            market.projection.ok_or(QuantoError::Market)?.increments(
                as_of,
                future,
                self.expiry,
                shares,
            )?
        } else {
            Increments::default()
        };
        let Increments {
            pre,
            post,
            variance,
            quote_sign,
        } = increments;
        let (mut unit, mut e_unit) = (notional, 0.);
        let (f, strike, e_f, e_k) = if future.is_some() {
            if shares {
                unit = unit * spot()?;
                e_unit = 1.;
            }
            (w(1.), w(k), 0., 0.)
        } else {
            let (f, live) = if self.expiry > as_of {
                (spot()?, true)
            } else {
                observation(self.expiry)?
            };
            let (anchor, floating) = if let Some(r) = reset.filter(|_| k != 0. || !shares) {
                observation(r)?
            } else {
                (1., false)
            };
            if !shares {
                unit = unit / anchor;
                e_unit = -f64::from(floating);
            }
            (w(f), w(anchor) * k, f64::from(live), f64::from(floating))
        };
        let mark = option_mark(f, strike, post, variance, call);
        let kink = mark.kink && (e_f != e_k || residual);
        if variance == 0. && mark.price.is_zero() {
            return Ok(QuantoPrice {
                pv: 0.,
                risk: (!kink).then(QuantoRisk::default),
            });
        }
        unit = unit * scaled_exp(discount_log()? + pre);
        let pv = unit * mark.price;
        let d_log_asset = unit * mark.asset_delta;
        // Homogeneity must cancel a common moving anchor BEFORE forming two large deltas.
        let spot_risk = if e_f == e_k && e_unit + e_k == 0. {
            Wide::ZERO
        } else {
            (pv * (e_unit + e_k) + d_log_asset * (e_f - e_k)) / spot()?
        };
        self.report(
            pv,
            spot_risk,
            if shares && future.is_some() {
                -pv * quote_sign
            } else {
                Wide::ZERO
            },
            if residual {
                -d_log_asset * quote_sign
            } else {
                Wide::ZERO
            },
            if residual {
                unit * mark.variance_delta
            } else {
                Wide::ZERO
            },
            kink,
        )
    }

    fn report(
        &self,
        pv: Wide,
        spot: Wide,
        pre: Wide,
        post: Wide,
        variance: Wide,
        kink: bool,
    ) -> Result<QuantoPrice> {
        let fixed = match self.amount {
            QuantoAmount::FixedFxShares {
                fixed_rate, quote, ..
            } => pv / fixed_rate * quote.sign(),
            QuantoAmount::DomesticPerformance { .. } => Wide::ZERO,
        };
        let pv = pv.to_f64();
        if !pv.is_finite() || pv < 0. {
            return Err(QuantoError::Numerical);
        }
        let [
            spot_delta,
            pre_reset_covariance_delta,
            residual_covariance_delta,
            residual_variance_delta,
            fixed_rate_delta,
        ] = [spot, pre, post, variance, fixed].map(Wide::to_f64);
        let finite = [
            spot_delta,
            pre_reset_covariance_delta,
            residual_covariance_delta,
            residual_variance_delta,
            fixed_rate_delta,
        ]
        .iter()
        .all(|v| v.is_finite());
        Ok(QuantoPrice {
            pv,
            risk: (!kink && finite).then_some(QuantoRisk {
                spot_delta,
                pre_reset_covariance_delta,
                residual_covariance_delta,
                residual_variance_delta,
                fixed_rate_delta,
            }),
        })
    }
}

#[derive(Default)]
struct Increments {
    pre: Wide,
    post: Wide,
    variance: f64,
    quote_sign: f64,
}

impl QuantoProjection<'_> {
    fn increments(
        self,
        as_of: Date,
        future: Option<Date>,
        expiry: Date,
        shares: bool,
    ) -> Result<Increments> {
        let (mut pre, mut post, mut variance) = (Wide::ZERO, Wide::ZERO, 0.);
        // A future return option depends only on post-reset increments.
        // Integrated submissions, unlike instantaneous quotes, require
        // both contractual row cuts to identify the post-reset covariance.
        let start = if !shares && !matches!(self.covariance, EquityCovariance::Integrated(_)) {
            future.unwrap_or(as_of)
        } else {
            as_of
        };
        let dates = if let Some(r) = future.filter(|&r| r > start && r != expiry) {
            vec![r, expiry]
        } else {
            vec![expiry]
        };
        let cov = integrated_equity_covariance(
            start,
            &dates,
            &[self.equity_variance, self.fx_variance],
            self.covariance,
        )?;
        let mut from = start;
        for (&to, c) in dates.iter().zip(&cov) {
            let before = future == Some(to);
            if shares || !before {
                // In domestic units the tradable is XS with reinvested foreign dividends.
                let growth = w(self.foreign_dividends.log_discount_change(from, to)?)
                    - w(self.foreign_funding.log_discount_change(from, to)?)
                    - w(c[0][1]) * self.quote.sign();
                if before {
                    pre = growth;
                } else {
                    post = growth;
                    variance = c[0][0];
                }
            }
            from = to;
        }
        Ok(Increments {
            pre,
            post,
            variance,
            quote_sign: self.quote.sign(),
        })
    }
}

struct Mark {
    price: Wide,
    asset_delta: Wide, // d option / d log(forward)
    variance_delta: Wide,
    kink: bool,
}
fn option_mark(f: Wide, k: Wide, g: Wide, var: f64, call: bool) -> Mark {
    let a = f * scaled_exp(g);
    if k.is_zero() {
        let cash = if call { a } else { Wide::ZERO };
        return Mark {
            price: cash,
            asset_delta: cash,
            variance_delta: Wide::ZERO,
            kink: false,
        };
    }
    // Keep k*recorded_reset, small carry and a sub-ulp spot/strike difference.
    let gap = if g.to_f64().abs() < 0.5 {
        (f - k) + f * scaled_exp_m1(g)
    } else {
        a - k
    };
    let side = if call { 1. } else { -1. };
    let intrinsic = if side * gap.hi > 0. {
        gap * side
    } else {
        Wide::ZERO
    };
    if var == 0. {
        return Mark {
            price: intrinsic,
            asset_delta: if intrinsic.is_zero() {
                Wide::ZERO
            } else {
                a * side
            },
            variance_delta: Wide::ZERO,
            kink: gap.is_zero(),
        };
    }
    let sd = var.sqrt();
    let ratio = gap / k;
    let log = if ratio.to_f64().abs() < 0.5 {
        scaled_ln_1p(ratio)
    } else {
        scaled_ln(f / k) + g
    };
    let half = w(var) * 0.5;
    let (d1, d2) = (((log + half) / sd).to_f64(), ((log - half) / sd).to_f64());
    let pr = |z: f64| {
        if z < -35. {
            Wide::from_log_product(1., ql_math::normal_log_cdf(z))
        } else {
            w(z.norm_cdf())
        }
    };
    let asset_delta = a * pr(side * d1) * side;
    let density = a * Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * d1 * d1);
    let otm_call = gap.hi <= 0.;
    let z = if otm_call { -d1 } else { d2 };
    let tv = if z >= 0. {
        density * ql_math::scaled_normal_mills_drop(z, sd)
    } else if log.to_f64().abs() < 0.2 && sd < 0.2 {
        // Scale the two levels together; the shared Black kernel retains the small ATM time value.
        let e = a.exp2.max(k.exp2);
        w(ql_vol::black76_with_difference(
            a.scale_exp2(-e).to_f64(),
            k.scale_exp2(-e).to_f64(),
            gap.scale_exp2(-e).to_f64(),
            sd,
            1.,
            otm_call,
        ))
        .scale_exp2(e)
    } else if otm_call {
        a * pr(d1) - k * pr(d2)
    } else {
        k * pr(-d2) - a * pr(-d1)
    };
    Mark {
        price: intrinsic + tv,
        asset_delta,
        variance_delta: density / sd * 0.5,
        kink: false,
    }
}
