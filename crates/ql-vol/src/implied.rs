//! Undiscounted time-value inversion shared by single options and surfaces.

use crate::VolError;
use crate::bachelier::{bachelier_price, normal_partials};
use crate::black::{black76_with_difference, scaled};
use implied_vol::{
    DefaultSpecialFn, ImpliedBlackVolatility, ImpliedBlackVolatilityNormalised,
    ImpliedNormalVolatility,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, try_ift_lift_1d, try_ift_lift_1d_iterated};

pub(crate) fn fixed_atm_inverse<T: Real>(
    level: Option<T>,
    expiry: T,
    premium: T,
) -> Result<T, VolError> {
    discounted_atm_inverse(level, expiry, premium, T::one())
}

pub(crate) fn discounted_atm_inverse<T: Real>(
    level: Option<T>,
    expiry: T,
    premium: T,
    discount: T,
) -> Result<T, VolError> {
    let f = level.unwrap_or_else(T::one);
    // At ATM the right slope is √(2π)/(D F √T), with F=1 for
    // Bachelier. Dividing the quoted premium by D first can lose it.
    let g = Wide::from_f64(std::f64::consts::TAU.sqrt())
        / f.val()
        / expiry.val().sqrt()
        / discount.val();
    if T::derivative_order() > 2 {
        let recenter = |x: T| x / x.val();
        if level.is_some() {
            let coefficient = Wide::from_f64(0.5) / f.val() / discount.val();
            let q = T::sum_products(&[(coefficient, [premium])]) / recenter(f) / recenter(discount);
            return finite(ql_math::inv_norm_cdf(q + 0.5) * 2. / expiry.sqrt());
        }
        let y = T::sum_products(&[(g, [premium])]);
        return finite(y / recenter(discount) / recenter(expiry).sqrt());
    }
    // At P=0 all pure second partials vanish, including Black's cubic correction.
    let result = T::lift_jet2_fn(
        &[premium, f, expiry, discount],
        0.,
        |i| if i == 0 { g } else { Wide::ZERO },
        |i, j| match (i.min(j), i.max(j)) {
            (0, 1) => -g / f.val(),
            (0, 2) => -g * 0.5 / expiry.val(),
            (0, 3) => -g / discount.val(),
            _ => Wide::ZERO,
        },
    );
    finite(result)
}

fn finite<T: Real>(value: T) -> Result<T, VolError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(VolError::SolverFailed)
}

// Undiscounted option, differentiated in two cash coordinates and total
// deviation s = σ√T. The cash Hessian is gamma × [1,−ratio] [1,−ratio]ᵀ.
pub(crate) struct WidthPartials {
    pub law: WidthLaw,
    pub price: Wide,
    pub delta: [Wide; 2],
    pub vega: Wide,
    pub gamma: Wide,
    pub ratio: Wide,
    pub vanna: [Wide; 2],
    pub volga: Wide,
}

mod variation;
pub(crate) use variation::WidthLaw;

impl WidthPartials {
    pub fn cash_hessian(&self, i: usize, j: usize) -> Wide {
        match i + j {
            0 => self.gamma,
            1 => -self.gamma * self.ratio,
            _ => self.gamma * self.ratio * self.ratio,
        }
    }

    // Implicit derivatives of price(x,s) = premium / discount. Apply 1/√T last,
    // keeping even a subnormal vega in the same units as the price.
    fn inverse<T: Real>(
        &self,
        sigma: f64,
        [x, y]: [T; 2],
        premium: T,
        discount: T,
        expiry: T,
    ) -> Result<T, VolError> {
        if self.vega.hi <= 0. || !self.vega.hi.is_finite() {
            return Err(VolError::SolverFailed);
        }
        if T::derivative_order() > 2 {
            return try_ift_lift_1d_iterated(sigma, 1., |v| {
                self.nested([x, y, v, expiry, discount], T::one(), Some(premium))
            })
            .map_err(|_| VolError::SolverFailed);
        }
        let t = expiry.val();
        let root = t.sqrt();
        let inv = Wide::from_f64(1.) / discount.val();
        let unit = Wide::from_f64(premium.val()) / discount.val();
        let ds = [
            -self.delta[0] / self.vega,
            -self.delta[1] / self.vega,
            inv / self.vega,
            -unit * inv / self.vega,
        ];
        let value = T::lift_jet2_fn(
            &[x, y, premium, discount, expiry],
            sigma,
            |i| {
                if i == 4 {
                    Wide::from_f64(sigma) * -0.5 / t
                } else {
                    ds[i] / root
                }
            },
            |i, j| {
                let (i, j) = (i.min(j), i.max(j));
                if i == 4 {
                    return Wide::from_f64(sigma) * 0.75 / t / t;
                }
                if j == 4 {
                    return ds[i] * -0.5 / root / t;
                }
                let mut curvature = self.volga * ds[i] * ds[j];
                if i < 2 {
                    curvature = curvature + self.vanna[i] * ds[j];
                }
                if j < 2 {
                    curvature = curvature + self.vanna[j] * ds[i] + self.cash_hessian(i, j);
                } else if (i, j) == (2, 3) {
                    curvature = curvature + inv * inv;
                } else if i == 3 {
                    curvature = curvature - unit * inv * inv * 2.;
                }
                -curvature / self.vega / root
            },
        );
        finite(value)
    }
}

// The normalised premium used by the fast inverse may underflow when the
// cash premium is still representable. In this case bracket in positive
// binary64 order, comparing unrounded cash all the way to adjacent vols.
pub(crate) fn solve_scaled(
    target: Wide,
    seed: Option<f64>,
    point: impl Fn(f64) -> WidthPartials,
) -> Result<f64, VolError> {
    let error = |sigma| ((point(sigma).price - target) / target).to_f64();
    let (mut lo, mut hi) = (0, f64::MAX.to_bits());
    if let Some(v) = seed {
        let residual = error(v);
        if residual.abs() < 1e-12 {
            return Ok(v);
        }
        if residual < 0. {
            lo = v.to_bits();
        } else {
            hi = v.to_bits();
        }
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let residual = error(f64::from_bits(mid));
        if residual < 0. {
            lo = mid;
        } else if residual > 0. {
            hi = mid;
        } else if residual == 0. {
            return Ok(f64::from_bits(mid));
        } else {
            return Err(VolError::SolverFailed);
        }
    }
    let (a, b) = (f64::from_bits(lo), f64::from_bits(hi));
    let err = error(b);
    if !err.is_finite() || err < 0. || a == 0. && err > 1. {
        return Err(VolError::SolverFailed);
    }
    Ok(if a > 0. && error(a).abs() < err { a } else { b })
}

#[derive(Clone, Copy)]
pub(crate) enum Distribution<T> {
    Black { gap: T },
    Normal,
}

/// Price after removing intrinsic in the original discount units. In the
/// displaced model keep the economic gap, even if the two shifted levels round equal.
#[derive(Clone, Copy)]
pub(crate) struct Otm<T> {
    pub law: Distribution<T>,
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub discount: T,
    pub premium: T,
    pub call: bool,
}

impl<T: Real> Otm<T> {
    pub(crate) fn near_black_cap(self, unit: f64) -> bool {
        matches!(self.law, Distribution::Black { .. })
            && unit >= self.forward.val().min(self.strike.val()) * (1. - 1e-6)
    }

    // At saturation, even subtracting intrinsic once can round the OTM
    // premium to its cap. Solve in extended range and differentiate the
    // original cash contract so its discount sensitivity is retained.
    pub(crate) fn implied_black_near_cap(
        self,
        price: T,
        call: bool,
        gap: Wide,
        otm_cap: Wide,
    ) -> Result<T, VolError> {
        let intrinsic = if call == self.call {
            Wide::ZERO
        } else if call {
            gap
        } else {
            -gap
        };
        // The shifted level seen by the kernel can differ by half an
        // ulp from the contract cap. Preserve the remaining tail in cash.
        let premium = Wide::from_f64(price.val()) / self.discount.val() - intrinsic;
        let distance = otm_cap - premium;
        let target = Wide::from_f64(self.forward.val().min(self.strike.val())) - distance;
        if target.hi <= 0. || distance.hi <= 0. {
            return Err(VolError::SolverFailed);
        }
        let sigma = solve_scaled(target, None, |v| self.partials(v))?;
        Self {
            premium: price,
            call,
            ..self
        }
        .lift(sigma)
    }

    fn seed(self, target: f64) -> Option<f64> {
        let (f, k, t) = (self.forward.val(), self.strike.val(), self.expiry.val());
        match self.law {
            Distribution::Normal => ImpliedNormalVolatility::builder()
                .forward(f)
                .strike(k)
                .expiry(t)
                .option_price(target)
                .is_call(self.call)
                .build()?
                .calculate::<DefaultSpecialFn>(),
            Distribution::Black { gap } if gap.val() != 0. && (gap.val() / k).abs() <= 1e-4 => {
                let log = (gap.val() / k).ln_1p();
                ImpliedBlackVolatilityNormalised::builder()
                    .log_moneyness(log)
                    .normalised_price((target / k) * (-0.5 * log).exp())
                    .build()?
                    .calculate::<DefaultSpecialFn>()
                    .map(|s| s / t.sqrt())
            }
            Distribution::Black { .. } => ImpliedBlackVolatility::builder()
                .forward(f)
                .strike(k)
                .expiry(t)
                .option_price(target)
                .is_call(self.call)
                .build()?
                .calculate::<DefaultSpecialFn>(),
        }
    }

    fn scaled(self, v: f64) -> bool {
        let [f, k, t, df] = [self.forward, self.strike, self.expiry, self.discount].map(Real::val);
        match self.law {
            Distribution::Normal => {
                !(1e-40..=1e40).contains(&t)
                    || !(1e-40..=1e40).contains(&v)
                    || !(1e-40..=1e40).contains(&df)
                    || (f - k).abs() >= 8. * v * t.sqrt()
            }
            Distribution::Black { gap } => scaled::needed([f, k, v, t, df], gap.val()),
        }
    }

    pub(crate) fn partials(self, v: f64) -> WidthPartials {
        let (f, k, t) = (self.forward.val(), self.strike.val(), self.expiry.val());
        match self.law {
            Distribution::Black { gap } => {
                scaled::Black::new([f, k, v, t, 1.], gap.val(), self.call).partials(
                    gap.val(),
                    scaled::use_gap_for_risk(gap.val(), k, v * t.sqrt()),
                )
            }
            Distribution::Normal => normal_partials(f, k, v, t, self.call),
        }
    }

    pub fn price(self, sigma: f64) -> f64 {
        let (f, k, t) = (self.forward.val(), self.strike.val(), self.expiry.val());
        match self.law {
            Distribution::Normal => bachelier_price(f, k, sigma, t, 1., self.call),
            Distribution::Black { gap } => {
                black76_with_difference(f, k, gap.val(), sigma, t, self.call)
            }
        }
    }

    pub fn vega_and_volga_ratio(self, sigma: f64) -> (f64, f64) {
        let (f, k, root) = (
            self.forward.val(),
            self.strike.val(),
            self.expiry.val().sqrt(),
        );
        let s = sigma * root;
        match self.law {
            Distribution::Normal => {
                let d = (f - k) / s;
                (root * d.norm_pdf(), d * d / sigma)
            }
            Distribution::Black { gap } => {
                let d1 = black_d1(f, k, gap.val(), s);
                (f * d1.norm_pdf() * root, d1 * (d1 - s) / sigma)
            }
        }
    }

    pub fn primal(self, polish: usize) -> Result<f64, VolError> {
        let (f, k, t) = (self.forward.val(), self.strike.val(), self.expiry.val());
        let (price, df) = (self.premium.val(), self.discount.val());
        if !(price > 0.
            && price.is_finite()
            && df > 0.
            && df.is_finite()
            && t > 0.
            && t.is_finite()
            && f.is_finite()
            && k.is_finite())
        {
            return Err(VolError::SolverFailed);
        }
        let target = price / df;
        if matches!(self.law, Distribution::Black { .. }) && price >= df * f.min(k) {
            return Err(VolError::SolverFailed);
        }
        // Close to saturation compare the unrounded target even when it
        // is normal. Rounding P / D can erase the entire remaining tail.
        if !target.is_normal() || self.near_black_cap(target) {
            return solve_scaled(Wide::from_f64(price) / df, None, |v| self.partials(v));
        }
        let seed = self.seed(target).filter(|v| *v > 0. && v.is_finite());
        let Some(mut vol) = seed.filter(|v| !self.scaled(*v)) else {
            return solve_scaled(Wide::from_f64(price) / df, seed, |v| self.partials(v));
        };
        for _ in 0..polish {
            let price = self.price(vol);
            let (vega, _) = self.vega_and_volga_ratio(vol);
            let next = vol - (price - target) / vega;
            if vega <= 1e-24 || !(next > 0. && next.is_finite()) {
                break;
            }
            vol = next;
        }
        Ok(vol)
    }

    pub fn lift(self, sigma: f64) -> Result<T, VolError> {
        let Self {
            forward: f,
            strike: k,
            expiry: t,
            discount: df,
            premium,
            call,
            law,
        } = self;
        let unit = premium.val() / df.val();
        let scaled = self.scaled(sigma) || !unit.is_normal() || self.near_black_cap(unit);
        if scaled || T::derivative_order() > 2 {
            // The ordinary inverse polishes the scalar once. A centered
            // higher-order residual must use that same final volatility.
            let sigma = if scaled {
                sigma
            } else {
                Otm {
                    law: match law {
                        Distribution::Normal => Distribution::Normal,
                        Distribution::Black { gap } => Distribution::Black { gap: gap.val() },
                    },
                    forward: f.val(),
                    strike: k.val(),
                    premium: premium.val(),
                    discount: df.val(),
                    expiry: t.val(),
                    call,
                }
                .lift(sigma)?
            };
            let x = match law {
                Distribution::Black { gap }
                    if scaled::use_gap_for_risk(gap.val(), k.val(), sigma * t.val().sqrt()) =>
                {
                    gap
                }
                _ => f,
            };
            return self.partials(sigma).inverse(sigma, [x, k], premium, df, t);
        }
        let root = t.sqrt();
        let s = T::from_f64(sigma) * root;
        let (vega, curvature) = match law {
            Distribution::Black { gap } => {
                let d1 = black_d1(f, k, gap, s);
                (
                    df * f * d1.norm_pdf() * root,
                    d1.val() * (d1.val() - s.val()),
                )
            }
            Distribution::Normal => {
                let z = (f - k) / s;
                (df * root * z.norm_pdf(), z.val() * z.val())
            }
        };
        let residual = |v| {
            let price = match law {
                Distribution::Normal => bachelier_price(f, k, v, t, df, call),
                Distribution::Black { gap } => df * black76_with_difference(f, k, gap, v, t, call),
            };
            price - premium
        };
        try_ift_lift_1d(sigma, residual, vega, vega.val() * curvature / sigma)
            .map_err(|_| VolError::SolverFailed)
    }

    pub fn implied_vol(self, polish: usize) -> Result<T, VolError> {
        self.lift(self.primal(polish)?)
    }
}

fn black_d1<T: Real>(f: T, k: T, gap: T, s: T) -> T {
    let log = if (gap.val() / k.val()).abs() <= 1e-4 {
        (gap / k).ln_1p()
    } else {
        (f / k).ln()
    };
    log / s + s * 0.5
}
