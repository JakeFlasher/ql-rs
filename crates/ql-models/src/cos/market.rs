//! Carry and discounting shared by the COS kernels and their Gaussian limit.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::{forward_gap, log_ratio, scaled_exp, scaled_ln};

#[derive(Clone, Copy)]
enum Carry<T> {
    Forward {
        level: T,
        growth: T,
    },
    Scaled {
        rate: T,
        div: T,
        growth: Wide,
        asset: Wide,
        cash: Wide,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct CosMarket<T> {
    pub(super) spot: T,
    dr: T,
    dq: T,
    carry: Carry<T>,
    pub(crate) expiry: T,
    call: bool,
}

impl<T: Real> CosMarket<T> {
    pub(crate) fn new(spot: T, rate: T, div: T, expiry: T, call: bool) -> Self {
        let z = T::zero();
        if expiry.val() != 0. && ![rate, div, expiry].iter().all(Real::all_lanes_finite) {
            return Self {
                spot: T::from_f64(f64::NAN),
                dr: T::one(),
                dq: T::one(),
                carry: Carry::Forward {
                    level: z,
                    growth: z,
                },
                expiry,
                call,
            };
        }
        let (rr, rq) = if expiry.val() == 0. {
            (z, z)
        } else {
            (-rate * expiry, -div * expiry)
        };
        // In the scaled branch dr and dq carry only the local rate sensitivities.
        // Keep their levels separate until multiplying by the payoff in cash.
        let (dr, dq, carry) =
            if ql_vol::black::wide_carry(spot.val(), 1., expiry.val(), rate.val(), div.val()) {
                let w = Wide::from_f64;
                let (r, q) = (w(-rate.val()) * expiry.val(), w(-div.val()) * expiry.val());
                (
                    (rr - rr.val()).exp(),
                    (rq - rq.val()).exp(),
                    Carry::Scaled {
                        rate,
                        div,
                        growth: q - r,
                        asset: scaled_exp(q),
                        cash: scaled_exp(r),
                    },
                )
            } else {
                let growth = if expiry.val() == 0. {
                    z
                } else {
                    (rate - div) * expiry
                };
                (
                    rr.exp(),
                    rq.exp(),
                    Carry::Forward {
                        level: spot * growth.exp(),
                        growth,
                    },
                )
            };
        Self {
            spot,
            dr,
            dq,
            carry,
            expiry,
            call,
        }
    }

    fn gap(self, strike: T, level: T, growth: T) -> T {
        forward_gap(self.spot, strike, growth, level)
    }

    /// The density is always that of log(S_T/F). Keep the strike shift
    /// separate from its window, even if a large carry would swallow the width.
    pub(crate) fn log_fk(self, strike: T) -> T {
        match self.carry {
            Carry::Forward { level, growth } => {
                let gap = self.gap(strike, level, growth);
                if gap.val().abs() <= 0.5 * strike.val() {
                    (gap / strike).ln_1p()
                } else {
                    log_ratio(self.spot, strike) + growth
                }
            }
            Carry::Scaled {
                rate, div, growth, ..
            } => {
                let x = log_ratio(self.spot, strike) + (rate - div) * self.expiry;
                let value = scaled_ln(Wide::from_f64(self.spot.val()) / strike.val()) + growth;
                x - x.val() + value.to_f64()
            }
        }
    }

    /// Discount the unit put and apply parity using the same forward gap
    /// as the density shift. Subtracting two rounded prepaid legs can
    /// otherwise erase the entire time value of a narrow call.
    pub(crate) fn price(self, k: T, x: T, hi: T, put: T) -> T {
        if x.val() <= -hi.val() {
            // The put is affine over the whole interval. Project at the
            // upper endpoint B = F exp(hi), then add K - B to the put.
            // Parity uses the full forward even when B is tiny.
            let (asset, cash, _) = self.prepaid(k);
            let offset = x + hi;
            if self.call && hi.val() > 0.5 {
                return (cash * offset.exp()).mul_add(put - T::one(), asset);
            }
            let (base, gap) = if self.call {
                (asset, hi)
            } else {
                (cash, offset)
            };
            return base * gap.exp().mul_add(put, -gap.exp_m1());
        }
        match self.carry {
            Carry::Forward { level, growth } => {
                if !self.call {
                    k * self.dr * put
                } else if x.val().abs() < 0.5 {
                    self.dr * k.mul_add(put, self.gap(k, level, growth))
                } else {
                    self.spot * self.dq + k * self.dr * (put - 1.)
                }
            }
            Carry::Scaled { asset, cash, .. } => {
                if !self.call {
                    T::sum_products(&[(cash, [k, self.dr, put])])
                } else if x.val().abs() < 0.5 {
                    T::sum_products(&[(cash, [k, self.dr, put + x.exp_m1()])])
                } else {
                    T::sum_products(&[
                        (asset, [self.spot, self.dq, T::one()]),
                        (cash, [k, self.dr, put - 1.]),
                    ])
                }
            }
        }
    }

    /// Asset, strike and their difference in discounted cash units. The
    /// difference can be nonzero when the two quoted levels round alike.
    pub(crate) fn prepaid(self, k: T) -> (T, T, T) {
        let (asset, cash) = match self.carry {
            Carry::Forward { .. } => (self.spot * self.dq, k * self.dr),
            Carry::Scaled { asset, cash, .. } => (
                T::sum_products(&[(asset, [self.spot, self.dq])]),
                T::sum_products(&[(cash, [k, self.dr])]),
            ),
        };
        let gap = if k.val() > 0.
            && self.spot.val() > 0.
            && (asset.val() - cash.val()).abs() <= 1e-6 * cash.val()
        {
            match self.carry {
                Carry::Forward { level, growth } => self.gap(k, level, growth) * self.dr,
                Carry::Scaled { cash, .. } => {
                    T::sum_products(&[(cash, [k, self.dr, self.log_fk(k).exp_m1()])])
                }
            }
        } else {
            asset - cash
        };
        (asset, cash, gap)
    }

    pub(super) fn intrinsic(self, k: T) -> T {
        let (asset, cash, gap) = self.prepaid(k);
        if self.spot.val() < 0.
            || k.val() < 0.
            || !asset.all_lanes_finite()
            || !cash.all_lanes_finite()
            || !gap.all_lanes_finite()
        {
            return T::from_f64(f64::NAN);
        }
        (if self.call { gap } else { -gap }).max_val(T::zero())
    }

    pub(crate) fn gaussian(self, k: T, sd: T) -> T {
        if sd.val() == 0.
            || self.spot.val() <= 0.
            || k.val() <= 0.
            || !self.spot.all_lanes_finite()
            || !k.all_lanes_finite()
        {
            return self.intrinsic(k);
        }
        match self.carry {
            Carry::Forward { level, growth } => ql_vol::black76_price_with_difference(
                level,
                k,
                self.gap(k, level, growth),
                sd,
                T::one(),
                self.dr,
                self.call,
            ),
            Carry::Scaled { rate, div, .. } => ql_vol::black_scholes_price(
                self.spot,
                k,
                sd / self.expiry.sqrt(),
                self.expiry,
                rate,
                div,
                self.call,
            ),
        }
    }
}
