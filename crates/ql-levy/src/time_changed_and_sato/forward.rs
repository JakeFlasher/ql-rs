//! Projection of forward return payoffs. Only a global limit that can bind
//! across several resets needs the joint distribution of the clipped returns.

use super::{
    ForwardStartCliquetKind as Kind, ForwardStartCliquetReport as Report,
    ForwardStartCliquetSpec as Spec, TimeChangedSatoError as Error, clipped_return_cf_from_betas,
    clipped_return_weights, integrate_cliquet_sum_cf, project_cubic_from_cf,
};
use crate::fft::discount;
use crate::proj::{ProjectedPut, centered_projection_width, sv_projection_width};
use ql_ad::Real;
use ql_math::sample_moments::OrderedRiskSum;

// A single reset combines both pairs of limits. With multiple resets,
// linearity of expectation applies when neither global bound can bind.
pub(super) fn local_limits<T: Real>(kind: Kind<T>) -> Option<(T, T)> {
    let Kind::Cliquet {
        reset_dates,
        local_floor,
        local_cap,
        global_floor,
        global_cap,
        ..
    } = kind
    else {
        return None;
    };
    if reset_dates == 1 {
        let clip = |v: T| {
            let lo = v.max_val(global_floor);
            global_cap.map_or(lo, |gc| lo.min_val(gc))
        };
        return Some((clip(local_floor), clip(local_cap)));
    }
    let n = reset_dates as f64;
    if global_floor.val() <= local_floor.val() * n
        && global_cap.is_none_or(|c| c.val() >= local_cap.val() * n)
    {
        return Some((local_floor, local_cap));
    }
    None
}

pub(super) fn reset_interval<T: Real>(expiry: T, n: usize, step: usize) -> (T, T) {
    let dt = expiry / n as f64;
    (
        dt * step as f64,
        if step + 1 == n {
            expiry
        } else {
            dt * (step + 1) as f64
        },
    )
}

pub(super) struct ReturnGrid<T: Real> {
    pub left: T,
    pub dx: T,
    pub frequency: T,
}

impl<T: Real> ReturnGrid<T> {
    pub fn new(
        (mean, var, _, c4): (T, T, T, T),
        size: usize,
        diffusion: bool,
    ) -> Result<Self, Error> {
        if var.val() <= 1e-18 {
            return Err(Error::InvalidModel(
                "reset interval requires strictly positive variance",
            ));
        }
        let alpha = if diffusion {
            sv_projection_width(mean, var, c4)?
        } else {
            centered_projection_width(mean, var, c4, 0.)?
        };
        let dx = alpha * (2. / size as f64);
        let frequency = T::from_f64(std::f64::consts::PI / size as f64) / dx;
        let left = mean - dx * (size as f64 * 0.5);
        if ![dx, left, frequency].iter().all(Real::all_lanes_finite) || dx.val() <= 0. {
            return Err(Error::NumericalFailure("invalid reset projection grid"));
        }
        Ok(Self {
            left,
            dx,
            frequency,
        })
    }
}

pub(super) struct SumGrid<T: Real> {
    frequency: T,
    period: T,
}

impl<T: Real> SumGrid<T> {
    pub fn price(
        (floor, cap): (T, T),
        (global_floor, global_cap): (T, Option<T>),
        amount: T,
        size: usize,
        grids: &[ReturnGrid<T>],
        transform: impl FnOnce(Self) -> Result<Vec<(T, T)>, Error>,
    ) -> Result<Report<T>, Error> {
        // Bound each return by the spline support before choosing the
        // sum grid. An absolute floor here erases narrow positive payoffs.
        let mut low = T::zero();
        let mut high = T::zero();
        let mut fixed = true;
        let (a, b) = (floor.ln_1p(), cap.ln_1p());
        let clip = |x: T| {
            if x.val() <= a.val() {
                floor
            } else if x.val() >= b.val() {
                cap
            } else {
                x.exp_m1()
            }
        };
        for grid in grids {
            let lo = clip(grid.left - grid.dx * 2.);
            let hi = clip(grid.left + grid.dx * (size + 1) as f64);
            fixed &= lo.same_value_and_risk(&hi);
            low += lo;
            high += hi;
        }
        let global = |x: T| {
            let floored = x.max_val(global_floor);
            global_cap.map_or(floored, |u| floored.min_val(u))
        };
        // At some clips the entire resolved support has one payoff.
        let min = global(low);
        if fixed || min.same_value_and_risk(&global(high)) {
            return checked_report(amount * min, size, T::zero());
        }
        let span = high - low;
        let left = low - span * 0.35;
        let ds = span * (1.7 / size as f64);
        let period = ds * (2 * size) as f64;
        let frequency = T::from_f64(std::f64::consts::TAU) / period;
        if ![left, ds, frequency, period]
            .iter()
            .all(Real::all_lanes_finite)
            || ds.val() <= 0.
        {
            return Err(Error::NumericalFailure("invalid cliquet projection range"));
        }
        let cf = transform(Self { frequency, period })?;
        let (price, mass) =
            integrate_cliquet_sum_cf(&cf, left, ds, global_floor, global_cap, amount)?;
        if (global_floor.val() >= 0. && price.val() < 0.)
            || (global_cap.is_some_and(|c| c.val() <= 0.) && price.val() > 0.)
        {
            return Err(Error::NumericalFailure(
                "projected cliquet violates payoff sign",
            ));
        }
        checked_report(price, size, mass)
    }

    pub fn clipped_cf(&self, grid: &ReturnGrid<T>, betas: &[T], floor: T, cap: T) -> Vec<(T, T)> {
        clipped_return_cf_from_betas(
            betas,
            grid.left,
            grid.dx,
            floor,
            cap,
            self.frequency,
            2 * betas.len(),
            self.period,
        )
    }
}

fn checked_report<T: Real>(price: T, size: usize, mass: T) -> Result<Report<T>, Error> {
    if !price.all_lanes_finite() || !mass.all_lanes_finite() {
        return Err(Error::NumericalFailure("non-finite projected reset value"));
    }
    Ok(Report {
        price,
        basis_size: size,
        prob_mass_error: mass,
    })
}

fn clipped_gaussian<T: Real>(floor: T, cap: T, carry: T, sd: T) -> T {
    let width = cap - floor;
    if width.val() == 0. {
        return floor;
    }
    let f = carry.exp();
    let ret = carry.exp_m1();
    if sd.val() >= 1. {
        // With broad shocks both calls round to the whole asset. Integrate
        // over the clipped interval under cash and share measures instead.
        let span = if width.val() < floor.val() + 1. {
            (width / (floor + 1.)).ln_1p()
        } else {
            cap.ln_1p() - floor.ln_1p()
        } / sd;
        let hi = (carry - cap.ln_1p()) / sd;
        let cash = hi - sd * 0.5;
        let asset = hi + sd * 0.5;
        let partial = f * ql_math::normal_cdf_increment(asset, span)
            - (floor + 1.) * ql_math::normal_cdf_increment(cash, span);
        return floor + (partial + width * cash.norm_cdf());
    }
    let gap = |k: T| {
        if carry.val().abs() < 0.5 {
            ret - k
        } else {
            f - (k + 1.)
        }
    };
    if width.val() < (floor.val() + 1.) * sd.val() * 0.1 {
        // Integrate digital prices when two call prices would nearly cancel.
        let mut premium = T::zero();
        for (u, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
            let k = floor + width * u;
            premium +=
                ql_vol::black76_digital_with_difference(f, k + 1., gap(k), sd, width, true) * w;
        }
        return floor + premium;
    }
    // Price only OTM legs and preserve the return before adding one.
    let leg = |k: T| {
        ql_vol::black76_with_difference(f, k + 1., gap(k), sd, T::one(), ret.val() <= k.val())
    };
    // Use the call at equality, so the floor wins a lower tie.
    floor.max_val(ret).min_val(cap) + (leg(floor) - leg(cap))
}

pub(super) fn price_returns<T: Real, F: Fn(T) -> Result<(T, T), Error>>(
    spec: &Spec<T>,
    size: usize,
    diffusion: bool,
    gaussian: bool,
    moments: impl Fn(T, T, bool) -> Result<(T, T, T, T), Error>,
    characteristic: impl Fn(T, T, bool) -> F,
) -> Result<Report<T>, Error> {
    let carry = spec.rate - spec.div_yield;
    let project = |grid: &ReturnGrid<T>, start: T, end: T, share: bool| {
        let cf = characteristic(start, end, share);
        let samples = (0..2 * size)
            .map(|i| cf(grid.frequency * i as f64))
            .collect::<Result<Vec<_>, _>>()?;
        project_cubic_from_cf(&samples, grid.left, grid.dx, (carry * (end - start)).exp())
    };
    match spec.kind {
        Kind::ForwardStart {
            t_start,
            relative_strike,
            option_type,
            spot_proportional,
        } => {
            let dt = spec.expiry - t_start;
            let cumulants = moments(t_start, spec.expiry, spot_proportional)?;
            let grid = ReturnGrid::new(cumulants, size, diffusion)?;
            let scale = if spot_proportional {
                discount(spec.rate, dt)(discount(spec.div_yield, t_start)(spec.spot))
            } else {
                discount(spec.rate, spec.expiry)(spec.spot)
            };
            let forward = (carry * dt).exp();
            if gaussian {
                let gap = ql_math::scaled_math::forward_gap(
                    T::one(),
                    relative_strike,
                    carry * dt,
                    forward,
                );
                let price = ql_vol::black76_price_with_difference(
                    forward,
                    relative_strike,
                    gap,
                    cumulants.1.sqrt(),
                    T::one(),
                    scale,
                    option_type.is_call(),
                );
                return checked_report(price, size, T::zero());
            }
            let (betas, mass, _) = project(&grid, t_start, spec.expiry, spot_proportional)?;
            let payoff = ProjectedPut::new(
                T::one(),
                relative_strike,
                option_type,
                forward,
                false,
                grid.left.val() + grid.dx.val() * (size + 1) as f64,
            )
            .integrate(&betas, grid.left, grid.dx);
            if payoff.val() < 0. {
                return Err(Error::NumericalFailure("negative projected forward option"));
            }
            checked_report(scale * payoff, size, mass)
        }
        Kind::Cliquet {
            reset_dates,
            local_floor,
            local_cap,
            global_floor,
            global_cap,
            notional,
        } => {
            let amount = discount(spec.rate, spec.expiry)(notional);
            let period = |m| reset_interval(spec.expiry, reset_dates, m);
            let step = |m| {
                let (a, b) = period(m);
                let growth = (carry * (b - a)).exp();
                if !growth.all_lanes_finite() || growth.val() <= 0. {
                    return Err(Error::NumericalFailure("unrepresentable reset return"));
                }
                moments(a, b, false)
            };
            if let Some((floor, cap)) = local_limits(spec.kind) {
                let mut total = OrderedRiskSum::<T>::default();
                let mut mass = T::zero();
                for m in 0..reset_dates {
                    let (a, b) = period(m);
                    let cumulants = step(m)?;
                    let grid = ReturnGrid::new(cumulants, size, diffusion)?;
                    if gaussian {
                        total.add(clipped_gaussian(
                            floor,
                            cap,
                            carry * (b - a),
                            cumulants.1.sqrt(),
                        ));
                    } else {
                        let (betas, error, _) = project(&grid, a, b, false)?;
                        mass = mass.max_val(error);
                        let (lo, hi, ys, weights) =
                            clipped_return_weights(&betas, grid.left, grid.dx, floor, cap);
                        total.add(
                            ys.into_iter()
                                .zip(weights)
                                .fold(floor * lo + cap * hi, |v, (y, w)| v + y * w),
                        );
                    }
                }
                return checked_report(amount * total.value(), size, mass);
            }
            let grids = (0..reset_dates)
                .map(|m| ReturnGrid::new(step(m)?, size, diffusion))
                .collect::<Result<Vec<_>, _>>()?;
            SumGrid::price(
                (local_floor, local_cap),
                (global_floor, global_cap),
                amount,
                size,
                &grids,
                |sum| {
                    let mut cf_total = vec![(T::one(), T::zero()); 2 * size];
                    for (m, grid) in grids.iter().enumerate() {
                        let (a, b) = period(m);
                        let (betas, _, _) = project(grid, a, b, false)?;
                        let period_cf = sum.clipped_cf(grid, &betas, local_floor, local_cap);
                        for (v, (re, im)) in cf_total.iter_mut().zip(period_cf) {
                            *v = (v.0 * re - v.1 * im, v.0 * im + v.1 * re);
                        }
                    }
                    Ok(cf_total)
                },
            )
        }
    }
}
