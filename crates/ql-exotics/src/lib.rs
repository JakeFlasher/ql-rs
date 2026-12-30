#![feature(portable_simd)]
pub mod asian;
pub mod autocallable;
pub mod barrier;
pub mod basket_rainbow;
pub mod choi_basket;
pub mod cliquet_extensible;
pub mod compound;
pub mod double_barrier;
pub mod lookback;
pub mod quanto_chooser;
pub mod variance_swap;
pub use asian::*;
pub use autocallable::*;
pub use barrier::*;
pub use basket_rainbow::*;
pub use choi_basket::*;
pub use cliquet_extensible::*;
pub use compound::*;
pub use double_barrier::*;
pub use lookback::*;
pub use quanto_chooser::*;
pub use variance_swap::*;

pub mod parisian;
pub use parisian::*;
pub mod ctmc_parisian;
pub use ctmc_parisian::*;
pub mod discrete_div_timer;
pub use discrete_div_timer::*;

pub mod cash_dividend_european;
pub use cash_dividend_european::*;
pub mod dated_equity_decision;
pub use dated_equity_decision::*;
pub mod dated_heston_forward_start;
pub use dated_heston_forward_start::*;
pub mod dated_heston_cliquet;
pub use dated_heston_cliquet::*;
pub mod dated_heston_asian;
pub use dated_heston_asian::*;
pub mod dated_heston_arithmetic_asian;
pub use dated_heston_arithmetic_asian::*;
pub mod equity_decision_law;
pub use equity_decision_law::*;

pub mod qd_american;
pub use qd_american::*;
pub mod digital_american;
pub use digital_american::*;
pub mod analytic_barriers_ext;
pub use analytic_barriers_ext::*;
pub mod partial_lookback_margrabe;
pub use partial_lookback_margrabe::*;

pub mod dated_mountain;
pub use dated_mountain::*;
pub mod dated_mountain_value;
pub use dated_mountain_value::*;

pub mod dated_variance_swap;
pub use dated_variance_swap::*;
pub mod dated_quanto;
pub use dated_quanto::*;

pub mod dated_barrier_ext;
pub use dated_barrier_ext::*;
pub mod dated_lookback;
pub use dated_lookback::*;
pub mod spread_engines;
pub use spread_engines::*;

pub mod holder_extensible;
pub use holder_extensible::*;

pub mod dated_forward_quanto_vanilla;
pub use dated_forward_quanto_vanilla::*;

pub mod pairwise_var_and_outperformance;
pub use pairwise_var_and_outperformance::*;

pub mod accumulator_and_tarf;
pub use accumulator_and_tarf::*;

pub mod worstof_resettable_fva_and_autohedge;
pub use worstof_resettable_fva_and_autohedge::*;

pub mod lsc_dispersion_and_autocall;
pub use lsc_dispersion_and_autocall::*;

// Checked funding and dividend factors, with the original log carry when
// the factors are close enough for their ratio to lose significant digits.
fn discount_carry<T: ql_ad::Real>(
    funding: &ql_instruments::EquityDiscountCurve<T>,
    dividends: &ql_instruments::EquityDiscountCurve<T>,
    start: ql_time::Date,
    end: ql_time::Date,
) -> Result<(T, T, T), ql_instruments::DatedEquityMarketError> {
    let p = funding.relative_discount(start, end)?;
    let q = dividends.relative_discount(start, end)?;
    let growth = if (q.val() - p.val()).abs() <= 0.01 * p.val() {
        dividends.log_discount_change(start, end)? - funding.log_discount_change(start, end)?
    } else {
        ql_math::scaled_math::log_ratio(q, p)
    };
    Ok((p, q, growth))
}

fn forward_and_gap<T: ql_ad::Real>(spot: T, strike: T, growth: T) -> (T, T) {
    let forward = spot * growth.exp();
    let gap = if growth.val().abs() < 0.5 {
        spot.mul_add(growth.exp_m1(), spot - strike)
    } else {
        forward - strike
    };
    (forward, gap)
}

fn dated_vanilla<T: ql_ad::Real>(
    market: &ql_instruments::DatedEquityMarket<T>,
    start: ql_time::Date,
    end: ql_time::Date,
    spot: T,
    strike: T,
    discount: T,
    side: ql_instruments::OptionType,
) -> Result<T, ql_instruments::DatedEquityMarketError> {
    let (_, _, growth) = discount_carry(&market.risk_free, &market.carry, start, end)?;
    let variance = market.variance.variance_increment(start, end)?;
    Ok(vanilla_from_growth(
        spot, strike, growth, variance, discount, side,
    ))
}

fn vanilla_from_growth<T: ql_ad::Real>(
    spot: T,
    strike: T,
    growth: T,
    variance: T,
    discount: T,
    side: ql_instruments::OptionType,
) -> T {
    let (forward, gap) = forward_and_gap(spot, strike, growth);
    if variance.val() == 0. {
        return discount * lookback::intrinsic_payoff(gap, T::zero(), side);
    }
    ql_vol::black76_price_with_difference(
        forward,
        strike,
        gap,
        variance.sqrt(),
        T::one(),
        discount,
        side.is_call(),
    )
}

// Curves with linear day clocks have constant slopes up to their next
// knot. Other clocks can change slope on any date.
fn curve_cells<'a, const N: usize>(
    mut start: ql_time::Date,
    end: ql_time::Date,
    knots: [&'a [ql_time::Date]; N],
    linear_in_days: bool,
) -> impl Iterator<Item = (ql_time::Date, ql_time::Date)> + 'a {
    let mut remaining = knots.map(|dates| &dates[dates.partition_point(|d| *d <= start)..]);
    std::iter::from_fn(move || {
        if start >= end {
            return None;
        }
        let next = if linear_in_days {
            let next = remaining
                .iter()
                .filter_map(|s| s.first())
                .copied()
                .min()
                .unwrap_or(end)
                .min(end);
            for s in &mut remaining {
                if s.first() == Some(&next) {
                    *s = &s[1..];
                }
            }
            next
        } else {
            start.add_days(1)
        };
        let cell = (start, next);
        start = next;
        Some(cell)
    })
}

// For positive s = sqrt(sum(w_i * v_i²) / time), differentiate the root
// directly. Squaring tiny vols or normalizing their AD lanes can lose risk.
fn volatility_jet<T: ql_ad::Real>(v: &[T], w: &[f64], time: f64, s: f64) -> T {
    use ql_ad::ScaledJetCoeff as Coeff;
    let c = Coeff::from_f64;
    let denom = c(s) * time;
    let curvature = denom * denom * s;
    T::lift_jet2_fn(
        v,
        s,
        |i| c(w[i]) * v[i].val() / denom,
        |i, j| {
            // Cancel the diagonal's own square analytically.
            if i == j {
                let mut other = Coeff::ZERO;
                for (k, x) in v.iter().enumerate() {
                    if k != i {
                        other = other + c(w[i]) * w[k] * x.val() * x.val();
                    }
                }
                other / curvature
            } else {
                -c(w[i]) * w[j] * v[i].val() * v[j].val() / curvature
            }
        },
    )
}
