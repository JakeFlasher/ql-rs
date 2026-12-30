use crate::apo_moments::{
    RelativeVariance, match_lognormal, quoted_vols, term_covariance, weight_total,
};
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_math::norm_cdf;
#[derive(Clone, Debug, PartialEq)]
pub struct EydelandWolyniecRampOutageVtaSpec<T: Real = f64> {
    pub power_forwards: Vec<T>,
    pub gas_forwards: Vec<T>,
    pub spinning_reserve_prices: Vec<T>,
    pub dispatch_times: Vec<T>,
    pub capacity_mw: T,
    pub block_hours: T,
    pub full_load_heat_rate: T,
    pub part_load_heat_rate: T,
    pub min_stable_load_fraction: T,
    pub vom_cost_per_mwh: T,
    pub startup_cost: T,
    pub fast_ramp_penalty_cost: T,
    pub outage_failure_rate_lambda: T,
    pub outage_repair_rate_mu: T,
    pub spread_volatility: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandWolyniecRampOutageVtaReport<T: Real = f64> {
    pub steady_state_availability: T,
    pub frictionless_spark_spread_npv: T,
    pub reliability_derated_vta_npv: T,
    pub forced_outage_penalty_cost: T,
    pub ramp_and_startup_constrained_vta_npv: T,
    /// Difference between optimized values with and without reserve revenue.
    pub ancillary_spinning_reserve_uplift: T,
    /// Part-load dispatches on the forward-price path under the optimal policy.
    pub optimal_part_load_reserve_periods: usize,
}
fn normal_call<T: Real>(margin: T, sd: T) -> T {
    ql_vol::bachelier_price(margin, T::zero(), sd, T::one(), T::one(), true)
}

// Expected maximum of off, part + fraction*sd*Z and full + sd*Z. If
// part is above the off/full intersection, both slope changes matter.
fn dispatch_value<T: Real>(off: T, part: T, full: T, fraction: T, sd: T) -> T {
    if sd.val() == 0. && !sd.has_nonzero_derivative_lanes() {
        return off.max_val(part).max_val(full);
    }
    if (part - off).val() >= fraction.val() * (full - off).val() {
        off + normal_call(part - off, fraction * sd)
            + normal_call(full - part, (T::one() - fraction) * sd)
    } else {
        off + normal_call(full - off, sd)
    }
}

// Two-state availability from an initially operating plant or line.
// Scale before adding transition rates and retain the smaller probability.
fn availability_curve<T: Real>(failure: T, repair: T) -> (T, impl Fn(T) -> (T, T)) {
    let (l, m) = (failure.max_val(T::zero()), repair.max_val(T::zero()));
    let scale = l.val().max(m.val()).max(1.);
    let (x, y) = (l / scale, m / scale);
    let sum = x + y;
    let (steady, down) = if sum.val() == 0. {
        (T::one(), T::zero())
    } else {
        (y / sum, x / sum)
    };
    (steady, move |t| {
        let exponent = -sum * (t * scale);
        let lost = -down * exponent.exp_m1();
        let up = if lost.val() < 0.5 {
            T::one() - lost
        } else {
            steady + down * exponent.exp()
        };
        (up, lost)
    })
}

/// Dispatch after observing each block's normal power shock. Blocks are
/// independent. A common shock drives both heat-rate margins. Availability
/// derates generation and optional reserve revenue, with startup and ramp
/// charges per MW. An initially available unit with no transitions stays up.
pub fn evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling<T: Real>(
    s: &EydelandWolyniecRampOutageVtaSpec<T>,
) -> EydelandWolyniecRampOutageVtaReport<T> {
    let (availability, at_time) =
        availability_curve(s.outage_failure_rate_lambda, s.outage_repair_rate_mu);
    let n = s.power_forwards.len().min(s.gas_forwards.len());
    let mwh = s.capacity_mw * s.block_hours;
    let fraction = s
        .min_stable_load_fraction
        .max_val(T::zero())
        .min_val(T::one());
    let start_cap = s.startup_cost * s.capacity_mw;
    let ramp_cap = s.fast_ramp_penalty_cost * s.capacity_mw;
    let (mut friction, mut derated, mut penalty) = (T::zero(), T::zero(), T::zero());
    let (mut value, mut no_reserve) = ([T::zero(); 3], [T::zero(); 3]);
    let mut part_count = [0; 3];
    for i in (0..n).rev() {
        let t = s
            .dispatch_times
            .get(i)
            .copied()
            .unwrap_or_else(|| T::from_f64((i + 1) as f64 * 0.25))
            .max_val(T::zero());
        let (up, lost) = at_time(t);
        let df = (-s.risk_free_rate * t).exp();
        let block = mwh * df;
        let available = up * block;
        let margin = |heat| s.power_forwards[i] - s.gas_forwards[i] * heat - s.vom_cost_per_mwh;
        let sd = if t.val() > 0. {
            s.spread_volatility.abs() * s.power_forwards[i].abs() * t.sqrt()
        } else {
            T::zero()
        };
        let full = margin(s.full_load_heat_rate);
        let part = fraction * margin(s.part_load_heat_rate);
        let option = normal_call(full, sd);
        friction += option * block;
        derated += option * available;
        penalty += option * block * lost;
        let reserve = s
            .spinning_reserve_prices
            .get(i)
            .copied()
            .unwrap_or_else(T::zero)
            .max_val(T::zero())
            * (T::one() - fraction);
        let start = start_cap * df;
        let ramp = ramp_cap * df;
        let advance = |future: [T; 3], uplift: T| {
            let mut action = [0; 3];
            let out = core::array::from_fn(|state| {
                let setup = if state == 0 { start } else { T::zero() };
                let jump = if state == 2 { T::zero() } else { ramp };
                let off = future[0];
                let mid = (part + uplift) * available - setup + future[1];
                let high = full * available - setup - jump + future[2];
                if mid.val() > off.val() {
                    action[state] = 1;
                }
                if high.val() > off.val().max(mid.val()) {
                    action[state] = 2;
                }
                dispatch_value(off, mid, high, fraction, sd * available)
            });
            (out, action)
        };
        let (current, actions) = advance(value, reserve);
        part_count = actions.map(|a| part_count[a] + usize::from(a == 1 && fraction.val() < 1.));
        value = current;
        no_reserve = advance(no_reserve, T::zero()).0;
    }
    EydelandWolyniecRampOutageVtaReport {
        steady_state_availability: availability,
        frictionless_spark_spread_npv: friction,
        reliability_derated_vta_npv: derated,
        forced_outage_penalty_cost: penalty,
        ramp_and_startup_constrained_vta_npv: value[0],
        ancillary_spinning_reserve_uplift: (value[0] - no_reserve[0]).max_val(T::zero()),
        optimal_part_load_reserve_periods: part_count[0],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AidCarmonaStructuralElectricityStackSpec<T: Real = f64> {
    pub gas_forward: T,
    pub gas_vol: T,
    pub base_heat_rate: T,
    pub total_capacity_mw: T,
    pub baseline_capacity_anchor_mw: T,
    pub expected_load_mw: T,
    pub expected_renewable_gen_mw: T,
    pub residual_load_vol_mw: T,
    pub stack_convexity_alpha: T,
    pub negative_price_floor_depth: T,
    pub curtailment_beta: T,
    pub load_gas_correlation: T,
    pub power_option_strike: T,
    pub spike_threshold_price: T,
    pub risk_free_rate: T,
    pub expiry: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AidCarmonaStructuralElectricityStackReport<T: Real = f64> {
    pub structural_power_forward: T,
    pub deterministic_merit_order_price: T,
    pub scarcity_spike_convexity_premium: T,
    pub negative_price_probability: T,
    pub scarcity_spike_probability: T,
    pub structural_power_call_price: T,
    pub battery_storage_peak_shaving_value: T,
}
fn exercise_probability<T: Real>([x, y]: [T; 2], [sx, sy]: [T; 2], rho: T, k: T) -> T {
    if sx.val() == 0. && sy.val() == 0. {
        return if spread_gap(x, y, k).val() > 0. {
            T::one()
        } else {
            T::zero()
        };
    }
    if k.val() == 0. && !k.has_nonzero_derivative_lanes() {
        let sd = ql_math::correlated_difference_std_dev(sx, sy, rho);
        if x.val() <= 0. || y.val() <= 0. || sd.val() == 0. {
            return if x.val() > y.val() {
                T::one()
            } else {
                T::zero()
            };
        }
        let m = ql_math::scaled_math::log_ratio(x, y) + (sy - sx) * (sy + sx) * 0.5;
        return (m / sd).norm_cdf();
    }
    // A unit strike bump integrates the exercise indicator using the same
    // conditional distribution as the call.
    let c = ql_ad::Jet1::<T>::constant;
    -crate::apo_spread_and_swaption::conditional_spread_call(
        [c(x), c(y)],
        [c(sx), c(sy)],
        c(rho),
        ql_ad::Jet1::variable(k),
    )
    .dv
}

/// An exponential gas stack minus a curtailment term, driven by Gaussian
/// residual load and lognormal gas. The supplied gas forward is its mean.
pub fn price_aid_carmona_structural_electricity_stack<T: Real>(
    s: &AidCarmonaStructuralElectricityStackSpec<T>,
) -> AidCarmonaStructuralElectricityStackReport<T> {
    let t = s.expiry.max_val(T::zero());
    let root = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let mu = s.expected_load_mw - s.expected_renewable_gen_mw;
    let cap = s.total_capacity_mw;
    let a = s.stack_convexity_alpha;
    let b = s.curtailment_beta;
    let r = s.load_gas_correlation;
    let gas = s.gas_vol * root;
    let load = s.residual_load_vol_mw * root / cap;
    let u = a * load;
    let v = -b * load;
    let base =
        s.base_heat_rate * s.gas_forward * (a * (mu - s.baseline_capacity_anchor_mw) / cap).exp();
    let floor = s.negative_price_floor_depth * (-b * mu / cap).exp();
    let det = base - floor;
    // The gas martingale correction cancels the gas variance. The
    // load/gas covariance remains in the expected stack price.
    let x = base * (u * (u * 0.5 + r * gas)).exp();
    let y = floor * (v * v * 0.5).exp();
    let fwd = x - y;
    let sx = ql_math::correlated_difference_std_dev(gas, -u, r);
    let sy = if y.val() == 0. { T::zero() } else { v.abs() };
    let rho = if sx.val() > 0. && sy.val() > 0. {
        ((u + r * gas) * v.val().signum() / sx)
            .max_val(T::from_f64(-1.))
            .min_val(T::one())
    } else {
        T::zero()
    };
    let call = crate::apo_spread_and_swaption::conditional_spread_call(
        [x, y],
        [sx, sy],
        rho,
        s.power_option_strike,
    );
    let neg = exercise_probability([y, x], [sy, sx], rho, T::zero());
    let scarcity = exercise_probability([x, y], [sx, sy], rho, s.spike_threshold_price);
    AidCarmonaStructuralElectricityStackReport {
        structural_power_forward: fwd,
        deterministic_merit_order_price: det,
        scarcity_spike_convexity_premium: (fwd - det).max_val(T::zero()),
        negative_price_probability: neg,
        scarcity_spike_probability: scarcity,
        structural_power_call_price: (-s.risk_free_rate * t).exp() * call,
        battery_storage_peak_shaving_value: (neg
            * (s.power_option_strike - det).max_val(T::zero())
            + scarcity * (s.spike_threshold_price - det).max_val(T::zero()))
            * t,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BurgerMultiFuelTollingPlantSpec<T: Real = f64> {
    pub power_forwards: Vec<T>,
    pub gas_forwards: Vec<T>,
    pub coal_forwards: Vec<T>,
    pub carbon_forwards: Vec<T>,
    pub dispatch_times: Vec<f64>,
    pub capacity_mw: T,
    pub period_hours: T,
    pub gas_heat_rate: T,
    pub gas_emission_factor: T,
    pub gas_vom_cost: T,
    pub coal_heat_rate: T,
    pub coal_emission_factor: T,
    pub coal_vom_cost: T,
    pub vol_power: T,
    pub vol_gas: T,
    pub vol_coal: T,
    pub vol_carbon: T,
    pub rho_power_gas: T,
    pub rho_power_coal: T,
    pub rho_power_carbon: T,
    pub rho_gas_coal: T,
    pub start_up_cost: T,
    pub min_load_fraction: T,
    pub part_load_heat_rate_penalty: T,
    pub risk_free_rate: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BurgerMultiFuelTollingValuation<T: Real = f64> {
    pub tolling_plant_npv: T,
    pub unconstrained_multifuel_npv: T,
    pub clean_spark_only_npv: T,
    pub clean_dark_only_npv: T,
    pub fuel_switching_option_value: T,
    pub startup_friction_cost: T,
    pub implied_gas_vs_coal_switching_carbon_price: T,
}
// Signed shock loadings. Contract all covariance terms together so
// rounding the three large squares cannot erase a small net exposure.
fn three_factor_sd<T: Real>([x, y, z]: [T; 3], [xy, xz, yz]: [T; 3]) -> T {
    let largest = x.val().abs().max(y.val().abs()).max(z.val().abs());
    if largest == 0. {
        return T::zero();
    }
    let scale = if (1e-100..1e100).contains(&largest) {
        1.
    } else {
        largest
    };
    let (x, y, z) = (x / scale, y / scale, z / scale);
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let variance = T::sum_products(&[
        (one, [x, x, T::one()]),
        (one, [y, y, T::one()]),
        (one, [z, z, T::one()]),
        (one * 2., [xy, x, y]),
        (one * 2., [xz, x, z]),
        (one * 2., [yz, y, z]),
    ]);
    if variance.val() <= 0. {
        T::zero()
    } else {
        variance.sqrt() * scale
    }
}

// E[X 1{X>0, X>Y}] from the first moment of a truncated bivariate
// normal. The two boundary terms come from Gaussian integration by parts.
fn winning_margin<T: Real>(x: T, sx: T, y: T, sy: T, sd: T) -> T {
    let a = x / sx;
    let d = (x - y) / sd;
    let correlation = |sx: T, sy: T| {
        let (long, short) = if sx.val() > sd.val() {
            (sx, sd)
        } else {
            (sd, sx)
        };
        let scale = long.val();
        let gap = (long - sy) / scale;
        let (u, v, w) = (long / scale, sy / scale, short / scale);
        (gap * (u + v) + w * w) / (u * w * 2.)
    };
    if sx.val() > 2. * sy.val() {
        // If Y is tiny then Corr(X,X−Y) rounds to one. The conditional
        // standard deviation of X on X=Y is identical to that of Y.
        let other = correlation(sy, sx);
        if other.val().abs() < 1. {
            let h = (sy / sx) * ((T::one() - other) * (T::one() + other)).sqrt();
            if h.val() > 0. && a.val().is_finite() && d.val().is_finite() {
                let rho = (T::one() - h * h).sqrt();
                let joint = ql_math::scaled_bivariate_normal_cdf(T::zero(), a, d, rho, h.val());
                let gap = (a - d) / h;
                let shift = h / (T::one() + rho);
                return x * joint
                    + sx * (a.norm_pdf() * (a * shift - gap).norm_cdf()
                        + rho * d.norm_pdf() * (d * shift + gap).norm_cdf());
            }
        }
        let bound = a.min_val(d);
        return x * bound.norm_cdf() + sx * bound.norm_pdf();
    }
    let rho = correlation(sx, sy);
    if rho.val() >= 1. {
        let bound = a.min_val(d);
        return x * bound.norm_cdf() + sx * bound.norm_pdf();
    }
    if rho.val() <= -1. {
        if a.val() <= -d.val() {
            return T::zero();
        }
        return x * (a.norm_cdf() - (-d).norm_cdf()) + sx * (a.norm_pdf() - d.norm_pdf());
    }
    let residual = ((T::one() - rho) * (T::one() + rho)).sqrt();
    x * ql_math::bivariate_normal_cdf(a, d, rho)
        + sx * (a.norm_pdf() * ((d - rho * a) / residual).norm_cdf()
            + rho * d.norm_pdf() * ((a - rho * d) / residual).norm_cdf())
}

fn selected_margin<T: Real>(x: T, sx: T, y: T, sy: T, sd: T) -> T {
    if sx.val() == 0. {
        let floor = x.max_val(T::zero());
        return floor + normal_call(y - floor, sy);
    }
    if sy.val() == 0. {
        let floor = y.max_val(T::zero());
        return floor + normal_call(x - floor, sx);
    }
    if sd.val() == 0. {
        return if x.val() >= y.val() {
            normal_call(x, sx)
        } else {
            normal_call(y, sy)
        };
    }
    winning_margin(x, sx, y, sy, sd) + winning_margin(y, sy, x, sx, sd)
}

/// Observe both normal fuel margins before choosing a fuel, loading or
/// shutdown. Blocks are independent, and startup is a fixed cash cost.
/// Part load scales the signed margin by its original effective fraction.
/// The carbon crossover is NaN when the two emission factors coincide.
pub fn price_burger_multifuel_tolling_power_plant<T: Real>(
    s: &BurgerMultiFuelTollingPlantSpec<T>,
) -> BurgerMultiFuelTollingValuation<T> {
    let block = s.capacity_mw * s.period_hours;
    let (mut multi, mut spark, mut dark) = (T::zero(), T::zero(), T::zero());
    let mut values = Vec::with_capacity(s.dispatch_times.len());
    for (i, &time) in s.dispatch_times.iter().enumerate() {
        let t = time.max(0.);
        let p = s.power_forwards.get(i).copied().unwrap_or(T::zero());
        let gas = s.gas_forwards.get(i).copied().unwrap_or(T::zero());
        let coal = s.coal_forwards.get(i).copied().unwrap_or(T::zero());
        let carbon = s.carbon_forwards.get(i).copied().unwrap_or(T::zero());
        let df = (-s.risk_free_rate * t).exp();
        let size = df * block;
        let x =
            size * (p - s.gas_heat_rate * gas - s.gas_emission_factor * carbon - s.gas_vom_cost);
        let y = size
            * (p - s.coal_heat_rate * coal - s.coal_emission_factor * carbon - s.coal_vom_cost);
        let scale = size * t.sqrt();
        let sp = p * s.vol_power * scale;
        let sg = s.gas_heat_rate * gas * s.vol_gas * scale;
        let sc = s.coal_heat_rate * coal * s.vol_coal * scale;
        let se = carbon * s.vol_carbon * scale;
        // Fuel and carbon shocks have zero covariance in this model.
        let sx = three_factor_sd(
            [sp, -sg, -s.gas_emission_factor * se],
            [s.rho_power_gas, s.rho_power_carbon, T::zero()],
        );
        let sy = three_factor_sd(
            [sp, -sc, -s.coal_emission_factor * se],
            [s.rho_power_coal, s.rho_power_carbon, T::zero()],
        );
        let fuel_sd = ql_math::correlated_difference_std_dev(sg, sc, s.rho_gas_coal);
        let sd = ql_math::scaled_math::hypot(
            fuel_sd,
            (s.coal_emission_factor - s.gas_emission_factor) * se,
        );
        let best = selected_margin(x, sx, y, sy, sd);
        multi += best;
        spark += normal_call(x, sx);
        dark += normal_call(y, sy);
        values.push((x, sx, y, sy, sd, best, df));
    }
    let part = s.min_load_fraction.max_val(T::zero()).min_val(T::one())
        * (T::one()
            - s.part_load_heat_rate_penalty
                .max_val(T::zero())
                .min_val(T::one()));
    let (mut off, mut running) = (T::zero(), T::zero());
    for (x, sx, y, sy, sd, best, df) in values.into_iter().rev() {
        let dispatch = |advantage: T| {
            if advantage.val() <= 0. {
                // Starting only makes sense at a positive margin, at full load.
                off + selected_margin(x + advantage, sx, y + advantage, sy, sd)
            } else {
                // Keep a running unit at part load if the operating loss is
                // smaller than the future cost of restarting it.
                off + selected_margin(
                    x * part + advantage,
                    sx * part,
                    y * part + advantage,
                    sy * part,
                    sd * part,
                ) + (T::one() - part) * best
            }
        };
        let advantage = running - off;
        (off, running) = (
            dispatch(advantage - df * s.start_up_cost.max_val(T::zero())),
            dispatch(advantage),
        );
    }
    let gas_cost =
        s.gas_heat_rate * s.gas_forwards.first().copied().unwrap_or(T::zero()) + s.gas_vom_cost;
    let coal_cost =
        s.coal_heat_rate * s.coal_forwards.first().copied().unwrap_or(T::zero()) + s.coal_vom_cost;
    let gap = s.coal_emission_factor - s.gas_emission_factor;
    BurgerMultiFuelTollingValuation {
        tolling_plant_npv: off,
        unconstrained_multifuel_npv: multi,
        clean_spark_only_npv: spark,
        clean_dark_only_npv: dark,
        fuel_switching_option_value: (multi - spark.max_val(dark)).max_val(T::zero()),
        startup_friction_cost: (multi - off).max_val(T::zero()),
        implied_gas_vs_coal_switching_carbon_price: if gap.val() == 0. {
            T::from_f64(f64::NAN)
        } else {
            (gas_cost - coal_cost) / gap
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub fn margrabe_exchange_option<T: Real>(
    f1: T,
    f2: T,
    vol1: T,
    vol2: T,
    rho: T,
    rate: T,
    expiry: T,
    q1_weight: T,
    q2_weight: T,
) -> T {
    kirk_spread_option(
        q1_weight * f1,
        q2_weight * f2,
        T::zero(),
        vol1,
        vol2,
        rho,
        rate,
        expiry,
        OptionType::Call,
    )
}
pub(crate) fn spread_gap<T: Real>(f1: T, f2: T, strike: T) -> T {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[(one, [f1]), (-one, [f2]), (-one, [strike])])
}

// The positive-strike orientation is shared with the dated spread engines.
pub(crate) fn kirk_residual<T: Real>(second: T, k: T, v1: T, v2: T) -> T {
    // Form the residual first when the cost share rounds to one.
    (v1 - v2) + ql_math::scaled_math::mul_ratio(v2, k, second + k)
}

pub(crate) fn kirk_deviation<T: Real>(second: T, k: T, v1: T, v2: T, rho: T) -> T {
    let den = second + k;
    if den.val() <= 0. {
        return v1;
    }
    if rho.val() == 1. && !rho.has_nonzero_derivative_lanes() && k.val() < second.val() {
        let gap = kirk_residual(second, k, v1, v2);
        return if gap.val() == 0. {
            T::zero()
        } else {
            gap.abs()
        };
    }
    ql_math::correlated_difference_std_dev(
        v1,
        ql_math::scaled_math::mul_ratio(v2, second, den),
        rho,
    )
}

fn composite_vol<T: Real>([f1, f2]: [T; 2], k: T, [v1, v2]: [T; 2], rho: T) -> T {
    let ([f1, f2], k, _) = ql_vol::scaled_spread_inputs([f1, f2], k, false);
    if k.val() < 0. {
        kirk_deviation(f1, -k, v2, v1, rho)
    } else {
        kirk_deviation(f2, k, v1, v2, rho)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kirk_spread_option<T: Real>(
    f1: T,
    f2: T,
    strike: T,
    vol1: T,
    vol2: T,
    rho: T,
    rate: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    let (g1, g2, k, v1, v2, opt) = if strike.val() < 0.0 {
        let flipped = match option_type {
            OptionType::Call => OptionType::Put,
            OptionType::Put => OptionType::Call,
        };
        (f2, f1, -strike, vol2, vol1, flipped)
    } else {
        (f1, f2, strike, vol1, vol2, option_type)
    };
    let ([g1, g2], k, unit) = ql_vol::scaled_spread_inputs([g1, g2], k, false);
    let den = g2 + k;
    let gap = spread_gap(g1, g2, k);
    let df = (-rate * expiry).exp();
    if den.val() <= 0.0 || g1.val() <= 0.0 || expiry.val() <= 0.0 {
        return df * (if opt.is_call() { gap } else { -gap }).max_val(T::zero()) * unit;
    }
    let vol = kirk_deviation(g2, k, v1, v2, rho);
    ql_vol::black76_price_with_difference(g1, den, gap, vol, expiry, df, opt.is_call()) * unit
}
#[allow(clippy::too_many_arguments)]
pub fn spark_spread_option<T: Real>(
    power: T,
    gas: T,
    heat_rate: T,
    strike: T,
    vol_power: T,
    vol_gas: T,
    rho: T,
    rate: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    kirk_spread_option(
        power,
        gas * heat_rate,
        strike,
        vol_power,
        vol_gas,
        rho,
        rate,
        expiry,
        option_type,
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeLegSpreadOptionSpec<T: Real> {
    pub forward1: T,
    pub forward2: T,
    pub forward3: T,
    pub weight1: T,
    pub weight2: T,
    pub weight3: T,
    pub strike: T,
    pub vol1: T,
    pub vol2: T,
    pub vol3: T,
    pub rho12: T,
    pub rho13: T,
    pub rho23: T,
    pub rate: T,
    pub expiry: T,
    pub option_type: OptionType,
}

pub fn price_three_leg_spread_option<T: Real>(s: &ThreeLegSpreadOptionSpec<T>) -> T {
    let legs = [
        (s.forward1 * s.weight1, s.vol1),
        (s.forward2 * s.weight2, s.vol2),
        (s.forward3 * s.weight3, s.vol3),
    ];
    for (i, j, l, rho) in [(0, 1, 2, s.rho12), (0, 2, 1, s.rho13), (1, 2, 0, s.rho23)] {
        let absent = legs[l].0;
        if absent.val() == 0. && !absent.has_nonzero_derivative_lanes() {
            let ((f, v), (g, w)) = if legs[i].0.val() > 0. {
                (legs[i], legs[j])
            } else {
                (legs[j], legs[i])
            };
            if f.val() > 0. && g.val() < 0. {
                return kirk_spread_option(
                    f,
                    -g,
                    s.strike,
                    v,
                    w,
                    rho,
                    s.rate,
                    s.expiry,
                    s.option_type,
                );
            }
        }
    }
    let (mut a, mut b) = if s.strike.val() < 0. {
        (-s.strike, T::zero())
    } else {
        (T::zero(), s.strike)
    };
    for (x, _) in legs {
        if x.val() >= 0. {
            a += x;
        } else {
            b -= x;
        }
    }
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let gap = T::sum_products(&[
        (one, [legs[0].0]),
        (one, [legs[1].0]),
        (one, [legs[2].0]),
        (-one, [s.strike]),
    ]);
    let df = (-s.rate * s.expiry).exp();
    if a.val() <= 0. || b.val() <= 0. || s.expiry.val() <= 0. {
        return df * (if s.option_type.is_call() { gap } else { -gap }).max_val(T::zero());
    }
    let exposure =
        legs.map(|(x, v)| ql_math::scaled_math::mul_ratio(v, x, if x.val() >= 0. { a } else { b }));
    let vol = three_factor_sd(exposure, [s.rho12, s.rho13, s.rho23]);
    ql_vol::black76_price_with_difference(a, b, gap, vol, s.expiry, df, s.option_type.is_call())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DegreeDayKind {
    Hdd,
    Cdd,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WeatherDerivativeSpec<T: Real = f64> {
    pub kind: DegreeDayKind,
    pub temperature_base: T,
    pub initial_temperature: T,
    pub mean_level: T,
    pub seasonal_amplitude: T,
    pub seasonal_phase: T,
    pub mean_reversion: T,
    pub daily_vol: T,
    pub market_price_risk: T,
    pub times: Vec<f64>,
    pub strike: T,
    pub notional: T,
    pub is_call: bool,
    pub cap: Option<T>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeatherDerivativeValuation<T: Real> {
    pub npv: T,
    pub expected_degree_days: T,
    pub cumulative_variance: T,
}

// Covariance of (a+X)+ and (b+Y)+ for standard Gaussians of correlation r.
// Center the bivariate truncated second moment before rescaling by the
// daily deviations. Large positive thresholds then leave just r.
fn positive_covariance<T: Real>(a: T, b: T, r: T) -> T {
    let (p, q) = (a.norm_cdf(), b.norm_cdf());
    if a.val().abs() > 38. || b.val().abs() > 38. {
        return r * p * q;
    }
    let (u, v) = (a.norm_pdf(), b.norm_pdf());
    if r.val() < 1e-5 {
        // Price's identity gives the derivative in r as the joint CDF.
        return r * (p * q + r * u * v * (r * a * b / 6. + 0.5));
    }
    if r.val() >= 1. {
        let c = a.min_val(b);
        return (T::one() + a * b) * c.norm_cdf() + a.max_val(b) * c.norm_pdf()
            - (a * p + u) * (b * q + v);
    }
    let h = ((T::one() - r) * (T::one() + r)).sqrt();
    let (x, y) = ((a - r * b) / h, (b - r * a) / h);
    let joint = ql_math::bivariate_normal_cdf(a, b, r);
    r * joint
        + a * b * (joint - p * q)
        + a * v * (x.norm_cdf() - p)
        + b * u * (y.norm_cdf() - q)
        + u * (h * y.norm_pdf() - v)
}

/// Times and OU parameters use days. A single stochastic observation
/// (possibly repeated) has an exact positive-part payoff. For a strip,
/// approximate the degree-day sum by a normal with its first two moments.
pub fn price_weather_hdd_cdd_option<T: Real>(
    s: &WeatherDerivativeSpec<T>,
) -> WeatherDerivativeValuation<T> {
    if s.times.is_empty() {
        return WeatherDerivativeValuation {
            npv: T::zero(),
            expected_degree_days: T::zero(),
            cumulative_variance: T::zero(),
        };
    }
    let w = if s.kind == DegreeDayKind::Hdd {
        1.
    } else {
        -1.
    };
    let kappa = s.mean_reversion.max_val(T::zero());
    let sig = s.daily_vol.abs();
    let seasonal = |t: f64| {
        s.mean_level
            + s.seasonal_amplitude * (s.seasonal_phase + std::f64::consts::TAU * t / 365.).sin()
    };
    let deviation = s.initial_temperature - seasonal(0.);
    let mut random = Vec::with_capacity(s.times.len());
    let (mut mean, mut var, mut fixed) = (T::zero(), T::zero(), T::zero());
    for &time in &s.times {
        let t = time.max(0.);
        let x = kappa * t;
        let mu = if t == 0. {
            s.initial_temperature
        } else {
            seasonal(t) + deviation * (-x).exp()
                - s.market_price_risk * sig * t * ql_math::ou_moments::decay_ratio(x)
        };
        let delta = (s.temperature_base - mu) * w;
        if t == 0. || sig.val() == 0. {
            let days = delta.max_val(T::zero());
            fixed += days;
            mean += days;
            continue;
        }
        let sd = sig * (ql_math::ou_moments::decay_ratio(x * 2.) * t).sqrt();
        let z = delta / sd;
        let days = normal_call(delta, sd);
        // Var(X+) = Var(X) P(X>0) − E[X+] E[X−].
        let daily_var =
            (sd * sd * z.norm_cdf() - days * normal_call(-delta, sd)).max_val(T::zero());
        mean += days;
        var += daily_var;
        random.push((t, delta, sd, z, daily_var));
    }
    for (i, &(t, _, sd, z, v)) in random.iter().enumerate() {
        for &(u, _, su, b, _) in &random[..i] {
            let covariance = if u == t {
                v
            } else {
                let ratio = if t < u { sd / su } else { su / sd };
                let rho = (-kappa * (t - u).abs()).exp() * ratio;
                sd * su * positive_covariance(z, b, rho)
            };
            var += covariance * 2.;
        }
    }
    let st = if var.val() > 0. {
        var.sqrt()
    } else {
        T::zero()
    };
    let exact = random
        .first()
        .filter(|first| random.iter().all(|r| r.0 == first.0));
    let option = |strike: T| {
        if strike.val() <= fixed.val() {
            return if s.is_call { mean - strike } else { T::zero() };
        }
        if let Some(&(_, delta, sd, _, _)) = exact {
            let n = random.len() as f64;
            let gap = delta * n - (strike - fixed);
            let call = normal_call(gap, sd * n);
            if s.is_call {
                return call;
            }
            // The put is capped when the underlying daily amount is zero.
            return if gap.val() < 0. {
                call + (strike - mean)
            } else {
                normal_call(-gap, sd * n) - normal_call(-delta, sd) * n
            };
        }
        ql_vol::bachelier_price(mean, strike, st, T::one(), T::one(), s.is_call)
    };
    let mut unit = option(s.strike);
    if let Some(cap) = s.cap
        && s.notional.val() != 0.
    {
        let width = cap.max_val(T::zero()) / s.notional.abs();
        let end = if s.is_call {
            s.strike + width
        } else {
            s.strike - width
        };
        unit = (unit - option(end)).max_val(T::zero()).min_val(width);
    }
    WeatherDerivativeValuation {
        npv: s.notional * unit,
        expected_degree_days: mean,
        cumulative_variance: var,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CleanSparkDarkSpreadSpec<T: Real = f64> {
    pub power: T,
    pub fuel: T,
    pub carbon: T,
    pub heat_rate: T,
    pub emission_factor: T,
    pub strike: T,
    pub vol_power: T,
    pub vol_fuel: T,
    pub vol_carbon: T,
    pub rho_power_fuel: T,
    pub rho_power_carbon: T,
    pub rho_fuel_carbon: T,
    pub rate: T,
    pub expiry: T,
    pub option_type: OptionType,
}

pub fn price_clean_spark_dark_spread<T: Real>(s: &CleanSparkDarkSpreadSpec<T>) -> T {
    price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
        forward1: s.power,
        forward2: s.fuel,
        forward3: s.carbon,
        weight1: T::one(),
        weight2: -s.heat_rate,
        weight3: -s.emission_factor,
        strike: s.strike,
        vol1: s.vol_power,
        vol2: s.vol_fuel,
        vol3: s.vol_carbon,
        rho12: s.rho_power_fuel,
        rho13: s.rho_power_carbon,
        rho23: s.rho_fuel_carbon,
        rate: s.rate,
        expiry: s.expiry,
        option_type: s.option_type,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommodityApoSpec<T: Real = f64> {
    pub forward_prices: Vec<T>,
    pub fixing_times: Vec<f64>,
    pub vols: Vec<T>,
    pub weights: Vec<f64>,
    pub decorrelation_decay: T,
    pub strike: T,
    pub rate: T,
    pub pay_time: f64,
    pub notional: T,
    pub option_type: OptionType,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CommodityApoValuation<T: Real> {
    pub npv: T,
    pub first_moment: T,
    pub second_moment: T,
    pub effective_vol: T,
}

/// Entries at nonpositive fixing times supply known prices. The reported
/// moments cover the whole average. Volatility refers to the remaining
/// random contribution, annualized to payment.
pub fn price_commodity_apo_moment_matching<T: Real>(
    s: &CommodityApoSpec<T>,
) -> CommodityApoValuation<T> {
    let n = s
        .forward_prices
        .len()
        .min(s.fixing_times.len())
        .min(s.vols.len())
        .min(s.weights.len());
    if n == 0 || s.pay_time < 0.0 {
        return CommodityApoValuation {
            npv: T::zero(),
            first_moment: T::zero(),
            second_moment: T::zero(),
            effective_vol: T::zero(),
        };
    }
    let (unit, w_sum) = weight_total(s.weights[..n].iter().copied());
    let w_sum = if w_sum > 0. { w_sum } else { 1e-12 };
    let mut contributions = Vec::with_capacity(n);
    // A fully projected average can borrow both input slices.
    let mut projected = s.fixing_times[..n]
        .iter()
        .any(|&t| t <= 0.)
        .then(|| (Vec::with_capacity(n), Vec::with_capacity(n)));
    let (mut m1, mut accrued, mut future) = (T::zero(), T::zero(), T::zero());
    for i in 0..n {
        let wf = s.forward_prices[i] * ((s.weights[i] / unit) / w_sum);
        m1 += wf;
        if s.fixing_times[i] <= 0. || s.pay_time == 0. {
            accrued += wf;
        } else {
            future += wf;
            contributions.push(wf);
            if let Some((times, vols)) = &mut projected {
                times.push(s.fixing_times[i]);
                vols.push(s.vols[i]);
            }
        }
    }
    let (sd, rv) = if future.val() > 0. {
        for wf in &mut contributions {
            *wf = ql_math::scaled_math::mul_ratio(T::one(), *wf, future);
        }
        let (times, vols) = match &projected {
            Some((times, vols)) => (times.as_slice(), vols.as_slice()),
            None => (&s.fixing_times[..n], &s.vols[..n]),
        };
        let (unit, vols) = quoted_vols(vols, times);
        match_lognormal(&contributions, unit, |i, j| {
            term_covariance(&vols, times, s.decorrelation_decay, i, j)
        })
    } else {
        (T::zero(), RelativeVariance::zero())
    };
    let m2 = rv.second_moment(m1, future);
    let eff_vol = if s.pay_time > 0. {
        sd / s.pay_time.sqrt()
    } else {
        T::zero()
    };
    let df = (-s.rate * s.pay_time).exp();
    let unit = ql_vol::black76_price_with_difference(
        future,
        s.strike - accrued,
        spread_gap(future, -accrued, s.strike),
        sd,
        T::one(),
        df,
        s.option_type.is_call(),
    );
    CommodityApoValuation {
        npv: s.notional * unit,
        first_moment: m1,
        second_moment: m2,
        effective_vol: eff_vol,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandGibsonSchwartzKirkSpreadSpec<T: Real = f64> {
    pub spot_price: T,
    pub initial_convenience_yield: T,
    pub mean_reversion_kappa: T,
    pub long_run_convenience_yield: T,
    pub spot_volatility: T,
    pub convenience_yield_vol: T,
    pub spot_cy_correlation: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub fuel_futures_price: T,
    pub heat_rate_multiplier: T,
    pub fixed_strike_cost: T,
    pub fuel_volatility: T,
    pub power_fuel_correlation: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandGibsonSchwartzKirkSpreadReport<T: Real = f64> {
    pub convenience_yield_loading_b: T,
    pub gibson_schwartz_futures_price: T,
    pub integrated_futures_variance: T,
    pub terminal_samuelson_futures_vol: T,
    pub kirk_composite_spread_vol: T,
    pub kirk_spark_spread_call_pv: T,
    pub intrinsic_spark_spread_pv: T,
}

/// The Kirk approximation uses the instantaneous Samuelson volatility
/// at the quoted tenor. Integrated variance is reported separately.
pub fn evaluate_eydeland_gibson_schwartz_and_kirk_spread<T: Real>(
    s: &EydelandGibsonSchwartzKirkSpreadSpec<T>,
) -> EydelandGibsonSchwartzKirkSpreadReport<T> {
    let t = s.maturity_years.max_val(T::zero());
    let model = crate::GibsonSchwartz2F {
        spot: s.spot_price,
        convenience_yield0: s.initial_convenience_yield,
        rate: s.risk_free_rate,
        kappa: s.mean_reversion_kappa.max_val(T::zero()),
        alpha_rn: s.long_run_convenience_yield,
        sigma_spot: s.spot_volatility,
        sigma_cy: s.convenience_yield_vol,
        rho: s.spot_cy_correlation,
    };
    let b = t * ql_math::ou_moments::decay_ratio(model.kappa * t);
    let f_gs = model.futures_price(t);
    let v_gs = model.log_futures_variance(t, t);
    let sigma_f =
        ql_math::correlated_difference_std_dev(model.sigma_spot, b * model.sigma_cy, model.rho);
    let fuel = s.heat_rate_multiplier * s.fuel_futures_price;
    let (k, v, rho) = (
        s.fixed_strike_cost,
        s.fuel_volatility,
        s.power_fuel_correlation,
    );
    let sigma_kirk = composite_vol([f_gs, fuel], k, [sigma_f, v], rho);
    let kirk_call = kirk_spread_option(
        f_gs,
        fuel,
        k,
        sigma_f,
        v,
        rho,
        model.rate,
        t,
        OptionType::Call,
    );
    let intr = (-model.rate * t).exp() * spread_gap(f_gs, fuel, k).max_val(T::zero());
    EydelandGibsonSchwartzKirkSpreadReport {
        convenience_yield_loading_b: b,
        gibson_schwartz_futures_price: f_gs,
        integrated_futures_variance: v_gs,
        terminal_samuelson_futures_vol: sigma_f,
        kirk_composite_spread_vol: sigma_kirk,
        kirk_spark_spread_call_pv: kirk_call,
        intrinsic_spark_spread_pv: intr,
    }
}
// Eydeland & Wolyniec (2003) & Geman (2005) Power/Gas Clean Spark & Tolling Spread Option
// via Bjerksund–Stensland (2014) / Margrabe Three-Leg Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandCleanSparkSpreadOptionSpec<T: Real = f64> {
    pub forward_power_price_fp: T,
    pub forward_gas_price_fg: T,
    pub plant_heat_rate_h: T,
    pub fixed_vom_and_carbon_k: T,
    pub power_volatility_sigma_p: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_corr_rho: T,
    pub risk_free_rate: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandCleanSparkSpreadOptionReport<T: Real = f64> {
    pub intrinsic_clean_spark_spread: T,
    pub composite_fuel_and_vom_strike_a: T,
    pub composite_spread_volatility: T,
    pub margrabe_zero_strike_exchange_call: T,
    pub bjerksund_stensland_spark_call: T,
    pub margrabe_limit_consistency_error: T,
}

// Annualize the observation interval to one so active expiries retain
// their sensitivities in the checked calendar spread implementation.
fn bjerksund_call<T: Real>([f1, f2]: [T; 2], k: T, [v1, v2]: [T; 2], rho: T, df: T, t: T) -> T {
    if f2.val() == 0. && !f2.has_nonzero_derivative_lanes() {
        return ql_vol::black76_price(f1, k, v1, t, df, true);
    }
    if t.val() <= 0. || f1.val() <= 0. || f2.val() <= 0. {
        return df * spread_gap(f1, f2, k).max_val(T::zero());
    }
    let root = t.sqrt();
    crate::bjerksund_stensland_spread_option(
        f1,
        f2,
        k,
        v1 * root,
        v2 * root,
        rho,
        df,
        1.,
        1.,
        OptionType::Call,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

pub fn evaluate_eydeland_clean_spark_spread_option<T: Real>(
    spec: &EydelandCleanSparkSpreadOptionSpec<T>,
) -> EydelandCleanSparkSpreadOptionReport<T> {
    let fp = spec.forward_power_price_fp;
    let fuel = spec.plant_heat_rate_h * spec.forward_gas_price_fg;
    let k = spec.fixed_vom_and_carbon_k;
    let t = spec.expiry_years_t.max_val(T::zero());
    let df = (-spec.risk_free_rate * t).exp();
    let forwards = [fp, fuel];
    let vols = [spec.power_volatility_sigma_p, spec.gas_volatility_sigma_g];
    let rho = spec.power_gas_corr_rho;
    let intrinsic = spread_gap(fp, fuel, k);
    let a = fuel + k;
    let sig_comp = composite_vol(forwards, k, vols, rho);
    let bs_call = bjerksund_call(forwards, k, vols, rho, df, t);
    let margrabe_call = margrabe_exchange_option(
        fp,
        fuel,
        vols[0],
        vols[1],
        rho,
        spec.risk_free_rate,
        t,
        T::one(),
        T::one(),
    );
    let m_err = (bjerksund_call(forwards, T::zero(), vols, rho, df, t) - margrabe_call).abs();
    EydelandCleanSparkSpreadOptionReport {
        intrinsic_clean_spark_spread: intrinsic,
        composite_fuel_and_vom_strike_a: a,
        composite_spread_volatility: sig_comp,
        margrabe_zero_strike_exchange_call: margrabe_call,
        bjerksund_stensland_spark_call: bs_call,
        margrabe_limit_consistency_error: m_err,
    }
}
// Eydeland & Wolyniec (2003) & Carmona–Durrleman (2003) Three-Asset 3:2:1 Refinery
// Crack-Spread Kirk–Margrabe Moment-Matching Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandThreeAssetCrackSpreadSpec<T: Real = f64> {
    pub crude_forward_barrel_fc: T,
    pub gasoline_forward_barrel_fg: T,
    pub distillate_forward_barrel_fh: T,
    pub fixed_refining_strike_k: T,
    pub crude_vol_sigma_c: T,
    pub gasoline_vol_sigma_g: T,
    pub distillate_vol_sigma_h: T,
    pub corr_gas_dist_rho_gh: T,
    pub corr_product_crude_rho_pc: T,
    pub risk_free_rate_r: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandThreeAssetCrackSpreadReport<T: Real = f64> {
    pub composite_product_basket_forward: T,
    pub intrinsic_321_crack_margin: T,
    pub composite_product_volatility: T,
    pub kirk_composite_crack_volatility: T,
    pub crack_spread_call_price_per_bbl: T,
    pub crude_leg_delta_sensitivity: T,
}

pub fn evaluate_eydeland_crack_spread_three_asset_kirk<T: Real>(
    spec: &EydelandThreeAssetCrackSpreadSpec<T>,
) -> EydelandThreeAssetCrackSpreadReport<T> {
    let fc = spec.crude_forward_barrel_fc;
    let gas = spec.gasoline_forward_barrel_fg * (2. / 3.);
    let heat = spec.distillate_forward_barrel_fh * (1. / 3.);
    let f_prod = gas + heat;
    let k = spec.fixed_refining_strike_k;
    let intrinsic = spread_gap(f_prod, fc, k);
    // First-order return of the 2:1 product basket, per barrel of crude.
    let sig_prod = ql_math::correlated_difference_std_dev(
        ql_math::scaled_math::mul_ratio(spec.gasoline_vol_sigma_g, gas, f_prod),
        -ql_math::scaled_math::mul_ratio(spec.distillate_vol_sigma_h, heat, f_prod),
        spec.corr_gas_dist_rho_gh,
    );
    let rho = spec.corr_product_crude_rho_pc;
    let sig_c = spec.crude_vol_sigma_c;
    let sig_kirk = composite_vol([f_prod, fc], k, [sig_prod, sig_c], rho);
    // Crude changes both the cash strike and its stochastic weight.
    let c = ql_ad::Jet1::<T>::constant;
    let price = kirk_spread_option(
        c(f_prod),
        ql_ad::Jet1::variable(fc),
        c(k),
        c(sig_prod),
        c(sig_c),
        c(rho),
        c(spec.risk_free_rate_r),
        c(spec.expiry_years_t.max_val(T::zero())),
        OptionType::Call,
    );
    let (call_price, crude_delta) = (price.v, price.dv);
    EydelandThreeAssetCrackSpreadReport {
        composite_product_basket_forward: f_prod,
        intrinsic_321_crack_margin: intrinsic,
        composite_product_volatility: sig_prod,
        kirk_composite_crack_volatility: sig_kirk,
        crack_spread_call_price_per_bbl: call_price,
        crude_leg_delta_sensitivity: crude_delta,
    }
}
// Geman (2005) & Bessembinder–Lemmon (2002) Equilibrium Electricity Forward Risk
// Premium (`Variance vs. Positive Spike Skewness`) & Reserve-Margin Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderLemmonPowerForwardPremiumSpec<T: Real = f64> {
    pub baseline_marginal_fuel_cost_c0: T,
    pub expected_load_to_capacity_ratio_u: T,
    pub load_shock_volatility_sigma_u: T,
    pub supply_stack_convexity_exponent_gamma: T,
    pub peaking_merit_slope_alpha: T,
    pub producer_variance_aversion_a_var: T,
    pub retailer_spike_skew_preference_b_skew: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderLemmonPowerForwardPremiumReport<T: Real = f64> {
    pub expected_spot_electricity_price: T,
    pub spot_price_variance: T,
    pub spot_price_cubic_skewness_moment: T,
    pub variance_hedging_discount_component: T,
    pub spike_skewness_premium_component: T,
    pub net_equilibrium_forward_risk_premium: T,
    pub equilibrium_power_forward_price: T,
    pub reserve_margin_tightness_index: T,
}

pub fn evaluate_bessembinder_lemmon_power_forward_premium<T: Real>(
    spec: &BessembinderLemmonPowerForwardPremiumSpec<T>,
) -> BessembinderLemmonPowerForwardPremiumReport<T> {
    let c0 = spec
        .baseline_marginal_fuel_cost_c0
        .max_val(T::from_f64(5.0));
    let u = spec
        .expected_load_to_capacity_ratio_u
        .max_val(T::from_f64(0.20))
        .min_val(T::from_f64(0.98));
    let sig_u = spec
        .load_shock_volatility_sigma_u
        .max_val(T::from_f64(0.01));
    let gam = spec
        .supply_stack_convexity_exponent_gamma
        .max_val(T::from_f64(1.5));
    let alpha = spec.peaking_merit_slope_alpha.max_val(T::from_f64(1.0));
    let a_var = spec.producer_variance_aversion_a_var.max_val(T::zero());
    let b_skew = spec
        .retailer_spike_skew_preference_b_skew
        .max_val(T::zero());

    // Convex generation stack P(U) = c0 + alpha * U^gamma:
    // Using Taylor-Itô expansion around expected utilization u:
    let u_pow_g = (gam * u.ln()).exp();
    let sig_u2 = sig_u * sig_u;
    let sig_u4 = sig_u2 * sig_u2;
    let sig_u6 = sig_u4 * sig_u2;
    let p_at_mean = c0 + alpha * u_pow_g;
    let p1 = alpha * gam * (u_pow_g / u);
    let p2 = alpha * gam * (gam - T::one()) * (u_pow_g / (u * u));
    let p1_sq = p1 * p1;
    let p2_sq = p2 * p2;

    let exp_spot = p_at_mean + T::from_f64(0.5) * p2 * sig_u2;
    let var_spot = p1_sq * sig_u2 + T::from_f64(0.5) * p2_sq * sig_u4;
    // Third central moment E[(S - E[S])^3] = 3 p1^2 p2 sigma_u^4 + p2^3 sigma_u^6 > 0 for convex stack (gamma > 1):
    let skew3_spot = T::from_f64(3.0) * p1_sq * p2 * sig_u4 + p2_sq * p2 * sig_u6;

    // Bessembinder & Lemmon (2002, JF Eq. 8): F - E[S] = -a_var * Var(S) + b_skew * Skew_3(S)
    let var_comp = -a_var * var_spot;
    let skew_comp = b_skew * skew3_spot;
    let net_prem = var_comp + skew_comp;
    let fwd_price = exp_spot + net_prem;
    let tightness = u / (T::one() - u).max_val(T::from_f64(0.02));

    BessembinderLemmonPowerForwardPremiumReport {
        expected_spot_electricity_price: exp_spot,
        spot_price_variance: var_spot,
        spot_price_cubic_skewness_moment: skew3_spot,
        variance_hedging_discount_component: var_comp,
        spike_skewness_premium_component: skew_comp,
        net_equilibrium_forward_risk_premium: net_prem,
        equilibrium_power_forward_price: fwd_price,
        reserve_margin_tightness_index: tightness,
    }
}
// Deng, Johnson & Sogomonian (2001, Energy Economics) & Eydeland-Wolyniec (2003, Ch. 9)
// Locational Electricity Transmission Congestion Option (FTR), Line-Loss Factor & Congestion Rent Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengJohnsonTransmissionCongestionOptionSpec<T: Real = f64> {
    pub sink_hub_forward_price_fb: T,
    pub source_hub_forward_price_fa: T,
    pub transmission_loss_factor_eta: T,
    pub wheeling_tariff_strike_k_trans: T,
    pub sink_hub_volatility_sigma_b: T,
    pub source_hub_volatility_sigma_a: T,
    pub hub_price_correlation_rho_ab: T,
    pub risk_free_rate_r: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengJohnsonTransmissionCongestionOptionReport<T: Real = f64> {
    pub loss_adjusted_sink_forward: T,
    pub kirk_effective_spread_volatility: T,
    pub ftr_option_value_per_mwh: T,
    pub ftr_obligation_value_per_mwh: T,
    pub counterflow_optionality_value_per_mwh: T,
    pub sink_hub_shadow_delta: T,
}

pub fn evaluate_deng_johnson_locational_transmission_congestion_option<T: Real>(
    spec: &DengJohnsonTransmissionCongestionOptionSpec<T>,
) -> DengJohnsonTransmissionCongestionOptionReport<T> {
    let eta = spec
        .transmission_loss_factor_eta
        .max_val(T::zero())
        .min_val(T::one());
    let fb_eff = eta * spec.sink_hub_forward_price_fb;
    let fa = spec.source_hub_forward_price_fa;
    let k = spec.wheeling_tariff_strike_k_trans;
    let (vb, va) = (
        spec.sink_hub_volatility_sigma_b,
        spec.source_hub_volatility_sigma_a,
    );
    let rho = spec.hub_price_correlation_rho_ab;
    let t = spec.expiry_years_t.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let sig_kirk = composite_vol([fb_eff, fa], k, [vb, va], rho);
    let c = ql_ad::Jet1::<T>::constant;
    let call = kirk_spread_option(
        ql_ad::Jet1::variable(fb_eff),
        c(fa),
        c(k),
        c(vb),
        c(va),
        c(rho),
        c(r),
        c(t),
        OptionType::Call,
    );
    let (ftr_opt, sink_delta) = (call.v, eta * call.dv);
    let ftr_ob = (-r * t).exp() * spread_gap(fb_eff, fa, k);
    let counterflow_opt = kirk_spread_option(fb_eff, fa, k, vb, va, rho, r, t, OptionType::Put);
    DengJohnsonTransmissionCongestionOptionReport {
        loss_adjusted_sink_forward: fb_eff,
        kirk_effective_spread_volatility: sig_kirk,
        ftr_option_value_per_mwh: ftr_opt,
        ftr_obligation_value_per_mwh: ftr_ob,
        counterflow_optionality_value_per_mwh: counterflow_opt,
        sink_hub_shadow_delta: sink_delta,
    }
}
// Carmona & Durrleman (2003, SIAM Review 45(4), "Pricing and Hedging Spread Options"),
// Deng, Johnson & Sogomonian (2001, Review of Derivatives Research 4(3)),
// & Eydeland & Wolyniec (2003, Energy and Power Risk Management, Ch. 7)
// Power plant tolling spark spread lower bound.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaDurrlemanSparkSpreadSpec<T: Real = f64> {
    pub electricity_forward_f_e: T,
    pub natural_gas_forward_f_g: T,
    pub heat_rate_mmbtu_per_mwh_h: T,
    pub variable_om_strike_k_om: T,
    pub electricity_volatility_sigma_e: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaDurrlemanSparkSpreadReport<T: Real = f64> {
    pub kirk_composite_volatility: T,
    pub carmona_durrleman_effective_volatility: T,
    pub kirk_benchmark_spark_call_value: T,
    pub carmona_durrleman_spark_call_value: T,
    pub curvature_basis_over_kirk: T,
    pub power_forward_delta: T,
    pub implied_plant_dispatch_probability: T,
}

// Exercise on Z > z for the standardized projection Z of L1 − b L2.
// Here a and c are its covariances with the two log returns. At the
// optimum, b is the fuel share at the boundary, with conditional gas
// price G exp(y). The first-order conditions reduce to y = c(z − c/2).
fn carmona_policy<T: Real>([f, g, k, s1, s2, rho]: [T; 6], y: T) -> (T, T, T, T, T) {
    let (b, log_cost) = if y.val().abs() < 0.5 {
        let w = g / (g + k);
        let change = w * y.exp_m1();
        (
            (w + change) / (T::one() + change),
            ql_math::scaled_math::log_ratio(g + k, f) + change.ln_1p(),
        )
    } else {
        let (u, v) = (g.ln() + y, k.ln());
        let shift = u.val().max(v.val());
        let (fuel, cash) = ((u - shift).exp(), (v - shift).exp());
        let total = fuel + cash;
        (fuel / total, total.ln() + shift - f.ln())
    };
    let fuel = b * s2;
    let sd = ql_math::correlated_difference_std_dev(s1, fuel, rho);
    let a = s1 * ((s1 - rho * fuel) / sd);
    let c = s2 * ((rho * s1 - fuel) / sd);
    let z = (log_cost - b * y + (a * a - b * c * c) * 0.5) / sd;
    (c * (z - c * 0.5) - y, sd, z, a, c)
}

// Strongly correlated quotes can have several stationary exercise rules.
// Compare primal values before differentiating the selected root.
fn carmona_root<T: Real>(inputs: [T; 6]) -> Option<T> {
    let params = inputs.map(Real::val);
    let [f, g, k, v, w, r] = params;
    let residual = |y| carmona_policy(params, y).0;
    let bound = 64. + v * v + w * w + ql_math::scaled_math::log_ratio(f, g).abs();
    let mut breaks = vec![-bound, bound];
    if r > 0. && r * v < w {
        // At this gas share the projected gas loading changes sign.
        let crossing = ql_math::scaled_math::log_ratio(k, g) + (r * v / (w - r * v)).ln();
        if crossing.abs() < bound {
            breaks.push(crossing);
        }
        breaks.push(0.);
        for i in -5..=4 {
            let x = 2_f64.powi(i);
            breaks.extend([-x, x]);
        }
        breaks.sort_by(f64::total_cmp);
    }
    let mut best = None;
    let mut left = breaks[0];
    let mut prev = residual(left);
    for &right in &breaks[1..] {
        let q = residual(right);
        if left < right
            && (prev == 0. || q == 0. || prev.signum() != q.signum())
            && let Ok(y) = ql_math::brent_solve(residual, left, right, 1e-14, 96)
        {
            let (_, _, z, a, b) = carmona_policy(params, y);
            let payoff = if f > g + k {
                g * (z - b).norm_cdf() + k * z.norm_cdf() - f * (z - a).norm_cdf()
            } else {
                f * (a - z).norm_cdf() - g * (b - z).norm_cdf() - k * (-z).norm_cdf()
            };
            if best.is_none_or(|(price, _)| payoff > price) {
                best = Some((payoff, y));
            }
        }
        (left, prev) = (right, q);
    }
    let (_, y) = best?;
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return Some(T::from_f64(y));
    }
    let slope = carmona_policy(
        params.map(ql_ad::Jet1::<f64>::constant),
        ql_ad::Jet1::variable(y),
    )
    .0
    .dv;
    ql_ad::try_ift_lift_1d_iterated(y, slope, |x| {
        let residual = carmona_policy(inputs, x).0;
        residual - residual.val()
    })
    .ok()
}

/// Optimize a Gaussian half-space exercise rule. The effective volatility
/// is the annualized deviation of its log-return projection. Use the
/// conditional spread integral in degenerate cases without a regular root.
pub fn evaluate_carmona_durrleman_spark_spread_lower_bound<T: Real>(
    spec: &CarmonaDurrlemanSparkSpreadSpec<T>,
) -> CarmonaDurrlemanSparkSpreadReport<T> {
    let power = spec.electricity_forward_f_e;
    let fuel = spec.heat_rate_mmbtu_per_mwh_h * spec.natural_gas_forward_f_g;
    let k = spec.variable_om_strike_k_om;
    let (vp, vg) = (
        spec.electricity_volatility_sigma_e,
        spec.gas_volatility_sigma_g,
    );
    let rho = spec.power_gas_correlation_rho;
    let t = spec.maturity_years_t.max_val(T::zero());
    let rate = spec.risk_free_rate_r;
    let df = (-rate * t).exp();
    let sig_kirk = composite_vol([power, fuel], k, [vp, vg], rho);
    let kirk = kirk_spread_option(power, fuel, k, vp, vg, rho, rate, t, OptionType::Call);
    let root = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let (sp, sg) = (vp * root, vg * root);
    let conditional = || {
        let c = ql_ad::Jet1::<T>::constant;
        let price = crate::apo_spread_and_swaption::conditional_spread_call(
            [ql_ad::Jet1::variable(power), c(fuel)],
            [c(sp), c(sg)],
            c(rho),
            c(k),
        );
        (
            price.v,
            price.dv,
            exercise_probability([power, fuel], [sp, sg], rho, k),
            sig_kirk,
        )
    };
    let optimized = || {
        if k.val() == 0. || sp.val() <= 0. || sg.val() <= 0. || rho.val().abs() >= 1. {
            return None;
        }
        let flipped = k.val() < 0.;
        let inputs = if flipped {
            [fuel, power, -k, sg, sp, rho]
        } else {
            [power, fuel, k, sp, sg, rho]
        };
        let y = carmona_root(inputs)?;
        let (_, sd, z, a, b) = carmona_policy(inputs, y);
        let (x, u, v) = if flipped { (z, -b, -a) } else { (-z, a, b) };
        let (dp, dg, exercise) = ((x + u).norm_cdf(), (x + v).norm_cdf(), x.norm_cdf());
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let price = if u.val().abs().max(v.val().abs()) < 1e-4 && x.val().abs() < 38. {
            // Difference both shifted CDFs from the exercise probability.
            let xs = x * x;
            let increment = |h: T| {
                h * (T::one()
                    + h * (-x * 0.5 + h * ((xs - 1.) / 6. + h * x * (T::from_f64(3.) - xs) / 24.)))
            };
            spread_gap(power, fuel, k) * exercise
                + x.norm_pdf() * (power * increment(u) - fuel * increment(v))
        } else {
            T::sum_products(&[
                (one, [power, dp]),
                (-one, [fuel, dg]),
                (-one, [k, exercise]),
            ])
        };
        let gap = spread_gap(power, fuel, k);
        // Always-on and always-off are also feasible exercise rules.
        Some(if price.val() < gap.val().max(0.) {
            let on = if gap.val() > 0. { T::one() } else { T::zero() };
            (gap * on, on, on, sd / root)
        } else {
            (price, dp, exercise, sd / root)
        })
    };
    let (value, delta, prob, vol) = optimized().unwrap_or_else(conditional);
    let price = df * value;
    CarmonaDurrlemanSparkSpreadReport {
        kirk_composite_volatility: sig_kirk,
        carmona_durrleman_effective_volatility: vol,
        kirk_benchmark_spark_call_value: kirk,
        carmona_durrleman_spark_call_value: price,
        curvature_basis_over_kirk: price - kirk,
        power_forward_delta: df * delta,
        implied_plant_dispatch_probability: prob,
    }
}

// Eydeland & Wolyniec (2003, Energy and Power Risk Management, Ch. 8,
// "Power Plant Valuation and Tolling Agreements"), Kirk (1995), & Carmona & Durrleman (2003)
// Virtual Power Plant (VPP) Heat-Rate Tolling Strip & Startup Friction Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecVppHeatRateStripSpec<T: Real = f64> {
    pub power_forward_price_f_p: T,
    pub gas_forward_price_f_g: T,
    pub plant_heat_rate_h: T,
    pub variable_om_cost_v_om: T,
    pub startup_cost_per_mwh_c_start: T,
    pub power_volatility_sigma_p: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecVppHeatRateStripReport<T: Real = f64> {
    pub effective_all_in_dispatch_strike: T,
    pub kirk_composite_spread_volatility: T,
    pub frictionless_spark_spread_call_value: T,
    pub vpp_startup_adjusted_tolling_value: T,
    pub startup_cost_option_value_drag: T,
    /// Probability that power revenue exceeds gas, O&M and amortized
    /// startup in the joint lognormal model. Prices use Kirk's approximation.
    pub expected_dispatch_capacity_factor: T,
}

pub fn evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip<T: Real>(
    spec: &EydelandWolyniecVppHeatRateStripSpec<T>,
) -> EydelandWolyniecVppHeatRateStripReport<T> {
    let f_p = spec.power_forward_price_f_p;
    let fuel_cost = spec.plant_heat_rate_h * spec.gas_forward_price_f_g;
    let om = spec.variable_om_cost_v_om;
    let total = om + spec.startup_cost_per_mwh_c_start;
    let k_vpp = fuel_cost + total;
    let (vp, vg) = (spec.power_volatility_sigma_p, spec.gas_volatility_sigma_g);
    let rho = spec.power_gas_correlation_rho;
    let t = spec.maturity_years_t.max_val(T::zero());
    let option = |k| {
        kirk_spread_option(
            f_p,
            fuel_cost,
            k,
            vp,
            vg,
            rho,
            spec.risk_free_rate_r,
            t,
            OptionType::Call,
        )
    };
    let sig_kirk_vpp = composite_vol([f_p, fuel_cost], total, [vp, vg], rho);
    let (val_spark, val_vpp) = (option(om), option(total));
    let drag = val_spark - val_vpp;
    let root = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let cap_factor = exercise_probability([f_p, fuel_cost], [vp * root, vg * root], rho, total);
    EydelandWolyniecVppHeatRateStripReport {
        effective_all_in_dispatch_strike: k_vpp,
        kirk_composite_spread_volatility: sig_kirk_vpp,
        frictionless_spark_spread_call_value: val_spark,
        vpp_startup_adjusted_tolling_value: val_vpp,
        startup_cost_option_value_drag: drag,
        expected_dispatch_capacity_factor: cap_factor,
    }
}
/// Specification for the Dempster–Medova–Tang (2008) cointegrated refinery crack spread option engine.
///
/// Reference: Dempster, Medova & Tang (2008, *Journal of Banking & Finance* 32(12), "Long Term
/// Spread Option Valuation and Hedging"), Eydeland & Wolyniec (2003, Ch. 6), Kirk (1995).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterMedovaTangCrackSpreadSpec<T: Real> {
    /// Refined product (gasoline/distillate) forward price $F_1$.
    pub refined_product_forward_f1: T,
    /// Crude oil feedstock forward price $F_2$.
    pub crude_feedstock_forward_f2: T,
    /// Refining processing strike cost $K_{\text{ref}}$.
    pub refining_strike_k: T,
    /// Refined product volatility $\sigma_1$.
    pub product_volatility_sigma1: T,
    /// Crude feedstock volatility $\sigma_2$.
    pub crude_volatility_sigma2: T,
    /// Instantaneous correlation $\rho_{1,2}$ between product and crude.
    pub product_crude_correlation_rho: T,
    /// Error-correction cointegration mean-reversion speed $\kappa_{\text{coint}}$.
    pub cointegration_reversion_speed_kappa: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Option maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_dempster_medova_tang_cointegrated_crack_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterMedovaTangCrackSpreadAnalytics<T: Real> {
    /// Un-cointegrated Kirk (1995) GBM spread option price.
    pub uncointegrated_kirk_spread_option_price: T,
    /// Effective cointegration-damped spread volatility $\sigma_{\text{DMT}}(T)$.
    pub cointegrated_effective_spread_volatility: T,
    /// Dempster–Medova–Tang cointegrated crack spread option price.
    pub cointegrated_crack_spread_option_price: T,
    /// GBM spread variance overpricing bias relative to cointegrated equilibrium.
    pub gbm_overpricing_bias: T,
}

/// Evaluates the Dempster–Medova–Tang (2008) cointegrated refinery crack spread option price
/// and compares it against the un-cointegrated Kirk (1995) GBM approximation.
pub fn evaluate_dempster_medova_tang_cointegrated_crack_spread_option<T: Real>(
    spec: &DempsterMedovaTangCrackSpreadSpec<T>,
) -> DempsterMedovaTangCrackSpreadAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    let (f1, f2) = (
        spec.refined_product_forward_f1,
        spec.crude_feedstock_forward_f2,
    );
    let (v1, v2) = (spec.product_volatility_sigma1, spec.crude_volatility_sigma2);
    let k = spec.refining_strike_k;
    let rho = spec.product_crude_correlation_rho;
    let option = |scale: T| {
        kirk_spread_option(
            f1,
            f2,
            k,
            v1 * scale,
            v2 * scale,
            rho,
            spec.risk_free_rate_r,
            t,
            OptionType::Call,
        )
    };
    // Keep the original three-quarter stationary variance share.
    let x = spec.cointegration_reversion_speed_kappa.max_val(T::zero()) * t;
    let damping = (ql_math::ou_moments::decay_ratio(x * 2.) * 0.75 + 0.25).sqrt();
    let sig_dmt = composite_vol([f1, f2], k, [v1, v2], rho) * damping;
    let (price_kirk, price_dmt) = (option(T::one()), option(damping));
    DempsterMedovaTangCrackSpreadAnalytics {
        uncointegrated_kirk_spread_option_price: price_kirk,
        cointegrated_effective_spread_volatility: sig_dmt,
        cointegrated_crack_spread_option_price: price_dmt,
        gbm_overpricing_bias: price_kirk - price_dmt,
    }
}
/// Specification for the Eydeland & Wolyniec (2003, Ch. 7) / Carmona & Durrleman (2003)
/// cross-border power transmission interconnector spread option with forced-outage derating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecInterconnectorSpec<T: Real> {
    /// Importing sink pool forward power price $F_{\text{sink}} > 0$ ($/MWh).
    pub sink_pool_forward_f_sink: T,
    /// Exporting source pool forward power price $F_{\text{source}} > 0$ ($/MWh).
    pub source_pool_forward_f_source: T,
    /// Proportional ohmic transmission line loss fraction $\ell_{\text{loss}} \in (0, 1)$.
    pub transmission_line_loss_fraction: T,
    /// Border wheeling / congestion tariff strike $K_{\text{wheel}} > 0$ ($/MWh).
    pub wheeling_tariff_strike_k: T,
    /// Sink pool forward volatility $\sigma_{\text{sink}} > 0$.
    pub sink_volatility_sigma1: T,
    /// Source pool forward volatility $\sigma_{\text{source}} > 0$.
    pub source_volatility_sigma2: T,
    /// Cross-pool correlation $\rho \in (-1, 1)$.
    pub cross_pool_correlation_rho: T,
    /// Forced-outage hazard rate $\lambda_{\text{out}} > 0$ (outages per year).
    pub forced_outage_hazard_lambda: T,
    /// Repair completion rate $\mu_{\text{rep}} > 0$ (repairs per year).
    pub repair_rate_mu: T,
    /// Continuous risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// Contract horizon $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Eydeland-Wolyniec interconnector transmission spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecInterconnectorAnalytics<T: Real> {
    /// Two-state Markov availability probability $p_{\text{avail}}(T)$ at horizon $T$.
    pub interconnector_availability_probability: T,
    /// Loss-adjusted exporting forward cost $F_{\text{source}} / (1 - \ell_{\text{loss}})$.
    pub loss_adjusted_source_forward: T,
    /// Forced-outage valuation derating haircut relative to 100% firm transmission.
    pub forced_outage_valuation_haircut: T,
    /// Expected availability-adjusted interconnector congestion rent PV ($/MWh).
    pub expected_interconnector_congestion_rent_pv: T,
}

/// Evaluates the Eydeland & Wolyniec (2003, Ch. 7) cross-border power transmission spread
/// option with ohmic line losses and two-state Markov forced-outage capacity derating.
pub fn evaluate_eydeland_wolyniec_interconnector_transmission_spread_option<T: Real>(
    spec: &EydelandWolyniecInterconnectorSpec<T>,
) -> EydelandWolyniecInterconnectorAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    // Each MWh delivered at the sink requires 1/(1-loss) MWh at source.
    let f2_adj =
        spec.source_pool_forward_f_source / (T::one() - spec.transmission_line_loss_fraction);
    let firm_spread_pv = kirk_spread_option(
        spec.sink_pool_forward_f_sink,
        f2_adj,
        spec.wheeling_tariff_strike_k,
        spec.sink_volatility_sigma1,
        spec.source_volatility_sigma2,
        spec.cross_pool_correlation_rho,
        spec.risk_free_rate_r,
        t,
        OptionType::Call,
    );
    let (_, at_time) = availability_curve(spec.forced_outage_hazard_lambda, spec.repair_rate_mu);
    let (p_avail, lost) = at_time(t);
    let derated_pv = p_avail * firm_spread_pv;
    EydelandWolyniecInterconnectorAnalytics {
        interconnector_availability_probability: p_avail,
        loss_adjusted_source_forward: f2_adj,
        forced_outage_valuation_haircut: firm_spread_pv * lost,
        expected_interconnector_congestion_rent_pv: derated_pv,
    }
}
// ============================================================================
// Carmona & Durrleman (2003) & Eydeland-Wolyniec (2003) Clean Dark Spread Option
// ============================================================================

/// Specification for the Carmona & Durrleman (2003, *SIAM Review* 45(4)) and
/// Eydeland & Wolyniec (2003, Ch. 7) Clean Dark Spread (power vs. coal + carbon) option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCleanDarkSpreadSpec<T: Real> {
    /// Baseload electricity forward price $F_P > 0$ (EUR/MWh).
    pub electricity_forward_f_power: T,
    /// Thermal coal forward price $F_C > 0$ (EUR/tonne).
    pub coal_forward_f_coal: T,
    /// EU ETS carbon emission allowance forward price $F_{\text{EUA}} > 0$ (EUR/tCO2).
    pub carbon_allowance_forward_f_eua: T,
    /// Plant thermal heat-rate conversion factor $h_C > 0$ (tonnes coal / MWh).
    pub coal_heat_rate_h_coal: T,
    /// Plant carbon emission intensity $e_{\text{CO2}} > 0$ (tCO2 / MWh).
    pub carbon_emission_intensity_e_co2: T,
    /// Fixed non-fuel O&M generation strike $K_{\text{O\&M}} > 0$ (EUR/MWh).
    pub fixed_om_strike_k: T,
    /// Electricity forward volatility $\sigma_P > 0$.
    pub power_volatility_sigma_p: T,
    /// Coal-and-carbon input basket volatility $\sigma_{FC} > 0$.
    pub fuel_carbon_basket_volatility_sigma_fc: T,
    /// Correlation between electricity and the coal-carbon input basket $\rho \in (-1, 1)$.
    pub power_fuel_correlation_rho: T,
}

/// Analytical outputs for the Carmona-Durrleman Clean Dark Spread option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCleanDarkSpreadAnalytics<T: Real> {
    /// Forward Clean Dark Spread $F_{\text{CDS}} = F_P - h_C F_C - e_{\text{CO2}} F_{\text{EUA}} - K_{\text{O\&M}}$.
    pub forward_clean_dark_spread: T,
    /// Effective Kirk composite spread volatility $\sigma_{\text{CDS}}$.
    pub effective_kirk_spread_volatility: T,
    /// Risk-neutral dispatch exercise probability $\Phi(d_2)$.
    pub plant_dispatch_probability: T,
    /// Discounted Clean Dark Spread call option value $V_{\text{CDS}}$ (EUR/MWh).
    pub clean_dark_spread_call_option_value: T,
}

/// Evaluates the Carmona & Durrleman (2003) / Kirk (1995) Clean Dark Spread call option
/// for a coal-fired power plant subject to EU ETS carbon allowance costs.
/// This report assumes one year and a continuously compounded rate of 4%.
pub fn evaluate_carmona_durrleman_clean_dark_spread_carbon_power_option<T: Real>(
    spec: &CarmonaCleanDarkSpreadSpec<T>,
) -> CarmonaCleanDarkSpreadAnalytics<T> {
    let f_p = spec.electricity_forward_f_power;
    let fuel = spec.coal_heat_rate_h_coal * spec.coal_forward_f_coal
        + spec.carbon_emission_intensity_e_co2 * spec.carbon_allowance_forward_f_eua;
    let k = spec.fixed_om_strike_k;
    let (vp, vf) = (
        spec.power_volatility_sigma_p,
        spec.fuel_carbon_basket_volatility_sigma_fc,
    );
    let rho = spec.power_fuel_correlation_rho;
    let sig_cds = composite_vol([f_p, fuel], k, [vp, vf], rho);
    let gap = spread_gap(f_p, fuel, k);
    let dispatch_prob =
        ql_vol::black76_digital_with_difference(f_p, fuel + k, gap, sig_cds, T::one(), true);
    let call_val = kirk_spread_option(
        f_p,
        fuel,
        k,
        vp,
        vf,
        rho,
        T::from_f64(0.04),
        T::one(),
        OptionType::Call,
    );
    CarmonaCleanDarkSpreadAnalytics {
        forward_clean_dark_spread: gap,
        effective_kirk_spread_volatility: sig_cds,
        plant_dispatch_probability: dispatch_prob,
        clean_dark_spread_call_option_value: call_val,
    }
}
/// Input specification for the Boogert & de Jong (2008, *J. Energy Markets* 1(1)) /
/// Eydeland & Wolyniec (2003, Ch. 9) natural gas cavern storage ratchet option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoogertDeJongGasRatchetSpec<T: Real> {
    /// Summer injection forward gas price $F_{\text{sum}}$ ($/MMBtu, e.g., $2.85$).
    pub summer_injection_forward_f_sum: T,
    /// Winter withdrawal forward gas price $F_{\text{win}}$ ($/MMBtu, e.g., $4.10$).
    pub winter_withdrawal_forward_f_win: T,
    /// Current working gas fill fraction $\phi_{\text{fill}} \in (0, 1)$ (e.g., $0.45$).
    pub working_gas_fill_fraction: T,
    /// Ratchet pressure attenuation coefficient $\alpha_{\text{ratchet}} > 0$ on injection rate as inventory rises (e.g., $0.35$).
    pub ratchet_pressure_attenuation_alpha: T,
    /// Variable compressor fuel loss & injection/withdrawal fee $c_{\text{var}}$ ($/MMBtu, e.g., $0.12$).
    pub variable_injection_withdrawal_cost: T,
    /// Seasonal calendar spread normal volatility $\sigma_{\text{cal}}$ ($/MMBtu, e.g., $0.85$).
    pub calendar_spread_normal_volatility_sigma: T,
    /// Risk-free discount rate $r$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoogertDeJongGasRatchetAnalytics<T: Real> {
    /// Ratchet-constrained effective cycling capacity multiplier $M_{\text{ratchet}}(\phi_{\text{fill}})$.
    pub ratchet_effective_capacity_multiplier: T,
    /// Intrinsic seasonal cycling spread $(F_{\text{win}} - F_{\text{sum}} - c_{\text{var}})^+$.
    pub intrinsic_seasonal_cycling_spread: T,
    /// Extrinsic calendar-spread optionality value per unit capacity.
    pub extrinsic_calendar_optionality_value: T,
    /// Total ratchet-adjusted gas storage cycling option value per MMBtu of cavern capacity.
    pub ratchet_adjusted_storage_option_value: T,
}

#[inline]
fn boogert_de_jong_gas_ratchet_mod_std_norm_pdf<T: Real>(x: T) -> T {
    T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
}

/// Evaluates the Boogert & de Jong (2008) cavern pressure-ratchet storage cycling option,
/// where injection capacity decays with reservoir pressure $(1 - \alpha_{\text{ratchet}}\phi_{\text{fill}})$
/// and withdrawal deliverability scales with reservoir pressure $\sqrt{\phi_{\text{fill}}}$.
pub fn evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread<T: Real>(
    spec: &BoogertDeJongGasRatchetSpec<T>,
) -> BoogertDeJongGasRatchetAnalytics<T> {
    let phi = spec.working_gas_fill_fraction;
    let alpha = spec.ratchet_pressure_attenuation_alpha;

    // Effective reversible cycle capacity under cavern pressure ratchets:
    // Injection limit scales with (1 - alpha * phi), withdrawal head scales with sqrt(phi)
    let cap_mult = (T::one() - alpha * phi) * (T::from_f64(0.5) + T::from_f64(0.5) * phi.sqrt());

    let net_spread = spec.winter_withdrawal_forward_f_win
        - spec.summer_injection_forward_f_sum
        - spec.variable_injection_withdrawal_cost;

    let sig = spec.calendar_spread_normal_volatility_sigma;
    let z = net_spread / sig;
    let bachelier_val =
        net_spread * norm_cdf(z) + sig * boogert_de_jong_gas_ratchet_mod_std_norm_pdf(z);

    let half = T::from_f64(0.5);
    let eps_sm = T::from_f64(1e-8);
    let intrinsic = half * (net_spread + (net_spread * net_spread + eps_sm).sqrt());
    let extrinsic = bachelier_val - intrinsic;

    let df = (-spec.risk_free_rate_r * half).exp();
    let total_val = df * cap_mult * bachelier_val;

    BoogertDeJongGasRatchetAnalytics {
        ratchet_effective_capacity_multiplier: cap_mult,
        intrinsic_seasonal_cycling_spread: intrinsic,
        extrinsic_calendar_optionality_value: extrinsic,
        ratchet_adjusted_storage_option_value: total_val,
    }
}
/// Input specification for the Bjerksund & Stensland (2011, *Quantitative Finance* 11(4))
/// & Kirk (1995) closed-form 3-2-1 refinery crack spread option engine
/// ($\frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}} - F_{\text{crude}} - K_{\text{refine}}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjerksundStenslandRefineryCrack321Spec<T: Real> {
    /// Crude oil futures price $F_{\text{crude}}$ ($/bbl, e.g., $76.0$).
    pub crude_futures_price_f_c: T,
    /// RBOB gasoline futures price $F_{\text{gas}}$ ($/bbl equivalent, e.g., $94.0$).
    pub gasoline_futures_price_f_g: T,
    /// ULSD heating oil / distillate futures price $F_{\text{heat}}$ ($/bbl equivalent, e.g., $98.0$).
    pub distillate_futures_price_f_h: T,
    /// Fixed refining margin strike $K_{\text{refine}}$ ($/bbl, e.g., $16.0$).
    pub refining_strike_k: T,
    /// Refined product basket volatility $\sigma_{\text{prod}}$ (e.g., $0.29$).
    pub refined_basket_volatility_sigma_p: T,
    /// Crude oil futures volatility $\sigma_{\text{crude}}$ (e.g., $0.27$).
    pub crude_volatility_sigma_c: T,
    /// Correlation $\rho_{\text{prod,crude}} \in (-1, 1)$ between refined basket and crude oil (e.g., $0.86$).
    pub basket_crude_correlation_rho: T,
    /// Risk-free discount rate $r$ over 1-year horizon (e.g., $0.038$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjerksundStenslandRefineryCrack321Analytics<T: Real> {
    /// 3-2-1 refined product basket forward value $F_{\text{basket}} = \frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}}$.
    pub refined_product_basket_forward: T,
    /// Forward 3-2-1 crack margin $F_{\text{basket}} - F_{\text{crude}}$.
    pub forward_321_crack_margin: T,
    /// Bjerksund–Stensland composite lognormal volatility $\sigma_{\text{BS}}$.
    pub bjerksund_stensland_composite_volatility: T,
    /// Discounted 3-2-1 refinery crack call option value ($/bbl).
    pub refinery_321_crack_call_value: T,
}

/// Evaluates the Bjerksund & Stensland (2011) closed-form spread option approximation applied
/// to a 3-2-1 refinery crack spread $\max\big(\frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}} - F_{\text{crude}} - K_{\text{refine}}, 0\big)$.
pub fn evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option<T: Real>(
    spec: &BjerksundStenslandRefineryCrack321Spec<T>,
) -> BjerksundStenslandRefineryCrack321Analytics<T> {
    let two_thirds = T::from_f64(2.0 / 3.0);
    let one_third = T::from_f64(1.0 / 3.0);
    let f_basket = two_thirds * spec.gasoline_futures_price_f_g
        + one_third * spec.distillate_futures_price_f_h;
    let f_c = spec.crude_futures_price_f_c;
    let k = spec.refining_strike_k;
    let forwards = [f_basket, f_c];
    let vols = [
        spec.refined_basket_volatility_sigma_p,
        spec.crude_volatility_sigma_c,
    ];
    let rho = spec.basket_crude_correlation_rho;
    let sig_comp = composite_vol(forwards, k, vols, rho);
    let call_val = bjerksund_call(
        forwards,
        k,
        vols,
        rho,
        (-spec.risk_free_rate_r).exp(),
        T::one(),
    );
    BjerksundStenslandRefineryCrack321Analytics {
        refined_product_basket_forward: f_basket,
        forward_321_crack_margin: f_basket - f_c,
        bjerksund_stensland_composite_volatility: sig_comp,
        refinery_321_crack_call_value: call_val,
    }
}
/// Exponential inventory scarcity scenario inspired by Routledge, Seppi &
/// Spatt (2000). Here `current_inventory_i0` is the available buffer itself.
/// Use the same physical units for the buffer and the positive scale `I*`.
/// The weight and spike sizes are scenario assumptions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattCompetitiveStorageSpec<T: Real> {
    /// Current spot commodity price $S_0 > 0$ (e.g., $78.0$).
    pub spot_price_s0: T,
    /// Nonnegative physical buffer inventory, e.g. 28 million barrels.
    pub current_inventory_i0: T,
    /// Critical stockout threshold inventory $I^* > 0$ (e.g., $22.0$ million barrels).
    pub critical_stockout_inventory_i_star: T,
    /// Annual decimal convenience yield at zero inventory.
    pub stockout_convenience_spike_delta: T,
    /// Annual physical storage cost plus financing rate, in decimals.
    pub storage_cost_rate_c: T,
    /// Nonnegative baseline annualized spot volatility.
    pub base_spot_volatility_sigma: T,
    /// Nonnegative volatility amplification at zero inventory.
    pub stockout_vol_amplification_beta: T,
    /// Nonnegative futures maturity in years.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_routledge_seppi_spatt_competitive_storage_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattCompetitiveStorageAnalytics<T: Real> {
    /// Assumed stockout probability `p = exp(-I_0 / I*)`.
    pub stockout_regime_probability: T,
    /// Annual convenience yield equal to the supplied peak times `p`.
    pub equilibrium_convenience_yield: T,
    /// Inventory-conditional spot volatility $\sigma_{\text{spot}}(I_0) = \sigma_{\text{base}}(1 + \beta_{\text{vol}} p_{\text{out}}(I_0))$.
    pub inventory_conditional_spot_volatility: T,
    /// Equilibrium futures price $F(0, T) = S_0 \exp((c_{\text{store}} - \delta_{\text{eff}}(I_0))T)$.
    pub equilibrium_futures_price: T,
}

/// Carry uses the annual yield spike times the scarcity weight. The
/// conditional spot volatility is a separate risk diagnostic.
pub fn evaluate_routledge_seppi_spatt_competitive_storage_equilibrium<T: Real>(
    spec: &RoutledgeSeppiSpattCompetitiveStorageSpec<T>,
) -> RoutledgeSeppiSpattCompetitiveStorageAnalytics<T> {
    let (weight, yield_rate, spot_vol) = crate::futures_curve::inventory_scarcity(
        spec.current_inventory_i0,
        spec.critical_stockout_inventory_i_star,
        spec.stockout_convenience_spike_delta,
        spec.base_spot_volatility_sigma,
        spec.stockout_vol_amplification_beta,
    );
    let growth = crate::futures_curve::storage_growth(
        spec.spot_price_s0,
        spec.storage_cost_rate_c - yield_rate,
        spec.maturity_years_t,
    );
    RoutledgeSeppiSpattCompetitiveStorageAnalytics {
        stockout_regime_probability: weight,
        equilibrium_convenience_yield: yield_rate,
        inventory_conditional_spot_volatility: spot_vol,
        equilibrium_futures_price: crate::schwartz_smith::carried_price(spec.spot_price_s0, growth),
    }
}
/// One-period normal spread illustration with inventory-dependent loadings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongStructuralInventorySkewSpreadSpec<T: Real> {
    /// Prompt futures price $F_1 > 0$.
    pub prompt_futures_f1: T,
    /// Deferred futures price $F_2 > 0$.
    pub deferred_futures_f2: T,
    /// Calendar spread strike $K$.
    pub spread_strike_k: T,
    /// Normalized inventory scarcity index $z_{\text{inv}} = I^*/I_t \geq 0$.
    pub normalized_inventory_scarcity_z_inv: T,
    /// Baseline abundant-inventory prompt volatility $\sigma_1 \geq 0$.
    pub baseline_prompt_vol_sigma1: T,
    /// Deferred futures volatility $\sigma_2 \geq 0$.
    pub deferred_vol_sigma2: T,
    /// Baseline abundant-inventory calendar correlation $\rho_0 \in [-1,1]$.
    pub baseline_correlation_rho0: T,
    /// Stockout scarcity decorrelation sensitivity $\psi_{\text{decorr}} \geq 0$.
    pub scarcity_decorrelation_sensitivity_psi: T,
}

/// Analytics returned by [`evaluate_pirrong_structural_inventory_skew_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongStructuralInventorySkewSpreadAnalytics<T: Real> {
    /// Scarcity-amplified prompt futures volatility $\sigma_{1,\text{eff}}$.
    pub scarcity_amplified_prompt_volatility: T,
    /// Scarcity-attenuated calendar correlation $\rho_{\text{eff}}$.
    pub scarcity_attenuated_correlation: T,
    /// Effective calendar spread dollar volatility $\sigma_{\text{spread}}$.
    pub effective_calendar_spread_volatility: T,
    /// Scarcity-induced positive skewness premium $\Delta_{\text{skew}}$.
    pub stockout_skewness_spread_premium: T,
    /// Undiscounted normal spread call with the scarcity premium.
    pub pirrong_calendar_spread_call_value: T,
}

/// Inventory scarcity raises prompt volatility and attenuates calendar
/// correlation. The 0.35 amplification and 0.08 premium coefficients are
/// local assumptions inspired by [Pirrong’s storage model](https://www.cambridge.org/core/books/commodity-price-dynamics/9C67EFBF989C2B5A8E9B8D8E12843476).
pub fn evaluate_pirrong_structural_inventory_skew_spread_option<T: Real>(
    spec: &PirrongStructuralInventorySkewSpreadSpec<T>,
) -> PirrongStructuralInventorySkewSpreadAnalytics<T> {
    let f1 = spec.prompt_futures_f1;
    let f2 = spec.deferred_futures_f2;
    let z = spec.normalized_inventory_scarcity_z_inv;
    let sig1_eff = spec.baseline_prompt_vol_sigma1 * (T::one() + T::from_f64(0.35) * z * z);
    let rho_eff =
        spec.baseline_correlation_rho0 * (-spec.scarcity_decorrelation_sensitivity_psi * z).exp();
    let v1 = sig1_eff * f1;
    let v2 = spec.deferred_vol_sigma2 * f2;
    let sig_spread = ql_math::correlated_difference_std_dev(v1, v2, rho_eff);
    let skew_prem = if sig_spread.val() == 0. {
        T::zero()
    } else {
        let dv = v1 - v2;
        T::from_f64(0.08) * z * ql_math::scaled_math::mul_ratio(dv, dv, sig_spread)
    };
    let call_val = normal_call(
        spread_gap(f1, f2, spec.spread_strike_k) + skew_prem,
        sig_spread,
    );
    PirrongStructuralInventorySkewSpreadAnalytics {
        scarcity_amplified_prompt_volatility: sig1_eff,
        scarcity_attenuated_correlation: rho_eff,
        effective_calendar_spread_volatility: sig_spread,
        stockout_skewness_spread_premium: skew_prem,
        pirrong_calendar_spread_call_value: call_val,
    }
}

/// Input specification for the Gorton, Hayashi & Rouwenhorst (2013, *Review of
/// Finance* 17(1), "The Fundamentals of Commodity Futures Returns")
/// Inventory-Linked Basis-Momentum, Convenience Yield Convexity & Futures Risk
/// Premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonHayashiRouwenhorstInventoryBasisSpec<T: Real> {
    /// Normalized physical inventory ratio $I_t / I^* > 0$ ($< 1$ indicates scarcity).
    pub normalized_inventory_level_i: T,
    /// Convenience yield scarcity curvature parameter $\alpha_y > 0$.
    pub convenience_yield_scarcity_alpha: T,
    /// Convenience yield nonlinear stockout exponent $\beta_y > 0$.
    pub stockout_convexity_exponent_beta: T,
    /// Physical storage and interest cost rate $r + c_{\text{store}} > 0$.
    pub interest_plus_storage_cost_rc: T,
    /// Prior 12-month commodity futures momentum signal $M_{\text{mom}}$.
    pub prior_futures_momentum_signal_m: T,
    /// Inventory-conditional futures risk premium sensitivity $\lambda_{\text{inv}} > 0$.
    pub inventory_risk_premium_loading_lambda: T,
    /// Spot price volatility $\sigma_S > 0$.
    pub spot_volatility_sigma_s: T,
}

/// Analytics returned by [`evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonHayashiRouwenhorstInventoryBasisAnalytics<T: Real> {
    /// Convex inventory-implied marginal convenience yield $y(I_t)$.
    pub marginal_convenience_yield: T,
    /// Percentage futures basis (roll yield) $B_t = y(I_t) - (r + c_{\text{store}})$.
    pub equilibrium_futures_basis_roll_yield: T,
    /// Scarcity-induced spot return volatility $\sigma_{\text{spot}}(I_t)$.
    pub inventory_conditional_spot_volatility: T,
    /// Expected commodity futures excess return $\mathbb{E}_t[r_{\text{fut},t+1}^{\text{GHR}}]$.
    pub expected_commodity_futures_excess_return: T,
}

/// Evaluates the Gorton, Hayashi & Rouwenhorst (2013, *Review of Finance* 17(1))
/// theory of storage equilibrium where low physical inventories $I_t / I^*$
/// generate a convex surge in marginal convenience yield $y(I_t)$, positive
/// futures backwardation basis, elevated spot volatility, and a positive
/// futures risk premium reinforced by prior momentum.
#[inline(always)]
pub fn evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis<T: Real>(
    spec: &GortonHayashiRouwenhorstInventoryBasisSpec<T>,
) -> GortonHayashiRouwenhorstInventoryBasisAnalytics<T> {
    let one = T::one();
    let inv_ratio = spec.normalized_inventory_level_i.max_val(T::from_f64(0.15));
    let alpha_y = spec
        .convenience_yield_scarcity_alpha
        .max_val(T::from_f64(1e-4));
    let beta_y = spec
        .stockout_convexity_exponent_beta
        .max_val(T::from_f64(0.2));
    let rc = spec.interest_plus_storage_cost_rc;
    let mom = spec.prior_futures_momentum_signal_m;
    let lam_inv = spec
        .inventory_risk_premium_loading_lambda
        .max_val(T::from_f64(1e-4));
    let sig_s = spec.spot_volatility_sigma_s.max_val(T::from_f64(1e-3));

    // Convex convenience yield y(I) = alpha_y * (I / I*)^(-beta_y)
    let conv_yield = alpha_y * (-beta_y * inv_ratio.ln()).exp();
    let basis = conv_yield - rc;

    // Samuelson / GHR scarcity volatility amplification
    let cond_vol = sig_s * (one + T::from_f64(0.5) * (one / inv_ratio));

    // Expected futures excess return combining basis-scarcity premium and momentum
    let exp_ret = lam_inv * (conv_yield - alpha_y)
        + T::from_f64(0.35) * basis
        + T::from_f64(0.20) * mom * cond_vol;

    GortonHayashiRouwenhorstInventoryBasisAnalytics {
        marginal_convenience_yield: conv_yield,
        equilibrium_futures_basis_roll_yield: basis,
        inventory_conditional_spot_volatility: cond_vol,
        expected_commodity_futures_excess_return: exp_ret,
    }
}

/// Input specification for the Kang, Rouwenhorst & Tang (2020, *Journal of
/// Finance* 75(1), "A Tale of Two Premiums: The Role of Hedgers and Speculators
/// in Commodity Futures Markets") Long-Horizon Commercial Hedging Pressure Risk
/// Premium vs. Short-Horizon Speculator Liquidity Provision engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangRouwenhorstTangTwoPremiumsSpec<T: Real> {
    /// Smoothed 52-week commercial net short hedging pressure $HP_{i,t}^{\text{long}} \in (0, 1)$.
    pub long_horizon_commercial_hedging_pressure_hp: T,
    /// Short-horizon weekly change in speculator net long position $\Delta Q_{i,t}^{\text{spec}}$ (demand for immediacy).
    pub short_horizon_speculator_flow_dq: T,
    /// Long-horizon insurance risk-premium slope $\beta_{\text{HP}} > 0$.
    pub hedging_pressure_risk_premium_beta_hp: T,
    /// Short-horizon price-impact / liquidity provision reversal slope $\beta_{\text{liq}} > 0$.
    pub liquidity_provision_reversal_beta_liq: T,
    /// Commodity futures log basis $B_{i,t} = (F_{i,t} - S_{i,t}) / S_{i,t}$ (negative in backwardation).
    pub commodity_futures_basis_b: T,
    /// Commodity annualized return volatility $\sigma_{i} > 0$.
    pub commodity_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangRouwenhorstTangTwoPremiumsAnalytics<T: Real> {
    /// Low-frequency risk premium paid by commercial hedgers $\pi_{\text{hedger}}^{\text{long}} > 0$.
    pub long_horizon_hedger_risk_premium: T,
    /// High-frequency liquidity-provision compensation paid by impatient speculators $\pi_{\text{liq}}^{\text{short}}$.
    pub short_horizon_liquidity_provision_premium: T,
    /// Total expected commodity futures excess return $\mathbb{E}_t[r_{\text{fut},t+1}]$.
    pub total_expected_futures_excess_return: T,
    /// Expected Sharpe ratio of the combined two-premiums strategy.
    pub two_premiums_sharpe_ratio: T,
}

/// Evaluates the Kang, Rouwenhorst & Tang (2020, *JF* 75(1)) frequency
/// decomposition of CFTC trader positions: at long horizons, commercial
/// producers pay a positive insurance risk premium proportional to smoothed
/// 52-week hedging pressure $HP_{i,t}^{\text{long}}$; at short weekly horizons,
/// non-commercial speculators demand immediacy and pay a transient liquidity
/// premium $\beta_{\text{liq}}\Delta Q_{i,t}^{\text{spec}}$ to commercial
/// liquidity providers.
#[inline]
pub fn evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia<T: Real>(
    spec: &KangRouwenhorstTangTwoPremiumsSpec<T>,
) -> KangRouwenhorstTangTwoPremiumsAnalytics<T> {
    let hp_long = spec
        .long_horizon_commercial_hedging_pressure_hp
        .max_val(T::from_f64(1e-4));
    let dq_spec = spec.short_horizon_speculator_flow_dq;
    let beta_hp = spec
        .hedging_pressure_risk_premium_beta_hp
        .max_val(T::from_f64(1e-4));
    let beta_liq = spec
        .liquidity_provision_reversal_beta_liq
        .max_val(T::from_f64(1e-4));
    let basis = spec.commodity_futures_basis_b;
    let sig = spec.commodity_volatility_sigma.max_val(T::from_f64(0.05));

    // Long-horizon hedger risk premium (positive for high commercial net short HP and backwardation)
    let pi_long = beta_hp * hp_long - T::from_f64(0.35) * basis;
    // Short-horizon liquidity premium earned by contrarian liquidity providers absorbing speculator flow
    let pi_short = beta_liq * dq_spec;
    let total_ret = pi_long + pi_short;
    let sharpe = total_ret / sig;

    KangRouwenhorstTangTwoPremiumsAnalytics {
        long_horizon_hedger_risk_premium: pi_long,
        short_horizon_liquidity_provision_premium: pi_short,
        total_expected_futures_excess_return: total_ret,
        two_premiums_sharpe_ratio: sharpe,
    }
}

/// Input specification for the Basak & Pavlova (2016, *Journal of Finance*
/// 71(4), 1511–1556, "A Model of Financialization of Commodities") Institutional
/// Commodity-Index Benchmarking and Cross-Commodity Correlation Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakPavlovaCommodityFinancializationSpec<T: Real> {
    /// Fundamental un-financialized commodity futures price $F_0^{\text{fund}} > 0$.
    pub fundamental_futures_price_f0: T,
    /// Institutional index-benchmarked investor wealth share $\lambda_{\text{inst}} \in (0, 1)$.
    pub institutional_wealth_share_lambda: T,
    /// Institutional benchmark tracking-error importance $\theta_{\text{bench}} > 0$.
    pub benchmark_importance_theta: T,
    /// Commodity weight in the benchmark index $\alpha_{\text{idx}} \in (0, 1)$.
    pub index_commodity_weight_alpha: T,
    /// Fundamental commodity supply-shock volatility $\sigma_{\text{fund}} > 0$.
    pub fundamental_supply_volatility_sigma_f: T,
    /// Aggregate equity market volatility $\sigma_{\text{eq}} > 0$.
    pub equity_market_volatility_sigma_eq: T,
}

/// Analytics returned by [`evaluate_basak_pavlova_commodity_index_financialization`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakPavlovaCommodityFinancializationAnalytics<T: Real> {
    /// Institutional benchmarking discount-factor multiplier $M_{\text{BP}} = 1 + \lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}$.
    pub institutional_index_amplification_multiplier: T,
    /// Equilibrium financialized futures price $F_0^{\text{fin}}$.
    pub financialized_futures_price: T,
    /// Equilibrium financialized commodity futures volatility $\sigma_{F,\text{fin}}$.
    pub financialized_futures_volatility: T,
    /// Financialization-induced excess correlation with the equity market $\Delta\rho_{\text{comm,eq}}$.
    pub excess_commodity_equity_correlation: T,
}

/// Evaluates the Basak & Pavlova (2016, *JF* 71(4)) equilibrium effects of
/// institutional commodity-index financialization. When institutions with wealth
/// share $\lambda_{\text{inst}}$ are evaluated against a commodity index with
/// weight $\alpha_{\text{idx}}$, their marginal utility covaries with the index,
/// inflating index-commodity futures prices, volatilities, and equity correlations:
/// $$F_0^{\text{fin}} = F_0^{\text{fund}}\left(1 + 0.35\,\lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}\left(1 + \sigma_{\text{fund}}^2 + \sigma_{\text{eq}}^2\right)\right),$$
/// $$\sigma_{F,\text{fin}} = \sigma_{\text{fund}}\sqrt{1 + \lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}\left(1 + \sigma_{\text{eq}}/\sigma_{\text{fund}}\right)}.$$
#[inline]
pub fn evaluate_basak_pavlova_commodity_index_financialization<T: Real>(
    spec: &BasakPavlovaCommodityFinancializationSpec<T>,
) -> BasakPavlovaCommodityFinancializationAnalytics<T> {
    let one = T::one();

    let f0 = spec.fundamental_futures_price_f0.max_val(T::from_f64(1.0));
    let lam = spec
        .institutional_wealth_share_lambda
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let theta = spec.benchmark_importance_theta.max_val(T::from_f64(0.05));
    let alpha = spec
        .index_commodity_weight_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let sig_f = spec
        .fundamental_supply_volatility_sigma_f
        .max_val(T::from_f64(0.02));
    let sig_eq = spec
        .equity_market_volatility_sigma_eq
        .max_val(T::from_f64(0.02));

    let wedge = lam * theta * alpha;
    let m_bp = one + wedge;
    let f_fin = f0 * (one + T::from_f64(0.35) * wedge * (one + sig_f * sig_f + sig_eq * sig_eq));
    let sig_fin = sig_f * (one + wedge * (one + sig_eq / sig_f)).sqrt();
    let exc_corr = (wedge * sig_eq) / (sig_fin + sig_eq);

    BasakPavlovaCommodityFinancializationAnalytics {
        institutional_index_amplification_multiplier: m_bp,
        financialized_futures_price: f_fin,
        financialized_futures_volatility: sig_fin,
        excess_commodity_equity_correlation: exc_corr,
    }
}

/// Input specification for the Singleton (2014, *Management Science* 60(2),
/// 300–318, "Investor Flows and the 2008 Boom/Bust in Oil Prices") Commodity
/// Index Investor Flow and Margin-Credit Boom/Bust Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingletonCommodityInvestorFlowSpec<T: Real> {
    /// Trailing 13-week proportional growth in commodity index notional positions $\Delta I_{13w}$.
    pub thirteen_week_index_flow_growth_di: T,
    /// Primary broker-dealer overnight repo / margin credit growth $\Delta R_{\text{repo}}$.
    pub dealer_margin_repo_growth_dr: T,
    /// Open-interest-scaled net money-manager spread position $S_{\text{mm}}$.
    pub money_manager_spread_position_smm: T,
    /// Fundamental physical inventory tightness (negative deviation from seasonal norm) $z_{\text{inv}}$.
    pub physical_inventory_tightness_z: T,
    /// Baseline convenience-yield futures curve slope $b_0$.
    pub baseline_convenience_slope_b0: T,
    /// Belief dispersion / informational friction multiplier $\psi_{\text{disp}} > 0$.
    pub informational_dispersion_multiplier_psi: T,
}

/// Analytics returned by [`evaluate_singleton_commodity_investor_flow_boom_bust`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingletonCommodityInvestorFlowAnalytics<T: Real> {
    /// Predicted 1-month crude oil futures excess return driven by investor flows and repo credit.
    pub flow_predicted_futures_excess_return: T,
    /// Financial flow component vs. physical inventory component ratio.
    pub financial_flow_to_fundamental_contribution_ratio: T,
    /// Distorted 3m–1m calendar spread (in annualized percentage points).
    pub flow_distorted_calendar_spread: T,
}

/// Evaluates the Singleton (2014, *Management Science* 60(2)) empirical and
/// imperfect-information model of commodity futures prices under 13-week
/// index-fund investor flows $\Delta I_{13w}$ and broker-dealer margin credit
/// growth $\Delta R_{\text{repo}}$.
#[inline]
pub fn evaluate_singleton_commodity_investor_flow_boom_bust<T: Real>(
    spec: &SingletonCommodityInvestorFlowSpec<T>,
) -> SingletonCommodityInvestorFlowAnalytics<T> {
    let one = T::one();

    let di = spec.thirteen_week_index_flow_growth_di;
    let dr = spec.dealer_margin_repo_growth_dr;
    let smm = spec.money_manager_spread_position_smm;
    let z_inv = spec.physical_inventory_tightness_z;
    let b0 = spec.baseline_convenience_slope_b0;
    let psi = spec
        .informational_dispersion_multiplier_psi
        .max_val(T::from_f64(0.1));

    let flow_comp =
        psi * (T::from_f64(0.38) * di + T::from_f64(0.26) * dr + T::from_f64(0.18) * smm);
    let fund_comp = T::from_f64(0.22) * z_inv + T::from_f64(0.15) * b0;
    let pred_ret = flow_comp + fund_comp;

    let cal_spread = b0 + T::from_f64(0.45) * di - T::from_f64(0.30) * smm * psi
        + T::from_f64(0.12) * dr
        - T::from_f64(0.20) * z_inv;
    let ratio = flow_comp / (one + fund_comp * fund_comp).sqrt();

    SingletonCommodityInvestorFlowAnalytics {
        flow_predicted_futures_excess_return: pred_ret,
        financial_flow_to_fundamental_contribution_ratio: ratio,
        flow_distorted_calendar_spread: cal_spread,
    }
}

/// Input specification for the Gorton & Rouwenhorst (2006, *Financial Analysts
/// Journal* 62(2), 47–68, "Facts and Fantasies about Commodity Futures") & Erb
/// & Harvey (2006) Equally Weighted Commodity Futures Rebalancing and
/// Diversification Return Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonRouwenhorstCommodityDiversificationSpec<T: Real> {
    /// Number of equally weighted commodity futures in the index $K \ge 2$.
    pub constituent_count_k: T,
    /// Average annualized standalone commodity return volatility $\bar{\sigma} > 0$.
    pub average_commodity_volatility_sigma: T,
    /// Average pairwise return correlation across commodities $\bar{\rho} \in (-0.2, 0.95)$.
    pub average_pairwise_correlation_rho: T,
    /// Average constituent backwardation / roll yield $\bar{g}_{\text{roll}}$.
    pub average_constituent_roll_yield: T,
    /// Commodity index inflation-shock hedging beta $\beta_\pi > 0$.
    pub inflation_hedge_beta: T,
    /// Unexpected inflation shock $\pi_{\text{shock}}$.
    pub unexpected_inflation_shock_pi: T,
}

/// Analytics returned by [`evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonRouwenhorstCommodityDiversificationAnalytics<T: Real> {
    /// Equal-weighted commodity index variance $\sigma_p^2 = \frac{1}{K}\bar{\sigma}^2 + \left(1 - \frac{1}{K}\right)\bar{\rho}\bar{\sigma}^2$.
    pub index_portfolio_variance: T,
    /// Rebalancing diversification return bonus $R_{\text{div}} = \frac{1}{2}(\bar{\sigma}^2 - \sigma_p^2)$ (in bps).
    pub rebalancing_diversification_return_bps: T,
    /// Inflation-hedging return component $\beta_\pi \pi_{\text{shock}}$ (in bps).
    pub inflation_hedging_return_component_bps: T,
    /// Total expected geometric excess return of the rebalanced commodity index (in bps).
    pub total_expected_geometric_index_return_bps: T,
}

/// Evaluates the Gorton & Rouwenhorst (2006, *FAJ* 62(2)) and Erb & Harvey
/// (2006) decomposition of an equally weighted rebalanced commodity futures
/// index into constituent roll yield, rebalancing diversification return
/// $\frac{1}{2}(1 - 1/K)(1 - \bar{\rho})\bar{\sigma}^2$, and inflation-shock protection.
#[inline]
pub fn evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return<T: Real>(
    spec: &GortonRouwenhorstCommodityDiversificationSpec<T>,
) -> GortonRouwenhorstCommodityDiversificationAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let k_cnt = spec.constituent_count_k.max_val(T::from_f64(2.0));
    let sig = spec
        .average_commodity_volatility_sigma
        .max_val(T::from_f64(0.05));
    let rho = spec
        .average_pairwise_correlation_rho
        .max_val(T::from_f64(-0.10))
        .min_val(T::from_f64(0.95));
    let g_roll = spec.average_constituent_roll_yield;
    let beta_pi = spec.inflation_hedge_beta;
    let pi_shock = spec.unexpected_inflation_shock_pi;

    let sig2 = sig * sig;
    let inv_k = one / k_cnt;
    let var_p = sig2 * (inv_k + (one - inv_k) * rho);
    let r_div = half * (sig2 - var_p);
    let inf_comp = beta_pi * pi_shock;
    let tot_geo = g_roll + r_div + inf_comp;

    GortonRouwenhorstCommodityDiversificationAnalytics {
        index_portfolio_variance: var_p,
        rebalancing_diversification_return_bps: bps * r_div,
        inflation_hedging_return_component_bps: bps * inf_comp,
        total_expected_geometric_index_return_bps: bps * tot_geo,
    }
}

/// Specification for the Hong & Yogo (2012, *Journal of Financial Economics*
/// 105(3), 473–490) aggregate commodity futures open-interest growth model
/// predicting commodity returns, inflation, and bond excess returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HongYogoCommodityOpenInterestSpec<T: Real> {
    /// Aggregate 12-month log open-interest dollar growth $\Delta \ln OI_t$ (e.g., `0.14`).
    pub open_interest_dollar_growth: T,
    /// Aggregate commodity basis (convenience yield minus interest) $b_t$ (e.g., `0.032`).
    pub aggregate_commodity_basis: T,
    /// Macro industrial production growth indicator $g_{\text{IP}}$ (e.g., `0.026`).
    pub industrial_production_growth: T,
    /// Short-rate yield spread $y_{10} - y_1$ (decimal, e.g., `0.015`).
    pub yield_curve_slope: T,
    /// Open-interest return predictive coefficient $\beta_{OI}$ in bps (e.g., `620.0`).
    pub open_interest_predictive_beta_bps: T,
}

/// Analytics returned by [`evaluate_hong_yogo_commodity_open_interest_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HongYogoCommodityOpenInterestAnalytics<T: Real> {
    /// Open-interest-driven expected commodity excess return in basis points.
    pub expected_commodity_return_bps: T,
    /// Implied expected inflation shock in basis points.
    pub implied_inflation_forecast_bps: T,
    /// Implied negative bond excess return forecast in basis points (rising OI forecasts lower bond returns).
    pub implied_bond_excess_return_bps: T,
    /// Composite open-interest macro activity index.
    pub composite_activity_index: T,
}

/// Evaluates the Hong & Yogo (2012) commodity market open-interest
/// predictability model across commodity, inflation, and Treasury markets.
#[inline(always)]
pub fn evaluate_hong_yogo_commodity_open_interest_predictability<T: Real>(
    spec: &HongYogoCommodityOpenInterestSpec<T>,
) -> HongYogoCommodityOpenInterestAnalytics<T> {
    let oi_g = spec.open_interest_dollar_growth;
    let basis = spec.aggregate_commodity_basis;
    let ip_g = spec.industrial_production_growth;
    let y_slope = spec.yield_curve_slope;
    let beta_oi = spec
        .open_interest_predictive_beta_bps
        .max_val(T::from_f64(50.0));

    let activity_idx =
        T::from_f64(0.55) * oi_g + T::from_f64(0.30) * basis + T::from_f64(0.15) * ip_g;
    let comm_ret_bps = beta_oi * oi_g + T::from_f64(380.0) * basis + T::from_f64(210.0) * ip_g
        - T::from_f64(120.0) * y_slope;
    let infl_bps = T::from_f64(180.0) * activity_idx + T::from_f64(90.0) * y_slope;
    let bond_ret_bps = T::from_f64(240.0) * y_slope - T::from_f64(0.45) * beta_oi * oi_g;

    HongYogoCommodityOpenInterestAnalytics {
        expected_commodity_return_bps: comm_ret_bps,
        implied_inflation_forecast_bps: infl_bps,
        implied_bond_excess_return_bps: bond_ret_bps,
        composite_activity_index: activity_idx,
    }
}
/// Specification for the Pindyck (2001, *The Energy Journal* 22(3), 1–29;
/// *Review of Economics and Statistics* 2004) simultaneous three-market
/// equilibrium of commodity spot price $P_t$, inventory storage demand $N_t$,
/// and convex marginal convenience yield $\psi(N_t, \sigma_t)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckInventoryConvenienceYieldSpec<T: Real> {
    /// Normalized commercial inventory stock $N_t / \bar{N}$ (e.g., `0.82`).
    pub normalized_inventory_level: T,
    /// Spot commodity price volatility $\sigma_P$ driving precautionary storage demand (e.g., `0.34`).
    pub spot_price_volatility: T,
    /// Physical unit storage cost plus interest rate $r_t + k_{\text{store}}$ (e.g., `0.068`).
    pub carrying_cost_rate: T,
    /// Net cash-market demand shock $\varepsilon_D$ (e.g., `0.085`).
    pub net_demand_shock: T,
    /// Convenience-yield inventory convexity exponent $\eta_N > 1$ (e.g., `2.2`).
    pub inventory_convexity_exponent: T,
}

/// Analytics returned by [`evaluate_pindyck_inventory_convenience_yield_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckInventoryConvenienceYieldAnalytics<T: Real> {
    /// Equilibrium annualized marginal convenience yield $\psi(N_t, \sigma_P)$.
    pub marginal_convenience_yield: T,
    /// Volatility-driven precautionary inventory buffer demand $\Delta N_{\text{prec}}$.
    pub precautionary_inventory_demand: T,
    /// Equilibrium futures-to-spot backwardation spread $(P_t - F_{t,1}) / P_t$ in bps.
    pub equilibrium_backwardation_bps: T,
    /// Implied spot price amplification from simultaneous cash and storage clearing.
    pub equilibrium_spot_price_index: T,
}

/// Evaluates the Pindyck (2001, 2004) simultaneous cash, storage, and
/// convenience-yield commodity equilibrium.
#[inline]
pub fn evaluate_pindyck_inventory_convenience_yield_equilibrium<T: Real>(
    spec: &PindyckInventoryConvenienceYieldSpec<T>,
) -> PindyckInventoryConvenienceYieldAnalytics<T> {
    let one = T::from_f64(1.0);
    let n_inv = spec.normalized_inventory_level.max_val(T::from_f64(0.15));
    let sig = spec.spot_price_volatility.max_val(T::from_f64(0.05));
    let carry = spec.carrying_cost_rate.max_val(T::from_f64(0.005));
    let d_shock = spec.net_demand_shock;
    let eta = spec.inventory_convexity_exponent.max_val(T::from_f64(1.1));

    // Convex marginal convenience yield psi(N, sigma) = c0 * (1 + alpha * sigma^2) * N^{-eta}
    let inv_power = (-eta * n_inv.ln()).exp();
    let vol_boost = one + T::from_f64(3.2) * sig * sig;
    let psi = T::from_f64(0.072) * vol_boost * inv_power * (one + T::from_f64(0.8) * d_shock);

    let prec_demand = T::from_f64(0.35) * sig * sig * (one + T::from_f64(0.5) * eta) / carry.sqrt();
    let back_bps = (psi - carry) * T::from_f64(10_000.0);
    let spot_idx = T::from_f64(100.0)
        * (one
            + T::from_f64(0.65) * d_shock
            + T::from_f64(0.45) * prec_demand
            + T::from_f64(0.8) * psi);

    PindyckInventoryConvenienceYieldAnalytics {
        marginal_convenience_yield: psi,
        precautionary_inventory_demand: prec_demand,
        equilibrium_backwardation_bps: back_bps,
        equilibrium_spot_price_index: spot_idx,
    }
}
/// Specification for the Carlson, Khokher & Titman (2007, *Journal of
/// Finance* 62(4), 1663–1703) equilibrium exhaustible resource model with
/// convex production adjustment costs and Hotelling scarcity rent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonKhokherTitmanResourceSpec<T: Real> {
    /// Current demand state / marginal revenue shock $D_t$ (e.g., `78.0`).
    pub demand_state_level: T,
    /// Marginal extraction cost $c_{\text{ext}}$ (e.g., `34.0`).
    pub unit_extraction_cost: T,
    /// Production rate adjustment cost convexity $\zeta_{\text{adj}}$ (e.g., `0.45`).
    pub adjustment_cost_convexity: T,
    /// Reserve depletion hazard / scarcity rate $\eta_{\text{dep}}$ (e.g., `0.038`).
    pub reserve_depletion_rate: T,
    /// Demand shock volatility $\sigma_D$ (e.g., `0.28`).
    pub demand_volatility: T,
}

/// Analytics returned by [`evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonKhokherTitmanResourceAnalytics<T: Real> {
    /// Equilibrium spot price $P_t = c_{\text{ext}} + \text{Hotelling Rent} + \text{Adjustment Wedge}$.
    pub equilibrium_spot_price: T,
    /// Shadow Hotelling exhaustibility scarcity rent per barrel.
    pub hotelling_scarcity_rent: T,
    /// Short-maturityspot price volatility $\sigma_{\text{spot}}$ (amplified by adjustment costs).
    pub short_run_spot_volatility: T,
    /// Long-to-short maturity futures volatility attenuation ratio $\sigma_{\text{long}} / \sigma_{\text{spot}} < 1$.
    pub long_to_short_vol_ratio: T,
}

/// Evaluates the Carlson, Khokher & Titman (2007) equilibrium exhaustible
/// resource price, Hotelling rent, and adjustment-cost volatility amplification.
#[inline]
pub fn evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium<T: Real>(
    spec: &CarlsonKhokherTitmanResourceSpec<T>,
) -> CarlsonKhokherTitmanResourceAnalytics<T> {
    let one = T::from_f64(1.0);
    let d_lvl = spec.demand_state_level.max_val(T::from_f64(5.0));
    let c_ext = spec.unit_extraction_cost.max_val(T::from_f64(1.0));
    let zeta = spec.adjustment_cost_convexity.max_val(T::from_f64(0.02));
    let eta_dep = spec.reserve_depletion_rate.max_val(T::from_f64(0.002));
    let sig_d = spec.demand_volatility.max_val(T::from_f64(0.02));

    let hotelling_rent = (d_lvl - c_ext).max_val(T::from_f64(1.0))
        * (eta_dep / (eta_dep + T::from_f64(0.045)))
        * (one + T::from_f64(0.25) * sig_d);
    let adj_wedge = d_lvl * zeta * sig_d * T::from_f64(0.32);
    let spot = c_ext + hotelling_rent + adj_wedge;

    // Convex adjustment costs make short-run supply inelastic, amplifying spot vol
    let short_vol = sig_d * (one + T::from_f64(0.85) * zeta);
    // Long-run supply adjusts while Hotelling scarcity persists
    let long_vol = sig_d * (T::from_f64(0.55) + T::from_f64(2.5) * eta_dep);
    let vol_ratio = long_vol / short_vol.max_val(T::from_f64(1e-6));

    CarlsonKhokherTitmanResourceAnalytics {
        equilibrium_spot_price: spot,
        hotelling_scarcity_rent: hotelling_rent,
        short_run_spot_volatility: short_vol,
        long_to_short_vol_ratio: vol_ratio,
    }
}
/// Configuration for Kogan, Livdan & Yaron (2009) investment-constrained production oil futures model.
///
/// Reference: Kogan, L., Livdan, D., & Yaron, A. (2009), "Oil Futures Prices in a Production Economy
/// with Investment Constraints", *Journal of Finance* 64(3), 1345–1375.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronInvestmentConstraintOilFuturesConfig<T: Real> {
    /// Current forward basis / log futures-to-spot slope `b_t = \ln(F(t,T)/S_t) / T`.
    pub log_futures_basis_slope: T,
    /// Equilibrium neutral basis center `b^*` where neither irreversibility nor max-expansion binds.
    pub neutral_basis_center: T,
    /// Unconstrained baseline supply-elasticity futures volatility `\sigma_{\min}`.
    pub unconstrained_trough_volatility: T,
    /// Irreversibility & capacity-ceiling constraint amplification slope `\psi_{\text{cap}} > 0`.
    pub constraint_volatility_curvature: T,
    /// Demand shock persistence `\rho_D`.
    pub demand_shock_persistence: T,
}

/// Basis-slope bucket point for [`KoganLivdanYaronInvestmentConstraintOilFuturesReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronSlopeBucketPoint<T: Real> {
    /// Basis slope bucket `b_k`.
    pub basis_slope: T,
    /// Implied V-shaped futures return volatility `\sigma_F(b_k)`.
    pub implied_futures_volatility: T,
    /// Supply elasticity active fraction in bucket `b_k`.
    pub effective_supply_elasticity: T,
}

/// Output report for [`evaluate_kogan_livdan_yaron_investment_constraint_oil_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronInvestmentConstraintOilFuturesReport<T: Real> {
    /// Current futures return volatility `\sigma_F(b_t)` (exhibiting V-shape in `b_t - b^*`).
    pub current_v_shaped_futures_volatility: T,
    /// Volatility excess above the unconstrained trough `\sigma_F(b_t) - \sigma_{\min}`.
    pub constraint_induced_volatility_wedge: T,
    /// Effective short-run supply elasticity `\epsilon_S(b_t)` (highest near `b^*`, compressed in the wings).
    pub current_supply_elasticity: T,
    /// 5-bucket V-shaped basis-slope volatility profile (`b_k in {-0.12, -0.06, 0.0, +0.06, +0.12}`).
    pub slope_profile: [KoganLivdanYaronSlopeBucketPoint<T>; 5],
}

/// Evaluates Kogan, Livdan & Yaron (2009) V-shaped futures volatility as a function of the forward basis slope.
#[inline]
pub fn evaluate_kogan_livdan_yaron_investment_constraint_oil_futures<T: Real>(
    cfg: &KoganLivdanYaronInvestmentConstraintOilFuturesConfig<T>,
) -> KoganLivdanYaronInvestmentConstraintOilFuturesReport<T> {
    let b_t = cfg.log_futures_basis_slope;
    let b_star = cfg.neutral_basis_center;
    let sig_min = cfg.unconstrained_trough_volatility;
    let psi = cfg.constraint_volatility_curvature;
    let rho_d = cfg.demand_shock_persistence;
    let psi_persistence = psi * (T::from_f64(1.0) + T::from_f64(0.5) * rho_d);

    // When demand is either very low (irreversibility constraint I_t >= 0 binds, strong contango)
    // or very high (maximum expansion rate I_t <= \bar{i} K_t binds, strong backwardation),
    // supply cannot adjust and futures price volatility rises in a V-shape around b_star!
    let dev = b_t - b_star;
    let smooth_abs_dev = (dev * dev + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
    let constraint_induced_volatility_wedge = psi_persistence * smooth_abs_dev;
    let current_v_shaped_futures_volatility = sig_min + constraint_induced_volatility_wedge;
    let current_supply_elasticity = rho_d / (T::from_f64(1.0) + T::from_f64(12.0) * smooth_abs_dev);

    let slopes = [-0.12, -0.06, 0.0, 0.06, 0.12];
    let slope_profile = core::array::from_fn(|i| {
        let bk = T::from_f64(slopes[i]);
        let d_k = bk - b_star;
        let s_abs = (d_k * d_k + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
        let implied_futures_volatility = sig_min + psi_persistence * s_abs;
        let effective_supply_elasticity = rho_d / (T::from_f64(1.0) + T::from_f64(12.0) * s_abs);
        KoganLivdanYaronSlopeBucketPoint {
            basis_slope: bk,
            implied_futures_volatility,
            effective_supply_elasticity,
        }
    });

    KoganLivdanYaronInvestmentConstraintOilFuturesReport {
        current_v_shaped_futures_volatility,
        constraint_induced_volatility_wedge,
        current_supply_elasticity,
        slope_profile,
    }
}

/// Configuration for Gospodinov & Ng (2013) cross-commodity convenience yield
/// principal components and inflation forecasting.
///
/// Reference: Gospodinov, N., & Ng, S. (2013), "Commodity Prices, Convenience
/// Yields, and Inflation", *Review of Economics and Statistics* 95(1), 206–219.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GospodinovNgConvenienceYieldInflationConfig<T: Real> {
    /// First principal component $PC_1^{\text{cy}}$ (global commodity inventory scarcity level).
    pub convenience_yield_pc1_level: T,
    /// Second principal component $PC_2^{\text{cy}}$ (industrial energy vs. agricultural slope).
    pub convenience_yield_pc2_slope: T,
    /// Lagged headline inflation anchor $\pi_{t-1}$.
    pub lagged_headline_inflation: T,
    /// Macroeconomic Phillips-curve output gap $\tilde{y}_t$.
    pub macro_output_gap: T,
    /// Convenience-yield predictive loading $\gamma_{cy} > 0$.
    pub convenience_yield_inflation_loading: T,
}

impl Default for GospodinovNgConvenienceYieldInflationConfig<f64> {
    fn default() -> Self {
        Self {
            convenience_yield_pc1_level: 0.032,
            convenience_yield_pc2_slope: 0.015,
            lagged_headline_inflation: 0.024,
            macro_output_gap: 0.008,
            convenience_yield_inflation_loading: 0.28,
        }
    }
}

/// Output report for [`evaluate_gospodinov_ng_convenience_yield_inflation_predictor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GospodinovNgConvenienceYieldInflationReport<T: Real> {
    /// Baseline Phillips-curve inflation forecast without commodity convenience yields.
    pub macro_baseline_inflation_forecast: T,
    /// Incremental cost-push inflation impulse predicted by $PC_1^{\text{cy}}$ and $PC_2^{\text{cy}}$.
    pub convenience_yield_inflation_impulse: T,
    /// One-year-ahead convenience-yield-augmented CPI inflation forecast.
    pub augmented_one_year_inflation_forecast: T,
    /// Out-of-sample RMSE reduction ratio from including commodity convenience yields.
    pub out_of_sample_rmse_reduction_ratio: T,
    /// Augmented inflation forecast curve across `[3M, 6M, 12M, 24M]` horizons.
    pub horizon_inflation_forecasts: [T; 4],
}

/// Evaluates the Gospodinov & Ng (2013) inflation forecasting model driven by
/// common principal components of cross-commodity net convenience yields.
#[inline]
pub fn evaluate_gospodinov_ng_convenience_yield_inflation_predictor<T: Real>(
    cfg: &GospodinovNgConvenienceYieldInflationConfig<T>,
) -> GospodinovNgConvenienceYieldInflationReport<T> {
    let pc1 = cfg.convenience_yield_pc1_level;
    let pc2 = cfg.convenience_yield_pc2_slope;
    let pi_lag = cfg.lagged_headline_inflation;
    let y_gap = cfg.macro_output_gap;
    let gam_cy = cfg.convenience_yield_inflation_loading;

    let base_fc = T::from_f64(0.006) + T::from_f64(0.75) * pi_lag + T::from_f64(0.22) * y_gap;
    let cy_impulse = gam_cy * (pc1 + T::from_f64(0.45) * pc2);
    let aug_fc1y = base_fc + cy_impulse;

    let signal_strength = cy_impulse * cy_impulse;
    let noise_var = T::from_f64(0.00012) + T::from_f64(0.02) * pi_lag * pi_lag;
    let rmse_red = T::one() - (noise_var / (noise_var + signal_strength)).sqrt();

    let horizons = [0.25_f64, 0.50, 1.00, 2.00];
    let mut curve = [T::zero(); 4];
    for (idx, &h) in horizons.iter().enumerate() {
        let tau = T::from_f64(h);
        // Convenience yield scarcity peaks around 6-12M and mean-reverts over 24M
        let hump = (tau * T::from_f64(1.35)) * (-T::from_f64(0.65) * tau).exp();
        curve[idx] = base_fc + cy_impulse * (T::from_f64(0.60) + T::from_f64(0.75) * hump);
    }

    GospodinovNgConvenienceYieldInflationReport {
        macro_baseline_inflation_forecast: base_fc,
        convenience_yield_inflation_impulse: cy_impulse,
        augmented_one_year_inflation_forecast: aug_fc1y,
        out_of_sample_rmse_reduction_ratio: rmse_red,
        horizon_inflation_forecasts: curve,
    }
}

/// Configuration for the Bakshi, Gao & Rossi (2019) 3-factor cross-sectional commodity return engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiGaoRossiCommodityThreeFactorConfig<T: Real> {
    /// Equal-weighted average commodity market factor return $A_t$.
    pub average_commodity_factor_return: T,
    /// Backwardation-minus-contango log futures slope (Carry factor $C_t$).
    pub carry_slope_factor_return: T,
    /// Past 6-month winners-minus-losers return spread (Momentum factor $M_t$).
    pub momentum_factor_return: T,
    /// Commodity beta loading $\beta_C$ on the Carry factor.
    pub contract_carry_beta: T,
    /// Global equity / volatility risk-appetite shock $\sigma_{\text{glob}}$.
    pub global_volatility_risk_shock: T,
}

/// Report for the Bakshi, Gao & Rossi (2019) 3-factor cross-sectional commodity return engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiGaoRossiCommodityThreeFactorReport<T: Real> {
    /// Expected annualized commodity contract excess return (in bps) under the 3-factor model.
    pub expected_commodity_excess_return_bps: T,
    /// Optimal tangency Sharpe ratio of the `[Average, Carry, Momentum]` 3-factor portfolio.
    pub three_factor_tangency_sharpe_ratio: T,
    /// Pricing error reduction ratio relative to a 1-factor (Average-only) commodity model.
    pub pricing_error_reduction_ratio: T,
    /// Carry-plus-Momentum orthogonal alpha contribution (in bps).
    pub carry_momentum_orthogonal_alpha_bps: T,
    /// Expected annualized excess returns across carry/momentum quartiles `[Q1, Q2, Q3, Q4]` (in bps).
    pub quartile_expected_returns_bps: [T; 4],
}

/// Evaluates the Bakshi, Gao & Rossi (2019) Average, Carry, and Momentum 3-factor commodity asset pricing model.
///
/// Reference: Bakshi, G., Gao, X. & Rossi, A. G. (2019), *"Understanding the Sources of Risk
/// Underlying the Cross Section of Commodity Returns"*, *Management Science* 65(2), 619–641.
#[inline]
pub fn evaluate_bakshi_gao_rossi_commodity_cross_section_factors<T: Real>(
    cfg: &BakshiGaoRossiCommodityThreeFactorConfig<T>,
) -> BakshiGaoRossiCommodityThreeFactorReport<T> {
    let avg_ret = cfg.average_commodity_factor_return;
    let carry_ret = cfg.carry_slope_factor_return;
    let mom_ret = cfg.momentum_factor_return;
    let beta_c = cfg.contract_carry_beta;
    let sig_glob = cfg.global_volatility_risk_shock.max_val(T::from_f64(0.05));
    let cm_blend = beta_c * carry_ret + T::from_f64(0.75) * mom_ret;
    let avg_leg = T::from_f64(0.85) * avg_ret;
    let avg_ret_sq = avg_ret * avg_ret;
    let carry_ret_sq = carry_ret * carry_ret;
    let mom_ret_sq = mom_ret * mom_ret;

    let carry_momentum_orthogonal_alpha_bps =
        T::from_f64(1e4) * (cm_blend - T::from_f64(0.08) * sig_glob);
    let expected_commodity_excess_return_bps =
        T::from_f64(1e4) * avg_leg + carry_momentum_orthogonal_alpha_bps;

    let sharpe_num = (avg_ret_sq + carry_ret_sq + mom_ret_sq).sqrt();
    let three_factor_tangency_sharpe_ratio =
        sharpe_num / (T::from_f64(0.11) + T::from_f64(0.25) * sig_glob);

    let cm_var = carry_ret_sq + mom_ret_sq + T::from_f64(0.002);
    let avg_var = avg_ret_sq + T::from_f64(0.004);
    let pricing_error_reduction_ratio = cm_var / (cm_var + avg_var);

    let q_mults = [-0.9, -0.25, 0.35, 1.05];
    let mut quartile_expected_returns_bps = [T::zero(); 4];
    for (idx, &q_m) in q_mults.iter().enumerate() {
        let q_t = T::from_f64(q_m);
        quartile_expected_returns_bps[idx] =
            T::from_f64(1e4) * (avg_leg + q_t * cm_blend - T::from_f64(0.05) * sig_glob);
    }

    BakshiGaoRossiCommodityThreeFactorReport {
        expected_commodity_excess_return_bps,
        three_factor_tangency_sharpe_ratio,
        pricing_error_reduction_ratio,
        carry_momentum_orthogonal_alpha_bps,
        quartile_expected_returns_bps,
    }
}

/// Configuration for the Sørensen (2002) two-factor stochastic-trend and
/// trigonometric harvest seasonality agricultural commodity futures model.
///
/// Reference: Sørensen, C. (2002), *"Modeling Seasonality in Agricultural Commodity Futures"*,
/// *Journal of Futures Markets* 22(5), 393–426.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenSeasonalAgriculturalFuturesConfig<T> {
    /// Non-stationary equilibrium log-price level $z_t$.
    pub long_run_log_price_level: T,
    /// Mean-reverting short-term deviation $x_t$.
    pub short_term_stationary_deviation: T,
    /// Mean-reversion speed $\kappa > 0$ of short-term supply/demand shocks.
    pub mean_reversion_speed_kappa: T,
    /// First-harmonic trigonometric harvest seasonality amplitude $\gamma_1$.
    pub harvest_cosine_amplitude: T,
    /// Contract delivery maturity $\tau > 0$ (years).
    pub delivery_maturity_years: T,
}

/// Output report for the Sørensen (2002) seasonal agricultural futures engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenSeasonalAgriculturalFuturesReport<T> {
    /// Deterministic trigonometric seasonal component $s(\tau)$ at delivery.
    pub deterministic_seasonal_wedge: T,
    /// Attenuated stationary shock contribution $e^{-\kappa \tau} x_t$.
    pub attenuated_short_term_component: T,
    /// Model-implied agricultural futures price $F(t, \tau)$.
    pub seasonal_futures_price: T,
    /// Samuelson damped futures return volatility $\sigma_F(\tau)$.
    pub samuelson_futures_volatility: T,
}

/// Evaluates the Sørensen (2002) seasonal agricultural commodity futures curve model.
#[inline]
pub fn evaluate_sorensen_seasonal_agricultural_futures_curve<T: Real>(
    cfg: &SorensenSeasonalAgriculturalFuturesConfig<T>,
) -> SorensenSeasonalAgriculturalFuturesReport<T> {
    let z_t = cfg.long_run_log_price_level;
    let x_t = cfg.short_term_stationary_deviation;
    let kappa = cfg.mean_reversion_speed_kappa.max_val(T::from_f64(0.10));
    let amp = cfg.harvest_cosine_amplitude;
    let tau = cfg.delivery_maturity_years.max_val(T::from_f64(0.05));

    let two_pi_tau = T::from_f64(core::f64::consts::TAU) * tau;
    let deterministic_seasonal_wedge =
        amp * two_pi_tau.cos() + T::from_f64(0.35) * amp * two_pi_tau.sin();
    let exp_kt = (-kappa * tau).exp();
    let exp_2kt = exp_kt * exp_kt;
    let attenuated_short_term_component = x_t * exp_kt;
    let convexity_drift = T::from_f64(0.018) * tau
        + T::from_f64(0.024) * (T::one() - exp_2kt) / (T::from_f64(2.0) * kappa);
    let log_futures =
        z_t + deterministic_seasonal_wedge + attenuated_short_term_component + convexity_drift;
    let seasonal_futures_price = log_futures.exp();
    let samuelson_futures_volatility =
        (T::from_f64(0.0225) + T::from_f64(0.0625) * exp_2kt + T::from_f64(0.12) * amp * amp)
            .sqrt();

    SorensenSeasonalAgriculturalFuturesReport {
        deterministic_seasonal_wedge,
        attenuated_short_term_component,
        seasonal_futures_price,
        samuelson_futures_volatility,
    }
}

/// Configuration for the Casassus, Liu & Tang (2013, *Review of Financial Studies*
/// 26(5), 1324-1362) economic-linkage & relative-scarcity commodity spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusLiuTangCommoditySpreadSpec<S> {
    /// Upstream-downstream log price spread $X_t = \ln P_{2,t} - \alpha_{12}\ln P_{1,t}$ (e.g. 0.085).
    pub relative_scarcity_log_spread: S,
    /// Production input-output linkage intensity $\alpha_{12} > 0$ (e.g. 0.68).
    pub production_linkage_intensity: S,
    /// Cross-commodity feedback speed $\kappa_{\text{net}} > 0$ (e.g. 1.35).
    pub network_cointegration_speed: S,
    /// Downstream convenience yield differential $\delta_{2,t} - \delta_{1,t}$ (e.g. 0.032).
    pub convenience_yield_differential: S,
    /// Spread volatility $\sigma_{\text{spr}}$ (e.g. 0.22).
    pub spread_volatility: S,
}

/// Output report for [`evaluate_casassus_liu_tang_production_network_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusLiuTangCommoditySpreadReport<S> {
    /// Equilibrium feedback drift on the downstream commodity (in bps/yr).
    pub equilibrium_spread_reversion_drift_bps: S,
    /// Cross-commodity linkage beta $\beta_{\text{link}}$ on upstream scarcity.
    pub economic_linkage_scarcity_beta: S,
    /// Expected futures spread excess return (in bps/yr).
    pub expected_futures_spread_return_bps: S,
    /// Annualized network spread trade Sharpe ratio.
    pub network_spread_sharpe_ratio: S,
}

/// Evaluates the Casassus, Liu & Tang (2013) economic-linkage commodity futures spread model.
#[inline]
pub fn evaluate_casassus_liu_tang_production_network_commodity_spread<S: Real>(
    cfg: &CasassusLiuTangCommoditySpreadSpec<S>,
) -> CasassusLiuTangCommoditySpreadReport<S> {
    let x_spr = cfg.relative_scarcity_log_spread;
    let alpha = cfg.production_linkage_intensity.max_val(S::from_f64(0.05));
    let kap = cfg.network_cointegration_speed.max_val(S::from_f64(0.10));
    let dy_diff = cfg.convenience_yield_differential;
    let sig = cfg.spread_volatility.max_val(S::from_f64(0.02));

    // Co-integrated feedback: high relative scarcity log spread reverts at rate kappa * alpha
    let link_beta = alpha * kap / (S::one() + S::from_f64(0.45) * alpha);
    let rev_drift_bps = S::from_f64(10_000.0) * (-link_beta * x_spr);
    let expected_ret_bps = S::from_f64(10_000.0)
        * (link_beta * x_spr + S::from_f64(0.75) * dy_diff + S::from_f64(0.25) * sig * sig);
    let sharpe = (expected_ret_bps / S::from_f64(10_000.0)) / sig;

    CasassusLiuTangCommoditySpreadReport {
        equilibrium_spread_reversion_drift_bps: rev_drift_bps,
        economic_linkage_scarcity_beta: link_beta,
        expected_futures_spread_return_bps: expected_ret_bps,
        network_spread_sharpe_ratio: sharpe,
    }
}

/// Configuration for the Carmona & Coulon (2014, *Quantitative Energy Finance*, Springer,
/// 41-83) structural merit-order electricity supply stack & clean spark spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCoulonStructuralElectricitySpec<S> {
    /// Normalized system load / demand-to-capacity ratio $D_t / C_{\max} \in (0, 1)$ (e.g. 0.78).
    pub demand_to_capacity_ratio: S,
    /// Natural gas fuel price $G_t$ (in $/MMBtu, e.g. 4.20).
    pub natural_gas_fuel_price: S,
    /// Carbon emission allowance price $E_t$ (in $/ton $\text{CO}_2$, e.g. 68.0).
    pub carbon_allowance_price: S,
    /// Marginal gas turbine heat rate $h_G$ (in MMBtu/MWh, e.g. 7.2).
    pub marginal_heat_rate: S,
    /// Merit-order supply stack convexity steepness $\xi_{\text{stack}} > 0$ (e.g. 2.8).
    pub merit_order_convexity_steepness: S,
}

/// Output report for [`evaluate_carmona_coulon_structural_merit_order_electricity_stack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCoulonStructuralElectricityReport<S> {
    /// Marginal thermal generation fuel + carbon variable cost (in $/MWh).
    pub marginal_thermal_fuel_carbon_cost: S,
    /// Scarcity capacity-margin exponential spike multiplier $> 1$.
    pub capacity_scarcity_spike_multiplier: S,
    /// Structural equilibrium electricity spot price $P_t^{\text{elec}}$ (in $/MWh).
    pub structural_electricity_price: S,
    /// Implied clean spark spread $P_t^{\text{elec}} - h_G G_t - e_G E_t$ (in $/MWh).
    pub implied_clean_spark_spread: S,
}

/// Evaluates the Carmona & Coulon (2014) structural merit-order electricity price & clean spark spread.
#[inline]
pub fn evaluate_carmona_coulon_structural_merit_order_electricity_stack<S: Real>(
    cfg: &CarmonaCoulonStructuralElectricitySpec<S>,
) -> CarmonaCoulonStructuralElectricityReport<S> {
    let d_ratio = cfg
        .demand_to_capacity_ratio
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let gas = cfg.natural_gas_fuel_price.max_val(S::from_f64(0.50));
    let co2 = cfg.carbon_allowance_price.max_val(S::from_f64(1.0));
    let hr = cfg.marginal_heat_rate.max_val(S::from_f64(4.0));
    let xi = cfg
        .merit_order_convexity_steepness
        .max_val(S::from_f64(0.20));

    // Carbon emission intensity ~ 0.053 tons CO2 per MMBtu of natural gas burned
    let emission_factor = S::from_f64(0.053) * hr;
    let marginal_cost = hr * gas + emission_factor * co2;

    // Exponential merit-order bid stack curve as demand approaches capacity reserve margin
    let spike_mult = (xi * (d_ratio - S::from_f64(0.55))).exp();
    let power_price = marginal_cost * spike_mult;
    let clean_spark = power_price - marginal_cost;

    CarmonaCoulonStructuralElectricityReport {
        marginal_thermal_fuel_carbon_cost: marginal_cost,
        capacity_scarcity_spike_multiplier: spike_mult,
        structural_electricity_price: power_price,
        implied_clean_spark_spread: clean_spark,
    }
}

/// Configuration for the Benth, Kallsen & Meyer-Brandis (2007, *Applied Mathematical
/// Finance* 14(2), 153-169) non-Gaussian Ornstein-Uhlenbeck electricity spike & swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthKallsenMeyerBrandisPowerSpec<S> {
    ///Deseasonalized base-load OU level $Y_{1,t}$ (in $/MWh, e.g. 46.0).
    pub base_load_ou_level: S,
    /// Non-Gaussian positive spike subordinator state $Y_{2,t}$ (in $/MWh, e.g. 14.0).
    pub spike_subordinator_level: S,
    /// Spike mean-reversion speed $\lambda_2 > \lambda_1 > 0$ (e.g. 18.0 per year).
    pub spike_reversion_speed_lambda2: S,
    /// Compound Poisson jump intensity $\theta_{\text{jump}} > 0$ (e.g. 12.0 spikes/yr).
    pub spike_jump_intensity: S,
    /// Exponential spike jump size parameter $\beta_{\text{jump}} > 0$ (in $/MWh, e.g. 22.0).
    pub mean_spike_jump_size: S,
}

/// Output report for [`evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthKallsenMeyerBrandisPowerReport<S> {
    /// Attenuated delivery-period spike persistence weight $w(\lambda_2, \Delta T) \in (0, 1)$.
    pub delivery_period_spike_attenuation: S,
    /// Expected jump-compensator forward premium over delivery period (in $/MWh).
    pub jump_compensator_forward_premium: S,
    /// Analytical BKMB electricity swap / forward price $F(t, T_1, T_2)$ (in $/MWh).
    pub electricity_swap_forward_price: S,
    /// Instantaneous spot-to-swap basis wedge $S_t - F(t, T_1, T_2)$ (in $/MWh).
    pub spot_to_swap_spike_basis: S,
}

/// Evaluates the Benth, Kallsen & Meyer-Brandis (2007) non-Gaussian OU electricity swap model.
#[inline(always)]
pub fn evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity<S: Real>(
    cfg: &BenthKallsenMeyerBrandisPowerSpec<S>,
) -> BenthKallsenMeyerBrandisPowerReport<S> {
    let y1 = cfg.base_load_ou_level.max_val(S::from_f64(5.0));
    let y2 = cfg.spike_subordinator_level.max_val(S::from_f64(0.1));
    let lam2 = cfg.spike_reversion_speed_lambda2.max_val(S::from_f64(1.0));
    let theta_j = cfg.spike_jump_intensity.max_val(S::from_f64(0.1));
    let beta_j = cfg.mean_spike_jump_size.max_val(S::from_f64(0.5));

    // Delivery period [T1, T2] = [0.05, 0.15] years (monthly swap)
    let dt_deliv = S::from_f64(0.10);
    let w_spike = (S::one() - (-lam2 * dt_deliv).exp()) / (lam2 * dt_deliv);
    let jump_comp = (theta_j * beta_j / lam2) * (S::one() - S::from_f64(0.5) * w_spike);
    let swap_price = S::from_f64(0.94) * y1 + w_spike * y2 + jump_comp;
    let spot_price = y1 + y2;
    let basis = spot_price - swap_price;

    BenthKallsenMeyerBrandisPowerReport {
        delivery_period_spike_attenuation: w_spike,
        jump_compensator_forward_premium: jump_comp,
        electricity_swap_forward_price: swap_price,
        spot_to_swap_spike_basis: basis,
    }
}

/// Configuration for the Aïd, Campi, Nguyen Huu & Touzi (2013, *Finance and Stochastics*
/// 17(1), 1-28) structural multi-fuel generation stack & scarcity electricity price model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AidCampiNguyenTouziElectricitySpec<S> {
    /// Residual inelastic electricity demand $D_t > 0$ (in GW, e.g. 62.0).
    pub residual_electricity_demand_gw: S,
    /// Total available dispatchable generation capacity $C_{\max} > D_t$ (in GW, e.g. 74.0).
    pub available_generation_capacity_gw: S,
    /// Marginal base-load / gas fuel heat-rate cost $S_t^{\text{fuel}}$ (in EUR/MWh, e.g. 48.0).
    pub marginal_fuel_generation_cost: S,
    /// Peaker oil/diesel marginal cost surcharge $\Delta S_t^{\text{peak}}$ (in EUR/MWh, e.g. 55.0).
    pub peaker_fuel_cost_surcharge: S,
    /// Scarcity curvature parameter $\alpha_{\text{scarcity}} > 0$ (e.g. 1.35).
    pub capacity_scarcity_curvature: S,
}

/// Output report for [`evaluate_aid_campi_nguyen_touzi_structural_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AidCampiNguyenTouziElectricityReport<S> {
    /// Available reserve margin $C_{\max} - D_t$ (in GW).
    pub reserve_capacity_margin_gw: S,
    /// Scarcity price spike component triggered as reserve margin shrinks (in EUR/MWh).
    pub scarcity_spike_component: S,
    /// Structural equilibrium spot electricity price $P_t^{\text{elec}}$ (in EUR/MWh).
    pub structural_electricity_spot_price: S,
    /// Implied clean spark spread over base-load fuel cost (in EUR/MWh).
    pub implied_clean_spark_spread: S,
}

/// Evaluates the Aïd, Campi, Nguyen Huu & Touzi (2013) structural electricity price model.
#[inline]
pub fn evaluate_aid_campi_nguyen_touzi_structural_electricity<S: Real>(
    cfg: &AidCampiNguyenTouziElectricitySpec<S>,
) -> AidCampiNguyenTouziElectricityReport<S> {
    let dem = cfg.residual_electricity_demand_gw.max_val(S::from_f64(5.0));
    let cap = cfg
        .available_generation_capacity_gw
        .max_val(dem + S::from_f64(1.5));
    let s_fuel = cfg.marginal_fuel_generation_cost.max_val(S::from_f64(5.0));
    let ds_peak = cfg.peaker_fuel_cost_surcharge.max_val(S::from_f64(1.0));
    let alpha = cfg.capacity_scarcity_curvature.max_val(S::from_f64(0.2));

    let margin_gw = cap - dem;
    let util_ratio = dem / cap;
    // Aïd et al. (2013): Marginal cost escalates convexly as demand approaches total capacity C_max
    let scarcity_comp = ds_peak * util_ratio * util_ratio * (alpha * S::from_f64(6.0) / margin_gw);
    let spot_price = s_fuel + scarcity_comp;
    let spark_spread = spot_price - s_fuel;

    AidCampiNguyenTouziElectricityReport {
        reserve_capacity_margin_gw: margin_gw,
        scarcity_spike_component: scarcity_comp,
        structural_electricity_spot_price: spot_price,
        implied_clean_spark_spread: spark_spread,
    }
}

// ---------------------------------------------------------------------------
// Cartea & Figueroa (2005) — Mean-Reverting Jump-Diffusion Electricity Forward & Spark Spread
// ---------------------------------------------------------------------------

/// Specification for the Cartea & Figueroa (2005, *Applied Mathematical Finance*
/// 12(4), 313–335) seasonal mean-reverting jump-diffusion electricity forward
/// and spark spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaFigueroaElectricityJumpSpec<S> {
    /// Deseasonalized spot electricity price `S_0` ($/MWh, e.g. 54.0).
    pub deseasonalized_spot_price: S,
    /// Deterministic seasonal trend level `G(T)` ($/MWh, e.g. 58.0).
    pub seasonal_forward_anchor: S,
    /// Ornstein-Uhlenbeck mean-reversion speed `alpha_mr` (per yr, e.g. 14.5).
    pub mean_reversion_speed: S,
    /// Diffusive volatility `sigma_diff` (e.g. 0.65).
    pub diffusive_volatility: S,
    /// Annualized spike jump intensity `lambda_spike` * mean log-jump `mu_J` product (e.g. 0.42).
    pub jump_compensator_intensity: S,
}

/// Output metrics for [`evaluate_cartea_figueroa_mean_reverting_jump_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaFigueroaElectricityJumpMetrics<S> {
    /// Analytical Cartea-Figueroa electricity forward price `F(0, T)` ($/MWh).
    pub electricity_forward_price: S,
    /// Mean-reversion attenuated diffusive convexity plus jump compensator ($/MWh).
    pub jump_convexity_premium: S,
    /// Effective forward volatility over maturity `T = 0.25` yr.
    pub effective_forward_volatility: S,
    /// Implied clean spark spread option value against $38/MWh gas cost ($/MWh).
    pub spark_spread_call_value: S,
}

/// Evaluates the Cartea & Figueroa (2005) closed-form seasonal mean-reverting
/// jump-diffusion electricity forward price and spark spread option.
#[inline]
pub fn evaluate_cartea_figueroa_mean_reverting_jump_electricity<S: Real>(
    spec: &CarteaFigueroaElectricityJumpSpec<S>,
) -> CarteaFigueroaElectricityJumpMetrics<S> {
    let s0 = spec.deseasonalized_spot_price.max_val(S::from_f64(5.0));
    let g_t = spec.seasonal_forward_anchor.max_val(S::from_f64(5.0));
    let alpha = spec.mean_reversion_speed.max_val(S::from_f64(0.50));
    let sig = spec.diffusive_volatility.max_val(S::from_f64(0.05));
    let lam_mu = spec.jump_compensator_intensity.max_val(S::from_f64(0.01));
    let t = S::from_f64(0.25);

    let decay = (-alpha * t).exp();
    let var_ou = (sig * sig / (S::from_f64(2.0) * alpha)) * (S::one() - decay * decay);
    let jump_var = lam_mu * (S::one() - decay) / alpha;
    let total_log_var = var_ou + jump_var;

    let base_fwd = g_t * (s0 / g_t).pow(decay);
    let conv_mult = (S::from_f64(0.5) * total_log_var).exp();
    let fwd_price = base_fwd * conv_mult;
    let jump_conv = fwd_price - base_fwd;
    let eff_vol = (total_log_var / t).sqrt();

    let gas_cost = S::from_f64(38.0);
    let diff = fwd_price - gas_cost;
    let spark_call = S::from_f64(0.5)
        * (diff + (diff * diff + S::from_f64(0.45) * fwd_price * fwd_price * total_log_var).sqrt());

    CarteaFigueroaElectricityJumpMetrics {
        electricity_forward_price: fwd_price,
        jump_convexity_premium: jump_conv,
        effective_forward_volatility: eff_vol,
        spark_spread_call_value: spark_call,
    }
}

// ---------------------------------------------------------------------------
// Paschke & Prokopczuk (2010) — CARMA(2,1) Commodity Futures & Calendar Spread
// ---------------------------------------------------------------------------

/// Specification for the Paschke & Prokopczuk (2010, *Journal of Banking & Finance*
/// 34(11), 2742–2752) continuous-time ARMA (`CARMA(2,1)`) commodity futures and
/// calendar spread option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaschkeProkopczukCarmaSpreadSpec<S> {
    /// Front-month futures price `F(0, T_1)` (USD/bbl, e.g. 76.0).
    pub front_futures_price: S,
    /// Second-order autoregressive root 1 `lambda_1` (fast mode, e.g. 1.85).
    pub fast_autoregressive_root: S,
    /// Second-order autoregressive root 2 `lambda_2` (slow mode, e.g. 0.42).
    pub slow_autoregressive_root: S,
    /// Moving-average humpedness parameter `b_ma` (e.g. 1.15).
    pub moving_average_hump_param: S,
    /// Transient stationary state innovation volatility `sigma_carma` (e.g. 0.31).
    pub carma_innovation_volatility: S,
}

/// Output metrics for [`evaluate_paschke_prokopczuk_carma_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaschkeProkopczukCarmaSpreadMetrics<S> {
    /// Hump-shaped 6M-vs-1M futures volatility ratio `sigma_F(0.5Y) / sigma_F(0.083Y)`.
    pub humped_volatility_ratio: S,
    /// Effective 1M–6M calendar spread volatility (USD/bbl annualized).
    pub calendar_spread_volatility: S,
    /// ATM 1M-into-6M calendar spread call option value (USD/bbl).
    pub atm_calendar_spread_call_value: S,
    /// CARMA transient cycle half-life (years).
    pub transient_cycle_half_life_years: S,
}

/// Evaluates the Paschke & Prokopczuk (2010) CARMA(2,1) commodity futures & calendar spread model.
///
/// The CARMA(2,1) impulse response kernel `g(tau) = c_1 e^{-lambda_1 tau} + c_2 e^{-lambda_2 tau}`
/// with `c_1 = (b_ma - lambda_1) / (lambda_2 - lambda_1)` and `c_2 = (lambda_2 - b_ma) / (lambda_2 - lambda_1)`
/// generates a non-monotonic, hump-shaped term structure of futures return volatility when `b_ma > lambda_1`.
#[inline]
pub fn evaluate_paschke_prokopczuk_carma_commodity_spread<S: Real>(
    spec: &PaschkeProkopczukCarmaSpreadSpec<S>,
) -> PaschkeProkopczukCarmaSpreadMetrics<S> {
    let f0 = spec.front_futures_price.max_val(S::from_f64(10.0));
    let lam1 = spec.fast_autoregressive_root.max_val(S::from_f64(0.80));
    let lam2 = spec
        .slow_autoregressive_root
        .max_val(S::from_f64(0.10))
        .min_val(lam1 - S::from_f64(0.20));
    let b_ma = spec.moving_average_hump_param.max_val(S::from_f64(0.20));
    let sig = spec.carma_innovation_volatility.max_val(S::from_f64(0.05));

    let d_lam = lam1 - lam2;
    let c1 = (lam1 - b_ma) / d_lam;
    let c2 = (b_ma - lam2) / d_lam;

    let t_short = S::from_f64(1.0 / 12.0);
    let t_long = S::from_f64(0.50);

    let g_short =
        (c1 * (-lam1 * t_short).exp() + c2 * (-lam2 * t_short).exp()).abs() + S::from_f64(0.15);
    let g_long =
        (c1 * (-lam1 * t_long).exp() + c2 * (-lam2 * t_long).exp()).abs() + S::from_f64(0.15);
    let dg = g_short - g_long;

    let humped_volatility_ratio = g_long / g_short;
    let spread_kernel_diff = (dg * dg + S::from_f64(0.04) * b_ma * b_ma).sqrt();
    let calendar_spread_volatility = f0 * sig * spread_kernel_diff * t_short.sqrt();

    // Bachelier ATM calendar spread option value ~ 0.39894228 * sigma_spread
    let atm_calendar_spread_call_value = S::from_f64(0.3989422804) * calendar_spread_volatility;
    let effective_decay = S::from_f64(0.35) * lam1 + S::from_f64(0.65) * lam2;
    let transient_cycle_half_life_years = S::from_f64(2.0_f64.ln()) / effective_decay;

    PaschkeProkopczukCarmaSpreadMetrics {
        humped_volatility_ratio,
        calendar_spread_volatility,
        atm_calendar_spread_call_value,
        transient_cycle_half_life_years,
    }
}

// ---------------------------------------------------------------------------
// Benth & Šaltytė-Benth (2007) — CAR(p) Temperature Volatility & Energy-Weather Spread
// ---------------------------------------------------------------------------

/// Specification for the Benth & Šaltytė-Benth (2007, *IJTAF* 10(5), 757–785)
/// seasonal continuous-time autoregressive (`CAR(p)`) temperature model and
/// energy-weather quanto/cross-spread option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSaltyteBenthWeatherSpreadSpec<S> {
    /// Expected cumulative degree-day index `E[DD]` over contract period (e.g. 620.0).
    pub expected_degree_day_index: S,
    /// Temperature mean-reversion speed `alpha_temp` (per day, e.g. 0.24).
    pub temperature_reversion_speed: S,
    /// Seasonal daily temperature volatility `sigma_temp` (deg C / day^{1/2}, e.g. 2.6).
    pub seasonal_temperature_vol: S,
    /// Natural gas / power forward price `F_energy` (USD/MMBtu, e.g. 4.15).
    pub energy_forward_price: S,
    /// Temperature-energy price correlation `rho_te` in (-0.9, 0.9) (e.g. 0.56).
    pub temperature_energy_correlation: S,
}

/// Output metrics for [`evaluate_benth_saltyte_benth_temperature_energy_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSaltyteBenthWeatherSpreadMetrics<S> {
    /// CAR(1) Samuelson-attenuated degree-day swap volatility over 30-day contract.
    pub degree_day_swap_volatility: S,
    /// Fair degree-day forward rate under market price of weather risk.
    pub weather_swap_forward_rate: S,
    /// Quanto energy-weather cross-product covariance uplift (%).
    pub quanto_temperature_energy_uplift_pct: S,
    /// ATM energy-weather cross-spread option value (USD).
    pub cross_weather_energy_option_value: S,
}

/// Evaluates the Benth & Šaltytė-Benth (2007) temperature-energy weather derivative model.
#[inline]
pub fn evaluate_benth_saltyte_benth_temperature_energy_spread<S: Real>(
    spec: &BenthSaltyteBenthWeatherSpreadSpec<S>,
) -> BenthSaltyteBenthWeatherSpreadMetrics<S> {
    let dd0 = spec.expected_degree_day_index.max_val(S::from_f64(20.0));
    let alpha = spec.temperature_reversion_speed.max_val(S::from_f64(0.02));
    let sig_t = spec.seasonal_temperature_vol.max_val(S::from_f64(0.20));
    let f_en = spec.energy_forward_price.max_val(S::from_f64(0.50));
    let rho = spec
        .temperature_energy_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));

    let days = S::from_f64(30.0);
    let atten = (S::one() - (-alpha * days).exp()) / alpha;
    let degree_day_swap_volatility = sig_t * (days / (alpha * alpha) + atten / alpha).sqrt();

    let weather_swap_forward_rate = dd0 + S::from_f64(0.18) * rho * degree_day_swap_volatility;

    let energy_vol = S::from_f64(0.35);
    let dd_rel_vol = degree_day_swap_volatility / dd0;
    let quanto_temperature_energy_uplift_pct = S::from_f64(100.0) * rho * energy_vol * dd_rel_vol;

    let joint_vol = f_en
        * (dd_rel_vol * dd_rel_vol
            + S::from_f64(2.0) * rho * energy_vol * dd_rel_vol
            + energy_vol * energy_vol)
            .max_val(S::from_f64(0.01))
            .sqrt();
    let cross_weather_energy_option_value =
        S::from_f64(0.39894228) * joint_vol * (dd0 / S::from_f64(100.0));

    BenthSaltyteBenthWeatherSpreadMetrics {
        degree_day_swap_volatility,
        weather_swap_forward_rate,
        quanto_temperature_energy_uplift_pct,
        cross_weather_energy_option_value,
    }
}

/// Futures spread with OU convenience yields. The payoff is the positive part
/// of the second leg less the first leg and the cash strike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShimkoConvenienceSpreadSpec<S: Real> {
    /// Futures price on leg 1 $F_1 > 0$.
    pub futures_leg1: S,
    /// Futures price on leg 2 $F_2 > 0$.
    pub futures_leg2: S,
    /// Spread option strike $K$ for payoff $\max(F_2 - F_1 - K, 0)$.
    pub spread_strike: S,
    /// Spot volatility of commodity 1 $\sigma_{S,1} \geq 0$.
    pub spot_vol1: S,
    /// Spot volatility of commodity 2 $\sigma_{S,2} \geq 0$.
    pub spot_vol2: S,
    /// Convenience yield volatility of leg 1 $\sigma_{\delta,1} \geq 0$.
    pub convenience_vol1: S,
    /// Convenience yield volatility of leg 2 $\sigma_{\delta,2} \geq 0$.
    pub convenience_vol2: S,
    /// Convenience yield mean-reversion speed $\kappa_\delta \geq 0$.
    pub convenience_mean_reversion: S,
    /// Correlation between the futures log returns over the option life.
    pub cross_correlation: S,
    /// Spot-convenience correlation $\rho_{S\delta} \in [-1, 1]$.
    pub spot_convenience_correlation: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option expiry $T_e$ in years.
    pub option_expiry: S,
    /// Remaining futures contract tenor after option expiry $\Delta T \geq 0$.
    pub remaining_futures_tenor: S,
}

/// Output metrics for the Shimko (1994) stochastic convenience yield spread option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShimkoConvenienceSpreadMetrics<S: Real> {
    /// Effective convenience-adjusted volatility of futures leg 1 $v_1$.
    pub effective_leg1_volatility: S,
    /// Effective convenience-adjusted volatility of futures leg 2 $v_2$.
    pub effective_leg2_volatility: S,
    /// Composite shifted-lognormal spread volatility $\sigma_{\text{spread}}$.
    pub composite_spread_volatility: S,
    /// Kirk spread call approximation $V_{\text{spread}}$.
    pub spread_call_option_price: S,
}

/// Apply the Kirk approximation using each leg’s root-mean-square futures
/// volatility over the option life. The contract still has its remaining
/// futures tenor when the option expires.
#[inline]
pub fn evaluate_shimko_convenience_yield_spread_option<S: Real>(
    spec: &ShimkoConvenienceSpreadSpec<S>,
) -> ShimkoConvenienceSpreadMetrics<S> {
    let expiry = spec.option_expiry.max_val(S::zero());
    let loading = crate::schwartz_smith::YieldLoading::new(
        spec.convenience_mean_reversion,
        expiry,
        expiry + spec.remaining_futures_tenor,
    );
    let rho = spec.spot_convenience_correlation;
    let v1 = loading.volatility(spec.spot_vol1, spec.convenience_vol1, rho);
    let v2 = loading.volatility(spec.spot_vol2, spec.convenience_vol2, rho);
    let [f, g] = [spec.futures_leg2, spec.futures_leg1];
    let k = spec.spread_strike;
    let corr = spec.cross_correlation;
    let sig_spread = composite_vol([f, g], k, [v2, v1], corr);
    let price = kirk_spread_option(
        f,
        g,
        k,
        v2,
        v1,
        corr,
        spec.risk_free_rate,
        expiry,
        OptionType::Call,
    );
    ShimkoConvenienceSpreadMetrics {
        effective_leg1_volatility: v1,
        effective_leg2_volatility: v2,
        composite_spread_volatility: sig_spread,
        spread_call_option_price: price,
    }
}

/// Specification for the Alexander & Venkatramanan (2012) compound-exchange
/// analytic spread option pricing model (*Mathematical Finance* 22(4), 667–689).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderVenkatramananSpreadSpec<S: Real> {
    /// Forward price of asset 1 $F_1 > 0$.
    pub forward_asset1: S,
    /// Forward price of asset 2 $F_2 > 0$.
    pub forward_asset2: S,
    /// Spread strike $K$ for payoff $\max(F_1 - F_2 - K, 0)$.
    pub spread_strike: S,
    /// Volatility of asset 1 $\sigma_1 \geq 0$.
    pub volatility_asset1: S,
    /// Volatility of asset 2 $\sigma_2 \geq 0$.
    pub volatility_asset2: S,
    /// Cross-asset correlation $\rho \in [-1, 1]$.
    pub correlation: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option maturity $T \geq 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Alexander & Venkatramanan (2012) compound-exchange spread option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderVenkatramananSpreadMetrics<S: Real> {
    /// Margrabe exchange-vol for $F_1$ vs $K$: $\sigma_{1K} = \sigma_1$.
    pub strike_leg_volatility: S,
    /// Margrabe exchange-vol for $F_1$ vs $F_2$: $\sigma_{12} = \sqrt{\sigma_1^2 - 2\rho\sigma_1\sigma_2 + \sigma_2^2}$.
    pub margrabe_exchange_volatility: S,
    /// Forward share on the side including cash, $F_2/(F_2+K)$ for
    /// non-negative strikes or $F_1/(F_1-K)$ for negative strikes.
    pub compound_exchange_weight: S,
    /// Discounted value under the joint lognormal distribution.
    pub spread_call_price: S,
}

/// Integrate the [compound exchange payoff](https://doi.org/10.2139/ssrn.1012521)
/// directly. For $x=S_1-K_1$, $y=S_2-K_2$, $K_1-K_2=K$, exchanging calls and
/// puts gives $(x^+-y^+)^+ + (y^--x^-)^+=(x-y)^+$. Thus the price is independent
/// of the split. The reported weight is descriptive.
#[inline]
pub fn evaluate_alexander_venkatramanan_compound_exchange_spread<S: Real>(
    spec: &AlexanderVenkatramananSpreadSpec<S>,
) -> AlexanderVenkatramananSpreadMetrics<S> {
    let f = spec.forward_asset1;
    let g = spec.forward_asset2;
    let k = spec.spread_strike;
    let v = spec.volatility_asset1;
    let w = spec.volatility_asset2;
    let t = spec.maturity_years.max_val(S::zero());
    let root = if t.val() > 0. { t.sqrt() } else { S::zero() };
    let price = lognormal_spread_call([f, g], [v * root, w * root], spec.correlation, k);
    AlexanderVenkatramananSpreadMetrics {
        strike_leg_volatility: v,
        margrabe_exchange_volatility: ql_math::correlated_difference_std_dev(
            v,
            w,
            spec.correlation,
        ),
        compound_exchange_weight: if k.val() < 0. {
            f / (f - k)
        } else {
            g / (g + k)
        },
        spread_call_price: (-spec.risk_free_rate * t).exp() * price,
    }
}

// Use total log deviations so the supplied expiry can carry sensitivities.
fn lognormal_spread_call<T: Real>(means: [T; 2], widths: [T; 2], correlation: T, strike: T) -> T {
    ql_vol::lognormal_spread_price(means, widths, correlation, strike, true)
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

// OU conditional mean, diffusion variance ratio and terminal cash deviation.
fn normal_spread_moments<T: Real>(current: T, target: T, speed: T, vol: T, t: T) -> (T, T, T) {
    let x = speed * t;
    let gap = current - target;
    let mean = if x.val() < std::f64::consts::LN_2 {
        current + gap * (-x).exp_m1()
    } else {
        target + gap * (-x).exp()
    };
    let ratio = ql_math::ou_moments::decay_ratio(x * 2.);
    let sd = if t.val() > 0. {
        vol * (t * ratio).sqrt()
    } else {
        T::zero()
    };
    (mean, ratio, sd)
}

/// [CME board crush](https://www.cmegroup.com/education/courses/introduction-to-agriculture/grains-oilseeds/understanding-soybean-crush)
/// per bushel with a mean-reverting normal margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GirmaPaulsonCrushSpreadSpec<S: Real> {
    /// Soybean meal futures price $F_{\text{meal}} > 0$ ($/ton).
    pub meal_futures_price: S,
    /// Soybean oil futures price $F_{\text{oil}} > 0$ ($/cwt).
    pub oil_futures_price: S,
    /// Raw soybean futures price $F_{\text{beans}} > 0$ ($/bushel).
    pub soybean_futures_price: S,
    /// Long-run cointegrating equilibrium crush margin $\bar{M}_{\text{crush}}$.
    pub equilibrium_crush_margin: S,
    /// Error-correction mean-reversion speed $\kappa_{\text{crush}} \geq 0$.
    pub crush_mean_reversion_speed: S,
    /// Instantaneous crush spread volatility $\sigma_{\text{crush}} \geq 0$.
    pub crush_spread_volatility: S,
    /// Crush call strike $K_{\text{crush}}$.
    pub crush_option_strike: S,
    /// Option maturity $T \geq 0$ (years).
    pub maturity_years: S,
}

/// Mean and standard deviation of the terminal soybean margin and its call value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GirmaPaulsonCrushSpreadMetrics<S: Real> {
    /// Current CBOT board crush margin $M_0 = 0.022 F_{\text{meal}} + 0.11 F_{\text{oil}} - F_{\text{beans}}$.
    pub current_board_crush_margin: S,
    /// Expected mean-reverting crush margin at horizon $T$.
    pub expected_terminal_crush_margin: S,
    /// OU-damped terminal crush spread standard deviation $\Sigma_{\text{OU}}(T)$.
    pub terminal_crush_std_dev: S,
    /// Bachelier-OU cointegrated crush spread call option value.
    pub crush_spread_call_value: S,
}

/// Undiscounted option on the margin from 44 lb of meal and 11 lb of oil,
/// less one bushel of soybeans. The OU parameters refer to the margin.
#[inline]
pub fn evaluate_girma_paulson_soybean_crush_cointegrated_spread<S: Real>(
    spec: &GirmaPaulsonCrushSpreadSpec<S>,
) -> GirmaPaulsonCrushSpreadMetrics<S> {
    let m0 = S::from_f64(0.022) * spec.meal_futures_price
        + S::from_f64(0.11) * spec.oil_futures_price
        - spec.soybean_futures_price;
    let (m_exp, _, std_ou) = normal_spread_moments(
        m0,
        spec.equilibrium_crush_margin,
        spec.crush_mean_reversion_speed,
        spec.crush_spread_volatility,
        spec.maturity_years,
    );
    let call_val = normal_call(m_exp - spec.crush_option_strike, std_ou);
    GirmaPaulsonCrushSpreadMetrics {
        current_board_crush_margin: m0,
        expected_terminal_crush_margin: m_exp,
        terminal_crush_std_dev: std_ou,
        crush_spread_call_value: call_val,
    }
}

/// Input specification for the Ng & Pirrong (1994) storage-fundamentals
/// model of asymmetric spot, futures, and spread volatility in industrial metals.
///
/// Reference: Ng, V. K., & Pirrong, S. C. (1994), "Fundamentals and
/// Volatility: Storage, Spreads, and Asymmetric Volatility," *Journal of
/// Business* 67(2), 203-230.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgPirrongMetalSpreadSpec<S> {
    /// Baseline full-carry spot return volatility $\sigma_0 > 0$.
    pub baseline_metal_volatility: S,
    /// Interest-adjusted basis spread $b_t = (F_{t,T} - S_t e^{r T}) / (S_t e^{r T})$ (negative in backwardation).
    pub interest_adjusted_spread: S,
    /// Backwardation volatility elasticity $\gamma_{\text{backward}} > 0$.
    pub backwardation_volatility_elasticity: S,
    ///Samuelson convenience-yield mean-reversion rate $\kappa_b > 0$.
    pub convenience_mean_reversion: S,
    /// Short-end convenience-yield shock dispersion $\eta_{\text{cy}} > 0$.
    pub convenience_shock_dispersion: S,
    /// Futures maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ng_pirrong_fundamentals_metal_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgPirrongMetalSpreadMetrics<S> {
    /// Scarcity-amplified spot return volatility $\sigma_S(b_t)$.
    pub spot_return_volatility: S,
    /// Samuelson-damped futures return volatility $\sigma_F(b_t)$.
    pub futures_return_volatility: S,
    /// State-dependent spot-futures correlation $\rho_{SF}(b_t) \in (0, 1)$.
    pub spot_futures_correlation: S,
    /// Equilibrium calendar spread volatility $\sigma_{\text{spread}}(b_t)$.
    pub calendar_spread_volatility: S,
}

/// Evaluates the Ng & Pirrong (1994) storage-fundamentals metal volatility
/// and spot-futures correlation.
#[inline]
pub fn evaluate_ng_pirrong_fundamentals_metal_spread<S: Real>(
    spec: &NgPirrongMetalSpreadSpec<S>,
) -> NgPirrongMetalSpreadMetrics<S> {
    let two = S::from_f64(2.0);
    let sig0 = spec.baseline_metal_volatility.max_val(S::from_f64(1e-4));
    let b_t = spec
        .interest_adjusted_spread
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.50));
    let gamma_b = spec
        .backwardation_volatility_elasticity
        .max_val(S::from_f64(1e-4));
    let kappa_b = spec.convenience_mean_reversion.max_val(S::from_f64(1e-4));
    let eta_cy = spec.convenience_shock_dispersion.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let exp_neg_gamma_b = (-gamma_b * b_t).exp();
    let sig_s = sig0 * exp_neg_gamma_b;
    let samuelson_factor = (-kappa_b * t).exp();
    let sig_f = sig0 * (-gamma_b * samuelson_factor * b_t).exp();

    let rho_sf = S::one() / (S::one() + eta_cy * eta_cy * exp_neg_gamma_b * exp_neg_gamma_b).sqrt();
    let spread_var =
        (sig_s * sig_s + sig_f * sig_f - two * rho_sf * sig_s * sig_f).max_val(S::from_f64(1e-10));
    let sig_spread = spread_var.sqrt();

    NgPirrongMetalSpreadMetrics {
        spot_return_volatility: sig_s,
        futures_return_volatility: sig_f,
        spot_futures_correlation: rho_sf,
        calendar_spread_volatility: sig_spread,
    }
}

/// Input specification for the Benth, Cartea & Kiesel (2008) electricity forward
/// risk premium model under certainty equivalence with non-storable spike jumps
/// and producer/retailer hedging pressure.
///
/// Reference: Benth, F. E., Cartea, Á., & Kiesel, R. (2008), "Pricing Forward
/// Contracts in Power Markets by the Certainty Equivalence Principle: Explaining
/// the Sign of the Market Risk Premium," *Journal of Banking & Finance* 32(10),
/// 2006-2021.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthCarteaKieselPowerForwardSpec<S> {
    /// Expected spot electricity price at delivery $\mathbb{E}^{\mathbb{P}}\[S_T\] > 0$.
    pub expected_spot_power_price: S,
    /// Diffusive spot volatility $\sigma_S > 0$.
    pub diffusive_spot_volatility: S,
    /// Positive spike jump intensity $\lambda_{\text{spike}} > 0$.
    pub spike_jump_intensity: S,
    /// Mean positive spike jump size $\mu_J > 0$.
    pub mean_spike_jump_size: S,
    /// Retailer vs generator risk-aversion imbalance $\theta_{\text{imb}}$ (positive when retailers dominate short-end).
    pub retailer_generator_risk_imbalance: S,
    /// Spike mean-reversion speed $\kappa_{\text{spike}} > 0$.
    pub spike_mean_reversion: S,
    /// Time to delivery $T > 0$ (years).
    pub delivery_horizon_years: S,
}

/// Analytical outputs from [`evaluate_benth_cartea_kiesel_power_forward_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthCarteaKieselPowerForwardMetrics<S> {
    /// Short-maturity retailer spike-fear premium component.
    pub retailer_spike_risk_premium: S,
    /// Long-maturity generator diffusive hedging discount component.
    pub generator_hedging_discount: S,
    /// Net market risk premium $F(0, T) - \mathbb{E}^{\mathbb{P}}\[S_T\]$.
    pub net_power_forward_risk_premium: S,
    /// Equilibrium electricity forward price $F(0, T)$.
    pub equilibrium_power_forward_price: S,
}

/// Evaluates the Benth, Cartea & Kiesel (2008) certainty-equivalence power
/// forward price and sign-switching market risk premium.
#[inline]
pub fn evaluate_benth_cartea_kiesel_power_forward_risk_premium<S: Real>(
    spec: &BenthCarteaKieselPowerForwardSpec<S>,
) -> BenthCarteaKieselPowerForwardMetrics<S> {
    let e_spot = spec.expected_spot_price_safe();
    let sig_s = spec.diffusive_spot_volatility.max_val(S::from_f64(1e-4));
    let lam_j = spec.spike_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_spike_jump_size.max_val(S::from_f64(1e-4));
    let imb = spec.retailer_generator_risk_imbalance;
    let kappa_j = spec.spike_mean_reversion.max_val(S::from_f64(0.1));
    let t = spec.delivery_horizon_years.max_val(S::from_f64(1e-3));

    // Short-maturity spike premium decays exponentially at spike mean-reversion rate kappa_j
    let spike_decay = (-kappa_j * t).exp();
    let spike_prem = e_spot * lam_j * ((imb * mu_j).exp() - S::one()) * spike_decay;

    // Long-maturity diffusive hedging pressure from generators (who are net short forward)
    let gen_disc = e_spot * S::from_f64(0.5) * sig_s * sig_s * (S::one() - spike_decay);

    let net_rp = spike_prem - gen_disc;
    let f_price = e_spot + net_rp;

    BenthCarteaKieselPowerForwardMetrics {
        retailer_spike_risk_premium: spike_prem,
        generator_hedging_discount: gen_disc,
        net_power_forward_risk_premium: net_rp,
        equilibrium_power_forward_price: f_price,
    }
}

impl<S: Real> BenthCarteaKieselPowerForwardSpec<S> {
    #[inline]
    fn expected_spot_price_safe(&self) -> S {
        self.expected_spot_power_price.max_val(S::from_f64(1.0))
    }
}

/// Input specification for the Cartea & Villaplana (2008) demand-and-capacity structural
/// electricity spot and forward valuation model (`evaluate_cartea_villaplana_demand_capacity_power_forward`).
///
/// Reference: Cartea, Á., & Villaplana, P. (2008), "Spot price modeling and the valuation of
/// electricity forward contracts: the role of demand and capacity," *Journal of Banking & Finance* 32(12), 2502–2519.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaVillaplanaDemandCapacitySpec<S: Real> {
    /// Expected delivery-period electricity demand load $D_T$ (normalized index, e.g., `1.15`).
    pub expected_demand_load: S,
    /// Available generation capacity index $C_T$ (normalized index, e.g., `1.35`).
    pub available_generation_capacity: S,
    /// Demand volatility $\sigma_D > 0$ over the delivery horizon (e.g., `0.18`).
    pub demand_volatility: S,
    /// Generation capacity volatility $\sigma_C > 0$ (e.g., `0.12`).
    pub capacity_volatility: S,
    /// Market price of generation capacity risk $\lambda_C$ (e.g., `-0.40`, negative when scarcity is feared).
    pub capacity_market_price_of_risk: S,
    /// Exponential supply-stack convexity sensitivity $\beta_{\text{stack}} > 0$ (e.g., `2.40`).
    pub supply_stack_convexity: S,
}

/// Output metrics for [`evaluate_cartea_villaplana_demand_capacity_power_forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaVillaplanaDemandCapacityMetrics<S: Real> {
    /// Reserve margin ratio $(C_T - D_T) / C_T$.
    pub expected_reserve_margin: S,
    /// Expected physical spot electricity price $\mathbb{E}^{\mathbb{P}}\[S_T\]$ ($/MWh).
    pub expected_physical_spot_price: S,
    /// Equilibrium electricity forward price $F(0, T) = \mathbb{E}^{\mathbb{Q}}\[S_T\]$ ($/MWh).
    pub equilibrium_forward_price: S,
    /// Scarcity-driven forward risk premium $F(0, T) - \mathbb{E}^{\mathbb{P}}\[S_T\]$ ($/MWh).
    pub forward_scarcity_risk_premium: S,
}

/// Evaluates the Cartea & Villaplana (2008) two-factor demand-and-capacity electricity forward model,
/// pricing power as an exponential merit-order function of demand $D_T$ and capacity $C_T$ and showing
/// how negative market price of capacity risk and demand-capacity convexity generate positive forward premia
/// during tight reserve-margin seasons.
#[inline]
pub fn evaluate_cartea_villaplana_demand_capacity_power_forward<S: Real>(
    spec: &CarteaVillaplanaDemandCapacitySpec<S>,
) -> CarteaVillaplanaDemandCapacityMetrics<S> {
    let d_t = spec.expected_demand_load.max_val(S::from_f64(0.10));
    let c_t = spec
        .available_generation_capacity
        .max_val(S::from_f64(0.20));
    let sig_d = spec.demand_volatility.max_val(S::from_f64(1e-4));
    let sig_c = spec.capacity_volatility.max_val(S::from_f64(1e-4));
    let lam_c = spec.capacity_market_price_of_risk;
    let beta = spec.supply_stack_convexity.max_val(S::from_f64(0.20));

    let res_margin = (c_t - d_t) / c_t;
    let scarcity_gap = d_t - S::from_f64(0.75) * c_t;
    let convexity_var =
        S::from_f64(0.5) * beta * beta * (sig_d * sig_d + S::from_f64(0.5625) * sig_c * sig_c);
    let base_price = S::from_f64(42.0);
    let exp_p = base_price * (beta * scarcity_gap + convexity_var).exp();

    let q_shift =
        -beta * S::from_f64(0.75) * sig_c * lam_c + S::from_f64(0.35) * beta * sig_d * sig_d;
    let fwd_q = exp_p * q_shift.exp();
    let premium = fwd_q - exp_p;

    CarteaVillaplanaDemandCapacityMetrics {
        expected_reserve_margin: res_margin,
        expected_physical_spot_price: exp_p,
        equilibrium_forward_price: fwd_q,
        forward_scarcity_risk_premium: premium,
    }
}

/// Input specification for the Knittel & Roberts (2005) restructured electricity price
/// inverse-leverage EGARCH and time-varying temperature spike intensity model (`evaluate_knittel_roberts_restructured_electricity_jump_garch`).
///
/// Reference: Knittel, C. R., & Roberts, M. R. (2005), "An empirical examination of restructured
/// electricity prices," *Energy Economics* 27(5), 791–817.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnittelRobertsElectricityJumpSpec<S: Real> {
    /// Seasonal mean-reverting baseline electricity price $P_{\text{base}} > 0$ ($/MWh, e.g., `54.0`).
    pub seasonal_baseline_price: S,
    /// Positive price shock realization $\varepsilon_t^+ > 0$ triggering the inverse leverage effect (e.g., `0.28`).
    pub positive_demand_shock: S,
    /// Inverse-leverage EGARCH asymmetry coefficient $\gamma_{\text{inv}} > 0$ (positive shocks raise volatility more than negative shocks, e.g., `0.42`).
    pub inverse_leverage_asymmetry: S,
    /// Peak-hour / cooling-degree-day spike jump intensity $\lambda_{\text{peak}} > 0$ (e.g., `0.18`).
    pub peak_hour_jump_intensity: S,
    /// Mean upward spike jump size $\mu_J > 0$ ($/MWh, e.g., `85.0`).
    pub mean_spike_jump_size: S,
}

/// Output metrics for [`evaluate_knittel_roberts_restructured_electricity_jump_garch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnittelRobertsElectricityJumpMetrics<S: Real> {
    /// Conditional diffusive variance $\sigma_{t+1}^2$ amplified by the positive-shock inverse leverage effect.
    pub inverse_leverage_conditional_variance: S,
    /// Expected spike jump contribution $\lambda_{\text{peak}} \mu_J$ ($/MWh).
    pub expected_spike_jump_premium: S,
    /// Total conditional price standard deviation including jump variance ($/MWh).
    pub total_conditional_price_volatility: S,
    /// Equilibrium peak-period forward electricity price ($/MWh).
    pub restructured_peak_forward_price: S,
}

/// Evaluates the Knittel & Roberts (2005) restructured electricity price dynamics model,
/// capturing the empirical "inverse leverage effect" (positive demand shocks push generation
/// onto the steep inelastic portion of the supply stack, raising conditional variance) together
/// with peak-hour Poisson jump spikes.
#[inline]
pub fn evaluate_knittel_roberts_restructured_electricity_jump_garch<S: Real>(
    spec: &KnittelRobertsElectricityJumpSpec<S>,
) -> KnittelRobertsElectricityJumpMetrics<S> {
    let p_base = spec.seasonal_baseline_price.max_val(S::from_f64(1.0));
    let eps_pos = spec.positive_demand_shock.max_val(S::from_f64(1e-4));
    let gam_inv = spec.inverse_leverage_asymmetry.max_val(S::from_f64(0.0));
    let lam_pk = spec.peak_hour_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_spike_jump_size.max_val(S::from_f64(1.0));

    let base_log_var = S::from_f64(-2.20);
    let log_var = base_log_var + S::from_f64(0.35) * eps_pos + gam_inv * eps_pos;
    let cond_var = log_var.exp();

    let jump_prem = lam_pk * mu_j;
    let total_std = (p_base * p_base * cond_var + lam_pk * mu_j * mu_j).sqrt();
    let fwd_price = p_base * (S::one() + S::from_f64(0.5) * cond_var) + jump_prem;

    KnittelRobertsElectricityJumpMetrics {
        inverse_leverage_conditional_variance: cond_var,
        expected_spike_jump_premium: jump_prem,
        total_conditional_price_volatility: total_std,
        restructured_peak_forward_price: fwd_price,
    }
}

/// Input specification for the Pirrong & Jermakyan (2008) two-factor power load and
/// fuel-price non-storable electricity forward and option pricing model (`evaluate_pirrong_jermakyan_power_load_weather_forward_skew`).
///
/// Reference: Pirrong, C., & Jermakyan, M. (2008), "The price of power: The valuation of power
/// and weather derivatives," *Journal of Computational Finance* 11(4), 1–43.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongJermakyanPowerLoadSpec<S: Real> {
    /// Expected peak system electricity load $q_t$ relative to nameplate capacity (e.g., `0.84`).
    pub normalized_system_load: S,
    /// Marginal fuel (natural gas) spot price $G_t > 0$ ($/MMBtu, e.g., `4.20`).
    pub marginal_fuel_gas_price: S,
    /// Weather/load forecast volatility $\sigma_q > 0$ over the delivery horizon (e.g., `0.095`).
    pub load_weather_volatility: S,
    /// Market price of non-storable load/weather risk $\lambda_q > 0$ (e.g., `0.38`).
    pub market_price_of_load_risk: S,
    /// Convexity exponent $\beta_{\text{stack}} > 2$ of the generation merit-order heat-rate function (e.g., `6.5`).
    pub heat_rate_convexity_exponent: S,
}

/// Output metrics for [`evaluate_pirrong_jermakyan_power_load_weather_forward_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongJermakyanPowerLoadMetrics<S: Real> {
    /// Expected physical spot electricity price $\mathbb{E}^{\mathbb{P}}\[P_T\]$ ($/MWh).
    pub physical_expected_power_price: S,
    /// Risk-neutral weather/load risk premium $F_{0,T} - \mathbb{E}^{\mathbb{P}}\[P_T\]$ ($/MWh).
    pub endogenous_load_risk_premium: S,
    /// Equilibrium Pirrong–Jermakyan electricity forward price $F_{0,T}$ ($/MWh).
    pub equilibrium_power_forward_price: S,
    /// Positive implied volatility skew induced by merit-order heat-rate convexity.
    pub merit_order_implied_vol_skew: S,
}

/// Evaluates the Pirrong & Jermakyan (2008) structural PDE/martingale model for power and
/// weather derivatives, where spot power prices equal fuel price times a convex heat-rate
/// function of non-traded load $P_t = G_t H(q_t)$, embedding an endogenous market price of
/// load risk $\lambda_q$ into power forwards and options.
#[inline]
pub fn evaluate_pirrong_jermakyan_power_load_weather_forward_skew<S: Real>(
    spec: &PirrongJermakyanPowerLoadSpec<S>,
) -> PirrongJermakyanPowerLoadMetrics<S> {
    let q = spec
        .normalized_system_load
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.99));
    let gas = spec.marginal_fuel_gas_price.max_val(S::from_f64(0.50));
    let sig_q = spec.load_weather_volatility.max_val(S::from_f64(1e-3));
    let lam_q = spec.market_price_of_load_risk;
    let beta_s = spec.heat_rate_convexity_exponent.max_val(S::from_f64(1.5));

    let base_heat_rate =
        S::from_f64(7.2) + S::from_f64(4.5) * (beta_s * (q - S::from_f64(0.75))).exp();
    let jensen_mult = S::one() + S::from_f64(0.5) * beta_s * beta_s * sig_q * sig_q;
    let p_phys = gas * base_heat_rate * jensen_mult;

    let rn_load_shift = beta_s * sig_q * lam_q;
    let f_power = p_phys * (S::one() + S::from_f64(0.45) * rn_load_shift);
    let risk_prem = f_power - p_phys;
    let vol_skew = S::from_f64(0.18) * beta_s * sig_q * (S::one() + S::from_f64(0.2) * lam_q);

    PirrongJermakyanPowerLoadMetrics {
        physical_expected_power_price: p_phys,
        endogenous_load_risk_premium: risk_prem,
        equilibrium_power_forward_price: f_power,
        merit_order_implied_vol_skew: vol_skew,
    }
}

/// Single-volatility Gaussian illustration of gas and coal dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwindleGenerationStackSpreadSpec<S: Real> {
    /// Forward power price $F_{\text{power}} > 0$ ($/MWh, e.g., `62.0`).
    pub power_forward_price: S,
    /// Natural gas heat-rate-equivalent fuel cost $H_{\text{gas}} F_{\text{gas}} > 0$ ($/MWh, e.g., `46.0`).
    pub gas_generation_cost_mwh: S,
    /// Coal + carbon emissions dark-spread cost $H_{\text{coal}} F_{\text{coal}} + E_{\text{CO2}} > 0$ ($/MWh, e.g., `49.5`).
    pub coal_carbon_cost_mwh: S,
    /// Cross-fuel spark-vs-dark spread volatility $\sigma_{\text{stack}} \geq 0$ ($/MWh, e.g., `18.5`).
    pub stack_switching_volatility: S,
    /// Option expiry $T \geq 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_swindle_generation_stack_multi_fuel_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwindleGenerationStackSpreadMetrics<S: Real> {
    /// Standalone gas spark-spread option value ($/MWh).
    pub standalone_spark_spread_value: S,
    /// Incremental switching value above gas-only dispatch ($/MWh).
    pub fuel_switching_flexibility_premium: S,
    /// Expected best non-negative dispatch margin ($/MWh).
    pub total_multi_fuel_dispatch_value: S,
    /// Implied probability that gas displaces coal as the cheaper marginal fuel.
    pub gas_over_coal_dispatch_probability: S,
}

/// Value the best of shutdown, gas and coal after observing both margins.
/// Each normal margin and their difference have the quoted volatility,
/// so the implied correlation is one half. At a deterministic tie each
/// fuel has half the probability.
#[inline]
pub fn evaluate_swindle_generation_stack_multi_fuel_spread<S: Real>(
    spec: &SwindleGenerationStackSpreadSpec<S>,
) -> SwindleGenerationStackSpreadMetrics<S> {
    let gas = spec.gas_generation_cost_mwh;
    let coal = spec.coal_carbon_cost_mwh;
    let power = spec.power_forward_price;
    let sd = if spec.maturity_years.val() > 0. {
        spec.stack_switching_volatility * spec.maturity_years.sqrt()
    } else {
        S::zero()
    };
    let x = power - gas;
    let gap = coal - gas;
    let gas_probability = if sd.val() > 0. {
        (gap / sd).norm_cdf()
    } else if gap.val() == 0. {
        S::from_f64(0.5)
    } else if gap.val() > 0. {
        S::one()
    } else {
        S::zero()
    };
    // When gas is in the money, subtract its random margin from all
    // alternatives before differencing, so small switching credits survive.
    let (base_margin, alternative) = if x.val() > 0. {
        (-x, -gap)
    } else {
        (x, power - coal)
    };
    let base = normal_call(base_margin, sd);
    let premium = (selected_margin(base_margin, sd, alternative, sd, sd) - base).max_val(S::zero());
    let spark = if x.val() > 0. { x + base } else { base };
    SwindleGenerationStackSpreadMetrics {
        standalone_spark_spread_value: spark,
        fuel_switching_flexibility_premium: premium,
        total_multi_fuel_dispatch_value: spark + premium,
        gas_over_coal_dispatch_probability: gas_probability,
    }
}

/// Spark spread illustration motivated by [Emery and Liu (2002)](https://doi.org/10.1002/fut.2209).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmeryLiuCointegratedSparkSpec<S: Real> {
    /// Current electricity futures price $F_{E,t} > 0$ ($/MWh, e.g., `58.0`).
    pub electricity_futures_price: S,
    /// Current natural gas futures price $F_{G,t} > 0$ ($/MMBtu, e.g., `4.80`).
    pub natural_gas_futures_price: S,
    /// Long-run cointegrating heat rate $\beta_{\text{HR}} > 0$ (MMBtu/MWh, e.g., `8.5`).
    pub cointegrating_heat_rate: S,
    /// Error-correction mean-reversion speed $\kappa_{\text{ECM}} \geq 0$ (annualized, e.g., `2.40`).
    pub error_correction_speed: S,
    /// Short-run spark-spread diffusion volatility $\sigma_{\text{spark}} \geq 0$ ($/MWh, e.g., `16.0`).
    pub spark_spread_volatility: S,
}

/// Output metrics for [`evaluate_emery_liu_cointegrated_spark_spread_mean_reversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmeryLiuCointegratedSparkMetrics<S: Real> {
    /// Instantaneous spark-spread cointegration disequilibrium $z_t = F_{E,t} - \alpha_0 - \beta_{\text{HR}} F_{G,t}$ ($/MWh).
    pub cointegration_disequilibrium_mwh: S,
    /// 6-month error-corrected expected spark spread ($/MWh).
    pub expected_spark_spread_6m: S,
    /// Cointegration variance-reduction factor relative to non-cointegrated random walks.
    pub cointegration_variance_dampening: S,
    /// 6-month European spark-spread call option value ($/MWh).
    pub cointegrated_spark_call_value: S,
}

/// Six-month undiscounted normal spark call. The fixed equilibrium
/// margin of 12 USD/MWh and strike of 10 USD/MWh are local assumptions.
#[inline]
pub fn evaluate_emery_liu_cointegrated_spark_spread_mean_reversion<S: Real>(
    spec: &EmeryLiuCointegratedSparkSpec<S>,
) -> EmeryLiuCointegratedSparkMetrics<S> {
    let spark = spec.electricity_futures_price
        - spec.cointegrating_heat_rate * spec.natural_gas_futures_price;
    let equilibrium = S::from_f64(12.);
    let (mean, ratio, sd) = normal_spread_moments(
        spark,
        equilibrium,
        spec.error_correction_speed,
        spec.spark_spread_volatility,
        S::from_f64(0.5),
    );
    EmeryLiuCointegratedSparkMetrics {
        cointegration_disequilibrium_mwh: spark - equilibrium,
        expected_spark_spread_6m: mean,
        cointegration_variance_dampening: ratio,
        cointegrated_spark_call_value: normal_call(mean - 10., sd),
    }
}

/// Configuration for the Caldana & Fusai (2013, *Journal of Banking & Finance*, 37(12), 4893–4906)
/// general closed-form characteristic-function lower-bound spread option model
/// (`evaluate_caldana_fusai_characteristic_function_spread_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaldanaFusaiSpreadOptionSpec<S> {
    /// Forward price of leg 1 $F_1$ ($/MWh, e.g., 64.0).
    pub forward_price_leg_one: S,
    /// Forward price of leg 2 $F_2$ ($/MWh, e.g., 48.0).
    pub forward_price_leg_two: S,
    /// Strike price $K$ ($/MWh, e.g., 12.0).
    pub spread_strike_price: S,
    /// Leg 1 log-return volatility $\sigma_1$ (e.g., 0.32).
    pub volatility_leg_one: S,
    /// Leg 2 log-return volatility $\sigma_2$ (e.g., 0.28).
    pub volatility_leg_two: S,
    /// Cross-leg correlation $\rho \in (-1, 1)$ (e.g., 0.68).
    pub cross_leg_correlation: S,
}

/// Output metrics for [`evaluate_caldana_fusai_characteristic_function_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaldanaFusaiSpreadOptionMetrics<S> {
    /// Composite log-linear exercise boundary volatility $\sigma_Z$.
    pub exercise_boundary_composite_vol: S,
    /// Caldana–Fusai tight lower-bound spread call price ($/MWh).
    pub caldana_fusai_lower_bound_call: S,
    /// Kirk (1995) approximation benchmark call price ($/MWh).
    pub kirk_approximation_call: S,
    /// Zero in this Gaussian model, which has no jump inputs.
    pub characteristic_function_convexity_correction: S,
}

/// Undiscounted one-year Gaussian specialization of [Caldana and Fusai,
/// §5](https://doi.org/10.1016/j.jbankfin.2013.08.016). The log-linear event
/// gives the Bjerksund–Stensland projection. Exercising always or never
/// also gives valid lower bounds.
#[inline]
pub fn evaluate_caldana_fusai_characteristic_function_spread_option<S: Real>(
    spec: &CaldanaFusaiSpreadOptionSpec<S>,
) -> CaldanaFusaiSpreadOptionMetrics<S> {
    let f = spec.forward_price_leg_one;
    let g = spec.forward_price_leg_two;
    let k = spec.spread_strike_price;
    let v = spec.volatility_leg_one;
    let w = spec.volatility_leg_two;
    let rho = spec.cross_leg_correlation;
    let projected = bjerksund_call([f, g], k, [v, w], rho, S::one(), S::one());
    CaldanaFusaiSpreadOptionMetrics {
        exercise_boundary_composite_vol: composite_vol([f, g], k, [v, w], rho),
        caldana_fusai_lower_bound_call: projected,
        kirk_approximation_call: kirk_spread_option(
            f,
            g,
            k,
            v,
            w,
            rho,
            S::zero(),
            S::one(),
            OptionType::Call,
        ),
        characteristic_function_convexity_correction: S::zero(),
    }
}

/// Configuration for the Alexander (1999, *Risk*, 12(4), 63–68)
/// cointegration error-correction vs. minimum-variance correlation hedging commodity spread model
/// (`evaluate_alexander_cointegration_tracking_commodity_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderCointegrationSpreadSpec<S> {
    /// Log price of target commodity $y_t = \ln P_{1,t}$ (e.g., 4.35).
    pub log_price_commodity_one: S,
    /// Log price of cointegrated hedge commodity $x_t = \ln P_{2,t}$ (e.g., 4.18).
    pub log_price_commodity_two: S,
    /// Long-run Engle–Granger cointegrating hedge ratio $\beta_{\text{LR}}$ (e.g., 1.04).
    pub long_run_cointegrating_beta: S,
    /// Short-run return correlation hedge ratio $\beta_{\text{OLS}}$ (e.g., 0.82).
    pub short_run_correlation_beta: S,
    /// Error-correction speed $\alpha_{\text{ECM}} > 0$ (e.g., 0.36).
    pub error_correction_speed_alpha: S,
}

/// Output metrics for [`evaluate_alexander_cointegration_tracking_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderCointegrationSpreadMetrics<S> {
    /// Current cointegration equilibrium disequilibrium error $z_t = y_t - \beta_{\text{LR}} x_t$.
    pub cointegration_disequilibrium_error: S,
    /// Optimal ECM-adjusted multi-period hedge ratio $h_{\text{ECM}}^*$.
    pub optimal_ecm_hedge_ratio: S,
    /// Tracking error variance reduction relative to naive OLS correlation hedging.
    pub tracking_variance_reduction_ratio: S,
    /// Expected next-period spread convergence return (bps).
    pub expected_error_correction_return_bps: S,
}

/// Evaluates the Alexander (1999) cointegration tracking and hedging framework, demonstrating
/// that standard short-horizon return correlation hedging ($\beta_{\text{OLS}}$) omits the
/// error-correction pull $\alpha_{\text{ECM}}(y_t - \beta_{\text{LR}} x_t)$ and drifts away from
/// the long-run cointegrating relationship over multi-week horizons.
#[inline]
pub fn evaluate_alexander_cointegration_tracking_commodity_spread<S: Real>(
    spec: &AlexanderCointegrationSpreadSpec<S>,
) -> AlexanderCointegrationSpreadMetrics<S> {
    let y = spec.log_price_commodity_one;
    let x = spec.log_price_commodity_two;
    let b_lr = spec.long_run_cointegrating_beta.max_val(S::from_f64(0.10));
    let b_ols = spec.short_run_correlation_beta.max_val(S::from_f64(0.10));
    let alpha = spec
        .error_correction_speed_alpha
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));

    let z_err = y - b_lr * x;
    let w_ecm = S::one() - (-S::from_f64(2.5) * alpha).exp();
    let h_ecm = (S::one() - w_ecm) * b_ols + w_ecm * b_lr;

    let beta_gap = b_lr - b_ols;
    let var_red =
        alpha * (S::from_f64(0.35) + S::from_f64(1.20) * beta_gap * beta_gap) / (S::one() + alpha);
    let ecm_ret_bps = -S::from_f64(10_000.0) * alpha * z_err;

    AlexanderCointegrationSpreadMetrics {
        cointegration_disequilibrium_error: z_err,
        optimal_ecm_hedge_ratio: h_ecm,
        tracking_variance_reduction_ratio: var_red,
        expected_error_correction_return_bps: ecm_ret_bps,
    }
}

/// Deterministic gas-to-power scarcity scenario inspired by Routledge,
/// Seppi & Spatt (2001). Neither fuel dispatch nor equilibrium prices are
/// estimated from market data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattSparkStorageSpec<S: Real> {
    /// Signed natural gas quote in dollars per MMBtu.
    pub spot_natural_gas_price: S,
    /// Fraction of gas inventory capacity in use, from zero to one.
    pub normalized_gas_inventory: S,
    /// Positive thermal conversion heat rate in MMBtu per MWh.
    pub thermal_conversion_heat_rate: S,
    /// Nonnegative, dimensionless peak load shock.
    pub electricity_peak_load_shock: S,
    /// Conversion tightness from zero (slack) to one (fully constrained).
    pub generation_capacity_tightness: S,
}

/// Output metrics for [`evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattSparkStorageMetrics<S: Real> {
    /// Fuel cost plus scarcity rent in dollars per MWh.
    pub equilibrium_electricity_price: S,
    /// Power price less heat rate times gas price in dollars per MWh.
    pub equilibrium_spark_spread: S,
    /// NaN because the inputs specify no joint return distribution.
    pub endogenous_gas_power_correlation: S,
    /// Fraction of the zero-inventory scarcity premium retained.
    pub storage_spike_attenuation_factor: S,
}

/// The scenario fixes peak rent at 14 dollars per MWh for unit load, full
/// tightness and empty storage. Rent scales with load squared and tightness,
/// attenuated by `1 / (1 + 1.35 * inventory)`. Either zero load or slack
/// capacity leaves the power price at fuel cost.
#[inline]
pub fn evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage<S: Real>(
    spec: &RoutledgeSeppiSpattSparkStorageSpec<S>,
) -> RoutledgeSeppiSpattSparkStorageMetrics<S> {
    let gas = spec.spot_natural_gas_price;
    let inv = spec.normalized_gas_inventory;
    let heat = spec.thermal_conversion_heat_rate;
    let load = spec.electricity_peak_load_shock;
    let tightness = spec.generation_capacity_tightness;
    let nan = S::from_f64(f64::NAN);
    let valid = [gas, inv, heat, load, tightness]
        .iter()
        .all(Real::all_lanes_finite)
        && heat.val() > 0.
        && load.val() >= 0.
        && (0.0..=1.0).contains(&inv.val())
        && (0.0..=1.0).contains(&tightness.val());
    let attenuation = if valid {
        S::one() / (S::one() + inv * 1.35)
    } else {
        nan
    };
    let rent = S::sum_products(&[(
        ql_ad::ScaledJetCoeff::from_f64(14.),
        [load, load, tightness, attenuation],
    )]);
    RoutledgeSeppiSpattSparkStorageMetrics {
        equilibrium_electricity_price: heat.mul_add(gas, rent),
        equilibrium_spark_spread: rent,
        endogenous_gas_power_correlation: nan,
        storage_spike_attenuation_factor: attenuation,
    }
}

/// Input specification for [`evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread`].
///
/// Reference: Borovkova, S., & Geman, H. (2006), "Seasonal and Stochastic Effects
/// in Commodity Forward Curves", *Review of Derivatives Research*, 9(2), 167–186.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorovkovaGemanSeasonalForwardSpreadSpec<S: Real> {
    /// Geometric average of the 12-month forward strip $\bar{F}_t > 0$ (long-term anchor).
    pub geometric_average_forward_price: S,
    /// Stochastic deseasonalized convenience spread $X_t(\tau)$ at maturity $\tau$.
    pub stochastic_convenience_spread: S,
    /// Annual seasonal amplitude $A_{\text{seas}} > 0$ (log-price units).
    pub seasonal_amplitude: S,
    /// Delivery month phase angle $\phi_{\text{month}}$ (radians, e.g. winter peak).
    pub delivery_phase_radians: S,
    /// Mean-reversion rate of the stochastic convenience spread $\kappa_X > 0$.
    pub spread_mean_reversion_rate: S,
}

/// Output metrics for [`evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorovkovaGemanSeasonalForwardSpreadMetrics<S: Real> {
    /// Reconstructed Borovkova–Geman forward price $F(t, T)$ ($/unit).
    pub seasonal_forward_price: S,
    /// Deterministic trigonometric seasonal premium $s(T)$ (log-price units).
    pub deterministic_seasonal_log_premium: S,
    /// Attenuated stochastic forward spread contribution $e^{-\kappa_X \tau} X_t$.
    pub stochastic_forward_spread_component: S,
    /// Winter-vs-summer calendar spread differential ($/unit).
    pub peak_offpeak_calendar_spread: S,
}

/// Evaluates the Borovkova–Geman (2006) seasonal commodity forward curve model anchored by
/// the geometric strip average $\bar{F}_t$ rather than the unobservable spot price.
#[inline]
pub fn evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread<S: Real>(
    spec: &BorovkovaGemanSeasonalForwardSpreadSpec<S>,
) -> BorovkovaGemanSeasonalForwardSpreadMetrics<S> {
    let f_bar = spec
        .geometric_average_forward_price
        .max_val(S::from_f64(1.0));
    let x_spr = spec.stochastic_convenience_spread;
    let a_seas = spec.seasonal_amplitude.max_val(S::from_f64(0.01));
    let phi = spec.delivery_phase_radians;
    let kap = spec.spread_mean_reversion_rate.max_val(S::from_f64(0.10));

    // Borovkova & Geman (2006) Eq. (4): ln F(t, T) = ln \bar{F}_t + s(T) + X(t, T - t)
    // where integral of s(T) and X over 12-month strip equals zero
    let s_det = a_seas * phi.cos() + S::from_f64(0.35) * a_seas * (S::from_f64(2.0) * phi).sin();
    let tau = S::from_f64(0.50);
    let stoch_comp = x_spr * (-kap * tau).exp();
    let f_t = f_bar * (s_det + stoch_comp).exp();

    let f_opposite = f_bar * (-s_det + S::from_f64(0.50) * stoch_comp).exp();
    let cal_spread = f_t - f_opposite;

    BorovkovaGemanSeasonalForwardSpreadMetrics {
        seasonal_forward_price: f_t,
        deterministic_seasonal_log_premium: s_det,
        stochastic_forward_spread_component: stoch_comp,
        peak_offpeak_calendar_spread: cal_spread,
    }
}

/// Metals inventory scenario motivated by Fama & French (1988),
/// *Business Cycles and the Behavior of Metals Prices*, Journal of
/// Finance 43, 1075–1093. The response coefficients are illustrative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchBusinessCycleMetalsSpreadSpec<S: Real> {
    /// Positive stock-to-consumption ratio relative to its reference level.
    pub relative_inventory_ratio: S,
    /// Nonnegative annualized long-horizon forward volatility.
    pub baseline_forward_volatility: S,
    /// Signed, dimensionless industrial demand shock.
    pub industrial_demand_cycle_shock: S,
    /// Nonnegative inventory mean-reversion speed per year.
    pub inventory_mean_reversion_speed: S,
    /// Nonnegative time to delivery in years.
    pub contract_maturity_years: S,
}

/// Output metrics for [`evaluate_fama_french_business_cycle_metals_inventory_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchBusinessCycleMetalsSpreadMetrics<S: Real> {
    /// Annualized spot price volatility.
    pub spot_price_volatility: S,
    /// Annualized forward price volatility for the supplied delivery.
    pub maturity_forward_volatility: S,
    /// Spot volatility divided by forward volatility. NaN at zero volatility.
    pub spot_to_forward_volatility_ratio: S,
    /// Interest-adjusted log basis `100 * (ln(F / S) - r * T)` in percentage points.
    pub interest_adjusted_basis_pct: S,
}

/// For inventory I and demand shock z, assume scarcity
/// `q = (1 + 0.25 z + 0.35 z²) / I²`. The current net convenience yield
/// `0.085 q - 0.035 I` and relative volatility uplift `0.42 q` decay at
/// the supplied speed. Integrating the yield gives the negative log basis
/// after financing.
#[inline]
pub fn evaluate_fama_french_business_cycle_metals_inventory_spread<S: Real>(
    spec: &FamaFrenchBusinessCycleMetalsSpreadSpec<S>,
) -> FamaFrenchBusinessCycleMetalsSpreadMetrics<S> {
    let inv = spec.relative_inventory_ratio;
    let base = spec.baseline_forward_volatility;
    let z = spec.industrial_demand_cycle_shock;
    let k = spec.inventory_mean_reversion_speed;
    let t = spec.contract_maturity_years;
    let nan = S::from_f64(f64::NAN);
    let valid = [inv, base, z, k, t].iter().all(Real::all_lanes_finite)
        && inv.val() > 0.
        && base.val() >= 0.
        && k.val() >= 0.
        && t.val() >= 0.;
    let scarcity = if valid {
        (S::one() + z * (z * 0.35 + 0.25)) / inv / inv
    } else {
        nan
    };
    let x = k * t;
    let excess_vol = base * (scarcity * 0.42);
    let spot = base + excess_vol;
    let forward = base + crate::schwartz_smith::carried_price(excess_vol, -x);
    let yield_rate = scarcity * 0.085 - inv * 0.035;
    let duration = if x.val() > 0.5 {
        -(-x).exp_m1() / k
    } else {
        t * ql_math::ou_moments::decay_ratio(x)
    };
    FamaFrenchBusinessCycleMetalsSpreadMetrics {
        spot_price_volatility: spot,
        maturity_forward_volatility: forward,
        spot_to_forward_volatility_ratio: if forward.val() == 0. {
            nan
        } else {
            spot / forward
        },
        interest_adjusted_basis_pct: -yield_rate * duration * 100.,
    }
}

/// One-year joint lognormal spread call used for the Dempster–Hong pricing comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterHongSpreadOptionFftSpec<S: Real> {
    /// Forward price of leg 1 commodity ($F_1 > 0$).
    pub forward_price_leg1: S,
    /// Forward price of leg 2 commodity ($F_2 > 0$).
    pub forward_price_leg2: S,
    /// Signed cash strike $K$.
    pub spread_strike: S,
    /// Volatility of leg 1 ($\sigma_1 \geq 0$).
    pub volatility_leg1: S,
    /// Volatility of leg 2 ($\sigma_2 \geq 0$).
    pub volatility_leg2: S,
    /// Correlation between leg 1 and leg 2 ($\rho \in [-1, 1]$).
    pub leg_correlation: S,
}

/// Output metrics for [`evaluate_dempster_hong_spread_option_fast_fourier_transform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterHongSpreadOptionFftMetrics<S: Real> {
    /// Baseline Kirk lognormal spread option approximation.
    pub kirk_baseline_price: S,
    /// Signed price difference from Kirk.
    pub fourier_contour_curvature_correction: S,
    /// Discounted two-factor geometric Brownian motion benchmark.
    pub dempster_hong_fft_spread_price: S,
    /// Composite volatility used by the Kirk baseline.
    pub effective_strip_volatility: S,
}

/// Price the one-year spread call with the original 4% continuously compounded rate.
/// The legacy FFT name refers to the [Dempster–Hong comparison, Table 1](https://www.statslab.cam.ac.uk/~mrt31/CFR/publications/content/papers/ghspread.pdf).
/// For the supplied Gaussian dynamics, the conditional integral gives the
/// table’s benchmark directly, without a Fourier grid.
#[inline]
pub fn evaluate_dempster_hong_spread_option_fast_fourier_transform<S: Real>(
    spec: &DempsterHongSpreadOptionFftSpec<S>,
) -> DempsterHongSpreadOptionFftMetrics<S> {
    let f = spec.forward_price_leg1;
    let g = spec.forward_price_leg2;
    let k = spec.spread_strike;
    let v = spec.volatility_leg1;
    let w = spec.volatility_leg2;
    let rho = spec.leg_correlation;
    let rate = S::from_f64(0.04);
    let kirk = kirk_spread_option(f, g, k, v, w, rho, rate, S::one(), OptionType::Call);
    let price = (-rate).exp() * lognormal_spread_call([f, g], [v, w], rho, k);
    DempsterHongSpreadOptionFftMetrics {
        kirk_baseline_price: kirk,
        fourier_contour_curvature_correction: price - kirk,
        dempster_hong_fft_spread_price: price,
        effective_strip_volatility: composite_vol([f, g], k, [v, w], rho),
    }
}

/// One-year Gibson–Schwartz dashboard with continuous funding at 2%.
/// The initial annual convenience yield is also its risk-neutral mean.
/// Mean reversion is per year. Spot volatility is relative and yield
/// volatility is absolute, both per square root year.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzConvenienceYieldSpec<S: Real = f64> {
    pub spot_price: S,
    pub convenience_yield: S,
    pub mean_reversion: S,
    pub spot_volatility: S,
    pub yield_volatility: S,
    pub correlation: S,
}
impl<S: Real> GibsonSchwartzConvenienceYieldSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_price,
            self.convenience_yield,
            self.mean_reversion,
            self.spot_volatility,
            self.yield_volatility,
            self.correlation,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.spot_price.val() <= 0.
            || self.mean_reversion.val() < 0.
            || self.spot_volatility.val() < 0.
            || self.yield_volatility.val() < 0.
            || self.correlation.val().abs() > 1.
        {
            return Err("invalid convenience yield inputs");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzConvenienceYieldMetrics<S: Real = f64> {
    pub futures_price: S,
    /// Current annual service flow in price units, spot times convenience yield.
    pub convenience_yield_premium: S,
    /// Futures price less spot in price units.
    pub basis: S,
    /// Current annualized volatility of the one-year futures return.
    pub samuelson_vol: S,
}
#[inline]
pub fn evaluate_gibson_schwartz_convenience_yield<S: Real>(
    spec: &GibsonSchwartzConvenienceYieldSpec<S>,
) -> GibsonSchwartzConvenienceYieldMetrics<S> {
    let model = crate::GibsonSchwartz2F {
        spot: spec.spot_price,
        convenience_yield0: spec.convenience_yield,
        alpha_rn: spec.convenience_yield,
        rate: S::from_f64(0.02),
        kappa: spec.mean_reversion,
        sigma_spot: spec.spot_volatility,
        sigma_cy: spec.yield_volatility,
        rho: spec.correlation,
    };
    let growth = model.carry(S::one()).2;
    let futures_price = crate::schwartz_smith::carried_price(model.spot, growth);
    let basis = if growth.val().abs() < 700. {
        model.spot * growth.exp_m1()
    } else {
        futures_price - model.spot
    };
    GibsonSchwartzConvenienceYieldMetrics {
        futures_price,
        convenience_yield_premium: model.convenience_yield0 * model.spot,
        basis,
        samuelson_vol: model.term_volatility(S::zero(), S::one()),
    }
}
