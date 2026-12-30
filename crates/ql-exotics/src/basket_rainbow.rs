#![allow(clippy::excessive_precision)]
use crate::spread_engines::{basket_unit, weighted_growth_gap};
use crate::worstof_resettable_fva_and_autohedge::{validate_and_cholesky_corr, validate_corr};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, sum_products, try_ift_lift_1d_iterated};
use ql_math::scaled_math::log_ratio;
use ql_math::{correlated_difference_std_dev, normal_cdf_increment};
use ql_vol::{black_scholes_delta, black_scholes_price, black76_undiscounted};

pub use ql_vol::two_asset::rainbow::{RainbowKind, StulzRainbowEngine, TwoAssetCorrelationEngine};

// The two prepaid forwards already include discounting.
fn exchange_price<T: Real>(a: T, b: T, v1: T, v2: T, rho: T, t: T, call: bool) -> T {
    black76_undiscounted(a, b, correlated_difference_std_dev(v1, v2, rho), t, call)
}

pub struct DengLiZhouSpreadBasketEngine;
impl DengLiZhouSpreadBasketEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price_spread<T: Real>(
        s1: T,
        s2: T,
        k: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        is_call: bool,
    ) -> T {
        // Share the prepaid exchange reduction and the conditional law,
        // including their active deterministic-boundary checks.
        crate::PearsonSpreadEngine::default()
            .price_scalar(&crate::SpreadOptionScalarSpec {
                option_type: if is_call {
                    crate::OptionType::Call
                } else {
                    crate::OptionType::Put
                },
                spot1: s1,
                spot2: s2,
                strike: k,
                rate: r,
                div_yield1: q1,
                div_yield2: q2,
                vol1: v1,
                vol2: v2,
                correlation: rho,
                expiry: t,
            })
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
}

fn passive_zero<T: Real>(v: &T) -> bool {
    v.val() == 0. && !v.has_nonzero_derivative_lanes()
}

fn weighted_gap<T: Real>(weights: &[T], forwards: &[T], strike: T) -> T {
    let c = ScaledJetCoeff::from_f64;
    let mut terms: Vec<_> = weights
        .iter()
        .zip(forwards)
        .map(|(&w, &f)| (c(1.), [w, f]))
        .collect();
    terms.push((c(-1.), [strike, T::one()]));
    sum_products(&terms)
}

fn signed_delta<T: Real>(f: T, k: T, gap: T, vol: T, t: T, call: bool) -> T {
    let cp = if call { 1. } else { -1. };
    if vol.val() == 0. || t.val() == 0. || f.val() == 0. {
        return T::from_f64(if gap.val() == 0. {
            0.5 * cp
        } else if gap.val() * cp > 0. {
            cp
        } else {
            0.
        });
    }
    let sign = if f.val() < 0. { -1. } else { 1. };
    if k.val() * sign > 0. && gap.val().abs() < 0.5 * k.val().abs() {
        let sd = vol * t.sqrt();
        return ((((gap / k).ln_1p() / sd + sd * 0.5) * cp) * sign).norm_cdf() * cp;
    }
    black_scholes_delta(
        f * sign,
        k * sign,
        vol,
        t,
        T::zero(),
        T::zero(),
        call == (sign > 0.),
    ) * sign
}

// A negative multiple of a lognormal turns a call into a put on its absolute value.
fn signed_black<T: Real>(f: T, k: T, gap: T, vol: T, t: T, df: T, call: bool) -> T {
    let sign = if f.val() < 0. { -1. } else { 1. };
    let side = call == (sign > 0.);
    let mut value =
        ql_vol::black76_price_with_difference(f * sign, k * sign, gap * sign, vol, t, df, side);
    if gap.val() == 0. && (vol.val() == 0. || t.val() == 0. || f.val() == 0.) {
        let tie = df * gap * if call { 0.5 } else { -0.5 };
        if t.val() == 0. || f.val() == 0. {
            return tie;
        }
        value += tie;
    }
    value
}

// If the linear Gaussian exposure cancels, the positive remainder
// exp(x) - 1 - x = x² E₂(−x) sets the entire variance. Keep those
// contributions separate until after the signed covariance contraction.
fn narrow_levy_vol<T: Real>(
    wf: &[T],
    forward: T,
    vols: &[T],
    corr: &[Vec<T>],
    expiry: T,
    max_vol: f64,
) -> T {
    let common = vols.iter().skip(1).all(|v| v.same_value_and_risk(&vols[0]));
    let scale = if common {
        vols[0]
    } else {
        T::from_f64(basket_unit(max_vol))
    };
    let unit = |v: T| if common { T::one() } else { v / scale };
    let t = scale * expiry * scale;
    let mut linear = Vec::with_capacity(wf.len() * (wf.len() + 1) / 2);
    let mut higher = T::zero();
    for i in 0..wf.len() {
        for j in 0..=i {
            let both = if i == j { 1. } else { 2. };
            let (a, b, r) = (unit(vols[i]), unit(vols[j]), corr[i][j]);
            linear.push((ScaledJetCoeff::from_f64(both), [wf[i], wf[j], a, b, r]));
            let cov = a * b * r;
            higher +=
                wf[i] * wf[j] * cov * cov * ql_math::ou_moments::decay_moment2(-cov * t) * both;
        }
    }
    let base = T::sum_products(&linear);
    let annual = if base.val() == 0. && !base.has_nonzero_derivative_lanes() {
        scale * (scale * (expiry * higher).sqrt() / forward.abs())
    } else {
        (base + t * higher).sqrt() * scale / forward.abs()
    };
    // log1p(x)/x for a relative variance below 0.000101.
    let x = annual * expiry * annual;
    let ratio = (1..=T::derivative_order() + 6)
        .rev()
        .fold(T::zero(), |s, i| T::from_f64(1. / i as f64) - x * s);
    annual * ratio.sqrt()
}

/// A single lognormal moment fit applies to baskets of one sign.
/// Mixed weights need both tails. Use the conditional two-name law for
/// spreads and Choi quadrature for larger signed baskets.
pub struct LevyBasketEngine;
impl LevyBasketEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price_basket<T: Real>(
        spots: &[T],
        weights: &[T],
        vols: &[T],
        divs: &[T],
        corr: &[Vec<T>],
        strike: T,
        rate: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let n = spots.len();
        if weights.len() != n
            || vols.len() != n
            || divs.len() != n
            || corr.len() != n
            || corr.iter().any(|row| row.len() != n)
        {
            return T::from_f64(f64::NAN);
        }
        if n == 0 {
            return ql_vol::black76_price(
                T::zero(),
                strike,
                T::zero(),
                expiry,
                (-rate * expiry).exp(),
                is_call,
            );
        }
        if expiry.val() > 0.
            && weights.iter().any(|w| w.val() < 0.)
            && weights.iter().any(|w| w.val() > 0.)
        {
            return price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
                spots: spots.to_vec(),
                weights: weights.to_vec(),
                vols: vols.to_vec(),
                div_yields: divs.to_vec(),
                correlation_matrix: corr.to_vec(),
                strike,
                risk_free_rate: rate,
                expiry,
                is_call,
            })
            .price;
        }
        let forwards: Vec<_> = (0..n)
            .map(|i| spots[i] * ((rate - divs[i]) * expiry).exp())
            .collect();
        let gap = weighted_gap(weights, &forwards, strike);
        let forward = weighted_gap(weights, &forwards, T::zero());
        let df = (-rate * expiry).exp();
        if n == 1 || expiry.val() == 0. {
            return signed_black(forward, strike, gap, vols[0], expiry, df, is_call);
        }
        let mut wf: Vec<_> = (0..n).map(|i| weights[i] * forwards[i]).collect();
        let unit = basket_unit(wf.iter().map(|x| x.val().abs()).fold(0., f64::max));
        if unit != 1. {
            for x in &mut wf {
                *x *= T::from_f64(unit.recip());
            }
        }
        let scaled_forward = forward * unit.recip();
        let dormant = |i: usize| passive_zero(&weights[i]);
        let held;
        let vols = if (0..n).any(dormant) {
            held = (0..n)
                .map(|i| if dormant(i) { T::zero() } else { vols[i] })
                .collect::<Vec<_>>();
            held.as_slice()
        } else {
            vols
        };
        let max_vol = vols.iter().map(|x| x.val()).fold(0., f64::max);
        let width = max_vol * expiry.val().sqrt();
        let vol = if forward.val() == 0. {
            T::zero()
        } else if width > 0. && width < 0.01 {
            narrow_levy_vol(&wf, scaled_forward, vols, corr, expiry, max_vol)
        } else {
            // Shift the log second moment before the Gaussian exponential
            // overflows. Below the shift threshold accumulate covariance.
            let shift = if width > 24. { width * width } else { 0. };
            let mut var = T::zero();
            for i in 0..n {
                for j in 0..=i {
                    let x = corr[i][j] * vols[i] * vols[j] * expiry;
                    let moment = if shift > 0. {
                        (x - shift).exp()
                    } else {
                        x.exp_m1()
                    };
                    let term = wf[i] * wf[j] * moment;
                    var += if i == j { term } else { T::from_f64(2.) * term };
                }
            }
            if shift > 0. {
                (((var / scaled_forward / scaled_forward).ln() + shift) / expiry).sqrt()
            } else if var.val() <= 0. {
                T::zero()
            } else {
                ((var / scaled_forward / scaled_forward).ln_1p() / expiry).sqrt()
            }
        };
        signed_black(forward, strike, gap, vol, expiry, df, is_call)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiSumOfBsmBasketSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub weights: Vec<T>,
    pub vols: Vec<T>,
    pub div_yields: Vec<T>,
    pub correlation_matrix: Vec<Vec<T>>,
    pub strike: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub is_call: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiSumOfBsmValuation<T: Real = f64> {
    pub price: T,
    pub raw_quadrature_price: T,
    pub control_variate_correction: T,
    pub deltas: Vec<T>,
    pub first_factor_loadings: Vec<T>,
}

/// Choi (2018) factor rotation with a fixed-order Gauss-Hermite approximation.
/// Retains the strongest residual columns fitting the default Choi node budget,
/// preserving marginal forwards as in equation (15). Two live names with
/// mixed signs or a singular projection use [`ql_vol::TwoAssetLaw`].
/// An exchange uses Margrabe, retaining the conditional density and
/// digital probability if the zero strike itself carries sensitivities.
/// On singular conditional lines all exercise intervals contribute.
/// Tilted exercise masses use the requested side and the same finite
/// quadrature rule's marginal mass so call and put deltas satisfy parity.
/// Invalid correlations give a NaN report. For configurable integration use
/// [`crate::try_price_choi_basket`].
pub fn price_choi_sum_of_bsm_basket_option<T: Real>(
    spec: &ChoiSumOfBsmBasketSpec<T>,
) -> ChoiSumOfBsmValuation<T> {
    let n = spec.spots.len();
    let empty = |x| ChoiSumOfBsmValuation {
        price: x,
        raw_quadrature_price: x,
        control_variate_correction: x,
        deltas: Vec::new(),
        first_factor_loadings: Vec::new(),
    };
    if n > crate::choi_basket::MAX_CHOI_DIM
        || spec.weights.len() != n
        || spec.vols.len() != n
        || spec.div_yields.len() != n
        || ![spec.expiry, spec.strike, spec.risk_free_rate]
            .iter()
            .chain(&spec.spots)
            .chain(&spec.weights)
            .chain(&spec.div_yields)
            .chain(&spec.vols)
            .all(Real::all_lanes_finite)
        || spec.expiry.val() < 0.
        || spec.vols.iter().any(|v| v.val() < 0.)
        || spec.spots.iter().any(|s| s.val() < 0.)
    {
        return empty(T::from_f64(f64::NAN));
    }
    if n == 0 {
        let df = (-spec.risk_free_rate * spec.expiry).exp();
        let price = ql_vol::black76_price(
            T::zero(),
            spec.strike,
            T::zero(),
            spec.expiry,
            df,
            spec.is_call,
        );
        return ChoiSumOfBsmValuation {
            price,
            raw_quadrature_price: price,
            ..empty(T::zero())
        };
    }
    TapeScope::rollback_on_err(|| {
        let exchange = n == 2
            && spec.strike.val() == 0.
            && !spec.strike.has_nonzero_derivative_lanes()
            && ((spec.weights[0].val() < 0. && spec.weights[1].val() > 0.)
                || (spec.weights[0].val() > 0. && spec.weights[1].val() < 0.));
        let report = if spec.weights.iter().any(passive_zero) {
            choi_held_positions(spec)?
        } else if exchange {
            // Validate the matrix without factorizing an active near-zero pivot.
            // Exchange risk is taken directly through the original correlation.
            validate_corr(&spec.correlation_matrix, n).map_err(|_| ())?;
            choi_exchange(spec)
        } else {
            let chol = validate_and_cholesky_corr(&spec.correlation_matrix, n).map_err(|_| ())?;
            choi_with_factor(spec, chol)?
        };
        [
            report.price,
            report.raw_quadrature_price,
            report.control_variate_correction,
        ]
        .iter()
        .chain(&report.deltas)
        .chain(&report.first_factor_loadings)
        .all(Real::all_lanes_finite)
        .then_some(report)
        .ok_or(())
    })
    .unwrap_or_else(|_| empty(T::from_f64(f64::NAN)))
}

// A zero-weight row must neither add quadrature dimensions nor change
// the spread approximation. Still validate the full submitted matrix.
// In LDZ row zero is the long leg, outside the short weights array.
fn held_rows<T: Real>(
    weights: &[T],
    corr: &[Vec<T>],
    has_long: bool,
) -> Result<(Vec<usize>, Vec<Vec<T>>), ()> {
    let offset = usize::from(has_long);
    TapeScope::probe(|| validate_and_cholesky_corr(corr, weights.len() + offset).map(|_| ()))
        .map_err(|_| ())?;
    let held: Vec<_> = (0..weights.len())
        .filter(|&i| !passive_zero(&weights[i]))
        .collect();
    let rows: Vec<_> = (0..offset)
        .chain(held.iter().map(|&i| i + offset))
        .collect();
    let matrix = rows
        .iter()
        .map(|&i| rows.iter().map(|&j| corr[i][j]).collect())
        .collect();
    Ok((held, matrix))
}

fn expand_positions<T: Real>(n: usize, held: &[usize], values: Vec<T>) -> Vec<T> {
    let mut out = vec![T::zero(); n];
    for (&i, x) in held.iter().zip(values) {
        out[i] = x;
    }
    out
}

fn choi_held_positions<T: Real>(
    spec: &ChoiSumOfBsmBasketSpec<T>,
) -> Result<ChoiSumOfBsmValuation<T>, ()> {
    let (held, correlation_matrix) = held_rows(&spec.weights, &spec.correlation_matrix, false)?;
    let select = |x: &[T]| held.iter().map(|&i| x[i]).collect();
    let mut report = price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
        spots: select(&spec.spots),
        vols: select(&spec.vols),
        weights: select(&spec.weights),
        div_yields: select(&spec.div_yields),
        correlation_matrix,
        strike: spec.strike,
        risk_free_rate: spec.risk_free_rate,
        expiry: spec.expiry,
        is_call: spec.is_call,
    });
    let n = spec.weights.len();
    report.deltas = expand_positions(n, &held, report.deltas);
    report.first_factor_loadings = expand_positions(n, &held, report.first_factor_loadings);
    Ok(report)
}

fn choi_exchange<T: Real>(spec: &ChoiSumOfBsmBasketSpec<T>) -> ChoiSumOfBsmValuation<T> {
    let t = spec.expiry;
    let rho = (spec.correlation_matrix[0][1] + spec.correlation_matrix[1][0]) * 0.5;
    let vol = correlated_difference_std_dev(spec.vols[0], spec.vols[1], rho);
    let cash = |i: usize| spec.weights[i] * (-spec.div_yields[i] * t).exp();
    let long = usize::from(spec.weights[0].val() < 0.);
    let short = 1 - long;
    let a = cash(long) * spec.spots[long];
    let b = -cash(short) * spec.spots[short];
    let prepaid = |i: usize| (spec.spots[i], T::zero(), spec.div_yields[i]);
    let gap = weighted_growth_gap(
        prepaid(long),
        prepaid(short),
        [spec.weights[long], -spec.weights[short]],
        t,
        spec.strike,
    );
    let price = signed_black(a, b, gap, vol, t, T::one(), spec.is_call);
    let mut deltas = vec![T::zero(); 2];
    deltas[long] = cash(long) * signed_delta(a, b, gap, vol, t, spec.is_call);
    deltas[short] = -cash(short) * signed_delta(b, a, -gap, vol, t, !spec.is_call);
    let root_t = if t.val() > 0. { t.sqrt() } else { T::zero() };
    let first_factor_loadings = (0..2)
        .map(|i| spec.vols[i] * root_t * if i == long { T::one() } else { rho })
        .collect();
    ChoiSumOfBsmValuation {
        price,
        raw_quadrature_price: price,
        control_variate_correction: T::zero(),
        deltas,
        first_factor_loadings,
    }
}

fn opposite_signs(x: f64, y: f64) -> bool {
    x != 0. && y != 0. && x.is_sign_positive() != y.is_sign_positive()
}

// A split position with identical volatility and shock has one stochastic
// factor. Keep the input order for its spot deltas and separate moving vols.
fn choi_pair<T: Real>(
    spec: &ChoiSumOfBsmBasketSpec<T>,
    wf: &[T],
) -> Option<([usize; 2], Vec<usize>)> {
    let n = wf.len();
    let corr = &spec.correlation_matrix;
    if n == 2 {
        let rho = corr[0][1].val();
        let a = wf[0].val() * spec.vols[0].val();
        let b = wf[1].val() * spec.vols[1].val();
        return (rho.abs() == 1.
            || (opposite_signs(wf[0].val(), wf[1].val())
                && spec.vols.iter().all(|v| v.val() > 0.))
            || opposite_signs(a, rho.mul_add(b, a))
            || opposite_signs(b, rho.mul_add(a, b)))
        .then(|| ([0, 1], vec![0, 1]));
    }
    let same = |i: usize, j: usize| {
        corr[i][j].val() == 1. && spec.vols[i].same_value_and_risk(&spec.vols[j])
    };
    let mut groups = Vec::with_capacity(n);
    let mut reps = [0; 2];
    let mut count = 0;
    for (i, vol) in spec.vols.iter().enumerate() {
        // Group 2 is deterministic cash.
        if passive_zero(vol) {
            groups.push(2);
        } else if let Some(g) = reps[..count].iter().position(|&j| same(i, j)) {
            groups.push(g);
        } else if count < 2 {
            reps[count] = i;
            groups.push(count);
            count += 1;
        } else {
            return None;
        }
    }
    if count == 1 {
        reps[1] = reps[0];
    }
    (count != 0).then_some((reps, groups))
}

fn choi_with_factor<T: Real>(
    spec: &ChoiSumOfBsmBasketSpec<T>,
    mut chol: Vec<T>,
) -> Result<ChoiSumOfBsmValuation<T>, ()> {
    let n = spec.spots.len();
    let t = spec.expiry;
    let df = (-spec.risk_free_rate * t).exp();
    let forwards: Vec<T> = (0..n)
        .map(|k| spec.spots[k] * ((spec.risk_free_rate - spec.div_yields[k]) * t).exp())
        .collect();
    let w_fwd: Vec<T> = (0..n).map(|k| spec.weights[k] * forwards[k]).collect();
    let deterministic = t.val() == 0.
        || spec
            .vols
            .iter()
            .zip(&w_fwd)
            .all(|(v, w)| v.val() == 0. || w.val() == 0.);
    let common = (1..n).all(|i| {
        spec.correlation_matrix[i][0].val() == 1. && spec.vols[i].val() == spec.vols[0].val()
    });
    let f = if deterministic || n == 1 || common {
        weighted_gap(&spec.weights, &forwards, T::zero())
    } else {
        T::zero()
    };
    // Equal primal volatilities do not imply identical vega lanes.
    if deterministic
        || n == 1
        || common && (f.val() == 0. || !spec.vols.iter().any(Real::has_nonzero_derivative_lanes))
    {
        let vol = if deterministic && spec.vols[0].val() != 0. {
            T::zero()
        } else {
            spec.vols[0]
        };
        let gap = weighted_gap(&spec.weights, &forwards, spec.strike);
        let price = signed_black(f, spec.strike, gap, vol, t, df, spec.is_call);
        let delta = signed_delta(f, spec.strike, gap, vol, t, spec.is_call);
        let loading = if deterministic {
            T::zero()
        } else {
            vol * t.sqrt() * if f.val() < 0. { -1. } else { 1. }
        };
        return Ok(ChoiSumOfBsmValuation {
            price,
            raw_quadrature_price: price,
            control_variate_correction: T::zero(),
            deltas: (0..n)
                .map(|i| delta * spec.weights[i] * (-spec.div_yields[i] * t).exp())
                .collect(),
            first_factor_loadings: vec![loading; n],
        });
    }
    if let Some((reps, groups)) = choi_pair(spec, &w_fwd) {
        // A signed sum on a single shock can have two exercise boundaries.
        // Each spot delta uses the exercise probability tilted by that asset.
        let mut sd = reps.map(|i| spec.vols[i] * t.sqrt());
        let mut means = reps.map(|i| forwards[i]);
        let mut weights = reps.map(|i| spec.weights[i]);
        let mut strike = spec.strike;
        if n > 2 {
            // Preserve each singleton product. Combine deterministic legs
            // and the strike before rounding the net cash amount.
            let one = ScaledJetCoeff::from_f64(1.);
            let mut parts = [Vec::new(), Vec::new(), Vec::new()];
            for (i, &g) in groups.iter().enumerate() {
                parts[g].push((one, [spec.weights[i], forwards[i]]));
            }
            for i in 0..2 {
                if parts[i].len() != 1 {
                    means[i] = T::one();
                    weights[i] = if parts[i].is_empty() {
                        sd[i] = T::zero();
                        T::zero()
                    } else {
                        T::sum_products(&parts[i])
                    };
                }
            }
            if !parts[2].is_empty() {
                parts[2].push((-one, [strike, T::one()]));
                strike = -T::sum_products(&parts[2]);
            }
        }
        // A zero spot has zero exposure but can still have a tilted
        // marginal delta. Factor out a unit mean for that component.
        for i in 0..2 {
            if means[i].val() == 0. {
                weights[i] *= means[i];
                means[i] = T::one();
            }
        }
        let law = ql_vol::TwoAssetLaw {
            means,
            weights,
            annual_vols: sd,
            spread: T::zero(),
            expiry: 1.,
            correlation: spec.correlation_matrix[reps[0]][reps[1]],
            model: ql_vol::TwoAssetModel::ShiftedLognormal {
                shifts: [T::zero(); 2],
            },
        };
        let (pay, mass) = law
            .price_with_tilted_probabilities(strike, spec.is_call, false, Default::default())
            .map_err(|_| ())?;
        let price = df * pay.option_rate;
        let sign = if spec.is_call { 1. } else { -1. };
        let mass = [mass[0], mass[1], pay.probability];
        let deltas = (0..n)
            .map(|i| spec.weights[i] * (-spec.div_yields[i] * t).exp() * mass[groups[i]] * sign)
            .collect();
        let loadings = [sd[0], sd[1] * law.correlation, T::zero()];
        return Ok(ChoiSumOfBsmValuation {
            price,
            raw_quadrature_price: price,
            control_variate_correction: T::zero(),
            deltas,
            first_factor_loadings: groups.into_iter().map(|g| loadings[g]).collect(),
        });
    }
    let root_t = t.sqrt();
    for (row, &vol) in chol.chunks_exact_mut(n).zip(&spec.vols) {
        for x in row {
            *x *= vol * root_t;
        }
    }

    // Choi (22)-(24). Start with C' g. Only solve C q = v* if a
    // projected loading needs a sign change for monotone exercise.
    let mut q: Vec<T> = (0..n)
        .map(|j| (j..n).fold(T::zero(), |acc, i| acc + chol[i * n + j] * w_fwd[i]))
        .collect();
    let norm = |v: &[T]| v.iter().fold(T::zero(), |a, &x| a + x * x).sqrt();
    if q.iter().all(|x| x.val() == 0.) {
        // The basket can cancel to first order but retain convexity.
        let axis = (0..n)
            .find(|&j| (j..n).any(|i| chol[i * n + j].val() != 0. && w_fwd[i].val() != 0.))
            .ok_or(())?;
        q[axis] = T::one();
    }
    let unit = basket_unit(q.iter().map(|x| x.val().abs()).fold(0., f64::max));
    if unit != 1. {
        for x in &mut q {
            *x *= T::from_f64(unit.recip());
        }
    }
    let scale = norm(&q);
    if scale.val() <= 0. {
        return Err(());
    }
    for x in &mut q {
        *x /= scale;
    }
    let mut first: Vec<T> = (0..n)
        .map(|i| (0..=i).fold(T::zero(), |a, j| a + chol[i * n + j] * q[j]))
        .collect();
    let mut flip = false;
    for (i, x) in first.iter_mut().enumerate() {
        if !common && opposite_signs(spec.weights[i].val(), x.val()) {
            *x = spec.vols[i] * root_t * (0.01 * spec.weights[i].val().signum());
            flip = true;
        }
    }
    if flip && (0..n).all(|i| chol[i * n + i].val() != 0.) {
        for i in 0..n {
            let rem = (0..i).fold(first[i], |s, j| s - chol[i * n + j] * q[j]);
            q[i] = rem / chol[i * n + i];
        }
        let length = norm(&q);
        if length.val() <= 0. {
            return Err(());
        }
        for x in &mut q {
            *x /= length;
        }
    }

    // Householder reflection taking e1 to q. Apply it as a rank-one update.
    // Keep Choi's orientation even when q[0] rounds to one. For a unit
    // vector (q[0] - 1)(q[0] + 1) = -sum_{j>0} q[j]^2.
    if q[0].val() > 0.5 {
        let unit = basket_unit(q[1..].iter().map(|x| x.val().abs()).fold(0., f64::max));
        if unit != 1. {
            for x in &mut q[1..] {
                *x *= T::from_f64(unit.recip());
            }
        }
        let rest = q[1..].iter().fold(T::zero(), |a, &x| a + x * x);
        q[0] = -rest * unit / (T::one() + q[0]);
    } else {
        q[0] -= T::one();
    }
    let norm2 = q.iter().fold(T::zero(), |a, &x| a + x * x);
    let mut v_mat = chol;
    if norm2.val() > 0. {
        for row in v_mat.chunks_exact_mut(n) {
            let scale = row.iter().zip(&q).fold(T::zero(), |a, (&v, &u)| a + u * v) * 2. / norm2;
            for (v, &u) in row.iter_mut().zip(&q) {
                *v -= scale * u;
            }
        }
    }

    let order = match n {
        2 => 5,
        3 => 9,
        _ => 3,
    };
    let rule = ql_math::probabilist_gauss_hermite(order).map_err(|_| ())?;
    let (nodes, weights) = (rule.nodes(), rule.weights());
    let m_pts = nodes.len();
    let capacity = crate::ChoiConfig::default().max_nodes.ilog(m_pts) as usize;
    // A single common Gaussian needs no residual nodes. An algebraic
    // zero in a rotated column may still carry a recorded tape index.
    let rank_one = spec
        .correlation_matrix
        .iter()
        .all(|row| row[0].val().abs() == 1.);
    let mut axes: Vec<usize> = if rank_one {
        Vec::new()
    } else {
        (1..n).collect()
    };
    if axes.len() > capacity {
        let strength = |j: usize| (0..n).map(|i| v_mat[i * n + j].val().powi(2)).sum::<f64>();
        axes.sort_by(|&a, &b| strength(b).total_cmp(&strength(a)));
        axes.truncate(capacity);
        axes.sort_unstable();
    }
    let intervals = (0..n).any(|i| opposite_signs(w_fwd[i].val(), v_mat[i * n].val()));
    if intervals {
        axes.retain(|&j| {
            (0..n).any(|i| {
                let v = v_mat[i * n + j];
                v.val() != 0. || v.has_nonzero_derivative_lanes()
            })
        });
    }
    let total_nodes = m_pts.pow(axes.len() as u32);

    let mut raw = T::zero();
    let cp = if spec.is_call { 1. } else { -1. };
    let mut d_vec = vec![T::zero(); n];
    let mut f_bar = vec![T::zero(); n];
    let mut half_v2 = vec![T::zero(); n];
    let vk0_f64: Vec<f64> = (0..n).map(|k| v_mat[k * n].val()).collect();
    let mut active = Vec::new();
    let mut fixed = Vec::new();
    for i in 0..n {
        if vk0_f64[i] == 0. || w_fwd[i].val() == 0. {
            fixed.push(i);
        } else {
            active.push(i);
        }
    }
    let levels: Vec<_> = active.iter().map(|&i| w_fwd[i].val()).collect();
    let loadings: Vec<_> = active.iter().map(|&i| vk0_f64[i]).collect();
    let centered = vk0_f64.iter().all(|v| v.abs() < 1e-4);
    let initial = if centered {
        weighted_gap(&spec.weights, &forwards, spec.strike)
    } else {
        -spec.strike
    };
    let mut logs = vec![0.; active.len()];
    let mut offsets = vec![0.; active.len()];
    for k in 0..n {
        let mut h = T::zero();
        for &j in &axes {
            h += v_mat[k * n + j] * v_mat[k * n + j] * 0.5;
        }
        half_v2[k] = h;
    }
    let mut z_rem = vec![0.0_f64; n];
    let mut fk = vec![T::zero(); n];
    let mut log_mult = vec![T::zero(); n];

    for idx in 0..total_nodes {
        let mut rem = idx;
        let mut h_weight = 1.0_f64;
        z_rem.fill(0.0);
        for &j in &axes {
            let coord = rem % m_pts;
            rem /= m_pts;
            z_rem[j] = nodes[coord];
            h_weight *= weights[coord];
        }
        for k in 0..n {
            let mut vz = T::zero();
            for &j in &axes {
                vz += v_mat[k * n + j] * z_rem[j];
            }
            log_mult[k] = vz - half_v2[k];
            fk[k] = log_mult[k].exp();
            f_bar[k] += if centered {
                log_mult[k].exp_m1()
            } else {
                fk[k]
            } * h_weight;
        }
        if intervals {
            // A singular covariance may forbid Choi's monotone sign repair.
            // Price every exercise interval on the surviving conditional line.
            use ql_vol::gaussian_exposure::{GaussianTerm, gaussian_exercise};
            let mut terms: Vec<_> = (0..n)
                .map(|i| GaussianTerm {
                    pv: w_fwd[i] * fk[i],
                    vol: -v_mat[i * n],
                })
                .collect();
            terms.push(GaussianTerm {
                pv: -spec.strike,
                vol: T::zero(),
            });
            let (option, mass) = gaussian_exercise(&terms, spec.is_call).map_err(|_| ())?;
            raw += option * h_weight;
            for k in 0..n {
                d_vec[k] += fk[k] * mass[k] * h_weight;
            }
            continue;
        }
        let mut strike = spec.strike.val();
        let mut root_gap = initial.val();
        for &i in &fixed {
            strike -= w_fwd[i].val() * fk[i].val();
            root_gap += w_fwd[i].val() * log_mult[i].val().exp_m1();
        }
        for (x, &i) in offsets.iter_mut().zip(&active) {
            *x = log_mult[i].val();
        }
        let guaranteed = if strike <= 0. && levels.iter().all(|x| *x > 0.) {
            Some(true)
        } else if strike >= 0. && levels.iter().all(|x| *x < 0.) {
            Some(false)
        } else {
            None
        };
        let dm = if guaranteed.is_some() {
            T::zero()
        } else {
            let z = crate::choi_basket::boundary(
                &levels, &offsets, &mut logs, &loadings, strike, root_gap, centered,
            )
            .map_err(|_| ())?;
            let slope = (0..n).fold(0., |s, k| {
                let v = vk0_f64[k];
                let x = log_mult[k].val() + v * (z - v * 0.5);
                s + w_fwd[k].val() * x.exp() * v
            });
            -try_ift_lift_1d_iterated(z, slope, |root: T| {
                let mut residual = initial;
                for k in 0..n {
                    let v = v_mat[k * n];
                    let x = log_mult[k] + v * (root - v * 0.5);
                    residual += w_fwd[k] * if centered { x.exp_m1() } else { x.exp() };
                }
                residual - residual.val()
            })
            .map_err(|_| ())?
        };

        let probability = |d: T| match guaranteed {
            Some(hit) => T::from_f64(f64::from(hit == spec.is_call)),
            None => (d * cp).norm_cdf(),
        };
        let cash = probability(dm);
        let mut payoff = initial * cash;
        for k in 0..n {
            let v = v_mat[k * n];
            let nd = probability(dm + v);
            let level = w_fwd[k] * fk[k];
            if centered {
                payoff += w_fwd[k] * log_mult[k].exp_m1() * cash;
                if guaranteed.is_none() {
                    payoff += level * normal_cdf_increment(dm * cp, v * cp);
                }
            } else {
                payoff += level * nd;
            }
            d_vec[k] += fk[k] * nd * h_weight;
        }
        raw += payoff * (cp * h_weight);
    }

    let mut cv = T::zero();
    for k in 0..n {
        let (mass, excess) = if centered {
            (T::one() + f_bar[k], f_bar[k])
        } else {
            (f_bar[k], f_bar[k] - T::one())
        };
        d_vec[k] = spec.weights[k] * cp * (d_vec[k] / mass);
        cv += d_vec[k] * forwards[k] * excess;
    }
    let price = df * (raw - cv);
    let raw_quadrature_price = df * raw;
    let control_variate_correction = -df * cv;
    let deltas: Vec<_> = (0..n)
        .map(|k| (-spec.div_yields[k] * t).exp() * d_vec[k])
        .collect();
    let first_factor_loadings: Vec<T> = (0..n).map(|k| v_mat[k * n]).collect();

    Ok(ChoiSumOfBsmValuation {
        price,
        raw_quadrature_price,
        control_variate_correction,
        deltas,
        first_factor_loadings,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiDengZhouMultiSpreadSpec<T: Real = f64> {
    pub long_spot: T,
    pub long_div_yield: T,
    pub long_vol: T,
    pub short_spots: Vec<T>,
    pub short_weights: Vec<T>,
    pub short_div_yields: Vec<T>,
    pub short_vols: Vec<T>,
    /// Full (N+1) x (N+1) correlation matrix where index 0 is the long asset and 1..=N are the short legs.
    pub correlation_matrix: Vec<Vec<T>>,
    pub strike: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub is_call: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiDengZhouMultiSpreadValuation<T: Real = f64> {
    pub price: T,
    pub first_order_price: T,
    pub second_order_correction: T,
    /// Tilted exercise probability approximation from Proposition 6.
    /// AD on `price` also differentiates the fitted boundary.
    pub long_delta: T,
    /// Corresponding tilted short deltas in the supplied order.
    pub short_deltas: Vec<T>,
    pub boundary_intercept_c: T,
}

fn mat_mul_small<T: Real>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut out = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

impl<T: Real> LiDengZhouMultiSpreadSpec<T> {
    fn choi_spec(&self, long_weight: T) -> ChoiSumOfBsmBasketSpec<T> {
        ChoiSumOfBsmBasketSpec {
            spots: std::iter::once(self.long_spot)
                .chain(self.short_spots.iter().copied())
                .collect(),
            weights: std::iter::once(long_weight)
                .chain(self.short_weights.iter().map(|&x| -x))
                .collect(),
            vols: std::iter::once(self.long_vol)
                .chain(self.short_vols.iter().copied())
                .collect(),
            div_yields: std::iter::once(self.long_div_yield)
                .chain(self.short_div_yields.iter().copied())
                .collect(),
            correlation_matrix: self.correlation_matrix.clone(),
            strike: self.strike,
            risk_free_rate: self.risk_free_rate,
            expiry: self.expiry,
            is_call: self.is_call,
        }
    }
}

/// Li, Deng and Zhou (2008), Propositions 3–6. The expansion assumes nonnegative
/// strike and nonsingular correlation. Singular and deterministic limits and
/// negative strikes use the Choi basket with zero boundary correction.
/// The same applies if all log deviations are too small for the drift
/// terms to be resolved in the fitted boundary.
/// A one-short exchange at zero strike reduces directly to Margrabe.
/// If either side violates probability or intrinsic bounds, reject the
/// expansion for both sides and use the same Choi reductions above.
/// Rejected approximations leave no residual tape entries.
pub fn price_li_deng_zhou_multi_spread_option<T: Real>(
    spec: &LiDengZhouMultiSpreadSpec<T>,
) -> LiDengZhouMultiSpreadValuation<T> {
    if let Some(report) = ldz_boundary(spec) {
        return report;
    }
    let mut basket = price_choi_sum_of_bsm_basket_option(&spec.choi_spec(T::one()));
    let long_delta = if basket.deltas.is_empty() {
        T::from_f64(f64::NAN)
    } else {
        basket.deltas.remove(0)
    };
    LiDengZhouMultiSpreadValuation {
        price: basket.price,
        first_order_price: basket.price,
        second_order_correction: T::zero(),
        long_delta,
        short_deltas: basket.deltas,
        boundary_intercept_c: T::zero(),
    }
}

fn ldz_boundary<T: Real>(
    spec: &LiDengZhouMultiSpreadSpec<T>,
) -> Option<LiDengZhouMultiSpreadValuation<T>> {
    TapeScope::rollback_on_err(|| try_ldz_boundary(spec).ok_or(())).ok()
}

fn try_ldz_boundary<T: Real>(
    spec: &LiDengZhouMultiSpreadSpec<T>,
) -> Option<LiDengZhouMultiSpreadValuation<T>> {
    let n = spec.short_spots.len();
    let dim = n + 1;
    let t = spec.expiry;
    if n == 0
        || dim > crate::choi_basket::MAX_CHOI_DIM
        || spec.short_weights.len() != n
        || spec.short_vols.len() != n
        || spec.short_div_yields.len() != n
        || spec.correlation_matrix.len() != dim
        || spec.correlation_matrix.iter().any(|r| r.len() != dim)
        || t.val() <= 0.
        || spec.strike.val() < 0.
        || (n == 1 && spec.strike.val() == 0.)
        || spec.long_spot.val() <= 0.
        || spec.long_vol.val() <= 0.
        || (0..n).any(|i| {
            let inactive = passive_zero(&spec.short_weights[i]);
            spec.short_spots[i].val() < 0.
                || spec.short_vols[i].val() < 0.
                || (!inactive
                    && (spec.short_spots[i].val() == 0. || spec.short_weights[i].val() <= 0.))
                || (inactive
                    && ![
                        spec.short_spots[i],
                        spec.short_vols[i],
                        spec.short_div_yields[i],
                    ]
                    .iter()
                    .all(Real::all_lanes_finite))
        })
    {
        return None;
    }
    if spec.short_weights.iter().any(passive_zero) {
        let (held, correlation_matrix) =
            held_rows(&spec.short_weights, &spec.correlation_matrix, true).ok()?;
        let select = |x: &[T]| held.iter().map(|&i| x[i]).collect();
        let mut report = try_ldz_boundary(&LiDengZhouMultiSpreadSpec {
            short_spots: select(&spec.short_spots),
            short_vols: select(&spec.short_vols),
            short_weights: select(&spec.short_weights),
            short_div_yields: select(&spec.short_div_yields),
            correlation_matrix,
            ..*spec
        })?;
        report.short_deltas = expand_positions(n, &held, report.short_deltas);
        return Some(report);
    }
    // Below this width the O(sigma²) drift can vanish independently
    // in the two logarithms of the boundary. Use the centered law.
    let max_vol = spec
        .short_vols
        .iter()
        .map(|v| v.val())
        .fold(spec.long_vol.val(), f64::max);
    if max_vol * t.val().sqrt() <= f64::EPSILON.sqrt() {
        return None;
    }
    // Place the long asset last. The final Cholesky pivot is its conditional
    // standard deviation, and a single triangular solve gives the regression.
    let corr: Vec<Vec<T>> = (0..dim)
        .map(|i| {
            (0..dim)
                .map(|j| spec.correlation_matrix[(i + 1) % dim][(j + 1) % dim])
                .collect()
        })
        .collect();
    let lower = validate_and_cholesky_corr(&corr, dim).ok()?;
    if (0..dim).any(|i| lower[i * dim + i].val() <= 0.) {
        return None;
    }
    let sqrt_sig_xy = lower[n * dim + n];
    let mut z_vec = vec![T::zero(); n];
    for i in (0..n).rev() {
        let x = (i + 1..n).fold(lower[n * dim + i], |x, j| x - lower[j * dim + i] * z_vec[j]);
        z_vec[i] = x / lower[i * dim + i];
    }
    let sig10 = &corr[n][..n];
    let sig11: Vec<Vec<T>> = corr[..n].iter().map(|r| r[..n].to_vec()).collect();
    let sqrt: Vec<Vec<T>> = (0..n)
        .map(|i| lower[i * dim..i * dim + n].to_vec())
        .collect();
    let transposed: Vec<Vec<T>> = (0..n)
        .map(|i| (0..n).map(|j| sqrt[j][i]).collect())
        .collect();
    let st = t.sqrt();
    let r = spec.risk_free_rate;

    let s0 = spec.long_spot;
    let q0 = spec.long_div_yield;
    let nu0 = spec.long_vol * st;
    let mu0 = s0.ln() + (r - q0 - spec.long_vol * spec.long_vol * 0.5) * t;

    let s_short: Vec<T> = (0..n)
        .map(|k| spec.short_weights[k] * spec.short_spots[k])
        .collect();
    let nu_short: Vec<T> = (0..n).map(|k| spec.short_vols[k] * st).collect();
    let mu_short: Vec<T> = (0..n)
        .map(|k| {
            s_short[k].ln()
                + (r - spec.short_div_yields[k] - spec.short_vols[k] * spec.short_vols[k] * 0.5) * t
        })
        .collect();
    let exp_mu: Vec<T> = mu_short.iter().map(|&m| m.exp()).collect();
    let r_sum = exp_mu.iter().fold(T::zero(), |acc, &x| acc + x);
    let r_plus_k = r_sum + spec.strike;

    // Gradient & Hessian of the critical boundary at 0 (Eqs. 14-15 & 29)
    let grad_x: Vec<T> = (0..n)
        .map(|k| exp_mu[k] * nu_short[k] / (nu0 * r_plus_k))
        .collect();
    let mut hess_x = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut h_ij = -grad_x[i] * nu_short[j] * (exp_mu[j] / r_plus_k);
            if i == j {
                h_ij += grad_x[j] * nu_short[j];
            }
            hess_x[i][j] = h_ij;
        }
    }

    let c_base = -(r_plus_k.ln() - mu0) / (nu0 * sqrt_sig_xy);
    let d_vec: Vec<T> = (0..n)
        .map(|i| (z_vec[i] - grad_x[i]) / sqrt_sig_xy)
        .collect();
    let mut e_mat = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            e_mat[i][j] = -hess_x[i][j] / (sqrt_sig_xy * 2.0);
        }
    }
    let f_mat = mat_mul_small(&mat_mul_small(&transposed, &e_mat), &sqrt);
    let mut tr_f = T::zero();
    let mut tr_f2 = T::zero();
    for (i, row) in f_mat.iter().enumerate().take(n) {
        tr_f += row[i];
        for value in row.iter().take(n) {
            tr_f2 += *value * *value;
        }
    }

    // Evaluate the requested side directly. The signed density terms
    // change sign for puts, avoiding 1−Phi in prices and both deltas.
    let cp = if spec.is_call { 1. } else { -1. };
    let mut eval_fv = vec![T::zero(); n];
    let mut eval_j012 = |u: T, v: &[T]| -> Option<(T, T, [f64; 2])> {
        let mut v_norm2 = T::zero();
        for i in 0..n {
            v_norm2 += v[i] * v[i];
            let mut s = T::zero();
            for j in 0..n {
                s += f_mat[i][j] * v[j];
            }
            eval_fv[i] = s;
        }
        let mut q1 = T::zero();
        let mut q2 = T::zero();
        for i in 0..n {
            q1 += v[i] * eval_fv[i];
            q2 += eval_fv[i] * eval_fv[i];
        }
        let psi = T::one() / (T::one() + v_norm2);
        let sqrt_psi = psi.sqrt();
        let psi_32 = psi * sqrt_psi;
        let arg = u * sqrt_psi;
        let phi_arg = arg.norm_pdf();
        let j0 = (arg * cp).norm_cdf();
        let u2 = u * u;
        let j1 = psi_32 * (psi * u2 - T::one()) * q1 * phi_arg;
        // Direct contraction of (20)–(22) for centered z'Fz. In particular
        // tr((PFP)^2) = tr(F²) - 2ψ v'F²v + ψ² (v'Fv)².
        let x = psi * u2;
        let j2 = u
            * psi_32
            * phi_arg
            * (tr_f2 * 2. + psi * psi * (T::from_f64(15.) - x * 10. + x * x) * q1 * q1
                - psi * (T::from_f64(3.) - x) * q2 * 4.);
        // Each I is a probability under its own tilted Gaussian. Check
        // both sides before rounding a near-certain event to one.
        let p = j0 + j1 * cp - j2 * (0.5 * cp);
        let other = (-arg.val() * cp).norm_cdf();
        let other_second = other - j1.val() * cp + j2.val() * (0.5 * cp);
        ((0. ..=1.).contains(&p.val()) && (0. ..=1.).contains(&other_second)).then_some((
            j0,
            p,
            [other, other_second],
        ))
    };

    // Shifted arguments (c_0, d_0), (c_k, d_k), and (c_{N+1}, d_{N+1}) (Eqs. 23-28)
    let mut sig10_d = T::zero();
    let mut e_sig10 = vec![T::zero(); n];
    for i in 0..n {
        sig10_d += sig10[i] * d_vec[i];
        let mut s = T::zero();
        for j in 0..n {
            s += e_mat[i][j] * sig10[j];
        }
        e_sig10[i] = s;
    }
    let mut sig10_e_sig10 = T::zero();
    for i in 0..n {
        sig10_e_sig10 += sig10[i] * e_sig10[i];
    }
    let c0 = c_base + tr_f + nu0 * sqrt_sig_xy + nu0 * sig10_d + nu0 * nu0 * sig10_e_sig10;
    let sig11_e_sig11 = mat_mul_small(&mat_mul_small(&sig11, &e_mat), &sig11);
    let e_sig11 = mat_mul_small(&e_mat, &sig11);
    let mut ik = Vec::with_capacity(n);
    let mut dk_in = vec![T::zero(); n];
    let mut dk = vec![T::zero(); n];

    // Reuse the per-k scratch vectors for the c_0 and c_{N+1} transforms as
    // well, avoiding three additional heap-allocated buffers.
    for i in 0..n {
        dk_in[i] = d_vec[i] + e_sig10[i] * (nu0 * 2.0);
    }
    for i in 0..n {
        dk[i] = (0..n).fold(T::zero(), |acc, j| acc + transposed[i][j] * dk_in[j]);
    }
    let (i0_first, i0_sec, opposite_long) = eval_j012(c0, &dk)?;

    for k in 0..n {
        let mut sig11_d_k = T::zero();
        for j in 0..n {
            sig11_d_k += sig11[k][j] * d_vec[j];
        }
        let ck = c_base
            + tr_f
            + nu_short[k] * sig11_d_k
            + nu_short[k] * nu_short[k] * sig11_e_sig11[k][k];
        for i in 0..n {
            dk_in[i] = d_vec[i] + e_sig11[i][k] * (nu_short[k] * 2.0);
        }
        for i in 0..n {
            dk[i] = (0..n).fold(T::zero(), |acc, j| acc + transposed[i][j] * dk_in[j]);
        }
        ik.push(eval_j012(ck, &dk)?);
    }

    let c_last = c_base + tr_f;
    for i in 0..n {
        dk[i] = (0..n).fold(T::zero(), |acc, j| acc + transposed[i][j] * d_vec[j]);
    }
    let (il_first, il_sec, opposite_cash) = eval_j012(c_last, &dk)?;

    let df_r = (-r * t).exp();
    let df_q0 = (-q0 * t).exp();
    let mut intrinsic = s0.val() * df_q0.val() - spec.strike.val() * df_r.val();
    let mut opposite = [0, 1].map(|i| {
        s0.val() * df_q0.val() * opposite_long[i]
            - spec.strike.val() * df_r.val() * opposite_cash[i]
    });
    let mut first = s0 * df_q0 * i0_first - spec.strike * df_r * il_first;
    let mut second = s0 * df_q0 * i0_sec - spec.strike * df_r * il_sec;
    let mut short_deltas = Vec::with_capacity(n);
    for k in 0..n {
        let df_qk = (-spec.short_div_yields[k] * t).exp();
        intrinsic -= s_short[k].val() * df_qk.val();
        let (ik_first, ik_sec, other) = ik[k];
        for i in 0..2 {
            opposite[i] -= s_short[k].val() * df_qk.val() * other[i];
        }
        first -= s_short[k] * df_qk * ik_first;
        second -= s_short[k] * df_qk * ik_sec;
        short_deltas.push(-spec.short_weights[k] * df_qk * ik_sec * cp);
    }
    let long_delta = df_q0 * i0_sec * cp;
    let price = second * cp;
    let first_order_price = first * cp;
    let bound = (intrinsic * cp).max(0.);
    if !(price.val() >= bound
        && first_order_price.val() >= bound
        && opposite
            .iter()
            .all(|&x| -cp * x >= (-intrinsic * cp).max(0.)))
    {
        return None;
    }

    Some(LiDengZhouMultiSpreadValuation {
        price,
        first_order_price,
        second_order_correction: price - first_order_price,
        long_delta,
        short_deltas,
        boundary_intercept_c: c_base,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiLiDengMultiAssetSpreadBasketSpec<T: Real = f64> {
    pub long_leg_forward: T,
    pub long_leg_weight: T,
    pub long_leg_vol: T,
    pub short_leg_forwards: Vec<T>,
    pub short_leg_weights: Vec<T>,
    pub short_leg_vols: Vec<T>,
    pub corr_long_short: Vec<T>,
    pub corr_short_short_equicorr: T,
    pub strike: T,
    pub maturity: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiLiDengMultiAssetSpreadBasketReport<T: Real = f64> {
    pub choi_gauss_hermite_price: T,
    pub li_deng_zhou_second_order_price: T,
    pub kirk_moment_matching_price: T,
    pub choi_vs_kirk_basis_bps: T,
    /// Difference between the boundary estimate and weighted Kirk price.
    pub li_deng_hessian_trace_correction: T,
    pub effective_composite_short_vol: T,
    /// Kirk delta with respect to the quoted long forward.
    pub long_leg_delta: T,
    /// Kirk delta per unit of aggregate short forward under proportional bumps.
    /// Zero if there are no held short positions.
    pub composite_short_leg_delta: T,
}

/// Compare fixed-order Choi quadrature of the full signed basket with the
/// composite Kirk and second-order spread approximations. The spot fields of
/// the Choi engine receive the supplied forwards with zero additional carry.
pub fn evaluate_choi_li_deng_multi_asset_spread_basket<T: Real>(
    s: &ChoiLiDengMultiAssetSpreadBasketSpec<T>,
) -> ChoiLiDengMultiAssetSpreadBasketReport<T> {
    let n = s.short_leg_forwards.len();
    let empty = |x| ChoiLiDengMultiAssetSpreadBasketReport {
        choi_gauss_hermite_price: x,
        li_deng_zhou_second_order_price: x,
        kirk_moment_matching_price: x,
        choi_vs_kirk_basis_bps: x,
        li_deng_hessian_trace_correction: x,
        effective_composite_short_vol: x,
        long_leg_delta: x,
        composite_short_leg_delta: x,
    };
    if n >= crate::choi_basket::MAX_CHOI_DIM
        || s.long_leg_weight.val() < 0.
        || s.corr_long_short.len() != n
        || s.short_leg_weights.len() != n
        || s.short_leg_vols.len() != n
    {
        return empty(T::from_f64(f64::NAN));
    }
    let values = TapeScope::rollback_on_err(|| {
        let mut corr = vec![vec![s.corr_short_short_equicorr; n + 1]; n + 1];
        corr[0][0] = T::one();
        for i in 1..=n {
            corr[i][i] = T::one();
            corr[0][i] = s.corr_long_short[i - 1];
            corr[i][0] = corr[0][i];
        }
        let mut spec = LiDengZhouMultiSpreadSpec {
            long_spot: s.long_leg_forward,
            long_div_yield: s.risk_free_rate,
            long_vol: s.long_leg_vol,
            short_spots: s.short_leg_forwards.clone(),
            short_weights: s.short_leg_weights.clone(),
            short_vols: s.short_leg_vols.clone(),
            short_div_yields: vec![s.risk_free_rate; n],
            correlation_matrix: corr,
            strike: s.strike,
            risk_free_rate: s.risk_free_rate,
            expiry: s.maturity,
            is_call: true,
        };
        // Preserve the long product and the full signed gap until
        // after comparing against the aggregate short and strike.
        let basket = spec.choi_spec(s.long_leg_weight);
        let choi = price_choi_sum_of_bsm_basket_option(&basket).price;
        if !choi.all_lanes_finite() {
            return Err(());
        }
        let gap = weighted_gap(&basket.weights, &basket.spots, s.strike);
        spec.long_spot *= s.long_leg_weight;
        let ldz = ldz_boundary(&spec).map_or(choi, |p| p.price);
        (ldz.all_lanes_finite() && gap.all_lanes_finite())
            .then_some((choi, ldz, gap))
            .ok_or(())
    });
    let Ok((choi, ldz, gap)) = values else {
        return empty(T::from_f64(f64::NAN));
    };
    let mut wf: Vec<T> = (0..n)
        .map(|i| s.short_leg_weights[i] * s.short_leg_forwards[i])
        .collect();
    let mut short = T::zero();
    let mut var_s = T::zero();
    for &wf_i in &wf {
        short += wf_i;
    }
    let unit = basket_unit(wf.iter().map(|x| x.val().abs()).fold(0., f64::max));
    if unit != 1. {
        for x in &mut wf {
            *x *= T::from_f64(unit.recip());
        }
    }
    for i in 0..n {
        var_s += wf[i] * wf[i] * s.short_leg_vols[i] * s.short_leg_vols[i];
        for j in 0..i {
            var_s += T::from_f64(2.0)
                * wf[i]
                * wf[j]
                * s.corr_short_short_equicorr
                * s.short_leg_vols[i]
                * s.short_leg_vols[j];
        }
    }
    let cross = (0..n)
        .map(|i| wf[i] * s.corr_long_short[i] * s.short_leg_vols[i])
        .fold(T::zero(), |a, x| a + x);
    let (eff_short_vol, rho_ls) = if var_s.val() > 0. && short.val() != 0. {
        let weighted_vol = var_s.sqrt();
        (
            weighted_vol / (short.abs() * unit.recip()),
            (cross / weighted_vol).max_val(-T::one()).min_val(T::one()),
        )
    } else {
        (T::zero(), T::zero())
    };
    let f_long = s.long_leg_weight * s.long_leg_forward;
    let f_short = short;
    let k = s.strike;
    let t = s.maturity;
    let k_eff = f_short + k;
    let sigma_hat = if k_eff.val() > 0. {
        eff_short_vol * f_short / k_eff
    } else {
        T::zero()
    };
    let kirk_vol = correlated_difference_std_dev(s.long_leg_vol, sigma_hat, rho_ls);
    let df = (-s.risk_free_rate * t).exp();
    let kirk = ql_vol::black76_price_with_difference(f_long, k_eff, gap, kirk_vol, t, df, true);
    let (long_delta, short_delta) = if t.val() > 0.
        && kirk_vol.val() > 0.
        && f_long.val() > 0.
        && k_eff.val() > 0.
    {
        let sd = kirk_vol * t.sqrt();
        let m = if gap.val().abs() < 0.5 * k_eff.val() {
            (gap / k_eff).ln_1p()
        } else {
            log_ratio(f_long, k_eff)
        };
        let d1 = m / sd + sd * 0.5;
        let d2 = d1 - sd;
        // Under a proportional short-forward bump the shares in the short
        // basket stay fixed, but its Kirk loading B/(B+K) changes.
        let vol_risk =
            d2.norm_pdf() * t.sqrt() * (sigma_hat - rho_ls * s.long_leg_vol) * eff_short_vol * k
                / (k_eff * kirk_vol);
        (d1.norm_cdf(), vol_risk - d2.norm_cdf())
    } else {
        let delta = signed_delta(f_long, k_eff, gap, kirk_vol, t, true);
        (delta, -delta)
    };
    ChoiLiDengMultiAssetSpreadBasketReport {
        choi_gauss_hermite_price: choi,
        li_deng_zhou_second_order_price: ldz,
        kirk_moment_matching_price: kirk,
        choi_vs_kirk_basis_bps: (choi - kirk) / kirk.abs().max_val(T::from_f64(unit * 1e-8)) * 1e4,
        li_deng_hessian_trace_correction: ldz - kirk,
        effective_composite_short_vol: eff_short_vol,
        long_leg_delta: df * s.long_leg_weight * long_delta,
        composite_short_leg_delta: if s.short_leg_weights.iter().all(passive_zero) {
            T::zero()
        } else {
            df * short_delta
        },
    }
}
// Haug (2007, Ch. 5.1) & Stulz (1982) Two-Asset Minimum & Maximum Rainbow Option
// (`Call-on-Min`, `Call-on-Max`, `Put-on-Min`, `Put-on-Max`) & Margrabe Exchange Parity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StulzTwoAssetRainbowOptionSpec<T: Real = f64> {
    pub spot_asset_1_s1: T,
    pub spot_asset_2_s2: T,
    pub strike_price_k: T,
    pub vol_asset_1_sigma1: T,
    pub vol_asset_2_sigma2: T,
    pub correlation_rho: T,
    pub dividend_yield_1_q1: T,
    pub dividend_yield_2_q2: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StulzTwoAssetRainbowOptionReport<T: Real = f64> {
    pub call_on_min_value: T,
    pub call_on_max_value: T,
    pub put_on_min_value: T,
    pub put_on_max_value: T,
    pub margrabe_exchange_option_value: T,
    pub vanilla_call_sum_benchmark: T,
    pub stulz_sum_parity_residual: T,
}

pub fn evaluate_stulz_two_asset_rainbow_option<T: Real>(
    spec: &StulzTwoAssetRainbowOptionSpec<T>,
) -> StulzTwoAssetRainbowOptionReport<T> {
    let s1 = spec.spot_asset_1_s1;
    let s2 = spec.spot_asset_2_s2;
    let k = spec.strike_price_k;
    let v1 = spec.vol_asset_1_sigma1;
    let v2 = spec.vol_asset_2_sigma2;
    let rho = spec.correlation_rho;
    let q1 = spec.dividend_yield_1_q1;
    let q2 = spec.dividend_yield_2_q2;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t;
    let pv_s1 = s1 * (-q1 * t).exp();
    let pv_s2 = s2 * (-q2 * t).exp();
    let margrabe_exch = exchange_price(pv_s1, pv_s2, v1, v2, rho, t, true);
    let vanilla_sum = black_scholes_price(s1, k, v1, t, r, q1, true)
        + black_scholes_price(s2, k, v2, t, r, q2, true);
    let c_min =
        StulzRainbowEngine::price(s1, s2, k, r, q1, q2, v1, v2, rho, t, RainbowKind::CallOnMin);
    let c_max = vanilla_sum - c_min;
    let parity_res = (c_min + c_max) - vanilla_sum;
    let p_max =
        StulzRainbowEngine::price(s1, s2, k, r, q1, q2, v1, v2, rho, t, RainbowKind::PutOnMax);
    let p_min = black_scholes_price(s1, k, v1, t, r, q1, false)
        + black_scholes_price(s2, k, v2, t, r, q2, false)
        - p_max;
    StulzTwoAssetRainbowOptionReport {
        call_on_min_value: c_min,
        call_on_max_value: c_max,
        put_on_min_value: p_min,
        put_on_max_value: p_max,
        margrabe_exchange_option_value: margrabe_exch,
        vanilla_call_sum_benchmark: vanilla_sum,
        stulz_sum_parity_residual: parity_res,
    }
}
