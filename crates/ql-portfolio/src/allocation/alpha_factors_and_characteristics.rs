//! Active alpha law, factor-neutral/cointegrated baskets, and characteristic-based policies.

use super::markowitz_and_risk_budgeting::{
    dot, solve_two_asset_covariance, try_solve_dense_allocation_v16, validate_covariance,
};
use crate::SpanningTestError;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::scaled_math::{hypot, mul_ratio};

#[derive(Clone, Debug, PartialEq)]
pub struct GrinoldKahnClarkeFundamentalLawSpec<T: Real = f64> {
    pub standardized_scores_z: Vec<T>,
    pub residual_volatilities: Vec<T>,
    pub benchmark_weights: Vec<T>,
    pub information_coefficient_ic: T,
    pub rebalances_per_year: usize,
    /// Probability of retaining the signal at each rebalance, in [0, 1].
    pub signal_autocorrelation_rho: T,
    /// Annual residual risk budget, in the same units as residual volatilities.
    pub target_tracking_error: T,
    pub max_active_weight_bound: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GrinoldKahnClarkeFundamentalLawReport<T: Real = f64> {
    pub nominal_breadth_br: T,
    pub autocorrelation_adjusted_breadth_br_eff: T,
    /// Conditional annual forecasts at the supplied scores.
    pub refined_alphas: Vec<T>,
    pub unconstrained_active_weights: Vec<T>,
    pub constrained_active_weights: Vec<T>,
    pub transfer_coefficient_tc: T,
    pub unconstrained_information_ratio: T,
    pub constrained_information_ratio: T,
    pub expected_active_return: T,
    pub optimal_active_risk_aversion_lambda: T,
}

pub(crate) fn column_norm<T: Real>(v: &[T]) -> T {
    let scale = v.iter().fold(0.0_f64, |s, x| s.max(x.val().abs()));
    if scale == 0. {
        return T::zero();
    }
    v.iter()
        .fold(T::zero(), |a, &x| {
            let u = x / scale;
            a + u * u
        })
        .sqrt()
        * scale
}

// Under diagonal residual risk, free positions are proportional to alpha /
// variance. Saturate the binding limits in order, then lift that face in T.
fn constrained_active_weights<T: Real>(
    scores: &[T],
    vols: &[T],
    limits: &[T],
    target: T,
) -> Vec<T> {
    let n = scores.len();
    let mut weights = vec![T::zero(); n];
    if target.val() == 0. {
        return weights;
    }
    let mut order = (0..n)
        .filter(|&i| scores[i].val() != 0.)
        .collect::<Vec<_>>();
    let ratio = |i: usize| (limits[i].val() * vols[i].val() / scores[i].val()).abs();
    order.sort_by(|&i, &j| ratio(i).total_cmp(&ratio(j)));
    let mut remaining = vec![0.; order.len() + 1];
    for (j, &i) in order.iter().enumerate().rev() {
        remaining[j] = scores[i].val().hypot(remaining[j + 1]);
    }
    let mut free = scores.to_vec();
    let mut risk_left = T::one();
    for (j, &i) in order.iter().enumerate() {
        if ratio(i) * remaining[j] >= target.val() * risk_left.val().max(0.).sqrt() {
            break;
        }
        let usage = limits[i] * vols[i] / target;
        risk_left -= usage * usage;
        weights[i] = limits[i];
        free[i] = T::zero();
    }
    let norm = column_norm(&free);
    if norm.val() != 0. && risk_left.val() > 0. {
        let residual = target * risk_left.sqrt();
        for i in 0..n {
            weights[i] += (free[i] / norm) * residual / vols[i];
        }
    }
    weights
}

/// Diagonal annual residual risk with active caps and no short positions.
/// Cash absorbs the balance. Binding caps can leave unused risk.
/// [Kahn (4.21)–(4.25)](https://rpc.cfainstitute.org/-/media/documents/book/rf-publication/2018/future-of-investment-management-kahn.pdf#page=67)
/// counts independent refreshes. Each signal is retained with probability
/// ρ and otherwise replaced by an independent forecast. Conditional IR
/// uses the observed score norm, giving |IC|√BR when the scores have
/// unit mean square. See [Clarke et al. (2)–(9)](https://people.duke.edu/~charvey/Teaching/BA491_2005/Transfer_coefficient.pdf#page=3).
pub fn evaluate_grinold_kahn_clarke_fundamental_law<T: Real>(
    s: &GrinoldKahnClarkeFundamentalLawSpec<T>,
) -> GrinoldKahnClarkeFundamentalLawReport<T> {
    let n = s.standardized_scores_z.len();
    let m = s.rebalances_per_year;
    let ic = s.information_coefficient_ic;
    let rho = s.signal_autocorrelation_rho;
    let target = s.target_tracking_error;
    let bound = s.max_active_weight_bound;
    let vols = &s.residual_volatilities;
    if n == 0
        || m == 0
        || vols.len() != n
        || s.benchmark_weights.len() != n
        || ![ic, rho, target, bound]
            .iter()
            .chain(&s.standardized_scores_z)
            .all(Real::all_lanes_finite)
        || !vols.iter().all(|v| v.all_lanes_finite() && v.val() > 0.)
        || !s
            .benchmark_weights
            .iter()
            .all(|b| b.all_lanes_finite() && b.val() >= 0.)
        || ic.val().abs() > 1.
        || !(0. ..=1.).contains(&rho.val())
        || target.val() < 0.
        || bound.val() < 0.
    {
        let nan = T::from_f64(f64::NAN);
        return GrinoldKahnClarkeFundamentalLawReport {
            nominal_breadth_br: nan,
            autocorrelation_adjusted_breadth_br_eff: nan,
            refined_alphas: vec![nan; n],
            unconstrained_active_weights: vec![nan; n],
            constrained_active_weights: vec![nan; n],
            transfer_coefficient_tc: nan,
            unconstrained_information_ratio: nan,
            constrained_information_ratio: nan,
            expected_active_return: nan,
            optimal_active_risk_aversion_lambda: nan,
        };
    }
    let br = T::from_f64(n as f64 * m as f64);
    let updates = (T::one() - rho) * m as f64;
    let bre = updates * n as f64;
    let scale = if updates.val() == 0. {
        T::zero()
    } else {
        ic * updates.sqrt()
    };
    // Only the direction selects binding caps. Retain the common IC
    // and renewal scale separately, including subnormal nonzero ICs.
    let z = &s.standardized_scores_z;
    let peak = z.iter().fold(0.0_f64, |m, x| m.max(x.val().abs()));
    let scores = if ic.val() == 0. || updates.val() == 0. || peak == 0. {
        vec![T::zero(); n]
    } else {
        z.iter().map(|&x| x / peak * ic.val().signum()).collect()
    };
    let alpha = z
        .iter()
        .zip(vols)
        .map(|(&x, &v)| x * scale * v)
        .collect::<Vec<_>>();
    let norm_u = column_norm(&scores);
    let limits = scores
        .iter()
        .zip(&s.benchmark_weights)
        .map(|(z, &b)| {
            if z.val() < 0. {
                -b.min_val(bound)
            } else {
                bound
            }
        })
        .collect::<Vec<_>>();
    let wu = if norm_u.val() == 0. {
        vec![T::zero(); n]
    } else {
        scores
            .iter()
            .zip(vols)
            .map(|(&z, &v)| (z / norm_u) * target / v)
            .collect()
    };
    let wc = constrained_active_weights(&scores, vols, &limits, target);
    let exposure = wc
        .iter()
        .zip(vols)
        .map(|(&w, &v)| w * v)
        .collect::<Vec<_>>();
    let risk = column_norm(&exposure);
    let rc = dot(&alpha, &wc);

    let tc = if norm_u.val() == 0. || risk.val() == 0. {
        T::zero()
    } else {
        (dot(&scores, &exposure) / norm_u / risk)
            .max_val(T::zero())
            .min_val(T::one())
    };
    let iru = T::sum_products(&[(ScaledJetCoeff::from_f64(peak), [norm_u, scale.abs()])]);
    let irc = tc * iru;
    let lam = if target.val() == 0. {
        T::from_f64(if norm_u.val() == 0. {
            0.
        } else {
            f64::INFINITY
        })
    } else {
        iru * 0.5 / target
    };
    GrinoldKahnClarkeFundamentalLawReport {
        nominal_breadth_br: br,
        autocorrelation_adjusted_breadth_br_eff: bre,
        refined_alphas: alpha,
        unconstrained_active_weights: wu,
        constrained_active_weights: wc,
        transfer_coefficient_tc: tc,
        unconstrained_information_ratio: iru,
        constrained_information_ratio: irc,
        expected_active_return: rc,
        optimal_active_risk_aversion_lambda: lam,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GrinoldQianChristophersonAlphaDecaySpec<T: Real = f64> {
    pub fast_signal_ic0: T,
    pub fast_signal_half_life_months: T,
    pub slow_signal_ic0: T,
    pub slow_signal_half_life_months: T,
    pub signal_correlation: T,
    pub rebalance_horizon_months: T,
    /// Proportional trading cost. The single-horizon inputs omit realized turnover.
    pub transaction_cost_penalty: T,
    pub factor_active_exposures: Vec<T>,
    pub factor_benchmark_returns: Vec<T>,
    pub normal_factor_exposures: Vec<T>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GrinoldQianChristophersonAlphaDecayReport<T: Real = f64> {
    pub fast_decayed_ic: T,
    pub slow_decayed_ic: T,
    pub optimal_fast_signal_weight: T,
    pub optimal_slow_signal_weight: T,
    pub composite_blended_ic: T,
    /// Unavailable without IC variability, turnover and implementation risk.
    pub turnover_adjusted_information_ratio: T,
    pub christopherson_policy_return: T,
    pub christopherson_factor_timing_return: T,
    pub total_factor_contribution: T,
}

/// Project a standardized return onto the two standardized signals after
/// exponential IC decay. Use unit gross signal weight and retain the sign
/// of the composite IC for a pair of bearish signals. Attribution splits
/// the observed contribution into normal exposures and active deviations.
/// [Qian et al., equations (7)–(9)](https://gyanresearch.wdfiles.com/local--files/alpha/JPM_FA_07_Qian.pdf#page=5)
/// require portfolio turnover inputs beyond the IC half-lives.
pub fn evaluate_grinold_qian_christopherson_ic_decay_and_timing<T: Real>(
    s: &GrinoldQianChristophersonAlphaDecaySpec<T>,
) -> GrinoldQianChristophersonAlphaDecayReport<T> {
    let (one, zero, nan) = (T::one(), T::zero(), T::from_f64(f64::NAN));
    let horizon = s.rebalance_horizon_months;
    let decay = |ic: T, half: T| {
        if [ic, half, horizon].iter().all(Real::all_lanes_finite)
            && ic.val().abs() <= 1.
            && half.val() > 0.
            && horizon.val() >= 0.
        {
            ic * (-(horizon / half) * std::f64::consts::LN_2).exp()
        } else {
            nan
        }
    };
    let fd = decay(s.fast_signal_ic0, s.fast_signal_half_life_months);
    let sd = decay(s.slow_signal_ic0, s.slow_signal_half_life_months);
    let rho = s.signal_correlation;
    let (wf, ws, blend) = if !rho.all_lanes_finite()
        || !ql_math::is_psd_correlation3(fd.val(), sd.val(), rho.val())
    {
        (nan, nan, nan)
    } else {
        // The determinant of the signal covariance cancels on normalization.
        let fast = (-rho).mul_add(sd, fd);
        let slow = (-rho).mul_add(fd, sd);
        let gross = fast.abs() + slow.abs();
        if gross.val() == 0. {
            // Identical directions or no signal. Retain the slow forecast.
            (zero, one, sd)
        } else {
            let divisor = if fast.val() <= 0. && slow.val() <= 0. {
                -gross
            } else {
                gross
            };
            let (wf, ws) = (fast / divisor, slow / divisor);
            let norm = ql_math::correlated_difference_std_dev(wf, -ws, rho);
            (wf, ws, (wf * fd + ws * sd) / norm)
        }
    };
    let active = &s.factor_active_exposures;
    let normal = &s.normal_factor_exposures;
    let returns = &s.factor_benchmark_returns;
    let (policy, timing, total) = if active.len() == returns.len()
        && normal.len() == returns.len()
        && active
            .iter()
            .chain(normal)
            .chain(returns)
            .all(Real::all_lanes_finite)
    {
        let timing = active
            .iter()
            .zip(normal)
            .zip(returns)
            .fold(zero, |v, ((&a, &b), &r)| v + (a - b) * r);
        (dot(normal, returns), timing, dot(active, returns))
    } else {
        (nan, nan, nan)
    };
    GrinoldQianChristophersonAlphaDecayReport {
        fast_decayed_ic: fd,
        slow_decayed_ic: sd,
        optimal_fast_signal_weight: wf,
        optimal_slow_signal_weight: ws,
        composite_blended_ic: blend,
        turnover_adjusted_information_ratio: nan,
        christopherson_policy_return: policy,
        christopherson_factor_timing_return: timing,
        total_factor_contribution: total,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaleologoFactorNeutralAlphaSpec<T: Real = f64> {
    pub raw_alphas: Vec<T>,
    pub factor_loadings_b: Vec<Vec<T>>,
    pub factor_covariance_omega: Vec<Vec<T>>,
    pub sample_idio_variances: Vec<T>,
    pub idio_shrinkage_xi: T,
    pub idio_risk_aversion: T,
    pub factor_risk_aversion: T,
    pub factor_crowding_scores: Vec<T>,
    pub crowding_penalty_lambda: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaleologoFactorNeutralAlphaReport<T: Real = f64> {
    pub orthogonal_alphas: Vec<T>,
    pub shrunk_idio_variances: Vec<T>,
    pub pure_factor_neutral_weights: Vec<T>,
    pub crowding_penalized_weights: Vec<T>,
    pub residual_factor_exposures: Vec<T>,
    pub idiosyncratic_information_ratio: T,
    pub proportion_idiosyncratic_variance_pvi: T,
    pub expected_active_return: T,
}

fn remove_projection<T: Real>(residual: &mut [T], q: &[T]) -> T {
    let coefficient = dot(q, residual);
    for (r, &v) in residual.iter_mut().zip(q) {
        *r -= coefficient * v;
    }
    coefficient
}

// Orthonormal columns spanning D^(-1/2) B. Reorthogonalize to avoid
// treating a duplicate or rescaled exposure as an extra risk direction.
fn factor_basis<T: Real>(columns: &[Vec<T>]) -> Vec<Vec<T>> {
    let mut basis = Vec::<Vec<T>>::new();
    for col in columns {
        let mut v = col.clone();
        for _ in 0..2 {
            for q in &basis {
                remove_projection(&mut v, q);
            }
        }
        let norm = column_norm(&v);
        let reference = col.iter().fold(0.0_f64, |a, x| a.hypot(x.val()));
        if norm.val() > 64. * f64::EPSILON * reference {
            for x in &mut v {
                *x /= norm;
            }
            basis.push(v);
        }
    }
    basis
}

/// Project α/σ off the column space of B/σ, then solve the penalized
/// mean–variance problem in those factor coordinates. The two portfolios
/// are distinct. PVI measures the fraction of total variance from specific
/// risk in the penalized portfolio. Return unavailable estimates for
/// incompatible dimensions, invalid risk inputs or a non-PSD covariance.
pub fn solve_paleologo_factor_neutral_portfolio<T: Real>(
    s: &PaleologoFactorNeutralAlphaSpec<T>,
) -> PaleologoFactorNeutralAlphaReport<T> {
    let n = s.raw_alphas.len();
    let k = s.factor_covariance_omega.len();
    let xi = s.idio_shrinkage_xi;
    let g = s.idio_risk_aversion;
    let unavailable = || {
        let nan = T::from_f64(f64::NAN);
        PaleologoFactorNeutralAlphaReport {
            orthogonal_alphas: vec![nan; n],
            shrunk_idio_variances: vec![nan; n],
            pure_factor_neutral_weights: vec![nan; n],
            crowding_penalized_weights: vec![nan; n],
            residual_factor_exposures: vec![nan; k],
            idiosyncratic_information_ratio: nan,
            proportion_idiosyncratic_variance_pvi: nan,
            expected_active_return: nan,
        }
    };
    if n == 0
        || s.sample_idio_variances.len() != n
        || (s.factor_loadings_b.len() != n && !(k == 0 && s.factor_loadings_b.is_empty()))
        || s.factor_loadings_b.iter().any(|row| row.len() != k)
        || s.factor_crowding_scores.len() != k
        || ![xi, g, s.factor_risk_aversion, s.crowding_penalty_lambda]
            .iter()
            .chain(&s.raw_alphas)
            .chain(&s.factor_crowding_scores)
            .chain(s.factor_loadings_b.iter().flatten())
            .all(Real::all_lanes_finite)
        || !s
            .sample_idio_variances
            .iter()
            .all(|v| v.all_lanes_finite() && v.val() >= 0.)
        || !(0. ..=1.).contains(&xi.val())
        || g.val() <= 0.
        || s.factor_risk_aversion.val() < 0.
        || s.crowding_penalty_lambda.val() < 0.
        || (k > 0 && validate_covariance(&s.factor_covariance_omega, true).is_err())
    {
        return unavailable();
    }
    let Ok(d) = TapeScope::rollback_on_err(|| {
        let mean = s
            .sample_idio_variances
            .iter()
            .fold(T::zero(), |sum, &v| sum + v / n as f64);
        let d = s
            .sample_idio_variances
            .iter()
            .map(|&v| v * (T::one() - xi) + mean * xi)
            .collect::<Vec<_>>();
        d.iter()
            .all(|v| v.val() > 0. && v.all_lanes_finite())
            .then_some(d)
            .ok_or(())
    }) else {
        return unavailable();
    };
    let vols = d.iter().map(|v| v.sqrt()).collect::<Vec<_>>();
    let loading = |i: usize, j: usize| s.factor_loadings_b[i][j];
    let columns = (0..k)
        .map(|j| (0..n).map(|i| loading(i, j) / vols[i]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let q = factor_basis(&columns);
    let mut residual = s
        .raw_alphas
        .iter()
        .zip(&vols)
        .map(|(&a, &v)| a / v)
        .collect::<Vec<_>>();
    let rhs = q
        .iter()
        .map(|col| remove_projection(&mut residual, col))
        .collect::<Vec<_>>();
    if q.len() == n {
        residual.fill(T::zero());
    }
    let weights = |a: &[T]| {
        a.iter()
            .zip(&vols)
            .map(|(&z, &v)| z / v / g)
            .collect::<Vec<_>>()
    };
    let orthogonal_alphas = residual.iter().zip(&vols).map(|(&z, &v)| z * v).collect();
    let pure_factor_neutral_weights = weights(&residual);
    let idiosyncratic_information_ratio = column_norm(&residual);

    // D^(-1/2) B = Q R. Only the Q coordinates require a solve:
    // (I + R Ω_tilde R') y = Q' D^(-1/2) alpha.
    let r = q
        .iter()
        .map(|a| columns.iter().map(|b| dot(a, b)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut system = Vec::with_capacity(r.len());
    for (i, a) in r.iter().enumerate() {
        let omega_a = s
            .factor_covariance_omega
            .iter()
            .enumerate()
            .map(|(p, row)| {
                let c = s.factor_crowding_scores[p];
                (s.factor_risk_aversion * dot(row, a) + s.crowding_penalty_lambda * c * c * a[p])
                    / g
            })
            .collect::<Vec<_>>();
        let mut row = r.iter().map(|b| dot(b, &omega_a)).collect::<Vec<_>>();
        row[i] += T::one();
        system.push(row);
    }
    if !system.is_empty() {
        let solution = try_solve_dense_allocation_v16(&system, &rhs)
            .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); q.len()]);
        for (z, col) in solution.into_iter().zip(&q) {
            for (y, &a) in residual.iter_mut().zip(col) {
                *y += z * a;
            }
        }
    }
    let w = weights(&residual);
    let exposures = (0..k)
        .map(|j| (0..n).fold(T::zero(), |a, i| a + loading(i, j) * w[i]))
        .collect::<Vec<_>>();
    // PVI is homogeneous in positions. Normalize before squaring so
    // tiny and large active bets retain the same variance split.
    let peak = w.iter().fold(0.0_f64, |m, x| m.max(x.val().abs()));
    let pvi = if !w.iter().all(Real::all_lanes_finite) {
        T::from_f64(f64::NAN)
    } else if peak == 0. {
        T::zero()
    } else {
        let idio = w.iter().zip(&d).fold(T::zero(), |sum, (&w, &d)| {
            let z = w / peak;
            sum + z * z * d
        });
        let f = exposures.iter().map(|&x| x / peak).collect::<Vec<_>>();
        let factor = s
            .factor_covariance_omega
            .iter()
            .zip(&f)
            .fold(T::zero(), |sum, (row, &x)| sum + x * dot(row, &f));
        idio / (idio + factor)
    };
    PaleologoFactorNeutralAlphaReport {
        orthogonal_alphas,
        shrunk_idio_variances: d,
        pure_factor_neutral_weights,
        expected_active_return: dot(&s.raw_alphas, &w),
        crowding_penalized_weights: w,
        residual_factor_exposures: exposures,
        idiosyncratic_information_ratio,
        proportion_idiosyncratic_variance_pvi: pvi,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct JohansenTsayVecmCointegrationSpec<T: Real = f64> {
    pub price_series: Vec<[T; 2]>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct JohansenTsayVecmCointegrationReport<T: Real = f64> {
    pub canonical_eigenvalues: [T; 2],
    pub johansen_trace_stat_r0: T,
    pub johansen_trace_stat_r1: T,
    pub johansen_max_eigen_stat_r0: T,
    pub cointegrating_vector_beta: [T; 2],
    pub adjustment_speed_alpha: [T; 2],
    pub ou_mean_reversion_kappa: T,
    pub ou_half_life_periods: T,
    pub terminal_spread_z_score: T,
}

// Orthogonalize the two demeaned columns. Each row of the transform gives
// the coefficients of one unit column in the input coordinates.
fn johansen_basis<T: Real>(cols: &[Vec<T>; 2]) -> ([Vec<T>; 2], [[T; 2]; 2]) {
    let [x, y] = cols;
    let nx = column_norm(x);
    let inv = if nx.val() == 0. {
        T::zero()
    } else {
        T::one() / nx
    };
    let q0 = x.iter().map(|&a| a * inv).collect::<Vec<_>>();
    let mut q1 = y.clone();
    let mut proj = remove_projection(&mut q1, &q0);
    proj += remove_projection(&mut q1, &q0);
    let ny = column_norm(&q1);
    let iy = if ny.val() <= 64. * f64::EPSILON * column_norm(y).val() {
        T::zero()
    } else {
        T::one() / ny
    };
    for b in &mut q1 {
        *b *= iy;
    }
    ([q0, q1], [[inv, T::zero()], [-proj * inv * iy, iy]])
}

// Near a unit canonical root, 1−λ is the residual variance of the
// normalized level direction after projection onto the changes.
fn canonical_stat<T: Real>(
    root: T,
    u: T,
    v: T,
    levels: &[Vec<T>; 2],
    changes: &[Vec<T>; 2],
    m: f64,
) -> (T, T) {
    if root.val() <= 0.5 {
        return (root, -(-root).ln_1p() * m);
    }
    let scale = hypot(u, v);
    let (a, b) = (u / scale, v / scale);
    let mut residual = levels[0]
        .iter()
        .zip(&levels[1])
        .map(|(&x, &y)| a * x + b * y)
        .collect::<Vec<_>>();
    let norm = dot(&residual, &residual);
    for column in changes {
        remove_projection(&mut residual, column);
    }
    let gap = dot(&residual, &residual) / norm;
    if gap.val() <= (64. * f64::EPSILON).powi(2) {
        // Preserve the finite short-sample convention for exact dependence.
        let limit = T::from_f64(1. - 1e-12);
        (limit, -(-limit).ln_1p() * m)
    } else {
        (T::one() - gap, -gap.ln() * m)
    }
}

/// Two-series Johansen VECM with an intercept and no lagged changes.
/// The leading canonical direction has first coefficient one when possible.
/// Dependent columns contribute no further directions. Perfect correlations
/// retain the finite trace-statistic convention for short samples.
/// The OU speed is −log(1 + βᵀα) per observation. Nonpositive or
/// explosive AR coefficients have no stationary OU interpretation.
pub fn solve_johansen_tsay_vecm_cointegration_basket<T: Real>(
    s: &JohansenTsayVecmCointegrationSpec<T>,
) -> JohansenTsayVecmCointegrationReport<T> {
    let prices = &s.price_series;
    if prices.len() < 3 || !prices.iter().flatten().all(Real::all_lanes_finite) {
        let nan = T::from_f64(f64::NAN);
        return JohansenTsayVecmCointegrationReport {
            canonical_eigenvalues: [nan; 2],
            johansen_trace_stat_r0: nan,
            johansen_trace_stat_r1: nan,
            johansen_max_eigen_stat_r0: nan,
            cointegrating_vector_beta: [nan; 2],
            adjustment_speed_alpha: [nan; 2],
            ou_mean_reversion_kappa: nan,
            ou_half_life_periods: nan,
            terminal_spread_z_score: nan,
        };
    }
    let m = (prices.len() - 1) as f64;
    let origin = prices[0];
    // Freeze the units for AD. Subtract the origin before computing means.
    let mut units = [0.; 2];
    for row in prices {
        for j in 0..2 {
            units[j] = f64::max(units[j], (row[j].val() - origin[j].val()).abs());
        }
    }
    let units = units.map(|u| if u == 0. { 1. } else { u });
    let centered = |mut x: Vec<T>| {
        let base = x.first().copied().unwrap_or_else(T::zero);
        let mean = x.iter().fold(T::zero(), |a, &b| a + (b - base)) / m;
        for v in &mut x {
            *v = (*v - base) - mean;
        }
        x
    };
    let changes = core::array::from_fn(|j| {
        centered(
            prices
                .windows(2)
                .map(|w| (w[1][j] - w[0][j]) / units[j])
                .collect(),
        )
    });
    let levels = core::array::from_fn(|j| {
        centered(
            prices
                .windows(2)
                .map(|w| (w[0][j] - origin[j]) / units[j])
                .collect(),
        )
    });
    let (d, _) = johansen_basis(&changes);
    let (l, transform) = johansen_basis(&levels);
    // Squared singular values of Q_delta' Q_level give the canonical roots.
    let [a, b, c, e] = [
        dot(&d[0], &l[0]),
        dot(&d[0], &l[1]),
        dot(&d[1], &l[0]),
        dot(&d[1], &l[1]),
    ];
    let (xx, xy, yy) = (a * a + c * c, a * b + c * e, b * b + e * e);
    let disc = if xx.val() == yy.val() && xy.val() == 0. {
        T::zero()
    } else {
        hypot(xx - yy, xy * 2.)
    };
    let lambda = (xx + yy + disc) * 0.5;
    let determinant = a * e - b * c;
    let second = if lambda.val() == 0. {
        T::zero()
    } else {
        determinant * determinant / lambda
    };
    let [u, v] = if disc.val() == 0. {
        [T::one(), T::zero()]
    } else if xx.val() >= yy.val() {
        [lambda - yy, xy]
    } else {
        [xy, lambda - xx]
    };
    let (l1, max0) = canonical_stat(lambda, u, v, &l, &d, m);
    let (l2, tr1) = canonical_stat(second, -v, u, &l, &d, m);
    let p = u * transform[0][0] + v * transform[1][0];
    let q = v * transform[1][1];
    let (beta, base) = if p.val() != 0. {
        ([T::one(), q / p], 0)
    } else if q.val() != 0. {
        ([T::zero(), T::one()], 1)
    } else {
        ([T::one(), T::zero()], 0)
    };
    let lag = levels[0]
        .iter()
        .zip(&levels[1])
        .map(|(&a, &b)| beta[0] * a + beta[1] * b)
        .collect::<Vec<_>>();
    let den = dot(&lag, &lag);
    let alpha = changes.each_ref().map(|r| {
        if den.val() > 0. {
            dot(r, &lag) / den
        } else {
            T::zero()
        }
    });
    let change = dot(&alpha, &beta);
    // The unit-root limit has zero reversion speed and infinite half-life.
    let kappa = if change.val() > -1. && change.val() <= 0. {
        -change.ln_1p()
    } else {
        T::from_f64(f64::NAN)
    };
    let half = if kappa.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        T::from_f64(std::f64::consts::LN_2) / kappa
    };
    let spread = |x: &[T; 2]| {
        beta[0] * ((x[0] - origin[0]) / units[0]) + beta[1] * ((x[1] - origin[1]) / units[1])
    };
    let avg = prices.iter().fold(T::zero(), |sum, x| sum + spread(x)) / prices.len() as f64;
    let var = prices.iter().fold(T::zero(), |s, y| {
        let v = spread(y) - avg;
        s + v * v
    }) / m;
    let zscore = if var.val() > 0. {
        (spread(prices.last().unwrap()) - avg) / var.sqrt()
    } else {
        T::zero()
    };
    JohansenTsayVecmCointegrationReport {
        canonical_eigenvalues: [l1, l2],
        johansen_trace_stat_r0: tr1 + max0,
        johansen_trace_stat_r1: tr1,
        johansen_max_eigen_stat_r0: max0,
        cointegrating_vector_beta: core::array::from_fn(|i| beta[i] * (units[base] / units[i])),
        adjustment_speed_alpha: core::array::from_fn(|i| alpha[i] * (units[i] / units[base])),
        ou_mean_reversion_kappa: kappa,
        ou_half_life_periods: half,
        terminal_spread_z_score: zscore,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LopezDePradoCausalFactorSpec<T: Real = f64> {
    pub true_causal_beta_xy: T,
    pub confounder_to_factor_axz: T,
    pub confounder_to_return_byz: T,
    pub factor_to_collider_ccx: T,
    pub return_to_collider_ccy: T,
    pub confounder_var: T,
    pub factor_idiosyncratic_var: T,
    pub return_idiosyncratic_var: T,
    pub collider_idiosyncratic_var: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LopezDePradoCausalFactorReport<T: Real = f64> {
    pub unadjusted_observational_beta: T,
    pub backdoor_adjusted_beta: T,
    pub kitchen_sink_collider_conditioned_beta: T,
    pub omitted_confounder_bias: T,
    pub collider_stratification_bias: T,
    pub backdoor_recovery_abs_error: T,
}

/// Population slopes in a linear model with independent innovations.
/// The backdoor regression needs positive residual variation of X after
/// controlling for Z. Further conditioning on C requires residual variation
/// of C after controlling for both X and Z.
pub fn evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias<T: Real>(
    s: &LopezDePradoCausalFactorSpec<T>,
) -> LopezDePradoCausalFactorReport<T> {
    let a = s.confounder_to_factor_axz;
    let b = s.true_causal_beta_xy;
    let by = s.confounder_to_return_byz;
    let cx = s.factor_to_collider_ccx;
    let cy = s.return_to_collider_ccy;
    let [vz, vx, vy, vc] = [
        s.confounder_var,
        s.factor_idiosyncratic_var,
        s.return_idiosyncratic_var,
        s.collider_idiosyncratic_var,
    ];
    let nan = T::from_f64(f64::NAN);
    let variance = |v: T| v.all_lanes_finite() && v.val() >= 0.;
    let valid = [a, b, by].iter().all(Real::all_lanes_finite)
        && variance(vz)
        && variance(vx)
        && variance(vy);
    // Keep x²v+u in normalized units even if it overflows before division.
    let scaled = |x: T, v: T, u: T| {
        let unit = ScaledJetCoeff::from_f64(1.);
        let first = ScaledJetCoeff::from_f64(x.val()) * x.val() * v.val();
        let k = if u.val() == 0. || first.to_f64() > u.val() {
            unit / first
        } else {
            unit / u.val()
        };
        (
            k,
            T::sum_products(&[(k, [x, x, v]), (k, [u, T::one(), T::one()])]),
        )
    };
    let (observed, omitted) = if valid && (vx.val() > 0. || (a.val() != 0. && vz.val() > 0.)) {
        let (k, d) = scaled(a, vz, vx);
        let one = T::one();
        let observed = T::sum_products(&[
            (k, [b, a, a, vz]),
            (k, [by, a, vz, one]),
            (k, [b, vx, one, one]),
        ]) / d;
        (observed, T::sum_products(&[(k, [by, a, vz])]) / d)
    } else {
        (nan, nan)
    };
    let identified = valid && vx.val() > 0.;
    let (adjusted, bias) = if identified
        && variance(vc)
        && cx.all_lanes_finite()
        && cy.all_lanes_finite()
        && (vc.val() > 0. || (cy.val() != 0. && vy.val() > 0.))
    {
        // After partialling out Z the numerator for the X coefficient
        // simplifies to β Var(εc) − cx cy Var(εy).
        let (k, d) = scaled(cy, vy, vc);
        let one = T::one();
        let adjusted = T::sum_products(&[(k, [b, vc, one]), (-k, [cx, cy, vy])]) / d;
        let bias = -T::sum_products(&[(k, [cx, cy, vy, one]), (k, [b, cy, cy, vy])]) / d;
        (adjusted, bias)
    } else {
        (nan, nan)
    };
    LopezDePradoCausalFactorReport {
        unadjusted_observational_beta: observed,
        backdoor_adjusted_beta: if identified { b } else { nan },
        kitchen_sink_collider_conditioned_beta: adjusted,
        omitted_confounder_bias: omitted,
        collider_stratification_bias: bias,
        backdoor_recovery_abs_error: if identified { T::zero() } else { nan },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MadhavanAbnerHillEtfApArbitrageSpec<T: Real = f64> {
    /// Executable ETF quote per share. Use the bid for creation and the ask for redemption.
    pub etf_market_price: T,
    pub reported_inav: T,
    pub futures_beta_return: T,
    pub stale_underlying_weight: T,
    /// Symmetric creation or redemption charge per basket in basis points.
    pub ap_creation_fee_bps: T,
    pub basket_bid_ask_spread_bps: T,
    pub creation_unit_volatility_bps: T,
    pub ap_risk_aversion: T,
    pub embedded_unrealized_gain_fraction: T,
    pub annual_redemption_turnover: T,
    pub capital_gains_tax_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MadhavanAbnerHillEtfApArbitrageReport<T: Real = f64> {
    pub synchronous_economic_nav: T,
    pub illusionary_inav_premium_bps: T,
    pub true_arbitrage_basis_bps: T,
    pub ap_no_arbitrage_half_band_bps: T,
    pub net_ap_creation_redemption_profit_bps: T,
    /// Unconstrained mean–variance exposure. Negative values denote redemption.
    pub optimal_ap_creation_intensity: T,
    /// Current-year tax deferred if cash redemptions would realize pro-rata gains.
    pub annual_in_kind_heartbeat_tax_alpha_bps: T,
    /// Unavailable without investor cash flows, basis, fees and future realization.
    pub etf_vs_mutual_fund_after_tax_advantage_bps: T,
}

/// Mark the stale fraction with the supplied futures return, then subtract
/// one AP fee and half the quoted basket spread (Hill, 2025, Exhibit 9).
/// For a position x, optimize x·basis − |x|·cost − γσ²x²/2 in decimal
/// units. The AP pays execution fees. They are separate from investors’
/// [tax deferral](https://econ.utk.edu/wp-content/uploads/2023/04/Moussawi-ETF_Tax.pdf#page=5).
pub fn evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha<T: Real>(
    s: &MadhavanAbnerHillEtfApArbitrageSpec<T>,
) -> MadhavanAbnerHillEtfApArbitrageReport<T> {
    let (one, zero, nan) = (T::one(), T::zero(), T::from_f64(f64::NAN));
    let nonnegative = |x: T| x.all_lanes_finite() && x.val() >= 0.;
    let fraction = |x: T| nonnegative(x) && x.val() <= 1.;
    let price = s.etf_market_price;
    let inav = s.reported_inav;
    let adjusted = inav
        * s.futures_beta_return
            .mul_add(s.stale_underlying_weight, one);
    let sync = if fraction(s.stale_underlying_weight)
        && inav.val() > 0.
        && adjusted.val() > 0.
        && adjusted.all_lanes_finite()
    {
        adjusted
    } else {
        nan
    };
    let premium = |nav: T| {
        if nav.all_lanes_finite() && price.all_lanes_finite() && nav.val() > 0. && price.val() > 0.
        {
            ((price - nav) / nav) * 10_000.
        } else {
            nan
        }
    };
    let basis = premium(sync);
    let band = if nonnegative(s.ap_creation_fee_bps) && nonnegative(s.basket_bid_ask_spread_bps) {
        s.ap_creation_fee_bps + s.basket_bid_ask_spread_bps * 0.5
    } else {
        nan
    };
    let profit = if basis.all_lanes_finite() && band.all_lanes_finite() {
        (basis.abs() - band).max_val(zero)
    } else {
        nan
    };
    let sigma = s.creation_unit_volatility_bps;
    let gamma = s.ap_risk_aversion;
    let intensity = if profit.val() == 0. {
        zero
    } else if nonnegative(sigma) && nonnegative(gamma) && sigma.val() > 0. && gamma.val() > 0. {
        (profit / sigma) * (basis.val().signum() * 10_000.) / sigma / gamma
    } else {
        nan
    };
    let tax = if fraction(s.embedded_unrealized_gain_fraction)
        && nonnegative(s.annual_redemption_turnover)
        && fraction(s.capital_gains_tax_rate)
    {
        s.embedded_unrealized_gain_fraction
            * s.annual_redemption_turnover
            * s.capital_gains_tax_rate
            * 10_000.
    } else {
        nan
    };
    MadhavanAbnerHillEtfApArbitrageReport {
        synchronous_economic_nav: sync,
        illusionary_inav_premium_bps: premium(inav),
        true_arbitrage_basis_bps: basis,
        ap_no_arbitrage_half_band_bps: band,
        net_ap_creation_redemption_profit_bps: profit,
        optimal_ap_creation_intensity: intensity,
        annual_in_kind_heartbeat_tax_alpha_bps: tax,
        etf_vs_mutual_fund_after_tax_advantage_bps: nan,
    }
}

/// Specification for the Brandt–Santa-Clara–Valkanov (2009) Parametric Portfolio Policy (PPP) engine.
///
/// Reference: Brandt, Santa-Clara & Valkanov (2009, *Review of Financial Studies* 22(9),
/// "Parametric Portfolio Policies: Exploiting Characteristics in the Cross-Section of Equity Returns").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtSantaClaraValkanovPppSpec<T: Real> {
    /// Expected return of the value characteristic tilt portfolio $\mu_{\text{val}}$.
    pub value_characteristic_mean_return: T,
    /// Expected return of the momentum characteristic tilt portfolio $\mu_{\text{mom}}$.
    pub momentum_characteristic_mean_return: T,
    /// Variance of the value characteristic tilt portfolio $\sigma_{\text{val}}^2$.
    pub value_characteristic_variance: T,
    /// Variance of the momentum characteristic tilt portfolio $\sigma_{\text{mom}}^2$.
    pub momentum_characteristic_variance: T,
    /// Covariance between value and momentum characteristic portfolios $\sigma_{\text{val,mom}}$.
    pub value_momentum_covariance: T,
    /// Covariance of the value characteristic portfolio with the benchmark $\sigma_{b,\text{val}}$.
    pub benchmark_value_covariance: T,
    /// Covariance of the momentum characteristic portfolio with the benchmark $\sigma_{b,\text{mom}}$.
    pub benchmark_momentum_covariance: T,
    /// Investor relative risk aversion coefficient $\gamma$.
    pub relative_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtSantaClaraValkanovPppAnalytics<T: Real> {
    /// Optimal characteristic loading $\theta_{\text{val}}^*$ on cross-sectional value.
    pub optimal_value_characteristic_theta: T,
    /// Optimal characteristic loading $\theta_{\text{mom}}^*$ on cross-sectional momentum.
    pub optimal_momentum_characteristic_theta: T,
    /// Active characteristic tilt expected return $\theta^{*\top} \mu_c$.
    pub active_characteristic_tilt_return: T,
    /// Certainty-equivalent utility gain over the passive benchmark in basis points.
    pub certainty_equivalent_utility_gain_bps: T,
}

/// Mean-variance approximation to the Brandt–Santa-Clara–Valkanov (2009) characteristic
/// portfolio policy $\theta^* = \Sigma_c^{-1} (\frac{1}{\gamma} \mu_c - \sigma_{b,c})$ and certainty-equivalent
/// utility gain over the benchmark.
#[inline]
pub fn evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy<T: Real>(
    spec: &BrandtSantaClaraValkanovPppSpec<T>,
) -> BrandtSantaClaraValkanovPppAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma;
    let [mu_v, mu_m] = [
        spec.value_characteristic_mean_return,
        spec.momentum_characteristic_mean_return,
    ];
    let [v, m] = [
        spec.value_characteristic_variance,
        spec.momentum_characteristic_variance,
    ];
    let cov = spec.value_momentum_covariance;
    let [bv, bm] = [
        spec.benchmark_value_covariance,
        spec.benchmark_momentum_covariance,
    ];
    let unavailable = || {
        let nan = T::from_f64(f64::NAN);
        BrandtSantaClaraValkanovPppAnalytics {
            optimal_value_characteristic_theta: nan,
            optimal_momentum_characteristic_theta: nan,
            active_characteristic_tilt_return: nan,
            certainty_equivalent_utility_gain_bps: nan,
        }
    };
    if ![mu_v, mu_m, v, m, cov, bv, bm, gamma]
        .iter()
        .all(Real::all_lanes_finite)
        || gamma.val() <= 0.
        || v.val() <= 0.
        || m.val() <= 0.
    {
        return unavailable();
    }
    // A correlation formed from rounded square roots can turn exact
    // singularity into a profitable direction. Factor the 2×2 system
    // in the original variance units with one common binary scale.
    let k = ScaledJetCoeff::from_f64(1.) / v.val() / m.val();
    let Ok(det) = TapeScope::rollback_on_err(|| {
        let det = T::sum_products(&[(k, [v, m]), (-k, [cov, cov])]);
        (det.val() > 0. && det.all_lanes_finite())
            .then_some(det)
            .ok_or(())
    }) else {
        return unavailable();
    };
    let rhs = [mu_v / gamma - bv, mu_m / gamma - bm];
    let theta_val = T::sum_products(&[(k, [rhs[0], m]), (-k, [rhs[1], cov])]) / det;
    let theta_mom = T::sum_products(&[(k, [rhs[1], v]), (-k, [rhs[0], cov])]) / det;
    let active_ret = theta_val * mu_v + theta_mom * mu_m;
    let ce_gain_bps = gamma * (theta_val * rhs[0] + theta_mom * rhs[1]) * 5_000.;

    BrandtSantaClaraValkanovPppAnalytics {
        optimal_value_characteristic_theta: theta_val,
        optimal_momentum_characteristic_theta: theta_mom,
        active_characteristic_tilt_return: active_ret,
        certainty_equivalent_utility_gain_bps: ce_gain_bps,
    }
}

/// Input specification for the Brandt, Santa-Clara & Valkanov (2009, *Review of Financial
/// Studies* 22(9), *"Parametric Portfolio Policies: Exploiting Characteristics in the
/// Cross-Section of Equity Returns"*) benchmark-relative CRRA characteristic-tilt engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtSantaClaraValkanovCharacteristicTiltSpec<T: Real> {
    /// Benchmark value-weighted market expected excess return $\mu_{\text{bench}}$ (e.g., $0.068$).
    pub benchmark_expected_return_mu_b: T,
    /// Benchmark market volatility $\sigma_{\text{bench}} > 0$ (e.g., $0.155$).
    pub benchmark_volatility_sigma_b: T,
    /// Cross-sectional Value characteristic return premium $\mu_V$ (e.g., $0.042$).
    pub value_characteristic_premium_mu_v: T,
    /// Cross-sectional Momentum characteristic return premium $\mu_M$ (e.g., $0.058$).
    pub momentum_characteristic_premium_mu_m: T,
    /// Value characteristic portfolio volatility $\sigma_V > 0$ (e.g., $0.115$).
    pub value_characteristic_vol_sigma_v: T,
    /// Momentum characteristic portfolio volatility $\sigma_M > 0$ (e.g., $0.145$).
    pub momentum_characteristic_vol_sigma_m: T,
    /// Value–Momentum cross-characteristic correlation $\rho_{VM} \in (-1, 1)$ (e.g., $-0.35$).
    pub characteristic_correlation_rho_vm: T,
    /// Investor CRRA relative risk aversion $\gamma > 0$ (e.g., $5.0$).
    pub relative_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtSantaClaraValkanovCharacteristicTiltAnalytics<T: Real> {
    /// Optimal Value characteristic tilt coefficient $\theta_V^*$.
    pub optimal_value_tilt_theta_v: T,
    /// Optimal Momentum characteristic tilt coefficient $\theta_M^*$.
    pub optimal_momentum_tilt_theta_m: T,
    /// Active characteristic-overlay Information Ratio $\text{IR}_{\text{PPP}} = \sqrt{\mu_F^\top \Sigma_F^{-1}\mu_F}$.
    pub active_characteristic_information_ratio: T,
    /// Mean–variance approximation to the portfolio certainty-equivalent excess return.
    pub crra_certainty_equivalent_return: T,
}

/// Mean-variance approximation to the Brandt, Santa-Clara & Valkanov (2009) portfolio policy
/// $w_i = \bar{w}_i + \frac{1}{N}(\theta_V \hat{x}_{i,V} + \theta_M \hat{x}_{i,M})$, solving
/// $\theta^* = \frac{1}{\gamma}\Sigma_F^{-1}\mu_F$ with zero benchmark–characteristic covariance.
#[inline]
pub fn evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt<T: Real>(
    spec: &BrandtSantaClaraValkanovCharacteristicTiltSpec<T>,
) -> BrandtSantaClaraValkanovCharacteristicTiltAnalytics<T> {
    let mu_b = spec.benchmark_expected_return_mu_b;
    let sig_b = spec.benchmark_volatility_sigma_b;
    let mu_v = spec.value_characteristic_premium_mu_v;
    let mu_m = spec.momentum_characteristic_premium_mu_m;
    let sig_v = spec.value_characteristic_vol_sigma_v;
    let sig_m = spec.momentum_characteristic_vol_sigma_m;
    let rho = spec.characteristic_correlation_rho_vm;
    let gamma = spec.relative_risk_aversion_gamma;

    if ![sig_v, sig_m, rho, mu_v, mu_m, gamma]
        .iter()
        .all(Real::all_lanes_finite)
        || gamma.val() <= 0.
        || sig_v.val() <= 0.
        || sig_m.val() <= 0.
        || rho.val().abs() >= 1.
    {
        let nan = T::from_f64(f64::NAN);
        return BrandtSantaClaraValkanovCharacteristicTiltAnalytics {
            optimal_value_tilt_theta_v: nan,
            optimal_momentum_tilt_theta_m: nan,
            active_characteristic_information_ratio: nan,
            crra_certainty_equivalent_return: nan,
        };
    }
    let [theta_v, theta_m] =
        solve_two_asset_covariance([sig_v, sig_m], rho, [mu_v / gamma, mu_m / gamma]);
    let x = mu_v / sig_v;
    let y = (-rho).mul_add(x, mu_m / sig_m) / ((T::one() - rho) * (T::one() + rho)).sqrt();
    let ir_ppp = if x.val() == 0. && y.val() == 0. {
        T::zero()
    } else {
        hypot(x, y)
    };
    let ce_total = if sig_b.val() >= 0. && [mu_b, sig_b].iter().all(Real::all_lanes_finite) {
        mu_b + (theta_v * mu_v + theta_m * mu_m - gamma * sig_b * sig_b) * 0.5
    } else {
        T::from_f64(f64::NAN)
    };

    BrandtSantaClaraValkanovCharacteristicTiltAnalytics {
        optimal_value_tilt_theta_v: theta_v,
        optimal_momentum_tilt_theta_m: theta_m,
        active_characteristic_information_ratio: ir_ppp,
        crra_certainty_equivalent_return: ce_total,
    }
}

/// Input specification for the Koijen & Yogo (2019, *Journal of Political
/// Economy* 127(4), "A Demand System Approach to Asset Pricing")
/// Characteristic-Based Logit Institutional Demand System & Price Inelasticity
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenYogoDemandSystemAssetPricingSpec<T: Real> {
    /// Log market-to-book ratio $\ln(ME_i / BE_i)$.
    pub log_market_to_book_me_be: T,
    /// Market beta shared by the two comparison stocks. Its common loading cancels.
    pub beta_loading_beta_m: T,
    /// Profitability difference relative to a peer at book value.
    pub profitability_characteristic_prof: T,
    /// Institutional demand coefficient on log market equity $\beta_0 < 1$.
    pub institutional_price_elasticity_coeff_beta0: T,
    /// Characteristic tilt sensitivity $\beta_x > 0$.
    pub characteristic_tilt_strength_beta_x: T,
    /// Fixed outside allocation shared by both investors, in [0, 1).
    pub outside_asset_portfolio_weight_w0: T,
    /// Active institutional AUM market share $\theta_{\text{inst}} \in (0,1)$.
    pub active_institutional_aum_share_theta: T,
    /// Exogenous inelastic flow shock as fraction of market cap $\Delta f_i$.
    pub inelastic_passive_flow_shock_f: T,
}

/// Analytics returned by [`evaluate_koijen_yogo_characteristic_demand_system_elasticity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenYogoDemandSystemAssetPricingAnalytics<T: Real> {
    /// Characteristic-driven institutional logit portfolio weight $w_i$.
    pub institutional_logit_portfolio_weight: T,
    /// Own-price elasticity of shares demanded, with a minus sign, at fixed AUM.
    pub aggregate_demand_price_elasticity: T,
    /// Local inverse own-price elasticity holding the other stock price fixed.
    pub price_inelasticity_multiplier: T,
    /// First-order log price response to the flow holding all other prices fixed.
    pub equilibrium_log_price_impact: T,
}

/// Conditional two-stock version of [Koijen & Yogo (10)–(16)](https://oar.princeton.edu/bitstream/88435/pr1mb4c/1/jpe.pdf#page=12).
/// After setting aside cash, the active investor compares the stock with
/// a peer at book value, matched on book equity, beta and other controls.
/// The other investor allocates equal dollars to the two stocks. Aggregate
/// elasticities weight each investor by holdings in this stock. The
/// flow response is local and holds the peer price fixed.
pub fn evaluate_koijen_yogo_characteristic_demand_system_elasticity<T: Real>(
    spec: &KoijenYogoDemandSystemAssetPricingSpec<T>,
) -> KoijenYogoDemandSystemAssetPricingAnalytics<T> {
    let (one, nan) = (T::one(), T::from_f64(f64::NAN));
    let pb = spec.log_market_to_book_me_be;
    let prof = spec.profitability_characteristic_prof;
    let beta0 = spec.institutional_price_elasticity_coeff_beta0;
    let tilt = spec.characteristic_tilt_strength_beta_x;
    let outside = spec.outside_asset_portfolio_weight_w0;
    let theta = spec.active_institutional_aum_share_theta;
    let flow = spec.inelastic_passive_flow_shock_f;
    let mut report = KoijenYogoDemandSystemAssetPricingAnalytics {
        institutional_logit_portfolio_weight: nan,
        aggregate_demand_price_elasticity: nan,
        price_inelasticity_multiplier: nan,
        equilibrium_log_price_impact: nan,
    };
    if ![pb, prof, beta0, tilt, outside, spec.beta_loading_beta_m]
        .iter()
        .all(Real::all_lanes_finite)
        || beta0.val() >= 1.
        || !(0. ..1.).contains(&outside.val())
    {
        return report;
    }
    let delta = beta0.mul_add(pb, tilt * prof);
    let (q, other) = if delta.val() >= 0. {
        let odds = (-delta).exp();
        (one / (one + odds), odds / (one + odds))
    } else {
        let odds = delta.exp();
        (odds / (one + odds), one / (one + odds))
    };
    report.institutional_logit_portfolio_weight = (one - outside) * q;
    if !(0. ..=1.).contains(&theta.val()) || !theta.all_lanes_finite() {
        return report;
    }
    let active = theta * q;
    let passive = (one - theta) * 0.5;
    let own = q + (one - beta0) * other;
    let elasticity = if active.val() == 0. && passive.val() == 0. {
        own
    } else {
        let total = active + passive;
        mul_ratio(active, own, total) + passive / total
    };
    report.aggregate_demand_price_elasticity = elasticity;
    report.price_inelasticity_multiplier = one / elasticity;
    if flow.all_lanes_finite() {
        report.equilibrium_log_price_impact = flow / elasticity;
    }
    report
}

/// Input specification for the Moreira & Muir (2017, *Journal of Finance* 72(4),
/// "Volatility-Managed Portfolios") Inverse-Variance Volatility-Managed Factor
/// Timing & Appraisal Ratio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoreiraMuirVolatilityManagedPortfolioSpec<T: Real> {
    /// Monthly mean factor excess return, in decimals.
    pub unconditional_factor_expected_return_mu: T,
    /// Monthly factor variance, in squared decimal return units.
    pub unconditional_factor_variance_bar_var: T,
    /// Lagged realized monthly factor variance $RV_{t-1}^2 > 0$.
    pub lagged_realized_variance_rv_prev: T,
    /// Nonnegative scaling constant, in the same variance units as the lag.
    pub volatility_scaling_constant_c: T,
    /// Slope of next month’s mean excess return on lagged monthly variance.
    pub return_variance_predictability_slope_phi: T,
    /// Proportional turnover transaction cost rate $\kappa_{\text{tc}} \ge 0$.
    pub turnover_transaction_cost_kappa: T,
    /// Variance persistence alone does not determine the variance path or turnover.
    pub variance_persistence_rho: T,
}

/// Analytics returned by [`evaluate_moreira_muir_volatility_managed_portfolio_alpha`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoreiraMuirVolatilityManagedPortfolioAnalytics<T: Real> {
    /// Dynamic inverse-variance portfolio weight $w_t^{\text{MM}} = c_{\text{MM}} / RV_{t-1}^2$.
    pub volatility_managed_weight: T,
    /// Conditional volatility-managed factor expected excess return $\mathbb{E}_{t-1}[f_t^\sigma]$.
    pub managed_portfolio_expected_return: T,
    /// Annualized gross spanning regression intercept, in decimals.
    pub volatility_managed_spanning_alpha: T,
    /// Annualized Sharpe ratio gain from including the managed factor, after turnover costs.
    pub net_appraisal_ratio_gain: T,
}

/// [Moreira & Muir (1)–(3)](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf#page=6).
/// The weight and linear conditional mean use the last observed variance.
/// Nonzero exposure needs [monthly observations](MoreiraMuirVolatilityManagedPortfolioSpec::try_with_monthly_history)
/// to identify the spanning intercept and Sharpe gain.
pub fn evaluate_moreira_muir_volatility_managed_portfolio_alpha<T: Real>(
    spec: &MoreiraMuirVolatilityManagedPortfolioSpec<T>,
) -> MoreiraMuirVolatilityManagedPortfolioAnalytics<T> {
    let rv = spec.lagged_realized_variance_rv_prev;
    let c = spec.volatility_scaling_constant_c;
    let variance = spec.unconditional_factor_variance_bar_var;
    let mu = spec.unconditional_factor_expected_return_mu;
    let slope = spec.return_variance_predictability_slope_phi;
    let nan = T::from_f64(f64::NAN);
    let valid = rv.val() > 0. && c.val() >= 0. && rv.all_lanes_finite() && c.all_lanes_finite();
    let w = if valid { c / rv } else { nan };
    let managed =
        if valid && variance.val() > 0. && [variance, mu, slope].iter().all(Real::all_lanes_finite)
        {
            mul_ratio(slope.mul_add(rv - variance, mu), c, rv)
        } else {
            nan
        };
    let performance = if valid && c.val() == 0. {
        T::zero()
    } else {
        nan
    };
    MoreiraMuirVolatilityManagedPortfolioAnalytics {
        volatility_managed_weight: w,
        managed_portfolio_expected_return: managed,
        volatility_managed_spanning_alpha: performance,
        net_appraisal_ratio_gain: performance,
    }
}

impl<T: Real> MoreiraMuirVolatilityManagedPortfolioSpec<T> {
    /// Each row pairs the prior month's realized variance with the following
    /// month's factor excess return. Supply the position before the first
    /// rebalance. The gross regression uses an intercept. Table IV charges
    /// the trading rate times mean absolute weight changes. Allow either
    /// direction of the managed overlay and charge costs on both signs.
    pub fn try_with_monthly_history(
        &self,
        months: &[[T; 2]],
        prior_weight: T,
    ) -> Result<MoreiraMuirVolatilityManagedPortfolioAnalytics<T>, SpanningTestError> {
        use SpanningTestError::{
            InvalidMoments, InvalidSampleSize, NonFiniteInput, NonFiniteResult,
        };
        if months.len() < 3 {
            return Err(InvalidSampleSize);
        }
        let c = self.volatility_scaling_constant_c;
        let cost = self.turnover_transaction_cost_kappa;
        if ![
            prior_weight,
            c,
            cost,
            self.unconditional_factor_expected_return_mu,
            self.unconditional_factor_variance_bar_var,
            self.lagged_realized_variance_rv_prev,
            self.return_variance_predictability_slope_phi,
        ]
        .iter()
        .chain(months.iter().flatten())
        .all(Real::all_lanes_finite)
        {
            return Err(NonFiniteInput);
        }
        if c.val() < 0.
            || cost.val() < 0.
            || self.unconditional_factor_variance_bar_var.val() <= 0.
            || self.lagged_realized_variance_rv_prev.val() <= 0.
            || months.iter().any(|r| r[0].val() <= 0.)
        {
            return Err(InvalidMoments);
        }
        TapeScope::rollback_on_err(|| {
            let n = months.len() as f64;
            let unit = months.iter().fold(0.0_f64, |m, r| m.max(r[1].val().abs()));
            if unit == 0. {
                return Err(InvalidMoments);
            }
            let mut last = prior_weight;
            let mut turnover = T::zero();
            // Regress the increment over a fixed holding. This leaves α
            // and residuals unchanged and makes constant exposure exact.
            let initial = c / months[0][0];
            let mut x = Vec::with_capacity(months.len());
            let mut y = Vec::with_capacity(months.len());
            for &[rv, r] in months {
                let w = c / rv;
                if !w.all_lanes_finite() {
                    return Err(NonFiniteResult);
                }
                x.push(r / unit);
                y.push((w - initial) * (r / unit));
                turnover += (w - last).abs() / n;
                last = w;
            }
            let center = |samples: &mut [T]| {
                let base = samples[0];
                let mean = samples.iter().fold(T::zero(), |z, &r| z + (r - base) / n);
                for r in samples {
                    *r = (*r - base) - mean;
                }
                base + mean
            };
            let (mx, my) = (center(&mut x), center(&mut y));
            let xx = dot(&x, &x);
            if xx.val() <= 0. {
                return Err(InvalidMoments);
            }
            let beta = dot(&x, &y) / xx;
            let alpha = (-beta).mul_add(mx, my);
            for (r, x) in y.iter_mut().zip(x) {
                *r = (-beta).mul_add(x, *r);
            }
            let residual = column_norm(&y) / (n - 2.).sqrt();
            let net = alpha.abs() - mul_ratio(cost, turnover, T::from_f64(unit));
            let gain = if net.val() <= 0. {
                T::zero()
            } else {
                if residual.val() == 0. {
                    return Err(InvalidMoments);
                }
                let appraisal = net / residual;
                let sr = mx.abs() / (xx / (n - 1.)).sqrt();
                // SR(new)² = SR(old)² + net appraisal ratio².
                mul_ratio(appraisal, appraisal, hypot(sr, appraisal) + sr) * 12_f64.sqrt()
            };
            let mut out = evaluate_moreira_muir_volatility_managed_portfolio_alpha(self);
            out.volatility_managed_spanning_alpha = alpha * unit * 12.;
            out.net_appraisal_ratio_gain = gain;
            if ![
                out.volatility_managed_weight,
                out.managed_portfolio_expected_return,
                out.volatility_managed_spanning_alpha,
                gain,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            {
                return Err(NonFiniteResult);
            }
            Ok(out)
        })
    }
}

/// Inputs for the Stambaugh & Yuan (2017) conditional mispricing spreads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughYuanMispricingFactorConfig<T: Real> {
    /// Management cluster anomaly score $S_{\text{MGMT}}$ (net stock issues, accruals, asset growth).
    pub management_cluster_score: T,
    /// Performance cluster anomaly score $S_{\text{PERF}}$ (distress, O-score, momentum, profitability).
    pub performance_cluster_score: T,
    /// Previous month’s Baker–Wurgler sentiment, centered on its estimation-sample mean.
    pub investor_sentiment_index: T,
    /// Arbitrageur short-selling / idiosyncratic volatility limit $c_{\text{short}}$.
    pub short_leg_arbitrage_friction: T,
    /// Investor risk aversion $\gamma$.
    pub risk_aversion: T,
}

/// Report for the Stambaugh & Yuan (2017) 4-factor mispricing cluster allocation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughYuanMispricingFactorReport<T: Real> {
    /// Expected annualized MGMT factor premium (in bps).
    pub mgmt_factor_premium_bps: T,
    /// Expected annualized PERF factor premium (in bps).
    pub perf_factor_premium_bps: T,
    /// Unavailable without risk-adjusted returns for both legs.
    pub short_leg_overpricing_alpha_share: T,
    /// Unavailable without a specified investable mix and its risk and trading costs.
    pub optimal_mispricing_portfolio_weight: T,
    /// Unidentified portfolio alphas. The fitted factor spreads are excess returns.
    pub sentiment_regime_alpha_bps: [T; 4],
}

/// [Stambaugh & Yuan, Tables 1 and 3](https://www.ivey.uwo.ca/media/3777566/stambaugh.pdf#page=33).
/// Predict monthly low-minus-high factor spreads from lagged sentiment.
/// January 1967–December 2013 means and slopes are in monthly percent.
/// An individual stock’s anomaly ranks cannot determine factor weights,
/// risk-adjusted portfolio alpha or its short-leg attribution.
pub fn evaluate_stambaugh_yuan_cluster_mispricing_allocation<T: Real>(
    cfg: &StambaughYuanMispricingFactorConfig<T>,
) -> StambaughYuanMispricingFactorReport<T> {
    let nan = T::from_f64(f64::NAN);
    let sentiment = cfg.investor_sentiment_index;
    let annual = |mean, slope| {
        if sentiment.all_lanes_finite() {
            sentiment.mul_add(T::from_f64(slope), T::from_f64(mean)) * 1200.
        } else {
            nan
        }
    };
    StambaughYuanMispricingFactorReport {
        mgmt_factor_premium_bps: annual(0.62, 0.44),
        perf_factor_premium_bps: annual(0.70, 0.36),
        short_leg_overpricing_alpha_share: nan,
        optimal_mispricing_portfolio_weight: nan,
        sentiment_regime_alpha_bps: [nan; 4],
    }
}
