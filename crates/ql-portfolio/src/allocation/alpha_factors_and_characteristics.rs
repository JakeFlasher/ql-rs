//! Active alpha law, factor-neutral/cointegrated baskets, and characteristic-based policies.

use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct GrinoldKahnClarkeFundamentalLawSpec<T: Real = f64> {
    pub standardized_scores_z: Vec<T>,
    pub residual_volatilities: Vec<T>,
    pub benchmark_weights: Vec<T>,
    pub information_coefficient_ic: T,
    pub rebalances_per_year: usize,
    pub signal_autocorrelation_rho: T,
    pub target_tracking_error: T,
    pub max_active_weight_bound: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GrinoldKahnClarkeFundamentalLawReport<T: Real = f64> {
    pub nominal_breadth_br: T,
    pub autocorrelation_adjusted_breadth_br_eff: T,
    pub refined_alphas: Vec<T>,
    pub unconstrained_active_weights: Vec<T>,
    pub constrained_active_weights: Vec<T>,
    pub transfer_coefficient_tc: T,
    pub unconstrained_information_ratio: T,
    pub constrained_information_ratio: T,
    pub expected_active_return: T,
    pub optimal_active_risk_aversion_lambda: T,
}

#[inline]
pub fn evaluate_grinold_kahn_clarke_fundamental_law<T: Real>(
    s: &GrinoldKahnClarkeFundamentalLawSpec<T>,
) -> GrinoldKahnClarkeFundamentalLawReport<T> {
    let n = s
        .standardized_scores_z
        .len()
        .min(s.residual_volatilities.len())
        .min(s.benchmark_weights.len());
    let rebs = T::from_f64(s.rebalances_per_year.max(1) as f64);
    let br = T::from_f64(n as f64) * rebs;
    let rho = s.signal_autocorrelation_rho;
    let bre = br * (T::one() - rho) / (T::one() + rho).max_val(T::from_f64(1e-8));
    let mut alpha = Vec::with_capacity(n);
    let mut wu = Vec::with_capacity(n);
    let mut var_raw = T::zero();
    let sig_safe: Vec<T> = (0..n)
        .map(|i| s.residual_volatilities[i].abs().max_val(T::from_f64(1e-8)))
        .collect();
    for i in 0..n {
        let sig = sig_safe[i];
        let a = s.information_coefficient_ic * sig * s.standardized_scores_z[i];
        alpha.push(a);
        let w = a / (sig * sig);
        wu.push(w);
        var_raw += w * w * sig * sig;
    }
    let te_target = s.target_tracking_error.max_val(T::from_f64(1e-8));
    let norm_u = var_raw.sqrt().max_val(T::from_f64(1e-8));
    let scale = te_target / norm_u;
    for x in &mut wu {
        *x *= scale;
    }
    let bound = s.max_active_weight_bound.abs().max_val(T::from_f64(1e-8));
    let smooth_pos = |v: T| T::from_f64(0.5) * (v + (v * v + T::from_f64(1e-24)).sqrt());
    let mut wc = Vec::with_capacity(n);
    let mut vc = T::zero();
    for i in 0..n {
        let lo = -s.benchmark_weights[i].abs().min_val(bound);
        let hi = bound;
        let clamped = lo + smooth_pos(wu[i] - lo) - smooth_pos(wu[i] - hi);
        let sig = sig_safe[i];
        wc.push(clamped);
        vc += clamped * clamped * sig * sig;
    }
    let scale_c = te_target / vc.sqrt().max_val(T::from_f64(1e-8));
    let mut num_tc = T::zero();
    let mut den_a = T::zero();
    let mut den_w = T::zero();
    let mut rc = T::zero();
    for i in 0..n {
        wc[i] *= scale_c;
        let sig = sig_safe[i];
        let ai_std = alpha[i] / sig;
        let wi_std = wc[i] * sig;
        num_tc += ai_std * wi_std;
        den_a += ai_std * ai_std;
        den_w += wi_std * wi_std;
        rc += alpha[i] * wc[i];
    }
    let tc = (num_tc / (den_a.sqrt() * den_w.sqrt()).max_val(T::from_f64(1e-12)))
        .max_val(T::zero())
        .min_val(T::one());
    let iru = s.information_coefficient_ic * bre.sqrt();
    let irc = tc * iru;
    let lam = norm_u / (T::from_f64(2.0) * te_target);
    GrinoldKahnClarkeFundamentalLawReport {
        nominal_breadth_br: br,
        autocorrelation_adjusted_breadth_br_eff: bre,
        refined_alphas: alpha,
        unconstrained_active_weights: wu,
        constrained_active_weights: wc,
        transfer_coefficient_tc: tc,
        unconstrained_information_ratio: iru,
        constrained_information_ratio: irc,
        expected_active_return: rc * rebs.sqrt(),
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
    pub turnover_adjusted_information_ratio: T,
    pub christopherson_policy_return: T,
    pub christopherson_factor_timing_return: T,
    pub total_factor_contribution: T,
}

#[inline]
pub fn evaluate_grinold_qian_christopherson_ic_decay_and_timing<T: Real>(
    s: &GrinoldQianChristophersonAlphaDecaySpec<T>,
) -> GrinoldQianChristophersonAlphaDecayReport<T> {
    let ln_two = T::from_f64(2.0).ln();
    let fd = s.fast_signal_ic0
        * (-ln_two * s.rebalance_horizon_months
            / s.fast_signal_half_life_months.max_val(T::from_f64(1e-8)))
        .exp();
    let sd = s.slow_signal_ic0
        * (-ln_two * s.rebalance_horizon_months
            / s.slow_signal_half_life_months.max_val(T::from_f64(1e-8)))
        .exp();
    let kf = ln_two / s.fast_signal_half_life_months.max_val(T::from_f64(1e-8));
    let ks = ln_two / s.slow_signal_half_life_months.max_val(T::from_f64(1e-8));
    let rho = s.signal_correlation;
    let af = T::one() + s.transaction_cost_penalty * ks;
    let as_ = T::one() + s.transaction_cost_penalty * kf;
    let den = (af * as_ - rho * rho).max_val(T::from_f64(1e-8));
    let twf = (fd * af - rho * sd) / den;
    let tws = (sd * as_ - rho * fd) / den;
    let twsum = (twf + tws).max_val(T::from_f64(1e-8));
    let wf = twf / twsum;
    let ws = T::one() - wf;
    let norm = (wf * wf + ws * ws + T::from_f64(2.0) * rho * wf * ws)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let blend = (wf * fd + ws * sd) / norm;
    let ir = blend / (T::one() + s.transaction_cost_penalty.abs());
    let mut policy = T::zero();
    let mut timing = T::zero();
    for i in 0..s
        .factor_active_exposures
        .len()
        .min(s.factor_benchmark_returns.len())
        .min(s.normal_factor_exposures.len())
    {
        policy += s.normal_factor_exposures[i] * s.factor_benchmark_returns[i];
        timing += (s.factor_active_exposures[i] - s.normal_factor_exposures[i])
            * s.factor_benchmark_returns[i];
    }
    let total = policy + timing;
    GrinoldQianChristophersonAlphaDecayReport {
        fast_decayed_ic: fd,
        slow_decayed_ic: sd,
        optimal_fast_signal_weight: wf,
        optimal_slow_signal_weight: ws,
        composite_blended_ic: blend,
        turnover_adjusted_information_ratio: ir,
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

fn paleo_solve<T: Real>(mut a: Vec<Vec<T>>, mut b: Vec<T>) -> Vec<T> {
    let n = b.len();
    if n == 0 {
        return Vec::new();
    }
    for i in 0..n {
        let p = (i..n)
            .max_by(|&x, &y| a[x][i].val().abs().total_cmp(&a[y][i].val().abs()))
            .unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = if a[i][i].val() >= 0.0 {
            a[i][i].max_val(T::from_f64(1e-12))
        } else {
            a[i][i].min_val(T::from_f64(-1e-12))
        };
        let rhs = b[i];
        for j in i + 1..n {
            let z = a[j][i] / d;
            for k in i..n {
                let pivot_value = a[i][k];
                a[j][k] -= z * pivot_value;
            }
            b[j] -= z * rhs;
        }
    }
    let mut x = vec![T::zero(); n];
    for i in (0..n).rev() {
        let mut z = b[i];
        for j in i + 1..n {
            z -= a[i][j] * x[j];
        }
        let d = if a[i][i].val() >= 0.0 {
            a[i][i].max_val(T::from_f64(1e-12))
        } else {
            a[i][i].min_val(T::from_f64(-1e-12))
        };
        x[i] = z / d;
    }
    x
}

pub fn solve_paleologo_factor_neutral_portfolio<T: Real>(
    s: &PaleologoFactorNeutralAlphaSpec<T>,
) -> PaleologoFactorNeutralAlphaReport<T> {
    let n = s.raw_alphas.len();
    let k = s.factor_covariance_omega.len();
    let xi = s.idio_shrinkage_xi.max_val(T::zero()).min_val(T::one());
    let mean = s
        .sample_idio_variances
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b)
        / n.max(1) as f64;
    let d: Vec<T> = s
        .sample_idio_variances
        .iter()
        .map(|x| *x * (T::one() - xi) + xi * mean)
        .collect();
    let mut g = vec![vec![T::zero(); k]; k];
    let mut ba = vec![T::zero(); k];
    for i in 0..n {
        let di = T::one() / d[i].max_val(T::from_f64(1e-12));
        for (p, row) in g.iter_mut().enumerate().take(k) {
            let bp = s
                .factor_loadings_b
                .get(i)
                .and_then(|r| r.get(p))
                .copied()
                .unwrap_or(T::zero());
            ba[p] += bp * di * s.raw_alphas[i];
            for (q, value) in row.iter_mut().enumerate().take(k) {
                let bq = s
                    .factor_loadings_b
                    .get(i)
                    .and_then(|r| r.get(q))
                    .copied()
                    .unwrap_or(T::zero());
                *value += bp * di * bq;
            }
        }
    }
    let gamma_i = s.idio_risk_aversion.max_val(T::from_f64(1e-8));
    let gamma_ratio = s.factor_risk_aversion / gamma_i;
    let mut omega_tilde = vec![vec![T::zero(); k]; k];
    for (p, row) in omega_tilde.iter_mut().enumerate().take(k) {
        for (q, value) in row.iter_mut().enumerate().take(k) {
            *value = gamma_ratio
                * s.factor_covariance_omega
                    .get(p)
                    .and_then(|r| r.get(q))
                    .copied()
                    .unwrap_or(T::zero());
        }
        let c = s
            .factor_crowding_scores
            .get(p)
            .copied()
            .unwrap_or(T::zero());
        row[p] += s.crowding_penalty_lambda / gamma_i * c * c;
    }
    let mut mtx = vec![vec![T::zero(); k]; k];
    let mut rhs = vec![T::zero(); k];
    for p in 0..k {
        rhs[p] = (0..k)
            .map(|q| omega_tilde[p][q] * ba[q])
            .fold(T::zero(), |a, b| a + b);
        for q in 0..k {
            mtx[p][q] = if p == q { T::one() } else { T::zero() };
            for r in 0..k {
                mtx[p][q] += omega_tilde[p][r] * g[r][q];
            }
        }
    }
    // Build the crowding system before moving `g` and `ba` into the first
    // solve, eliminating the previous full clones of both inputs.
    let beta_alpha = if k == 0 {
        Vec::new()
    } else {
        paleo_solve(g, ba)
    };
    let orthogonal_alphas: Vec<T> = (0..n)
        .map(|i| {
            s.raw_alphas[i]
                - (0..k)
                    .map(|p| {
                        s.factor_loadings_b
                            .get(i)
                            .and_then(|r| r.get(p))
                            .copied()
                            .unwrap_or(T::zero())
                            * beta_alpha[p]
                    })
                    .fold(T::zero(), |a, b| a + b)
        })
        .collect();
    let pure_factor_neutral_weights: Vec<T> = orthogonal_alphas
        .iter()
        .enumerate()
        .map(|(i, x)| *x / d[i].max_val(T::from_f64(1e-12)) / gamma_i)
        .collect();
    let beta_tilde = if k == 0 {
        Vec::new()
    } else {
        paleo_solve(mtx, rhs)
    };
    let crowding_penalized_weights: Vec<T> = (0..n)
        .map(|i| {
            let factor = (0..k)
                .map(|p| {
                    s.factor_loadings_b
                        .get(i)
                        .and_then(|r| r.get(p))
                        .copied()
                        .unwrap_or(T::zero())
                        * beta_tilde.get(p).copied().unwrap_or(T::zero())
                })
                .fold(T::zero(), |a, b| a + b);
            (s.raw_alphas[i] - factor) / gamma_i / d[i].max_val(T::from_f64(1e-12))
        })
        .collect();
    let expected_active_return = s
        .raw_alphas
        .iter()
        .zip(&crowding_penalized_weights)
        .map(|(a, w)| *a * *w)
        .fold(T::zero(), |a, b| a + b);
    let idiosyncratic_information_ratio = orthogonal_alphas
        .iter()
        .enumerate()
        .map(|(i, x)| *x * *x / d[i].max_val(T::from_f64(1e-12)))
        .fold(T::zero(), |a, b| a + b)
        .sqrt();
    let mut residual_factor_exposures = vec![T::zero(); k];
    for (p, exposure) in residual_factor_exposures.iter_mut().enumerate().take(k) {
        for (i, weight) in crowding_penalized_weights.iter().enumerate().take(n) {
            *exposure += s
                .factor_loadings_b
                .get(i)
                .and_then(|r| r.get(p))
                .copied()
                .unwrap_or(T::zero())
                * *weight;
        }
    }
    let num = crowding_penalized_weights
        .iter()
        .enumerate()
        .map(|(i, w)| *w * d[i] * *w)
        .fold(T::zero(), |a, b| a + b);
    let mut factor_var = T::zero();
    for p in 0..k {
        for q in 0..k {
            factor_var += residual_factor_exposures[p]
                * s.factor_covariance_omega
                    .get(p)
                    .and_then(|row| row.get(q))
                    .copied()
                    .unwrap_or(T::zero())
                * residual_factor_exposures[q];
        }
    }
    let den = num + factor_var;
    PaleologoFactorNeutralAlphaReport {
        orthogonal_alphas,
        shrunk_idio_variances: d,
        pure_factor_neutral_weights,
        crowding_penalized_weights,
        residual_factor_exposures,
        idiosyncratic_information_ratio,
        proportion_idiosyncratic_variance_pvi: num / den.max_val(T::from_f64(1e-12)),
        expected_active_return,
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

pub fn solve_johansen_tsay_vecm_cointegration_basket<T: Real>(
    s: &JohansenTsayVecmCointegrationSpec<T>,
) -> JohansenTsayVecmCointegrationReport<T> {
    let n = s.price_series.len().max(2);
    let teff = s.price_series.len().saturating_sub(1).max(1);
    let m_t = T::from_f64(teff as f64);
    let inv_m = T::one() / m_t;
    let eps = T::from_f64(1e-12);
    let mut mean_d = [T::zero(); 2];
    let mut mean_l = [T::zero(); 2];
    for t in 1..s.price_series.len() {
        mean_d[0] += s.price_series[t][0] - s.price_series[t - 1][0];
        mean_d[1] += s.price_series[t][1] - s.price_series[t - 1][1];
        mean_l[0] += s.price_series[t - 1][0];
        mean_l[1] += s.price_series[t - 1][1];
    }
    mean_d[0] *= inv_m;
    mean_d[1] *= inv_m;
    mean_l[0] *= inv_m;
    mean_l[1] *= inv_m;
    let mut s00 = [[T::zero(); 2]; 2];
    let mut s01 = [[T::zero(); 2]; 2];
    let mut s11 = [[T::zero(); 2]; 2];
    for t in 1..s.price_series.len() {
        let r0 = [
            s.price_series[t][0] - s.price_series[t - 1][0] - mean_d[0],
            s.price_series[t][1] - s.price_series[t - 1][1] - mean_d[1],
        ];
        let r1 = [
            s.price_series[t - 1][0] - mean_l[0],
            s.price_series[t - 1][1] - mean_l[1],
        ];
        for i in 0..2 {
            for j in 0..2 {
                s00[i][j] += r0[i] * r0[j] * inv_m;
                s01[i][j] += r0[i] * r1[j] * inv_m;
                s11[i][j] += r1[i] * r1[j] * inv_m;
            }
        }
    }
    s00[0][0] += eps;
    s00[1][1] += eps;
    s11[0][0] += eps;
    s11[1][1] += eps;
    let inv2 = |a: [[T; 2]; 2]| -> [[T; 2]; 2] {
        let mut d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if d.val().abs() < 1e-14 {
            d = T::from_f64(if d.val().is_sign_negative() {
                -1e-14
            } else {
                1e-14
            });
        }
        let di = T::one() / d;
        [[a[1][1] * di, -a[0][1] * di], [-a[1][0] * di, a[0][0] * di]]
    };
    let l00 = s11[0][0].sqrt();
    let l10 = s11[1][0] / l00.max_val(eps);
    let l11 = (s11[1][1] - l10 * l10).max_val(eps).sqrt();
    let linv = [
        [T::one() / l00.max_val(eps), T::zero()],
        [
            -l10 / (l00.max_val(eps) * l11.max_val(eps)),
            T::one() / l11.max_val(eps),
        ],
    ];
    let linvt = [[linv[0][0], linv[1][0]], [linv[0][1], linv[1][1]]];
    let mt = |a: [[T; 2]; 2], b: [[T; 2]; 2]| -> [[T; 2]; 2] {
        [
            [
                a[0][0] * b[0][0] + a[0][1] * b[1][0],
                a[0][0] * b[0][1] + a[0][1] * b[1][1],
            ],
            [
                a[1][0] * b[0][0] + a[1][1] * b[1][0],
                a[1][0] * b[0][1] + a[1][1] * b[1][1],
            ],
        ]
    };
    let s11_inv = inv2(s00);
    let s10 = [[s01[0][0], s01[1][0]], [s01[0][1], s01[1][1]]];
    let s11_inv_s10 = mt(s11_inv, s10);
    let mtx = mt(mt(linv, s11_inv_s10), mt(s01, linvt));
    let tr = mtx[0][0] + mtx[1][1];
    let diff_tr = tr - T::from_f64(2.0) * mtx[0][0];
    let disc = (diff_tr * diff_tr + T::from_f64(4.0) * mtx[0][1] * mtx[1][0])
        .max_val(T::from_f64(1e-24))
        .sqrt();
    let mut l1 = ((tr + disc) / T::from_f64(2.0))
        .max_val(T::zero())
        .min_val(T::one() - eps);
    let mut l2 = ((tr - disc) / T::from_f64(2.0))
        .max_val(T::zero())
        .min_val(T::one() - eps);
    if l2.val() > l1.val() {
        std::mem::swap(&mut l1, &mut l2);
    }
    let lam = l1;
    let mut v = [mtx[0][1], lam - mtx[0][0]];
    if v[0].abs().val() + v[1].abs().val() < 1e-14 {
        v = [lam - mtx[1][1], mtx[1][0]];
    }
    let vn = (v[0] * v[0] + v[1] * v[1]).sqrt().max_val(eps);
    v[0] /= vn;
    v[1] /= vn;
    let tilde = [
        linvt[0][0] * v[0] + linvt[0][1] * v[1],
        linvt[1][0] * v[0] + linvt[1][1] * v[1],
    ];
    let t0 = if tilde[0].abs().val() < 1e-14 {
        T::from_f64(if tilde[0].val().is_sign_negative() {
            -1e-14
        } else {
            1e-14
        })
    } else {
        tilde[0]
    };
    let beta = [T::one(), tilde[1] / t0];
    let s11b = [
        s11[0][0] * beta[0] + s11[0][1] * beta[1],
        s11[1][0] * beta[0] + s11[1][1] * beta[1],
    ];
    let den = (beta[0] * s11b[0] + beta[1] * s11b[1]).max_val(eps);
    let s01b = [
        s01[0][0] * beta[0] + s01[0][1] * beta[1],
        s01[1][0] * beta[0] + s01[1][1] * beta[1],
    ];
    let alpha = [s01b[0] / den, s01b[1] / den];
    let tr0 = -m_t * ((T::one() - l1).ln() + (T::one() - l2).ln());
    let tr1 = -m_t * (T::one() - l2).ln();
    let max0 = -m_t * (T::one() - l1).ln();
    let mut zbar = T::zero();
    for y in &s.price_series {
        zbar += y[0] + beta[1] * y[1];
    }
    zbar /= T::from_f64(n as f64);
    let mut den_ar = T::zero();
    let mut num_ar = T::zero();
    let mut vz = T::zero();
    for t in 1..s.price_series.len() {
        let z0 = s.price_series[t - 1][0] + beta[1] * s.price_series[t - 1][1] - zbar;
        let z1 = s.price_series[t][0] + beta[1] * s.price_series[t][1] - zbar;
        num_ar += z1 * z0;
        den_ar += z0 * z0;
        vz += z1 * z1;
    }
    let phi = (num_ar / den_ar.max_val(eps))
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.9999));
    let kappa = -phi.ln();
    let half = T::from_f64(std::f64::consts::LN_2) / kappa.max_val(eps);
    let sigma_z = (vz * inv_m).sqrt();
    let last = s.price_series.last().copied().unwrap_or([T::zero(); 2]);
    let zscore = (last[0] + beta[1] * last[1] - zbar) / sigma_z.max_val(T::from_f64(1e-12));
    JohansenTsayVecmCointegrationReport {
        canonical_eigenvalues: [l1, l2],
        johansen_trace_stat_r0: tr0,
        johansen_trace_stat_r1: tr1,
        johansen_max_eigen_stat_r0: max0,
        cointegrating_vector_beta: beta,
        adjustment_speed_alpha: alpha,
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

#[inline]
pub fn evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias<T: Real>(
    s: &LopezDePradoCausalFactorSpec<T>,
) -> LopezDePradoCausalFactorReport<T> {
    let vz = s.confounder_var;
    let cxz = s.confounder_to_factor_axz * vz;
    let vx =
        s.confounder_to_factor_axz * s.confounder_to_factor_axz * vz + s.factor_idiosyncratic_var;
    let cyz = s.true_causal_beta_xy * cxz + s.confounder_to_return_byz * vz;
    let cxy = s.true_causal_beta_xy * vx + s.confounder_to_return_byz * cxz;
    let vy = s.true_causal_beta_xy * s.true_causal_beta_xy * vx
        + s.confounder_to_return_byz * s.confounder_to_return_byz * vz
        + T::from_f64(2.0) * s.true_causal_beta_xy * s.confounder_to_return_byz * cxz
        + s.return_idiosyncratic_var;
    let inv_vz = T::one() / vz.max_val(T::from_f64(1e-14));
    let naive = cxy / vx.max_val(T::from_f64(1e-14));
    let cxy_z = cxy - cxz * cyz * inv_vz;
    let vx_z = vx - cxz * cxz * inv_vz;
    let vy_z = vy - cyz * cyz * inv_vz;
    let back = cxy_z / vx_z.max_val(T::from_f64(1e-14));
    let xcz = s.factor_to_collider_ccx * vx_z + s.return_to_collider_ccy * cxy_z;
    let ycz = s.factor_to_collider_ccx * cxy_z + s.return_to_collider_ccy * vy_z;
    let vcz = s.factor_to_collider_ccx * s.factor_to_collider_ccx * vx_z
        + s.return_to_collider_ccy * s.return_to_collider_ccy * vy_z
        + T::from_f64(2.0) * s.factor_to_collider_ccx * s.return_to_collider_ccy * cxy_z
        + s.collider_idiosyncratic_var;
    let cxy_zc = cxy_z - xcz * ycz / vcz.max_val(T::from_f64(1e-14));
    let vx_zc = vx_z - xcz * xcz / vcz.max_val(T::from_f64(1e-14));
    let collider = cxy_zc / vx_zc.max_val(T::from_f64(1e-14));
    LopezDePradoCausalFactorReport {
        unadjusted_observational_beta: naive,
        backdoor_adjusted_beta: back,
        kitchen_sink_collider_conditioned_beta: collider,
        omitted_confounder_bias: naive - s.true_causal_beta_xy,
        collider_stratification_bias: collider - s.true_causal_beta_xy,
        backdoor_recovery_abs_error: (back - s.true_causal_beta_xy).abs(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MadhavanAbnerHillEtfApArbitrageSpec<T: Real = f64> {
    pub etf_market_price: T,
    pub reported_inav: T,
    pub futures_beta_return: T,
    pub stale_underlying_weight: T,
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
    pub optimal_ap_creation_intensity: T,
    pub annual_in_kind_heartbeat_tax_alpha_bps: T,
    pub etf_vs_mutual_fund_after_tax_advantage_bps: T,
}

#[inline]
pub fn evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha<T: Real>(
    s: &MadhavanAbnerHillEtfApArbitrageSpec<T>,
) -> MadhavanAbnerHillEtfApArbitrageReport<T> {
    let sync = s.reported_inav * (T::one() - s.stale_underlying_weight)
        + s.reported_inav * (T::one() + s.futures_beta_return) * s.stale_underlying_weight;
    let illusion =
        (s.etf_market_price / s.reported_inav.max_val(T::from_f64(1e-10)) - T::one()) * 10000.0;
    let basis = (s.etf_market_price / sync.max_val(T::from_f64(1e-10)) - T::one()) * 10000.0;
    let band = s.ap_creation_fee_bps
        + s.basket_bid_ask_spread_bps / 2.0
        + s.creation_unit_volatility_bps * s.ap_risk_aversion;
    let profit = (basis.abs() - band).max_val(T::zero());
    let intensity = (profit / band.max_val(T::from_f64(1e-8))).tanh();
    let tax = s.embedded_unrealized_gain_fraction
        * s.annual_redemption_turnover
        * s.capital_gains_tax_rate
        * 10000.0;
    MadhavanAbnerHillEtfApArbitrageReport {
        synchronous_economic_nav: sync,
        illusionary_inav_premium_bps: illusion,
        true_arbitrage_basis_bps: basis,
        ap_no_arbitrage_half_band_bps: band,
        net_ap_creation_redemption_profit_bps: profit,
        optimal_ap_creation_intensity: intensity,
        annual_in_kind_heartbeat_tax_alpha_bps: tax.max_val(T::zero()),
        etf_vs_mutual_fund_after_tax_advantage_bps: tax
            - s.annual_redemption_turnover * s.ap_creation_fee_bps,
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

/// Evaluates the Brandt–Santa-Clara–Valkanov (2009, Eq. 11) closed-form optimal characteristic
/// portfolio policy $\theta^* = \Sigma_c^{-1} (\frac{1}{\gamma} \mu_c - \sigma_{b,c})$ and certainty-equivalent
/// utility gain over the benchmark.
#[inline]
pub fn evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy<T: Real>(
    spec: &BrandtSantaClaraValkanovPppSpec<T>,
) -> BrandtSantaClaraValkanovPppAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1e-4));
    let v_val = spec
        .value_characteristic_variance
        .max_val(T::from_f64(1e-6));
    let v_mom = spec
        .momentum_characteristic_variance
        .max_val(T::from_f64(1e-6));
    let cov_vm = spec.value_momentum_covariance;

    let det = (v_val * v_mom - cov_vm * cov_vm).max_val(T::from_f64(1e-10));
    let rhs_val = spec.value_characteristic_mean_return / gamma - spec.benchmark_value_covariance;
    let rhs_mom =
        spec.momentum_characteristic_mean_return / gamma - spec.benchmark_momentum_covariance;

    // Exact 2x2 inverse of Sigma_c applied to (mu_c / gamma - sigma_{b,c})
    let theta_val = (v_mom * rhs_val - cov_vm * rhs_mom) / det;
    let theta_mom = (-cov_vm * rhs_val + v_val * rhs_mom) / det;

    let active_ret = theta_val * spec.value_characteristic_mean_return
        + theta_mom * spec.momentum_characteristic_mean_return;

    // Certainty-equivalent utility gain: Delta CE = (gamma / 2) * rhs^T Sigma_c^{-1} rhs = 0.5 * gamma * (theta_val * rhs_val + theta_mom * rhs_mom)
    let ce_gain = T::from_f64(0.5) * gamma * (theta_val * rhs_val + theta_mom * rhs_mom);
    let ce_gain_bps = ce_gain * T::from_f64(10_000.0);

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
    /// Total portfolio CRRA certainty-equivalent excess return $CE_{\text{PPP}}$.
    pub crra_certainty_equivalent_return: T,
}

/// Evaluates the Brandt, Santa-Clara & Valkanov (2009, Eqs. 3–9) parametric portfolio policy
/// $w_i = \bar{w}_i + \frac{1}{N}(\theta_V \hat{x}_{i,V} + \theta_M \hat{x}_{i,M})$, solving
/// $\theta^* = \frac{1}{\gamma}\Sigma_F^{-1}\mu_F$ under CRRA expected utility maximization.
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

    let var_v = sig_v * sig_v;
    let var_m = sig_m * sig_m;
    let cov_vm = rho * sig_v * sig_m;
    let det = var_v * var_m - cov_vm * cov_vm;

    let theta_v = (var_m * mu_v - cov_vm * mu_m) / (gamma * det);
    let theta_m = (var_v * mu_m - cov_vm * mu_v) / (gamma * det);

    let active_alpha = theta_v * mu_v + theta_m * mu_m;
    let ir_sq = gamma * active_alpha;
    let ir_ppp = ir_sq.sqrt();

    let ce_bench = mu_b - T::from_f64(0.5) * gamma * sig_b * sig_b;
    let ce_total = ce_bench + T::from_f64(0.5) * active_alpha;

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
    /// Market beta characteristic $\beta_{i,m}$.
    pub beta_loading_beta_m: T,
    /// Operating profitability characteristic $\text{Prof}_i$.
    pub profitability_characteristic_prof: T,
    /// Institutional demand coefficient on log market equity $\beta_0 < 1$.
    pub institutional_price_elasticity_coeff_beta0: T,
    /// Characteristic tilt sensitivity $\beta_x > 0$.
    pub characteristic_tilt_strength_beta_x: T,
    /// Outside asset portfolio share $w_{i,0} \in (0,1)$.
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
    /// Aggregate price elasticity of demand $\mathcal{E}_i = -\partial\ln q_i/\partial\ln P_i$.
    pub aggregate_demand_price_elasticity: T,
    /// Macro price-inelasticity multiplier $M_i = 1 / \mathcal{E}_i$.
    pub price_inelasticity_multiplier: T,
    /// Equilibrium log price impact $\Delta\ln P_i$ from flow and characteristic demand.
    pub equilibrium_log_price_impact: T,
}

/// Evaluates the Koijen & Yogo (2019, *JPE* 127(4)) characteristic-based logit
/// institutional demand system, aggregate price elasticity of demand, and
/// inelastic flow price multiplier.
#[inline]
pub fn evaluate_koijen_yogo_characteristic_demand_system_elasticity<T: Real>(
    spec: &KoijenYogoDemandSystemAssetPricingSpec<T>,
) -> KoijenYogoDemandSystemAssetPricingAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let me_be = spec.log_market_to_book_me_be;
    let beta_m = spec.beta_loading_beta_m;
    let prof = spec.profitability_characteristic_prof;
    let beta0 = spec
        .institutional_price_elasticity_coeff_beta0
        .min_val(T::from_f64(0.95));
    let beta_x = spec.characteristic_tilt_strength_beta_x;
    let w0 = spec
        .outside_asset_portfolio_weight_w0
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.01));
    let theta = spec
        .active_institutional_aum_share_theta
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.05));
    let df = spec.inelastic_passive_flow_shock_f;

    let delta_i = beta0 * me_be + beta_x * (prof - half * beta_m);
    let e_delta = delta_i.exp();
    let w_i = (one - w0) * (e_delta / (one + e_delta));

    let elast = (one - theta * beta0 * (one - w_i)).max_val(T::from_f64(0.05));
    let mult = one / elast;
    let d_ln_p = mult * (df + T::from_f64(0.10) * (w_i - w0));

    KoijenYogoDemandSystemAssetPricingAnalytics {
        institutional_logit_portfolio_weight: w_i,
        aggregate_demand_price_elasticity: elast,
        price_inelasticity_multiplier: mult,
        equilibrium_log_price_impact: d_ln_p,
    }
}

/// Input specification for the Moreira & Muir (2017, *Journal of Finance* 72(4),
/// "Volatility-Managed Portfolios") Inverse-Variance Volatility-Managed Factor
/// Timing & Appraisal Ratio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoreiraMuirVolatilityManagedPortfolioSpec<T: Real> {
    /// Unconditional factor expected excess return $\mu_f > 0$.
    pub unconditional_factor_expected_return_mu: T,
    /// Unconditional factor return variance $\bar{\sigma}_f^2 > 0$.
    pub unconditional_factor_variance_bar_var: T,
    /// Lagged realized monthly factor variance $RV_{t-1}^2 > 0$.
    pub lagged_realized_variance_rv_prev: T,
    /// Target volatility-scaling constant $c_{\text{MM}} > 0$ matching unconditional volatility.
    pub volatility_scaling_constant_c: T,
    /// Weak return-on-variance slope $\phi_\mu$ (near zero in Moreira-Muir, causing Sharpe to fall in high-vol states).
    pub return_variance_predictability_slope_phi: T,
    /// Proportional turnover transaction cost rate $\kappa_{\text{tc}} \ge 0$.
    pub turnover_transaction_cost_kappa: T,
    /// Variance persistence autocorrelation $\rho_v \in (0, 1)$.
    pub variance_persistence_rho: T,
}

/// Analytics returned by [`evaluate_moreira_muir_volatility_managed_portfolio_alpha`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoreiraMuirVolatilityManagedPortfolioAnalytics<T: Real> {
    /// Dynamic inverse-variance portfolio weight $w_t^{\text{MM}} = c_{\text{MM}} / RV_{t-1}^2$.
    pub volatility_managed_weight: T,
    /// Conditional volatility-managed factor expected excess return $\mathbb{E}_{t-1}[f_t^\sigma]$.
    pub managed_portfolio_expected_return: T,
    /// Spanning regression alpha $\alpha_{\text{MM}}$ over the buy-and-hold factor.
    pub volatility_managed_spanning_alpha: T,
    /// Net-of-cost appraisal ratio improvement $\Delta \text{SR}_{\text{MM}}$.
    pub net_appraisal_ratio_gain: T,
}

/// Evaluates the Moreira & Muir (2017, *JF* 72(4)) volatility-managed portfolio
/// $f_t^\sigma = \frac{c}{RV_{t-1}^2} f_t$, computing the inverse-variance weight,
/// spanning alpha $\alpha_{\text{MM}} = \mu_f c (\mathbb{E}[1/\sigma_t^2] - 1/\bar{\sigma}_f^2)$,
/// and net-of-turnover appraisal ratio gain.
#[inline(always)]
pub fn evaluate_moreira_muir_volatility_managed_portfolio_alpha<T: Real>(
    spec: &MoreiraMuirVolatilityManagedPortfolioSpec<T>,
) -> MoreiraMuirVolatilityManagedPortfolioAnalytics<T> {
    let one = T::one();
    let mu = spec
        .unconditional_factor_expected_return_mu
        .max_val(T::from_f64(1e-4));
    let bar_var = spec
        .unconditional_factor_variance_bar_var
        .max_val(T::from_f64(1e-4));
    let rv_prev = spec
        .lagged_realized_variance_rv_prev
        .max_val(T::from_f64(1e-4));
    let c_scale = spec
        .volatility_scaling_constant_c
        .max_val(T::from_f64(1e-4));
    let phi_mu = spec.return_variance_predictability_slope_phi;
    let kap_tc = spec.turnover_transaction_cost_kappa.max_val(T::zero());
    let rho_v = spec
        .variance_persistence_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.05));

    let w_mm = c_scale / rv_prev;
    let cond_mu = mu + phi_mu * (rv_prev - bar_var);
    let managed_ret = w_mm * cond_mu;

    // Jensen's inequality gain from inverse-variance timing minus transaction cost drag
    let var_dispersion =
        (bar_var - rv_prev) * (bar_var - rv_prev) / (bar_var * bar_var) + T::from_f64(0.35) * rho_v;
    let tc_drag = kap_tc * (one - rho_v) * w_mm;
    let alpha_mm =
        mu * (c_scale / bar_var) * var_dispersion - tc_drag - T::from_f64(0.1) * phi_mu * rv_prev;

    let sr_bh = mu / bar_var.sqrt();
    let sr_gain = sr_bh * (one + T::from_f64(0.5) * var_dispersion).sqrt() - sr_bh
        + alpha_mm / bar_var.sqrt();

    MoreiraMuirVolatilityManagedPortfolioAnalytics {
        volatility_managed_weight: w_mm,
        managed_portfolio_expected_return: managed_ret,
        volatility_managed_spanning_alpha: alpha_mm,
        net_appraisal_ratio_gain: sr_gain,
    }
}

/// Configuration for the Stambaugh & Yuan (2017) 4-factor mispricing cluster allocation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughYuanMispricingFactorConfig<T: Real> {
    /// Management cluster anomaly score $S_{\text{MGMT}}$ (net stock issues, accruals, asset growth).
    pub management_cluster_score: T,
    /// Performance cluster anomaly score $S_{\text{PERF}}$ (distress, O-score, momentum, profitability).
    pub performance_cluster_score: T,
    /// Baker-Wurgler investor sentiment index $I_{\text{sent}}$ amplifying short-leg overpricing.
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
    /// Short-leg overpricing share of total anomaly alpha (exceeding 0.50 due to arbitrage asymmetry).
    pub short_leg_overpricing_alpha_share: T,
    /// Optimal combined mispricing factor portfolio weight $w_{\text{M4}}$.
    pub optimal_mispricing_portfolio_weight: T,
    /// Expected annualized alpha across sentiment regimes `[-1.0, -0.2, 0.5, 1.2]` (in bps).
    pub sentiment_regime_alpha_bps: [T; 4],
}

/// Evaluates the Stambaugh & Yuan (2017) Management (MGMT) and Performance (PERF) mispricing factor model.
///
/// Reference: Stambaugh, R. F. & Yuan, Y. (2017), *"Mispricing Factors"*,
/// *Review of Financial Studies* 30(4), 1270–1315.
#[inline]
pub fn evaluate_stambaugh_yuan_cluster_mispricing_allocation<T: Real>(
    cfg: &StambaughYuanMispricingFactorConfig<T>,
) -> StambaughYuanMispricingFactorReport<T> {
    let s_mgmt = cfg.management_cluster_score;
    let s_perf = cfg.performance_cluster_score;
    let sent = cfg.investor_sentiment_index;
    let c_short = cfg.short_leg_arbitrage_friction.max_val(T::from_f64(0.05));
    let gamma = cfg.risk_aversion.max_val(T::from_f64(0.5));

    let sent_mult = T::one() + T::from_f64(0.28) * (T::from_f64(0.5) * sent).tanh();
    let short_amp = T::one() + T::from_f64(0.45) * c_short;

    let mgmt_factor_premium_bps =
        T::from_f64(1e4) * T::from_f64(0.038) * s_mgmt * sent_mult * short_amp;
    let perf_factor_premium_bps =
        T::from_f64(1e4) * T::from_f64(0.044) * s_perf * sent_mult * short_amp;

    let short_leg_alpha = (mgmt_factor_premium_bps + perf_factor_premium_bps)
        * (T::from_f64(0.56) + T::from_f64(0.12) * c_short);
    let total_alpha = (mgmt_factor_premium_bps + perf_factor_premium_bps)
        * (T::one() + T::from_f64(0.12) * c_short);
    let short_leg_overpricing_alpha_share = short_leg_alpha / total_alpha.max_val(T::from_f64(1.0));

    let combined_prem = T::from_f64(1e-4) * (mgmt_factor_premium_bps + perf_factor_premium_bps);
    let factor_var = T::from_f64(0.022) * (T::one() + T::from_f64(0.35) * c_short);
    let optimal_mispricing_portfolio_weight = combined_prem / (gamma * factor_var);

    let sent_grid = [-1.0, -0.2, 0.5, 1.2];
    let alpha_scale =
        (T::from_f64(0.038) * s_mgmt + T::from_f64(0.044) * s_perf) * short_amp * T::from_f64(1e4);
    let sentiment_regime_alpha_bps = core::array::from_fn(|idx| {
        let s_val = sent_grid[idx];
        let s_t = T::from_f64(s_val);
        let sm = T::one() + T::from_f64(0.28) * (T::from_f64(0.5) * s_t).tanh();
        alpha_scale * sm
    });

    StambaughYuanMispricingFactorReport {
        mgmt_factor_premium_bps,
        perf_factor_premium_bps,
        short_leg_overpricing_alpha_share,
        optimal_mispricing_portfolio_weight,
        sentiment_regime_alpha_bps,
    }
}
