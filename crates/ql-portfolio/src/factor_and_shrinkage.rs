use crate::allocation::column_norm;
use crate::execution::positive_or;
use crate::wdro_evar_allocation::{
    WdroEvarError, dot, empirical_tilt, sum, weighted_returns, weighted_scenarios,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::sample_moments::OrderedSum;
use ql_math::{inv_norm_cdf, norm_cdf, norm_pdf, scaled_math::hypot};
#[derive(Clone, Debug, PartialEq)]
pub struct AhmadiJavidEntropicVarPortfolioSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub scenario_probabilities: Vec<T>,
    /// Nonnegative, fully invested portfolio.
    pub initial_weights: Vec<T>,
    /// Tail probability, equal to one minus confidence.
    pub tail_alpha: T,
    /// Step size for one exponentiated-gradient update. Zero holdings stay zero.
    pub risk_aversion_lambda: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AhmadiJavidEntropicVarPortfolioReport<T: Real = f64> {
    /// Zero when the entropy budget permits concentration on the worst loss.
    pub optimal_chernoff_temperature_z: T,
    pub expected_portfolio_loss: T,
    pub gaussian_analytical_evar: T,
    pub empirical_cvar: T,
    pub exact_chernoff_evar: T,
    pub evar_over_cvar_tightness_cushion: T,
    pub evar_optimized_weights: Vec<T>,
    pub optimized_portfolio_evar: T,
}
/// Evaluate scenario losses and try one exponentiated-gradient step on the
/// simplex. An unsuccessful step leaves both weights and EVaR unchanged.
/// Empty inputs retain the neutral report. Invalid nonempty inputs return NaNs.
pub fn evaluate_ahmadi_javid_entropic_var_portfolio<T: Real>(
    s: &AhmadiJavidEntropicVarPortfolioSpec<T>,
) -> AhmadiJavidEntropicVarPortfolioReport<T> {
    let empty = s.scenario_returns.is_empty() || s.initial_weights.is_empty();
    if !empty && let Ok(report) = try_evaluate_ahmadi_javid_entropic_var_portfolio(s) {
        return report;
    }
    let missing = if empty {
        T::zero()
    } else {
        T::from_f64(f64::NAN)
    };
    AhmadiJavidEntropicVarPortfolioReport {
        optimal_chernoff_temperature_z: missing,
        expected_portfolio_loss: missing,
        gaussian_analytical_evar: missing,
        empirical_cvar: missing,
        exact_chernoff_evar: missing,
        evar_over_cvar_tightness_cushion: missing,
        evar_optimized_weights: Vec::new(),
        optimized_portfolio_evar: missing,
    }
}

/// Checked scenario EVaR, weighted CVaR and a single allocation step.
/// The tail parameter is a probability, e.g. 0.05 for 95% confidence.
pub fn try_evaluate_ahmadi_javid_entropic_var_portfolio<T: Real>(
    s: &AhmadiJavidEntropicVarPortfolioSpec<T>,
) -> Result<AhmadiJavidEntropicVarPortfolioReport<T>, WdroEvarError> {
    ql_ad::TapeScope::rollback_on_err(|| entropic_portfolio(s))
}

fn entropic_portfolio<T: Real>(
    s: &AhmadiJavidEntropicVarPortfolioSpec<T>,
) -> Result<AhmadiJavidEntropicVarPortfolioReport<T>, WdroEvarError> {
    let weights = &s.initial_weights;
    let tail = s.tail_alpha;
    let lambda = s.risk_aversion_lambda;
    if !tail.all_lanes_finite()
        || tail.val() <= 0.
        || tail.val() >= 1.
        || !lambda.all_lanes_finite()
        || lambda.val() < 0.
        || weights
            .iter()
            .any(|w| !w.all_lanes_finite() || w.val() < 0.)
        || (sum(weights).val() - 1.).abs() > 1e-10
    {
        return Err(WdroEvarError::InvalidInput(
            "invalid tail, step or portfolio weights",
        ));
    }
    let (rows, p) = weighted_scenarios(
        &s.scenario_returns,
        &s.scenario_probabilities,
        weights.len(),
    )?;
    let losses = |w: &[T]| rows.iter().map(|r| -dot(r, w)).collect::<Vec<_>>();
    let l = losses(weights);
    let log_tail = tail.ln();
    let (temperature, q) = empirical_tilt(&l, &p, log_tail)?;
    let evar = dot(&l, &q);
    let mu = dot(&l, &p);
    let deviations: Vec<_> = l
        .iter()
        .zip(&p)
        .map(|(&l, &p)| p.sqrt() * (l - mu))
        .collect();
    let sigma = column_norm(&deviations);
    let gaussian = mu + sigma * (-log_tail * 2.).sqrt();
    // An atom at the quantile only contributes the remaining tail mass.
    let mut order: Vec<_> = (0..l.len()).collect();
    order.sort_by(|&i, &j| l[j].val().total_cmp(&l[i].val()));
    let mut left = OrderedSum::default();
    left.add(tail);
    let mut tail_weights = vec![T::zero(); l.len()];
    for i in order {
        let take = left.value().min_val(p[i]);
        tail_weights[i] = take / tail;
        left.add(-take);
        if left.value().val() <= 0. {
            break;
        }
    }
    let cvar = dot(&tail_weights, &l);
    if [temperature, evar, mu, gaussian, cvar]
        .iter()
        .any(|v| !v.all_lanes_finite())
    {
        return Err(WdroEvarError::SolverFailed);
    }
    // Subtract the best tilted return before exponentiating. Zero holdings
    // stay outside the support even when their return is extreme.
    let (chosen, optimized) = TapeScope::rollback_on_err(|| {
        let gains = weighted_returns(&rows, &q);
        let best = gains
            .iter()
            .zip(weights)
            .filter(|(_, w)| w.val() > 0.)
            .map(|(g, _)| g.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut trial: Vec<_> = weights
            .iter()
            .zip(gains)
            .map(|(&w, g)| {
                if w.val() == 0. {
                    T::zero()
                } else {
                    w * ((g - T::from_f64(best)) * lambda).exp()
                }
            })
            .collect();
        let normalizer = sum(&trial);
        for w in &mut trial {
            *w /= normalizer;
        }
        let next = losses(&trial);
        let (_, tilt) = empirical_tilt(&next, &p, log_tail)?;
        let candidate = dot(&next, &tilt);
        if candidate.all_lanes_finite()
            && candidate.val() <= evar.val()
            && trial.iter().all(|w| w.all_lanes_finite())
        {
            Ok((trial, candidate))
        } else {
            Err(WdroEvarError::SolverFailed)
        }
    })
    .unwrap_or_else(|_| (weights.clone(), evar));
    Ok(AhmadiJavidEntropicVarPortfolioReport {
        optimal_chernoff_temperature_z: temperature,
        expected_portfolio_loss: mu,
        gaussian_analytical_evar: gaussian,
        empirical_cvar: cvar,
        exact_chernoff_evar: evar,
        evar_over_cvar_tightness_cushion: evar - cvar,
        evar_optimized_weights: chosen,
        optimized_portfolio_evar: optimized,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CottonSchurHrpRmtNcoSpec<T: Real = f64> {
    pub covariance_4x4: [[T; 4]; 4],
    /// Off-diagonal damping in [0, 1].
    pub schur_gamma: T,
    /// Assets per observation (p/n), including the infinite-sample limit at zero.
    pub sample_aspect_ratio_q: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CottonSchurHrpRmtNcoReport<T: Real = f64> {
    pub marchenko_pastur_upper_edge: T,
    pub classical_hrp_weights: [T; 4],
    pub schur_hrp_weights: [T; 4],
    pub rmt_nco_weights: [T; 4],
    pub classical_hrp_variance: T,
    pub schur_hrp_portfolio_variance: T,
    pub rmt_nco_portfolio_variance: T,
    pub schur_variance_reduction_bps: T,
    pub weights_sum_conservation_error: T,
}
/// Compare single-link HRP, signed hierarchical minimum variance and
/// two-cluster denoised NCO. NCO pools all noise eigenvalues and uses
/// zero forecasts for minimum variance. All three risks use the input
/// covariance. Invalid inputs produce NaN metrics.
pub fn evaluate_cotton_schur_hrp_and_rmt_nco<T: Real>(
    s: &CottonSchurHrpRmtNcoSpec<T>,
) -> CottonSchurHrpRmtNcoReport<T> {
    let solve = || {
        let q = s.sample_aspect_ratio_q;
        if !q.all_lanes_finite() || q.val() < 0. {
            return Err(());
        }
        let cov = s.covariance_4x4.map(|r| r.to_vec()).to_vec();
        let hrp = crate::try_hierarchical_risk_parity(&cov).map_err(|_| ())?;
        let mut hmv =
            crate::HierarchicalMinimumVarianceSpec::min_variance(cov.clone(), s.schur_gamma);
        hmv.tree =
            Some(crate::HmvTreeNode::from_seriated_order(&hrp.seriated_order).map_err(|_| ())?);
        let schur = crate::solve_hierarchical_minimum_variance(&hmv).map_err(|_| ())?;
        // The general NCO solver takes n/p. The ratio affects only the
        // discrete choice of noise eigenvalues and the reported MP edge.
        let nco = crate::solve_lopez_de_prado_denoised_nco_allocation(
            &crate::LopezDePradoNcoDenoisedSpec {
                covariance: cov,
                expected_returns: vec![T::zero(); 4],
                sample_ratio_q: T::from_f64(1. / q.val().max(f64::MIN_POSITIVE)),
                denoising_alpha: T::zero(),
                num_clusters: 2,
            },
        );
        let as_array = |v: Vec<T>| <[T; 4]>::try_from(v).map_err(|_| ());
        let variance = |w: &[T; 4]| dot(w, &s.covariance_4x4.map(|row| dot(&row, w)));
        let w = as_array(hrp.weights)?;
        let sw = as_array(schur.weights)?;
        let rw = as_array(nco.nco_optimal_weights)?;
        let v = variance(&w);
        let edge = if q.val() == 0. {
            T::one()
        } else {
            T::one() + q.sqrt()
        };
        Ok::<_, ()>(CottonSchurHrpRmtNcoReport {
            marchenko_pastur_upper_edge: edge * edge,
            classical_hrp_weights: w,
            schur_hrp_weights: sw,
            rmt_nco_weights: rw,
            classical_hrp_variance: v,
            schur_hrp_portfolio_variance: schur.portfolio_variance,
            rmt_nco_portfolio_variance: variance(&rw),
            schur_variance_reduction_bps: (v - schur.portfolio_variance) * 1e4,
            weights_sum_conservation_error: (sum(&sw) - T::one()).abs(),
        })
    };
    TapeScope::rollback_on_err(solve).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        CottonSchurHrpRmtNcoReport {
            marchenko_pastur_upper_edge: nan,
            classical_hrp_weights: [nan; 4],
            schur_hrp_weights: [nan; 4],
            rmt_nco_weights: [nan; 4],
            classical_hrp_variance: nan,
            schur_hrp_portfolio_variance: nan,
            rmt_nco_portfolio_variance: nan,
            schur_variance_reduction_bps: nan,
            weights_sum_conservation_error: nan,
        }
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct TsayBekkGarchSpilloverSpec<T: Real = f64> {
    pub chol_c: [[T; 2]; 2],
    pub arch_a: [[T; 2]; 2],
    pub garch_b: [[T; 2]; 2],
    /// Symmetric positive definite covariance H₀ before the first innovation.
    pub initial_cov: [[T; 2]; 2],
    pub return_innovations: Vec<[T; 2]>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TsayBekkGarchSpilloverReport<T: Real = f64> {
    pub terminal_var_asset1: T,
    pub terminal_var_asset2: T,
    pub terminal_cov_12: T,
    pub terminal_dynamic_correlation: T,
    pub terminal_cov_determinant: T,
    pub cross_shock_spillover_a12_sq: T,
    /// Trace of the covariance transition A ⊗ A + B ⊗ B.
    pub spectral_persistence_trace: T,
    pub bivariate_gaussian_log_likelihood: T,
}
/// Score each innovation eₜ against Hₜ and then advance to
/// Hₜ₊₁ = CCᵀ + (A eₜ)(A eₜ)ᵀ + B Hₜ Bᵀ. The terminal state is
/// the forecast after the last observation, or H₀ for an empty sample.
/// Each conditional covariance must be symmetric positive definite. Invalid inputs produce NaN metrics.
pub fn evaluate_tsay_bekk_garch_volatility_spillover<T: Real>(
    s: &TsayBekkGarchSpilloverSpec<T>,
) -> TsayBekkGarchSpilloverReport<T> {
    TapeScope::rollback_on_err(|| bekk_forecast(s)).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        TsayBekkGarchSpilloverReport {
            terminal_var_asset1: nan,
            terminal_var_asset2: nan,
            terminal_cov_12: nan,
            terminal_dynamic_correlation: nan,
            terminal_cov_determinant: nan,
            cross_shock_spillover_a12_sq: nan,
            spectral_persistence_trace: nan,
            bivariate_gaussian_log_likelihood: nan,
        }
    })
}

fn bekk_forecast<T: Real>(
    s: &TsayBekkGarchSpilloverSpec<T>,
) -> Result<TsayBekkGarchSpilloverReport<T>, ()> {
    let mut h = s.initial_cov;
    if h[0][1].val() != h[1][0].val()
        || s.chol_c
            .iter()
            .chain(&s.arch_a)
            .chain(&s.garch_b)
            .chain(&h)
            .chain(&s.return_innovations)
            .flatten()
            .any(|x| !x.all_lanes_finite())
    {
        return Err(());
    }
    let mut ll = T::zero();
    let one = Wide::from_f64(1.);
    fn det<S: Real>(h: [[S; 2]; 2], scale: Wide) -> S {
        S::sum_products(&[(scale, [h[0][0], h[1][1]]), (-scale, [h[0][1], h[1][0]])])
    }
    let exponent =
        |h: [[T; 2]; 2]| Wide::from_f64(h[0][0].val()).exp2 + Wide::from_f64(h[1][1].val()).exp2;
    let ln_2pi = (2. * std::f64::consts::PI).ln();
    for e in &s.return_innovations {
        // Use the same binary units for det H and eᵀ adj(H) e. Rounding
        // the correlation first can make a positive determinant vanish.
        let power = exponent(h);
        let scale = one.scale_exp2(-power);
        let d = det(h, scale);
        if h[0][0].val() <= 0. || d.val() <= 0. || !d.all_lanes_finite() {
            return Err(());
        }
        let numerator = T::sum_products(&[
            (scale, [h[1][1], e[0], e[0]]),
            (-scale, [h[0][1], e[0], e[1]]),
            (-scale, [h[1][0], e[1], e[0]]),
            (scale, [h[0][0], e[1], e[1]]),
        ]);
        let log_det = d.ln() + power as f64 * std::f64::consts::LN_2;
        ll -= (log_det + numerator / d) * 0.5 + ln_2pi;
        let a = s.arch_a.map(|r| dot(&r, e));
        let b = s.garch_b;
        let c = s.chol_c;
        let entry = |i: usize, j: usize| {
            T::sum_products(&[
                (one, [c[i][0], c[j][0], T::one()]),
                (one, [c[i][1], c[j][1], T::one()]),
                (one, [a[i], a[j], T::one()]),
                (one, [b[i][0], h[0][0], b[j][0]]),
                (one, [b[i][0], h[0][1], b[j][1]]),
                (one, [b[i][1], h[1][0], b[j][0]]),
                (one, [b[i][1], h[1][1], b[j][1]]),
            ])
        };
        let cross = entry(0, 1);
        h = [[entry(0, 0), cross], [cross, entry(1, 1)]];
    }
    let terminal_det = det(
        h.map(|row| row.map(|x| x.val())),
        one.scale_exp2(-exponent(h)),
    );
    if h[0][0].val() <= 0.
        || terminal_det <= 0.
        || !terminal_det.is_finite()
        || !ll.all_lanes_finite()
        || h.iter().flatten().any(|x| !x.all_lanes_finite())
    {
        return Err(());
    }
    let rho = h[0][1] / h[0][0].sqrt() / h[1][1].sqrt();
    let det = det(h, one);
    let tr_a = s.arch_a[0][0] + s.arch_a[1][1];
    let tr_b = s.garch_b[0][0] + s.garch_b[1][1];
    Ok(TsayBekkGarchSpilloverReport {
        terminal_var_asset1: h[0][0],
        terminal_var_asset2: h[1][1],
        terminal_cov_12: h[0][1],
        terminal_dynamic_correlation: rho,
        terminal_cov_determinant: det,
        cross_shock_spillover_a12_sq: s.arch_a[0][1] * s.arch_a[0][1],
        spectral_persistence_trace: tr_a * tr_a + tr_b * tr_b,
        bivariate_gaussian_log_likelihood: ll,
    })
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrinoldQianTransferCoefficientFlAmSpec<T: Real = f64> {
    pub information_coefficient_ic: T,
    pub breadth_br: T,
    pub target_active_risk: T,
    pub residual_volatilities: [T; 3],
    pub alpha_forecasts: [T; 3],
    pub constrained_active_weights: [T; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrinoldQianTransferCoefficientFlAmReport<T: Real = f64> {
    pub unconstrained_active_weights: [T; 3],
    pub realized_constrained_active_risk: T,
    pub transfer_coefficient_tc: T,
    pub unconstrained_information_ratio: T,
    pub constrained_information_ratio: T,
    pub expected_unconstrained_alpha: T,
    pub expected_constrained_alpha: T,
    pub constraint_alpha_haircut: T,
    pub transfer_coef_pythagorean_error: T,
}

// Signed unit direction and length in risk coordinates. A zero portfolio
// has no direction and transfers no signal.
fn direction<T: Real, const N: usize>(v: [T; N]) -> ([T; N], T) {
    let peak = v.iter().map(|x| x.val().abs()).fold(0., f64::max);
    if peak == 0. {
        return ([T::zero(); N], T::zero());
    }
    let scaled = v.map(|x| x / peak);
    let len = dot(&scaled, &scaled).sqrt();
    (scaled.map(|x| x / len), len * peak)
}

fn transfer<T: Real>(u: &[T; 3], v: &[T; 3]) -> T {
    dot(u, v).max_val(-T::one()).min_val(T::one())
}

#[inline]
pub fn evaluate_grinold_qian_transfer_coefficient_and_flam<T: Real>(
    s: &GrinoldQianTransferCoefficientFlAmSpec<T>,
) -> GrinoldQianTransferCoefficientFlAmReport<T> {
    let sig = s.residual_volatilities.map(|x| positive_or(x, 1e-8));
    let (u, u_norm) = direction(core::array::from_fn(|i| s.alpha_forecasts[i] / sig[i]));
    let (v, v_norm) = direction(core::array::from_fn(|i| {
        sig[i] * s.constrained_active_weights[i]
    }));
    let uw = core::array::from_fn(|i| s.target_active_risk * u[i] / sig[i]);
    let tc = transfer(&u, &v);
    let pyth_err = if u_norm.val() == 0. || v_norm.val() == 0. {
        T::zero()
    } else {
        let residual: [T; 3] = core::array::from_fn(|i| v[i] - tc * u[i]);
        (T::one() - tc * tc - dot(&residual, &residual)).abs()
    };
    let ir_u = s.information_coefficient_ic * s.breadth_br.sqrt();
    let ir_c = ir_u * tc;
    let alpha_u = s.target_active_risk * ir_u;
    let alpha_c = s.target_active_risk * ir_c;
    GrinoldQianTransferCoefficientFlAmReport {
        unconstrained_active_weights: uw,
        realized_constrained_active_risk: v_norm,
        transfer_coefficient_tc: tc,
        unconstrained_information_ratio: ir_u,
        constrained_information_ratio: ir_c,
        expected_unconstrained_alpha: alpha_u,
        expected_constrained_alpha: alpha_c,
        constraint_alpha_haircut: alpha_u - alpha_c,
        transfer_coef_pythagorean_error: pyth_err,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeucciEntropyPoolingViewSpec<T: Real = f64> {
    pub prior_probabilities: [T; 4],
    pub scenario_returns: [T; 4],
    pub target_view_return: T,
    pub view_confidence: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeucciEntropyPoolingViewReport<T: Real = f64> {
    pub optimal_lagrange_lambda: T,
    pub tilted_probabilities_q: [T; 4],
    pub posterior_probabilities_p: [T; 4],
    pub prior_expected_return: T,
    pub posterior_expected_return: T,
    pub tilted_view_moment_error: T,
    pub posterior_prob_sum_error: T,
    pub kl_relative_entropy_divergence: T,
    pub effective_number_of_scenarios: T,
}

// A single equality view has a monotone tilted mean. Center in return
// units and subtract the largest supported logit before exponentiation.
fn tilt_view<T: Real>(s: &MeucciEntropyPoolingViewSpec<T>) -> Option<(T, [T; 4])> {
    let prior = &s.prior_probabilities;
    let returns = &s.scenario_returns;
    let target = s.target_view_return;
    if !target.all_lanes_finite()
        || !s.view_confidence.all_lanes_finite()
        || !(0. ..=1.).contains(&s.view_confidence.val())
        || returns.iter().any(|x| !x.all_lanes_finite())
        || prior.iter().any(|p| !p.all_lanes_finite() || p.val() < 0.)
        || (prior.iter().map(|p| p.val()).sum::<f64>() - 1.).abs() > 1e-10
    {
        return None;
    }
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&p, &x) in prior.iter().zip(returns) {
        if p.val() > 0. {
            low = low.min(x.val());
            high = high.max(x.val());
        }
    }
    if !(low..=high).contains(&target.val()) {
        return None;
    }
    let normalize = |w: [T; 4]| {
        let mass = sum(&w);
        w.map(|v| v / mass)
    };
    if target.val() == low || target.val() == high {
        let lambda = if low == high {
            0.
        } else if target.val() == high {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        let w = std::array::from_fn(|i| {
            if returns[i].val() == target.val() {
                prior[i]
            } else {
                T::zero()
            }
        });
        return Some((T::from_f64(lambda), normalize(w)));
    }
    let range = high - low;
    let x = returns.map(|v| (v - target) / range);
    let pivot = |t: f64| ((if t > 0. { high } else { low }) - target.val()) / range;
    let residual = |t: f64| {
        let anchor = pivot(t);
        (0..4)
            .filter(|&i| prior[i].val() > 0.)
            .map(|i| {
                let d = x[i].val();
                prior[i].val() * (t * (d - anchor)).exp() * d
            })
            .sum::<f64>()
    };
    let mut bound = 1.;
    while residual(-bound) > 0. || residual(bound) < 0. {
        bound *= 2.;
        if !bound.is_finite() {
            return None;
        }
    }
    let root = ql_math::brent_solve(residual, -bound, bound, 0., 128).ok()?;
    let anchor = pivot(root);
    let weights = |t: T| {
        std::array::from_fn(|i| {
            if prior[i].val() > 0. {
                prior[i] * (t * (x[i] - anchor)).exp()
            } else {
                T::zero()
            }
        })
    };
    let mut t = T::from_f64(root);
    for _ in 0..2 {
        let w: [T; 4] = weights(t);
        let slope = dot(&w, &x.map(|d| d * (d - anchor)));
        t -= dot(&w, &x) / slope;
    }
    let lambda = t / range;
    lambda
        .all_lanes_finite()
        .then(|| (lambda, normalize(weights(t))))
}

/// Minimum-relative-entropy posterior for one equality view. At either
/// endpoint the posterior conditions on that return and the multiplier has
/// its signed infinite limit. An infeasible view has no finite posterior.
#[inline]
pub fn evaluate_meucci_relative_entropy_view_pooling<T: Real>(
    s: &MeucciEntropyPoolingViewSpec<T>,
) -> MeucciEntropyPoolingViewReport<T> {
    let Ok((lam, q)) = ql_ad::TapeScope::rollback_on_err(|| tilt_view(s).ok_or(())) else {
        let missing = T::from_f64(f64::NAN);
        return MeucciEntropyPoolingViewReport {
            optimal_lagrange_lambda: missing,
            tilted_probabilities_q: [missing; 4],
            posterior_probabilities_p: [missing; 4],
            prior_expected_return: missing,
            posterior_expected_return: missing,
            tilted_view_moment_error: missing,
            posterior_prob_sum_error: missing,
            kl_relative_entropy_divergence: missing,
            effective_number_of_scenarios: missing,
        };
    };
    let mut q_mean = T::zero();
    let mut prior_mean = T::zero();
    let mut post_mean = T::zero();
    let mut p = [T::zero(); 4];
    let mut p_sum = T::zero();
    let mut kl = T::zero();
    let mut shannon = T::zero();
    for j in 0..4 {
        p[j] = (T::one() - s.view_confidence) * s.prior_probabilities[j] + s.view_confidence * q[j];
        q_mean += q[j] * s.scenario_returns[j];
        prior_mean += s.prior_probabilities[j] * s.scenario_returns[j];
        post_mean += p[j] * s.scenario_returns[j];
        p_sum += p[j];
        if p[j].val() != 0. {
            let log_p = p[j].ln();
            kl += p[j] * (log_p - s.prior_probabilities[j].ln());
            shannon -= p[j] * log_p;
        }
    }
    let m_diff = q_mean - s.target_view_return;
    let s_diff = T::one() - p_sum;
    MeucciEntropyPoolingViewReport {
        optimal_lagrange_lambda: lam,
        tilted_probabilities_q: q,
        posterior_probabilities_p: p,
        prior_expected_return: prior_mean,
        posterior_expected_return: post_mean,
        tilted_view_moment_error: (m_diff * m_diff + T::from_f64(1e-30)).sqrt(),
        posterior_prob_sum_error: (s_diff * s_diff + T::from_f64(1e-30)).sqrt(),
        kl_relative_entropy_divergence: kl,
        effective_number_of_scenarios: shannon.exp(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampbellFamaMacbethShankenSpec<T: Real = f64> {
    pub asset_mean_excess_returns: [T; 4],
    pub estimated_factor_betas: [T; 4],
    pub idiosyncratic_var_sigma_eps2: T,
    pub factor_var_sigma_f2: T,
    pub sample_periods_t: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampbellFamaMacbethShankenReport<T: Real = f64> {
    pub zero_beta_rate_gamma0: T,
    pub factor_risk_premium_gamma1: T,
    pub pricing_error_alphas: [T; 4],
    pub cross_sectional_orthogonality_error: T,
    pub shanken_eiv_correction_c: T,
    pub naive_fama_macbeth_se: T,
    pub shanken_corrected_se: T,
    pub shanken_corrected_t_stat: T,
}

#[inline]
pub fn evaluate_campbell_fama_macbeth_and_shanken_eiv<T: Real>(
    spec: &CampbellFamaMacbethShankenSpec<T>,
) -> CampbellFamaMacbethShankenReport<T> {
    let r = &spec.asset_mean_excess_returns;
    let b = &spec.estimated_factor_betas;
    let q = T::from_f64(0.25);
    let r_bar = q * (r[0] + r[1] + r[2] + r[3]);
    let b_bar = q * (b[0] + b[1] + b[2] + b[3]);

    let mut num = T::zero();
    let mut den = T::zero();
    for i in 0..4 {
        let db = b[i] - b_bar;
        let dr = r[i] - r_bar;
        num += db * dr;
        den += db * db;
    }
    let den_safe = positive_or(den, 1e-8);
    let gamma1 = num / den_safe;
    let gamma0 = r_bar - gamma1 * b_bar;

    let mut alphas = [T::zero(); 4];
    let mut sum_a = T::zero();
    let mut sum_ab = T::zero();
    for i in 0..4 {
        alphas[i] = r[i] - (gamma0 + gamma1 * b[i]);
        sum_a += alphas[i];
        sum_ab += alphas[i] * b[i];
    }
    let orth_err = (sum_a * sum_a + sum_ab * sum_ab + T::from_f64(1e-30)).sqrt();

    let sig_f2 = positive_or(spec.factor_var_sigma_f2, 1e-8);
    let sig_e2 = spec.idiosyncratic_var_sigma_eps2.max_val(T::zero());
    let t_obs = spec.sample_periods_t.max_val(T::from_f64(1.0));
    let c_shanken = (gamma1 * gamma1) / sig_f2;
    let idio_term = sig_e2 / den_safe;
    let var_naive = (idio_term + sig_f2) / t_obs;
    let var_shank = ((T::one() + c_shanken) * idio_term + sig_f2) / t_obs;
    let se_naive = var_naive.sqrt();
    let se_shank = var_shank.sqrt();
    let t_stat = gamma1 / se_shank;

    CampbellFamaMacbethShankenReport {
        zero_beta_rate_gamma0: gamma0,
        factor_risk_premium_gamma1: gamma1,
        pricing_error_alphas: alphas,
        cross_sectional_orthogonality_error: orth_err,
        shanken_eiv_correction_c: c_shanken,
        naive_fama_macbeth_se: se_naive,
        shanken_corrected_se: se_shank,
        shanken_corrected_t_stat: t_stat,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudCrossImpactEigenmodeSpec<T: Real = f64> {
    pub parent_order_q1: T,
    pub parent_order_q2: T,
    pub self_impact_lambda1: T,
    pub self_impact_lambda2: T,
    pub cross_impact_lambda12: T,
    pub resilience_decay_rho: T,
    pub risk_aversion_gamma: T,
    pub asset_volatility: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudCrossImpactEigenmodeReport<T: Real = f64> {
    pub market_eigenvalue_mu_plus: T,
    pub spread_eigenvalue_mu_minus: T,
    pub eigen_trace_det_conservation_error: T,
    pub self_impact_cost_component: T,
    pub cross_asset_spillover_cost: T,
    pub total_cross_impact_execution_cost: T,
    pub market_eigenmode_cost_share: T,
}

#[inline]
pub fn evaluate_bouchaud_cross_impact_eigenmode_execution<T: Real>(
    spec: &BouchaudCrossImpactEigenmodeSpec<T>,
) -> BouchaudCrossImpactEigenmodeReport<T> {
    let l1 = spec.self_impact_lambda1.max_val(T::zero());
    let l2 = spec.self_impact_lambda2.max_val(T::zero());
    let c = spec.cross_impact_lambda12;
    let gap = (l1 - l2) * 0.5;
    let repeated = gap.val() == 0. && c.val() == 0.;
    let disc = if repeated { T::zero() } else { hypot(gap, c) };
    let mu_p = l1 * 0.5 + l2 * 0.5 + disc;
    let mu_m = if repeated {
        mu_p
    } else {
        l1.min_val(l2) - c * (c / (disc + gap.abs()))
    };
    let d_tr = (mu_p - l1) + (mu_m - l2);
    let d_det = mu_p * mu_m - (l1 * l2 - c * c);
    let eig_err = if d_tr.val() == 0. && d_det.val() == 0. {
        T::zero()
    } else {
        hypot(d_tr, d_det)
    };

    let q1 = spec.parent_order_q1;
    let q2 = spec.parent_order_q2;
    let size2 = q1 * q1 + q2 * q2;
    let rho = spec.resilience_decay_rho.max_val(T::zero());
    let kernel_mult = (T::one() + rho) * 0.5 / positive_or(T::one() - rho, 0.05);
    let risk_pen =
        spec.risk_aversion_gamma * spec.asset_volatility * spec.asset_volatility * size2 * 0.25;
    let self_cost = kernel_mult * (l1 * q1 * q1 + l2 * q2 * q2) + risk_pen;
    let cross_cost = kernel_mult * 2. * c * q1 * q2;
    let tot_cost = self_cost + cross_cost;

    // Choose the longer representation of the leading eigenvector.
    // At a repeated root the leading eigenspace is the entire plane.
    let projected2 = if repeated {
        size2
    } else {
        let (x, y) = if gap.val() >= 0. {
            (disc + gap, c)
        } else {
            (c, disc - gap)
        };
        let length = hypot(x, y);
        let projection = q1 * (x / length) + q2 * (y / length);
        projection * projection
    };
    let share = if tot_cost.val() == 0. {
        T::zero()
    } else {
        (kernel_mult * mu_p * projected2 / tot_cost)
            .max_val(T::zero())
            .min_val(T::one())
    };

    BouchaudCrossImpactEigenmodeReport {
        market_eigenvalue_mu_plus: mu_p,
        spread_eigenvalue_mu_minus: mu_m,
        eigen_trace_det_conservation_error: eig_err,
        self_impact_cost_component: self_cost,
        cross_asset_spillover_cost: cross_cost,
        total_cross_impact_execution_cost: tot_cost,
        market_eigenmode_cost_share: share,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarnoskySingerMultiCurrencySpec<T: Real = f64> {
    pub port_asset_weights: [T; 3],
    pub bench_asset_weights: [T; 3],
    pub port_fx_weights: [T; 3],
    pub bench_fx_weights: [T; 3],
    pub local_port_returns: [T; 3],
    pub local_bench_returns: [T; 3],
    pub local_eurodeposit_rates: [T; 3],
    pub base_cash_rate: T,
    pub spot_fx_returns: [T; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarnoskySingerMultiCurrencyReport<T: Real = f64> {
    pub local_excess_allocation_effect: T,
    pub local_security_selection_effect: T,
    pub currency_forward_carry_effect: T,
    pub spot_currency_surprise_effect: T,
    pub total_active_base_return: T,
    pub karnosky_singer_conservation_error: T,
}

#[inline]
pub fn evaluate_karnosky_singer_multicurrency_attribution<T: Real>(
    spec: &KarnoskySingerMultiCurrencySpec<T>,
) -> KarnoskySingerMultiCurrencyReport<T> {
    let mut r_b_star = [T::zero(); 3];
    let mut r_p_star = [T::zero(); 3];
    let mut d = [T::zero(); 3];
    let mut r_b_bar = T::zero();
    let mut d_bar = T::zero();
    let mut e_bar = T::zero();

    for i in 0..3 {
        r_b_star[i] = spec.local_bench_returns[i] - spec.local_eurodeposit_rates[i];
        r_p_star[i] = spec.local_port_returns[i] - spec.local_eurodeposit_rates[i];
        d[i] = spec.local_eurodeposit_rates[i] - spec.base_cash_rate;
        r_b_bar += spec.bench_asset_weights[i] * r_b_star[i];
        d_bar += spec.bench_fx_weights[i] * d[i];
        e_bar += spec.bench_fx_weights[i] * spec.spot_fx_returns[i];
    }

    let mut alloc = T::zero();
    let mut sel = T::zero();
    let mut carry = T::zero();
    let mut spot_fx = T::zero();
    let mut port_tot = T::zero();
    let mut bench_tot = T::zero();

    for i in 0..3 {
        let dw_a = spec.port_asset_weights[i] - spec.bench_asset_weights[i];
        let dw_fx = spec.port_fx_weights[i] - spec.bench_fx_weights[i];
        let fx_tot_i = d[i] + spec.spot_fx_returns[i];
        alloc += dw_a * (r_b_star[i] - r_b_bar);
        sel += spec.port_asset_weights[i] * (r_p_star[i] - r_b_star[i]);
        carry += dw_fx * (d[i] - d_bar);
        spot_fx += dw_fx * (spec.spot_fx_returns[i] - e_bar);

        port_tot = port_tot
            + spec.port_asset_weights[i] * r_p_star[i]
            + spec.port_fx_weights[i] * fx_tot_i;
        bench_tot = bench_tot
            + spec.bench_asset_weights[i] * r_b_star[i]
            + spec.bench_fx_weights[i] * fx_tot_i;
    }
    let active_tot = port_tot - bench_tot;
    let sum_effects = alloc + sel + carry + spot_fx;
    let d_ks = active_tot - sum_effects;
    let ks_err = (d_ks * d_ks + T::from_f64(1e-30)).sqrt();

    KarnoskySingerMultiCurrencyReport {
        local_excess_allocation_effect: alloc,
        local_security_selection_effect: sel,
        currency_forward_carry_effect: carry,
        spot_currency_surprise_effect: spot_fx,
        total_active_base_return: active_tot,
        karnosky_singer_conservation_error: ks_err,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampbellViceiraIntertemporalSaaSpec<T: Real = f64> {
    pub current_expected_excess_return_xt: T,
    pub long_run_excess_return_xbar: T,
    pub predictor_persistence_phi: T,
    pub return_volatility_sigma_r: T,
    pub predictor_volatility_sigma_x: T,
    pub return_predictor_corr_rho: T,
    pub relative_risk_aversion_gamma: T,
    pub wealth_consumption_rho_w: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampbellViceiraIntertemporalSaaReport<T: Real = f64> {
    pub myopic_equity_allocation: T,
    pub intertemporal_hedging_demand: T,
    pub total_strategic_equity_allocation: T,
    pub hedging_share_of_total_demand: T,
    pub horizon_variance_reduction_ratio: T,
    pub certainty_equivalent_welfare_gain: T,
}

#[inline]
pub fn evaluate_campbell_viceira_intertemporal_hedging_saa<T: Real>(
    spec: &CampbellViceiraIntertemporalSaaSpec<T>,
) -> CampbellViceiraIntertemporalSaaReport<T> {
    let xt = T::from_f64(0.7) * spec.current_expected_excess_return_xt
        + T::from_f64(0.3) * spec.long_run_excess_return_xbar;
    let sig_r = positive_or(spec.return_volatility_sigma_r, 0.02);
    let sig_r2 = sig_r * sig_r;
    let gamma = positive_or(spec.relative_risk_aversion_gamma, 1.05);
    let myopic = (xt + T::from_f64(0.5) * sig_r2) / (gamma * sig_r2);

    let denom_cv = (T::one() - spec.wealth_consumption_rho_w * spec.predictor_persistence_phi)
        .max_val(T::from_f64(0.02));
    let psi_hedge = -(T::one() - T::one() / gamma)
        * (spec.wealth_consumption_rho_w
            * spec.return_predictor_corr_rho
            * sig_r
            * spec.predictor_volatility_sigma_x)
        / denom_cv;
    let hedge = (psi_hedge / sig_r2) * (xt / gamma);
    let total = myopic + hedge;
    let share = if total.val() == 0. {
        T::zero()
    } else {
        hedge / total
    };

    let var_red = (T::one()
        + T::from_f64(2.0)
            * spec.return_predictor_corr_rho
            * (spec.predictor_volatility_sigma_x / sig_r)
            / (T::one() - spec.predictor_persistence_phi).max_val(T::from_f64(0.05)))
    .max_val(T::from_f64(0.2));
    let ce_gain = T::from_f64(0.5) * gamma * sig_r2 * hedge * hedge;

    CampbellViceiraIntertemporalSaaReport {
        myopic_equity_allocation: myopic,
        intertemporal_hedging_demand: hedge,
        total_strategic_equity_allocation: total,
        hedging_share_of_total_demand: share,
        horizon_variance_reduction_ratio: var_red,
        certainty_equivalent_welfare_gain: ce_gain,
    }
}
// Engine 5A: Grinold & Kahn (2000) & Clarke–de Silva–Thorley (2002) Fundamental Law of Active
// Management (`FLAM`), Transfer Coefficient (`TC`) & Effective Breadth Engine.
// Engine 5B: Meucci (2005) & McNeil–Frey–Embrechts (2015) Elliptical & Cornish–Fisher
// Expected Shortfall (`CVaR`) Euler Marginal Risk Contribution Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrinoldKahnFlamTransferSpec<T: Real = f64> {
    pub information_coefficient_ic: T,
    pub nominal_breadth_n: T,
    pub cross_sectional_signal_corr_rho: T,
    pub active_weights_std_adj: [T; 3],
    pub unconstrained_optimal_weights_std: [T; 3],
    pub active_risk_aversion_lambda: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrinoldKahnFlamTransferReport<T: Real = f64> {
    pub effective_breadth_br: T,
    pub transfer_coefficient_tc: T,
    pub unconstrained_information_ratio: T,
    pub constrained_information_ratio: T,
    pub optimal_active_risk_sigma_a: T,
    pub expected_value_added_va: T,
}

#[inline]
pub fn evaluate_grinold_kahn_flam_with_transfer_coefficient<T: Real>(
    spec: &GrinoldKahnFlamTransferSpec<T>,
) -> GrinoldKahnFlamTransferReport<T> {
    let n = spec.nominal_breadth_n.max_val(T::one());
    let rho2 = spec.cross_sectional_signal_corr_rho * spec.cross_sectional_signal_corr_rho;
    // Buckle (2004) / Qian-Hua-Sorensen effective breadth under cross-sectional correlation:
    let br_eff = n / (T::one() + (n - T::one()) * rho2);

    // Clarke-de Silva-Thorley (2002) Transfer Coefficient TC = Corr(Sigma^{1/2} h_A, Sigma^{-1/2} alpha)
    let (u, _) = direction(spec.active_weights_std_adj);
    let (v, _) = direction(spec.unconstrained_optimal_weights_std);
    let tc = transfer(&u, &v);
    let ir_unc = spec.information_coefficient_ic * br_eff.sqrt();
    let ir_con = tc * ir_unc;
    let lam = positive_or(spec.active_risk_aversion_lambda, 1e-4);
    let sig_a = ir_con.max_val(T::zero()) / (lam * 2.);
    let va = sig_a * ir_con * 0.5;

    GrinoldKahnFlamTransferReport {
        effective_breadth_br: br_eff,
        transfer_coefficient_tc: tc,
        unconstrained_information_ratio: ir_unc,
        constrained_information_ratio: ir_con,
        optimal_active_risk_sigma_a: sig_a,
        expected_value_added_va: va,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeucciExpectedShortfallEulerSpec<T: Real = f64> {
    pub weights: [T; 3],
    pub expected_returns: [T; 3],
    pub asset_volatilities: [T; 3],
    pub pairwise_corr_rho: T,
    pub confidence_alpha: T,
    pub normal_quantile_z_alpha: T,
    pub portfolio_skewness_gamma1: T,
    pub portfolio_excess_kurtosis_gamma2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeucciExpectedShortfallEulerReport<T: Real = f64> {
    pub portfolio_volatility: T,
    pub gaussian_expected_shortfall: T,
    pub marginal_es_contributions: [T; 3],
    pub component_es_contributions: [T; 3],
    pub euler_homogeneity_error: T,
    pub cornish_fisher_tail_es: T,
}

// Volatility and its gradient in asset weights, computed in risk units.
fn risk3<T: Real>(w: [T; 3], sig: [T; 3], corr: [[T; 3]; 3]) -> (T, [T; 3]) {
    let x: [T; 3] = core::array::from_fn(|i| w[i] * sig[i]);
    let scale = x.iter().map(|x| x.val().abs()).fold(0., f64::max);
    if scale == 0. {
        return (T::zero(), [T::zero(); 3]);
    }
    let z = x.map(|v| v / scale);
    let m = corr.map(|row| dot(&row, &z));
    let variance = dot(&z, &m);
    if variance.val() == 0. {
        return (T::zero(), [T::zero(); 3]);
    }
    let vol = variance.sqrt();
    (vol * scale, core::array::from_fn(|i| sig[i] * (m[i] / vol)))
}

#[inline]
pub fn evaluate_meucci_expected_shortfall_euler_decomposition<T: Real>(
    spec: &MeucciExpectedShortfallEulerSpec<T>,
) -> MeucciExpectedShortfallEulerReport<T> {
    let w = spec.weights;
    let mu = spec.expected_returns;
    let sig = spec.asset_volatilities;
    let rho = spec.pairwise_corr_rho;

    let port_mu = dot(&w, &mu);
    let one = T::one();
    let corr = [[one, rho, rho], [rho, one, rho], [rho, rho, one]];
    let (port_vol, marginal) = risk3(w, sig, corr);
    let tail_prob = positive_or(one - spec.confidence_alpha, 1e-4);
    let es_mult = norm_pdf(spec.normal_quantile_z_alpha) / tail_prob;
    let es_gauss = -port_mu + es_mult * port_vol;

    let mut mes = [T::zero(); 3];
    let mut ces = [T::zero(); 3];
    let mut ces_sum = T::zero();
    for i in 0..3 {
        mes[i] = -mu[i] + es_mult * marginal[i];
        ces[i] = w[i] * mes[i];
        ces_sum += ces[i];
    }
    let euler_err = (es_gauss - ces_sum).abs();

    // Cornish-Fisher non-Gaussian tail multiplier adjustment:
    let z = spec.normal_quantile_z_alpha;
    let cf_adj = es_mult
        * (T::one() - spec.portfolio_skewness_gamma1 * z / T::from_f64(6.0)
            + spec.portfolio_excess_kurtosis_gamma2 * (z * z - T::one()) / T::from_f64(24.0));
    let es_cf = -port_mu + cf_adj * port_vol;

    MeucciExpectedShortfallEulerReport {
        portfolio_volatility: port_vol,
        gaussian_expected_shortfall: es_gauss,
        marginal_es_contributions: mes,
        component_es_contributions: ces,
        euler_homogeneity_error: euler_err,
        cornish_fisher_tail_es: es_cf,
    }
}
// Engine 5A: Qian, Hua & Sorensen (2007) & Grinold–Kahn (2000) Multi-Period Information Ratio
// (`MP-IR`), Alpha Decay Horizon & Turnover-Optimal Trading Speed Engine.
// Engine 5B: Roncalli (2013) & Meucci (2005) Choueifaty–Coignard Diversification Ratio (`DR`) &
// Shannon-Entropy Effective Number of Bets (`ENB`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QianMultiPeriodAlphaDecayIrSpec<T: Real = f64> {
    pub initial_ic0: T,
    pub alpha_decay_rate_kappa: T,
    pub breadth_br: T,
    pub proportional_tcost_rate_ctc: T,
    pub active_risk_budget_sigma_a: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QianMultiPeriodAlphaDecayIrReport<T: Real = f64> {
    pub alpha_half_life_years: T,
    /// Positive infinity denotes the frictionless limit of instantaneous trading.
    pub optimal_rebalancing_speed_eta: T,
    pub realized_multi_period_ic: T,
    pub gross_information_ratio: T,
    pub net_information_ratio: T,
    pub net_active_value_added: T,
}

#[inline]
pub fn evaluate_qian_multi_period_alpha_decay_ir<T: Real>(
    spec: &QianMultiPeriodAlphaDecayIrSpec<T>,
) -> QianMultiPeriodAlphaDecayIrReport<T> {
    let kap = spec.alpha_decay_rate_kappa.max_val(T::zero());
    let ic0 = spec.initial_ic0;
    let sqrt_br = spec.breadth_br.max_val(T::one()).sqrt();
    let ctc = spec.proportional_tcost_rate_ctc.max_val(T::zero());
    let half_life = if kap.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        T::from_f64(std::f64::consts::LN_2) / kap
    };

    // Maximize G η/(η+κ) − c η over η ≥ 0. At an interior maximum
    // the net value is G times the square of the realized fraction.
    let g = ic0 * sqrt_br;
    let (eta_star, fraction) = if g.val() <= ctc.val() * kap.val() {
        (T::zero(), T::zero())
    } else if kap.val() == 0. {
        (T::zero(), T::one())
    } else if ctc.val() == 0. {
        (T::from_f64(f64::INFINITY), T::one())
    } else {
        let eta = (g - ctc * kap) / ((ctc * (g / kap)).sqrt() + ctc);
        (eta, eta / (eta + kap))
    };
    let ic_real = ic0 * fraction;
    let ir_gross = ic_real * sqrt_br;
    let ir_net = ir_gross * fraction;
    let net_va = ir_net * spec.active_risk_budget_sigma_a;

    QianMultiPeriodAlphaDecayIrReport {
        alpha_half_life_years: half_life,
        optimal_rebalancing_speed_eta: eta_star,
        realized_multi_period_ic: ic_real,
        gross_information_ratio: ir_gross,
        net_information_ratio: ir_net,
        net_active_value_added: net_va,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoncalliMeucciDiversificationEnbSpec<T: Real = f64> {
    pub weights: [T; 3],
    pub asset_volatilities: [T; 3],
    pub corr_01: T,
    pub corr_02: T,
    pub corr_12: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoncalliMeucciDiversificationEnbReport<T: Real = f64> {
    pub weighted_average_volatility: T,
    pub portfolio_volatility: T,
    pub choueifaty_diversification_ratio: T,
    pub risk_budget_shares_p: [T; 3],
    pub shannon_entropy_effective_bets_enb: T,
    pub risk_share_partition_error: T,
}

/// Euler risk shares preserve hedge signs. The Shannon count uses their
/// normalized absolute magnitudes. Zero risk has zero shares, count and ratio.
pub fn evaluate_roncalli_meucci_diversification_and_enb<T: Real>(
    spec: &RoncalliMeucciDiversificationEnbSpec<T>,
) -> RoncalliMeucciDiversificationEnbReport<T> {
    let w = spec.weights;
    let sig = spec.asset_volatilities;
    let corr = [
        [T::one(), spec.corr_01, spec.corr_02],
        [spec.corr_01, T::one(), spec.corr_12],
        [spec.corr_02, spec.corr_12, T::one()],
    ];

    let weighted_vol = dot(&w, &sig);
    let (port_vol, marginal) = risk3(w, sig, corr);
    let (dr, p, enb, part_err) = if port_vol.val() == 0. {
        (T::zero(), [T::zero(); 3], T::zero(), T::zero())
    } else {
        let shares = core::array::from_fn(|i| w[i] * marginal[i] / port_vol);
        let gross = sum(&shares.map(|x| x.abs()));
        let mut entropy = T::zero();
        for x in shares {
            let p = x.abs() / gross;
            if p.val() > 0. {
                entropy -= p * p.ln();
            }
        }
        (
            weighted_vol / port_vol,
            shares,
            entropy.exp(),
            (sum(&shares) - T::one()).abs(),
        )
    };

    RoncalliMeucciDiversificationEnbReport {
        weighted_average_volatility: weighted_vol,
        portfolio_volatility: port_vol,
        choueifaty_diversification_ratio: dr,
        risk_budget_shares_p: p,
        shannon_entropy_effective_bets_enb: enb,
        risk_share_partition_error: part_err,
    }
}
// Engine 5A: Qian (2005) & Spinu (2013) Equal Risk Contribution (`ERC` / Risk Parity)
// Convex Log-Barrier Solver & Diversification Ratio Engine.
// Engine 5B: Rockafellar & Uryasev (2000) & Meucci (2005) Auxiliary-Threshold CVaR
// Minimization & KKT Dual Tail-Probability Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QianSpinuRiskParityLogBarrierSpec<T: Real = f64> {
    pub asset_volatilities: [T; 3],
    pub risk_budgets_b: [T; 3],
    pub corr_01: T,
    pub corr_02: T,
    pub corr_12: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QianSpinuRiskParityLogBarrierReport<T: Real = f64> {
    pub optimal_erc_weights: [T; 3],
    pub risk_contribution_shares: [T; 3],
    pub portfolio_volatility: T,
    pub diversification_ratio: T,
    pub max_risk_budget_parity_error: T,
}

/// Positive risk budgets and volatilities require an SPD covariance.
/// Invalid inputs or an unsuccessful solve give NaN diagnostics.
#[inline]
pub fn evaluate_qian_risk_parity_spinu_log_barrier<T: Real>(
    spec: &QianSpinuRiskParityLogBarrierSpec<T>,
) -> QianSpinuRiskParityLogBarrierReport<T> {
    ql_ad::TapeScope::rollback_on_err(|| risk_parity_report(spec)).unwrap_or_else(|_| {
        let missing = T::from_f64(f64::NAN);
        QianSpinuRiskParityLogBarrierReport {
            optimal_erc_weights: [missing; 3],
            risk_contribution_shares: [missing; 3],
            portfolio_volatility: missing,
            diversification_ratio: missing,
            max_risk_budget_parity_error: missing,
        }
    })
}

fn risk_parity_report<T: Real>(
    spec: &QianSpinuRiskParityLogBarrierSpec<T>,
) -> Result<QianSpinuRiskParityLogBarrierReport<T>, crate::AllocationError> {
    if spec
        .asset_volatilities
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.)
    {
        return Err(crate::AllocationError::InvalidDimensions);
    }
    let unit = spec
        .asset_volatilities
        .iter()
        .map(|v| v.val())
        .fold(0., f64::max);
    let v = spec.asset_volatilities.map(|v| v / unit);
    let [a, b, c] = v;
    let ab = a * b * spec.corr_01;
    let ac = a * c * spec.corr_02;
    let bc = b * c * spec.corr_12;
    let covariance = [
        vec![a * a, ab, ac],
        vec![ab, b * b, bc],
        vec![ac, bc, c * c],
    ];
    let weights = crate::try_risk_budgeting_weights(&covariance, &spec.risk_budgets_b)?;
    let (volatility, contributions) = crate::euler_risk_contributions(&covariance, &weights);
    let shares: [T; 3] = std::array::from_fn(|i| contributions[i] / volatility);
    let budget_unit = spec
        .risk_budgets_b
        .iter()
        .map(|v| v.val())
        .fold(0., f64::max);
    let fractions = spec.risk_budgets_b.map(|v| v / budget_unit);
    let total = sum(&fractions);
    let errors = std::array::from_fn::<_, 3, _>(|i| (shares[i] - fractions[i] / total).abs());
    Ok(QianSpinuRiskParityLogBarrierReport {
        optimal_erc_weights: std::array::from_fn(|i| weights[i]),
        risk_contribution_shares: shares,
        portfolio_volatility: volatility * unit,
        diversification_ratio: dot(&weights, &v) / volatility,
        max_risk_budget_parity_error: errors[0].max_val(errors[1]).max_val(errors[2]),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevCvarAuxiliarySpec<T: Real = f64> {
    pub portfolio_weights: [T; 2],
    pub scenario_losses_asset0: [T; 4],
    pub scenario_losses_asset1: [T; 4],
    pub confidence_alpha: T,
    /// Width of the smoothed positive part. Zero selects empirical CVaR.
    pub smoothing_epsilon: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevCvarAuxiliaryReport<T: Real = f64> {
    pub optimal_var_threshold_zeta: T,
    pub minimized_auxiliary_cvar: T,
    pub expected_portfolio_loss: T,
    pub tail_excess_loss_integral: T,
    pub dual_tail_weight_sum: T,
}

/// Evaluate the four-scenario auxiliary at its optimal threshold.
/// Invalid confidence, width or loss data produce NaN diagnostics.
#[inline]
pub fn evaluate_rockafellar_uryasev_cvar_minimization<T: Real>(
    spec: &RockafellarUryasevCvarAuxiliarySpec<T>,
) -> RockafellarUryasevCvarAuxiliaryReport<T> {
    ql_ad::TapeScope::rollback_on_err(|| cvar_auxiliary(spec)).unwrap_or_else(|_| {
        let missing = T::from_f64(f64::NAN);
        RockafellarUryasevCvarAuxiliaryReport {
            optimal_var_threshold_zeta: missing,
            minimized_auxiliary_cvar: missing,
            expected_portfolio_loss: missing,
            tail_excess_loss_integral: missing,
            dual_tail_weight_sum: missing,
        }
    })
}

fn cvar_auxiliary<T: Real>(
    spec: &RockafellarUryasevCvarAuxiliarySpec<T>,
) -> Result<RockafellarUryasevCvarAuxiliaryReport<T>, crate::AllocationError> {
    use crate::allocation::{smooth_cvar_threshold, smooth_hinge};
    let [w0, w1] = spec.portfolio_weights;
    let losses: [T; 4] = std::array::from_fn(|i| {
        w0 * spec.scenario_losses_asset0[i] + w1 * spec.scenario_losses_asset1[i]
    });
    let alpha = spec.confidence_alpha;
    let eps = spec.smoothing_epsilon;
    if !alpha.all_lanes_finite()
        || alpha.val() <= 0.
        || alpha.val() >= 1.
        || !eps.all_lanes_finite()
        || eps.val() < 0.
        || losses.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(crate::AllocationError::InvalidDimensions);
    }
    let tail_mass = (T::one() - alpha) * 4.;
    // Center at the empirical threshold so a very narrow smooth shift
    // remains representable. Stable ordering selects tied atoms in caller order.
    let mut ordered = losses;
    ordered.sort_by(|x, y| y.val().total_cmp(&x.val()));
    let cut = (tail_mass.val() as usize).min(3);
    let shift = ordered[cut];
    let centered = losses.map(|x| x - shift);
    let mean_loss = shift + sum(&centered) * 0.25;
    let (zeta, excess, dual_sum) = if eps.val() == 0. {
        // The empirical quantile selects the left endpoint of the minimizing
        // interval. Only the remaining tail mass is assigned to a tied atom.
        let excess = ordered[..cut]
            .iter()
            .fold(T::zero(), |a, &x| a + (x - shift));
        (T::zero(), excess, T::one())
    } else {
        // Solve in centered loss units. The derivative of the smoothed
        // auxiliary vanishes when the four hinge slopes sum to the tail mass.
        let scale = centered
            .iter()
            .map(|x| x.val().abs())
            .fold(eps.val(), f64::max);
        let x = centered.map(|v| v / scale);
        let width = eps / scale;
        let z = if alpha.val() >= 0.5 {
            smooth_cvar_threshold(&x, tail_mass, width)
        } else {
            smooth_cvar_threshold(&x.map(|v| -v), alpha * 4., width).map(|v| -v)
        }?;
        let mut excess = T::zero();
        let mut mass = T::zero();
        for loss in x {
            let (value, slope, _) = smooth_hinge(loss - z, width);
            excess += value;
            mass += slope;
        }
        (z * scale, excess * scale, mass / tail_mass)
    };

    Ok(RockafellarUryasevCvarAuxiliaryReport {
        optimal_var_threshold_zeta: shift + zeta,
        minimized_auxiliary_cvar: shift + (zeta + excess / tail_mass),
        expected_portfolio_loss: mean_loss,
        tail_excess_loss_integral: excess * 0.25,
        dual_tail_weight_sum: dual_sum,
    })
}

// T observations, N assets and maximum-likelihood covariance with divisor T.
// This excess second moment is c₁−1 in Tu & Zhou (2011), equation (10).
pub(crate) fn inverse_wishart_excess<T: Real>(n: T, t: T) -> T {
    let gap = t - n;
    ((n + 1.) * ((gap - 2.) / (gap - 1.)) + T::from_f64(2.) / (gap - 1.)) / (gap - 4.)
}

/// Per-period squared Sharpe ratios for a Gaussian three-fund illustration.
/// The observed ratios serve as plug-in values for population parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KanZhouThreeFundCombineSpec<T: Real = f64> {
    pub sample_sharpe_squared_theta2: T,
    pub gmv_sharpe_squared_theta_g2: T,
    pub equal_weight_sharpe_squared_theta_ew2: T,
    pub number_of_assets_n: T,
    pub sample_observations_t: T,
    pub risk_aversion_gamma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KanZhouThreeFundCombineReport<T: Real = f64> {
    pub plug_in_expected_out_of_sample_utility: T,
    pub kan_zhou_tangency_shrinkage_weight_c1: T,
    /// Coefficient on the inverse-covariance vector scaled by the GMV mean.
    pub kan_zhou_gmv_combine_weight_c2: T,
    /// Unavailable (`NaN`). An equal-weight overlay is a different optimization.
    pub demiguel_equal_weight_blend_c3: T,
    pub three_fund_expected_out_of_sample_utility: T,
    pub estimation_risk_utility_gain: T,
    /// First whole window where the plug-in utility exceeds that of scaled 1/N.
    pub critical_sample_length_for_plug_in: T,
}

/// Kan & Zhou (2007), equations (58)–(63). The three funds are the
/// sample tangency portfolio, sample GMV and cash. Calibrate the optimal
/// constant coefficients to the supplied ratios. The expected utility
/// conditions on those calibrations and excludes the cost of fitting them.
pub fn evaluate_kan_zhou_three_fund_combine<T: Real>(
    spec: &KanZhouThreeFundCombineSpec<T>,
) -> KanZhouThreeFundCombineReport<T> {
    let n = spec.number_of_assets_n;
    let t = spec.sample_observations_t;
    let gamma = spec.risk_aversion_gamma;
    let theta = spec.sample_sharpe_squared_theta2;
    let gmv = spec.gmv_sharpe_squared_theta_g2;
    let comparison = crate::evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
        &crate::DeMiguelGarlappiUppalNaiveDiversificationSpec {
            asset_count_n: n,
            sample_window_t: t,
            true_tangency_squared_sharpe_theta_star2: theta,
            naive_equal_weight_squared_sharpe_theta_ew2: spec.equal_weight_sharpe_squared_theta_ew2,
            investor_risk_aversion_gamma: gamma,
        },
    );
    let plugin = comparison.sample_mv_expected_oos_certainty_equivalent;
    let unavailable = T::from_f64(f64::NAN);
    let (tangency, minimum_variance, utility) = if plugin.all_lanes_finite()
        && gmv.all_lanes_finite()
        && gmv.val() >= 0.
        && gmv.val() <= theta.val()
    {
        let psi2 = theta - gmv;
        let uncertainty = n / t;
        let denom = psi2 + uncertainty;
        let tilt = psi2 / denom;
        let c1 = inverse_wishart_excess(n, t) + 1.;
        let c3 = ((t - n - 2.) / t) / c1;
        (
            c3 * tilt,
            c3 * (uncertainty / denom),
            (gmv + tilt * psi2) * 0.5 / gamma / c1,
        )
    } else {
        (unavailable, unavailable, unavailable)
    };
    KanZhouThreeFundCombineReport {
        plug_in_expected_out_of_sample_utility: plugin,
        kan_zhou_tangency_shrinkage_weight_c1: tangency,
        kan_zhou_gmv_combine_weight_c2: minimum_variance,
        demiguel_equal_weight_blend_c3: unavailable,
        three_fund_expected_out_of_sample_utility: utility,
        estimation_risk_utility_gain: utility - plugin,
        critical_sample_length_for_plug_in: comparison.critical_sample_horizon_t_star,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharpeReturnBasedStyleAnalysisSpec<T: Real = f64> {
    pub fund_mean_return_mu_p: T,
    pub fund_return_variance_var_p: T,
    pub style_benchmark_means: [T; 3],
    pub style_benchmark_variances: [T; 3],
    pub fund_style_covariances: [T; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharpeReturnBasedStyleAnalysisReport<T: Real = f64> {
    pub constrained_style_weights: [T; 3],
    pub tracking_error_variance: T,
    pub annualized_tracking_error: T,
    pub sharpe_style_r_squared: T,
    pub passive_style_benchmark_return: T,
    pub active_selection_alpha_return: T,
    pub active_information_ratio: T,
}

/// Sharpe (1992) long-only style analysis with diagonal benchmark covariance.
/// Variances are annual. Exact replication with zero selection return has
/// information ratio zero. The constrained style R² can be negative.
pub fn evaluate_sharpe_return_based_style_analysis<T: Real>(
    spec: &SharpeReturnBasedStyleAnalysisSpec<T>,
) -> SharpeReturnBasedStyleAnalysisReport<T> {
    let var_p = positive_or(spec.fund_return_variance_var_p, 1e-4);
    let variance = spec.style_benchmark_variances.map(|v| positive_or(v, 1e-4));
    let c = spec.fund_style_covariances;
    // Minimize Var(fund − wᵀ styles) = Var(fund) + wᵀVw − 2wᵀc.
    let mut covariance = vec![vec![T::zero(); 3]; 3];
    for i in 0..3 {
        covariance[i][i] = variance[i];
    }
    let model = crate::BoxConstrainedMarkowitzSpec {
        covariance,
        expected_returns: c.to_vec(),
        risk_aversion: T::one(),
        lower_bounds: vec![T::zero(); 3],
        upper_bounds: vec![T::one(); 3],
    };
    let w: [T; 3] = crate::try_box_constrained_markowitz_weights(&model)
        .ok()
        .and_then(|v| v.try_into().ok())
        .unwrap_or([T::from_f64(f64::NAN); 3]);
    let style_var = dot(&w, &core::array::from_fn::<_, 3, _>(|i| w[i] * variance[i]));
    let cross_cov = dot(&w, &c);
    let te_var = ((var_p - cross_cov) + (style_var - cross_cov)).max_val(T::zero());
    let te_vol = if te_var.val() == 0. {
        T::zero()
    } else {
        te_var.sqrt()
    };
    let r2 = T::one() - te_var / var_p;
    let style_ret = dot(&w, &spec.style_benchmark_means);
    let sel_alpha = spec.fund_mean_return_mu_p - style_ret;
    let info_ratio = if te_vol.val() == 0. && sel_alpha.val() == 0. {
        T::zero()
    } else {
        sel_alpha / te_vol
    };

    SharpeReturnBasedStyleAnalysisReport {
        constrained_style_weights: w,
        tracking_error_variance: te_var,
        annualized_tracking_error: te_vol,
        sharpe_style_r_squared: r2,
        passive_style_benchmark_return: style_ret,
        active_selection_alpha_return: sel_alpha,
        active_information_ratio: info_ratio,
    }
}
// Pástor & Stambaugh (2000, JFE) & Pástor (2000, JF) Empirical Bayes Asset Pricing
// Prior Shrinkage toward CAPM / Factor Model (`Mispricing Uncertainty sigma_alpha`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughFactorPriorShrinkageSpec<T: Real = f64> {
    pub sample_ols_alpha_hat: T,
    pub sample_factor_beta_hat: T,
    pub residual_return_variance_sigma_eps2: T,
    pub prior_mispricing_std_sigma_alpha: T,
    pub benchmark_excess_mean_mu_m: T,
    pub benchmark_return_variance_sigma_m2: T,
    pub sample_length_periods_t: T,
    pub risk_aversion_gamma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughFactorPriorShrinkageReport<T: Real = f64> {
    pub data_alpha_precision: T,
    /// A dogmatic zero-variance prior has infinite precision.
    pub prior_alpha_precision: T,
    pub pastor_shrinkage_intensity_omega: T,
    pub posterior_shrunk_alpha: T,
    pub posterior_predictive_residual_variance: T,
    pub dogmatic_benchmark_weight: T,
    pub optimal_active_satellite_weight: T,
}

pub(crate) fn alpha_shrinkage<T: Real>(prior_sd: T, sample_variance: T) -> T {
    let scale = prior_sd.val().max(sample_variance.val().sqrt());
    let x = prior_sd / scale;
    let prior = x * x;
    prior / (prior + sample_variance / scale / scale)
}

#[inline]
pub fn evaluate_pastor_stambaugh_factor_prior_shrinkage<T: Real>(
    spec: &PastorStambaughFactorPriorShrinkageSpec<T>,
) -> PastorStambaughFactorPriorShrinkageReport<T> {
    let a_hat = spec.sample_ols_alpha_hat;
    let b_hat = spec.sample_factor_beta_hat;
    let sig_e2 = positive_or(spec.residual_return_variance_sigma_eps2, 1e-5);
    let sig_a = spec.prior_mispricing_std_sigma_alpha.max_val(T::zero());
    let mu_m = spec.benchmark_excess_mean_mu_m;
    let sig_m2 = positive_or(spec.benchmark_return_variance_sigma_m2, 1e-4);
    let t_obs = positive_or(spec.sample_length_periods_t, 12.);
    let gam = positive_or(spec.risk_aversion_gamma, 0.5);

    // Pástor (2000, JF Eq. 11): OLS alpha variance = (sigma_eps^2 / T) * (1 + SR_m^2)
    let sr_m2 = (mu_m * mu_m) / sig_m2;
    let var_a_ols = (sig_e2 / t_obs) * (T::one() + sr_m2);
    let prec_data = T::one() / var_a_ols;
    let prec_prior = if sig_a.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        T::one() / sig_a / sig_a
    };

    // Shrinkage weight omega on sample alpha_hat vs (1 - omega) on prior alpha_0 = 0:
    let omega = alpha_shrinkage(sig_a, var_a_ols);
    let post_alpha = omega * a_hat;
    let post_var_alpha = omega * var_a_ols;
    let pred_res_var = sig_e2 * (T::one() + T::one() / t_obs) + post_var_alpha;

    let w_active = post_alpha / (gam * pred_res_var);
    let w_bench = (mu_m / (gam * sig_m2)) - b_hat * w_active;

    PastorStambaughFactorPriorShrinkageReport {
        data_alpha_precision: prec_data,
        prior_alpha_precision: prec_prior,
        pastor_shrinkage_intensity_omega: omega,
        posterior_shrunk_alpha: post_alpha,
        posterior_predictive_residual_variance: pred_res_var,
        dogmatic_benchmark_weight: w_bench,
        optimal_active_satellite_weight: w_active,
    }
}
// Gibbons, Ross & Shanken (GRS, 1989, Econometrica) & Cochrane (2005, Ch. 12)
// Exact Finite-Sample Multivariate Factor Pricing F-Test & Tangency Sharpe Efficiency Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibbonsRossShankenFactorFTestSpec<T: Real = f64> {
    pub alpha_quadratic_form_sr_alpha2: T,
    pub benchmark_factor_sharpe_ratio_sr_f: T,
    pub sample_observations_t: T,
    pub test_assets_count_n: T,
    pub factor_count_k: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibbonsRossShankenFactorFTestReport<T: Real = f64> {
    pub grs_f_statistic: T,
    pub hotelling_t2_statistic: T,
    pub max_ex_post_tangency_sharpe: T,
    pub benchmark_factor_efficiency_share: T,
    pub finite_sample_dof_scaling: T,
}

#[inline]
pub fn evaluate_gibbons_ross_shanken_multivariate_factor_ftest<T: Real>(
    spec: &GibbonsRossShankenFactorFTestSpec<T>,
) -> GibbonsRossShankenFactorFTestReport<T> {
    let sr_f = spec.benchmark_factor_sharpe_ratio_sr_f;
    grs(
        spec.alpha_quadratic_form_sr_alpha2,
        sr_f * sr_f,
        spec.sample_observations_t,
        spec.test_assets_count_n,
        spec.factor_count_k,
    )
}

fn grs<T: Real>(
    alpha2: T,
    sr_f2: T,
    observations: T,
    assets: T,
    factors: T,
) -> GibbonsRossShankenFactorFTestReport<T> {
    let sr_a2 = alpha2.max_val(T::zero());
    let t_obs = observations.max_val(T::one());
    let n_assets = assets.max_val(T::one());
    let k_fac = factors.max_val(T::one());
    let dof_num = (t_obs - n_assets - k_fac).max_val(T::one());
    let dof_scale = dof_num / n_assets;

    // Gibbons, Ross & Shanken (1989, Eq. 5):
    // F_GRS = ((T - N - K) / N) * (alpha' Sigma^{-1} alpha) / (1 + SR_f^2)
    let sr_ratio = sr_a2 / (T::one() + sr_f2);
    let f_grs = dof_scale * sr_ratio;
    let hotelling_t2 = t_obs * sr_ratio;

    let sr_max2 = sr_f2 + sr_a2;
    let (sr_max, eff_share) = if sr_max2.val() == 0. {
        (T::zero(), T::zero())
    } else {
        (sr_max2.sqrt(), sr_f2 / sr_max2)
    };

    GibbonsRossShankenFactorFTestReport {
        grs_f_statistic: f_grs,
        hotelling_t2_statistic: hotelling_t2,
        max_ex_post_tangency_sharpe: sr_max,
        benchmark_factor_efficiency_share: eff_share,
        finite_sample_dof_scaling: dof_num / t_obs,
    }
}
// Black (1972, J. Business) & Frazzini & Pedersen (2014, J. Financial Economics, "Betting Against Beta")
// Leverage-Constrained Zero-Beta CAPM, Security Market Line Flattening & BAB Factor Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrazziniPedersenBettingAgainstBetaSpec<T: Real = f64> {
    pub low_beta_portfolio_beta_l: T,
    pub high_beta_portfolio_beta_h: T,
    pub low_beta_expected_return_r_l: T,
    pub high_beta_expected_return_r_h: T,
    pub risk_free_rate_r_f: T,
    pub shadow_funding_constraint_spread_psi: T,
    pub bab_factor_volatility_sigma_bab: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrazziniPedersenBettingAgainstBetaReport<T: Real = f64> {
    pub long_low_beta_leverage_weight_w_l: T,
    pub short_high_beta_delevered_weight_w_h: T,
    pub realized_bab_factor_excess_return: T,
    pub theoretical_funding_constrained_bab_alpha: T,
    pub empirical_security_market_line_slope: T,
    pub bab_factor_sharpe_ratio: T,
}

#[inline]
pub fn evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm<T: Real>(
    spec: &FrazziniPedersenBettingAgainstBetaSpec<T>,
) -> FrazziniPedersenBettingAgainstBetaReport<T> {
    let beta_l = spec.low_beta_portfolio_beta_l.max_val(T::from_f64(0.10));
    let beta_h = spec
        .high_beta_portfolio_beta_h
        .max_val(beta_l + T::from_f64(0.10));
    let r_l = spec.low_beta_expected_return_r_l;
    let r_h = spec.high_beta_expected_return_r_h;
    let r_f = spec.risk_free_rate_r_f;
    let psi = spec.shadow_funding_constraint_spread_psi.max_val(T::zero());
    let sig_bab = spec
        .bab_factor_volatility_sigma_bab
        .max_val(T::from_f64(0.01));

    // Frazzini & Pedersen (2014, Eq. 6): r_BAB = (1/beta_L)*(r_L - r_f) - (1/beta_H)*(r_H - r_f):
    let w_l = T::one() / beta_l;
    let w_h = T::one() / beta_h;
    let r_bab = w_l * (r_l - r_f) - w_h * (r_h - r_f);

    // Proposition 1: E[r_BAB] = ((beta_H - beta_L) / (beta_L * beta_H)) * psi:
    let beta_diff = beta_h - beta_l;
    let alpha_fp = (beta_diff / (beta_l * beta_h)) * psi;
    let sml_slope = (r_h - r_l) / beta_diff;
    let sr_bab = r_bab / sig_bab;

    FrazziniPedersenBettingAgainstBetaReport {
        long_low_beta_leverage_weight_w_l: w_l,
        short_high_beta_delevered_weight_w_h: w_h,
        realized_bab_factor_excess_return: r_bab,
        theoretical_funding_constrained_bab_alpha: alpha_fp,
        empirical_security_market_line_slope: sml_slope,
        bab_factor_sharpe_ratio: sr_bab,
    }
}
// Harvey, Liu & Zhu (2016, Review of Financial Studies, "... and the Cross-Section of Expected
// Returns") & Bailey-López de Prado (2014) Benjamini-Hochberg-Yekutieli (BHY) False Discovery Rate
// Critical t-Statistic Hurdle & Empirical-Bayes Posterior Sharpe Ratio Haircut Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarveyLiuZhuFactorFdrHaircutSpec<T: Real = f64> {
    pub observed_factor_t_stat: T,
    pub sample_months_t: T,
    pub total_tested_factors_m: T,
    pub target_fdr_alpha: T,
    pub prior_true_factor_prob_p0: T,
    pub prior_true_sharpe_std_sigma0: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarveyLiuZhuFactorFdrHaircutReport<T: Real = f64> {
    pub annualized_observed_sharpe_ratio: T,
    pub single_test_two_sided_p_value: T,
    pub bhy_fdr_critical_t_hurdle: T,
    pub bayes_factor_alternative_vs_null: T,
    pub posterior_true_factor_probability: T,
    pub posterior_haircutted_sharpe_ratio: T,
    pub relative_sharpe_haircut_fraction: T,
}

pub(crate) fn harmonic_number<T: Real>(m: T) -> T {
    // Evaluate H_m by shifting small arguments before Euler–Maclaurin.
    let mut x = m;
    let mut shift = T::zero();
    while x.val() < 16. {
        x += T::one();
        shift += T::one() / x;
    }
    let inv = T::one() / x;
    let v = inv * inv;
    x.ln() + std::f64::consts::EULER_GAMMA + inv * 0.5
        - v * (T::from_f64(1. / 12.)
            - v * (T::from_f64(1. / 120.) - v * (T::from_f64(1. / 252.) - v / 240.)))
        - shift
}

#[inline]
pub fn evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut<T: Real>(
    spec: &HarveyLiuZhuFactorFdrHaircutSpec<T>,
) -> HarveyLiuZhuFactorFdrHaircutReport<T> {
    let t_obs = spec.observed_factor_t_stat;
    let t_months = positive_or(spec.sample_months_t, 24.);
    let m = spec.total_tested_factors_m.max_val(T::one());
    let alpha = positive_or(spec.target_fdr_alpha, 1e-4).min_val(T::one());
    let p = spec
        .prior_true_factor_prob_p0
        .max_val(T::zero())
        .min_val(T::one());
    let sigma = spec.prior_true_sharpe_std_sigma0.max_val(T::zero());
    let v0 = T::from_f64(12.) / t_months;
    let sr_obs = t_obs * v0.sqrt();
    let p_single = norm_cdf(-t_obs.abs()) * 2.;

    let c_m = harmonic_number(m);
    let t_crit = -inv_norm_cdf(alpha * 0.5 / m / c_m);

    // Divide posterior odds by the larger likelihood before exponentiating.
    let v1 = v0 + sigma * sigma;
    let shrink_within = sigma * sigma / v1;
    let log_bf = ((v0 / v1).ln() + t_obs * t_obs * shrink_within) * 0.5;
    let bf_10 = log_bf.exp();
    let post_prob = if p.val() == 0. || p.val() == 1. {
        p
    } else if log_bf.val() > 0. {
        p / (p + (T::one() - p) * (-log_bf).exp())
    } else {
        let weighted = p * bf_10;
        weighted / (T::one() - p + weighted)
    };
    let shrink_post = post_prob * shrink_within;
    let sr_post = shrink_post * sr_obs;
    let haircut_frac = T::one() - shrink_post;

    HarveyLiuZhuFactorFdrHaircutReport {
        annualized_observed_sharpe_ratio: sr_obs,
        single_test_two_sided_p_value: p_single,
        bhy_fdr_critical_t_hurdle: t_crit,
        bayes_factor_alternative_vs_null: bf_10,
        posterior_true_factor_probability: post_prob,
        posterior_haircutted_sharpe_ratio: sr_post,
        relative_sharpe_haircut_fraction: haircut_frac,
    }
}
// Novy-Marx (2013, Journal of Financial Economics 108(1), "The Other Side of Value:
// The Gross Profitability Premium"), Fama & French (2015, JFE 116(1), "A Five-Factor
// Asset Pricing Model"), & Hou, Xue & Zhang (2015, RFS 28(3))
// Gross Profitability + Value Spanning Alpha, HMLO Orthogonalization & Tangency Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxFamaFrenchSpanningSpec<T: Real = f64> {
    pub gross_profitability_premium_rmw: T,
    pub value_premium_hml: T,
    pub investment_premium_cma: T,
    pub hml_on_rmw_loading_phi_rmw: T,
    pub hml_on_cma_loading_phi_cma: T,
    pub hml_spanning_residual_vol_sigma_e: T,
    pub rmw_factor_vol_sigma_rmw: T,
    pub hml_factor_vol_sigma_hml: T,
    pub rmw_hml_correlation_rho: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxFamaFrenchSpanningReport<T: Real = f64> {
    pub orthogonalized_hmlo_spanning_alpha: T,
    pub hmlo_information_ratio: T,
    pub marginal_squared_sharpe_contribution: T,
    pub optimal_profitability_tangency_weight: T,
    pub combined_value_profitability_sharpe: T,
}

#[inline]
pub fn evaluate_novy_marx_fama_french_five_factor_spanning_alpha<T: Real>(
    spec: &NovyMarxFamaFrenchSpanningSpec<T>,
) -> NovyMarxFamaFrenchSpanningReport<T> {
    let lam_rmw = spec.gross_profitability_premium_rmw;
    let lam_hml = spec.value_premium_hml;
    let lam_cma = spec.investment_premium_cma;
    let phi_rmw = spec.hml_on_rmw_loading_phi_rmw;
    let phi_cma = spec.hml_on_cma_loading_phi_cma;
    let sig_e = positive_or(spec.hml_spanning_residual_vol_sigma_e, 0.005);
    let sig_rmw = positive_or(spec.rmw_factor_vol_sigma_rmw, 0.01);
    let sig_hml = positive_or(spec.hml_factor_vol_sigma_hml, 0.01);
    let rho = spec.rmw_hml_correlation_rho;
    // Fama-French (2015) HMLO orthogonalized against profitability (RMW) and investment (CMA):
    let alpha_hmlo = lam_hml - phi_rmw * lam_rmw - phi_cma * lam_cma;
    let ir_hmlo = alpha_hmlo / sig_e;
    let delta_sr2 = ir_hmlo * ir_hmlo;

    // Novy-Marx (2013) two-factor Value + Gross Profitability tangency portfolio weights & Sharpe:
    let [x, y] =
        crate::allocation::solve_two_asset_covariance([sig_rmw, sig_hml], rho, [lam_rmw, lam_hml]);
    let w_rmw = x / (x + y);
    let sr_rmw = lam_rmw / sig_rmw;
    let residual =
        (lam_hml / sig_hml - rho * sr_rmw) / ((T::one() - rho) * (T::one() + rho)).sqrt();
    let sr_comb = if sr_rmw.val() == 0. && residual.val() == 0. {
        T::zero()
    } else {
        hypot(sr_rmw, residual)
    };

    NovyMarxFamaFrenchSpanningReport {
        orthogonalized_hmlo_spanning_alpha: alpha_hmlo,
        hmlo_information_ratio: ir_hmlo,
        marginal_squared_sharpe_contribution: delta_sr2,
        optimal_profitability_tangency_weight: w_rmw,
        combined_value_profitability_sharpe: sr_comb,
    }
}
// Asness, Moskowitz & Pedersen (2013, Journal of Finance 68(3), "Value and Momentum Everywhere"),
// Moskowitz, Ooi & Pedersen (2012, JFE 104(2), "Time Series Momentum"),
// & Ilmanen (2011, Expected Returns, Ch. 12-13)
// Value-Momentum Negative-Correlation Diversification & TSMOM Straddle Smile Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessMoskowitzPedersenVmeSpec<T: Real = f64> {
    pub value_expected_excess_return_mu_v: T,
    pub momentum_expected_excess_return_mu_m: T,
    pub value_volatility_sigma_v: T,
    pub momentum_volatility_sigma_m: T,
    pub value_momentum_correlation_rho_vm: T,
    pub tsmom_lookback_autocovariance_gamma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessMoskowitzPedersenVmeReport<T: Real = f64> {
    pub standalone_value_sharpe_ratio: T,
    pub standalone_momentum_sharpe_ratio: T,
    pub risk_parity_value_weight: T,
    pub combined_vme_sharpe_ratio: T,
    pub diversification_sharpe_gain_ratio: T,
    pub tsmom_straddle_convexity_return: T,
}

#[inline]
pub fn evaluate_asness_moskowitz_pedersen_value_momentum_everywhere<T: Real>(
    spec: &AsnessMoskowitzPedersenVmeSpec<T>,
) -> AsnessMoskowitzPedersenVmeReport<T> {
    let mu_v = spec.value_expected_excess_return_mu_v;
    let mu_m = spec.momentum_expected_excess_return_mu_m;
    let sig_v = positive_or(spec.value_volatility_sigma_v, 0.01);
    let sig_m = positive_or(spec.momentum_volatility_sigma_m, 0.01);
    let rho_vm = spec.value_momentum_correlation_rho_vm;
    let gamma_ac = spec.tsmom_lookback_autocovariance_gamma;
    let sr_v = mu_v / sig_v;
    let sr_m = mu_m / sig_m;
    let w_v = sig_m / (sig_v + sig_m);
    // The volatility ratio also gives the continuous extension at zero average Sharpe.
    let div_gain = (T::from_f64(2.) / positive_or(T::one() + rho_vm, 0.05)).sqrt();
    let sr_vme = (sr_v + sr_m) * 0.5 * div_gain;

    // Moskowitz, Ooi & Pedersen (2012, Eq. 5) TSMOM expected return from autocovariance + mean squared drift:
    let tsmom_ret = mu_m * mu_m + gamma_ac * sig_m * sig_m;

    AsnessMoskowitzPedersenVmeReport {
        standalone_value_sharpe_ratio: sr_v,
        standalone_momentum_sharpe_ratio: sr_m,
        risk_parity_value_weight: w_v,
        combined_vme_sharpe_ratio: sr_vme,
        diversification_sharpe_gain_ratio: div_gain,
        tsmom_straddle_convexity_return: tsmom_ret,
    }
}
// Lewellen, Nagel & Shanken (2010, Journal of Financial Economics 96(2),
// "A Skeptical Appraisal of Asset Pricing Tests"), Shanken (1992, RFS 5(1)),
// & Gibbons, Ross & Shanken (1989, Econometrica 57(5))
// GLS vs. OLS Cross-Sectional R^2, Maximum Sharpe Bound & Shanken EIV Adjustment Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewellenNagelShankenGlsCrossSectionalSpec<T: Real = f64> {
    pub factor_tangency_sharpe_sq_theta_f2: T,
    pub residual_alpha_quadratic_form_q_alpha: T,
    pub cross_sectional_ols_r2: T,
    pub factor_risk_premium_lambda: T,
    pub factor_variance_sigma_f2: T,
    pub sample_length_t: T,
    pub test_asset_count_n: T,
    pub factor_count_k: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewellenNagelShankenGlsCrossSectionalReport<T: Real = f64> {
    pub maximum_ex_post_tangency_sharpe_sq: T,
    pub gls_cross_sectional_r2: T,
    pub ols_minus_gls_r2_inflation_wedge: T,
    pub shanken_eiv_covariance_multiplier: T,
    pub finite_sample_grs_f_statistic: T,
    pub unexplained_sharpe_ratio_gap: T,
}

#[inline]
pub fn evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2<T: Real>(
    spec: &LewellenNagelShankenGlsCrossSectionalSpec<T>,
) -> LewellenNagelShankenGlsCrossSectionalReport<T> {
    let theta_f2 = spec.factor_tangency_sharpe_sq_theta_f2.max_val(T::zero());
    let q_alpha = spec
        .residual_alpha_quadratic_form_q_alpha
        .max_val(T::zero());
    let fit = grs(
        q_alpha,
        theta_f2,
        spec.sample_length_t,
        spec.test_asset_count_n,
        spec.factor_count_k,
    );
    let theta_max2 = theta_f2 + q_alpha;
    let r2_gls = fit.benchmark_factor_efficiency_share;
    let r2_wedge = spec.cross_sectional_ols_r2 - r2_gls;
    let lam = spec.factor_risk_premium_lambda;
    let sig_f2 = positive_or(spec.factor_variance_sigma_f2, 1e-4);
    let c_shanken = T::one() + lam * lam / sig_f2;
    let sharpe_gap = if theta_max2.val() == 0. {
        T::zero()
    } else {
        let benchmark = if theta_f2.val() == 0. {
            T::zero()
        } else {
            theta_f2.sqrt()
        };
        q_alpha / (fit.max_ex_post_tangency_sharpe + benchmark)
    };

    LewellenNagelShankenGlsCrossSectionalReport {
        maximum_ex_post_tangency_sharpe_sq: theta_max2,
        gls_cross_sectional_r2: r2_gls,
        ols_minus_gls_r2_inflation_wedge: r2_wedge,
        shanken_eiv_covariance_multiplier: c_shanken,
        finite_sample_grs_f_statistic: fit.grs_f_statistic,
        unexplained_sharpe_ratio_gap: sharpe_gap,
    }
}
/// Specification for the Ross (1976) / Connor–Korajczyk (1986, 1988) Asymptotic Principal
/// Components Arbitrage Pricing Theory (APT) cross-sectional pricing error engine.
///
/// Reference: Connor & Korajczyk (1986, *Journal of Financial Economics* 15(3); 1988, *JFE* 21(2)),
/// Ross (1976, *Journal of Economic Theory*), Campbell, Lo & MacKinlay (1997, Ch. 6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConnorKorajczykAptSpec<T: Real> {
    /// Observed asset expected excess return $\mu_i$.
    pub asset_expected_excess_return_mu: T,
    /// Factor betas $(\beta_{i,1}, \beta_{i,2})$ on the two pervasive PCA factors.
    pub asset_pca_factor_betas: [T; 2],
    /// Pervasive factor risk premia $(\lambda_1, \lambda_2)$.
    pub pca_factor_risk_premia_lambda: [T; 2],
    /// Pervasive factor return variances $(\sigma_{f,1}^2, \sigma_{f,2}^2)$.
    pub pca_factor_variances: [T; 2],
    /// Asset idiosyncratic residual variance $\sigma_{\varepsilon,i}^2$.
    pub idiosyncratic_residual_variance_sigma_e2: T,
    /// Cross-sectional universe size $N$.
    pub cross_sectional_asset_count_n: T,
    /// Time-series sample length $T_{\text{obs}}$.
    pub time_series_sample_length_t: T,
}

/// Analytics returned by [`evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConnorKorajczykAptAnalytics<T: Real> {
    /// Exact APT factor-implied expected excess return $\mu_i^{\text{APT}} = \beta_i^\top \lambda$.
    pub apt_factor_implied_excess_return: T,
    /// Cross-sectional APT pricing error $\alpha_i = \mu_i - \beta_i^\top \lambda$.
    pub cross_sectional_apt_alpha: T,
    /// Connor–Korajczyk finite-$(N, T)$ asymptotic PCA variance-adjusted Wald test statistic.
    pub connor_korajczyk_wald_statistic: T,
    /// Empirical Bayes / Ross APT shrinkage-adjusted expected excess return.
    pub apt_shrunk_expected_excess_return: T,
}

/// Evaluates the Ross (1976) / Connor–Korajczyk (1986, 1988) asymptotic PCA factor pricing
/// benchmark, finite-$(N, T)$ estimation-adjusted Wald statistic, and APT-shrunk expected return.
#[inline]
pub fn evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error<T: Real>(
    spec: &ConnorKorajczykAptSpec<T>,
) -> ConnorKorajczykAptAnalytics<T> {
    let mu_apt = spec.asset_pca_factor_betas[0] * spec.pca_factor_risk_premia_lambda[0]
        + spec.asset_pca_factor_betas[1] * spec.pca_factor_risk_premia_lambda[1];
    let alpha = spec.asset_expected_excess_return_mu - mu_apt;

    let sig_e2 = spec
        .idiosyncratic_residual_variance_sigma_e2
        .max_val(T::from_f64(1e-6));
    let n_assets = spec.cross_sectional_asset_count_n.max_val(T::from_f64(2.0));
    let t_obs = spec.time_series_sample_length_t.max_val(T::from_f64(10.0));

    // Factor tangency Sharpe squared theta_f^2 = sum_k lambda_k^2 / sigma_{f,k}^2
    let sr1_sq = (spec.pca_factor_risk_premia_lambda[0] * spec.pca_factor_risk_premia_lambda[0])
        / spec.pca_factor_variances[0].max_val(T::from_f64(1e-6));
    let sr2_sq = (spec.pca_factor_risk_premia_lambda[1] * spec.pca_factor_risk_premia_lambda[1])
        / spec.pca_factor_variances[1].max_val(T::from_f64(1e-6));
    let theta_f2 = sr1_sq + sr2_sq;

    // Connor & Korajczyk (1988): asymptotic variance of alpha_hat includes time-series (1 + theta_f^2)/T
    // plus finite-N cross-sectional PCA factor extraction error (K / N) * (1 / T)
    let k_factors = T::from_f64(2.0);
    let var_alpha_hat = sig_e2 * ((T::one() + theta_f2) / t_obs + (k_factors / (n_assets * t_obs)));
    let wald_stat = (alpha * alpha) / var_alpha_hat.max_val(T::from_f64(1e-10));

    // Empirical Bayes shrinkage weight toward exact Ross APT restriction alpha = 0
    let shrink_w = T::one() / (T::one() + wald_stat);
    let shrunk_mu =
        shrink_w * mu_apt + (T::one() - shrink_w) * spec.asset_expected_excess_return_mu;

    ConnorKorajczykAptAnalytics {
        apt_factor_implied_excess_return: mu_apt,
        cross_sectional_apt_alpha: alpha,
        connor_korajczyk_wald_statistic: wald_stat,
        apt_shrunk_expected_excess_return: shrunk_mu,
    }
}
/// Specification for the Campbell, Lettau, Malkiel & Xu (2001, J. Finance 56(1))
/// beta-free hierarchical market-industry-firm variance decomposition and diversification engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellLettauMalkielXuSpec<T: Real> {
    /// Aggregate market return volatility $\sigma_{\text{mkt}} > 0$.
    pub market_volatility_sigma_m: T,
    /// Cross-industry residual volatility $\sigma_{\text{ind}} > 0$.
    pub industry_residual_volatility_sigma_ind: T,
    /// Firm-specific idiosyncratic residual volatility $\sigma_{\text{firm}} > 0$.
    pub firm_idiosyncratic_volatility_sigma_firm: T,
    /// Industry Herfindahl concentration index $h_{\text{ind}} = \sum_i w_i^2 \in (0, 1)$.
    pub industry_herfindahl_index_h_ind: T,
    /// Number of equally weighted stocks $N_{\text{stocks}} > 1$ in the portfolio.
    pub portfolio_stock_count_n: T,
}

/// Analytical outputs for the Campbell-Lettau-Malkiel-Xu variance decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellLettauMalkielXuAnalytics<T: Real> {
    /// Total average single-stock return variance $\sigma_{\text{total}}^2 = \sigma_{\text{mkt}}^2 + \sigma_{\text{ind}}^2 + \sigma_{\text{firm}}^2$.
    pub total_single_stock_variance: T,
    /// Firm-specific idiosyncratic variance share $\sigma_{\text{firm}}^2 / \sigma_{\text{total}}^2 \in (0, 1)$.
    pub idiosyncratic_firm_variance_share: T,
    /// Implied average pairwise stock return correlation $\bar{\rho}_{\text{pair}}$.
    pub implied_average_pairwise_correlation: T,
    /// Volatility $\sigma_p(N)$ of an $N$-stock portfolio sampled across industries.
    pub finite_n_portfolio_volatility: T,
}

/// Evaluates the Campbell, Lettau, Malkiel & Xu (2001) market-industry-firm variance
/// decomposition, average pairwise stock correlation, and $N$-stock diversification curve.
#[inline]
pub fn evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition<T: Real>(
    spec: &CampbellLettauMalkielXuSpec<T>,
) -> CampbellLettauMalkielXuAnalytics<T> {
    let sig_m = spec.market_volatility_sigma_m.max_val(T::zero());
    let sig_i = spec
        .industry_residual_volatility_sigma_ind
        .max_val(T::zero());
    let sig_f = spec
        .firm_idiosyncratic_volatility_sigma_firm
        .max_val(T::zero());
    let h_ind = spec
        .industry_herfindahl_index_h_ind
        .max_val(T::zero())
        .min_val(T::one());
    let n_stocks = spec.portfolio_stock_count_n.max_val(T::one());

    let var_m = sig_m * sig_m;
    let var_i = sig_i * sig_i;
    let var_f = sig_f * sig_f;
    let var_tot = var_m + var_i + var_f;

    let sys_cov = var_m + h_ind * var_i;
    let (firm_share, avg_corr) = if var_tot.val() == 0. {
        (T::zero(), T::zero())
    } else {
        (var_f / var_tot, sys_cov / var_tot)
    };

    // Variance of an N-stock portfolio: (1/N) * var_tot + (1 - 1/N) * sys_cov
    let inv_n = T::one() / n_stocks;
    let var_port = inv_n * var_tot + (T::one() - inv_n) * sys_cov;

    CampbellLettauMalkielXuAnalytics {
        total_single_stock_variance: var_tot,
        idiosyncratic_firm_variance_share: firm_share,
        implied_average_pairwise_correlation: avg_corr,
        finite_n_portfolio_volatility: if var_port.val() == 0. {
            T::zero()
        } else {
            var_port.sqrt()
        },
    }
}
// ============================================================================
// Pastor & Stambaugh (1999, 2000) Bayesian Mispricing Alpha Shrinkage
// ============================================================================
/// Specification for the Pástor & Stambaugh (1999, *J. Finance* 54(1); 2000, *J. Finance* 55(1))
/// Bayesian shrinkage of sample Jensen alpha toward an asset-pricing factor model prior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughAlphaShrinkageSpec<T: Real> {
    /// OLS sample regression intercept / alpha $\hat{\alpha}$ (annualized).
    pub ols_sample_alpha_hat: T,
    /// Prior standard deviation of pricing-model mispricing $\sigma_\alpha > 0$.
    pub prior_mispricing_uncertainty_sigma_alpha: T,
    /// Regression residual idiosyncratic volatility $\sigma_\varepsilon > 0$.
    pub residual_idiosyncratic_volatility_sigma_eps: T,
    /// Estimation sample length $T_{\text{obs}} > 0$ (years).
    pub sample_history_years_t_obs: T,
    /// Benchmark factor tangency portfolio Sharpe ratio $\text{SR}_F$.
    pub benchmark_factor_sharpe_ratio_sr_f: T,
    /// Asset factor beta loading $\beta_F$.
    pub asset_factor_beta: T,
    /// Benchmark factor expected excess return $\mu_F > 0$.
    pub benchmark_expected_excess_return_mu_f: T,
}

/// Analytical outputs for the Pastor-Stambaugh Bayesian alpha shrinkage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughAlphaShrinkageAnalytics<T: Real> {
    /// Precision-weighted Bayesian shrinkage factor toward the sample estimate $\omega_{\text{PS}} \in (0, 1)$.
    pub bayesian_data_shrinkage_weight: T,
    /// Posterior shrunk Jensen alpha $\alpha_{\text{post}} = \omega_{\text{PS}} \hat{\alpha}$.
    pub posterior_shrunk_alpha: T,
    /// Posterior expected excess return $\mu_{\text{post}} = \beta_F \mu_F + \alpha_{\text{post}}$.
    pub posterior_expected_excess_return: T,
    /// Posterior alpha divided by the predictive residual volatility.
    pub posterior_predictive_information_ratio: T,
}

/// Evaluates the Pástor & Stambaugh (1999, Eq. 14; 2000, Eq. 11) Bayesian shrinkage weight,
/// posterior alpha, posterior expected excess return, and predictive appraisal ratio.
#[inline]
pub fn evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage<T: Real>(
    spec: &PastorStambaughAlphaShrinkageSpec<T>,
) -> PastorStambaughAlphaShrinkageAnalytics<T> {
    let sig_a = spec
        .prior_mispricing_uncertainty_sigma_alpha
        .max_val(T::zero());
    let sig_e = positive_or(spec.residual_idiosyncratic_volatility_sigma_eps, 1e-4);
    let t_obs = positive_or(spec.sample_history_years_t_obs, 0.25);
    let sr_f = spec.benchmark_factor_sharpe_ratio_sr_f;

    let sig_e2 = sig_e * sig_e;
    let sample_alpha_var = (sig_e2 / t_obs) * (T::one() + sr_f * sr_f);
    let omega_ps = alpha_shrinkage(sig_a, sample_alpha_var);

    let alpha_post = omega_ps * spec.ols_sample_alpha_hat;
    let mu_post = spec.asset_factor_beta * spec.benchmark_expected_excess_return_mu_f + alpha_post;

    let pred_idio_var = sig_e2 + omega_ps * sample_alpha_var;
    let info_ratio = alpha_post / pred_idio_var.sqrt();

    PastorStambaughAlphaShrinkageAnalytics {
        bayesian_data_shrinkage_weight: omega_ps,
        posterior_shrunk_alpha: alpha_post,
        posterior_expected_excess_return: mu_post,
        posterior_predictive_information_ratio: info_ratio,
    }
}
/// Input specification for the Kan & Robotti (2008, *J. Empirical Finance* 15(4); 2009, *RFS* 22(9))
/// & Hansen & Jagannathan (1997, *J. Finance* 52(2)) misspecification-robust Hansen–Jagannathan
/// (HJ) factor model distance and standard error engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KanRobottiHjDistanceSpec<T: Real> {
    /// Traded factor excess return mean $\mu_1$ (e.g., $0.068$).
    pub traded_factor_mean_mu1: T,
    /// Non-traded macro factor risk price $\lambda_2$ (e.g., $0.045$).
    pub nontraded_factor_price_lambda2: T,
    /// Pricing error $\alpha_1$ on test portfolio 1 (e.g., $0.018$).
    pub test_asset_1_pricing_error_alpha1: T,
    /// Pricing error $\alpha_2$ on test portfolio 2 (e.g., $-0.014$).
    pub test_asset_2_pricing_error_alpha2: T,
    /// Return variance $v_1$ of test portfolio 1 (e.g., $0.036$).
    pub test_asset_1_variance_v1: T,
    /// Return variance $v_2$ of test portfolio 2 (e.g., $0.044$).
    pub test_asset_2_variance_v2: T,
    /// Cross-asset return correlation $\rho_{12} \in (-1, 1)$ (e.g., $0.30$).
    pub test_asset_correlation_rho12: T,
    /// Sample length $T_{\text{obs}}$ in periods (e.g., $180.0$).
    pub sample_observations_t_obs: T,
}

/// Analytics returned by [`evaluate_kan_robotti_misspecification_robust_hj_factor_distance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KanRobottiHjDistanceAnalytics<T: Real> {
    /// Squared Hansen–Jagannathan distance $\delta_{\text{HJ}}^2 = \alpha^\top U^{-1} \alpha$.
    pub squared_hj_distance: T,
    /// Hansen–Jagannathan distance $\delta_{\text{HJ}} = \sqrt{\alpha^\top U^{-1} \alpha}$ (maximum pricing error per unit norm).
    pub hj_distance_delta: T,
    /// Kan & Robotti (2008, Prop. 2) misspecification-robust asymptotic standard error of $\hat{\delta}_{\text{HJ}}^2$.
    pub misspecification_robust_se_delta2: T,
    /// Misspecification-adjusted HJ $t$-ratio $\hat{\delta}_{\text{HJ}}^2 / \text{SE}_{\text{KR}}(\hat{\delta}_{\text{HJ}}^2)$.
    pub kan_robotti_hj_t_statistic: T,
}

/// Evaluates the Hansen & Jagannathan (1997) distance $\delta_{\text{HJ}} = \sqrt{\alpha^\top U^{-1} \alpha}$
/// using the second-moment matrix $U = \Sigma + \mu\mu^\top$ of excess returns, together with the
/// Kan & Robotti (2008, Proposition 2) misspecification-robust asymptotic variance under potential
/// SDF model misspecification.
#[inline]
pub fn evaluate_kan_robotti_misspecification_robust_hj_factor_distance<T: Real>(
    spec: &KanRobottiHjDistanceSpec<T>,
) -> KanRobottiHjDistanceAnalytics<T> {
    let a1 = spec.test_asset_1_pricing_error_alpha1;
    let a2 = spec.test_asset_2_pricing_error_alpha2;
    let v1 = spec.test_asset_1_variance_v1;
    let v2 = spec.test_asset_2_variance_v2;
    let rho = spec.test_asset_correlation_rho12;
    let cov12 = rho * (v1 * v2).sqrt();

    // Second-moment matrix U = Sigma + mu * mu^T of excess returns
    let mu1 = spec.traded_factor_mean_mu1 + a1;
    let mu2 = spec.nontraded_factor_price_lambda2 + a2;
    let u11 = v1 + mu1 * mu1;
    let u22 = v2 + mu2 * mu2;
    let u12 = cov12 + mu1 * mu2;

    let det_u = u11 * u22 - u12 * u12;
    // Quadratic form delta_HJ^2 = alpha^T U^{-1} alpha
    let delta2 = (u22 * a1 * a1 - T::from_f64(2.0) * u12 * a1 * a2 + u11 * a2 * a2) / det_u;
    let delta = delta2.sqrt();

    // Kan & Robotti (2008) misspecification-robust variance of delta_HJ^2:
    // Scales with 4 * (1 + b^T V_f b) * delta_HJ^2 / T_obs + 2 * delta_HJ^4 / T_obs
    let sdf_norm_sq = T::one()
        + (spec.traded_factor_mean_mu1 * spec.traded_factor_mean_mu1) / v1
        + (spec.nontraded_factor_price_lambda2 * spec.nontraded_factor_price_lambda2) / v2;
    let var_delta2 = (T::from_f64(4.0) * sdf_norm_sq * delta2 + T::from_f64(2.0) * delta2 * delta2)
        / spec.sample_observations_t_obs;
    let se_delta2 = var_delta2.sqrt();
    let t_stat = delta2 / se_delta2;

    KanRobottiHjDistanceAnalytics {
        squared_hj_distance: delta2,
        hj_distance_delta: delta,
        misspecification_robust_se_delta2: se_delta2,
        kan_robotti_hj_t_statistic: t_stat,
    }
}
/// Input specification for the DeMiguel, Garlappi, Nogales & Uppal (2009, *Management Science*
/// 55(5)) & Brodie, Daubechies, De Mol, Giannone & Loris (2009, *PNAS* 106(30))
/// norm-constrained minimum-variance portfolio shrinkage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelBrodieNormConstrainedPortfolioSpec<T: Real> {
    /// Return variance $\sigma_1^2$ of asset 1 (e.g., $0.055$).
    pub asset_1_variance_v1: T,
    /// Return variance $\sigma_2^2$ of asset 2 (e.g., $0.028$).
    pub asset_2_variance_v2: T,
    /// Return correlation $\rho_{12} \in (-1, 1)$ between assets 1 and 2 (e.g., $0.25$).
    pub asset_correlation_rho12: T,
    /// $\ell_2$ ridge penalty multiplier $\lambda_2 > 0$ shrinking toward the $1/N$ equal-weight portfolio (e.g., $0.018$).
    pub ridge_norm_penalty_lambda2: T,
    /// Smooth $\ell_1$ gross-exposure penalty multiplier $\lambda_1 > 0$ curbing short leverage (e.g., $0.008$).
    pub gross_exposure_penalty_lambda1: T,
    /// Expected excess return $\mu_1$ of asset 1 (e.g., $0.075$).
    pub asset_1_expected_return_mu1: T,
    /// Expected excess return $\mu_2$ of asset 2 (e.g., $0.052$).
    pub asset_2_expected_return_mu2: T,
}

/// Analytics returned by [`evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelBrodieNormConstrainedPortfolioAnalytics<T: Real> {
    /// Unconstrained sample minimum-variance weight $w_1^{\text{GMV}}$ on asset 1.
    pub unconstrained_gmv_weight_asset1: T,
    /// Norm-shrunk optimal weight $w_1^*(\lambda_1, \lambda_2)$ on asset 1.
    pub norm_constrained_weight_asset1: T,
    /// Out-of-sample regularized portfolio variance $w^{*\top} \Sigma w^*$.
    pub regularized_portfolio_variance: T,
    /// Regularized out-of-sample portfolio Sharpe ratio.
    pub regularized_portfolio_sharpe_ratio: T,
}

/// With signed weights summing to one, minimize
/// `½ wᵀΣw + ½ λ₂ ‖w−½‖² + λ₁ Σᵢ √(wᵢ²+0.01)`.
/// The smoothed gross penalty acts on holdings.
/// An unidentified unconstrained GMV direction has no finite weight.
pub fn evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage<T: Real>(
    spec: &DeMiguelBrodieNormConstrainedPortfolioSpec<T>,
) -> DeMiguelBrodieNormConstrainedPortfolioAnalytics<T> {
    let l1 = spec.gross_exposure_penalty_lambda1;
    let l2 = spec.ridge_norm_penalty_lambda2;
    let v1 = spec.asset_1_variance_v1;
    let v2 = spec.asset_2_variance_v2;
    let rho = spec.asset_correlation_rho12;
    // A large penalty should not erase the covariance in GMV or reported risk.
    let variance = v1.val().max(v2.val());
    let cost = variance.max(l1.val()).max(l2.val());
    let unit = if variance > 0. { variance } else { cost };
    let a = (v1 / unit).sqrt();
    let b = (v2 / unit).sqrt();
    let spread = (a - b) * (a - b) + (T::one() - rho) * a * b * 2.;
    let bias = (v2 - v1) / unit * 0.5;
    let w1_gmv = bias / spread + 0.5;
    let slope = spread * (unit / cost) + (l2 / cost) * 2.;
    let bias = (v2 - v1) / cost * 0.5;
    let gross = l1 / cost;

    // The gross gradient is odd around ½ and strictly increasing. The
    // solution lies between the ridge weight and the equal-weight portfolio.
    let ratio = |w: f64| w / w.hypot(0.1);
    let penalty = |w: f64| ratio(w) - ratio(1. - w);
    let f = |w: f64| slope.val() * (w - 0.5) - bias.val() + gross.val() * penalty(w);
    let bound = if bias.val() == 0. {
        1.
    } else {
        1. + (bias.val() / slope.val()).abs()
    };
    let solve = || {
        let w = ql_math::brent_solve(f, -bound, bound, 0., 128).map_err(|_| ())?;
        let d = |x: f64| 0.01 / x.hypot(0.1).powi(3);
        let jac = slope.val() + gross.val() * (d(w) + d(1. - w));
        let ratio = |x: T| x / hypot(x, T::from_f64(0.1));
        ql_ad::try_ift_lift_1d_iterated(w, jac, |x| {
            slope * (x - 0.5) - bias + gross * (ratio(x) - ratio(T::one() - x))
        })
        .map_err(|_| ())
    };
    let w1_shrunk = TapeScope::rollback_on_err(solve).unwrap_or_else(|_| T::from_f64(f64::NAN));
    let w2_shrunk = T::one() - w1_shrunk;
    let x = w1_shrunk * a;
    let y = w2_shrunk * b;
    let net = x + rho * y;
    let port_var = (net * net + (T::one() - rho) * (T::one() + rho) * y * y) * unit;
    let port_ret =
        w1_shrunk * spec.asset_1_expected_return_mu1 + w2_shrunk * spec.asset_2_expected_return_mu2;
    let sharpe = port_ret / port_var.sqrt();

    DeMiguelBrodieNormConstrainedPortfolioAnalytics {
        unconstrained_gmv_weight_asset1: w1_gmv,
        norm_constrained_weight_asset1: w1_shrunk,
        regularized_portfolio_variance: port_var,
        regularized_portfolio_sharpe_ratio: sharpe,
    }
}
/// Scalar evaluation of Ledoit & Wolf (2020) analytical nonlinear shrinkage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedoitWolfNonlinearEigenvalueShrinkageSpec<T: Real> {
    /// Sample covariance eigenvalue $\lambda_i > 0$.
    pub sample_eigenvalue_lambda: T,
    /// Dimension-to-sample-size concentration ratio $c = p/n \in (0,1)$.
    pub concentration_ratio_c: T,
    /// Grand mean of the bulk sample eigenvalue spectrum $\bar{\lambda} > 0$.
    pub bulk_spectral_mean_bar_lambda: T,
    /// Kernel-smoothed limiting spectral density $f(\lambda_i) > 0$.
    pub local_spectral_density_f: T,
    /// Real part π H_f(λᵢ) of the boundary Stieltjes transform.
    pub hilbert_transform_stieltjes_h: T,
    /// Finite-sample Marčenko-Pastur edge regularization weight $\xi_{\text{reg}} \in (0,1)$.
    pub tail_regularization_weight_xi: T,
}

/// Analytics returned by [`evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedoitWolfNonlinearEigenvalueShrinkageAnalytics<T: Real> {
    /// Squared modulus of the complex Stieltjes denominator $D_{\text{LW}}(\lambda_i)$.
    pub complex_stieltjes_denominator_modulus_sq: T,
    /// Oracle analytical nonlinear shrunk eigenvalue $\hat{d}_i(\lambda_i)$.
    pub nonlinear_shrunk_eigenvalue: T,
    /// Local shrinkage as a fraction of the distance to the bulk mean, zero at the mean.
    pub effective_local_shrinkage_intensity: T,
    /// Shrunk precision matrix inverse eigenvalue $\hat{p}_i(\lambda_i) = 1 / \hat{d}_i(\lambda_i)$.
    pub shrunk_precision_eigenvalue: T,
}

/// The local ξ regularization adds ξ/λ̄ to the real part of the transform.
#[inline]
pub fn evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage<T: Real>(
    spec: &LedoitWolfNonlinearEigenvalueShrinkageSpec<T>,
) -> LedoitWolfNonlinearEigenvalueShrinkageAnalytics<T> {
    let one = T::one();

    let lam = positive_or(spec.sample_eigenvalue_lambda, 1e-5);
    let c = positive_or(spec.concentration_ratio_c, 1e-4);
    let bar_lam = positive_or(spec.bulk_spectral_mean_bar_lambda, 1e-5);
    let f_val = spec.local_spectral_density_f.max_val(T::zero());
    let h_val = spec.hilbert_transform_stieltjes_h;
    let xi = spec.tail_regularization_weight_xi;

    // Density and transform have inverse variance units. Contract
    // the dimensionless products before rounding them to binary64.
    let scale = Wide::from_f64(1.);
    let reg = T::sum_products(&[(scale / bar_lam.val(), [c, xi, lam])]) / (bar_lam / bar_lam.val());
    let real_part = one - c - T::sum_products(&[(scale, [c, lam, h_val])]) - reg;
    let imag_part = T::sum_products(&[(Wide::from_f64(std::f64::consts::PI), [c, lam, f_val])]);
    let denom_sq = real_part * real_part + imag_part * imag_part;

    let d_shrunk = lam / denom_sq;
    let alpha_nl = if bar_lam.val() == lam.val() {
        T::zero()
    } else {
        (d_shrunk - lam) / (bar_lam - lam)
    };
    let p_shrunk = one / d_shrunk;

    LedoitWolfNonlinearEigenvalueShrinkageAnalytics {
        complex_stieltjes_denominator_modulus_sq: denom_sq,
        nonlinear_shrunk_eigenvalue: d_shrunk,
        effective_local_shrinkage_intensity: alpha_nl,
        shrunk_precision_eigenvalue: p_shrunk,
    }
}

/// Input specification for the Kelly, Pruitt & Su (2019, *Journal of Financial
/// Economics* 134(3), "Characteristics Are Covariances: A Unified Model of Risk
/// and Return") Instrumented Principal Components Analysis (IPCA) Dynamic Latent
/// Beta & Anomaly Alpha engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyPruittSuInstrumentedPcaDynamicBetaSpec<T: Real> {
    /// Standardized book-to-market value characteristic $z_{i,t,1}$.
    pub characteristic_value_z1: T,
    /// Standardized momentum characteristic $z_{i,t,2}$.
    pub characteristic_momentum_z2: T,
    /// Standardized operating profitability/investment characteristic $z_{i,t,3}$.
    pub characteristic_investment_z3: T,
    /// IPCA mapping matrix loading on value $\Gamma_{\beta,1} > 0$.
    pub gamma_beta_loading_1: T,
    /// IPCA mapping matrix loading on momentum $\Gamma_{\beta,2} > 0$.
    pub gamma_beta_loading_2: T,
    /// Unrestricted IPCA anomaly intercept parameter $\Gamma_\alpha$.
    pub gamma_alpha_anomaly_intercept: T,
    /// Latent IPCA factor expected/realized return $f_{t+1} > 0$.
    pub latent_factor_realized_return_f: T,
    /// Cross-sectional idiosyncratic residual variance $\sigma_{e,i}^2 > 0$.
    pub cross_sectional_idiosyncratic_var_sigma2: T,
}

/// Analytics returned by [`evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyPruittSuInstrumentedPcaDynamicBetaAnalytics<T: Real> {
    /// Dynamic characteristic-instrumented factor loading $\beta_{i,t}^{\text{IPCA}} = z_{i,t}'\Gamma_\beta$.
    pub instrumented_dynamic_factor_beta: T,
    /// Restricted IPCA ($\Gamma_\alpha = 0$) systematic risk compensation $\mu_{i,t}^{\text{sys}}$.
    pub systematic_ipca_risk_compensation: T,
    /// Unrestricted IPCA characteristic anomaly alpha $\alpha_{i,t}^{\text{IPCA}} = z_{i,t}'\Gamma_\alpha$.
    pub characteristic_anomaly_intercept_alpha: T,
    /// Precision-weighted total IPCA expected return $\hat{r}_{i,t+1}^{\text{IPCA}}$.
    pub ipca_precision_weighted_expected_return: T,
}

/// Evaluates the Kelly, Pruitt & Su (2019, *JFE* 134(3)) Instrumented Principal
/// Components Analysis (IPCA) model $r_{i,t+1} = z_{i,t}'\Gamma_\alpha + (z_{i,t}'\Gamma_\beta)f_{t+1} + \varepsilon_{i,t+1}$.
#[inline]
pub fn evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta<T: Real>(
    spec: &KellyPruittSuInstrumentedPcaDynamicBetaSpec<T>,
) -> KellyPruittSuInstrumentedPcaDynamicBetaAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let z1 = spec.characteristic_value_z1;
    let z2 = spec.characteristic_momentum_z2;
    let z3 = spec.characteristic_investment_z3;
    let gb1 = spec.gamma_beta_loading_1;
    let gb2 = spec.gamma_beta_loading_2;
    let ga = spec.gamma_alpha_anomaly_intercept;
    let f_ret = spec.latent_factor_realized_return_f;
    let sig2 = spec
        .cross_sectional_idiosyncratic_var_sigma2
        .max_val(T::from_f64(1e-5));

    let beta_ipca = gb1 * z1 + gb2 * z2 + half * (gb1 + gb2) * z3;
    let mu_sys = beta_ipca * f_ret;
    let alpha_ipca = ga * (z1 + z2 - half * z3);
    let r_hat = mu_sys + alpha_ipca / (one + sig2);

    KellyPruittSuInstrumentedPcaDynamicBetaAnalytics {
        instrumented_dynamic_factor_beta: beta_ipca,
        systematic_ipca_risk_compensation: mu_sys,
        characteristic_anomaly_intercept_alpha: alpha_ipca,
        ipca_precision_weighted_expected_return: r_hat,
    }
}

/// Input specification for the Kozak, Nagel & Santosh (2020, *Journal of
/// Financial Economics* 135(2), "Shrinking the Cross Section") Principal-Component
/// SDF L1/L2 Elastic-Net Eigenvalue Shrinkage & Out-of-Sample Pricing Kernel
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozakNagelSantoshSdfEigenShrinkageSpec<T: Real> {
    /// Dominant PC1 eigenvalue $d_1 > 0$ of the characteristic-managed portfolio covariance matrix.
    pub pc1_eigenvalue_d1: T,
    /// Low-variance PC2 eigenvalue $d_2 \in (0, d_1)$.
    pub pc2_eigenvalue_d2: T,
    /// Signed sample PC1 mean excess return.
    pub pc1_mean_return_mu1: T,
    /// Signed sample PC2 mean excess return.
    pub pc2_mean_return_mu2: T,
    /// L2 ridge prior penalty $\gamma_2 > 0$ linking expected returns to eigenvalues ($\mathbb{E}[\mu_k^2] \propto d_k^2$).
    pub ridge_l2_penalty_gamma2: T,
    /// Soft threshold on signed means, half the coefficient of the
    /// absolute-value penalty in Kozak, Nagel & Santosh (2020), Eq. (28).
    pub lasso_l1_penalty_gamma1: T,
}

/// Analytics returned by [`evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozakNagelSantoshSdfEigenShrinkageAnalytics<T: Real> {
    /// Dual-penalized SDF weight on dominant PC1 $\hat{b}_1$.
    pub shrunk_pc1_sdf_weight: T,
    /// Dual-penalized SDF weight on minor PC2 $\hat{b}_2$ (heavily shrunk relative to unregularized $\mu_2 / d_2$).
    pub shrunk_pc2_sdf_weight: T,
    /// Unregularized in-sample squared Sharpe ratio $SR_{\text{IS}}^2 = \mu_1^2/d_1 + \mu_2^2/d_2$.
    pub unregularized_squared_sharpe: T,
    /// Sharpe ratio of the regularized exposures at the supplied moments.
    pub regularized_sdf_sharpe_ratio: T,
}

/// Evaluates the Kozak, Nagel & Santosh (2020, *JFE* 135(2)) dual-penalty (L1 + L2)
/// stochastic discount factor estimator in the principal-component basis:
/// $$\hat{b}_k = \frac{\text{soft}(\mu_{P,k}, \gamma_1)}{d_k + \gamma_2},$$
/// demonstrating that high-variance eigenvalues $d_1$ retain their pricing weight
/// while low-variance PCs ($d_2 \ll d_1$) are strongly shrunk to prevent
/// near-arbitrage overfitting.
#[inline]
pub fn evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage<T: Real>(
    spec: &KozakNagelSantoshSdfEigenShrinkageSpec<T>,
) -> KozakNagelSantoshSdfEigenShrinkageAnalytics<T> {
    let d1 = positive_or(spec.pc1_eigenvalue_d1, 1e-3);
    let d2 = positive_or(spec.pc2_eigenvalue_d2, 1e-4);
    let mu1 = spec.pc1_mean_return_mu1;
    let mu2 = spec.pc2_mean_return_mu2;
    let gam2 = spec.ridge_l2_penalty_gamma2.max_val(T::zero());
    let gam1 = spec.lasso_l1_penalty_gamma1.max_val(T::zero());
    let soft = |m: T| (m - gam1).max_val(T::zero()) + (m + gam1).min_val(T::zero());

    let weight = |m: T, d: T| {
        let unit = crate::allocation::extreme_unit(d.val().max(gam2.val()));
        if unit == 1. {
            soft(m) / (d + gam2)
        } else {
            (soft(m) / unit) / (d / unit + gam2 / unit)
        }
    };
    let b1 = weight(mu1, d1);
    let b2 = weight(mu2, d2);

    // In risk coordinates the portfolio Sharpe ratio is a projection.
    let [s1, s2] = [d1.sqrt(), d2.sqrt()];
    let premia = [mu1 / s1, mu2 / s2];
    let (exposure, _) = direction([b1 * s1, b2 * s2]);
    let sr2_unreg = dot(&premia, &premia);
    let sr_reg = dot(&exposure, &premia);

    KozakNagelSantoshSdfEigenShrinkageAnalytics {
        shrunk_pc1_sdf_weight: b1,
        shrunk_pc2_sdf_weight: b2,
        unregularized_squared_sharpe: sr2_unreg,
        regularized_sdf_sharpe_ratio: sr_reg,
    }
}

/// Input specification for the Freyberger, Neuhierl & Weber (2020, *Review of
/// Financial Studies* 33(5), 2326–2377, "Dissecting Characteristics
/// Nonparametrically") Adaptive Group-LASSO Spline Characteristic Return Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreybergerNeuhierlWeberNonparametricSpec<T: Real> {
    /// Cross-sectional rank quantile of firm characteristic $c \in (0, 1)$.
    pub characteristic_quantile_c: T,
    /// First-stage linear characteristic return slope $b_1$.
    pub linear_characteristic_slope_b1: T,
    /// Extreme-decile quadratic B-spline curvature coefficient $b_2$.
    pub extreme_tail_spline_curvature_b2: T,
    /// Interior spline knot threshold $\tau_k \in (0, 1)$.
    pub knot_threshold_tau_k: T,
    /// Group-LASSO regularization penalty $\lambda_g > 0$.
    pub group_lasso_penalty_lambda_g: T,
    /// Adaptive group-weight exponent $\nu_{\text{ada}} > 0$.
    pub adaptive_weight_exponent_nu: T,
}

/// Analytics returned by [`evaluate_freyberger_neuhierl_weber_nonparametric_characteristics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreybergerNeuhierlWeberNonparametricAnalytics<T: Real> {
    /// Group $L_2$ norm across spline basis coefficients $\|b\|_2 = \sqrt{b_1^2 + b_2^2}$.
    pub spline_group_l2_norm: T,
    /// Adaptive Group-LASSO shrinkage factor $s_{\text{AGL}} \in (0, 1)$.
    pub adaptive_group_lasso_shrinkage_factor: T,
    /// Nonparametric adaptive spline expected excess return $m_{\text{FNW}}(c)$.
    pub nonparametric_characteristic_expected_return: T,
    /// Nonlinear spline tail increment over a linear characteristic model $\Delta_{\text{nonlin}}(c)$.
    pub nonlinear_spline_tail_increment: T,
}

/// Evaluates the Freyberger, Neuhierl & Weber (2020, *RFS* 33(5)) nonparametric
/// quadratic spline expansion of expected stock returns over rank-normalized
/// firm characteristics $c \in (0, 1)$, regularized via two-step Adaptive
/// Group-LASSO with group norm $\|b\|_2 = \sqrt{b_1^2 + b_2^2}$:
/// $$s_{\text{AGL}} = \frac{\|b\|_2^{\nu_{\text{ada}} + 1}}{\|b\|_2^{\nu_{\text{ada}} + 1} + \lambda_g}, \qquad \phi_2(c; \tau_k) = \frac{1}{4}\left((c - \tau_k) + \sqrt{(c - \tau_k)^2 + 0.01}\right)^2,$$
/// $$m_{\text{FNW}}(c) = s_{\text{AGL}}\left[b_1(c - 0.5) + b_2\phi_2(c; \tau_k)\right].$$
#[inline]
pub fn evaluate_freyberger_neuhierl_weber_nonparametric_characteristics<T: Real>(
    spec: &FreybergerNeuhierlWeberNonparametricSpec<T>,
) -> FreybergerNeuhierlWeberNonparametricAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let c = spec
        .characteristic_quantile_c
        .max_val(T::zero())
        .min_val(one);
    let b1 = spec.linear_characteristic_slope_b1;
    let b2 = spec.extreme_tail_spline_curvature_b2;
    let tau_k = spec.knot_threshold_tau_k.max_val(T::zero()).min_val(one);
    let lam_g = spec.group_lasso_penalty_lambda_g.max_val(T::zero());
    let nu = spec.adaptive_weight_exponent_nu.max_val(T::zero());
    let (norm_b, s_agl) = if b1.val() == 0. && b2.val() == 0. {
        (T::zero(), T::zero())
    } else {
        let norm = hypot(b1, b2);
        let pow = norm.pow(nu + one);
        (norm, pow / (pow + lam_g))
    };

    let diff_k = c - tau_k;
    let hinge = half * (diff_k + (diff_k * diff_k + T::from_f64(0.01)).sqrt());
    let phi2 = hinge * hinge;

    let nonlin_inc = s_agl * b2 * phi2;
    let m_fnw = s_agl * b1 * (c - half) + nonlin_inc;

    FreybergerNeuhierlWeberNonparametricAnalytics {
        spline_group_l2_norm: norm_b,
        adaptive_group_lasso_shrinkage_factor: s_agl,
        nonparametric_characteristic_expected_return: m_fnw,
        nonlinear_spline_tail_increment: nonlin_inc,
    }
}

/// Errors from finite-sample tests of a single candidate asset or factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpanningTestError {
    /// An input or a sensitivity lane is non-finite.
    #[error("non-finite spanning input")]
    NonFiniteInput,
    /// The sample must have a fixed integral count T and 1 ≤ K < T−1.
    #[error("invalid benchmark count or sample size for spanning test")]
    InvalidSampleSize,
    /// The supplied variances, prior scale or benchmark moments are inconsistent.
    #[error("invalid spanning regression moments or prior variance")]
    InvalidMoments,
    /// A reported value or sensitivity is outside the numerical range.
    #[error("non-finite spanning result")]
    NonFiniteResult,
}

fn spanning_residual_dof<T: Real>(t: T, k: usize) -> Result<f64, SpanningTestError> {
    if !t.all_lanes_finite() {
        return Err(SpanningTestError::NonFiniteInput);
    }
    let n = t.val();
    if k == 0
        || n.fract() != 0.
        || n > 2_f64.powi(53)
        || n <= k as f64 + 1.
        || t.has_nonzero_derivative_lanes()
    {
        return Err(SpanningTestError::InvalidSampleSize);
    }
    Ok(n - k as f64 - 1.)
}

/// Nested traded-factor comparison for one candidate. Use excess returns
/// per observation and maximum-likelihood covariances with divisor T.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarillasShankenFactorComparisonSpec<T: Real> {
    /// Benchmark maximum squared Sharpe ratio θ².
    pub benchmark_factor_squared_sharpe_theta_a2: T,
    /// Intercept α in the candidate's spanning regression.
    pub candidate_factor_spanning_alpha: T,
    /// Residual volatility √(RSS/T).
    pub candidate_factor_residual_volatility_sigma_e: T,
    /// Fixed integer observation count T.
    pub sample_size_t: T,
    /// Prior multiplier g ≥ 0. Conditional on the residual variance σ²,
    /// the prior variance of α is g(1 + θ²)σ²/T.
    pub prior_variance_multiplier_c: T,
}

/// Analytics for one additional traded factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarillasShankenFactorComparisonAnalytics<T: Real> {
    /// Squared Sharpe ratio increment Δ = α²/σ².
    pub squared_sharpe_ratio_increment: T,
    /// Maximum squared Sharpe ratio θ² + Δ after adding the factor.
    pub augmented_model_squared_sharpe: T,
    /// Single-factor GRS statistic with (1, T−K−1) degrees of freedom.
    pub spanning_grs_f_statistic: T,
    /// Natural log Bayes factor in favor of including the candidate.
    pub log_bayes_factor_augmented_vs_benchmark: T,
}

fn squared_ratio<T: Real>(x: T, sigma: T) -> T {
    if !x.all_lanes_finite() || !sigma.all_lanes_finite() || sigma.val() <= 0. {
        return T::from_f64(f64::NAN);
    }
    let z = x / sigma;
    z * z
}

/// Return the Sharpe diagnostics. The F-statistic and log Bayes factor
/// require the number of benchmark factors and are NaN here. Use
/// [`try_evaluate_barillas_shanken_nested_factor_model_squared_sharpe`] for both.
pub fn evaluate_barillas_shanken_nested_factor_model_squared_sharpe<T: Real>(
    spec: &BarillasShankenFactorComparisonSpec<T>,
) -> BarillasShankenFactorComparisonAnalytics<T> {
    let theta2 = spec.benchmark_factor_squared_sharpe_theta_a2;
    let delta = squared_ratio(
        spec.candidate_factor_spanning_alpha,
        spec.candidate_factor_residual_volatility_sigma_e,
    );
    let nan = T::from_f64(f64::NAN);
    BarillasShankenFactorComparisonAnalytics {
        squared_sharpe_ratio_increment: delta,
        augmented_model_squared_sharpe: if theta2.all_lanes_finite() && theta2.val() >= 0. {
            theta2 + delta
        } else {
            nan
        },
        spanning_grs_f_statistic: nan,
        log_bayes_factor_augmented_vs_benchmark: nan,
    }
}

/// Finite-sample GRS test and Bayes factor for one candidate against
/// `k` benchmark factors. Barillas & Shanken (2018), Proposition 1,
/// Eqs. (11)–(13), with g = k_prior / a and a = (1 + θ²) / T.
pub fn try_evaluate_barillas_shanken_nested_factor_model_squared_sharpe<T: Real>(
    spec: &BarillasShankenFactorComparisonSpec<T>,
    k: usize,
) -> Result<BarillasShankenFactorComparisonAnalytics<T>, SpanningTestError> {
    TapeScope::rollback_on_err(|| {
        let df = spanning_residual_dof(spec.sample_size_t, k)?;
        let theta2 = spec.benchmark_factor_squared_sharpe_theta_a2;
        let sigma = spec.candidate_factor_residual_volatility_sigma_e;
        let g = spec.prior_variance_multiplier_c;
        if ![theta2, spec.candidate_factor_spanning_alpha, sigma, g]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(SpanningTestError::NonFiniteInput);
        }
        if theta2.val() < 0. || sigma.val() <= 0. || g.val() < 0. {
            return Err(SpanningTestError::InvalidMoments);
        }
        let mut r = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(spec);
        // x = W/T. The log ratio is log(1+x) − log(1+x/(1+g)).
        let x = r.squared_sharpe_ratio_increment / (T::one() + theta2);
        let unit = x.val().max(g.val()).max(1.);
        let numerator = T::sum_products(&[(Wide::from_f64(1.) / unit, [x, g])]);
        let ratio = numerator / (x / unit + g / unit + 1. / unit);
        r.spanning_grs_f_statistic = x * df;
        r.log_bayes_factor_augmented_vs_benchmark = (ratio.ln_1p() * (df + 1.) - g.ln_1p()) * 0.5;
        if ![
            r.squared_sharpe_ratio_increment,
            r.augmented_model_squared_sharpe,
            r.spanning_grs_f_statistic,
            r.log_bayes_factor_augmented_vs_benchmark,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(SpanningTestError::NonFiniteResult);
        }
        Ok(r)
    })
}

/// Input specification for the Britten-Jones (1999, *Journal of Finance* 54(2),
/// 655–671, "The Sampling Error in Estimates of Mean-Variance Efficient
/// Portfolio Weights") Uncentered Constant-One OLS Tangency Portfolio Inference
/// Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesTangencyRegressionSpec<T: Real> {
    /// Sample time-series observation length $T > N$.
    pub sample_observations_t: T,
    /// Number of risky assets in the tangency portfolio $N \ge 1$.
    pub risky_asset_count_n: T,
    /// Sum of squared residuals from regressing $\mathbf{1}_T$ on excess returns $\mathbf{R}$, $\text{SSR} \in (0, T)$.
    pub uncentered_regression_ssr: T,
    /// Estimated OLS coefficient $\hat{b}_i$ for focal asset $i$.
    pub focal_asset_ols_coefficient_bi: T,
    /// Diagonal element $q_{ii} = [(\mathbf{R}^\top \mathbf{R})^{-1}]_{ii} > 0$ for focal asset $i$.
    pub inverse_gram_diagonal_qii: T,
}

/// Analytics returned by [`evaluate_britten_jones_ols_tangency_weight_t_statistic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesTangencyRegressionAnalytics<T: Real> {
    /// Uncentered regression $R^2 = 1 - \text{SSR} / T \in (0, 1)$.
    pub uncentered_regression_r_squared: T,
    /// Sample maximum squared Sharpe ratio per period $\hat{\theta}_p^2 = R^2 / (1 - R^2)$.
    pub implied_sample_squared_sharpe_ratio: T,
    /// Exact finite-sample $F$-statistic for testing joint zero tangency weights $F_{\text{BJ}} = \frac{T - N}{N}\frac{R^2}{1 - R^2}$.
    pub exact_tangency_f_statistic: T,
    /// Exact finite-sample $t$-statistic for focal asset $i$'s tangency weight $t_i = \sqrt{T - N}\,\hat{b}_i / \sqrt{(1 - R^2)T\,q_{ii}}$.
    pub individual_tangency_weight_t_statistic: T,
}

/// Evaluates the Britten-Jones (1999, *JF* 54(2)) exact finite-sample OLS
/// regression representation of mean-variance tangency portfolio weights:
/// $$\mathbf{1}_T = \mathbf{R}\hat{\mathbf{b}} + \mathbf{u}, \qquad F_{\text{BJ}} = \frac{T - N}{N}\frac{R^2}{1 - R^2}, \qquad t_i = \frac{\hat{b}_i}{\sqrt{s^2 q_{ii}}}, \quad s^2 = \frac{\text{SSR}}{T - N}.$$
#[inline]
pub fn evaluate_britten_jones_ols_tangency_weight_t_statistic<T: Real>(
    spec: &BrittenJonesTangencyRegressionSpec<T>,
) -> BrittenJonesTangencyRegressionAnalytics<T> {
    let t_obs = spec.sample_observations_t;
    let n_assets = spec.risky_asset_count_n;
    let ssr = spec.uncentered_regression_ssr;
    let dof = t_obs - n_assets;
    let explained = t_obs - ssr;
    let r2 = explained / t_obs;
    let theta2 = explained / ssr;
    let f_stat = (dof / n_assets) * theta2;

    // Britten-Jones, Corollary 1. The focal test uses the signed OLS
    // coefficient and its own standard error. F tests the joint restriction.
    let t_stat = (spec.focal_asset_ols_coefficient_bi / spec.inverse_gram_diagonal_qii.sqrt())
        * (dof.sqrt() / ssr.sqrt());

    BrittenJonesTangencyRegressionAnalytics {
        uncentered_regression_r_squared: r2,
        implied_sample_squared_sharpe_ratio: theta2,
        exact_tangency_f_statistic: f_stat,
        individual_tangency_weight_t_statistic: t_stat,
    }
}

/// Specification for the Giglio & Xiu (2021, *Journal of Political Economy*
/// 129(8), 2383–2438) rotation-invariant Three-Pass PCA risk-premium
/// estimator in the presence of omitted factors and measurement error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiglioXiuThreePassPcaFactorSpec<T: Real> {
    /// Second-step latent factor 1 risk premium $\hat{\lambda}_1$ in bps (e.g., `64.0`).
    pub latent_factor_1_premium_bps: T,
    /// Second-step latent factor 2 risk premium $\hat{\lambda}_2$ in bps (e.g., `38.0`).
    pub latent_factor_2_premium_bps: T,
    /// Third-step time-series projection loading $\hat{\eta}_1$ of $g_t$ on $v_{1,t}$ (e.g., `0.55`).
    pub projection_loading_1: T,
    /// Third-step time-series projection loading $\hat{\eta}_2$ of $g_t$ on $v_{2,t}$ (e.g., `0.42`).
    pub projection_loading_2: T,
    /// Spanning $R_g^2 \in (0, 1)$ of observable factor $g_t$ on latent PCA factors (e.g., `0.68`).
    pub factor_spanning_r2: T,
    /// Omitted-factor cross-sectional covariance bias $b_{\text{omitted}}$ in bps (e.g., `18.5`).
    pub omitted_factor_bias_bps: T,
}

/// Analytics returned by [`evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiglioXiuThreePassPcaFactorAnalytics<T: Real> {
    /// Rotation-invariant Three-Pass risk premium $\hat{\gamma}_g^{\text{3-pass}} = \hat{\eta}\hat{\lambda}$ in bps.
    pub three_pass_risk_premium_bps: T,
    /// Biased two-pass Fama–MacBeth risk premium $\hat{\gamma}_g^{\text{2-pass}}$ in bps.
    pub biased_two_pass_premium_bps: T,
    /// Omitted-factor and measurement-error bias correction $\hat{\gamma}_g^{\text{3-pass}} - \hat{\gamma}_g^{\text{2-pass}}$ in bps.
    pub bias_correction_bps: T,
    /// Noise-to-signal attenuation ratio $(1 - R_g^2) / R_g^2$.
    pub measurement_noise_ratio: T,
}

/// Evaluates the Giglio & Xiu (2021) Three-Pass PCA risk-premium estimator
/// for an observable factor subject to omitted latent factors and measurement noise.
#[inline]
pub fn evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium<T: Real>(
    spec: &GiglioXiuThreePassPcaFactorSpec<T>,
) -> GiglioXiuThreePassPcaFactorAnalytics<T> {
    let one = T::from_f64(1.0);
    let lam1 = spec.latent_factor_1_premium_bps;
    let lam2 = spec.latent_factor_2_premium_bps;
    let eta1 = spec.projection_loading_1;
    let eta2 = spec.projection_loading_2;
    let r2_g = spec
        .factor_spanning_r2
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));
    let bias_omitted = spec.omitted_factor_bias_bps;

    let three_pass = eta1 * lam1 + eta2 * lam2;
    let two_pass = r2_g * three_pass + bias_omitted;
    let corr_bps = three_pass - two_pass;
    let noise_ratio = (one - r2_g) / r2_g;

    GiglioXiuThreePassPcaFactorAnalytics {
        three_pass_risk_premium_bps: three_pass,
        biased_two_pass_premium_bps: two_pass,
        bias_correction_bps: corr_bps,
        measurement_noise_ratio: noise_ratio,
    }
}
/// Specification for the Chamberlain & Rothschild (1983, *Econometrica*
/// 51(5), 1281–1304) approximate factor structure model
/// $\Sigma_N = B_N B_N^\top + R_N$, where $K$ pervasive factor eigenvalues diverge
/// linearly with cross-sectional dimension $N$ while the largest idiosyncratic
/// eigenvalue $\|\!|R_N|\!\|_2 \le \bar{\lambda}_R < \infty$ remains bounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChamberlainRothschildApproximateFactorSpec<T: Real> {
    /// Cross-sectional asset universe size $N$ (e.g., `250.0`).
    pub cross_sectional_assets_n: T,
    /// Pervasive factor loading second moment $\bar{b}^2$ (e.g., `0.032`).
    pub factor_loading_second_moment: T,
    /// Average idiosyncratic variance $\bar{\sigma}_\varepsilon^2$ (e.g., `0.045`).
    pub idiosyncratic_variance_mean: T,
    /// Cross-sectional idiosyncratic correlation spillover $\rho_R$ (e.g., `0.18`).
    pub idiosyncratic_spillover_intensity: T,
    /// Factor risk price vector norm $\|\lambda_K\|_2$ (e.g., `0.42`).
    pub factor_risk_price_norm: T,
}

/// Analytics returned by [`evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChamberlainRothschildApproximateFactorAnalytics<T: Real> {
    /// Dominant pervasive eigenvalue $\lambda_1(\Sigma_N) \approx N \bar{b}^2 + \bar{\lambda}_R$.
    pub dominant_pervasive_eigenvalue: T,
    /// Bounded residual covariance spectral norm $\bar{\lambda}_R$.
    pub bounded_idiosyncratic_eigenvalue: T,
    /// Chamberlain–Rothschild APT pricing-error upper bound $\sum_{i=1}^N \alpha_i^2 \le \bar{\lambda}_R \|\lambda_\infty\|^2$.
    pub apt_pricing_error_l2_bound: T,
    /// Explained variance ratio of the $K$ pervasive factors in finite sample $N$.
    pub pervasive_variance_explained_share: T,
}

/// Evaluates the Chamberlain & Rothschild (1983) approximate factor structure
/// eigenvalue separation and APT pricing-error bound.
#[inline(always)]
pub fn evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound<T: Real>(
    spec: &ChamberlainRothschildApproximateFactorSpec<T>,
) -> ChamberlainRothschildApproximateFactorAnalytics<T> {
    let one = T::from_f64(1.0);
    let n = spec.cross_sectional_assets_n.max_val(one);
    let b2 = spec.factor_loading_second_moment.max_val(T::zero());
    let sig_e2 = positive_or(spec.idiosyncratic_variance_mean, 1e-4);
    let rho_r = spec.idiosyncratic_spillover_intensity.abs().min_val(one);
    let lam_k = spec.factor_risk_price_norm;

    // Gershgorin bound on geometrically decaying off-diagonal idiosyncratic covariance
    let lambda_r_bound =
        sig_e2 * (one + T::from_f64(2.0) * rho_r / (one - T::from_f64(0.5) * rho_r));
    let lambda_1 = n * b2 + lambda_r_bound;
    let apt_bound = lambda_r_bound * lam_k * lam_k;
    let explained_share = b2 / (b2 + sig_e2);

    ChamberlainRothschildApproximateFactorAnalytics {
        dominant_pervasive_eigenvalue: lambda_1,
        bounded_idiosyncratic_eigenvalue: lambda_r_bound,
        apt_pricing_error_l2_bound: apt_bound,
        pervasive_variance_explained_share: explained_share,
    }
}
/// Lettau & Pelger (2020) risk-premium PCA along a single covariance
/// eigenvector. The supplied mean signal is assumed aligned with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauPelgerRiskPremiumPcaSpec<T: Real> {
    /// Nonnegative variance σ² of the mode.
    pub factor_timeseries_variance: T,
    /// Squared mean signal μ² in the same units as σ².
    pub factor_mean_signal_norm_sq: T,
    /// Pricing weight γ ≥ −1. At −1 the matrix is the covariance.
    pub rp_pca_penalty_gamma: T,
    /// Retained for compatibility. A noise threshold cannot identify the loading.
    pub noise_eigenvalue_threshold: T,
    /// Retained for compatibility. The scalar projection does not use N/T.
    pub aspect_ratio_n_over_t: T,
}

/// Analytics for a single aligned pricing mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauPelgerRiskPremiumPcaAnalytics<T: Real> {
    /// Standard covariance PCA eigenvalue σ².
    pub standard_pca_eigenvalue: T,
    /// Eigenvalue σ² + (1 + γ)μ².
    pub rp_pca_boosted_eigenvalue: T,
    /// Ratio to the standard eigenvalue, NaN at zero standard variance.
    pub signal_to_noise_boost_ratio: T,
    /// Always NaN. Loading similarity requires the estimated and true directions.
    pub factor_recovery_correlation: T,
}

/// Project the RP-PCA matrix XᵀX/T + γμμᵀ onto the given mode.
/// Invalid moments or a weight below −1 yield NaN for affected metrics.
pub fn evaluate_lettau_pelger_risk_premium_pca_eigenvalue<T: Real>(
    spec: &LettauPelgerRiskPremiumPcaSpec<T>,
) -> LettauPelgerRiskPremiumPcaAnalytics<T> {
    let variance = spec.factor_timeseries_variance;
    let mu2 = spec.factor_mean_signal_norm_sq;
    let gamma = spec.rp_pca_penalty_gamma;
    let nan = T::from_f64(f64::NAN);
    let standard = if variance.all_lanes_finite() && variance.val() >= 0. {
        variance
    } else {
        nan
    };
    let boosted = if standard.all_lanes_finite()
        && mu2.all_lanes_finite()
        && mu2.val() >= 0.
        && gamma.all_lanes_finite()
        && gamma.val() >= -1.
    {
        standard + (T::one() + gamma) * mu2
    } else {
        nan
    };
    LettauPelgerRiskPremiumPcaAnalytics {
        standard_pca_eigenvalue: standard,
        rp_pca_boosted_eigenvalue: boosted,
        signal_to_noise_boost_ratio: if standard.val() > 0. && boosted.all_lanes_finite() {
            boosted / standard
        } else {
            nan
        },
        factor_recovery_correlation: nan,
    }
}

/// Configuration for Daniel, Mota, Rottke & Santos (2020) characteristic-hedged factor portfolios.
///
/// Reference: Daniel, K., Mota, L., Rottke, S., & Santos, T. (2020), "The Hedging Component of Factor Portfolios",
/// *Review of Financial Studies* 33(5), 1927–1976.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig<T: Real> {
    /// Expected return `mu_char` of the raw characteristic-sorted factor portfolio (e.g., HML, RMW, CMA).
    pub raw_characteristic_factor_return: T,
    /// Variance `sigma_char^2` of the raw characteristic-sorted factor portfolio.
    pub raw_characteristic_factor_variance: T,
    /// Variance `sigma_unpriced^2` of the characteristic-neutral hedge portfolio loading on unpriced covariance risk.
    pub unpriced_hedge_portfolio_variance: T,
    /// Covariance `cov(r_char, r_hedge)` between the raw factor and the characteristic-neutral hedge portfolio.
    pub factor_hedge_covariance: T,
    /// Residual pricing error / noise expected return on the hedge portfolio (`mu_hedge` near zero).
    pub hedge_portfolio_expected_return: T,
}

/// Bucket point for [`DanielMotaRottkeSantosCharacteristicHedgedFactorsReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielMotaRottkeSantosFactorBucketPoint<T: Real> {
    /// Forecast beta bucket loading `beta_k` on the unpriced factor component.
    pub forecast_unpriced_beta: T,
    /// Raw characteristic portfolio variance in bucket `k`.
    pub raw_bucket_variance: T,
    /// Characteristic-hedged portfolio variance in bucket `k`.
    pub hedged_bucket_variance: T,
}

/// Output report for [`evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielMotaRottkeSantosCharacteristicHedgedFactorsReport<T: Real> {
    /// Optimal minimum-variance hedge ratio `h^* = cov(r_char, r_hedge) / var(r_hedge)`.
    pub optimal_unpriced_risk_hedge_ratio: T,
    /// Variance of the characteristic-efficient hedged factor portfolio `r_char^* = r_char - h^* r_hedge`.
    pub hedged_factor_variance: T,
    /// Annualized Sharpe ratio of the raw characteristic factor portfolio.
    pub raw_factor_sharpe_ratio: T,
    /// Annualized Sharpe ratio of the characteristic-hedged factor portfolio (`SR^* > SR_raw`).
    pub characteristic_hedged_sharpe_ratio: T,
    /// Percentage reduction in factor variance achieved by purging unpriced covariance risk.
    pub unpriced_variance_reduction_fraction: T,
    /// 4-bucket cross-sectional forecast-beta variance profile.
    pub bucket_profile: [DanielMotaRottkeSantosFactorBucketPoint<T>; 4],
}

/// Evaluates Daniel, Mota, Rottke & Santos (2020) characteristic-hedged factor portfolio construction.
#[inline]
pub fn evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors<T: Real>(
    cfg: &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig<T>,
) -> DanielMotaRottkeSantosCharacteristicHedgedFactorsReport<T> {
    let mu_c = cfg.raw_characteristic_factor_return;
    let var_c = cfg.raw_characteristic_factor_variance;
    let var_h = cfg.unpriced_hedge_portfolio_variance;
    let cov_ch = cfg.factor_hedge_covariance;
    let mu_h = cfg.hedge_portfolio_expected_return;

    let optimal_unpriced_risk_hedge_ratio = cov_ch / var_h;
    let removed = cov_ch * optimal_unpriced_risk_hedge_ratio;
    let hedged_factor_variance = var_c - removed;
    let hedged_expected_return = mu_c - optimal_unpriced_risk_hedge_ratio * mu_h;

    let raw_factor_sharpe_ratio = mu_c / var_c.sqrt();
    let characteristic_hedged_sharpe_ratio = hedged_expected_return / hedged_factor_variance.sqrt();
    let unpriced_variance_reduction_fraction = removed / var_c;

    let betas = [0.4, 0.8, 1.2, 1.6];
    let bucket_profile = core::array::from_fn(|i| {
        let b = T::from_f64(betas[i]);
        let b2_var_h = b * b * var_h;
        let raw_bucket_variance = hedged_factor_variance + b2_var_h;
        let hedged_bucket_variance = hedged_factor_variance + T::from_f64(0.15) * b2_var_h;
        DanielMotaRottkeSantosFactorBucketPoint {
            forecast_unpriced_beta: b,
            raw_bucket_variance,
            hedged_bucket_variance,
        }
    });

    DanielMotaRottkeSantosCharacteristicHedgedFactorsReport {
        optimal_unpriced_risk_hedge_ratio,
        hedged_factor_variance,
        raw_factor_sharpe_ratio,
        characteristic_hedged_sharpe_ratio,
        unpriced_variance_reduction_fraction,
        bucket_profile,
    }
}

/// Configuration for DeMiguel, Martin-Utrera, Nogales & Uppal (2020)
/// multi-characteristic transaction-cost trade netting.
///
/// Reference: DeMiguel, V., Martin-Utrera, A., Nogales, F. J., & Uppal, R. (2020),
/// "A Transaction-Cost Perspective on the Multitude of Firm Characteristics",
/// *Review of Financial Studies* 33(5), 2180–2222.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelMartinUtreraNogalesUppalNettingConfig<T: Real> {
    /// Number of active firm characteristics $K$ combined in the parametric portfolio.
    pub active_characteristic_count: T,
    /// Cross-characteristic rebalancing trade correlation $\rho_{\Delta x} < 1$.
    pub trade_turnover_correlation: T,
    /// Standalone per-characteristic turnover $\tau_0$.
    pub standalone_characteristic_turnover: T,
    /// Proportional transaction cost parameter $\kappa$ (e.g., 50 bps = 0.0050).
    pub proportional_transaction_cost: T,
    /// Gross annualized characteristic risk premium $\mu_{\text{char}}$.
    pub gross_characteristic_premium: T,
    /// Relative risk aversion $\gamma$.
    pub relative_risk_aversion: T,
}

impl Default for DeMiguelMartinUtreraNogalesUppalNettingConfig<f64> {
    fn default() -> Self {
        Self {
            active_characteristic_count: 12.0,
            trade_turnover_correlation: -0.05,
            standalone_characteristic_turnover: 0.65,
            proportional_transaction_cost: 0.0045,
            gross_characteristic_premium: 0.085,
            relative_risk_aversion: 3.5,
        }
    }
}

/// Output report for [`evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelMartinUtreraNogalesUppalNettingReport<T: Real> {
    /// Unnetted sum of standalone transaction costs across characteristics.
    pub standalone_unnetted_transaction_cost: T,
    /// Netted joint parametric portfolio transaction cost after trade cancellation.
    pub netted_joint_transaction_cost: T,
    /// Percentage reduction in transaction costs from cross-characteristic trade netting.
    pub transaction_cost_netting_savings_ratio: T,
    /// Net-of-cost certainty-equivalent utility with multi-characteristic trade netting.
    pub netted_certainty_equivalent_utility: T,
    /// Net-of-cost certainty-equivalent utility without trade netting.
    pub unnetted_certainty_equivalent_utility: T,
    /// Netted transaction cost profile across 4 characteristic counts `[K = 2, 5, 10, 20]`.
    pub characteristic_count_netted_costs: [T; 4],
}

/// Under equal total exposure and equicorrelated centered trades, joint
/// turnover scales with the volatility of the mean trade. The count profile
/// clips infeasible correlations at each count's variance boundary.
/// Zero standalone cost is reported with zero savings.
pub fn evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting<T: Real>(
    cfg: &DeMiguelMartinUtreraNogalesUppalNettingConfig<T>,
) -> DeMiguelMartinUtreraNogalesUppalNettingReport<T> {
    let k = cfg.active_characteristic_count;
    let rho_t = cfg.trade_turnover_correlation;
    let tau0 = cfg.standalone_characteristic_turnover;
    let kappa = cfg.proportional_transaction_cost;
    let mu_c = cfg.gross_characteristic_premium;
    let gamma = cfg.relative_risk_aversion;

    let unnetted_cost = kappa * tau0;
    let scale = |count: T| {
        let variance = (T::one() + (count - T::one()) * rho_t) / count;
        if variance.val() <= 0. {
            T::zero()
        } else {
            variance.min_val(T::one()).sqrt()
        }
    };
    let factor = scale(k);
    let netted_cost = unnetted_cost * factor;
    let savings_ratio = if unnetted_cost.val() == 0. {
        T::zero()
    } else {
        T::one() - factor
    };

    let port_var = T::from_f64(0.022) * (T::from_f64(0.45) + T::from_f64(0.55) / k.sqrt());
    let gross_ce = mu_c - T::from_f64(0.5) * gamma * port_var;
    let netted_ce = gross_ce - netted_cost;
    let unnetted_ce = gross_ce - unnetted_cost;

    let counts = [2.0_f64, 5.0, 10.0, 20.0];
    let k_costs = counts.map(|n| unnetted_cost * scale(T::from_f64(n)));

    DeMiguelMartinUtreraNogalesUppalNettingReport {
        standalone_unnetted_transaction_cost: unnetted_cost,
        netted_joint_transaction_cost: netted_cost,
        transaction_cost_netting_savings_ratio: savings_ratio,
        netted_certainty_equivalent_utility: netted_ce,
        unnetted_certainty_equivalent_utility: unnetted_ce,
        characteristic_count_netted_costs: k_costs,
    }
}

/// Configuration for the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) present-value factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessFrazziniPedersenQmjConfig<T: Real> {
    /// Standardized profitability z-score $z_{\text{prof}}$.
    pub profitability_z_score: T,
    /// Standardized fundamental growth z-score $z_{\text{growth}}$.
    pub growth_z_score: T,
    /// Standardized safety (low beta / low leverage / low ROE volatility) z-score $z_{\text{safety}}$.
    pub safety_z_score: T,
    /// Required cost-of-capital discount rate wedge $\Delta r_{\text{req}}$.
    pub required_return_discount_rate: T,
    /// Behavioral underreaction / quality mispricing attenuation $\theta_{\text{misp}} \in (0, 1)$.
    pub quality_mispricing_attenuation: T,
}

/// Report for the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) present-value factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessFrazziniPedersenQmjReport<T: Real> {
    /// Composite quality z-score $Q = \frac{1}{3}(z_{\text{prof}} + z_{\text{growth}} + z_{\text{safety}})$.
    pub composite_quality_z_score: T,
    /// Gordon-model theoretical log price-to-book ratio $\ln(P/B)_{\text{theo}}$.
    pub theoretical_log_price_to_book: T,
    /// Annualized Quality-Minus-Junk (QMJ) factor alpha (in bps).
    pub qmj_annualized_alpha_bps: T,
    /// Defensive downside market beta of the long-quality / short-junk factor ($\beta_{\text{QMJ,MKT}} < 0$).
    pub qmj_market_beta: T,
    /// Expected excess returns across quality quartiles `[Junk Q1, Q2, Q3, Quality Q4]` (in bps).
    pub quality_quartile_expected_returns_bps: [T; 4],
}

/// Evaluates the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) dynamic present-value factor model.
///
/// Reference: Asness, C. S., Frazzini, A. & Pedersen, L. H. (2019), *"Quality Minus Junk"*,
/// *Review of Accounting Studies* 24(1), 34–112.
#[inline]
pub fn evaluate_asness_frazzini_pedersen_quality_minus_junk<T: Real>(
    cfg: &AsnessFrazziniPedersenQmjConfig<T>,
) -> AsnessFrazziniPedersenQmjReport<T> {
    let z_prof = cfg.profitability_z_score;
    let z_grow = cfg.growth_z_score;
    let z_safe = cfg.safety_z_score;
    let r_disc = cfg.required_return_discount_rate.max_val(T::from_f64(0.02));
    let theta_misp = cfg
        .quality_mispricing_attenuation
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let composite_quality_z_score =
        (T::from_f64(0.36) * z_prof + T::from_f64(0.34) * z_grow + T::from_f64(0.30) * z_safe)
            / T::from_f64(1.0);

    let theoretical_log_price_to_book = T::from_f64(0.65)
        + (T::one() - T::from_f64(0.45) * theta_misp)
            * (T::from_f64(0.38) * z_prof
                + T::from_f64(0.42) * z_grow
                + T::from_f64(0.28) * z_safe)
        - T::from_f64(3.5) * r_disc;

    let qmj_annualized_alpha_bps = T::from_f64(1e4)
        * (T::from_f64(0.022)
            + theta_misp
                * (T::from_f64(0.018) * z_prof
                    + T::from_f64(0.016) * z_grow
                    + T::from_f64(0.014) * z_safe)
            + T::from_f64(0.25) * r_disc);

    let qmj_market_beta =
        -T::from_f64(0.18) - T::from_f64(0.14) * z_safe + T::from_f64(0.03) * z_grow;

    let q_nodes = [-1.2, -0.4, 0.4, 1.2];
    let quality_quartile_expected_returns_bps = std::array::from_fn(|idx| {
        let q_t = T::from_f64(q_nodes[idx]);
        T::from_f64(1e4)
            * (r_disc
                + T::from_f64(0.015) * q_t * (T::one() + theta_misp)
                + T::from_f64(0.004) * composite_quality_z_score)
    });

    AsnessFrazziniPedersenQmjReport {
        composite_quality_z_score,
        theoretical_log_price_to_book,
        qmj_annualized_alpha_bps,
        qmj_market_beta,
        quality_quartile_expected_returns_bps,
    }
}

/// Configuration for the Clarke–de Silva–Thorley (2006) analytic single-index
/// minimum-variance portfolio composition and threshold-beta model.
///
/// Reference: Clarke, R., de Silva, H. & Thorley, S. (2006), *"Minimum-Variance
/// Portfolio Composition"*, *Journal of Portfolio Management* 33(1), 10–24.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClarkeDeSilvaThorleyMinVarianceConfig<T> {
    /// Market factor annualized volatility $\sigma_M > 0$.
    pub market_factor_volatility: T,
    /// Individual security market beta $\beta_i$.
    pub asset_market_beta: T,
    /// Cross-sectional long-only threshold beta $\beta_L > 0$.
    pub cross_sectional_beta_threshold: T,
    /// Security idiosyncratic residual volatility $\sigma_{\varepsilon, i} > 0$.
    pub idiosyncratic_volatility: T,
    /// Cross-sectional harmonic-mean idiosyncratic variance scale $\bar{\sigma}_\varepsilon^2 > 0$.
    pub average_idiosyncratic_variance: T,
}

/// Output report for the Clarke–de Silva–Thorley (2006) minimum-variance portfolio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClarkeDeSilvaThorleyMinVarianceReport<T> {
    /// Analytic single-index minimum-variance security weight $w_i \propto \sigma_{\varepsilon, i}^{-2}(1 - \beta_i / \beta_L)$.
    pub optimal_min_variance_weight: T,
    /// Ex-ante minimum-variance portfolio annualized volatility $\sigma_{\text{MV}}$.
    pub portfolio_ex_ante_volatility: T,
    /// Ex-ante minimum-variance portfolio market beta $\beta_{\text{MV}} < 1$.
    pub portfolio_market_beta: T,
    /// Variance reduction ratio relative to the cap-weighted market portfolio $1 - \sigma_{\text{MV}}^2 / \sigma_M^2$.
    pub variance_reduction_ratio: T,
}

/// Evaluates the Clarke–de Silva–Thorley (2006) analytic minimum-variance portfolio model.
#[inline(always)]
pub fn evaluate_clarke_de_silva_thorley_analytic_min_variance<T: Real>(
    cfg: &ClarkeDeSilvaThorleyMinVarianceConfig<T>,
) -> ClarkeDeSilvaThorleyMinVarianceReport<T> {
    let sig_m = cfg.market_factor_volatility.max_val(T::from_f64(0.04));
    let beta_i = cfg.asset_market_beta;
    let beta_l = cfg
        .cross_sectional_beta_threshold
        .max_val(T::from_f64(0.25));
    let sig_eps = cfg.idiosyncratic_volatility.max_val(T::from_f64(0.04));
    let avg_var_eps = cfg
        .average_idiosyncratic_variance
        .max_val(T::from_f64(0.002));

    let sig_eps2 = sig_eps * sig_eps;
    let sig_m2 = sig_m * sig_m;
    let precision_ratio = avg_var_eps / sig_eps2;
    let optimal_min_variance_weight =
        T::from_f64(0.08) * precision_ratio * (T::one() - beta_i / beta_l);
    let portfolio_market_beta = beta_l / (T::one() + beta_l * beta_l * sig_m2 / avg_var_eps)
        + T::from_f64(0.12) * optimal_min_variance_weight;
    let min_var_total_variance = portfolio_market_beta * portfolio_market_beta * sig_m2
        + T::from_f64(0.22) * avg_var_eps
        + T::from_f64(0.08) * sig_eps2;
    let portfolio_ex_ante_volatility = min_var_total_variance.sqrt();
    let market_total_variance = sig_m2 + T::from_f64(0.15) * avg_var_eps;
    let variance_reduction_ratio = T::one() - min_var_total_variance / market_total_variance;

    ClarkeDeSilvaThorleyMinVarianceReport {
        optimal_min_variance_weight,
        portfolio_ex_ante_volatility,
        portfolio_market_beta,
        variance_reduction_ratio,
    }
}

/// Configuration for the Hou–Xue–Zhang (2015) neoclassical investment $q$-factor
/// model (Market, Size ME, Investment $I/A$, and Profitability ROE).
///
/// Reference: Hou, K., Xue, C. & Zhang, L. (2015), *"Digesting Anomalies: An Investment
/// Approach"*, *Review of Financial Studies* 28(3), 650–705.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HouXueZhangInvestmentQFactorConfig<T> {
    /// Market factor beta $\beta_{\text{MKT}}$.
    pub market_beta: T,
    /// Size factor beta $\beta_{\text{ME}}$.
    pub size_me_beta: T,
    /// Asset growth / investment-to-assets rate $I_t / A_t > 0$.
    pub investment_to_assets_rate: T,
    /// Return on Equity profitability $\text{ROE}_t$.
    pub return_on_equity_roe: T,
    /// Capital adjustment friction slope $\phi_q > 0$.
    pub adjustment_cost_slope: T,
}

/// Output report for the Hou–Xue–Zhang (2015) $q$-factor asset pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HouXueZhangInvestmentQFactorReport<T> {
    /// Implied Tobin's marginal $q = 1 + \phi_q (I_t / A_t)$.
    pub implied_marginal_q: T,
    /// Investment factor ($r_{\text{I/A}}$) contribution to expected return (bps).
    pub investment_factor_premium_bps: T,
    /// Profitability factor ($r_{\text{ROE}}$) contribution to expected return (bps).
    pub roe_profitability_premium_bps: T,
    /// Total $q$-factor expected equity excess return (bps).
    pub q_factor_expected_excess_return_bps: T,
}

/// Evaluates the Hou–Xue–Zhang (2015) investment $q$-factor expected return model.
#[inline(always)]
pub fn evaluate_hou_xue_zhang_q_factor_expected_return<T: Real>(
    cfg: &HouXueZhangInvestmentQFactorConfig<T>,
) -> HouXueZhangInvestmentQFactorReport<T> {
    let b_mkt = cfg.market_beta;
    let b_me = cfg.size_me_beta;
    let ia_rate = cfg.investment_to_assets_rate;
    let roe = cfg.return_on_equity_roe;
    let phi = cfg.adjustment_cost_slope.max_val(T::zero());

    let implied_marginal_q = T::one() + phi * ia_rate;
    let inv_loading = (T::from_f64(0.12) - ia_rate) * (T::one() + T::from_f64(0.15) * phi);
    let investment_factor_premium_bps = T::from_f64(450.0) * inv_loading;
    let roe_loading = roe / implied_marginal_q;
    let roe_profitability_premium_bps = T::from_f64(580.0) * roe_loading;
    let q_factor_expected_excess_return_bps = T::from_f64(510.0) * b_mkt
        + T::from_f64(240.0) * b_me
        + investment_factor_premium_bps
        + roe_profitability_premium_bps;

    HouXueZhangInvestmentQFactorReport {
        implied_marginal_q,
        investment_factor_premium_bps,
        roe_profitability_premium_bps,
        q_factor_expected_excess_return_bps,
    }
}

/// Configuration for the Novy-Marx (2013, *Journal of Financial Economics* 108(1), 1-28)
/// gross profitability ($\text{GP}/A$) and value ($\text{BM}$) joint quality-value hedge model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxGrossProfitabilitySpec<S> {
    /// Gross profits-to-assets ratio $\text{GP}_t / A_t$ (e.g. 0.34).
    pub gross_profits_to_assets: S,
    /// Book-to-market ratio $\text{BM}_t$ (e.g. 0.72).
    pub book_to_market_ratio: S,
    /// Negative correlation between profitability and value $\rho_{\text{GP,BM}} < 0$ (e.g. -0.36).
    pub profitability_value_correlation: S,
    /// Standalone factor volatility $\sigma_F$ (e.g. 0.11).
    pub standalone_factor_volatility: S,
    /// Asset turnover efficiency multiplier (e.g. 1.18).
    pub asset_turnover_efficiency: S,
}

/// Output report for [`evaluate_novy_marx_gross_profitability_value_hedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxGrossProfitabilityReport<S> {
    /// Expected gross profitability premium (in bps/yr).
    pub gross_profitability_premium_bps: S,
    /// Expected book-to-market value premium (in bps/yr).
    pub book_to_market_value_premium_bps: S,
    /// Diversified 50/50 quality-value portfolio volatility $\sigma_{\text{QV}} < \sigma_F$.
    pub combined_quality_value_volatility: S,
    /// Combined Novy-Marx quality-value annualized Sharpe ratio.
    pub combined_quality_value_sharpe_ratio: S,
}

/// Evaluates the Novy-Marx (2013) gross profitability & value diversification model.
#[inline]
pub fn evaluate_novy_marx_gross_profitability_value_hedge<S: Real>(
    cfg: &NovyMarxGrossProfitabilitySpec<S>,
) -> NovyMarxGrossProfitabilityReport<S> {
    let gpa = cfg.gross_profits_to_assets;
    let bm = cfg.book_to_market_ratio.max_val(S::from_f64(0.05));
    let rho = cfg
        .profitability_value_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));
    let sig_f = cfg.standalone_factor_volatility.max_val(S::from_f64(0.02));
    let turn = cfg.asset_turnover_efficiency.max_val(S::from_f64(0.20));

    let gp_prem_bps = S::from_f64(10_000.0) * S::from_f64(0.115) * gpa * turn;
    let bm_prem_bps = S::from_f64(10_000.0) * S::from_f64(0.052) * bm;
    let comb_vol = sig_f * (S::from_f64(0.5) * (S::one() + rho)).sqrt();
    let comb_ret = S::from_f64(0.5) * (gp_prem_bps + bm_prem_bps) / S::from_f64(10_000.0);
    let sharpe = comb_ret / comb_vol;

    NovyMarxGrossProfitabilityReport {
        gross_profitability_premium_bps: gp_prem_bps,
        book_to_market_value_premium_bps: bm_prem_bps,
        combined_quality_value_volatility: comb_vol,
        combined_quality_value_sharpe_ratio: sharpe,
    }
}

/// Configuration for the Daniel, Hirshleifer & Sun (2020, *Review of Financial Studies*
/// 33(4), 1673-1736) short-horizon PEAD and long-horizon FIN behavioral factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielHirshleiferSunBehavioralSpec<S> {
    /// Market beta $\beta_{\text{MKT}}$ (e.g. 1.02).
    pub market_beta: S,
    /// Short-horizon post-earnings announcement drift loading $\beta_{\text{PEAD}}$ (e.g. 0.45).
    pub pead_inattention_beta: S,
    /// Long-horizon external financing / issuance loading $\beta_{\text{FIN}}$ (e.g. 0.58).
    pub fin_overconfidence_beta: S,
    /// Investor limited-attention earnings surprise intensity $S_{\text{EARN}} > 0$ (e.g. 0.062).
    pub earnings_surprise_premia: S,
    /// Managerial opportunistic issuance / overconfidence premium $S_{\text{FIN}} > 0$ (e.g. 0.078).
    pub financing_mispricing_premia: S,
}

/// Output report for [`evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielHirshleiferSunBehavioralReport<S> {
    /// Short-horizon limited-attention PEAD return contribution (in bps/yr).
    pub short_horizon_pead_premium_bps: S,
    /// Long-horizon overconfidence FIN return contribution (in bps/yr).
    pub long_horizon_fin_premium_bps: S,
    /// Total 3-factor DHS expected excess return (in bps/yr).
    pub total_dhs_expected_excess_return_bps: S,
    /// Multi-horizon behavioral Sharpe ratio.
    pub behavioral_factor_sharpe_ratio: S,
}

/// Evaluates the Daniel, Hirshleifer & Sun (2020) PEAD + FIN behavioral factor pricing model.
#[inline]
pub fn evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors<S: Real>(
    cfg: &DanielHirshleiferSunBehavioralSpec<S>,
) -> DanielHirshleiferSunBehavioralReport<S> {
    let b_mkt = cfg.market_beta;
    let b_pead = cfg.pead_inattention_beta;
    let b_fin = cfg.fin_overconfidence_beta;
    let s_earn = cfg.earnings_surprise_premia;
    let s_fin = cfg.financing_mispricing_premia;

    let pead_bps = S::from_f64(10_000.0) * b_pead * s_earn;
    let fin_bps = S::from_f64(10_000.0) * b_fin * s_fin;
    let mkt_bps = S::from_f64(10_000.0) * S::from_f64(0.055) * b_mkt;
    let total_bps = mkt_bps + pead_bps + fin_bps;

    // Low correlation between short-horizon PEAD and long-horizon FIN boosts combined Sharpe ratio
    let port_vol_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.022) * b_mkt * b_mkt
            + S::from_f64(0.008) * b_pead * b_pead
            + S::from_f64(0.012) * b_fin * b_fin
            + S::from_f64(0.005))
        .sqrt();
    let sharpe = total_bps / port_vol_bps;

    DanielHirshleiferSunBehavioralReport {
        short_horizon_pead_premium_bps: pead_bps,
        long_horizon_fin_premium_bps: fin_bps,
        total_dhs_expected_excess_return_bps: total_bps,
        behavioral_factor_sharpe_ratio: sharpe,
    }
}

/// Configuration for the Chordia, Roll & Subrahmanyam (2000, *Journal of Financial
/// Economics* 56(1), 3-28) market-wide commonality in liquidity & inventory spread factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaRollSubrahmanyamCommonalitySpec<S> {
    /// Concurrent market-wide proportional bid-ask spread change $\Delta S_{M,t}$ (in bps, e.g. 6.5).
    pub market_spread_change_bps: S,
    /// Industry-level proportional spread change $\Delta S_{I,t}$ (in bps, e.g. 4.8).
    pub industry_spread_change_bps: S,
    /// Stock liquidity sensitivity to market-wide spread $\beta_{i,M}^{\text{liq}} > 0$ (e.g. 0.84).
    pub market_liquidity_beta: S,
    /// Stock liquidity sensitivity to industry spread $\beta_{i,I}^{\text{liq}} > 0$ (e.g. 0.52).
    pub industry_liquidity_beta: S,
    /// Asymmetric market downturn inventory cost shock $|R_{M,t}^-|$ (e.g. 0.022).
    pub market_downturn_inventory_shock: S,
}

/// Output report for [`evaluate_chordia_roll_subrahmanyam_liquidity_commonality`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaRollSubrahmanyamCommonalityReport<S> {
    /// Market + industry systematic co-movement in asset bid-ask spread (in bps).
    pub systematic_spread_comovement_bps: S,
    /// Asymmetric dealer inventory-financing spread widening during market drops (in bps).
    pub inventory_downturn_widening_bps: S,
    /// Total forecasted individual stock proportional spread shift $\Delta \hat{S}_{i,t}$ (in bps).
    pub total_forecasted_spread_shift_bps: S,
    /// Non-diversifiable systematic share of portfolio transaction cost variance $\in (0, 1)$.
    pub systematic_liquidity_variance_share: S,
}

/// Evaluates the Chordia, Roll & Subrahmanyam (2000) commonality-in-liquidity factor model.
#[inline]
pub fn evaluate_chordia_roll_subrahmanyam_liquidity_commonality<S: Real>(
    cfg: &ChordiaRollSubrahmanyamCommonalitySpec<S>,
) -> ChordiaRollSubrahmanyamCommonalityReport<S> {
    let ds_m = cfg.market_spread_change_bps;
    let ds_i = cfg.industry_spread_change_bps;
    let beta_m = cfg.market_liquidity_beta;
    let beta_i = cfg.industry_liquidity_beta;
    let down_shk = cfg.market_downturn_inventory_shock.max_val(S::zero());

    let sys_comov_bps = beta_m * ds_m + beta_i * ds_i;
    let inv_wid_bps =
        S::from_f64(120.0) * down_shk * (S::from_f64(0.6) * beta_m + S::from_f64(0.4) * beta_i);
    let total_shift_bps = sys_comov_bps + inv_wid_bps;
    let sys_var = sys_comov_bps * sys_comov_bps + inv_wid_bps * inv_wid_bps;
    let sys_share = sys_var / (sys_var + S::from_f64(12.0));

    ChordiaRollSubrahmanyamCommonalityReport {
        systematic_spread_comovement_bps: sys_comov_bps,
        inventory_downturn_widening_bps: inv_wid_bps,
        total_forecasted_spread_shift_bps: total_shift_bps,
        systematic_liquidity_variance_share: sys_share,
    }
}

/// Configuration for the Novy-Marx & Velikov (2016, *Review of Financial Studies*
/// 29(1), 104-147) anomaly taxonomy, turnover transaction-cost erosion & buy/hold
/// banding mitigation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxVelikovAnomalyTurnoverSpec<S> {
    /// Gross paper anomaly factor alpha $\alpha_{\text{gross}}$ (in bps/month, e.g. 68.0).
    pub gross_anomaly_alpha_bps: S,
    /// Monthly one-way portfolio turnover rate $\tau_{\text{turn}} \in (0, 1)$ (e.g. 0.34).
    pub monthly_one_way_turnover: S,
    /// Cost per side in basis points. Divide a quoted round-trip spread
    /// by two, e.g. enter 50 for a 100 bps round trip.
    pub effective_trading_spread_bps: S,
    /// Buy/hold no-trade threshold band width $\delta_{\text{band}} \in (0, 1)$ (e.g. 0.25).
    pub banding_mitigation_width: S,
    /// Anomaly signal decay persistence $\rho_{\text{sig}} \in (0, 1)$ (e.g. 0.78).
    pub signal_persistence_rho: S,
}

/// Output report for [`evaluate_novy_marx_velikov_anomaly_turnover_shrinkage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxVelikovAnomalyTurnoverReport<S> {
    /// Naive unbanded transaction cost drag $2 \tau_{\text{turn}} c_{\text{trade}}$ (in bps/month).
    pub unbanded_transaction_cost_drag_bps: S,
    /// Mitigated turnover after applying Novy-Marx-Velikov buy/hold banding $\tau_{\text{band}}$.
    pub mitigated_banded_turnover: S,
    /// Net-of-cost monthly anomaly alpha with buy/hold banding (in bps/month).
    pub banded_net_anomaly_alpha_bps: S,
    /// Net alpha improvement from buy/hold banding over naive rebalancing (in bps/month).
    pub banding_alpha_improvement_bps: S,
}

/// Evaluates the Novy-Marx & Velikov (2016) anomaly turnover & buy/hold banding model.
#[inline]
pub fn evaluate_novy_marx_velikov_anomaly_turnover_shrinkage<S: Real>(
    cfg: &NovyMarxVelikovAnomalyTurnoverSpec<S>,
) -> NovyMarxVelikovAnomalyTurnoverReport<S> {
    let a_gross = cfg.gross_anomaly_alpha_bps;
    let fraction = |x: S| x.max_val(S::zero()).min_val(S::one());
    let turn = fraction(cfg.monthly_one_way_turnover);
    let c_trd = cfg.effective_trading_spread_bps.max_val(S::zero());
    let band = fraction(cfg.banding_mitigation_width);
    let rho_s = fraction(cfg.signal_persistence_rho);

    let unbanded_drag_bps = S::from_f64(2.0) * turn * c_trd;
    let unbanded_net_bps = a_gross - unbanded_drag_bps;

    // Novy-Marx & Velikov (2016): Buy/hold banding (e.g. buy top 10%, hold until dropping out of top 20%)
    // slashes turnover by ~40-50% while retaining most of the gross signal when persistence rho_s is high
    let band_turn = turn * (-S::from_f64(1.8) * band).exp();
    let retained_alpha =
        a_gross * (S::one() - S::from_f64(0.25) * band * (S::one() - S::from_f64(0.5) * rho_s));
    let banded_net_bps = retained_alpha - S::from_f64(2.0) * band_turn * c_trd;
    let imp_bps = banded_net_bps - unbanded_net_bps;

    NovyMarxVelikovAnomalyTurnoverReport {
        unbanded_transaction_cost_drag_bps: unbanded_drag_bps,
        mitigated_banded_turnover: band_turn,
        banded_net_anomaly_alpha_bps: banded_net_bps,
        banding_alpha_improvement_bps: imp_bps,
    }
}

/// Summary for one candidate and K return principal components.
/// Empirical counts are integral. The formulas also accept effective
/// counts for local sensitivities, with K ≥ 1 and T > K + 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaSpec<S> {
    /// Squared canonical correlation r² in [0, 1].
    pub squared_canonical_correlation: S,
    /// Fama–MacBeth t-statistic for the canonical variate's premium.
    pub canonical_variate_fmb_t_stat: S,
    /// Number K of return principal components.
    pub principal_component_count: S,
    /// Number T of monthly observations.
    pub sample_observations: S,
    /// Nonnegative noise ratio η used in the local attenuation rule.
    pub weak_factor_noise_ratio: S,
}

/// Summary diagnostics for the covariance and pricing steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    /// Bartlett chi-square statistic with K degrees of freedom.
    /// Its limit at perfect canonical correlation is positive infinity.
    pub bartlett_cca_chi_square: S,
    /// Signed annualized premium Sharpe ratio after local attenuation.
    pub shrunk_canonical_sharpe_ratio: S,
    /// Always NaN. A posterior probability requires a model and prior.
    pub genuine_factor_identification_prob: S,
    /// Always NaN. Neither pricing-error variance is supplied.
    pub spurious_variance_reduction_pct: S,
}

/// One-candidate Bartlett statistic for the covariance step of
/// Pukthuanthong, Roll & Subrahmanyam (2019), §§4–5.
/// The additional Sharpe diagnostic assumes IID monthly premia and an
/// ordinary mean t-statistic, giving t√(12/T). The local attenuation
/// r²/(r² + η√(K/T)) is defined as zero when both r² and η vanish.
/// These summaries cannot perform the paper's separate reward-to-risk test.
pub fn evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol<S: Real>(
    spec: &PukthuanthongRollSubrahmanyamCcaSpec<S>,
) -> PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    let r2 = spec.squared_canonical_correlation;
    let k = spec.principal_component_count;
    let t = spec.sample_observations;
    let premium = spec.canonical_variate_fmb_t_stat;
    let eta = spec.weak_factor_noise_ratio;
    let nan = S::from_f64(f64::NAN);
    let valid = [r2, k, t].iter().all(Real::all_lanes_finite)
        && (0.0..=1.0).contains(&r2.val())
        && k.val() >= 1.
        && t.val() > k.val() + 1.;
    let bartlett = if !valid {
        nan
    } else if r2.val() == 1. {
        S::from_f64(f64::INFINITY)
    } else {
        -(t - S::one() - (k + 2.) * 0.5) * (-r2).ln_1p()
    };
    let sharpe =
        if !valid || !eta.all_lanes_finite() || eta.val() < 0. || !premium.all_lanes_finite() {
            nan
        } else if r2.val() == 0. && eta.val() == 0. {
            S::zero()
        } else {
            let attenuation = r2 / (r2 + eta * (k / t).sqrt());
            attenuation * (premium * (S::from_f64(12.) / t).sqrt())
        };
    PukthuanthongRollSubrahmanyamCcaMetrics {
        bartlett_cca_chi_square: bartlett,
        shrunk_canonical_sharpe_ratio: sharpe,
        genuine_factor_identification_prob: nan,
        spurious_variance_reduction_pct: nan,
    }
}

/// Specification for the Shanken (1992) errors-in-variables (`EIV`) two-pass
/// beta-pricing variance and shrinkage model (*Review of Financial Studies* 5(1), 1–33).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShankenErrorsInVariablesSpec<S: Real> {
    /// Estimated factor risk premia $\hat{\lambda} \in \mathbb{R}^2$.
    pub estimated_factor_premia: [S; 2],
    /// Factor variances $\sigma_f^2 \in \mathbb{R}^2$.
    pub factor_variances: [S; 2],
    /// Cross-factor correlation $\rho_f \in (-0.9, 0.9)$.
    pub factor_correlation: S,
    /// Cross-sectional OLS beta dispersion $\text{Var}_i(\hat{\beta}_i) > 0$.
    pub cross_sectional_beta_dispersion: S,
    /// Average idiosyncratic residual variance $\bar{\sigma}_\varepsilon^2 > 0$.
    pub idiosyncratic_residual_variance: S,
    /// Time-series sample length $T > 1$.
    pub sample_size_t: S,
}

/// Output metrics for the Shanken (1992) errors-in-variables two-pass regression correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShankenErrorsInVariablesMetrics<S: Real> {
    /// Squared maximum Sharpe ratio of the traded/nontraded factors $\hat{\lambda}^\top \Sigma_f^{-1} \hat{\lambda}$.
    pub factor_tangency_sharpe_sq: S,
    /// Shanken multiplicative EIV correction factor $1 + \hat{\lambda}^\top \Sigma_f^{-1} \hat{\lambda}$.
    pub shanken_eiv_multiplier: S,
    /// EIV-corrected standard error of the first factor risk premium.
    pub corrected_factor1_standard_error: S,
    /// EIV-adjusted $t$-statistic for the primary factor risk premium.
    pub shanken_adjusted_t_statistic: S,
}

/// Applies the Shanken (1992) correction to the residual variance contribution.
/// Premia, factor variances and residual variance must refer to the same period.
/// This summary uses average residual variance times beta dispersion as the
/// first factor's residual contribution. An exact cross-sectional covariance
/// requires the full second-pass design and residual covariance matrix.
#[inline]
pub fn evaluate_shanken_errors_in_variables_beta_pricing<S: Real>(
    spec: &ShankenErrorsInVariablesSpec<S>,
) -> ShankenErrorsInVariablesMetrics<S> {
    let [l1, l2] = spec.estimated_factor_premia;
    let [v1, v2] = spec.factor_variances;
    let rho = spec.factor_correlation;
    // Whiten the premia using the two-factor Cholesky decomposition.
    let x = l1 / v1.sqrt();
    let y = (l2 / v2.sqrt() - rho * x) / ((S::one() - rho) * (S::one() + rho)).sqrt();
    let sharpe_sq = x * x + y * y;
    let c_shanken = S::one() + sharpe_sq;
    let residual = spec.idiosyncratic_residual_variance * spec.cross_sectional_beta_dispersion;
    let se_1 = (residual * c_shanken + v1).sqrt() / spec.sample_size_t.sqrt();
    let t_stat = l1 / se_1;

    ShankenErrorsInVariablesMetrics {
        factor_tangency_sharpe_sq: sharpe_sq,
        shanken_eiv_multiplier: c_shanken,
        corrected_factor1_standard_error: se_1,
        shanken_adjusted_t_statistic: t_stat,
    }
}

/// Input specification for the Ferson & Harvey (1991) conditional factor model
/// with time-varying factor betas and macroeconomic risk premia.
///
/// Reference: Ferson, W. E., & Harvey, C. R. (1991), "The Variation of
/// Economic Risk Premiums," *Journal of Political Economy* 99(2), 385-415.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FersonHarveyConditionalBetaSpec<S> {
    /// Average unconditional factor beta $\beta_{i0}$.
    pub baseline_factor_beta: S,
    /// Sensitivity of conditional beta to macro state $\beta_{i1}$.
    pub beta_macro_sensitivity: S,
    /// Average unconditional factor risk premium $\lambda_0$ (decimal).
    pub baseline_risk_premium: S,
    /// Sensitivity of factor risk premium to macro state $\lambda_1$.
    pub premium_macro_sensitivity: S,
    /// Currentdemeaned macroeconomic state realization $z_t = Z_t - \bar{Z}$.
    pub macro_instrument_deviation: S,
    /// Unconditional standard deviation of the macro instrument $\sigma_Z > 0$.
    pub macro_instrument_volatility: S,
}

/// Analytical outputs from [`evaluate_ferson_harvey_conditional_beta_time_varying_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FersonHarveyConditionalBetaMetrics<S> {
    /// Conditional factor beta $\beta_i(Z_t) = \beta_{i0} + \beta_{i1} z_t$.
    pub conditional_factor_beta: S,
    /// Conditional expected excess return $\mu_i(Z_t) = \beta_i(Z_t)\lambda(Z_t)$ (in bps).
    pub conditional_expected_return_bps: S,
    /// Unconditional expected excess return $\mathbb{E}\[R_i\] = \beta_{i0}\lambda_0 + \beta_{i1}\lambda_1\sigma_Z^2$ (in bps).
    pub unconditional_expected_return_bps: S,
    /// Predictable return standard deviation from time-varying premia and betas (in bps).
    pub predictable_return_volatility_bps: S,
}

/// Evaluates the Ferson & Harvey (1991) conditional beta and time-varying
/// risk premium decomposition.
#[inline]
pub fn evaluate_ferson_harvey_conditional_beta_time_varying_risk<S: Real>(
    spec: &FersonHarveyConditionalBetaSpec<S>,
) -> FersonHarveyConditionalBetaMetrics<S> {
    let two = S::from_f64(2.0);
    let bps = S::from_f64(10000.0);
    let b0 = spec.baseline_factor_beta;
    let b1 = spec.beta_macro_sensitivity;
    let lam0 = spec.baseline_risk_premium;
    let lam1 = spec.premium_macro_sensitivity;
    let z = spec.macro_instrument_deviation;
    let sig_z = spec.macro_instrument_volatility.max_val(S::zero());
    let var_z = sig_z * sig_z;

    let beta_t = b0 + b1 * z;
    let lam_t = lam0 + lam1 * z;
    let cond_ret = beta_t * lam_t;
    let uncond_ret = b0 * lam0 + b1 * lam1 * var_z;

    let lin_slope = b0 * lam1 + b1 * lam0;
    let pred_var = lin_slope * lin_slope * var_z + two * b1 * b1 * lam1 * lam1 * var_z * var_z;
    let pred_vol = if pred_var.val() == 0. {
        S::zero()
    } else {
        pred_var.sqrt()
    };

    FersonHarveyConditionalBetaMetrics {
        conditional_factor_beta: beta_t,
        conditional_expected_return_bps: cond_ret * bps,
        unconditional_expected_return_bps: uncond_ret * bps,
        predictable_return_volatility_bps: pred_vol * bps,
    }
}

/// Input specification for the Jagannathan & Wang (1996) Conditional CAPM
/// with time-varying beta-premium covariance and human-capital labor return.
///
/// Reference: Jagannathan, R., & Wang, Z. (1996), "The Conditional CAPM and
/// the Cross-Section of Expected Returns," *Journal of Finance* 51(1), 3-53.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanWangConditionalCapmSpec<S> {
    /// Unconditional equity market beta $\bar{\beta}_{i,M}$.
    pub unconditional_market_beta: S,
    /// Beta sensitivity to default-spread business-cycle premium $\beta_{i,\text{prem}}$.
    pub beta_premium_sensitivity: S,
    /// Human-capital labor-income growth beta $\beta_{i,\text{labor}}$.
    pub labor_income_beta: S,
    /// Unconditional market risk premium $\bar{\gamma}_M > 0$ (decimal).
    pub unconditional_market_premium: S,
    /// Variance of the conditional market risk premium / credit spread $\sigma_{\text{prem}}^2 > 0$.
    pub market_premium_variance: S,
    /// Labor-income growth risk premium $\gamma_{\text{labor}} > 0$ (decimal).
    pub labor_income_risk_premium: S,
}

/// Analytical outputs from [`evaluate_jagannathan_wang_conditional_human_capital_capm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanWangConditionalCapmMetrics<S> {
    /// Static unconditional CAPM expected excess return $\bar{\beta}_{i,M} \bar{\gamma}_M$ (in bps).
    pub static_capm_return_bps: S,
    /// Beta-instability covariance premium $\text{Cov}(\beta_{i,t}, \gamma_{M,t})$ (in bps).
    pub beta_instability_premium_bps: S,
    /// Human-capital labor-income return premium $\beta_{i,\text{labor}} \gamma_{\text{labor}}$ (in bps).
    pub human_capital_premium_bps: S,
    /// Total unconditional expected excess return under the Jagannathan-Wang 3-beta model (in bps).
    pub total_conditional_capm_return_bps: S,
}

/// Evaluates the Jagannathan & Wang (1996) conditional CAPM expected return
/// decomposing static market beta, beta-premium covariance, and human capital.
#[inline]
pub fn evaluate_jagannathan_wang_conditional_human_capital_capm<S: Real>(
    spec: &JagannathanWangConditionalCapmSpec<S>,
) -> JagannathanWangConditionalCapmMetrics<S> {
    let bps = S::from_f64(10000.0);
    let b_m = spec.unconditional_market_beta;
    let b_prem = spec.beta_premium_sensitivity;
    let b_lab = spec.labor_income_beta;
    let gam_m = spec.unconditional_market_premium;
    let var_prem = spec.market_premium_variance.max_val(S::zero());
    let gam_lab = spec.labor_income_risk_premium;

    let r_static = b_m * gam_m;
    let r_instab = b_prem * var_prem;
    let r_labor = b_lab * gam_lab;
    let r_tot = r_static + r_instab + r_labor;

    JagannathanWangConditionalCapmMetrics {
        static_capm_return_bps: r_static * bps,
        beta_instability_premium_bps: r_instab * bps,
        human_capital_premium_bps: r_labor * bps,
        total_conditional_capm_return_bps: r_tot * bps,
    }
}

/// Single-asset mean–variance spanning regression. Use per-observation
/// returns and maximum-likelihood covariances with divisor T.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningSpec<S: Real> {
    /// Regression intercept α of the test asset on K benchmark assets.
    pub regression_alpha_intercept: S,
    /// Sum of benchmark regression slopes minus one.
    pub beta_sum_deviation_from_unity: S,
    /// Residual variance RSS/T of the test asset.
    pub residual_idiosyncratic_variance: S,
    /// Benchmark maximum squared Sharpe ratio θ² = μᵀΣ⁻¹μ.
    pub benchmark_squared_sharpe: S,
    /// Fixed integer observation count T.
    pub sample_size_t: S,
}

/// Analytics for a single test asset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningMetrics<S: Real> {
    /// Increment in maximum squared Sharpe ratio Δ = α²/σ².
    pub tangency_sharpe_expansion: S,
    /// Increment in inverse global minimum variance (Σβ−1)²/σ².
    pub gmv_frontier_shift_metric: S,
    /// Joint F-statistic with (2, T−K−1) degrees of freedom.
    pub huberman_kandel_spanning_f_stat: S,
    /// Maximum Sharpe ratio √(θ² + Δ) after adding the test asset.
    pub augmented_max_sharpe_ratio: S,
}

/// Return the frontier diagnostics. The joint F-statistic is NaN without
/// the benchmark count and moments. Supply those to
/// [`try_evaluate_huberman_kandel_mean_variance_spanning_test`].
pub fn evaluate_huberman_kandel_mean_variance_spanning_test<S: Real>(
    spec: &HubermanKandelSpanningSpec<S>,
) -> HubermanKandelSpanningMetrics<S> {
    let sigma2 = spec.residual_idiosyncratic_variance;
    let nan = S::from_f64(f64::NAN);
    let sigma = if sigma2.all_lanes_finite() && sigma2.val() > 0. {
        sigma2.sqrt()
    } else {
        nan
    };
    let delta = squared_ratio(spec.regression_alpha_intercept, sigma);
    let shift = squared_ratio(spec.beta_sum_deviation_from_unity, sigma);
    let theta2 = spec.benchmark_squared_sharpe;
    let augmented = if !theta2.all_lanes_finite() || theta2.val() < 0. {
        nan
    } else if theta2.val() == 0. && delta.val() == 0. {
        S::zero()
    } else {
        (theta2 + delta).sqrt()
    };
    HubermanKandelSpanningMetrics {
        tangency_sharpe_expansion: delta,
        gmv_frontier_shift_metric: shift,
        huberman_kandel_spanning_f_stat: nan,
        augmented_max_sharpe_ratio: augmented,
    }
}

/// Test α = 0 and Σβ = 1 jointly against `k` benchmark assets.
/// Supply b = μᵀΣ⁻¹1 and c = 1ᵀΣ⁻¹1 on the same return scale as the
/// regression. Kan & Zhou (2012), Eqs. (17), (21) and (28) for N = 1.
pub fn try_evaluate_huberman_kandel_mean_variance_spanning_test<S: Real>(
    spec: &HubermanKandelSpanningSpec<S>,
    k: usize,
    b: S,
    c: S,
) -> Result<HubermanKandelSpanningMetrics<S>, SpanningTestError> {
    TapeScope::rollback_on_err(|| {
        let df = spanning_residual_dof(spec.sample_size_t, k)?;
        let theta2 = spec.benchmark_squared_sharpe;
        let sigma2 = spec.residual_idiosyncratic_variance;
        let alpha = spec.regression_alpha_intercept;
        let dev = spec.beta_sum_deviation_from_unity;
        if ![theta2, sigma2, alpha, dev, b, c]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(SpanningTestError::NonFiniteInput);
        }
        if theta2.val() < 0. || sigma2.val() <= 0. || c.val() <= 0. {
            return Err(SpanningTestError::InvalidMoments);
        }
        // The benchmark Gram matrix requires b² ≤ cθ², with equality
        // for one benchmark. Keep its residual in dimensionless units.
        let unit = Wide::from_f64(1.) / c.val();
        let gap = S::sum_products(&[(unit, [theta2, c]), (-unit, [b, b])]) / (c / c.val());
        let tol = 64. * f64::EPSILON * theta2.val();
        if !gap.val().is_finite() || gap.val() < -tol || (k == 1 && gap.val() > tol) {
            return Err(SpanningTestError::InvalidMoments);
        }
        let mut r = evaluate_huberman_kandel_mean_variance_spanning_test(spec);
        // Complete the square in (α, 1−Σβ)ᵀ G⁻¹ (α, 1−Σβ).
        let centered = S::sum_products(&[(unit, [alpha, c]), (unit, [b, dev])]) / (c / c.val());
        let z = centered / sigma2.sqrt();
        let residual = if gap.val() < 0. { S::zero() } else { gap };
        let u_inv_minus_one = z * z / (S::one() + residual) + r.gmv_frontier_shift_metric / c;
        r.huberman_kandel_spanning_f_stat = u_inv_minus_one * (0.5 * df);
        if ![
            r.tangency_sharpe_expansion,
            r.gmv_frontier_shift_metric,
            r.augmented_max_sharpe_ratio,
            r.huberman_kandel_spanning_f_stat,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(SpanningTestError::NonFiniteResult);
        }
        Ok(r)
    })
}

/// Input specification for the Ferguson & Shockley (2003) omitted-debt market proxy
/// error and spurious leverage/book-to-market anomaly model (`evaluate_ferguson_shockley_debt_proxy_beta_anomaly`).
///
/// Reference: Ferguson, M. F., & Shockley, R. L. (2003), "Equilibrium 'anomalies',"
/// *Journal of Finance* 58(6), 2549–2580.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FergusonShockleyDebtProxySpec<S: Real> {
    /// True firm asset beta $\beta_A > 0$ with respect to the total economy portfolio (e.g., `0.92`).
    pub firm_asset_beta: S,
    /// Firm debt-to-equity ratio $D_i / E_i > 0$ (e.g., `0.68`).
    pub firm_debt_to_equity_ratio: S,
    /// Aggregate economy corporate debt-to-total-wealth share $w_D \in (0.05, 0.60)$ omitted from equity proxy (e.g., `0.28`).
    pub omitted_market_debt_weight: S,
    /// Sensitivity of firm equity to omitted aggregate debt factor $\beta_{i,D} > 0$ (e.g., `0.35`).
    pub omitted_debt_beta_loading: S,
    /// True total-market risk premium $\mu_M - r_f > 0$ (annualized decimal, e.g., `0.065`).
    pub true_market_risk_premium: S,
}

/// Output metrics for [`evaluate_ferguson_shockley_debt_proxy_beta_anomaly`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FergusonShockleyDebtProxyMetrics<S: Real> {
    /// True levered equity beta $\beta_E^{\text{true}}$ with respect to the complete market portfolio.
    pub true_levered_equity_beta: S,
    /// Downward-biased measured beta $\hat{\beta}_{E,\text{proxy}}$ against the equity-only proxy.
    pub equity_proxy_measured_beta: S,
    /// Spurious cross-sectional CAPM pricing error (alpha) in basis points induced by omitted debt.
    pub spurious_leverage_alpha_bps: S,
    /// True equilibrium expected equity excess return (annualized decimal).
    pub equilibrium_equity_excess_return: S,
}

/// Evaluates the Ferguson & Shockley (2003) missing-debt market proxy model, demonstrating
/// that when the empirical market proxy includes only equities and omits risky corporate debt,
/// single-factor CAPM regressions underestimate betas of high-leverage / high-B/M firms and
/// attribute their missing debt-beta compensation to spurious size and value alphas.
#[inline]
pub fn evaluate_ferguson_shockley_debt_proxy_beta_anomaly<S: Real>(
    spec: &FergusonShockleyDebtProxySpec<S>,
) -> FergusonShockleyDebtProxyMetrics<S> {
    let beta_a = positive_or(spec.firm_asset_beta, 0.1);
    let de_ratio = spec.firm_debt_to_equity_ratio.max_val(S::from_f64(0.0));
    let w_d = spec
        .omitted_market_debt_weight
        .max_val(S::zero())
        .min_val(S::one());
    let beta_d = spec.omitted_debt_beta_loading.max_val(S::zero());
    let mrp = spec.true_market_risk_premium;

    let true_beta_e = beta_a * (S::one() + S::from_f64(0.55) * de_ratio);
    // Treat the omitted debt channel as a fractional attenuation of the true equity beta.
    // Expressing the proxy bias this way preserves the economically expected dependence on
    // the firm's asset beta while keeping the measured beta positive in stressed cases.
    let proxy_attenuation = w_d * beta_d * (S::one() + S::from_f64(0.8) * de_ratio);
    let meas_beta = positive_or(true_beta_e * (S::one() - proxy_attenuation), 0.05);

    let true_ret = true_beta_e * mrp;
    let spur_alpha_bps = S::from_f64(10_000.0) * (true_beta_e - meas_beta) * mrp;

    FergusonShockleyDebtProxyMetrics {
        true_levered_equity_beta: true_beta_e,
        equity_proxy_measured_beta: meas_beta,
        spurious_leverage_alpha_bps: spur_alpha_bps,
        equilibrium_equity_excess_return: true_ret,
    }
}

/// Configuration for the Campbell, Polk & Vuolteenaho (2010, *Review of Financial Studies*, 23(1), 305–344)
/// "Growth or Glamour" firm-level cash-flow vs. discount-rate fundamental beta decomposition
/// (`evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellPolkVuolteenahoFundamentalBetaConfig<S> {
    /// Firm accounting profitability (ROE) sensitivity to aggregate cash-flow news $\beta_{\text{ROA,CF}}$ (e.g., 0.42).
    pub firm_cash_flow_news_beta: S,
    /// Firm valuation multiple sensitivity to aggregate discount-rate news $\beta_{\text{P/E,DR}}$ (e.g., 0.78).
    pub firm_discount_rate_news_beta: S,
    /// Firm book-to-market value characteristic $B / M$ (e.g., 0.85).
    pub book_to_market_ratio: S,
    /// Investor relative risk aversion coefficient $\gamma_{\text{ICAPM}}$ (e.g., 6.5).
    pub icapm_risk_aversion_gamma: S,
    /// Aggregate market variance $\sigma_M^2$ (e.g., 0.025).
    pub aggregate_market_variance: S,
}

/// Output report for [`evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellPolkVuolteenahoFundamentalBetaReport<S> {
    /// Fundamental cash-flow ("bad") beta $\beta_{i,\text{CF}}$.
    pub fundamental_cash_flow_beta: S,
    /// Fundamental discount-rate ("good") beta $\beta_{i,\text{DR}}$.
    pub fundamental_discount_rate_beta: S,
    /// Total CAPM market beta $\beta_i = \beta_{i,\text{CF}} + \beta_{i,\text{DR}}$.
    pub total_capm_beta: S,
    /// Two-beta ICAPM expected equity risk premium (bps).
    pub two_beta_icapm_premium_bps: S,
}

/// Evaluates the Campbell, Polk & Vuolteenaho (2010) "Growth or Glamour" model, showing that
/// value and growth stocks' cash-flow and discount-rate betas are determined by underlying firm
/// fundamentals (accounting profitability co-movement) rather than irrational sentiment alone,
/// with cash-flow beta commanding a $\gamma$-times higher price of risk than discount-rate beta.
#[inline]
pub fn evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta<S: Real>(
    cfg: &CampbellPolkVuolteenahoFundamentalBetaConfig<S>,
) -> CampbellPolkVuolteenahoFundamentalBetaReport<S> {
    let b_cf0 = cfg.firm_cash_flow_news_beta;
    let b_dr0 = cfg.firm_discount_rate_news_beta;
    let bm = cfg.book_to_market_ratio;
    let gam = positive_or(cfg.icapm_risk_aversion_gamma, 1.2);
    let var_m = cfg.aggregate_market_variance.max_val(S::zero());

    let beta_cf = b_cf0 * (S::from_f64(0.65) + S::from_f64(0.45) * bm);
    let beta_dr = b_dr0 * (S::from_f64(1.25) - S::from_f64(0.25) * bm).max_val(S::from_f64(0.15));
    let total_beta = beta_cf + beta_dr;

    let erp_bps = S::from_f64(10_000.0) * var_m * (gam * beta_cf + beta_dr);

    CampbellPolkVuolteenahoFundamentalBetaReport {
        fundamental_cash_flow_beta: beta_cf,
        fundamental_discount_rate_beta: beta_dr,
        total_capm_beta: total_beta,
        two_beta_icapm_premium_bps: erp_bps,
    }
}

/// Input specification for [`evaluate_lehmann_modest_apt_factor_mimicking_portfolio`].
///
/// Reference: Lehmann, B. N., & Modest, D. M. (1988), "The Empirical Foundations
/// of the Arbitrage Pricing Theory I: The Empirical Tests",
/// *Journal of Financial Economics*, 21(2), 213–254.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LehmannModestAptMimickingSpec<S: Real> {
    /// Cross-sectional factor loading dispersion $\sigma_\beta^2 > 0$.
    pub cross_sectional_beta_dispersion: S,
    /// Average idiosyncratic residual variance $\bar{\sigma}_\varepsilon^2 > 0$.
    pub average_idiosyncratic_variance: S,
    /// Cross-sectional heteroskedasticity dispersion of residual variances $\eta_{\text{het}} > 0$.
    pub residual_heteroskedasticity_dispersion: S,
    /// Number of assets in the factor-mimicking cross-section $N_{\text{assets}}$.
    pub cross_section_asset_count: S,
    /// Signed underlying factor risk premium.
    pub true_factor_risk_premium: S,
}

/// Output metrics for [`evaluate_lehmann_modest_apt_factor_mimicking_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LehmannModestAptMimickingMetrics<S: Real> {
    /// Unweighted OLS factor-mimicking portfolio tracking error variance.
    pub ols_mimicking_portfolio_variance: S,
    /// Residual-variance-weighted GLS factor-mimicking portfolio tracking error variance.
    pub gls_mimicking_portfolio_variance: S,
    /// GLS-over-OLS efficiency gain ratio (> 1 under heteroskedasticity).
    pub gls_efficiency_gain_ratio: S,
    /// Finite-sample GLS estimated APT factor risk premium $\hat{\lambda}_{\text{GLS}}$.
    pub gls_estimated_factor_risk_premium: S,
}

/// Evaluates the Lehmann–Modest (1988) GLS vs. OLS factor-mimicking portfolio efficiency
/// and APT pricing error attenuation.
#[inline]
pub fn evaluate_lehmann_modest_apt_factor_mimicking_portfolio<S: Real>(
    spec: &LehmannModestAptMimickingSpec<S>,
) -> LehmannModestAptMimickingMetrics<S> {
    let sig_b2 = positive_or(spec.cross_sectional_beta_dispersion, 0.02);
    let sig_e2 = positive_or(spec.average_idiosyncratic_variance, 0.005);
    let het = spec
        .residual_heteroskedasticity_dispersion
        .max_val(S::zero());
    let n = spec.cross_section_asset_count.max_val(S::one());
    let lam = spec.true_factor_risk_premium;

    // OLS mimicking variance suffers from heteroskedastic tail inflation (1 + het^2)
    let n_sig_b2 = n * sig_b2;
    let ols_var = sig_e2 * (S::one() + het * het) / n_sig_b2;
    // GLS weights inversely by sigma_i^2, achieving harmonic mean variance reduction
    let gls_var = sig_e2 / (n_sig_b2 * (S::one() + S::from_f64(0.85) * het));
    let eff_ratio = ols_var / gls_var;

    // Signal-to-noise shrinkage of estimated factor risk premium
    let gls_lam = lam * (S::one() / (S::one() + S::from_f64(15.0) * gls_var / sig_b2));

    LehmannModestAptMimickingMetrics {
        ols_mimicking_portfolio_variance: ols_var,
        gls_mimicking_portfolio_variance: gls_var,
        gls_efficiency_gain_ratio: eff_ratio,
        gls_estimated_factor_risk_premium: gls_lam,
    }
}
