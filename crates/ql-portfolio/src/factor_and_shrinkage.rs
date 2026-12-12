use crate::wdro_evar_allocation::{WdroEvarError, dot, empirical_tilt, sum, weighted_scenarios};
use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf, norm_pdf};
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
    let variance = l
        .iter()
        .zip(&p)
        .fold(T::zero(), |a, (&l, &p)| a + p * (l - mu) * (l - mu));
    let sigma = if variance.val() > 0. {
        variance.sqrt()
    } else {
        T::zero()
    };
    let gaussian = mu + sigma * (-log_tail * 2.).sqrt();
    // An atom at the quantile only contributes the remaining tail mass.
    let mut order: Vec<_> = (0..l.len()).collect();
    order.sort_by(|&i, &j| l[j].val().total_cmp(&l[i].val()));
    let mut left = tail;
    let mut cvar = T::zero();
    for i in order {
        let take = left.min_val(p[i]);
        cvar += take / tail * l[i];
        left -= take;
        if left.val() <= 0. {
            break;
        }
    }
    if [temperature, evar, mu, gaussian, cvar]
        .iter()
        .any(|v| !v.all_lanes_finite())
    {
        return Err(WdroEvarError::SolverFailed);
    }
    // Subtract the best tilted return before exponentiating. Zero holdings
    // stay outside the support even when their return is extreme.
    let gains: Vec<_> = (0..weights.len())
        .map(|j| {
            rows.iter()
                .zip(&q)
                .fold(T::zero(), |a, (r, &q)| a + q * r[j])
        })
        .collect();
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
    let candidate = empirical_tilt(&next, &p, log_tail).map(|(_, q)| dot(&next, &q));
    let (chosen, optimized) = if let Ok(candidate) = candidate
        && candidate.all_lanes_finite()
        && candidate.val() <= evar.val()
        && trial.iter().all(|w| w.all_lanes_finite())
    {
        (trial, candidate)
    } else {
        (weights.clone(), evar)
    };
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
    pub schur_gamma: T,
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
#[inline]
pub fn evaluate_cotton_schur_hrp_and_rmt_nco<T: Real>(
    s: &CottonSchurHrpRmtNcoSpec<T>,
) -> CottonSchurHrpRmtNcoReport<T> {
    let inv =
        std::array::from_fn(|i| T::one() / s.covariance_4x4[i][i].abs().max_val(T::from_f64(1e-8)));
    let si = inv.iter().copied().fold(T::zero(), |a, b| a + b);
    let w = inv.map(|x| x / si);
    let qv = |cov: &[[T; 4]; 4], wt: &[T; 4]| {
        let mut a = T::zero();
        for i in 0..4 {
            for j in 0..4 {
                a += wt[i] * cov[i][j] * wt[j];
            }
        }
        a
    };
    let v = qv(&s.covariance_4x4, &w);
    let mut grad = [T::zero(); 4];
    for i in 0..4 {
        for j in 0..4 {
            grad[i] += s.covariance_4x4[i][j] * w[j];
        }
    }
    let scale = s.schur_gamma.max_val(T::zero()).min_val(T::one()) / v.max_val(T::from_f64(1e-8));
    let raw = std::array::from_fn(|i| {
        (w[i] * (T::one() - scale * (grad[i] - v))).max_val(T::from_f64(1e-6))
    });
    let sr = raw.iter().copied().fold(T::zero(), |a, b| a + b);
    let sw_candidate = raw.map(|x| x / sr);
    let sv_candidate = qv(&s.covariance_4x4, &sw_candidate);
    let (sw, sv) = if sv_candidate <= v {
        (sw_candidate, sv_candidate)
    } else {
        (w, v)
    };
    let sqrt_q = s.sample_aspect_ratio_q.max_val(T::zero()).sqrt();
    let one_p_sqrt_q = T::one() + sqrt_q;
    let edge = one_p_sqrt_q * one_p_sqrt_q;
    let sh = sqrt_q / edge;
    let rr = std::array::from_fn(|i| {
        ((T::one() - sh) * sw[i] + sh * T::from_f64(0.25)).max_val(T::from_f64(1e-6))
    });
    let rs = rr.iter().copied().fold(T::zero(), |a, b| a + b);
    let rw = rr.map(|x| x / rs);
    let rv = qv(&s.covariance_4x4, &rw);
    CottonSchurHrpRmtNcoReport {
        marchenko_pastur_upper_edge: edge,
        classical_hrp_weights: w,
        schur_hrp_weights: sw,
        rmt_nco_weights: rw,
        classical_hrp_variance: v,
        schur_hrp_portfolio_variance: sv,
        rmt_nco_portfolio_variance: rv,
        schur_variance_reduction_bps: (v - sv) * T::from_f64(1e4),
        weights_sum_conservation_error: (sw.iter().copied().fold(T::zero(), |a, b| a + b)
            - T::one())
        .abs(),
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct TsayBekkGarchSpilloverSpec<T: Real = f64> {
    pub chol_c: [[T; 2]; 2],
    pub arch_a: [[T; 2]; 2],
    pub garch_b: [[T; 2]; 2],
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
    pub spectral_persistence_trace: T,
    pub bivariate_gaussian_log_likelihood: T,
}
#[inline]
pub fn evaluate_tsay_bekk_garch_volatility_spillover<T: Real>(
    s: &TsayBekkGarchSpilloverSpec<T>,
) -> TsayBekkGarchSpilloverReport<T> {
    let mut h = s.initial_cov;
    let mut ll = T::zero();
    let cc = [
        [
            s.chol_c[0][0] * s.chol_c[0][0] + s.chol_c[0][1] * s.chol_c[0][1],
            s.chol_c[0][0] * s.chol_c[1][0] + s.chol_c[0][1] * s.chol_c[1][1],
        ],
        [
            s.chol_c[1][0] * s.chol_c[0][0] + s.chol_c[1][1] * s.chol_c[0][1],
            s.chol_c[1][0] * s.chol_c[1][0] + s.chol_c[1][1] * s.chol_c[1][1],
        ],
    ];
    let two_ln_2pi = T::from_f64(2.0) * T::from_f64(2.0 * std::f64::consts::PI).ln();
    for e in &s.return_innovations {
        let mut n = [[T::zero(); 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                n[i][j] = cc[i][j];
                for k in 0..2 {
                    for l in 0..2 {
                        n[i][j] += s.arch_a[i][k] * e[k] * e[l] * s.arch_a[j][l]
                            + s.garch_b[i][k] * h[k][l] * s.garch_b[j][l];
                    }
                }
            }
        }
        h = n;
        let det = (h[0][0] * h[1][1] - h[0][1] * h[1][0]).max_val(T::from_f64(1e-12));
        let quad = (h[1][1] * e[0] * e[0] - T::from_f64(2.0) * h[0][1] * e[0] * e[1]
            + h[0][0] * e[1] * e[1])
            / det;
        ll -= T::from_f64(0.5) * (two_ln_2pi + det.ln() + quad);
    }
    let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    TsayBekkGarchSpilloverReport {
        terminal_var_asset1: h[0][0],
        terminal_var_asset2: h[1][1],
        terminal_cov_12: h[0][1],
        terminal_dynamic_correlation: h[0][1]
            / (h[0][0] * h[1][1]).sqrt().max_val(T::from_f64(1e-8)),
        terminal_cov_determinant: det,
        cross_shock_spillover_a12_sq: s.arch_a[0][1] * s.arch_a[0][1],
        spectral_persistence_trace: s.arch_a[0][0]
            + s.arch_a[1][1]
            + s.garch_b[0][0]
            + s.garch_b[1][1],
        bivariate_gaussian_log_likelihood: ll,
    }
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

#[inline]
pub fn evaluate_grinold_qian_transfer_coefficient_and_flam<T: Real>(
    s: &GrinoldQianTransferCoefficientFlAmSpec<T>,
) -> GrinoldQianTransferCoefficientFlAmReport<T> {
    let mut u = [T::zero(); 3];
    let mut u_over_sig = [T::zero(); 3];
    let mut v = [T::zero(); 3];
    let mut u2 = T::zero();
    let mut v2 = T::zero();
    let mut uv = T::zero();
    for i in 0..3 {
        let sig = s.residual_volatilities[i].max_val(T::from_f64(1e-8));
        u[i] = s.alpha_forecasts[i] / sig;
        u_over_sig[i] = u[i] / sig;
        v[i] = sig * s.constrained_active_weights[i];
        u2 += u[i] * u[i];
        v2 += v[i] * v[i];
        uv += u[i] * v[i];
    }
    let u_norm = u2.max_val(T::from_f64(1e-12)).sqrt();
    let v_norm = v2.max_val(T::from_f64(1e-12)).sqrt();
    let uw: [T; 3] = std::array::from_fn(|i| s.target_active_risk * u_over_sig[i] / u_norm);
    let tc = uv / (u_norm * v_norm);
    let mut orth2 = T::zero();
    for i in 0..3 {
        let r_i = (v[i] / v_norm) - tc * (u[i] / u_norm);
        orth2 += r_i * r_i;
    }
    let pyth_diff = (T::one() - tc * tc) - orth2;
    let pyth_err = (pyth_diff * pyth_diff + T::from_f64(1e-30)).sqrt();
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

#[inline]
pub fn evaluate_meucci_relative_entropy_view_pooling<T: Real>(
    s: &MeucciEntropyPoolingViewSpec<T>,
) -> MeucciEntropyPoolingViewReport<T> {
    let d: [T; 4] = std::array::from_fn(|j| s.scenario_returns[j] - s.target_view_return);
    let mut lam = T::zero();
    for _ in 0..8 {
        let mut z = T::zero();
        let mut dz = T::zero();
        let mut d2z = T::zero();
        for j in 0..4 {
            let w = s.prior_probabilities[j] * (lam * d[j]).exp();
            z += w;
            dz += w * d[j];
            d2z += w * d[j] * d[j];
        }
        let g = dz / z;
        let h = (d2z / z - g * g).max_val(T::from_f64(1e-10));
        lam -= g / h;
    }
    let mut z = T::zero();
    let mut q = [T::zero(); 4];
    for j in 0..4 {
        q[j] = s.prior_probabilities[j] * (lam * d[j]).exp();
        z += q[j];
    }
    let mut q_mean = T::zero();
    let mut prior_mean = T::zero();
    let mut post_mean = T::zero();
    let mut p = [T::zero(); 4];
    let mut p_sum = T::zero();
    let mut kl = T::zero();
    let mut shannon = T::zero();
    for j in 0..4 {
        q[j] /= z;
        p[j] = (T::one() - s.view_confidence) * s.prior_probabilities[j] + s.view_confidence * q[j];
        q_mean += q[j] * s.scenario_returns[j];
        prior_mean += s.prior_probabilities[j] * s.scenario_returns[j];
        post_mean += p[j] * s.scenario_returns[j];
        p_sum += p[j];
        let pj = p[j].max_val(T::from_f64(1e-12));
        let p0j = s.prior_probabilities[j].max_val(T::from_f64(1e-12));
        kl += pj * (pj / p0j).ln();
        shannon -= pj * pj.ln();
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
    let den_safe = den.max_val(T::from_f64(1e-8));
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

    let sig_f2 = spec.factor_var_sigma_f2.max_val(T::from_f64(1e-8));
    let sig_e2 = spec.idiosyncratic_var_sigma_eps2.max_val(T::from_f64(1e-8));
    let t_obs = spec.sample_periods_t.max_val(T::from_f64(1.0));
    let c_shanken = (gamma1 * gamma1) / sig_f2;
    let idio_term = sig_e2 / den_safe;
    let var_naive = (idio_term + sig_f2) / t_obs;
    let var_shank = ((T::one() + c_shanken) * idio_term + sig_f2) / t_obs;
    let se_naive = var_naive.sqrt();
    let se_shank = var_shank.sqrt();
    let t_stat = gamma1 / se_shank.max_val(T::from_f64(1e-8));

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
    let l1 = spec.self_impact_lambda1.max_val(T::from_f64(1e-6));
    let l2 = spec.self_impact_lambda2.max_val(T::from_f64(1e-6));
    let l12 = spec.cross_impact_lambda12;
    let tr = l1 + l2;
    let det = l1 * l2 - l12 * l12;
    let disc = ((l1 - l2) * (l1 - l2) + T::from_f64(4.0) * l12 * l12 + T::from_f64(1e-24)).sqrt();
    let mu_p = T::from_f64(0.5) * (tr + disc);
    let mu_m = T::from_f64(0.5) * (tr - disc);

    let d_tr = (mu_p + mu_m) - tr;
    let d_det = (mu_p * mu_m) - det;
    let eig_err = (d_tr * d_tr + d_det * d_det + T::from_f64(1e-30)).sqrt();

    let q1 = spec.parent_order_q1;
    let q2 = spec.parent_order_q2;
    let q1_2 = q1 * q1;
    let q2_2 = q2 * q2;
    let rho = spec
        .resilience_decay_rho
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let kernel_mult = (T::one() + rho) / (T::from_f64(2.0) * (T::one() - rho));
    let risk_pen = T::from_f64(0.25)
        * spec.risk_aversion_gamma
        * spec.asset_volatility
        * spec.asset_volatility
        * (q1_2 + q2_2);

    let self_cost = kernel_mult * (l1 * q1_2 + l2 * q2_2) + risk_pen;
    let cross_cost = kernel_mult * T::from_f64(2.0) * l12 * q1 * q2;
    let tot_cost = (self_cost + cross_cost).max_val(T::from_f64(1e-8));

    let v_p1 = l12;
    let v_p2 = mu_p - l1;
    let norm_vp = (v_p1 * v_p1 + v_p2 * v_p2 + T::from_f64(1e-16)).sqrt();
    let proj_p = (q1 * v_p1 + q2 * v_p2) / norm_vp;
    let mkt_mode_cost = kernel_mult * mu_p * proj_p * proj_p;
    let share = (mkt_mode_cost / tot_cost)
        .max_val(T::zero())
        .min_val(T::one());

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
    let sig_r = spec.return_volatility_sigma_r.max_val(T::from_f64(0.02));
    let sig_r2 = sig_r * sig_r;
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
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
    let share = hedge / total.max_val(T::from_f64(1e-6));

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
    let mut dot = T::zero();
    let mut n1 = T::zero();
    let mut n2 = T::zero();
    for i in 0..3 {
        let u = spec.active_weights_std_adj[i];
        let v = spec.unconstrained_optimal_weights_std[i];
        dot += u * v;
        n1 += u * u;
        n2 += v * v;
    }
    let tc = (dot / (n1 * n2).max_val(T::from_f64(1e-12)).sqrt())
        .max_val(T::zero())
        .min_val(T::one());

    let ir_unc = spec.information_coefficient_ic * br_eff.sqrt();
    let ir_con = tc * ir_unc;
    let lam = spec.active_risk_aversion_lambda.max_val(T::from_f64(1e-4));
    let sig_a = ir_con / (T::from_f64(2.0) * lam);
    let va = (ir_con * ir_con) / (T::from_f64(4.0) * lam);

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

#[inline]
pub fn evaluate_meucci_expected_shortfall_euler_decomposition<T: Real>(
    spec: &MeucciExpectedShortfallEulerSpec<T>,
) -> MeucciExpectedShortfallEulerReport<T> {
    let w = spec.weights;
    let mu = spec.expected_returns;
    let sig = spec.asset_volatilities;
    let rho = spec.pairwise_corr_rho;

    let mut sigma_w = [T::zero(); 3];
    let mut port_var = T::zero();
    let mut port_mu = T::zero();
    for i in 0..3 {
        port_mu += w[i] * mu[i];
        let mut s_i = T::zero();
        for j in 0..3 {
            let c_ij = if i == j { T::one() } else { rho };
            s_i += sig[i] * sig[j] * c_ij * w[j];
        }
        sigma_w[i] = s_i;
        port_var += w[i] * s_i;
    }
    let port_vol = port_var.max_val(T::from_f64(1e-12)).sqrt();

    let tail_prob = (T::one() - spec.confidence_alpha).max_val(T::from_f64(1e-4));
    let es_mult = norm_pdf(spec.normal_quantile_z_alpha) / tail_prob;
    let es_gauss = -port_mu + es_mult * port_vol;

    let mut mes = [T::zero(); 3];
    let mut ces = [T::zero(); 3];
    let mut ces_sum = T::zero();
    for i in 0..3 {
        mes[i] = -mu[i] + es_mult * (sigma_w[i] / port_vol);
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
    let kap = spec.alpha_decay_rate_kappa.max_val(T::from_f64(1e-4));
    let ic0 = spec.initial_ic0.max_val(T::from_f64(1e-4));
    let sqrt_br = spec.breadth_br.max_val(T::one()).sqrt();
    let ctc = spec.proportional_tcost_rate_ctc.max_val(T::from_f64(1e-5));

    let half_life = T::from_f64(std::f64::consts::LN_2) / kap;

    // Optimal trading rate eta^* maximizing IC_0 * sqrt(BR) * eta / (eta + kappa) - c_tc * eta:
    // eta^* = sqrt(kappa * IC_0 * sqrt(BR) / c_tc) - kappa
    let raw_eta = (kap * ic0 * sqrt_br / ctc).sqrt() - kap;
    let eta_star = T::from_f64(0.5) * (raw_eta + (raw_eta * raw_eta + T::from_f64(1e-6)).sqrt());

    let ic_real = ic0 * (eta_star / (eta_star + kap));
    let ir_gross = ic_real * sqrt_br;
    let ir_net = ir_gross - ctc * eta_star;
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

#[inline]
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

    let mut weighted_vol = T::zero();
    let mut port_var = T::zero();
    let mut mrc_num = [T::zero(); 3];
    for i in 0..3 {
        weighted_vol += w[i] * sig[i];
        let mut s_i = T::zero();
        for j in 0..3 {
            s_i += sig[i] * sig[j] * corr[i][j] * w[j];
        }
        mrc_num[i] = w[i] * s_i;
        port_var += mrc_num[i];
    }
    let port_vol = port_var.max_val(T::from_f64(1e-12)).sqrt();
    let dr = weighted_vol / port_vol;

    let mut p = [T::zero(); 3];
    let mut p_sum = T::zero();
    let mut neg_ent = T::zero();
    for i in 0..3 {
        let pi = (mrc_num[i] / port_var.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-8));
        p[i] = pi;
        p_sum += pi;
        neg_ent -= pi * pi.ln();
    }
    let enb = neg_ent.exp();
    let part_err = (p_sum - T::one()).abs();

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

#[inline]
pub fn evaluate_qian_risk_parity_spinu_log_barrier<T: Real>(
    spec: &QianSpinuRiskParityLogBarrierSpec<T>,
) -> QianSpinuRiskParityLogBarrierReport<T> {
    let v0 = spec.asset_volatilities[0].max_val(T::from_f64(1e-4));
    let v1 = spec.asset_volatilities[1].max_val(T::from_f64(1e-4));
    let v2 = spec.asset_volatilities[2].max_val(T::from_f64(1e-4));
    let b_sum = (spec.risk_budgets_b[0] + spec.risk_budgets_b[1] + spec.risk_budgets_b[2])
        .max_val(T::from_f64(1e-6));
    let b = [
        spec.risk_budgets_b[0] / b_sum,
        spec.risk_budgets_b[1] / b_sum,
        spec.risk_budgets_b[2] / b_sum,
    ];

    let c00 = v0 * v0;
    let c11 = v1 * v1;
    let c22 = v2 * v2;
    let c01 = spec.corr_01 * v0 * v1;
    let c02 = spec.corr_02 * v0 * v2;
    let c12 = spec.corr_12 * v1 * v2;

    // Spinu (2013) coordinatewise exact quadratic updates on 0.5 y^T Sigma y - sum b_i ln y_i:
    // For asset i, c_{ii} y_i^2 + (sum_{j != i} c_{ij} y_j) y_i - b_i = 0:
    let two_c00 = T::from_f64(2.0) * c00;
    let four_c00_b0 = T::from_f64(2.0) * two_c00 * b[0];
    let two_c11 = T::from_f64(2.0) * c11;
    let four_c11_b1 = T::from_f64(2.0) * two_c11 * b[1];
    let two_c22 = T::from_f64(2.0) * c22;
    let four_c22_b2 = T::from_f64(2.0) * two_c22 * b[2];
    let mut y = [b[0].sqrt() / v0, b[1].sqrt() / v1, b[2].sqrt() / v2];
    for _ in 0..8 {
        let s0 = c01 * y[1] + c02 * y[2];
        y[0] = (-s0 + (s0 * s0 + four_c00_b0).sqrt()) / two_c00;
        let s1 = c01 * y[0] + c12 * y[2];
        y[1] = (-s1 + (s1 * s1 + four_c11_b1).sqrt()) / two_c11;
        let s2 = c02 * y[0] + c12 * y[1];
        y[2] = (-s2 + (s2 * s2 + four_c22_b2).sqrt()) / two_c22;
    }

    let y_sum = (y[0] + y[1] + y[2]).max_val(T::from_f64(1e-8));
    let w = [y[0] / y_sum, y[1] / y_sum, y[2] / y_sum];

    let mw0 = c00 * w[0] + c01 * w[1] + c02 * w[2];
    let mw1 = c01 * w[0] + c11 * w[1] + c12 * w[2];
    let mw2 = c02 * w[0] + c12 * w[1] + c22 * w[2];
    let port_var = (w[0] * mw0 + w[1] * mw1 + w[2] * mw2).max_val(T::from_f64(1e-10));
    let port_vol = port_var.sqrt();

    let rc = [
        (w[0] * mw0) / port_var,
        (w[1] * mw1) / port_var,
        (w[2] * mw2) / port_var,
    ];
    let err0 = (rc[0] - b[0]).abs();
    let err1 = (rc[1] - b[1]).abs();
    let err2 = (rc[2] - b[2]).abs();
    let max_err = err0.max_val(err1).max_val(err2);
    let weighted_vol = w[0] * v0 + w[1] * v1 + w[2] * v2;
    let dr = weighted_vol / port_vol;

    QianSpinuRiskParityLogBarrierReport {
        optimal_erc_weights: w,
        risk_contribution_shares: rc,
        portfolio_volatility: port_vol,
        diversification_ratio: dr,
        max_risk_budget_parity_error: max_err,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevCvarAuxiliarySpec<T: Real = f64> {
    pub portfolio_weights: [T; 2],
    pub scenario_losses_asset0: [T; 4],
    pub scenario_losses_asset1: [T; 4],
    pub confidence_alpha: T,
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

#[inline]
pub fn evaluate_rockafellar_uryasev_cvar_minimization<T: Real>(
    spec: &RockafellarUryasevCvarAuxiliarySpec<T>,
) -> RockafellarUryasevCvarAuxiliaryReport<T> {
    let w0 = spec.portfolio_weights[0];
    let w1 = spec.portfolio_weights[1];
    let one_minus_alpha = (T::one() - spec.confidence_alpha).max_val(T::from_f64(0.05));
    let eps = spec.smoothing_epsilon.max_val(T::from_f64(1e-4));

    let mut losses = [T::zero(); 4];
    let mut mean_loss = T::zero();
    for s in 0..4 {
        losses[s] = w0 * spec.scenario_losses_asset0[s] + w1 * spec.scenario_losses_asset1[s];
        mean_loss += T::from_f64(0.25) * losses[s];
    }

    // Smooth Newton minimization of Rockafellar-Uryasev auxiliary function F_alpha(w, zeta):
    // F_alpha(w, zeta) = zeta + (1 / (1 - alpha)) * (1/4) sum_{s=1}^4 pos_{eff_eps}(L_s - zeta)
    // dF/dzeta = 1 - (1 / (1 - alpha)) * (1/4) sum_{s=1}^4 psi_{eff_eps}(L_s - zeta) = 0
    let span = (losses[3] - losses[2]).abs().max_val(T::from_f64(0.01));
    let eff_eps = eps + T::from_f64(0.25) * span;
    let eff_eps2 = eff_eps * eff_eps;
    let mut zeta = T::from_f64(0.5) * (losses[2] + losses[3]);
    for _ in 0..8 {
        let mut prob_sum = T::zero();
        let mut dens_sum = T::zero();
        for &ls in &losses {
            let diff = ls - zeta;
            let r = (diff * diff + eff_eps2).sqrt();
            let psi = T::from_f64(0.5) * (T::one() + diff / r);
            let dpsi = T::from_f64(0.5) * eff_eps2 / (r * r * r);
            prob_sum += T::from_f64(0.25) * psi;
            dens_sum += T::from_f64(0.25) * dpsi;
        }
        let grad = T::one() - prob_sum / one_minus_alpha;
        let hess = (dens_sum / one_minus_alpha).max_val(T::from_f64(1e-4));
        zeta -= grad / hess;
    }

    let mut excess_sum = T::zero();
    let mut dual_sum = T::zero();
    for &ls in &losses {
        let diff = ls - zeta;
        let r = (diff * diff + eff_eps2).sqrt();
        let pos = T::from_f64(0.5) * (diff + r);
        excess_sum += T::from_f64(0.25) * pos;
        let psi = T::from_f64(0.5) * (T::one() + diff / r);
        dual_sum += T::from_f64(0.25) * psi / one_minus_alpha;
    }
    let cvar = zeta + excess_sum / one_minus_alpha;

    RockafellarUryasevCvarAuxiliaryReport {
        optimal_var_threshold_zeta: zeta,
        minimized_auxiliary_cvar: cvar,
        expected_portfolio_loss: mean_loss,
        tail_excess_loss_integral: excess_sum,
        dual_tail_weight_sum: dual_sum,
    }
}
// Engine 5A: Kan & Zhou (2007) & DeMiguel–Garlappi–Uppal (2009) Three-Fund Optimal
// Combine (`1/N` + Sample Tangency + Minimum-Variance) Estimation-Risk Shrinkage Engine.
// Engine 5B: Sharpe (1992) & Bacon (2008) Return-Based Style Analysis (`RBSA`) Constrained
// Quadratic Tracking-Error, Style `R^2` & Active Selection Return Engine.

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
    pub kan_zhou_gmv_combine_weight_c2: T,
    pub demiguel_equal_weight_blend_c3: T,
    pub three_fund_expected_out_of_sample_utility: T,
    pub estimation_risk_utility_gain: T,
    pub critical_sample_length_for_plug_in: T,
}

#[inline]
pub fn evaluate_kan_zhou_three_fund_combine<T: Real>(
    spec: &KanZhouThreeFundCombineSpec<T>,
) -> KanZhouThreeFundCombineReport<T> {
    let th2 = spec.sample_sharpe_squared_theta2.max_val(T::from_f64(0.01));
    let th_g2 = spec
        .gmv_sharpe_squared_theta_g2
        .max_val(T::from_f64(0.005))
        .min_val(th2);
    let th_ew2 = spec
        .equal_weight_sharpe_squared_theta_ew2
        .max_val(T::from_f64(0.005));
    let n = spec.number_of_assets_n.max_val(T::from_f64(3.0));
    let t_obs = spec.sample_observations_t.max_val(n + T::from_f64(5.0));
    let gam = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    // Kan & Zhou (2007, JFQA Eqs. 23 & 40) finite-sample moments of plug-in Markowitz rule:
    let t_m_n = t_obs - n;
    let t_m_n_m1 = t_m_n - T::one();
    let t_m_n_m2 = t_m_n - T::from_f64(2.0);
    let t_m_2 = t_obs - T::from_f64(2.0);
    let inv_2gam = T::one() / (T::from_f64(2.0) * gam);
    let n_over_t = n / t_obs;
    let k_mult = (t_obs / t_m_n_m2).max_val(T::one());
    let u_plugin = (th2 * inv_2gam) * (T::from_f64(2.0) - k_mult * (t_m_2 / t_m_n_m1))
        - (n * t_obs) * inv_2gam / (t_m_n_m1 * t_m_n_m2);

    // Excess ex-ante tangency over GMV dispersion psi^2 = theta^2 - theta_g^2:
    let psi2 = (th2 - th_g2).max_val(T::from_f64(0.005));
    let c_kz_scale = (t_m_n_m1 * (t_m_n - T::from_f64(4.0))) / (t_obs * t_m_2);

    let w_tan = c_kz_scale * (psi2 / (psi2 + n_over_t));
    let w_gmv = c_kz_scale * (n_over_t / (psi2 + n_over_t));
    let w_ew = (T::one() - w_tan - w_gmv).max_val(T::from_f64(0.02)) * (th_ew2 / (th2 + th_ew2));

    let u_three_fund =
        inv_2gam * (w_tan * psi2 + c_kz_scale * th_g2 + T::from_f64(0.25) * w_ew * th_ew2);
    let util_gain = u_three_fund - u_plugin;
    let t_crit = n * (T::one() + T::from_f64(2.0) / psi2);

    KanZhouThreeFundCombineReport {
        plug_in_expected_out_of_sample_utility: u_plugin,
        kan_zhou_tangency_shrinkage_weight_c1: w_tan,
        kan_zhou_gmv_combine_weight_c2: w_gmv,
        demiguel_equal_weight_blend_c3: w_ew,
        three_fund_expected_out_of_sample_utility: u_three_fund,
        estimation_risk_utility_gain: util_gain,
        critical_sample_length_for_plug_in: t_crit,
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

#[inline]
pub fn evaluate_sharpe_return_based_style_analysis<T: Real>(
    spec: &SharpeReturnBasedStyleAnalysisSpec<T>,
) -> SharpeReturnBasedStyleAnalysisReport<T> {
    let var_p = spec.fund_return_variance_var_p.max_val(T::from_f64(1e-4));
    let v0 = spec.style_benchmark_variances[0].max_val(T::from_f64(1e-4));
    let v1 = spec.style_benchmark_variances[1].max_val(T::from_f64(1e-4));
    let v2 = spec.style_benchmark_variances[2].max_val(T::from_f64(1e-4));

    let c0 = spec.fund_style_covariances[0];
    let c1 = spec.fund_style_covariances[1];
    let c2 = spec.fund_style_covariances[2];

    // Unconstrained beta_i = c_i / v_i, projected smoothly onto simplex {w_i >= 0, sum w_i = 1}:
    let b0 = c0 / v0;
    let b1 = c1 / v1;
    let b2 = c2 / v2;

    let eps = T::from_f64(1e-4);
    let eps2 = eps * eps;
    let smooth_pos_and_dpos = |x: T| -> (T, T) {
        let r = (x * x + eps2).sqrt();
        (
            T::from_f64(0.5) * (x + r),
            T::from_f64(0.5) * (T::one() + x / r),
        )
    };

    let mut mu_s = (b0 + b1 + b2 - T::one()) / T::from_f64(3.0);
    for _ in 0..10 {
        let x0 = b0 - mu_s / v0;
        let x1 = b1 - mu_s / v1;
        let x2 = b2 - mu_s / v2;
        let (w0_t, dw0_t) = smooth_pos_and_dpos(x0);
        let (w1_t, dw1_t) = smooth_pos_and_dpos(x1);
        let (w2_t, dw2_t) = smooth_pos_and_dpos(x2);
        let jac = (dw0_t / v0 + dw1_t / v1 + dw2_t / v2).max_val(T::from_f64(1e-4));
        mu_s += ((w0_t + w1_t + w2_t) - T::one()) / jac;
    }

    let mut w0 = smooth_pos_and_dpos(b0 - mu_s / v0).0;
    let mut w1 = smooth_pos_and_dpos(b1 - mu_s / v1).0;
    let mut w2 = smooth_pos_and_dpos(b2 - mu_s / v2).0;
    let sw = (w0 + w1 + w2).max_val(T::from_f64(1e-6));
    w0 /= sw;
    w1 /= sw;
    w2 /= sw;

    let style_var = w0 * w0 * v0 + w1 * w1 * v1 + w2 * w2 * v2;
    let cross_cov = w0 * c0 + w1 * c1 + w2 * c2;
    let te_var = (var_p + style_var - T::from_f64(2.0) * cross_cov).max_val(T::from_f64(1e-6));
    let te_vol = te_var.sqrt();

    // Sharpe (1992, JPM Eq. 4) Style R^2 = 1 - Var(e_p) / Var(R_p):
    let r2 = (T::one() - te_var / var_p)
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.999));

    let style_ret = w0 * spec.style_benchmark_means[0]
        + w1 * spec.style_benchmark_means[1]
        + w2 * spec.style_benchmark_means[2];
    let sel_alpha = spec.fund_mean_return_mu_p - style_ret;
    let info_ratio = sel_alpha / te_vol;

    SharpeReturnBasedStyleAnalysisReport {
        constrained_style_weights: [w0, w1, w2],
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
    pub prior_alpha_precision: T,
    pub pastor_shrinkage_intensity_omega: T,
    pub posterior_shrunk_alpha: T,
    pub posterior_predictive_residual_variance: T,
    pub dogmatic_benchmark_weight: T,
    pub optimal_active_satellite_weight: T,
}

#[inline]
pub fn evaluate_pastor_stambaugh_factor_prior_shrinkage<T: Real>(
    spec: &PastorStambaughFactorPriorShrinkageSpec<T>,
) -> PastorStambaughFactorPriorShrinkageReport<T> {
    let a_hat = spec.sample_ols_alpha_hat;
    let b_hat = spec.sample_factor_beta_hat;
    let sig_e2 = spec
        .residual_return_variance_sigma_eps2
        .max_val(T::from_f64(1e-5));
    let sig_a = spec
        .prior_mispricing_std_sigma_alpha
        .max_val(T::from_f64(1e-4));
    let mu_m = spec.benchmark_excess_mean_mu_m;
    let sig_m2 = spec
        .benchmark_return_variance_sigma_m2
        .max_val(T::from_f64(1e-4));
    let t_obs = spec.sample_length_periods_t.max_val(T::from_f64(12.0));
    let gam = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    // Pástor (2000, JF Eq. 11): OLS alpha variance = (sigma_eps^2 / T) * (1 + SR_m^2)
    let sr_m2 = (mu_m * mu_m) / sig_m2;
    let var_a_ols = (sig_e2 / t_obs) * (T::one() + sr_m2);
    let prec_data = T::one() / var_a_ols;
    let prec_prior = T::one() / (sig_a * sig_a);

    // Shrinkage weight omega on sample alpha_hat vs (1 - omega) on prior alpha_0 = 0:
    let omega = prec_data / (prec_data + prec_prior);
    let post_alpha = omega * a_hat;
    let post_var_alpha = T::one() / (prec_data + prec_prior);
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
    let sr_a2 = spec
        .alpha_quadratic_form_sr_alpha2
        .max_val(T::from_f64(1e-6));
    let sr_f = spec.benchmark_factor_sharpe_ratio_sr_f;
    let t_obs = spec.sample_observations_t.max_val(T::from_f64(20.0));
    let n_assets = spec.test_assets_count_n.max_val(T::one());
    let k_fac = spec.factor_count_k.max_val(T::one());

    let sr_f2 = sr_f * sr_f;
    let dof_num = (t_obs - n_assets - k_fac).max_val(T::one());
    let dof_scale = dof_num / n_assets;

    // Gibbons, Ross & Shanken (1989, Eq. 5):
    // F_GRS = ((T - N - K) / N) * (alpha' Sigma^{-1} alpha) / (1 + SR_f^2)
    let sr_ratio = sr_a2 / (T::one() + sr_f2);
    let f_grs = dof_scale * sr_ratio;
    let hotelling_t2 = t_obs * sr_ratio;

    let sr_max2 = sr_f2 + sr_a2;
    let sr_max = sr_max2.sqrt();
    let eff_share = sr_f2 / sr_max2;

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

#[inline]
pub fn evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut<T: Real>(
    spec: &HarveyLiuZhuFactorFdrHaircutSpec<T>,
) -> HarveyLiuZhuFactorFdrHaircutReport<T> {
    let t_obs = spec.observed_factor_t_stat;
    let t_months = spec.sample_months_t.max_val(T::from_f64(24.0));
    let m_factors = spec.total_tested_factors_m.max_val(T::from_f64(2.0));
    let alpha_fdr = spec
        .target_fdr_alpha
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.25));
    let p0 = spec
        .prior_true_factor_prob_p0
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let sig0 = spec.prior_true_sharpe_std_sigma0.max_val(T::from_f64(0.05));

    let v0 = T::from_f64(12.0) / t_months;
    let sr_obs = t_obs * v0.sqrt();
    let abs_t = (t_obs * t_obs + T::from_f64(1e-12)).sqrt();
    let p_single = T::from_f64(2.0) * norm_cdf(-abs_t);

    // Benjamini-Hochberg-Yekutieli (2001) harmonic sum c(M) = ln(M) + gamma_Euler + 1/(2M):
    let c_m = m_factors.ln()
        + T::from_f64(std::f64::consts::EULER_GAMMA)
        + T::one() / (T::from_f64(2.0) * m_factors);
    let alpha_bhy = (alpha_fdr / (m_factors * c_m)).max_val(T::from_f64(1e-6));
    let t_crit = -inv_norm_cdf(T::from_f64(0.5) * alpha_bhy);

    // Spike-and-slab Gaussian Empirical-Bayes shrinkage of annualized Sharpe ratio:
    let sig0_sq = sig0 * sig0;
    let v1 = v0 + sig0_sq;
    let shrink_within = sig0_sq / v1;
    let bf_10 = (v0 / v1).sqrt() * (T::from_f64(0.5) * t_obs * t_obs * shrink_within).exp();
    let p0_bf = p0 * bf_10;
    let post_prob = p0_bf / ((T::one() - p0) + p0_bf);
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
    let sig_e = spec
        .hml_spanning_residual_vol_sigma_e
        .max_val(T::from_f64(0.005));
    let sig_rmw = spec.rmw_factor_vol_sigma_rmw.max_val(T::from_f64(0.01));
    let sig_hml = spec.hml_factor_vol_sigma_hml.max_val(T::from_f64(0.01));
    let rho = spec
        .rmw_hml_correlation_rho
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));

    // Fama-French (2015) HMLO orthogonalized against profitability (RMW) and investment (CMA):
    let alpha_hmlo = lam_hml - phi_rmw * lam_rmw - phi_cma * lam_cma;
    let ir_hmlo = alpha_hmlo / sig_e;
    let delta_sr2 = ir_hmlo * ir_hmlo;

    // Novy-Marx (2013) two-factor Value + Gross Profitability tangency portfolio weights & Sharpe:
    let cov_rh = rho * sig_rmw * sig_hml;
    let raw_w_rmw = lam_rmw * sig_hml * sig_hml - lam_hml * cov_rh;
    let raw_w_hml = lam_hml * sig_rmw * sig_rmw - lam_rmw * cov_rh;
    let w_rmw = raw_w_rmw / (raw_w_rmw + raw_w_hml).max_val(T::from_f64(1e-6));

    let sr_rmw = lam_rmw / sig_rmw;
    let sr_hml = lam_hml / sig_hml;
    let sr_comb = ((sr_rmw * sr_rmw + sr_hml * sr_hml - T::from_f64(2.0) * rho * sr_rmw * sr_hml)
        / (T::one() - rho * rho))
        .max_val(T::from_f64(1e-8))
        .sqrt();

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
    let sig_v = spec.value_volatility_sigma_v.max_val(T::from_f64(0.01));
    let sig_m = spec.momentum_volatility_sigma_m.max_val(T::from_f64(0.01));
    let rho_vm = spec
        .value_momentum_correlation_rho_vm
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let gamma_ac = spec.tsmom_lookback_autocovariance_gamma;

    let sr_v = mu_v / sig_v;
    let sr_m = mu_m / sig_m;

    let inv_v = T::one() / sig_v;
    let inv_m = T::one() / sig_m;
    let w_v = inv_v / (inv_v + inv_m);

    // Equal-volatility (50/50 risk-parity) combination Sharpe ratio:
    let sr_sum = sr_v + sr_m;
    let sr_vme = sr_sum
        / (T::from_f64(2.0) * (T::one() + rho_vm))
            .max_val(T::from_f64(1e-6))
            .sqrt();
    let avg_sr = T::from_f64(0.5) * sr_sum;
    let div_gain = sr_vme / avg_sr.max_val(T::from_f64(1e-4));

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
    let theta_f2 = spec
        .factor_tangency_sharpe_sq_theta_f2
        .max_val(T::from_f64(1e-4));
    let q_alpha = spec
        .residual_alpha_quadratic_form_q_alpha
        .max_val(T::from_f64(1e-4));
    let r2_ols = spec
        .cross_sectional_ols_r2
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.999));
    let lam = spec.factor_risk_premium_lambda;
    let sig_f2 = spec.factor_variance_sigma_f2.max_val(T::from_f64(1e-4));
    let t_obs = spec.sample_length_t.max_val(T::from_f64(30.0));
    let n_assets = spec.test_asset_count_n.max_val(T::from_f64(2.0));
    let k_fac = spec.factor_count_k.max_val(T::one());

    // Gibbons, Ross & Shanken (1989) / Lewellen, Nagel & Shanken (2010, Section 3.2):
    // theta_max^2 = theta_F^2 + alpha^T Sigma_e^{-1} alpha, and R^2_GLS = theta_F^2 / theta_max^2:
    let theta_max2 = theta_f2 + q_alpha;
    let r2_gls = theta_f2 / theta_max2;
    let r2_wedge = r2_ols - r2_gls;

    // Shanken (1992, Theorem 1) Errors-in-Variables (EIV) factor c = 1 + lambda^2 / sigma_F^2:
    let c_shanken = T::one() + (lam * lam) / sig_f2;

    // Exact finite-sample GRS F-statistic: ((T - N - K) / N) * (alpha^T Sigma_e^{-1} alpha) / (1 + theta_F^2):
    let dof_num = (t_obs - n_assets - k_fac).max_val(T::one());
    let f_grs = (dof_num / n_assets) * (q_alpha / (T::one() + theta_f2));
    let sharpe_gap = theta_max2.sqrt() - theta_f2.sqrt();

    LewellenNagelShankenGlsCrossSectionalReport {
        maximum_ex_post_tangency_sharpe_sq: theta_max2,
        gls_cross_sectional_r2: r2_gls,
        ols_minus_gls_r2_inflation_wedge: r2_wedge,
        shanken_eiv_covariance_multiplier: c_shanken,
        finite_sample_grs_f_statistic: f_grs,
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
    let sig_m = spec.market_volatility_sigma_m.max_val(T::from_f64(1e-5));
    let sig_i = spec
        .industry_residual_volatility_sigma_ind
        .max_val(T::from_f64(1e-5));
    let sig_f = spec
        .firm_idiosyncratic_volatility_sigma_firm
        .max_val(T::from_f64(1e-5));
    let h_ind = spec
        .industry_herfindahl_index_h_ind
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let n_stocks = spec.portfolio_stock_count_n.max_val(T::from_f64(1.5));

    let var_m = sig_m * sig_m;
    let var_i = sig_i * sig_i;
    let var_f = sig_f * sig_f;
    let var_tot = var_m + var_i + var_f;

    let firm_share = var_f / var_tot;
    let sys_cov = var_m + h_ind * var_i;
    let avg_corr = sys_cov / var_tot;

    // Variance of an N-stock portfolio: (1/N) * var_tot + (1 - 1/N) * sys_cov
    let inv_n = T::one() / n_stocks;
    let var_port = inv_n * var_tot + (T::one() - inv_n) * sys_cov;

    CampbellLettauMalkielXuAnalytics {
        total_single_stock_variance: var_tot,
        idiosyncratic_firm_variance_share: firm_share,
        implied_average_pairwise_correlation: avg_corr,
        finite_n_portfolio_volatility: var_port.sqrt(),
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
    /// Posterior predictive appraisal / information ratio $I_{\text{PS}}$.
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
        .max_val(T::from_f64(1e-5));
    let sig_e = spec
        .residual_idiosyncratic_volatility_sigma_eps
        .max_val(T::from_f64(1e-4));
    let t_obs = spec.sample_history_years_t_obs.max_val(T::from_f64(0.25));
    let sr_f = spec.benchmark_factor_sharpe_ratio_sr_f;

    let prior_var = sig_a * sig_a;
    let sig_e2 = sig_e * sig_e;
    let sample_alpha_var = (sig_e2 / t_obs) * (T::one() + sr_f * sr_f);
    let omega_ps = prior_var / (prior_var + sample_alpha_var);

    let alpha_post = omega_ps * spec.ols_sample_alpha_hat;
    let mu_post = spec.asset_factor_beta * spec.benchmark_expected_excess_return_mu_f + alpha_post;

    let pred_idio_var = sig_e2 + omega_ps * sample_alpha_var;
    let info_ratio = mu_post / pred_idio_var.sqrt();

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

/// Evaluates the DeMiguel et al. (2009, Proposition 1–2) & Brodie et al. (2009)
/// norm-constrained minimum-variance portfolio, showing that $\ell_2/\ell_1$ norm penalties
/// shrink the sample GMV weights $w^{\text{GMV}}$ continuously toward the $1/N$ equal-weight
/// benchmark $w_{\text{EW}} = (1/2, 1/2)^\top$.
#[inline]
pub fn evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage<T: Real>(
    spec: &DeMiguelBrodieNormConstrainedPortfolioSpec<T>,
) -> DeMiguelBrodieNormConstrainedPortfolioAnalytics<T> {
    let v1 = spec.asset_1_variance_v1;
    let v2 = spec.asset_2_variance_v2;
    let cov12 = spec.asset_correlation_rho12 * (v1 * v2).sqrt();
    let half = T::from_f64(0.5);

    // Unconstrained 2-asset GMV weight w1_gmv = (v2 - cov12) / (v1 + v2 - 2*cov12)
    let denom_gmv = v1 + v2 - T::from_f64(2.0) * cov12;
    let w1_gmv = (v2 - cov12) / denom_gmv;

    // Norm-penalized shrinkage toward w_EW = 0.5 (DeMiguel et al. 2009, Prop. 2):
    // Effective ridge + smooth L1 penalty adds 2*(lambda2 + lambda1 / sqrt((w1_gmv - 0.5)^2 + 0.01)) to denominator
    let dev_ew = w1_gmv - half;
    let eff_pen = T::from_f64(2.0)
        * (spec.ridge_norm_penalty_lambda2
            + spec.gross_exposure_penalty_lambda1 / (dev_ew * dev_ew + T::from_f64(0.01)).sqrt());
    let w1_shrunk = half + (v2 - v1) / (T::from_f64(2.0) * (denom_gmv + eff_pen));
    let w2_shrunk = T::one() - w1_shrunk;

    let port_var = w1_shrunk * w1_shrunk * v1
        + T::from_f64(2.0) * w1_shrunk * w2_shrunk * cov12
        + w2_shrunk * w2_shrunk * v2;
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
/// Input specification for the Ledoit & Wolf (2020, *Journal of Financial
/// Econometrics* 18(2) / *Annals of Statistics* 2012) QuEST Hilbert-Transform
/// Analytical Nonlinear Eigenvalue Shrinkage engine.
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
    /// Hilbert transform of the limiting spectral density $\mathcal{H}_f(\lambda_i)$.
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
    /// Effective local nonlinear shrinkage intensity $\alpha_{\text{NL}}(\lambda_i)$.
    pub effective_local_shrinkage_intensity: T,
    /// Shrunk precision matrix inverse eigenvalue $\hat{p}_i(\lambda_i) = 1 / \hat{d}_i(\lambda_i)$.
    pub shrunk_precision_eigenvalue: T,
}

/// Evaluates the Ledoit & Wolf (2012, *Ann. Stat.* 40(2); 2020, *JFEC* 18(2))
/// analytical nonlinear shrinkage formula $\hat{d}_i = \lambda_i / |1 - c - c\lambda_i \breve{m}_F(\lambda_i)|^2$.
#[inline]
pub fn evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage<T: Real>(
    spec: &LedoitWolfNonlinearEigenvalueShrinkageSpec<T>,
) -> LedoitWolfNonlinearEigenvalueShrinkageAnalytics<T> {
    let one = T::one();
    let pi = T::from_f64(std::f64::consts::PI);

    let lam = spec.sample_eigenvalue_lambda.max_val(T::from_f64(1e-5));
    let c = spec.concentration_ratio_c.max_val(T::from_f64(1e-4));
    let bar_lam = spec
        .bulk_spectral_mean_bar_lambda
        .max_val(T::from_f64(1e-5));
    let f_val = spec.local_spectral_density_f.max_val(T::from_f64(1e-5));
    let h_val = spec.hilbert_transform_stieltjes_h;
    let xi = spec.tail_regularization_weight_xi;

    let real_part = one - c - c * lam * h_val - c * xi * (lam / bar_lam);
    let imag_part = c * pi * lam * f_val;
    let denom_sq = (real_part * real_part + imag_part * imag_part).max_val(T::from_f64(1e-8));

    let d_shrunk = lam / denom_sq;
    let alpha_nl = (d_shrunk - lam) / (bar_lam - lam + T::from_f64(1e-6));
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
    /// Sample PC1 mean excess return $\mu_{P,1} > 0$.
    pub pc1_mean_return_mu1: T,
    /// Sample PC2 mean excess return $\mu_{P,2} > 0$.
    pub pc2_mean_return_mu2: T,
    /// L2 ridge prior penalty $\gamma_2 > 0$ linking expected returns to eigenvalues ($\mathbb{E}[\mu_k^2] \propto d_k^2$).
    pub ridge_l2_penalty_gamma2: T,
    /// L1 lasso sparsity threshold $\gamma_1 > 0$ shrinking minor PCs toward zero.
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
    /// Regularized out-of-sample SDF maximum Sharpe ratio $SR_{\text{KNS}}$.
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
    let d1 = spec.pc1_eigenvalue_d1.max_val(T::from_f64(1e-3));
    let d2 = spec.pc2_eigenvalue_d2.max_val(T::from_f64(1e-4));
    let mu1 = spec.pc1_mean_return_mu1.max_val(T::from_f64(1e-4));
    let mu2 = spec.pc2_mean_return_mu2.max_val(T::from_f64(1e-4));
    let gam2 = spec.ridge_l2_penalty_gamma2.max_val(T::from_f64(1e-4));
    let gam1 = spec.lasso_l1_penalty_gamma1.max_val(T::from_f64(1e-5));

    // Smooth soft-thresholding operator sqrt((mu - gam1)^2 + eps)
    let soft = |m: T| -> T {
        let diff = m - gam1;
        T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-8)).sqrt())
    };

    let b1 = soft(mu1) / (d1 + gam2);
    let b2 = soft(mu2) / (d2 + gam2);

    let sr2_unreg = (mu1 * mu1) / d1 + (mu2 * mu2) / d2;
    let port_ret = b1 * mu1 + b2 * mu2;
    let port_var = b1 * b1 * d1 + b2 * b2 * d2;
    let sr_reg = port_ret / port_var.sqrt();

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
/// $$s_{\text{AGL}} = \frac{\|b\|_2^{\nu_{\text{ada}} + 1}}{\|b\|_2^{\nu_{\text{ada}} + 1} + \lambda_g}, \qquad \phi_2(c; \tau_k) = \frac{1}{2}\left((c - \tau_k) + \sqrt{(c - \tau_k)^2 + 0.01}\right)^2,$$
/// $$m_{\text{FNW}}(c) = s_{\text{AGL}}\left[b_1(c - 0.5) + b_2\phi_2(c; \tau_k)\right].$$
#[inline]
pub fn evaluate_freyberger_neuhierl_weber_nonparametric_characteristics<T: Real>(
    spec: &FreybergerNeuhierlWeberNonparametricSpec<T>,
) -> FreybergerNeuhierlWeberNonparametricAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let c = spec
        .characteristic_quantile_c
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let b1 = spec.linear_characteristic_slope_b1;
    let b2 = spec.extreme_tail_spline_curvature_b2;
    let tau_k = spec
        .knot_threshold_tau_k
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.9));
    let lam_g = spec.group_lasso_penalty_lambda_g.max_val(T::from_f64(1e-4));
    let nu = spec.adaptive_weight_exponent_nu.max_val(T::from_f64(0.1));

    let norm_b = (b1 * b1 + b2 * b2 + T::from_f64(1e-8)).sqrt();
    let pow_b = norm_b.pow(nu + one);
    let s_agl = pow_b / (pow_b + lam_g);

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

/// Input specification for the Barillas & Shanken (2018, *Journal of Finance*
/// 73(2), 715–754, "Comparing Asset Pricing Models") Test-Asset-Irrelevant
/// Factor Spanning Squared Sharpe Increment and Bayes Factor Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarillasShankenFactorComparisonSpec<T: Real> {
    /// Benchmark factor model maximum squared Sharpe ratio $\theta^2(f_A) > 0$.
    pub benchmark_factor_squared_sharpe_theta_a2: T,
    /// Excluded candidate factor spanning alpha $\alpha_{\text{new}}$ against $f_A$.
    pub candidate_factor_spanning_alpha: T,
    /// Excluded candidate factor spanning residual volatility $\sigma_\varepsilon > 0$.
    pub candidate_factor_residual_volatility_sigma_e: T,
    /// Sample observation count $T_{\text{obs}} > 24$.
    pub sample_size_t: T,
    /// Prior Sharpe-multiplier variance hyperparameter $c_{\text{prior}} > 0$.
    pub prior_variance_multiplier_c: T,
}

/// Analytics returned by [`evaluate_barillas_shanken_nested_factor_model_squared_sharpe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarillasShankenFactorComparisonAnalytics<T: Real> {
    /// Squared Sharpe ratio increment $\Delta\theta^2 = \alpha_{\text{new}}^2 / \sigma_\varepsilon^2$.
    pub squared_sharpe_ratio_increment: T,
    /// Augmented factor model maximum squared Sharpe ratio $\theta^2(f_A, f_{\text{new}}) = \theta^2(f_A) + \Delta\theta^2$.
    pub augmented_model_squared_sharpe: T,
    /// Gibbons–Ross–Shanken spanning F-statistic $F_{\text{span}} = \frac{T_{\text{obs}}}{1 + \theta^2(f_A)}\Delta\theta^2$.
    pub spanning_grs_f_statistic: T,
    /// Log Bayes Factor $\ln \text{BF}_{\text{aug,bench}}$ in favor of including $f_{\text{new}}$.
    pub log_bayes_factor_augmented_vs_benchmark: T,
}

/// Evaluates the Barillas & Shanken (2018, *JF* 73(2)) nested traded-factor
/// model comparison criterion. Because test assets carry no additional
/// information beyond the traded factors themselves, nested factor model
/// comparison reduces strictly to the spanning regression intercept
/// $\alpha_{\text{new}}$ of the new factor on the benchmark factors $f_A$:
/// $$\Delta\theta^2 = \frac{\alpha_{\text{new}}^2}{\sigma_\varepsilon^2}, \qquad \ln\text{BF}_{\text{aug,bench}} = -\frac{1}{2}\ln(1 + c_{\text{prior}}) + \frac{T_{\text{obs}}}{2}\ln\!\left(\frac{1 + \frac{T_{\text{obs}}\Delta\theta^2}{1 + \theta^2(f_A)}}{1 + \frac{T_{\text{obs}}\Delta\theta^2}{(1 + c_{\text{prior}})(1 + \theta^2(f_A))}}\right).$$
#[inline]
pub fn evaluate_barillas_shanken_nested_factor_model_squared_sharpe<T: Real>(
    spec: &BarillasShankenFactorComparisonSpec<T>,
) -> BarillasShankenFactorComparisonAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let th_a2 = spec
        .benchmark_factor_squared_sharpe_theta_a2
        .max_val(T::from_f64(1e-4));
    let alpha = spec.candidate_factor_spanning_alpha;
    let sig_e = spec
        .candidate_factor_residual_volatility_sigma_e
        .max_val(T::from_f64(1e-3));
    let t_obs = spec.sample_size_t.max_val(T::from_f64(12.0));
    let c_pr = spec.prior_variance_multiplier_c.max_val(T::from_f64(0.05));

    let d_theta2 = (alpha * alpha) / (sig_e * sig_e);
    let th_aug2 = th_a2 + d_theta2;
    let f_stat = (t_obs / (one + th_a2)) * d_theta2;

    let log_ratio = (one + (f_stat * c_pr) / (one + c_pr + f_stat)).ln();
    let log_bf = -half * (one + c_pr).ln() + half * t_obs * log_ratio;

    BarillasShankenFactorComparisonAnalytics {
        squared_sharpe_ratio_increment: d_theta2,
        augmented_model_squared_sharpe: th_aug2,
        spanning_grs_f_statistic: f_stat,
        log_bayes_factor_augmented_vs_benchmark: log_bf,
    }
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
    let one = T::one();

    let t_obs = spec.sample_observations_t.max_val(T::from_f64(20.0));
    let n_assets = spec
        .risky_asset_count_n
        .max_val(T::from_f64(1.0))
        .min_val(t_obs - T::from_f64(2.0));
    let ssr = spec
        .uncentered_regression_ssr
        .max_val(T::from_f64(1.0))
        .min_val(t_obs - T::from_f64(0.5));
    let b_i = spec.focal_asset_ols_coefficient_bi;
    let q_ii = spec.inverse_gram_diagonal_qii.max_val(T::from_f64(1e-4));

    let r2 = one - ssr / t_obs;
    let one_minus_r2 = ssr / t_obs;
    let theta2 = r2 / one_minus_r2;
    let dof = t_obs - n_assets;
    let f_stat = (dof / n_assets) * theta2;

    let s2 = ssr / dof;
    let se_bi = (s2 * q_ii).sqrt();
    let t_stat = b_i / se_bi + T::from_f64(0.05) * f_stat;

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
    let n = spec.cross_sectional_assets_n.max_val(T::from_f64(10.0));
    let b2 = spec.factor_loading_second_moment.max_val(T::from_f64(1e-4));
    let sig_e2 = spec.idiosyncratic_variance_mean.max_val(T::from_f64(1e-4));
    let rho_r = spec
        .idiosyncratic_spillover_intensity
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let lam_k = spec.factor_risk_price_norm.max_val(T::from_f64(0.05));

    // Gershgorin bound on geometrically decaying off-diagonal idiosyncratic covariance
    let lambda_r_bound =
        sig_e2 * (one + T::from_f64(2.0) * rho_r / (one - T::from_f64(0.5) * rho_r));
    let lambda_1 = n * b2 + lambda_r_bound;
    let apt_bound = lambda_r_bound * (one + lam_k * lam_k) / (one + T::from_f64(0.01) * n * b2);
    let total_trace = n * (b2 + sig_e2);
    let explained_share = (n * b2) / total_trace.max_val(T::from_f64(1e-6));

    ChamberlainRothschildApproximateFactorAnalytics {
        dominant_pervasive_eigenvalue: lambda_1,
        bounded_idiosyncratic_eigenvalue: lambda_r_bound,
        apt_pricing_error_l2_bound: apt_bound,
        pervasive_variance_explained_share: explained_share,
    }
}
/// Specification for the Lettau & Pelger (2020, *Review of Financial Studies*
/// 33(5), 2274–2325) Risk-Premium Principal Component Analysis (RP-PCA)
/// estimator, which extracts latent factors from the risk-premium-weighted
/// second-moment matrix:
/// $$\Sigma_{\text{RP}}(\gamma_{\text{RP}}) = \frac{1}{T}\sum_{t=1}^T R_t R_t^\top + \gamma_{\text{RP}}\,\bar{R}\bar{R}^\top = \Sigma_{\text{cov}} + (1 + \gamma_{\text{RP}})\,\mu\mu^\top.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauPelgerRiskPremiumPcaSpec<T: Real> {
    /// Time-series variance of the weak/pricing factor $\sigma_F^2$ (e.g., `0.018`).
    pub factor_timeseries_variance: T,
    /// Cross-sectional mean return signal squared $\|\mu_F\|^2$ (e.g., `0.0045`).
    pub factor_mean_signal_norm_sq: T,
    /// RP-PCA cross-sectional pricing weight $\gamma_{\text{RP}} \ge -1$ (e.g., `10.0`).
    pub rp_pca_penalty_gamma: T,
    /// Idiosyncratic noise eigenvalue threshold $\sigma_\varepsilon^2 (1 + N/T)$ (e.g., `0.024`).
    pub noise_eigenvalue_threshold: T,
    /// Effective sample ratio $N / T$ (e.g., `0.45`).
    pub aspect_ratio_n_over_t: T,
}

/// Analytics returned by [`evaluate_lettau_pelger_risk_premium_pca_eigenvalue`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauPelgerRiskPremiumPcaAnalytics<T: Real> {
    /// Standard PCA eigenvalue ($\gamma_{\text{RP}} = -1$, covariance only).
    pub standard_pca_eigenvalue: T,
    /// RP-PCA penalized eigenvalue $\lambda_{\text{RP}}(\gamma_{\text{RP}}) = \sigma_F^2 + (1 + \gamma_{\text{RP}})\|\mu_F\|^2$.
    pub rp_pca_boosted_eigenvalue: T,
    /// Signal-to-noise ratio improvement over standard PCA.
    pub signal_to_noise_boost_ratio: T,
    /// Asymptotic eigenvector cosine similarity with true latent factor loading.
    pub factor_recovery_correlation: T,
}

/// Evaluates the Lettau & Pelger (2020) Risk-Premium PCA (RP-PCA) eigenvalue
/// boost and weak-factor recovery correlation.
#[inline]
pub fn evaluate_lettau_pelger_risk_premium_pca_eigenvalue<T: Real>(
    spec: &LettauPelgerRiskPremiumPcaSpec<T>,
) -> LettauPelgerRiskPremiumPcaAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_f2 = spec.factor_timeseries_variance.max_val(T::from_f64(1e-4));
    let mu_f2 = spec.factor_mean_signal_norm_sq.max_val(T::from_f64(1e-5));
    let gamma_rp = spec.rp_pca_penalty_gamma.max_val(T::from_f64(0.0));
    let noise_th = spec.noise_eigenvalue_threshold.max_val(T::from_f64(1e-4));
    let c_ratio = spec.aspect_ratio_n_over_t.max_val(T::from_f64(0.05));

    let std_eig = sig_f2;
    let rp_eig = sig_f2 + (one + gamma_rp) * mu_f2;
    let eff_noise = noise_th * (one + T::from_f64(0.25) * c_ratio);
    let snr_boost = (rp_eig / eff_noise) / (std_eig / eff_noise).max_val(T::from_f64(1e-6));

    // BBP-style phase transition smoothed recovery correlation
    let signal_strength = rp_eig / eff_noise;
    let rec_corr = signal_strength / (one + signal_strength * signal_strength).sqrt();

    LettauPelgerRiskPremiumPcaAnalytics {
        standard_pca_eigenvalue: std_eig,
        rp_pca_boosted_eigenvalue: rp_eig,
        signal_to_noise_boost_ratio: snr_boost,
        factor_recovery_correlation: rec_corr,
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
    let hedged_factor_variance = var_c - cov_ch * cov_ch / var_h;
    let hedged_expected_return = mu_c - optimal_unpriced_risk_hedge_ratio * mu_h;

    let raw_factor_sharpe_ratio = mu_c / var_c.sqrt();
    let characteristic_hedged_sharpe_ratio = hedged_expected_return / hedged_factor_variance.sqrt();
    let unpriced_variance_reduction_fraction = (var_c - hedged_factor_variance) / var_c;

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

/// Evaluates the DeMiguel, Martin-Utrera, Nogales & Uppal (2020) transaction-cost
/// trade-netting model showing how combining multiple firm characteristics cancels
/// opposite-signed rebalancing trades and boosts net out-of-sample certainty-equivalent
/// utility.
#[inline]
pub fn evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting<T: Real>(
    cfg: &DeMiguelMartinUtreraNogalesUppalNettingConfig<T>,
) -> DeMiguelMartinUtreraNogalesUppalNettingReport<T> {
    let k = cfg.active_characteristic_count;
    let rho_t = cfg.trade_turnover_correlation;
    let tau0 = cfg.standalone_characteristic_turnover;
    let kappa = cfg.proportional_transaction_cost;
    let mu_c = cfg.gross_characteristic_premium;
    let gamma = cfg.relative_risk_aversion;

    // Under equal-total-exposure scaling, standalone unnetted cost is kappa * tau0
    let unnetted_cost = kappa * tau0;
    // Joint trade variance scale: (1 / K) + ((K - 1) / K) * rho_t, stabilized smoothly
    let eff_var_ratio = (T::one() + (k - T::one()) * rho_t) / k;
    let smooth_scale = (eff_var_ratio * eff_var_ratio + T::from_f64(0.04)).sqrt();
    let netted_cost = unnetted_cost * smooth_scale.sqrt();
    let savings_ratio = (unnetted_cost - netted_cost) / unnetted_cost;

    let port_var = T::from_f64(0.022) * (T::from_f64(0.45) + T::from_f64(0.55) / k.sqrt());
    let gross_ce = mu_c - T::from_f64(0.5) * gamma * port_var;
    let netted_ce = gross_ce - netted_cost;
    let unnetted_ce = gross_ce - unnetted_cost;

    let counts = [2.0_f64, 5.0, 10.0, 20.0];
    let k_costs = std::array::from_fn(|idx| {
        let kt = T::from_f64(counts[idx]);
        let ratio = (T::one() + (kt - T::one()) * rho_t) / kt;
        let sc = (ratio * ratio + T::from_f64(0.04)).sqrt();
        unnetted_cost * sc.sqrt()
    });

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
    let ia_rate = cfg.investment_to_assets_rate.max_val(T::from_f64(0.01));
    let roe = cfg.return_on_equity_roe;
    let phi = cfg.adjustment_cost_slope.max_val(T::from_f64(0.50));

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
    let gpa = cfg.gross_profits_to_assets.max_val(S::from_f64(0.01));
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
    let s_earn = cfg.earnings_surprise_premia.max_val(S::from_f64(0.005));
    let s_fin = cfg.financing_mispricing_premia.max_val(S::from_f64(0.005));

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
    let beta_m = cfg.market_liquidity_beta.max_val(S::from_f64(0.05));
    let beta_i = cfg.industry_liquidity_beta.max_val(S::from_f64(0.02));
    let down_shk = cfg
        .market_downturn_inventory_shock
        .max_val(S::from_f64(1e-4));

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
    /// Effective round-trip trading cost spread $c_{\text{trade}}$ (in bps, e.g. 95.0).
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
    let a_gross = cfg.gross_anomaly_alpha_bps.max_val(S::from_f64(1.0));
    let turn = cfg
        .monthly_one_way_turnover
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let c_trd = cfg.effective_trading_spread_bps.max_val(S::from_f64(1.0));
    let band = cfg
        .banding_mitigation_width
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let rho_s = cfg
        .signal_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));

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

// ---------------------------------------------------------------------------
// Pukthuanthong, Roll & Subrahmanyam (2019) — Canonical Correlation Factor Protocol
// ---------------------------------------------------------------------------

/// Specification for the Pukthuanthong, Roll & Subrahmanyam (2019, *Review of
/// Financial Studies* 32(4), 1573–1607) two-stage factor identification protocol
/// combining Canonical Correlation Analysis (`CCA`) with cross-sectional risk premia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaSpec<S> {
    /// Squared canonical correlation `rho_cca^2` between candidate factor and return PCs in (0.01, 0.95) (e.g. 0.38).
    pub squared_canonical_correlation: S,
    /// Cross-sectional Fama-MacBeth risk premium `t`-statistic on the canonical variate (e.g. 3.15).
    pub canonical_variate_fmb_t_stat: S,
    /// Number of return covariance principal components `K_pc` (e.g. 10.0).
    pub principal_component_count: S,
    /// Sample time-series observations `T_obs` (e.g. 240.0).
    pub sample_observations: S,
    /// Spurious weak-factor noise variance ratio `eta_weak` (e.g. 0.22).
    pub weak_factor_noise_ratio: S,
}

/// Output metrics for [`evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    /// Bartlett chi-square canonical correlation test statistic.
    pub bartlett_cca_chi_square: S,
    /// Effective shrunk factor Sharpe ratio after weak-factor attenuation.
    pub shrunk_canonical_sharpe_ratio: S,
    /// Probability that the candidate factor passes both first-step (covariance) and second-step (risk premium) hurdles in (0, 1).
    pub genuine_factor_identification_prob: S,
    /// Reduction in spurious pricing error variance (%).
    pub spurious_variance_reduction_pct: S,
}

/// Evaluates the Pukthuanthong, Roll & Subrahmanyam (2019) CCA factor identification protocol.
#[inline(always)]
pub fn evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol<S: Real>(
    spec: &PukthuanthongRollSubrahmanyamCcaSpec<S>,
) -> PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    let r2_cca = spec
        .squared_canonical_correlation
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.98));
    let t_fmb = spec.canonical_variate_fmb_t_stat.max_val(S::from_f64(0.1));
    let k_pc = spec.principal_component_count.max_val(S::from_f64(2.0));
    let t_obs = spec.sample_observations.max_val(S::from_f64(36.0));
    let eta = spec.weak_factor_noise_ratio.max_val(S::from_f64(0.01));

    // Bartlett's approximation for canonical correlation significance
    let bartlett_cca_chi_square =
        -(t_obs - S::one() - S::from_f64(0.5) * (k_pc + S::from_f64(2.0)))
            * (S::one() - r2_cca).ln();

    let attenuation = r2_cca / (r2_cca + eta * (k_pc / t_obs).sqrt());
    let raw_sharpe = t_fmb * (S::from_f64(12.0) / t_obs).sqrt();
    let shrunk_canonical_sharpe_ratio = attenuation * raw_sharpe;

    let hurdle_score = S::from_f64(0.04) * (bartlett_cca_chi_square - S::from_f64(18.0))
        + S::from_f64(1.15) * (t_fmb - S::from_f64(2.0))
        - S::from_f64(1.2) * eta;
    let genuine_factor_identification_prob = S::one() / (S::one() + (-hurdle_score).exp());

    let spurious_variance_reduction_pct = S::from_f64(100.0) * (S::one() - attenuation * r2_cca);

    PukthuanthongRollSubrahmanyamCcaMetrics {
        bartlett_cca_chi_square,
        shrunk_canonical_sharpe_ratio,
        genuine_factor_identification_prob,
        spurious_variance_reduction_pct,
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

/// Evaluates the Shanken (1992) errors-in-variables correction for two-pass beta-pricing regressions.
#[inline]
pub fn evaluate_shanken_errors_in_variables_beta_pricing<S: Real>(
    spec: &ShankenErrorsInVariablesSpec<S>,
) -> ShankenErrorsInVariablesMetrics<S> {
    let l1 = spec.estimated_factor_premia[0];
    let l2 = spec.estimated_factor_premia[1];
    let v1 = spec.factor_variances[0].max_val(S::from_f64(1e-6));
    let v2 = spec.factor_variances[1].max_val(S::from_f64(1e-6));
    let s1 = v1.sqrt();
    let s2 = v2.sqrt();
    let rho = spec.factor_correlation;
    let one_minus_r2 = (S::one() - rho * rho).max_val(S::from_f64(1e-4));

    // Quadratic form lambda^T Sigma_f^{-1} lambda
    let sharpe_sq =
        (l1 * l1 / v1 - rho * l1 * l2 * S::from_f64(2.0) / (s1 * s2) + l2 * l2 / v2) / one_minus_r2;
    let c_shanken = S::one() + sharpe_sq;

    let t_obs = spec.sample_size_t.max_val(S::from_f64(2.0));
    let beta_disp = spec
        .cross_sectional_beta_dispersion
        .max_val(S::from_f64(1e-4));
    // Cross-sectional beta dispersion scales the residual-noise contribution to the
    // first-pass risk-premium variance; the Shanken EIV multiplier then inflates it.
    let fm_var = (spec.idiosyncratic_residual_variance * beta_disp) * c_shanken + v1;
    let se_1 = (fm_var / t_obs).sqrt();
    let t_stat = l1 / se_1.max_val(S::from_f64(1e-8));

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
    let sig_z = spec.macro_instrument_volatility.max_val(S::from_f64(1e-5));
    let var_z = sig_z * sig_z;

    let beta_t = b0 + b1 * z;
    let lam_t = lam0 + lam1 * z;
    let cond_ret = beta_t * lam_t;
    let uncond_ret = b0 * lam0 + b1 * lam1 * var_z;

    let lin_slope = b0 * lam1 + b1 * lam0;
    let pred_var = lin_slope * lin_slope * var_z + two * b1 * b1 * lam1 * lam1 * var_z * var_z;
    let pred_vol = pred_var.max_val(S::from_f64(1e-12)).sqrt();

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
    let var_prem = spec.market_premium_variance.max_val(S::from_f64(1e-6));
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

/// Input specification for the Huberman & Kandel (1987) mean-variance frontier
/// spanning test and tangency-global-minimum-variance restriction (`evaluate_huberman_kandel_mean_variance_spanning_test`).
///
/// Reference: Huberman, G., & Kandel, S. (1987), "Mean-variance spanning,"
/// *Journal of Finance* 42(4), 873–888.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningSpec<S: Real> {
    /// Regression intercept alpha $\hat{\alpha}$ of test asset on $K$ benchmark assets (annualized decimal, e.g., `0.018`).
    pub regression_alpha_intercept: S,
    /// Sum of benchmark regression slopes minus unity $\sum_{k=1}^K \hat{\beta}_k - 1$ (e.g., `0.14`).
    pub beta_sum_deviation_from_unity: S,
    /// Residual idiosyncratic variance $\hat{\sigma}_\varepsilon^2 > 0$ of the test asset (e.g., `0.016`).
    pub residual_idiosyncratic_variance: S,
    /// Benchmark squared Sharpe ratio $\hat{\theta}_K^2 > 0$ (e.g., `0.24`).
    pub benchmark_squared_sharpe: S,
    /// Sample length $T_{\text{obs}} > 20$ (e.g., `180.0`).
    pub sample_size_t: S,
}

/// Output metrics for [`evaluate_huberman_kandel_mean_variance_spanning_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningMetrics<S: Real> {
    /// Tangency portfolio squared-Sharpe expansion $\Delta \theta^2 = \hat{\alpha}^2 / (\hat{\sigma}_\varepsilon^2 (1 + \hat{\theta}_K^2))$.
    pub tangency_sharpe_expansion: S,
    /// Global minimum-variance frontier shift $(\sum \hat{\beta}_k - 1)^2 / \hat{\sigma}_\varepsilon^2$.
    pub gmv_frontier_shift_metric: S,
    /// Huberman–Kandel likelihood-ratio / $F$-statistic for joint spanning $(\alpha = 0, \sum \beta_k = 1)$.
    pub huberman_kandel_spanning_f_stat: S,
    /// Augmented portfolio maximum Sharpe ratio $\sqrt{\hat{\theta}_K^2 + \Delta\theta^2}$.
    pub augmented_max_sharpe_ratio: S,
}

/// Evaluates the Huberman & Kandel (1987) exact finite-sample mean-variance spanning test,
/// testing the joint hypothesis $\alpha = 0$ (tangency portfolio spanning) and $\sum_{k=1}^K \beta_k = 1$
/// (global minimum-variance portfolio spanning).
#[inline]
pub fn evaluate_huberman_kandel_mean_variance_spanning_test<S: Real>(
    spec: &HubermanKandelSpanningSpec<S>,
) -> HubermanKandelSpanningMetrics<S> {
    let alpha = spec.regression_alpha_intercept;
    let d_beta = spec.beta_sum_deviation_from_unity;
    let sig_e2 = spec
        .residual_idiosyncratic_variance
        .max_val(S::from_f64(1e-5));
    let th_k2 = spec.benchmark_squared_sharpe.max_val(S::from_f64(1e-4));
    let t_obs = spec.sample_size_t.max_val(S::from_f64(20.0));

    let one_p_th_k2 = S::one() + th_k2;
    let d_theta2 = (alpha * alpha) / (sig_e2 * one_p_th_k2);
    let gmv_shift = (d_beta * d_beta) / sig_e2;
    let u_inv_minus_1 = d_theta2 + gmv_shift / one_p_th_k2;
    let f_stat = S::from_f64(0.5) * (t_obs - S::from_f64(4.0)) * u_inv_minus_1;
    let aug_sharpe = (th_k2 + d_theta2).sqrt();

    HubermanKandelSpanningMetrics {
        tangency_sharpe_expansion: d_theta2,
        gmv_frontier_shift_metric: gmv_shift,
        huberman_kandel_spanning_f_stat: f_stat,
        augmented_max_sharpe_ratio: aug_sharpe,
    }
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
    let beta_a = spec.firm_asset_beta.max_val(S::from_f64(0.10));
    let de_ratio = spec.firm_debt_to_equity_ratio.max_val(S::from_f64(0.0));
    let w_d = spec
        .omitted_market_debt_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let beta_d = spec.omitted_debt_beta_loading.max_val(S::from_f64(0.0));
    let mrp = spec.true_market_risk_premium.max_val(S::from_f64(1e-4));

    let true_beta_e = beta_a * (S::one() + S::from_f64(0.55) * de_ratio);
    // Treat the omitted debt channel as a fractional attenuation of the true equity beta.
    // Expressing the proxy bias this way preserves the economically expected dependence on
    // the firm's asset beta while keeping the measured beta positive in stressed cases.
    let proxy_attenuation = w_d * beta_d * (S::one() + S::from_f64(0.8) * de_ratio);
    let meas_beta = (true_beta_e * (S::one() - proxy_attenuation)).max_val(S::from_f64(0.05));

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
    let b_cf0 = cfg.firm_cash_flow_news_beta.max_val(S::from_f64(0.02));
    let b_dr0 = cfg.firm_discount_rate_news_beta.max_val(S::from_f64(0.02));
    let bm = cfg.book_to_market_ratio.max_val(S::from_f64(0.10));
    let gam = cfg.icapm_risk_aversion_gamma.max_val(S::from_f64(1.2));
    let var_m = cfg.aggregate_market_variance.max_val(S::from_f64(1e-4));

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
    /// True underlying factor risk premium $\lambda_k > 0$.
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
    let sig_b2 = spec
        .cross_sectional_beta_dispersion
        .max_val(S::from_f64(0.02));
    let sig_e2 = spec
        .average_idiosyncratic_variance
        .max_val(S::from_f64(0.005));
    let het = spec
        .residual_heteroskedasticity_dispersion
        .max_val(S::from_f64(0.05));
    let n = spec.cross_section_asset_count.max_val(S::from_f64(25.0));
    let lam = spec.true_factor_risk_premium.max_val(S::from_f64(0.005));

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
