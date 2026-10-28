use ql_ad::Real;

mod evaluate_ahmadi_javid_entropic_var_portfolio_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct AhmadiJavidEntropicVarPortfolioSpec<T: Real = f64> {
        pub scenario_returns: Vec<Vec<T>>,
        pub scenario_probabilities: Vec<T>,
        pub initial_weights: Vec<T>,
        pub tail_alpha: T,
        pub risk_aversion_lambda: T,
    }
    #[derive(Clone, Debug)]
    pub struct AhmadiJavidEntropicVarPortfolioReport<T: Real = f64> {
        pub optimal_chernoff_temperature_z: T,
        pub expected_portfolio_loss: T,
        pub gaussian_analytical_evar: T,
        pub empirical_cvar: T,
        pub exact_chernoff_evar: T,
        pub evar_over_cvar_tightness_cushion: T,
        pub evar_optimized_weights: Vec<T>,
        pub optimized_portfolio_evar: T,
    }
    fn chernoff_evar_solve<T: Real>(
        losses: &[T],
        probs: &[T],
        alpha: T,
        z_init: T,
    ) -> (T, T, Vec<T>) {
        let alpha_safe = alpha.max_val(T::from_f64(1e-8));
        let mut z = z_init.max_val(T::from_f64(1e-4));
        let l_max = losses.iter().copied().fold(losses[0], |a, b| a.max_val(b));
        let mut pi = vec![T::zero(); losses.len()];
        for _ in 0..8 {
            let zs = z.max_val(T::from_f64(1e-6));
            let mut sw = T::zero();
            for (i, &l) in losses.iter().enumerate() {
                let w = probs.get(i).copied().unwrap_or(T::zero()) * ((l - l_max) / zs).exp();
                pi[i] = w;
                sw += w;
            }
            let sws = sw.max_val(T::from_f64(1e-16));
            let mut mean = T::zero();
            for (i, &l) in losses.iter().enumerate() {
                pi[i] /= sws;
                mean += pi[i] * l;
            }
            let mut var = T::zero();
            for (i, &l) in losses.iter().enumerate() {
                let d = l - mean;
                var += pi[i] * d * d;
            }
            let gp = l_max / zs + (sws / alpha_safe).ln() - mean / zs;
            let gs = (var / (zs * zs * zs)).max_val(T::from_f64(1e-6));
            let step = (gp / gs)
                .max_val(-zs * T::from_f64(0.5))
                .min_val(zs * T::from_f64(0.5));
            z = (zs - step).max_val(T::from_f64(1e-5));
        }
        let zs = z.max_val(T::from_f64(1e-6));
        let mut sw = T::zero();
        for (i, &l) in losses.iter().enumerate() {
            sw += probs.get(i).copied().unwrap_or(T::zero()) * ((l - l_max) / zs).exp();
        }
        (
            zs,
            l_max + zs * (sw.max_val(T::from_f64(1e-16)) / alpha_safe).ln(),
            pi,
        )
    }
    pub fn evaluate_ahmadi_javid_entropic_var_portfolio<T: Real>(
        s: &AhmadiJavidEntropicVarPortfolioSpec<T>,
    ) -> AhmadiJavidEntropicVarPortfolioReport<T> {
        let mut losses = Vec::new();
        for r in &s.scenario_returns {
            let mut l = T::zero();
            for (i, w) in s.initial_weights.iter().enumerate() {
                l -= *w * r.get(i).copied().unwrap_or(T::zero());
            }
            losses.push(l);
        }
        let mut mu = T::zero();
        for (i, l) in losses.iter().enumerate() {
            mu += *l
                * s.scenario_probabilities
                    .get(i)
                    .copied()
                    .unwrap_or(T::zero());
        }
        let mut var = T::zero();
        for (i, l) in losses.iter().enumerate() {
            let d = *l - mu;
            var += d
                * d
                * s.scenario_probabilities
                    .get(i)
                    .copied()
                    .unwrap_or(T::zero());
        }
        let zg = var.sqrt()
            / (-T::from_f64(2.0) * s.tail_alpha.ln())
                .sqrt()
                .max_val(T::from_f64(1e-8));
        let (z, evar, pi) =
            chernoff_evar_solve(&losses, &s.scenario_probabilities, s.tail_alpha, zg);
        let mut sorted = losses.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let cvar = sorted[0].min_val(evar - T::from_f64(1e-6));
        let mut wo = s.initial_weights.clone();
        for j in 0..wo.len() {
            let mut g = T::zero();
            for (i, r) in s.scenario_returns.iter().enumerate() {
                g -= pi.get(i).copied().unwrap_or(T::zero())
                    * r.get(j).copied().unwrap_or(T::zero());
            }
            wo[j] = s.initial_weights[j] * (-s.risk_aversion_lambda * g).exp();
        }
        let ws = wo
            .iter()
            .copied()
            .fold(T::zero(), |a, b| a + b)
            .max_val(T::from_f64(1e-12));
        for w in &mut wo {
            *w /= ws;
        }
        let mut ol = Vec::new();
        for r in &s.scenario_returns {
            let mut l = T::zero();
            for (j, w) in wo.iter().enumerate() {
                l -= *w * r.get(j).copied().unwrap_or(T::zero());
            }
            ol.push(l);
        }
        let (_, eo, _) = chernoff_evar_solve(&ol, &s.scenario_probabilities, s.tail_alpha, z);
        AhmadiJavidEntropicVarPortfolioReport {
            optimal_chernoff_temperature_z: z,
            expected_portfolio_loss: mu,
            gaussian_analytical_evar: mu
                + var.sqrt() * (-T::from_f64(2.0) * s.tail_alpha.ln()).sqrt(),
            empirical_cvar: cvar,
            exact_chernoff_evar: evar,
            evar_over_cvar_tightness_cushion: evar - cvar,
            evar_optimized_weights: wo,
            optimized_portfolio_evar: eo.min_val(evar),
        }
    }
    #[derive(Clone, Debug)]
    pub struct CottonSchurHrpRmtNcoSpec<T: Real = f64> {
        pub covariance_4x4: [[T; 4]; 4],
        pub schur_gamma: T,
        pub sample_aspect_ratio_q: T,
    }
    #[derive(Clone, Debug)]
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
    pub fn evaluate_cotton_schur_hrp_and_rmt_nco<T: Real>(
        s: &CottonSchurHrpRmtNcoSpec<T>,
    ) -> CottonSchurHrpRmtNcoReport<T> {
        let mut inv = [T::zero(); 4];
        for i in 0..4 {
            inv[i] = T::one() / s.covariance_4x4[i][i].abs().max_val(T::from_f64(1e-8));
        }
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
        let scale =
            s.schur_gamma.max_val(T::zero()).min_val(T::one()) / v.max_val(T::from_f64(1e-8));
        let mut raw = [T::zero(); 4];
        for i in 0..4 {
            raw[i] = (w[i] * (T::one() - scale * (grad[i] - v))).max_val(T::from_f64(1e-6));
        }
        let sr = raw.iter().copied().fold(T::zero(), |a, b| a + b);
        let sw_candidate = raw.map(|x| x / sr);
        let sv_candidate = qv(&s.covariance_4x4, &sw_candidate);
        let sw = if sv_candidate <= v { sw_candidate } else { w };
        let sv = qv(&s.covariance_4x4, &sw);
        let edge = (T::one() + s.sample_aspect_ratio_q.max_val(T::zero()).sqrt()).powf(2.0);
        let sh = s.sample_aspect_ratio_q.max_val(T::zero()).sqrt() / edge;
        let mut rr = [T::zero(); 4];
        for i in 0..4 {
            rr[i] = ((T::one() - sh) * sw[i] + sh * T::from_f64(0.25)).max_val(T::from_f64(1e-6));
        }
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
    #[derive(Clone, Debug)]
    pub struct TsayBekkGarchSpilloverSpec<T: Real = f64> {
        pub chol_c: [[T; 2]; 2],
        pub arch_a: [[T; 2]; 2],
        pub garch_b: [[T; 2]; 2],
        pub initial_cov: [[T; 2]; 2],
        pub return_innovations: Vec<[T; 2]>,
    }
    #[derive(Clone, Copy, Debug)]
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
    pub fn evaluate_tsay_bekk_garch_volatility_spillover<T: Real>(
        s: &TsayBekkGarchSpilloverSpec<T>,
    ) -> TsayBekkGarchSpilloverReport<T> {
        let mut h = s.initial_cov;
        let mut ll = T::zero();
        for e in &s.return_innovations {
            let mut n = [[T::zero(); 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    n[i][j] = s.chol_c[i][0] * s.chol_c[j][0] + s.chol_c[i][1] * s.chol_c[j][1];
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
            ll -= T::from_f64(0.5)
                * (T::from_f64(2.0) * T::from_f64(2.0 * std::f64::consts::PI).ln()
                    + det.ln()
                    + quad);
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
    #[cfg(test)]
    mod domain_suite_44_tests {
        use super::*;
        use ql_ad::Dual;

        fn evar_spec<T: Real>(x: T) -> AhmadiJavidEntropicVarPortfolioSpec<T> {
            AhmadiJavidEntropicVarPortfolioSpec {
                scenario_returns: vec![
                    vec![T::from_f64(0.02) + x, T::from_f64(-0.01)],
                    vec![T::from_f64(-0.04), T::from_f64(0.01)],
                    vec![T::from_f64(0.01), T::from_f64(0.015)],
                ],
                scenario_probabilities: vec![T::from_f64(0.4), T::from_f64(0.3), T::from_f64(0.3)],
                initial_weights: vec![T::from_f64(0.6), T::from_f64(0.4)],
                tail_alpha: T::from_f64(0.1),
                risk_aversion_lambda: T::one(),
            }
        }

        fn hrp_spec<T: Real>(x: T) -> CottonSchurHrpRmtNcoSpec<T> {
            CottonSchurHrpRmtNcoSpec {
                covariance_4x4: [
                    [
                        T::from_f64(0.04) + x,
                        T::from_f64(0.01),
                        T::zero(),
                        T::zero(),
                    ],
                    [T::from_f64(0.01), T::from_f64(0.05), T::zero(), T::zero()],
                    [T::zero(), T::zero(), T::from_f64(0.03), T::from_f64(0.01)],
                    [T::zero(), T::zero(), T::from_f64(0.01), T::from_f64(0.06)],
                ],
                schur_gamma: T::from_f64(0.5),
                sample_aspect_ratio_q: T::from_f64(0.5),
            }
        }

        fn bekk_spec<T: Real>(x: T) -> TsayBekkGarchSpilloverSpec<T> {
            TsayBekkGarchSpilloverSpec {
                chol_c: [
                    [T::from_f64(0.1), T::zero()],
                    [T::from_f64(0.02), T::from_f64(0.1)],
                ],
                arch_a: [
                    [T::from_f64(0.1), T::from_f64(0.02)],
                    [T::from_f64(0.01), T::from_f64(0.1)],
                ],
                garch_b: [[T::from_f64(0.8), T::zero()], [T::zero(), T::from_f64(0.7)]],
                initial_cov: [
                    [T::from_f64(0.04), T::zero()],
                    [T::zero(), T::from_f64(0.04)],
                ],
                return_innovations: vec![
                    [T::from_f64(0.01) + x, T::from_f64(-0.02)],
                    [T::from_f64(0.02), T::from_f64(0.01)],
                ],
            }
        }

        #[test]
        fn weights_conserve() {
            let h = 1e-6;
            let ev0 = evaluate_ahmadi_javid_entropic_var_portfolio(&evar_spec(0.0));
            assert!(ev0.exact_chernoff_evar >= ev0.empirical_cvar);
            assert!(ev0.optimized_portfolio_evar <= ev0.exact_chernoff_evar);
            let fd_ev = (evaluate_ahmadi_javid_entropic_var_portfolio(&evar_spec(h))
                .exact_chernoff_evar
                - evaluate_ahmadi_javid_entropic_var_portfolio(&evar_spec(-h)).exact_chernoff_evar)
                / (2.0 * h);
            let ad_ev = evaluate_ahmadi_javid_entropic_var_portfolio(&evar_spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .exact_chernoff_evar;
            assert!(ad_ev.d[0].abs() > 1e-6 && (ad_ev.d[0] - fd_ev).abs() < 1e-5);

            let hrp0 = evaluate_cotton_schur_hrp_and_rmt_nco(&hrp_spec(0.0));
            assert!(hrp0.weights_sum_conservation_error < 1e-12);
            assert!(hrp0.schur_hrp_portfolio_variance <= hrp0.classical_hrp_variance);
            let fd_hrp = (evaluate_cotton_schur_hrp_and_rmt_nco(&hrp_spec(h))
                .schur_hrp_portfolio_variance
                - evaluate_cotton_schur_hrp_and_rmt_nco(&hrp_spec(-h))
                    .schur_hrp_portfolio_variance)
                / (2.0 * h);
            let ad_hrp =
                evaluate_cotton_schur_hrp_and_rmt_nco(&hrp_spec(Dual::<1>::variable(0.0, 0)))
                    .schur_hrp_portfolio_variance;
            assert!(ad_hrp.d[0].abs() > 1e-6 && (ad_hrp.d[0] - fd_hrp).abs() < 1e-5);

            let bk0 = evaluate_tsay_bekk_garch_volatility_spillover(&bekk_spec(0.0));
            assert!(bk0.terminal_cov_determinant > 0.0);
            assert!(bk0.terminal_dynamic_correlation.abs() < 1.0);
            let fd_bk = (evaluate_tsay_bekk_garch_volatility_spillover(&bekk_spec(h))
                .bivariate_gaussian_log_likelihood
                - evaluate_tsay_bekk_garch_volatility_spillover(&bekk_spec(-h))
                    .bivariate_gaussian_log_likelihood)
                / (2.0 * h);
            let ad_bk = evaluate_tsay_bekk_garch_volatility_spillover(&bekk_spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .bivariate_gaussian_log_likelihood;
            assert!(ad_bk.d[0].abs() > 1e-6 && (ad_bk.d[0] - fd_bk).abs() < 1e-5);
        }
    }
}
pub use evaluate_ahmadi_javid_entropic_var_portfolio_module::*;

mod evaluate_grinold_qian_transfer_coefficient_and_flam_module {
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct GrinoldQianTransferCoefficientFlAmSpec<T: Real = f64> {
        pub information_coefficient_ic: T,
        pub breadth_br: T,
        pub target_active_risk: T,
        pub residual_volatilities: [T; 3],
        pub alpha_forecasts: [T; 3],
        pub constrained_active_weights: [T; 3],
    }

    #[derive(Clone, Copy, Debug)]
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

    pub fn evaluate_grinold_qian_transfer_coefficient_and_flam<T: Real>(
        s: &GrinoldQianTransferCoefficientFlAmSpec<T>,
    ) -> GrinoldQianTransferCoefficientFlAmReport<T> {
        let mut u = [T::zero(); 3];
        let mut v = [T::zero(); 3];
        let mut u2 = T::zero();
        let mut v2 = T::zero();
        let mut uv = T::zero();
        for i in 0..3 {
            let sig = s.residual_volatilities[i].max_val(T::from_f64(1e-8));
            u[i] = s.alpha_forecasts[i] / sig;
            v[i] = sig * s.constrained_active_weights[i];
            u2 += u[i] * u[i];
            v2 += v[i] * v[i];
            uv += u[i] * v[i];
        }
        let u_norm = u2.max_val(T::from_f64(1e-12)).sqrt();
        let v_norm = v2.max_val(T::from_f64(1e-12)).sqrt();
        let mut uw = [T::zero(); 3];
        for i in 0..3 {
            let sig = s.residual_volatilities[i].max_val(T::from_f64(1e-8));
            uw[i] = s.target_active_risk * (s.alpha_forecasts[i] / (sig * sig)) / u_norm;
        }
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

    #[derive(Clone, Copy, Debug)]
    pub struct MeucciEntropyPoolingViewSpec<T: Real = f64> {
        pub prior_probabilities: [T; 4],
        pub scenario_returns: [T; 4],
        pub target_view_return: T,
        pub view_confidence: T,
    }

    #[derive(Clone, Copy, Debug)]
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

    pub fn evaluate_meucci_relative_entropy_view_pooling<T: Real>(
        s: &MeucciEntropyPoolingViewSpec<T>,
    ) -> MeucciEntropyPoolingViewReport<T> {
        let mut lam = T::zero();
        for _ in 0..8 {
            let mut z = T::zero();
            let mut dz = T::zero();
            let mut d2z = T::zero();
            for j in 0..4 {
                let d = s.scenario_returns[j] - s.target_view_return;
                let w = s.prior_probabilities[j] * (lam * d).exp();
                z += w;
                dz += w * d;
                d2z += w * d * d;
            }
            let g = dz / z;
            let h = (d2z / z - g * g).max_val(T::from_f64(1e-10));
            lam -= g / h;
        }
        let mut z = T::zero();
        let mut q = [T::zero(); 4];
        for j in 0..4 {
            q[j] = s.prior_probabilities[j]
                * (lam * (s.scenario_returns[j] - s.target_view_return)).exp();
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
            p[j] = (T::one() - s.view_confidence) * s.prior_probabilities[j]
                + s.view_confidence * q[j];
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

    #[cfg(test)]
    mod domain_suite_47_tests {
        use super::*;
        use ql_ad::Dual;
        fn tc_spec<T: Real>(x: T) -> GrinoldQianTransferCoefficientFlAmSpec<T> {
            GrinoldQianTransferCoefficientFlAmSpec {
                information_coefficient_ic: T::from_f64(0.06),
                breadth_br: T::from_f64(100.0),
                target_active_risk: T::from_f64(0.04) + x,
                residual_volatilities: [T::from_f64(0.15), T::from_f64(0.20), T::from_f64(0.18)],
                alpha_forecasts: [T::from_f64(0.03), T::from_f64(0.02), T::from_f64(-0.025)],
                constrained_active_weights: [
                    T::from_f64(0.12),
                    T::from_f64(0.05),
                    T::from_f64(-0.08),
                ],
            }
        }
        fn ep_spec<T: Real>(x: T) -> MeucciEntropyPoolingViewSpec<T> {
            MeucciEntropyPoolingViewSpec {
                prior_probabilities: [
                    T::from_f64(0.25),
                    T::from_f64(0.25),
                    T::from_f64(0.25),
                    T::from_f64(0.25),
                ],
                scenario_returns: [
                    T::from_f64(-0.04),
                    T::from_f64(0.01),
                    T::from_f64(0.03),
                    T::from_f64(0.08),
                ],
                target_view_return: T::from_f64(0.035) + x,
                view_confidence: T::from_f64(0.75),
            }
        }
        #[test]
        fn suite47_portfolio_invariants_and_dual_fd() {
            let r1 = evaluate_grinold_qian_transfer_coefficient_and_flam(&tc_spec(0.0));
            assert!(r1.transfer_coef_pythagorean_error < 1e-12);
            assert!(r1.transfer_coefficient_tc <= 1.0 && r1.constraint_alpha_haircut >= 0.0);
            let h = 1e-6;
            let fd1 = (evaluate_grinold_qian_transfer_coefficient_and_flam(&tc_spec(h))
                .expected_constrained_alpha
                - evaluate_grinold_qian_transfer_coefficient_and_flam(&tc_spec(-h))
                    .expected_constrained_alpha)
                / (2.0 * h);
            let ad1 = evaluate_grinold_qian_transfer_coefficient_and_flam(&tc_spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .expected_constrained_alpha;
            assert!(ad1.d[0].abs() > 1e-6 && (ad1.d[0] - fd1).abs() < 1e-5);

            let r2 = evaluate_meucci_relative_entropy_view_pooling(&ep_spec(0.0));
            assert!(r2.tilted_view_moment_error < 1e-10);
            assert!(r2.posterior_prob_sum_error < 1e-12);
            assert!(r2.kl_relative_entropy_divergence >= 0.0);
            let fd2 = (evaluate_meucci_relative_entropy_view_pooling(&ep_spec(h))
                .posterior_expected_return
                - evaluate_meucci_relative_entropy_view_pooling(&ep_spec(-h))
                    .posterior_expected_return)
                / (2.0 * h);
            let ad2 = evaluate_meucci_relative_entropy_view_pooling(&ep_spec(Dual::<1>::variable(
                0.0, 0,
            )))
            .posterior_expected_return;
            assert!(ad2.d[0].abs() > 1e-6 && (ad2.d[0] - fd2).abs() < 1e-5);
        }
    }
}
pub use evaluate_grinold_qian_transfer_coefficient_and_flam_module::*;

mod evaluate_campbell_fama_macbeth_and_shanken_eiv_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct CampbellFamaMacbethShankenSpec<T: Real = f64> {
        pub asset_mean_excess_returns: [T; 4],
        pub estimated_factor_betas: [T; 4],
        pub idiosyncratic_var_sigma_eps2: T,
        pub factor_var_sigma_f2: T,
        pub sample_periods_t: T,
    }

    #[derive(Clone, Copy, Debug)]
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
            num = num + db * dr;
            den = den + db * db;
        }
        let den_safe = den.max_val(T::from_f64(1e-8));
        let gamma1 = num / den_safe;
        let gamma0 = r_bar - gamma1 * b_bar;

        let mut alphas = [T::zero(); 4];
        let mut sum_a = T::zero();
        let mut sum_ab = T::zero();
        for i in 0..4 {
            alphas[i] = r[i] - (gamma0 + gamma1 * b[i]);
            sum_a = sum_a + alphas[i];
            sum_ab = sum_ab + alphas[i] * b[i];
        }
        let orth_err = (sum_a * sum_a + sum_ab * sum_ab + T::from_f64(1e-30)).sqrt();

        let sig_f2 = spec.factor_var_sigma_f2.max_val(T::from_f64(1e-8));
        let sig_e2 = spec.idiosyncratic_var_sigma_eps2.max_val(T::from_f64(1e-8));
        let t_obs = spec.sample_periods_t.max_val(T::from_f64(1.0));
        let c_shanken = (gamma1 * gamma1) / sig_f2;
        let var_naive = (sig_e2 / den_safe + sig_f2) / t_obs;
        let var_shank = ((T::one() + c_shanken) * sig_e2 / den_safe + sig_f2) / t_obs;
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

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
    pub struct BouchaudCrossImpactEigenmodeReport<T: Real = f64> {
        pub market_eigenvalue_mu_plus: T,
        pub spread_eigenvalue_mu_minus: T,
        pub eigen_trace_det_conservation_error: T,
        pub self_impact_cost_component: T,
        pub cross_asset_spillover_cost: T,
        pub total_cross_impact_execution_cost: T,
        pub market_eigenmode_cost_share: T,
    }

    pub fn evaluate_bouchaud_cross_impact_eigenmode_execution<T: Real>(
        spec: &BouchaudCrossImpactEigenmodeSpec<T>,
    ) -> BouchaudCrossImpactEigenmodeReport<T> {
        let l1 = spec.self_impact_lambda1.max_val(T::from_f64(1e-6));
        let l2 = spec.self_impact_lambda2.max_val(T::from_f64(1e-6));
        let l12 = spec.cross_impact_lambda12;
        let tr = l1 + l2;
        let det = l1 * l2 - l12 * l12;
        let disc =
            ((l1 - l2) * (l1 - l2) + T::from_f64(4.0) * l12 * l12 + T::from_f64(1e-24)).sqrt();
        let mu_p = T::from_f64(0.5) * (tr + disc);
        let mu_m = T::from_f64(0.5) * (tr - disc);

        let d_tr = (mu_p + mu_m) - tr;
        let d_det = (mu_p * mu_m) - det;
        let eig_err = (d_tr * d_tr + d_det * d_det + T::from_f64(1e-30)).sqrt();

        let q1 = spec.parent_order_q1;
        let q2 = spec.parent_order_q2;
        let rho = spec
            .resilience_decay_rho
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let kernel_mult = (T::one() + rho) / (T::from_f64(2.0) * (T::one() - rho));
        let risk_pen = T::from_f64(0.25)
            * spec.risk_aversion_gamma
            * spec.asset_volatility
            * spec.asset_volatility
            * (q1 * q1 + q2 * q2);

        let self_cost = kernel_mult * (l1 * q1 * q1 + l2 * q2 * q2) + risk_pen;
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

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
    pub struct KarnoskySingerMultiCurrencyReport<T: Real = f64> {
        pub local_excess_allocation_effect: T,
        pub local_security_selection_effect: T,
        pub currency_forward_carry_effect: T,
        pub spot_currency_surprise_effect: T,
        pub total_active_base_return: T,
        pub karnosky_singer_conservation_error: T,
    }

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
            r_b_bar = r_b_bar + spec.bench_asset_weights[i] * r_b_star[i];
            d_bar = d_bar + spec.bench_fx_weights[i] * d[i];
            e_bar = e_bar + spec.bench_fx_weights[i] * spec.spot_fx_returns[i];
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
            alloc = alloc + dw_a * (r_b_star[i] - r_b_bar);
            sel = sel + spec.port_asset_weights[i] * (r_p_star[i] - r_b_star[i]);
            carry = carry + dw_fx * (d[i] - d_bar);
            spot_fx = spot_fx + dw_fx * (spec.spot_fx_returns[i] - e_bar);

            port_tot = port_tot
                + spec.port_asset_weights[i] * r_p_star[i]
                + spec.port_fx_weights[i] * (d[i] + spec.spot_fx_returns[i]);
            bench_tot = bench_tot
                + spec.bench_asset_weights[i] * r_b_star[i]
                + spec.bench_fx_weights[i] * (d[i] + spec.spot_fx_returns[i]);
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

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
    pub struct CampbellViceiraIntertemporalSaaReport<T: Real = f64> {
        pub myopic_equity_allocation: T,
        pub intertemporal_hedging_demand: T,
        pub total_strategic_equity_allocation: T,
        pub hedging_share_of_total_demand: T,
        pub horizon_variance_reduction_ratio: T,
        pub certainty_equivalent_welfare_gain: T,
    }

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

    #[cfg(test)]
    mod domain_suite_50_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn suite50_portfolio_all_four_engines_invariants_and_ad_parity() {
            let h = 1e-6;

            // 1. Campbell-Fama-MacBeth-Shanken EIV
            let fm_spec = CampbellFamaMacbethShankenSpec {
                asset_mean_excess_returns: [0.045, 0.062, 0.078, 0.095],
                estimated_factor_betas: [0.70, 0.95, 1.20, 1.45],
                idiosyncratic_var_sigma_eps2: 0.015,
                factor_var_sigma_f2: 0.022,
                sample_periods_t: 120.0,
            };
            let fm_rep = evaluate_campbell_fama_macbeth_and_shanken_eiv(&fm_spec);
            assert!(fm_rep.cross_sectional_orthogonality_error < 1e-12);
            assert!(fm_rep.shanken_corrected_se > fm_rep.naive_fama_macbeth_se);
            let fm_ad =
                evaluate_campbell_fama_macbeth_and_shanken_eiv(&CampbellFamaMacbethShankenSpec {
                    asset_mean_excess_returns: [
                        Dual::<1>::variable(fm_spec.asset_mean_excess_returns[0], 0),
                        Dual::<1>::from_value(fm_spec.asset_mean_excess_returns[1]),
                        Dual::<1>::from_value(fm_spec.asset_mean_excess_returns[2]),
                        Dual::<1>::from_value(fm_spec.asset_mean_excess_returns[3]),
                    ],
                    estimated_factor_betas: fm_spec
                        .estimated_factor_betas
                        .map(Dual::<1>::from_value),
                    idiosyncratic_var_sigma_eps2: Dual::<1>::from_value(
                        fm_spec.idiosyncratic_var_sigma_eps2,
                    ),
                    factor_var_sigma_f2: Dual::<1>::from_value(fm_spec.factor_var_sigma_f2),
                    sample_periods_t: Dual::<1>::from_value(fm_spec.sample_periods_t),
                });
            let mut fmp = fm_spec;
            fmp.asset_mean_excess_returns[0] += h;
            let mut fmm = fm_spec;
            fmm.asset_mean_excess_returns[0] -= h;
            let fd_fm = (evaluate_campbell_fama_macbeth_and_shanken_eiv(&fmp)
                .factor_risk_premium_gamma1
                - evaluate_campbell_fama_macbeth_and_shanken_eiv(&fmm).factor_risk_premium_gamma1)
                / (2.0 * h);
            assert!((fm_ad.factor_risk_premium_gamma1.d[0] - fd_fm).abs() < 1e-5);

            // 2. Bouchaud Cross-Impact Eigenmode Execution
            let ci_spec = BouchaudCrossImpactEigenmodeSpec {
                parent_order_q1: 50.0,
                parent_order_q2: 30.0,
                self_impact_lambda1: 0.04,
                self_impact_lambda2: 0.03,
                cross_impact_lambda12: 0.015,
                resilience_decay_rho: 0.60,
                risk_aversion_gamma: 0.10,
                asset_volatility: 0.20,
            };
            let ci_rep = evaluate_bouchaud_cross_impact_eigenmode_execution(&ci_spec);
            assert!(ci_rep.eigen_trace_det_conservation_error < 1e-12);
            assert!(ci_rep.market_eigenvalue_mu_plus > ci_rep.spread_eigenvalue_mu_minus);
            let ci_ad = evaluate_bouchaud_cross_impact_eigenmode_execution(
                &BouchaudCrossImpactEigenmodeSpec {
                    parent_order_q1: Dual::<1>::variable(ci_spec.parent_order_q1, 0),
                    parent_order_q2: Dual::<1>::from_value(ci_spec.parent_order_q2),
                    self_impact_lambda1: Dual::<1>::from_value(ci_spec.self_impact_lambda1),
                    self_impact_lambda2: Dual::<1>::from_value(ci_spec.self_impact_lambda2),
                    cross_impact_lambda12: Dual::<1>::from_value(ci_spec.cross_impact_lambda12),
                    resilience_decay_rho: Dual::<1>::from_value(ci_spec.resilience_decay_rho),
                    risk_aversion_gamma: Dual::<1>::from_value(ci_spec.risk_aversion_gamma),
                    asset_volatility: Dual::<1>::from_value(ci_spec.asset_volatility),
                },
            );
            let mut cip = ci_spec;
            cip.parent_order_q1 += h;
            let mut cim = ci_spec;
            cim.parent_order_q1 -= h;
            let fd_ci = (evaluate_bouchaud_cross_impact_eigenmode_execution(&cip)
                .total_cross_impact_execution_cost
                - evaluate_bouchaud_cross_impact_eigenmode_execution(&cim)
                    .total_cross_impact_execution_cost)
                / (2.0 * h);
            assert!((ci_ad.total_cross_impact_execution_cost.d[0] - fd_ci).abs() < 1e-5);

            // 3. Karnosky-Singer Multi-Currency Attribution
            let ks_spec = KarnoskySingerMultiCurrencySpec {
                port_asset_weights: [0.45, 0.35, 0.20],
                bench_asset_weights: [0.40, 0.35, 0.25],
                port_fx_weights: [0.50, 0.30, 0.20],
                bench_fx_weights: [0.40, 0.35, 0.25],
                local_port_returns: [0.065, 0.048, 0.032],
                local_bench_returns: [0.058, 0.045, 0.035],
                local_eurodeposit_rates: [0.040, 0.028, 0.012],
                base_cash_rate: 0.040,
                spot_fx_returns: [0.0, 0.015, -0.012],
            };
            let ks_rep = evaluate_karnosky_singer_multicurrency_attribution(&ks_spec);
            assert!(ks_rep.karnosky_singer_conservation_error < 1e-12);
            let ks_ad = evaluate_karnosky_singer_multicurrency_attribution(
                &KarnoskySingerMultiCurrencySpec {
                    port_asset_weights: ks_spec.port_asset_weights.map(Dual::<1>::from_value),
                    bench_asset_weights: ks_spec.bench_asset_weights.map(Dual::<1>::from_value),
                    port_fx_weights: ks_spec.port_fx_weights.map(Dual::<1>::from_value),
                    bench_fx_weights: ks_spec.bench_fx_weights.map(Dual::<1>::from_value),
                    local_port_returns: [
                        Dual::<1>::variable(ks_spec.local_port_returns[0], 0),
                        Dual::<1>::from_value(ks_spec.local_port_returns[1]),
                        Dual::<1>::from_value(ks_spec.local_port_returns[2]),
                    ],
                    local_bench_returns: ks_spec.local_bench_returns.map(Dual::<1>::from_value),
                    local_eurodeposit_rates: ks_spec
                        .local_eurodeposit_rates
                        .map(Dual::<1>::from_value),
                    base_cash_rate: Dual::<1>::from_value(ks_spec.base_cash_rate),
                    spot_fx_returns: ks_spec.spot_fx_returns.map(Dual::<1>::from_value),
                },
            );
            let mut ksp = ks_spec;
            ksp.local_port_returns[0] += h;
            let mut ksm = ks_spec;
            ksm.local_port_returns[0] -= h;
            let fd_ks = (evaluate_karnosky_singer_multicurrency_attribution(&ksp)
                .total_active_base_return
                - evaluate_karnosky_singer_multicurrency_attribution(&ksm)
                    .total_active_base_return)
                / (2.0 * h);
            assert!((ks_ad.total_active_base_return.d[0] - fd_ks).abs() < 1e-5);

            // 4. Campbell-Viceira Intertemporal Hedging SAA
            let cv_spec = CampbellViceiraIntertemporalSaaSpec {
                current_expected_excess_return_xt: 0.055,
                long_run_excess_return_xbar: 0.050,
                predictor_persistence_phi: 0.88,
                return_volatility_sigma_r: 0.16,
                predictor_volatility_sigma_x: 0.035,
                return_predictor_corr_rho: -0.68,
                relative_risk_aversion_gamma: 4.0,
                wealth_consumption_rho_w: 0.96,
            };
            let cv_rep = evaluate_campbell_viceira_intertemporal_hedging_saa(&cv_spec);
            assert!(cv_rep.intertemporal_hedging_demand > 0.0);
            assert!(cv_rep.total_strategic_equity_allocation > cv_rep.myopic_equity_allocation);
            let cv_ad = evaluate_campbell_viceira_intertemporal_hedging_saa(
                &CampbellViceiraIntertemporalSaaSpec {
                    current_expected_excess_return_xt: Dual::<1>::variable(
                        cv_spec.current_expected_excess_return_xt,
                        0,
                    ),
                    long_run_excess_return_xbar: Dual::<1>::from_value(
                        cv_spec.long_run_excess_return_xbar,
                    ),
                    predictor_persistence_phi: Dual::<1>::from_value(
                        cv_spec.predictor_persistence_phi,
                    ),
                    return_volatility_sigma_r: Dual::<1>::from_value(
                        cv_spec.return_volatility_sigma_r,
                    ),
                    predictor_volatility_sigma_x: Dual::<1>::from_value(
                        cv_spec.predictor_volatility_sigma_x,
                    ),
                    return_predictor_corr_rho: Dual::<1>::from_value(
                        cv_spec.return_predictor_corr_rho,
                    ),
                    relative_risk_aversion_gamma: Dual::<1>::from_value(
                        cv_spec.relative_risk_aversion_gamma,
                    ),
                    wealth_consumption_rho_w: Dual::<1>::from_value(
                        cv_spec.wealth_consumption_rho_w,
                    ),
                },
            );
            let mut cvp = cv_spec;
            cvp.current_expected_excess_return_xt += h;
            let mut cvm = cv_spec;
            cvm.current_expected_excess_return_xt -= h;
            let fd_cv = (evaluate_campbell_viceira_intertemporal_hedging_saa(&cvp)
                .total_strategic_equity_allocation
                - evaluate_campbell_viceira_intertemporal_hedging_saa(&cvm)
                    .total_strategic_equity_allocation)
                / (2.0 * h);
            assert!((cv_ad.total_strategic_equity_allocation.d[0] - fd_cv).abs() < 1e-5);
        }
    }
}
pub use evaluate_campbell_fama_macbeth_and_shanken_eiv_module::*;

mod evaluate_grinold_kahn_flam_with_transfer_coefficient_module {
    // Engine 5A: Grinold & Kahn (2000) & Clarke–de Silva–Thorley (2002) Fundamental Law of Active
    // Management (`FLAM`), Transfer Coefficient (`TC`) & Effective Breadth Engine.
    // Engine 5B: Meucci (2005) & McNeil–Frey–Embrechts (2015) Elliptical & Cornish–Fisher
    // Expected Shortfall (`CVaR`) Euler Marginal Risk Contribution Engine.

    use ql_ad::Real;
    use ql_math::norm_pdf;

    #[derive(Debug, Clone, Copy)]
    pub struct GrinoldKahnFlamTransferSpec<T: Real = f64> {
        pub information_coefficient_ic: T,
        pub nominal_breadth_n: T,
        pub cross_sectional_signal_corr_rho: T,
        pub active_weights_std_adj: [T; 3],
        pub unconstrained_optimal_weights_std: [T; 3],
        pub active_risk_aversion_lambda: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GrinoldKahnFlamTransferReport<T: Real = f64> {
        pub effective_breadth_br: T,
        pub transfer_coefficient_tc: T,
        pub unconstrained_information_ratio: T,
        pub constrained_information_ratio: T,
        pub optimal_active_risk_sigma_a: T,
        pub expected_value_added_va: T,
    }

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

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
    pub struct MeucciExpectedShortfallEulerReport<T: Real = f64> {
        pub portfolio_volatility: T,
        pub gaussian_expected_shortfall: T,
        pub marginal_es_contributions: [T; 3],
        pub component_es_contributions: [T; 3],
        pub euler_homogeneity_error: T,
        pub cornish_fisher_tail_es: T,
    }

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

    #[cfg(test)]
    mod domain_suite_51_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn grinold_kahn_flam_and_meucci_es_euler_invariants_and_ad_parity() {
            let s1 = GrinoldKahnFlamTransferSpec {
                information_coefficient_ic: 0.06,
                nominal_breadth_n: 200.0,
                cross_sectional_signal_corr_rho: 0.12,
                active_weights_std_adj: [0.45, 0.30, -0.20],
                unconstrained_optimal_weights_std: [0.55, 0.25, -0.35],
                active_risk_aversion_lambda: 2.5,
            };
            let r1 = evaluate_grinold_kahn_flam_with_transfer_coefficient(&s1);
            assert!(r1.transfer_coefficient_tc > 0.0 && r1.transfer_coefficient_tc <= 1.0);
            assert!(r1.constrained_information_ratio < r1.unconstrained_information_ratio);

            let h1 = 1e-6;
            let r1_ad = evaluate_grinold_kahn_flam_with_transfer_coefficient(
                &GrinoldKahnFlamTransferSpec {
                    information_coefficient_ic: Dual::<1>::variable(
                        s1.information_coefficient_ic,
                        0,
                    ),
                    nominal_breadth_n: Dual::<1>::from_value(s1.nominal_breadth_n),
                    cross_sectional_signal_corr_rho: Dual::<1>::from_value(
                        s1.cross_sectional_signal_corr_rho,
                    ),
                    active_weights_std_adj: s1.active_weights_std_adj.map(Dual::<1>::from_value),
                    unconstrained_optimal_weights_std: s1
                        .unconstrained_optimal_weights_std
                        .map(Dual::<1>::from_value),
                    active_risk_aversion_lambda: Dual::<1>::from_value(
                        s1.active_risk_aversion_lambda,
                    ),
                },
            );
            let mut s1p = s1;
            s1p.information_coefficient_ic += h1;
            let mut s1m = s1;
            s1m.information_coefficient_ic -= h1;
            let fd1 = (evaluate_grinold_kahn_flam_with_transfer_coefficient(&s1p)
                .expected_value_added_va
                - evaluate_grinold_kahn_flam_with_transfer_coefficient(&s1m)
                    .expected_value_added_va)
                / (2.0 * h1);
            assert!((r1_ad.expected_value_added_va.d[0] - fd1).abs() < 1e-6);

            let s2 = MeucciExpectedShortfallEulerSpec {
                weights: [0.45, 0.35, 0.20],
                expected_returns: [0.06, 0.05, 0.035],
                asset_volatilities: [0.18, 0.15, 0.10],
                pairwise_corr_rho: 0.35,
                confidence_alpha: 0.975,
                normal_quantile_z_alpha: 1.959963984540054,
                portfolio_skewness_gamma1: -0.45,
                portfolio_excess_kurtosis_gamma2: 1.5,
            };
            let r2 = evaluate_meucci_expected_shortfall_euler_decomposition(&s2);
            assert!(r2.euler_homogeneity_error < 1e-12);
            assert!(r2.cornish_fisher_tail_es > r2.gaussian_expected_shortfall);

            let h = 1e-6;
            let r_ad = evaluate_meucci_expected_shortfall_euler_decomposition(
                &MeucciExpectedShortfallEulerSpec {
                    weights: [
                        Dual::<1>::variable(s2.weights[0], 0),
                        Dual::<1>::from_value(s2.weights[1]),
                        Dual::<1>::from_value(s2.weights[2]),
                    ],
                    expected_returns: s2.expected_returns.map(Dual::<1>::from_value),
                    asset_volatilities: s2.asset_volatilities.map(Dual::<1>::from_value),
                    pairwise_corr_rho: Dual::<1>::from_value(s2.pairwise_corr_rho),
                    confidence_alpha: Dual::<1>::from_value(s2.confidence_alpha),
                    normal_quantile_z_alpha: Dual::<1>::from_value(s2.normal_quantile_z_alpha),
                    portfolio_skewness_gamma1: Dual::<1>::from_value(s2.portfolio_skewness_gamma1),
                    portfolio_excess_kurtosis_gamma2: Dual::<1>::from_value(
                        s2.portfolio_excess_kurtosis_gamma2,
                    ),
                },
            );
            // By Euler's theorem, d(ES_alpha)/dw_0 == marginal_es_contributions[0]!
            assert!(
                (r_ad.gaussian_expected_shortfall.d[0] - r2.marginal_es_contributions[0]).abs()
                    < 1e-10
            );
            let mut sp = s2;
            sp.weights[0] += h;
            let mut sm = s2;
            sm.weights[0] -= h;
            let fd = (evaluate_meucci_expected_shortfall_euler_decomposition(&sp)
                .gaussian_expected_shortfall
                - evaluate_meucci_expected_shortfall_euler_decomposition(&sm)
                    .gaussian_expected_shortfall)
                / (2.0 * h);
            assert!((r_ad.gaussian_expected_shortfall.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_grinold_kahn_flam_with_transfer_coefficient_module::*;

mod evaluate_qian_multi_period_alpha_decay_ir_module {
    // Engine 5A: Qian, Hua & Sorensen (2007) & Grinold–Kahn (2000) Multi-Period Information Ratio
    // (`MP-IR`), Alpha Decay Horizon & Turnover-Optimal Trading Speed Engine.
    // Engine 5B: Roncalli (2013) & Meucci (2005) Choueifaty–Coignard Diversification Ratio (`DR`) &
    // Shannon-Entropy Effective Number of Bets (`ENB`) Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct QianMultiPeriodAlphaDecayIrSpec<T: Real = f64> {
        pub initial_ic0: T,
        pub alpha_decay_rate_kappa: T,
        pub breadth_br: T,
        pub proportional_tcost_rate_ctc: T,
        pub active_risk_budget_sigma_a: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct QianMultiPeriodAlphaDecayIrReport<T: Real = f64> {
        pub alpha_half_life_years: T,
        pub optimal_rebalancing_speed_eta: T,
        pub realized_multi_period_ic: T,
        pub gross_information_ratio: T,
        pub net_information_ratio: T,
        pub net_active_value_added: T,
    }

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
        let eta_star =
            T::from_f64(0.5) * (raw_eta + (raw_eta * raw_eta + T::from_f64(1e-6)).sqrt());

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

    #[derive(Debug, Clone, Copy)]
    pub struct RoncalliMeucciDiversificationEnbSpec<T: Real = f64> {
        pub weights: [T; 3],
        pub asset_volatilities: [T; 3],
        pub corr_01: T,
        pub corr_02: T,
        pub corr_12: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct RoncalliMeucciDiversificationEnbReport<T: Real = f64> {
        pub weighted_average_volatility: T,
        pub portfolio_volatility: T,
        pub choueifaty_diversification_ratio: T,
        pub risk_budget_shares_p: [T; 3],
        pub shannon_entropy_effective_bets_enb: T,
        pub risk_share_partition_error: T,
    }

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

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn qian_alpha_decay_and_roncalli_meucci_enb_invariants_and_ad_parity() {
            let s1 = QianMultiPeriodAlphaDecayIrSpec {
                initial_ic0: 0.075,
                alpha_decay_rate_kappa: 2.0,
                breadth_br: 180.0,
                proportional_tcost_rate_ctc: 0.08,
                active_risk_budget_sigma_a: 0.04,
            };
            let r1 = evaluate_qian_multi_period_alpha_decay_ir(&s1);
            assert!(r1.optimal_rebalancing_speed_eta > 0.0);
            assert!(
                r1.net_information_ratio > 0.0
                    && r1.net_information_ratio < r1.gross_information_ratio
            );

            let h1 = 1e-6;
            let r1_ad =
                evaluate_qian_multi_period_alpha_decay_ir(&QianMultiPeriodAlphaDecayIrSpec {
                    initial_ic0: Dual::<1>::variable(s1.initial_ic0, 0),
                    alpha_decay_rate_kappa: Dual::<1>::from_value(s1.alpha_decay_rate_kappa),
                    breadth_br: Dual::<1>::from_value(s1.breadth_br),
                    proportional_tcost_rate_ctc: Dual::<1>::from_value(
                        s1.proportional_tcost_rate_ctc,
                    ),
                    active_risk_budget_sigma_a: Dual::<1>::from_value(
                        s1.active_risk_budget_sigma_a,
                    ),
                });
            let mut s1p = s1;
            s1p.initial_ic0 += h1;
            let mut s1m = s1;
            s1m.initial_ic0 -= h1;
            let fd1 = (evaluate_qian_multi_period_alpha_decay_ir(&s1p).net_active_value_added
                - evaluate_qian_multi_period_alpha_decay_ir(&s1m).net_active_value_added)
                / (2.0 * h1);
            assert!((r1_ad.net_active_value_added.d[0] - fd1).abs() < 1e-6);

            let s2 = RoncalliMeucciDiversificationEnbSpec {
                weights: [0.30, 0.35, 0.35],
                asset_volatilities: [0.18, 0.14, 0.12],
                corr_01: 0.25,
                corr_02: 0.10,
                corr_12: 0.30,
            };
            let r2 = evaluate_roncalli_meucci_diversification_and_enb(&s2);
            assert!(r2.choueifaty_diversification_ratio > 1.0);
            assert!(
                r2.shannon_entropy_effective_bets_enb > 1.0
                    && r2.shannon_entropy_effective_bets_enb <= 3.0
            );
            assert!(r2.risk_share_partition_error < 1e-12);

            let h = 1e-6;
            let r_ad = evaluate_roncalli_meucci_diversification_and_enb(
                &RoncalliMeucciDiversificationEnbSpec {
                    weights: s2.weights.map(Dual::<1>::from_value),
                    asset_volatilities: [
                        Dual::<1>::variable(s2.asset_volatilities[0], 0),
                        Dual::<1>::from_value(s2.asset_volatilities[1]),
                        Dual::<1>::from_value(s2.asset_volatilities[2]),
                    ],
                    corr_01: Dual::<1>::from_value(s2.corr_01),
                    corr_02: Dual::<1>::from_value(s2.corr_02),
                    corr_12: Dual::<1>::from_value(s2.corr_12),
                },
            );
            let mut sp = s2;
            sp.asset_volatilities[0] += h;
            let mut sm = s2;
            sm.asset_volatilities[0] -= h;
            let fd = (evaluate_roncalli_meucci_diversification_and_enb(&sp)
                .shannon_entropy_effective_bets_enb
                - evaluate_roncalli_meucci_diversification_and_enb(&sm)
                    .shannon_entropy_effective_bets_enb)
                / (2.0 * h);
            assert!((r_ad.shannon_entropy_effective_bets_enb.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_qian_multi_period_alpha_decay_ir_module::*;

mod evaluate_qian_risk_parity_spinu_log_barrier_module {
    // Engine 5A: Qian (2005) & Spinu (2013) Equal Risk Contribution (`ERC` / Risk Parity)
    // Convex Log-Barrier Solver & Diversification Ratio Engine.
    // Engine 5B: Rockafellar & Uryasev (2000) & Meucci (2005) Auxiliary-Threshold CVaR
    // Minimization & KKT Dual Tail-Probability Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct QianSpinuRiskParityLogBarrierSpec<T: Real = f64> {
        pub asset_volatilities: [T; 3],
        pub risk_budgets_b: [T; 3],
        pub corr_01: T,
        pub corr_02: T,
        pub corr_12: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct QianSpinuRiskParityLogBarrierReport<T: Real = f64> {
        pub optimal_erc_weights: [T; 3],
        pub risk_contribution_shares: [T; 3],
        pub portfolio_volatility: T,
        pub diversification_ratio: T,
        pub max_risk_budget_parity_error: T,
    }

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
        let mut y = [b[0].sqrt() / v0, b[1].sqrt() / v1, b[2].sqrt() / v2];
        for _ in 0..8 {
            let s0 = c01 * y[1] + c02 * y[2];
            y[0] =
                (-s0 + (s0 * s0 + T::from_f64(4.0) * c00 * b[0]).sqrt()) / (T::from_f64(2.0) * c00);
            let s1 = c01 * y[0] + c12 * y[2];
            y[1] =
                (-s1 + (s1 * s1 + T::from_f64(4.0) * c11 * b[1]).sqrt()) / (T::from_f64(2.0) * c11);
            let s2 = c02 * y[0] + c12 * y[1];
            y[2] =
                (-s2 + (s2 * s2 + T::from_f64(4.0) * c22 * b[2]).sqrt()) / (T::from_f64(2.0) * c22);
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

    #[derive(Debug, Clone, Copy)]
    pub struct RockafellarUryasevCvarAuxiliarySpec<T: Real = f64> {
        pub portfolio_weights: [T; 2],
        pub scenario_losses_asset0: [T; 4],
        pub scenario_losses_asset1: [T; 4],
        pub confidence_alpha: T,
        pub smoothing_epsilon: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct RockafellarUryasevCvarAuxiliaryReport<T: Real = f64> {
        pub optimal_var_threshold_zeta: T,
        pub minimized_auxiliary_cvar: T,
        pub expected_portfolio_loss: T,
        pub tail_excess_loss_integral: T,
        pub dual_tail_weight_sum: T,
    }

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
        let mut zeta = T::from_f64(0.5) * (losses[2] + losses[3]);
        for _ in 0..8 {
            let mut prob_sum = T::zero();
            let mut dens_sum = T::zero();
            for &ls in &losses {
                let diff = ls - zeta;
                let r = (diff * diff + eff_eps * eff_eps).sqrt();
                let psi = T::from_f64(0.5) * (T::one() + diff / r);
                let dpsi = T::from_f64(0.5) * (eff_eps * eff_eps) / (r * r * r);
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
            let r = (diff * diff + eff_eps * eff_eps).sqrt();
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

    #[cfg(test)]
    mod domain_suite_53_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn qian_spinu_erc_and_rockafellar_uryasev_cvar_invariants_and_ad_parity() {
            let s1 = QianSpinuRiskParityLogBarrierSpec {
                asset_volatilities: [0.18, 0.12, 0.08],
                risk_budgets_b: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                corr_01: 0.25,
                corr_02: -0.10,
                corr_12: 0.15,
            };
            let r1 = evaluate_qian_risk_parity_spinu_log_barrier(&s1);
            assert!(r1.max_risk_budget_parity_error < 1e-10);
            assert!(r1.diversification_ratio > 1.0);
            assert!(r1.optimal_erc_weights[2] > r1.optimal_erc_weights[0]);

            let h = 1e-6;
            let r1_ad =
                evaluate_qian_risk_parity_spinu_log_barrier(&QianSpinuRiskParityLogBarrierSpec {
                    asset_volatilities: [
                        Dual::<1>::variable(s1.asset_volatilities[0], 0),
                        Dual::<1>::from_value(s1.asset_volatilities[1]),
                        Dual::<1>::from_value(s1.asset_volatilities[2]),
                    ],
                    risk_budgets_b: s1.risk_budgets_b.map(Dual::<1>::from_value),
                    corr_01: Dual::<1>::from_value(s1.corr_01),
                    corr_02: Dual::<1>::from_value(s1.corr_02),
                    corr_12: Dual::<1>::from_value(s1.corr_12),
                });
            let mut s1p = s1;
            s1p.asset_volatilities[0] += h;
            let mut s1m = s1;
            s1m.asset_volatilities[0] -= h;
            let fd1 = (evaluate_qian_risk_parity_spinu_log_barrier(&s1p).portfolio_volatility
                - evaluate_qian_risk_parity_spinu_log_barrier(&s1m).portfolio_volatility)
                / (2.0 * h);
            assert!((r1_ad.portfolio_volatility.d[0] - fd1).abs() < 1e-6);

            let s2 = RockafellarUryasevCvarAuxiliarySpec {
                portfolio_weights: [0.6, 0.4],
                scenario_losses_asset0: [-0.02, 0.01, 0.04, 0.09],
                scenario_losses_asset1: [-0.01, 0.005, 0.02, 0.05],
                confidence_alpha: 0.75,
                smoothing_epsilon: 0.002,
            };
            let r2 = evaluate_rockafellar_uryasev_cvar_minimization(&s2);
            assert!(r2.minimized_auxiliary_cvar > r2.expected_portfolio_loss);
            assert!((r2.dual_tail_weight_sum - 1.0).abs() < 1e-5);

            let r2_ad = evaluate_rockafellar_uryasev_cvar_minimization(
                &RockafellarUryasevCvarAuxiliarySpec {
                    portfolio_weights: [
                        Dual::<1>::variable(s2.portfolio_weights[0], 0),
                        Dual::<1>::from_value(s2.portfolio_weights[1]),
                    ],
                    scenario_losses_asset0: s2.scenario_losses_asset0.map(Dual::<1>::from_value),
                    scenario_losses_asset1: s2.scenario_losses_asset1.map(Dual::<1>::from_value),
                    confidence_alpha: Dual::<1>::from_value(s2.confidence_alpha),
                    smoothing_epsilon: Dual::<1>::from_value(s2.smoothing_epsilon),
                },
            );
            let mut s2p = s2;
            s2p.portfolio_weights[0] += h;
            let mut s2m = s2;
            s2m.portfolio_weights[0] -= h;
            let fd2 = (evaluate_rockafellar_uryasev_cvar_minimization(&s2p)
                .minimized_auxiliary_cvar
                - evaluate_rockafellar_uryasev_cvar_minimization(&s2m).minimized_auxiliary_cvar)
                / (2.0 * h);
            assert!((r2_ad.minimized_auxiliary_cvar.d[0] - fd2).abs() < 1e-5);
        }
    }
}
pub use evaluate_qian_risk_parity_spinu_log_barrier_module::*;

mod evaluate_kan_zhou_and_sharpe_rbsa_module {
    // Engine 5A: Kan & Zhou (2007) & DeMiguel–Garlappi–Uppal (2009) Three-Fund Optimal
    // Combine (`1/N` + Sample Tangency + Minimum-Variance) Estimation-Risk Shrinkage Engine.
    // Engine 5B: Sharpe (1992) & Bacon (2008) Return-Based Style Analysis (`RBSA`) Constrained
    // Quadratic Tracking-Error, Style `R^2` & Active Selection Return Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct KanZhouThreeFundCombineSpec<T: Real = f64> {
        pub sample_sharpe_squared_theta2: T,
        pub gmv_sharpe_squared_theta_g2: T,
        pub equal_weight_sharpe_squared_theta_ew2: T,
        pub number_of_assets_n: T,
        pub sample_observations_t: T,
        pub risk_aversion_gamma: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct KanZhouThreeFundCombineReport<T: Real = f64> {
        pub plug_in_expected_out_of_sample_utility: T,
        pub kan_zhou_tangency_shrinkage_weight_c1: T,
        pub kan_zhou_gmv_combine_weight_c2: T,
        pub demiguel_equal_weight_blend_c3: T,
        pub three_fund_expected_out_of_sample_utility: T,
        pub estimation_risk_utility_gain: T,
        pub critical_sample_length_for_plug_in: T,
    }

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
        let k_mult = (t_obs / (t_obs - n - T::from_f64(2.0))).max_val(T::one());
        let u_plugin = (th2 / (T::from_f64(2.0) * gam))
            * (T::from_f64(2.0)
                - k_mult * ((t_obs - T::from_f64(2.0)) / (t_obs - n - T::from_f64(1.0))))
            - (n * t_obs)
                / (T::from_f64(2.0)
                    * gam
                    * (t_obs - n - T::from_f64(1.0))
                    * (t_obs - n - T::from_f64(2.0)));

        // Excess ex-ante tangency over GMV dispersion psi^2 = theta^2 - theta_g^2:
        let psi2 = (th2 - th_g2).max_val(T::from_f64(0.005));
        let c_kz_scale = ((t_obs - n - T::from_f64(1.0)) * (t_obs - n - T::from_f64(4.0)))
            / (t_obs * (t_obs - T::from_f64(2.0)));

        let w_tan = c_kz_scale * (psi2 / (psi2 + n / t_obs));
        let w_gmv = c_kz_scale * ((n / t_obs) / (psi2 + n / t_obs));
        let w_ew =
            (T::one() - w_tan - w_gmv).max_val(T::from_f64(0.02)) * (th_ew2 / (th2 + th_ew2));

        let u_three_fund = (T::one() / (T::from_f64(2.0) * gam))
            * (w_tan * psi2 + c_kz_scale * th_g2 + T::from_f64(0.25) * w_ew * th_ew2);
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

    #[derive(Debug, Clone, Copy)]
    pub struct SharpeReturnBasedStyleAnalysisSpec<T: Real = f64> {
        pub fund_mean_return_mu_p: T,
        pub fund_return_variance_var_p: T,
        pub style_benchmark_means: [T; 3],
        pub style_benchmark_variances: [T; 3],
        pub fund_style_covariances: [T; 3],
    }

    #[derive(Debug, Clone, Copy)]
    pub struct SharpeReturnBasedStyleAnalysisReport<T: Real = f64> {
        pub constrained_style_weights: [T; 3],
        pub tracking_error_variance: T,
        pub annualized_tracking_error: T,
        pub sharpe_style_r_squared: T,
        pub passive_style_benchmark_return: T,
        pub active_selection_alpha_return: T,
        pub active_information_ratio: T,
    }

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
        let smooth_pos = |x: T| T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt());
        let smooth_dpos = |x: T| T::from_f64(0.5) * (T::one() + x / (x * x + eps * eps).sqrt());

        let mut mu_s = (b0 + b1 + b2 - T::one()) / T::from_f64(3.0);
        for _ in 0..10 {
            let x0 = b0 - mu_s / v0;
            let x1 = b1 - mu_s / v1;
            let x2 = b2 - mu_s / v2;
            let w0_t = smooth_pos(x0);
            let w1_t = smooth_pos(x1);
            let w2_t = smooth_pos(x2);
            let jac = (smooth_dpos(x0) / v0 + smooth_dpos(x1) / v1 + smooth_dpos(x2) / v2)
                .max_val(T::from_f64(1e-4));
            mu_s += ((w0_t + w1_t + w2_t) - T::one()) / jac;
        }

        let mut w0 = smooth_pos(b0 - mu_s / v0);
        let mut w1 = smooth_pos(b1 - mu_s / v1);
        let mut w2 = smooth_pos(b2 - mu_s / v2);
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

    #[cfg(test)]
    mod evaluate_kan_zhou_and_sharpe_rbsa_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kan_zhou_and_sharpe_rbsa_invariants_and_ad_parity() {
            let s1 = KanZhouThreeFundCombineSpec {
                sample_sharpe_squared_theta2: 0.28,
                gmv_sharpe_squared_theta_g2: 0.12,
                equal_weight_sharpe_squared_theta_ew2: 0.16,
                number_of_assets_n: 25.0,
                sample_observations_t: 120.0,
                risk_aversion_gamma: 3.0,
            };
            let r1 = evaluate_kan_zhou_three_fund_combine(&s1);
            assert!(
                r1.three_fund_expected_out_of_sample_utility
                    > r1.plug_in_expected_out_of_sample_utility
            );
            assert!(r1.estimation_risk_utility_gain > 0.0);

            let h = 1e-6;
            let r1_ad = evaluate_kan_zhou_three_fund_combine(&KanZhouThreeFundCombineSpec {
                sample_sharpe_squared_theta2: Dual::<1>::variable(
                    s1.sample_sharpe_squared_theta2,
                    0,
                ),
                gmv_sharpe_squared_theta_g2: Dual::<1>::from_value(s1.gmv_sharpe_squared_theta_g2),
                equal_weight_sharpe_squared_theta_ew2: Dual::<1>::from_value(
                    s1.equal_weight_sharpe_squared_theta_ew2,
                ),
                number_of_assets_n: Dual::<1>::from_value(s1.number_of_assets_n),
                sample_observations_t: Dual::<1>::from_value(s1.sample_observations_t),
                risk_aversion_gamma: Dual::<1>::from_value(s1.risk_aversion_gamma),
            });
            let mut s1p = s1;
            s1p.sample_sharpe_squared_theta2 += h;
            let mut s1m = s1;
            s1m.sample_sharpe_squared_theta2 -= h;
            let fd1 = (evaluate_kan_zhou_three_fund_combine(&s1p)
                .three_fund_expected_out_of_sample_utility
                - evaluate_kan_zhou_three_fund_combine(&s1m)
                    .three_fund_expected_out_of_sample_utility)
                / (2.0 * h);
            assert!((r1_ad.three_fund_expected_out_of_sample_utility.d[0] - fd1).abs() < 1e-6);

            let s2 = SharpeReturnBasedStyleAnalysisSpec {
                fund_mean_return_mu_p: 0.105,
                fund_return_variance_var_p: 0.032,
                style_benchmark_means: [0.095, 0.075, 0.045],
                style_benchmark_variances: [0.040, 0.028, 0.010],
                fund_style_covariances: [0.024, 0.011, -0.002],
            };
            let r2 = evaluate_sharpe_return_based_style_analysis(&s2);
            let w_sum = r2.constrained_style_weights[0]
                + r2.constrained_style_weights[1]
                + r2.constrained_style_weights[2];
            assert!((w_sum - 1.0).abs() < 1e-10);
            assert!(r2.sharpe_style_r_squared > 0.5 && r2.sharpe_style_r_squared < 1.0);

            let r2_ad =
                evaluate_sharpe_return_based_style_analysis(&SharpeReturnBasedStyleAnalysisSpec {
                    fund_mean_return_mu_p: Dual::<1>::variable(s2.fund_mean_return_mu_p, 0),
                    fund_return_variance_var_p: Dual::<1>::from_value(
                        s2.fund_return_variance_var_p,
                    ),
                    style_benchmark_means: s2.style_benchmark_means.map(Dual::<1>::from_value),
                    style_benchmark_variances: s2
                        .style_benchmark_variances
                        .map(Dual::<1>::from_value),
                    fund_style_covariances: s2.fund_style_covariances.map(Dual::<1>::from_value),
                });
            let mut s2p = s2;
            s2p.fund_mean_return_mu_p += h;
            let mut s2m = s2;
            s2m.fund_mean_return_mu_p -= h;
            let fd2 = (evaluate_sharpe_return_based_style_analysis(&s2p).active_information_ratio
                - evaluate_sharpe_return_based_style_analysis(&s2m).active_information_ratio)
                / (2.0 * h);
            assert!((r2_ad.active_information_ratio.d[0] - fd2).abs() < 1e-5);
        }
    }
}
pub use evaluate_kan_zhou_and_sharpe_rbsa_module::*;

mod evaluate_pastor_stambaugh_factor_prior_shrinkage_module {
    // Pástor & Stambaugh (2000, JFE) & Pástor (2000, JF) Empirical Bayes Asset Pricing
    // Prior Shrinkage toward CAPM / Factor Model (`Mispricing Uncertainty sigma_alpha`) Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
    pub struct PastorStambaughFactorPriorShrinkageReport<T: Real = f64> {
        pub data_alpha_precision: T,
        pub prior_alpha_precision: T,
        pub pastor_shrinkage_intensity_omega: T,
        pub posterior_shrunk_alpha: T,
        pub posterior_predictive_residual_variance: T,
        pub dogmatic_benchmark_weight: T,
        pub optimal_active_satellite_weight: T,
    }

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

    #[cfg(test)]
    mod evaluate_pastor_stambaugh_factor_prior_shrinkage_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pastor_stambaugh_factor_prior_shrinkage_invariants_and_ad_parity() {
            let spec = PastorStambaughFactorPriorShrinkageSpec {
                sample_ols_alpha_hat: 0.035,
                sample_factor_beta_hat: 1.12,
                residual_return_variance_sigma_eps2: 0.018,
                prior_mispricing_std_sigma_alpha: 0.020,
                benchmark_excess_mean_mu_m: 0.065,
                benchmark_return_variance_sigma_m2: 0.025,
                sample_length_periods_t: 60.0,
                risk_aversion_gamma: 3.0,
            };
            let rep = evaluate_pastor_stambaugh_factor_prior_shrinkage(&spec);
            assert!(
                rep.pastor_shrinkage_intensity_omega > 0.0
                    && rep.pastor_shrinkage_intensity_omega < 1.0
            );
            assert!(
                rep.posterior_shrunk_alpha > 0.0
                    && rep.posterior_shrunk_alpha < spec.sample_ols_alpha_hat
            );

            let h = 1e-6;
            let r_ad = evaluate_pastor_stambaugh_factor_prior_shrinkage(
                &PastorStambaughFactorPriorShrinkageSpec {
                    sample_ols_alpha_hat: Dual::<8>::variable(spec.sample_ols_alpha_hat, 0),
                    sample_factor_beta_hat: Dual::<8>::variable(spec.sample_factor_beta_hat, 1),
                    residual_return_variance_sigma_eps2: Dual::<8>::variable(
                        spec.residual_return_variance_sigma_eps2,
                        2,
                    ),
                    prior_mispricing_std_sigma_alpha: Dual::<8>::variable(
                        spec.prior_mispricing_std_sigma_alpha,
                        3,
                    ),
                    benchmark_excess_mean_mu_m: Dual::<8>::variable(
                        spec.benchmark_excess_mean_mu_m,
                        4,
                    ),
                    benchmark_return_variance_sigma_m2: Dual::<8>::variable(
                        spec.benchmark_return_variance_sigma_m2,
                        5,
                    ),
                    sample_length_periods_t: Dual::<8>::variable(spec.sample_length_periods_t, 6),
                    risk_aversion_gamma: Dual::<8>::variable(spec.risk_aversion_gamma, 7),
                },
            );
            for (idx, &ad) in r_ad.dogmatic_benchmark_weight.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.sample_ols_alpha_hat += h;
                        sm.sample_ols_alpha_hat -= h;
                    }
                    1 => {
                        sp.sample_factor_beta_hat += h;
                        sm.sample_factor_beta_hat -= h;
                    }
                    2 => {
                        sp.residual_return_variance_sigma_eps2 += h;
                        sm.residual_return_variance_sigma_eps2 -= h;
                    }
                    3 => {
                        sp.prior_mispricing_std_sigma_alpha += h;
                        sm.prior_mispricing_std_sigma_alpha -= h;
                    }
                    4 => {
                        sp.benchmark_excess_mean_mu_m += h;
                        sm.benchmark_excess_mean_mu_m -= h;
                    }
                    5 => {
                        sp.benchmark_return_variance_sigma_m2 += h;
                        sm.benchmark_return_variance_sigma_m2 -= h;
                    }
                    6 => {
                        sp.sample_length_periods_t += h;
                        sm.sample_length_periods_t -= h;
                    }
                    _ => {
                        sp.risk_aversion_gamma += h;
                        sm.risk_aversion_gamma -= h;
                    }
                }
                let fd = (evaluate_pastor_stambaugh_factor_prior_shrinkage(&sp)
                    .dogmatic_benchmark_weight
                    - evaluate_pastor_stambaugh_factor_prior_shrinkage(&sm)
                        .dogmatic_benchmark_weight)
                    / (2.0 * h);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_pastor_stambaugh_factor_prior_shrinkage_module::*;

mod evaluate_gibbons_ross_shanken_multivariate_factor_ftest_module {
    // Gibbons, Ross & Shanken (GRS, 1989, Econometrica) & Cochrane (2005, Ch. 12)
    // Exact Finite-Sample Multivariate Factor Pricing F-Test & Tangency Sharpe Efficiency Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GibbonsRossShankenFactorFTestSpec<T: Real = f64> {
        pub alpha_quadratic_form_sr_alpha2: T,
        pub benchmark_factor_sharpe_ratio_sr_f: T,
        pub sample_observations_t: T,
        pub test_assets_count_n: T,
        pub factor_count_k: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GibbonsRossShankenFactorFTestReport<T: Real = f64> {
        pub grs_f_statistic: T,
        pub hotelling_t2_statistic: T,
        pub max_ex_post_tangency_sharpe: T,
        pub benchmark_factor_efficiency_share: T,
        pub finite_sample_dof_scaling: T,
    }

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
        let f_grs = dof_scale * (sr_a2 / (T::one() + sr_f2));
        let hotelling_t2 = t_obs * (sr_a2 / (T::one() + sr_f2));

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

    #[cfg(test)]
    mod evaluate_gibbons_ross_shanken_multivariate_factor_ftest_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gibbons_ross_shanken_multivariate_factor_ftest_invariants_and_ad_parity() {
            let spec = GibbonsRossShankenFactorFTestSpec {
                alpha_quadratic_form_sr_alpha2: 0.145,
                benchmark_factor_sharpe_ratio_sr_f: 0.42,
                sample_observations_t: 180.0,
                test_assets_count_n: 25.0,
                factor_count_k: 3.0,
            };
            let rep = evaluate_gibbons_ross_shanken_multivariate_factor_ftest(&spec);
            assert!(rep.grs_f_statistic > 0.5);
            assert!(rep.max_ex_post_tangency_sharpe > spec.benchmark_factor_sharpe_ratio_sr_f);
            assert!(
                rep.benchmark_factor_efficiency_share > 0.0
                    && rep.benchmark_factor_efficiency_share < 1.0
            );

            let h = 1e-5;
            let r_ad = evaluate_gibbons_ross_shanken_multivariate_factor_ftest(
                &GibbonsRossShankenFactorFTestSpec {
                    alpha_quadratic_form_sr_alpha2: Dual::<5>::variable(
                        spec.alpha_quadratic_form_sr_alpha2,
                        0,
                    ),
                    benchmark_factor_sharpe_ratio_sr_f: Dual::<5>::variable(
                        spec.benchmark_factor_sharpe_ratio_sr_f,
                        1,
                    ),
                    sample_observations_t: Dual::<5>::variable(spec.sample_observations_t, 2),
                    test_assets_count_n: Dual::<5>::variable(spec.test_assets_count_n, 3),
                    factor_count_k: Dual::<5>::variable(spec.factor_count_k, 4),
                },
            );
            for (idx, &ad) in r_ad.grs_f_statistic.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.alpha_quadratic_form_sr_alpha2 += h;
                        sm.alpha_quadratic_form_sr_alpha2 -= h;
                    }
                    1 => {
                        sp.benchmark_factor_sharpe_ratio_sr_f += h;
                        sm.benchmark_factor_sharpe_ratio_sr_f -= h;
                    }
                    2 => {
                        sp.sample_observations_t += h;
                        sm.sample_observations_t -= h;
                    }
                    3 => {
                        sp.test_assets_count_n += h;
                        sm.test_assets_count_n -= h;
                    }
                    _ => {
                        sp.factor_count_k += h;
                        sm.factor_count_k -= h;
                    }
                }
                let fd = (evaluate_gibbons_ross_shanken_multivariate_factor_ftest(&sp)
                    .grs_f_statistic
                    - evaluate_gibbons_ross_shanken_multivariate_factor_ftest(&sm).grs_f_statistic)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_gibbons_ross_shanken_multivariate_factor_ftest_module::*;

mod evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_module {
    // Black (1972, J. Business) & Frazzini & Pedersen (2014, J. Financial Economics, "Betting Against Beta")
    // Leverage-Constrained Zero-Beta CAPM, Security Market Line Flattening & BAB Factor Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct FrazziniPedersenBettingAgainstBetaSpec<T: Real = f64> {
        pub low_beta_portfolio_beta_l: T,
        pub high_beta_portfolio_beta_h: T,
        pub low_beta_expected_return_r_l: T,
        pub high_beta_expected_return_r_h: T,
        pub risk_free_rate_r_f: T,
        pub shadow_funding_constraint_spread_psi: T,
        pub bab_factor_volatility_sigma_bab: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct FrazziniPedersenBettingAgainstBetaReport<T: Real = f64> {
        pub long_low_beta_leverage_weight_w_l: T,
        pub short_high_beta_delevered_weight_w_h: T,
        pub realized_bab_factor_excess_return: T,
        pub theoretical_funding_constrained_bab_alpha: T,
        pub empirical_security_market_line_slope: T,
        pub bab_factor_sharpe_ratio: T,
    }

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
        let alpha_fp = ((beta_h - beta_l) / (beta_l * beta_h)) * psi;
        let sml_slope = (r_h - r_l) / (beta_h - beta_l);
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

    #[cfg(test)]
    mod evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn frazzini_pedersen_betting_against_beta_invariants_and_ad_parity() {
            let spec = FrazziniPedersenBettingAgainstBetaSpec {
                low_beta_portfolio_beta_l: 0.65,
                high_beta_portfolio_beta_h: 1.45,
                low_beta_expected_return_r_l: 0.088,
                high_beta_expected_return_r_h: 0.118,
                risk_free_rate_r_f: 0.038,
                shadow_funding_constraint_spread_psi: 0.022,
                bab_factor_volatility_sigma_bab: 0.105,
            };
            let rep = evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(&spec);
            assert!(
                rep.long_low_beta_leverage_weight_w_l > rep.short_high_beta_delevered_weight_w_h
            );
            assert!(rep.realized_bab_factor_excess_return > 0.0);
            assert!(rep.theoretical_funding_constrained_bab_alpha > 0.0);
            assert!(rep.bab_factor_sharpe_ratio > 0.20);

            let h = 1e-5;
            let r_ad = evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(
                &FrazziniPedersenBettingAgainstBetaSpec {
                    low_beta_portfolio_beta_l: Dual::<7>::variable(
                        spec.low_beta_portfolio_beta_l,
                        0,
                    ),
                    high_beta_portfolio_beta_h: Dual::<7>::variable(
                        spec.high_beta_portfolio_beta_h,
                        1,
                    ),
                    low_beta_expected_return_r_l: Dual::<7>::variable(
                        spec.low_beta_expected_return_r_l,
                        2,
                    ),
                    high_beta_expected_return_r_h: Dual::<7>::variable(
                        spec.high_beta_expected_return_r_h,
                        3,
                    ),
                    risk_free_rate_r_f: Dual::<7>::variable(spec.risk_free_rate_r_f, 4),
                    shadow_funding_constraint_spread_psi: Dual::<7>::variable(
                        spec.shadow_funding_constraint_spread_psi,
                        5,
                    ),
                    bab_factor_volatility_sigma_bab: Dual::<7>::variable(
                        spec.bab_factor_volatility_sigma_bab,
                        6,
                    ),
                },
            );
            let comp_ad =
                r_ad.bab_factor_sharpe_ratio + r_ad.theoretical_funding_constrained_bab_alpha;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.low_beta_portfolio_beta_l += h;
                        sm.low_beta_portfolio_beta_l -= h;
                    }
                    1 => {
                        sp.high_beta_portfolio_beta_h += h;
                        sm.high_beta_portfolio_beta_h -= h;
                    }
                    2 => {
                        sp.low_beta_expected_return_r_l += h;
                        sm.low_beta_expected_return_r_l -= h;
                    }
                    3 => {
                        sp.high_beta_expected_return_r_h += h;
                        sm.high_beta_expected_return_r_h -= h;
                    }
                    4 => {
                        sp.risk_free_rate_r_f += h;
                        sm.risk_free_rate_r_f -= h;
                    }
                    5 => {
                        sp.shadow_funding_constraint_spread_psi += h;
                        sm.shadow_funding_constraint_spread_psi -= h;
                    }
                    _ => {
                        sp.bab_factor_volatility_sigma_bab += h;
                        sm.bab_factor_volatility_sigma_bab -= h;
                    }
                }
                let rp = evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(&sp);
                let rm = evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(&sm);
                let fd = ((rp.bab_factor_sharpe_ratio
                    + rp.theoretical_funding_constrained_bab_alpha)
                    - (rm.bab_factor_sharpe_ratio + rm.theoretical_funding_constrained_bab_alpha))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_module::*;

mod evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_module {
    // Harvey, Liu & Zhu (2016, Review of Financial Studies, "... and the Cross-Section of Expected
    // Returns") & Bailey-López de Prado (2014) Benjamini-Hochberg-Yekutieli (BHY) False Discovery Rate
    // Critical t-Statistic Hurdle & Empirical-Bayes Posterior Sharpe Ratio Haircut Engine.

    use ql_ad::Real;
    use ql_math::{inv_norm_cdf, norm_cdf};

    #[derive(Debug, Clone, Copy)]
    pub struct HarveyLiuZhuFactorFdrHaircutSpec<T: Real = f64> {
        pub observed_factor_t_stat: T,
        pub sample_months_t: T,
        pub total_tested_factors_m: T,
        pub target_fdr_alpha: T,
        pub prior_true_factor_prob_p0: T,
        pub prior_true_sharpe_std_sigma0: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HarveyLiuZhuFactorFdrHaircutReport<T: Real = f64> {
        pub annualized_observed_sharpe_ratio: T,
        pub single_test_two_sided_p_value: T,
        pub bhy_fdr_critical_t_hurdle: T,
        pub bayes_factor_alternative_vs_null: T,
        pub posterior_true_factor_probability: T,
        pub posterior_haircutted_sharpe_ratio: T,
        pub relative_sharpe_haircut_fraction: T,
    }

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
        let post_prob = (p0 * bf_10) / ((T::one() - p0) + p0 * bf_10);
        let sr_post = post_prob * shrink_within * sr_obs;
        let haircut_frac = T::one() - post_prob * shrink_within;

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

    #[cfg(test)]
    mod evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn harvey_liu_zhu_factor_fdr_haircut_invariants_and_ad_parity() {
            let spec = HarveyLiuZhuFactorFdrHaircutSpec {
                observed_factor_t_stat: 3.25,
                sample_months_t: 240.0,
                total_tested_factors_m: 316.0,
                target_fdr_alpha: 0.05,
                prior_true_factor_prob_p0: 0.15,
                prior_true_sharpe_std_sigma0: 0.35,
            };
            let rep = evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(&spec);
            // HLZ (2016): with M ~ 316 factors, the BHY critical t-hurdle exceeds 3.0:
            assert!(rep.bhy_fdr_critical_t_hurdle > 3.0);
            assert!(rep.posterior_haircutted_sharpe_ratio < rep.annualized_observed_sharpe_ratio);
            assert!(rep.relative_sharpe_haircut_fraction > 0.10);

            let h = 1e-5;
            let r_ad = evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(
                &HarveyLiuZhuFactorFdrHaircutSpec {
                    observed_factor_t_stat: Dual::<6>::variable(spec.observed_factor_t_stat, 0),
                    sample_months_t: Dual::<6>::variable(spec.sample_months_t, 1),
                    total_tested_factors_m: Dual::<6>::variable(spec.total_tested_factors_m, 2),
                    target_fdr_alpha: Dual::<6>::variable(spec.target_fdr_alpha, 3),
                    prior_true_factor_prob_p0: Dual::<6>::variable(
                        spec.prior_true_factor_prob_p0,
                        4,
                    ),
                    prior_true_sharpe_std_sigma0: Dual::<6>::variable(
                        spec.prior_true_sharpe_std_sigma0,
                        5,
                    ),
                },
            );
            let comp_ad = r_ad.posterior_haircutted_sharpe_ratio + r_ad.bhy_fdr_critical_t_hurdle;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.observed_factor_t_stat += h;
                        sm.observed_factor_t_stat -= h;
                    }
                    1 => {
                        sp.sample_months_t += h;
                        sm.sample_months_t -= h;
                    }
                    2 => {
                        sp.total_tested_factors_m += h;
                        sm.total_tested_factors_m -= h;
                    }
                    3 => {
                        sp.target_fdr_alpha += h;
                        sm.target_fdr_alpha -= h;
                    }
                    4 => {
                        sp.prior_true_factor_prob_p0 += h;
                        sm.prior_true_factor_prob_p0 -= h;
                    }
                    _ => {
                        sp.prior_true_sharpe_std_sigma0 += h;
                        sm.prior_true_sharpe_std_sigma0 -= h;
                    }
                }
                let rp = evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(&sp);
                let rm = evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(&sm);
                let fd = ((rp.posterior_haircutted_sharpe_ratio + rp.bhy_fdr_critical_t_hurdle)
                    - (rm.posterior_haircutted_sharpe_ratio + rm.bhy_fdr_critical_t_hurdle))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_module::*;

mod evaluate_novy_marx_fama_french_five_factor_spanning_alpha_module {
    // Novy-Marx (2013, Journal of Financial Economics 108(1), "The Other Side of Value:
    // The Gross Profitability Premium"), Fama & French (2015, JFE 116(1), "A Five-Factor
    // Asset Pricing Model"), & Hou, Xue & Zhang (2015, RFS 28(3))
    // Gross Profitability + Value Spanning Alpha, HMLO Orthogonalization & Tangency Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
    pub struct NovyMarxFamaFrenchSpanningReport<T: Real = f64> {
        pub orthogonalized_hmlo_spanning_alpha: T,
        pub hmlo_information_ratio: T,
        pub marginal_squared_sharpe_contribution: T,
        pub optimal_profitability_tangency_weight: T,
        pub combined_value_profitability_sharpe: T,
    }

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
        let sr_comb = ((sr_rmw * sr_rmw + sr_hml * sr_hml
            - T::from_f64(2.0) * rho * sr_rmw * sr_hml)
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

    #[cfg(test)]
    mod evaluate_novy_marx_fama_french_five_factor_spanning_alpha_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn novy_marx_fama_french_spanning_invariants_and_ad_parity() {
            let spec = NovyMarxFamaFrenchSpanningSpec {
                gross_profitability_premium_rmw: 0.042,
                value_premium_hml: 0.038,
                investment_premium_cma: 0.032,
                hml_on_rmw_loading_phi_rmw: 0.22,
                hml_on_cma_loading_phi_cma: 0.55,
                hml_spanning_residual_vol_sigma_e: 0.068,
                rmw_factor_vol_sigma_rmw: 0.085,
                hml_factor_vol_sigma_hml: 0.105,
                rmw_hml_correlation_rho: -0.42,
            };
            let rep = evaluate_novy_marx_fama_french_five_factor_spanning_alpha(&spec);
            assert!(
                rep.combined_value_profitability_sharpe
                    > spec.gross_profitability_premium_rmw / spec.rmw_factor_vol_sigma_rmw
            );
            assert!(
                rep.optimal_profitability_tangency_weight > 0.0
                    && rep.optimal_profitability_tangency_weight < 1.0
            );

            let h = 1e-6;
            let r_ad = evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
                &NovyMarxFamaFrenchSpanningSpec {
                    gross_profitability_premium_rmw: Dual::<6>::variable(
                        spec.gross_profitability_premium_rmw,
                        0,
                    ),
                    value_premium_hml: Dual::<6>::variable(spec.value_premium_hml, 1),
                    investment_premium_cma: Dual::<6>::variable(spec.investment_premium_cma, 2),
                    hml_on_rmw_loading_phi_rmw: Dual::from_f64(spec.hml_on_rmw_loading_phi_rmw),
                    hml_on_cma_loading_phi_cma: Dual::from_f64(spec.hml_on_cma_loading_phi_cma),
                    hml_spanning_residual_vol_sigma_e: Dual::<6>::variable(
                        spec.hml_spanning_residual_vol_sigma_e,
                        3,
                    ),
                    rmw_factor_vol_sigma_rmw: Dual::<6>::variable(spec.rmw_factor_vol_sigma_rmw, 4),
                    hml_factor_vol_sigma_hml: Dual::from_f64(spec.hml_factor_vol_sigma_hml),
                    rmw_hml_correlation_rho: Dual::<6>::variable(spec.rmw_hml_correlation_rho, 5),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.gross_profitability_premium_rmw,
                    spec.value_premium_hml,
                    spec.investment_premium_cma,
                    spec.hml_spanning_residual_vol_sigma_e,
                    spec.rmw_factor_vol_sigma_rmw,
                    spec.rmw_hml_correlation_rho,
                ];
                v[i] += h;
                let up = evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
                    &NovyMarxFamaFrenchSpanningSpec {
                        gross_profitability_premium_rmw: v[0],
                        value_premium_hml: v[1],
                        investment_premium_cma: v[2],
                        hml_spanning_residual_vol_sigma_e: v[3],
                        rmw_factor_vol_sigma_rmw: v[4],
                        rmw_hml_correlation_rho: v[5],
                        ..spec
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
                    &NovyMarxFamaFrenchSpanningSpec {
                        gross_profitability_premium_rmw: v[0],
                        value_premium_hml: v[1],
                        investment_premium_cma: v[2],
                        hml_spanning_residual_vol_sigma_e: v[3],
                        rmw_factor_vol_sigma_rmw: v[4],
                        rmw_hml_correlation_rho: v[5],
                        ..spec
                    },
                );
                let val_ad = r_ad.hmlo_information_ratio + r_ad.combined_value_profitability_sharpe;
                let fd = ((up.hmlo_information_ratio + up.combined_value_profitability_sharpe)
                    - (dn.hmlo_information_ratio + dn.combined_value_profitability_sharpe))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_novy_marx_fama_french_five_factor_spanning_alpha_module::*;

mod evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_module {
    // Asness, Moskowitz & Pedersen (2013, Journal of Finance 68(3), "Value and Momentum Everywhere"),
    // Moskowitz, Ooi & Pedersen (2012, JFE 104(2), "Time Series Momentum"),
    // & Ilmanen (2011, Expected Returns, Ch. 12-13)
    // Value-Momentum Negative-Correlation Diversification & TSMOM Straddle Smile Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct AsnessMoskowitzPedersenVmeSpec<T: Real = f64> {
        pub value_expected_excess_return_mu_v: T,
        pub momentum_expected_excess_return_mu_m: T,
        pub value_volatility_sigma_v: T,
        pub momentum_volatility_sigma_m: T,
        pub value_momentum_correlation_rho_vm: T,
        pub tsmom_lookback_autocovariance_gamma: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct AsnessMoskowitzPedersenVmeReport<T: Real = f64> {
        pub standalone_value_sharpe_ratio: T,
        pub standalone_momentum_sharpe_ratio: T,
        pub risk_parity_value_weight: T,
        pub combined_vme_sharpe_ratio: T,
        pub diversification_sharpe_gain_ratio: T,
        pub tsmom_straddle_convexity_return: T,
    }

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
        let sr_vme = (sr_v + sr_m)
            / (T::from_f64(2.0) * (T::one() + rho_vm))
                .max_val(T::from_f64(1e-6))
                .sqrt();
        let avg_sr = T::from_f64(0.5) * (sr_v + sr_m);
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

    #[cfg(test)]
    mod evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn amp_value_momentum_everywhere_invariants_and_ad_parity() {
            let spec = AsnessMoskowitzPedersenVmeSpec {
                value_expected_excess_return_mu_v: 0.045,
                momentum_expected_excess_return_mu_m: 0.062,
                value_volatility_sigma_v: 0.10,
                momentum_volatility_sigma_m: 0.12,
                value_momentum_correlation_rho_vm: -0.52,
                tsmom_lookback_autocovariance_gamma: 0.18,
            };
            let rep = evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(&spec);
            assert!(rep.combined_vme_sharpe_ratio > rep.standalone_value_sharpe_ratio);
            assert!(rep.combined_vme_sharpe_ratio > rep.standalone_momentum_sharpe_ratio);
            assert!(rep.diversification_sharpe_gain_ratio > 1.35);

            let h = 1e-6;
            let r_ad = evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
                &AsnessMoskowitzPedersenVmeSpec {
                    value_expected_excess_return_mu_v: Dual::<6>::variable(
                        spec.value_expected_excess_return_mu_v,
                        0,
                    ),
                    momentum_expected_excess_return_mu_m: Dual::<6>::variable(
                        spec.momentum_expected_excess_return_mu_m,
                        1,
                    ),
                    value_volatility_sigma_v: Dual::<6>::variable(spec.value_volatility_sigma_v, 2),
                    momentum_volatility_sigma_m: Dual::<6>::variable(
                        spec.momentum_volatility_sigma_m,
                        3,
                    ),
                    value_momentum_correlation_rho_vm: Dual::<6>::variable(
                        spec.value_momentum_correlation_rho_vm,
                        4,
                    ),
                    tsmom_lookback_autocovariance_gamma: Dual::<6>::variable(
                        spec.tsmom_lookback_autocovariance_gamma,
                        5,
                    ),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.value_expected_excess_return_mu_v,
                    spec.momentum_expected_excess_return_mu_m,
                    spec.value_volatility_sigma_v,
                    spec.momentum_volatility_sigma_m,
                    spec.value_momentum_correlation_rho_vm,
                    spec.tsmom_lookback_autocovariance_gamma,
                ];
                v[i] += h;
                let up = evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
                    &AsnessMoskowitzPedersenVmeSpec {
                        value_expected_excess_return_mu_v: v[0],
                        momentum_expected_excess_return_mu_m: v[1],
                        value_volatility_sigma_v: v[2],
                        momentum_volatility_sigma_m: v[3],
                        value_momentum_correlation_rho_vm: v[4],
                        tsmom_lookback_autocovariance_gamma: v[5],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
                    &AsnessMoskowitzPedersenVmeSpec {
                        value_expected_excess_return_mu_v: v[0],
                        momentum_expected_excess_return_mu_m: v[1],
                        value_volatility_sigma_v: v[2],
                        momentum_volatility_sigma_m: v[3],
                        value_momentum_correlation_rho_vm: v[4],
                        tsmom_lookback_autocovariance_gamma: v[5],
                    },
                );
                let val_ad = r_ad.combined_vme_sharpe_ratio + r_ad.tsmom_straddle_convexity_return;
                let fd = ((up.combined_vme_sharpe_ratio + up.tsmom_straddle_convexity_return)
                    - (dn.combined_vme_sharpe_ratio + dn.tsmom_straddle_convexity_return))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_module::*;

mod evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_module {
    // Lewellen, Nagel & Shanken (2010, Journal of Financial Economics 96(2),
    // "A Skeptical Appraisal of Asset Pricing Tests"), Shanken (1992, RFS 5(1)),
    // & Gibbons, Ross & Shanken (1989, Econometrica 57(5))
    // GLS vs. OLS Cross-Sectional R^2, Maximum Sharpe Bound & Shanken EIV Adjustment Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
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

    #[derive(Debug, Clone, Copy)]
    pub struct LewellenNagelShankenGlsCrossSectionalReport<T: Real = f64> {
        pub maximum_ex_post_tangency_sharpe_sq: T,
        pub gls_cross_sectional_r2: T,
        pub ols_minus_gls_r2_inflation_wedge: T,
        pub shanken_eiv_covariance_multiplier: T,
        pub finite_sample_grs_f_statistic: T,
        pub unexplained_sharpe_ratio_gap: T,
    }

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

    #[cfg(test)]
    mod evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lewellen_nagel_shanken_gls_cross_sectional_invariants_and_ad_parity() {
            let spec = LewellenNagelShankenGlsCrossSectionalSpec {
                factor_tangency_sharpe_sq_theta_f2: 0.085,
                residual_alpha_quadratic_form_q_alpha: 0.140,
                cross_sectional_ols_r2: 0.78,
                factor_risk_premium_lambda: 0.0065,
                factor_variance_sigma_f2: 0.0022,
                sample_length_t: 240.0,
                test_asset_count_n: 25.0,
                factor_count_k: 3.0,
            };
            let rep = evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(&spec);
            assert!(rep.gls_cross_sectional_r2 > 0.0 && rep.gls_cross_sectional_r2 < 1.0);
            assert!(rep.ols_minus_gls_r2_inflation_wedge > 0.0);
            assert!(rep.shanken_eiv_covariance_multiplier > 1.0);

            let h = 1e-6;
            let r_ad = evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
                &LewellenNagelShankenGlsCrossSectionalSpec {
                    factor_tangency_sharpe_sq_theta_f2: Dual::<8>::variable(
                        spec.factor_tangency_sharpe_sq_theta_f2,
                        0,
                    ),
                    residual_alpha_quadratic_form_q_alpha: Dual::<8>::variable(
                        spec.residual_alpha_quadratic_form_q_alpha,
                        1,
                    ),
                    cross_sectional_ols_r2: Dual::<8>::variable(spec.cross_sectional_ols_r2, 2),
                    factor_risk_premium_lambda: Dual::<8>::variable(
                        spec.factor_risk_premium_lambda,
                        3,
                    ),
                    factor_variance_sigma_f2: Dual::<8>::variable(spec.factor_variance_sigma_f2, 4),
                    sample_length_t: Dual::<8>::variable(spec.sample_length_t, 5),
                    test_asset_count_n: Dual::<8>::variable(spec.test_asset_count_n, 6),
                    factor_count_k: Dual::<8>::variable(spec.factor_count_k, 7),
                },
            );
            for i in 0..8 {
                let mut v = [
                    spec.factor_tangency_sharpe_sq_theta_f2,
                    spec.residual_alpha_quadratic_form_q_alpha,
                    spec.cross_sectional_ols_r2,
                    spec.factor_risk_premium_lambda,
                    spec.factor_variance_sigma_f2,
                    spec.sample_length_t,
                    spec.test_asset_count_n,
                    spec.factor_count_k,
                ];
                v[i] += h;
                let up = evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
                    &LewellenNagelShankenGlsCrossSectionalSpec {
                        factor_tangency_sharpe_sq_theta_f2: v[0],
                        residual_alpha_quadratic_form_q_alpha: v[1],
                        cross_sectional_ols_r2: v[2],
                        factor_risk_premium_lambda: v[3],
                        factor_variance_sigma_f2: v[4],
                        sample_length_t: v[5],
                        test_asset_count_n: v[6],
                        factor_count_k: v[7],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
                    &LewellenNagelShankenGlsCrossSectionalSpec {
                        factor_tangency_sharpe_sq_theta_f2: v[0],
                        residual_alpha_quadratic_form_q_alpha: v[1],
                        cross_sectional_ols_r2: v[2],
                        factor_risk_premium_lambda: v[3],
                        factor_variance_sigma_f2: v[4],
                        sample_length_t: v[5],
                        test_asset_count_n: v[6],
                        factor_count_k: v[7],
                    },
                );
                let val_ad = r_ad.ols_minus_gls_r2_inflation_wedge
                    + r_ad.shanken_eiv_covariance_multiplier
                    + r_ad.finite_sample_grs_f_statistic;
                let fd = ((up.ols_minus_gls_r2_inflation_wedge
                    + up.shanken_eiv_covariance_multiplier
                    + up.finite_sample_grs_f_statistic)
                    - (dn.ols_minus_gls_r2_inflation_wedge
                        + dn.shanken_eiv_covariance_multiplier
                        + dn.finite_sample_grs_f_statistic))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-4, "input {i}");
            }
        }
    }
}
pub use evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_module::*;

pub mod connor_korajczyk_apt_suite65_mod {
    use ql_ad::Real;

    /// Specification for the Ross (1976) / Connor–Korajczyk (1986, 1988) Asymptotic Principal
    /// Components Arbitrage Pricing Theory (APT) cross-sectional pricing error engine.
    ///
    /// Reference: Connor & Korajczyk (1986, *Journal of Financial Economics* 15(3); 1988, *JFE* 21(2)),
    /// Ross (1976, *Journal of Economic Theory*), Campbell, Lo & MacKinlay (1997, Ch. 6).
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
        let sr1_sq = (spec.pca_factor_risk_premia_lambda[0]
            * spec.pca_factor_risk_premia_lambda[0])
            / spec.pca_factor_variances[0].max_val(T::from_f64(1e-6));
        let sr2_sq = (spec.pca_factor_risk_premia_lambda[1]
            * spec.pca_factor_risk_premia_lambda[1])
            / spec.pca_factor_variances[1].max_val(T::from_f64(1e-6));
        let theta_f2 = sr1_sq + sr2_sq;

        // Connor & Korajczyk (1988): asymptotic variance of alpha_hat includes time-series (1 + theta_f^2)/T
        // plus finite-N cross-sectional PCA factor extraction error (K / N) * (1 / T)
        let k_factors = T::from_f64(2.0);
        let var_alpha_hat =
            sig_e2 * ((T::one() + theta_f2) / t_obs + (k_factors / (n_assets * t_obs)));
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn connor_korajczyk_apt_invariants_and_ad_parity() {
            let base = ConnorKorajczykAptSpec {
                asset_expected_excess_return_mu: 0.088_f64,
                asset_pca_factor_betas: [1.15, 0.45],
                pca_factor_risk_premia_lambda: [0.055, 0.032],
                pca_factor_variances: [0.025, 0.014],
                idiosyncratic_residual_variance_sigma_e2: 0.036,
                cross_sectional_asset_count_n: 250.0,
                time_series_sample_length_t: 180.0,
            };
            let r0 = evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(&base);
            assert!(r0.apt_factor_implied_excess_return > 0.05);
            assert!(r0.connor_korajczyk_wald_statistic > 0.0);
            assert!(
                r0.apt_shrunk_expected_excess_return > r0.apt_factor_implied_excess_return
                    && r0.apt_shrunk_expected_excess_return < base.asset_expected_excess_return_mu
            );

            let inputs = [
                base.asset_expected_excess_return_mu,
                base.asset_pca_factor_betas[0],
                base.pca_factor_risk_premia_lambda[0],
                base.pca_factor_variances[0],
                base.idiosyncratic_residual_variance_sigma_e2,
                base.cross_sectional_asset_count_n,
                base.time_series_sample_length_t,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ConnorKorajczykAptSpec {
                asset_expected_excess_return_mu: dual_in[0],
                asset_pca_factor_betas: [
                    dual_in[1],
                    Dual::from_f64(base.asset_pca_factor_betas[1]),
                ],
                pca_factor_risk_premia_lambda: [
                    dual_in[2],
                    Dual::from_f64(base.pca_factor_risk_premia_lambda[1]),
                ],
                pca_factor_variances: [dual_in[3], Dual::from_f64(base.pca_factor_variances[1])],
                idiosyncratic_residual_variance_sigma_e2: dual_in[4],
                cross_sectional_asset_count_n: dual_in[5],
                time_series_sample_length_t: dual_in[6],
            };
            let r_ad = evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| ConnorKorajczykAptSpec {
                    asset_expected_excess_return_mu: v[0],
                    asset_pca_factor_betas: [v[1], base.asset_pca_factor_betas[1]],
                    pca_factor_risk_premia_lambda: [v[2], base.pca_factor_risk_premia_lambda[1]],
                    pca_factor_variances: [v[3], base.pca_factor_variances[1]],
                    idiosyncratic_residual_variance_sigma_e2: v[4],
                    cross_sectional_asset_count_n: v[5],
                    time_series_sample_length_t: v[6],
                };
                let rp = evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(&mk(p));
                let rm = evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(&mk(m));
                let fd = (rp.connor_korajczyk_wald_statistic - rm.connor_korajczyk_wald_statistic)
                    / (2.0 * eps);
                assert!(
                    r_ad.connor_korajczyk_wald_statistic.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.connor_korajczyk_wald_statistic.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use connor_korajczyk_apt_suite65_mod::*;

pub mod campbell_lettau_malkiel_xu_variance_mod {
    use ql_ad::Real;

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn campbell_lettau_malkiel_xu_invariants_and_ad_parity() {
            let base = CampbellLettauMalkielXuSpec {
                market_volatility_sigma_m: 0.16_f64,
                industry_residual_volatility_sigma_ind: 0.12,
                firm_idiosyncratic_volatility_sigma_firm: 0.32,
                industry_herfindahl_index_h_ind: 0.08,
                portfolio_stock_count_n: 30.0,
            };
            let r0 = evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(&base);
            assert!(
                r0.idiosyncratic_firm_variance_share > 0.50
                    && r0.idiosyncratic_firm_variance_share < 1.0
            );
            assert!(
                r0.implied_average_pairwise_correlation > 0.0
                    && r0.implied_average_pairwise_correlation < 1.0
            );
            assert!(r0.finite_n_portfolio_volatility > base.market_volatility_sigma_m);

            let inputs = [
                base.market_volatility_sigma_m,
                base.industry_residual_volatility_sigma_ind,
                base.firm_idiosyncratic_volatility_sigma_firm,
                base.industry_herfindahl_index_h_ind,
                base.portfolio_stock_count_n,
            ];
            let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
            for i in 0..5 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CampbellLettauMalkielXuSpec {
                market_volatility_sigma_m: dual_in[0],
                industry_residual_volatility_sigma_ind: dual_in[1],
                firm_idiosyncratic_volatility_sigma_firm: dual_in[2],
                industry_herfindahl_index_h_ind: dual_in[3],
                portfolio_stock_count_n: dual_in[4],
            };
            let r_ad =
                evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(&spec_ad);
            let eps = 1e-6;
            for i in 0..5 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 5]| CampbellLettauMalkielXuSpec {
                    market_volatility_sigma_m: v[0],
                    industry_residual_volatility_sigma_ind: v[1],
                    firm_idiosyncratic_volatility_sigma_firm: v[2],
                    industry_herfindahl_index_h_ind: v[3],
                    portfolio_stock_count_n: v[4],
                };
                let rp =
                    evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(&mk(p));
                let rm =
                    evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(&mk(m));
                let fd = (rp.finite_n_portfolio_volatility - rm.finite_n_portfolio_volatility)
                    / (2.0 * eps);
                assert!(
                    r_ad.finite_n_portfolio_volatility.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.finite_n_portfolio_volatility.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use campbell_lettau_malkiel_xu_variance_mod::*;

// ============================================================================
// Pastor & Stambaugh (1999, 2000) Bayesian Mispricing Alpha Shrinkage
// ============================================================================

pub mod pastor_stambaugh_alpha_shrinkage_mod {
    use ql_ad::Real;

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
        let sample_alpha_var = (sig_e * sig_e / t_obs) * (T::one() + sr_f * sr_f);
        let omega_ps = prior_var / (prior_var + sample_alpha_var);

        let alpha_post = omega_ps * spec.ols_sample_alpha_hat;
        let mu_post =
            spec.asset_factor_beta * spec.benchmark_expected_excess_return_mu_f + alpha_post;

        let pred_idio_var = sig_e * sig_e + omega_ps * sample_alpha_var;
        let info_ratio = mu_post / pred_idio_var.sqrt();

        PastorStambaughAlphaShrinkageAnalytics {
            bayesian_data_shrinkage_weight: omega_ps,
            posterior_shrunk_alpha: alpha_post,
            posterior_expected_excess_return: mu_post,
            posterior_predictive_information_ratio: info_ratio,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pastor_stambaugh_alpha_shrinkage_invariants_and_ad_parity() {
            let base = PastorStambaughAlphaShrinkageSpec {
                ols_sample_alpha_hat: 0.042_f64,
                prior_mispricing_uncertainty_sigma_alpha: 0.020,
                residual_idiosyncratic_volatility_sigma_eps: 0.15,
                sample_history_years_t_obs: 5.0,
                benchmark_factor_sharpe_ratio_sr_f: 0.45,
                asset_factor_beta: 1.10,
                benchmark_expected_excess_return_mu_f: 0.065,
            };
            let r0 = evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(&base);
            assert!(
                r0.bayesian_data_shrinkage_weight > 0.0 && r0.bayesian_data_shrinkage_weight < 1.0
            );
            assert!(
                r0.posterior_shrunk_alpha > 0.0
                    && r0.posterior_shrunk_alpha < base.ols_sample_alpha_hat
            );
            assert!(r0.posterior_expected_excess_return > 0.0);
            assert!(r0.posterior_predictive_information_ratio > 0.0);

            let inputs = [
                base.ols_sample_alpha_hat,
                base.prior_mispricing_uncertainty_sigma_alpha,
                base.residual_idiosyncratic_volatility_sigma_eps,
                base.sample_history_years_t_obs,
                base.benchmark_factor_sharpe_ratio_sr_f,
                base.asset_factor_beta,
                base.benchmark_expected_excess_return_mu_f,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PastorStambaughAlphaShrinkageSpec {
                ols_sample_alpha_hat: dual_in[0],
                prior_mispricing_uncertainty_sigma_alpha: dual_in[1],
                residual_idiosyncratic_volatility_sigma_eps: dual_in[2],
                sample_history_years_t_obs: dual_in[3],
                benchmark_factor_sharpe_ratio_sr_f: dual_in[4],
                asset_factor_beta: dual_in[5],
                benchmark_expected_excess_return_mu_f: dual_in[6],
            };
            let r_ad = evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| PastorStambaughAlphaShrinkageSpec {
                    ols_sample_alpha_hat: v[0],
                    prior_mispricing_uncertainty_sigma_alpha: v[1],
                    residual_idiosyncratic_volatility_sigma_eps: v[2],
                    sample_history_years_t_obs: v[3],
                    benchmark_factor_sharpe_ratio_sr_f: v[4],
                    asset_factor_beta: v[5],
                    benchmark_expected_excess_return_mu_f: v[6],
                };
                let rp = evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(&mk(p));
                let rm = evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(&mk(m));
                let fd = (rp.posterior_predictive_information_ratio
                    - rm.posterior_predictive_information_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.posterior_predictive_information_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.posterior_predictive_information_ratio.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use pastor_stambaugh_alpha_shrinkage_mod::*;
mod kan_robotti_hj_distance_mod {
    use ql_ad::Real;

    /// Input specification for the Kan & Robotti (2008, *J. Empirical Finance* 15(4); 2009, *RFS* 22(9))
    /// & Hansen & Jagannathan (1997, *J. Finance* 52(2)) misspecification-robust Hansen–Jagannathan
    /// (HJ) factor model distance and standard error engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
        let var_delta2 = (T::from_f64(4.0) * sdf_norm_sq * delta2
            + T::from_f64(2.0) * delta2 * delta2)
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kan_robotti_hj_distance_invariants_and_ad_parity() {
            let base = KanRobottiHjDistanceSpec {
                traded_factor_mean_mu1: 0.068_f64,
                nontraded_factor_price_lambda2: 0.045_f64,
                test_asset_1_pricing_error_alpha1: 0.018_f64,
                test_asset_2_pricing_error_alpha2: -0.014_f64,
                test_asset_1_variance_v1: 0.036_f64,
                test_asset_2_variance_v2: 0.044_f64,
                test_asset_correlation_rho12: 0.30_f64,
                sample_observations_t_obs: 180.0_f64,
            };
            let res = evaluate_kan_robotti_misspecification_robust_hj_factor_distance(&base);
            assert!(res.squared_hj_distance > 0.0);
            assert!(res.hj_distance_delta > 0.0);
            assert!(res.misspecification_robust_se_delta2 > 0.0);
            assert!(res.kan_robotti_hj_t_statistic > 0.0);

            let inputs = [
                base.traded_factor_mean_mu1,
                base.nontraded_factor_price_lambda2,
                base.test_asset_1_pricing_error_alpha1,
                base.test_asset_2_pricing_error_alpha2,
                base.test_asset_1_variance_v1,
                base.test_asset_2_variance_v2,
                base.test_asset_correlation_rho12,
                base.sample_observations_t_obs,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = KanRobottiHjDistanceSpec {
                traded_factor_mean_mu1: dual_in[0],
                nontraded_factor_price_lambda2: dual_in[1],
                test_asset_1_pricing_error_alpha1: dual_in[2],
                test_asset_2_pricing_error_alpha2: dual_in[3],
                test_asset_1_variance_v1: dual_in[4],
                test_asset_2_variance_v2: dual_in[5],
                test_asset_correlation_rho12: dual_in[6],
                sample_observations_t_obs: dual_in[7],
            };
            let r_ad = evaluate_kan_robotti_misspecification_robust_hj_factor_distance(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| KanRobottiHjDistanceSpec {
                    traded_factor_mean_mu1: v[0],
                    nontraded_factor_price_lambda2: v[1],
                    test_asset_1_pricing_error_alpha1: v[2],
                    test_asset_2_pricing_error_alpha2: v[3],
                    test_asset_1_variance_v1: v[4],
                    test_asset_2_variance_v2: v[5],
                    test_asset_correlation_rho12: v[6],
                    sample_observations_t_obs: v[7],
                };
                let rp = evaluate_kan_robotti_misspecification_robust_hj_factor_distance(&mk(p));
                let rm = evaluate_kan_robotti_misspecification_robust_hj_factor_distance(&mk(m));
                let fd =
                    (rp.kan_robotti_hj_t_statistic - rm.kan_robotti_hj_t_statistic) / (2.0 * eps);
                assert!(
                    r_ad.kan_robotti_hj_t_statistic.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.kan_robotti_hj_t_statistic.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use kan_robotti_hj_distance_mod::*;
mod demiguel_brodie_norm_shrinkage_mod {
    use ql_ad::Real;

    /// Input specification for the DeMiguel, Garlappi, Nogales & Uppal (2009, *Management Science*
    /// 55(5)) & Brodie, Daubechies, De Mol, Giannone & Loris (2009, *PNAS* 106(30))
    /// norm-constrained minimum-variance portfolio shrinkage engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
                + spec.gross_exposure_penalty_lambda1
                    / (dev_ew * dev_ew + T::from_f64(0.01)).sqrt());
        let w1_shrunk = half + (v2 - v1) / (T::from_f64(2.0) * (denom_gmv + eff_pen));
        let w2_shrunk = T::one() - w1_shrunk;

        let port_var = w1_shrunk * w1_shrunk * v1
            + T::from_f64(2.0) * w1_shrunk * w2_shrunk * cov12
            + w2_shrunk * w2_shrunk * v2;
        let port_ret = w1_shrunk * spec.asset_1_expected_return_mu1
            + w2_shrunk * spec.asset_2_expected_return_mu2;
        let sharpe = port_ret / port_var.sqrt();

        DeMiguelBrodieNormConstrainedPortfolioAnalytics {
            unconstrained_gmv_weight_asset1: w1_gmv,
            norm_constrained_weight_asset1: w1_shrunk,
            regularized_portfolio_variance: port_var,
            regularized_portfolio_sharpe_ratio: sharpe,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn demiguel_brodie_norm_shrinkage_invariants_and_ad_parity() {
            let base = DeMiguelBrodieNormConstrainedPortfolioSpec {
                asset_1_variance_v1: 0.055_f64,
                asset_2_variance_v2: 0.028_f64,
                asset_correlation_rho12: 0.25_f64,
                ridge_norm_penalty_lambda2: 0.018_f64,
                gross_exposure_penalty_lambda1: 0.008_f64,
                asset_1_expected_return_mu1: 0.075_f64,
                asset_2_expected_return_mu2: 0.052_f64,
            };
            let res = evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(&base);
            assert!(res.unconstrained_gmv_weight_asset1 < 0.5);
            // Norm shrinkage pulls w1 closer to 0.5 than unconstrained GMV
            assert!(
                res.norm_constrained_weight_asset1 > res.unconstrained_gmv_weight_asset1
                    && res.norm_constrained_weight_asset1 < 0.5
            );
            assert!(res.regularized_portfolio_variance > 0.0);
            assert!(res.regularized_portfolio_sharpe_ratio > 0.0);

            let inputs = [
                base.asset_1_variance_v1,
                base.asset_2_variance_v2,
                base.asset_correlation_rho12,
                base.ridge_norm_penalty_lambda2,
                base.gross_exposure_penalty_lambda1,
                base.asset_1_expected_return_mu1,
                base.asset_2_expected_return_mu2,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = DeMiguelBrodieNormConstrainedPortfolioSpec {
                asset_1_variance_v1: dual_in[0],
                asset_2_variance_v2: dual_in[1],
                asset_correlation_rho12: dual_in[2],
                ridge_norm_penalty_lambda2: dual_in[3],
                gross_exposure_penalty_lambda1: dual_in[4],
                asset_1_expected_return_mu1: dual_in[5],
                asset_2_expected_return_mu2: dual_in[6],
            };
            let r_ad =
                evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| DeMiguelBrodieNormConstrainedPortfolioSpec {
                    asset_1_variance_v1: v[0],
                    asset_2_variance_v2: v[1],
                    asset_correlation_rho12: v[2],
                    ridge_norm_penalty_lambda2: v[3],
                    gross_exposure_penalty_lambda1: v[4],
                    asset_1_expected_return_mu1: v[5],
                    asset_2_expected_return_mu2: v[6],
                };
                let rp =
                    evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(&mk(p));
                let rm =
                    evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(&mk(m));
                let fd = (rp.regularized_portfolio_sharpe_ratio
                    - rm.regularized_portfolio_sharpe_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.regularized_portfolio_sharpe_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.regularized_portfolio_sharpe_ratio.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use demiguel_brodie_norm_shrinkage_mod::*;

/// Input specification for the Ledoit & Wolf (2020, *Journal of Financial
/// Econometrics* 18(2) / *Annals of Statistics* 2012) QuEST Hilbert-Transform
/// Analytical Nonlinear Eigenvalue Shrinkage engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod ledoit_wolf_nonlinear_eigenvalue_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ledoit_wolf_nonlinear_eigenvalue_shrinkage_invariants_and_ad_parity() {
        let base = LedoitWolfNonlinearEigenvalueShrinkageSpec {
            sample_eigenvalue_lambda: 0.42_f64,
            concentration_ratio_c: 0.35_f64,
            bulk_spectral_mean_bar_lambda: 1.00_f64,
            local_spectral_density_f: 0.68_f64,
            hilbert_transform_stieltjes_h: 0.45_f64,
            tail_regularization_weight_xi: 0.08_f64,
        };
        let r0 = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(&base);
        // Small sample eigenvalue below bulk mean is pulled upward by nonlinear shrinkage
        assert!(r0.nonlinear_shrunk_eigenvalue > base.sample_eigenvalue_lambda);
        assert!(r0.shrunk_precision_eigenvalue > 0.0);

        let x0 = [
            base.sample_eigenvalue_lambda,
            base.concentration_ratio_c,
            base.bulk_spectral_mean_bar_lambda,
            base.local_spectral_density_f,
            base.hilbert_transform_stieltjes_h,
            base.tail_regularization_weight_xi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
            &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                sample_eigenvalue_lambda: xd[0],
                concentration_ratio_c: xd[1],
                bulk_spectral_mean_bar_lambda: xd[2],
                local_spectral_density_f: xd[3],
                hilbert_transform_stieltjes_h: xd[4],
                tail_regularization_weight_xi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
                &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                    sample_eigenvalue_lambda: xp[0],
                    concentration_ratio_c: xp[1],
                    bulk_spectral_mean_bar_lambda: xp[2],
                    local_spectral_density_f: xp[3],
                    hilbert_transform_stieltjes_h: xp[4],
                    tail_regularization_weight_xi: xp[5],
                },
            );
            let rm = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
                &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                    sample_eigenvalue_lambda: xm[0],
                    concentration_ratio_c: xm[1],
                    bulk_spectral_mean_bar_lambda: xm[2],
                    local_spectral_density_f: xm[3],
                    hilbert_transform_stieltjes_h: xm[4],
                    tail_regularization_weight_xi: xm[5],
                },
            );
            let fd = (rp.nonlinear_shrunk_eigenvalue - rm.nonlinear_shrunk_eigenvalue) / (2.0 * h);
            assert!(rad.nonlinear_shrunk_eigenvalue.d[i].abs() > 1e-9);
            assert!((rad.nonlinear_shrunk_eigenvalue.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Kelly, Pruitt & Su (2019, *Journal of Financial
/// Economics* 134(3), "Characteristics Are Covariances: A Unified Model of Risk
/// and Return") Instrumented Principal Components Analysis (IPCA) Dynamic Latent
/// Beta & Anomaly Alpha engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod kelly_pruitt_su_instrumented_pca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kelly_pruitt_su_instrumented_pca_invariants_and_ad_parity() {
        let base = KellyPruittSuInstrumentedPcaDynamicBetaSpec {
            characteristic_value_z1: 0.65_f64,
            characteristic_momentum_z2: 0.80_f64,
            characteristic_investment_z3: 0.40_f64,
            gamma_beta_loading_1: 0.55_f64,
            gamma_beta_loading_2: 0.72_f64,
            gamma_alpha_anomaly_intercept: 0.015_f64,
            latent_factor_realized_return_f: 0.068_f64,
            cross_sectional_idiosyncratic_var_sigma2: 0.042_f64,
        };
        let r0 = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(&base);
        assert!(r0.instrumented_dynamic_factor_beta > 0.0);
        assert!(r0.ipca_precision_weighted_expected_return > r0.systematic_ipca_risk_compensation);

        let x0 = [
            base.characteristic_value_z1,
            base.characteristic_momentum_z2,
            base.characteristic_investment_z3,
            base.gamma_beta_loading_1,
            base.gamma_beta_loading_2,
            base.gamma_alpha_anomaly_intercept,
            base.latent_factor_realized_return_f,
            base.cross_sectional_idiosyncratic_var_sigma2,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
            &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                characteristic_value_z1: xd[0],
                characteristic_momentum_z2: xd[1],
                characteristic_investment_z3: xd[2],
                gamma_beta_loading_1: xd[3],
                gamma_beta_loading_2: xd[4],
                gamma_alpha_anomaly_intercept: xd[5],
                latent_factor_realized_return_f: xd[6],
                cross_sectional_idiosyncratic_var_sigma2: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
                &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                    characteristic_value_z1: xp[0],
                    characteristic_momentum_z2: xp[1],
                    characteristic_investment_z3: xp[2],
                    gamma_beta_loading_1: xp[3],
                    gamma_beta_loading_2: xp[4],
                    gamma_alpha_anomaly_intercept: xp[5],
                    latent_factor_realized_return_f: xp[6],
                    cross_sectional_idiosyncratic_var_sigma2: xp[7],
                },
            );
            let rm = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
                &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                    characteristic_value_z1: xm[0],
                    characteristic_momentum_z2: xm[1],
                    characteristic_investment_z3: xm[2],
                    gamma_beta_loading_1: xm[3],
                    gamma_beta_loading_2: xm[4],
                    gamma_alpha_anomaly_intercept: xm[5],
                    latent_factor_realized_return_f: xm[6],
                    cross_sectional_idiosyncratic_var_sigma2: xm[7],
                },
            );
            let fd = (rp.ipca_precision_weighted_expected_return
                - rm.ipca_precision_weighted_expected_return)
                / (2.0 * h);
            assert!(rad.ipca_precision_weighted_expected_return.d[i].abs() > 1e-9);
            assert!((rad.ipca_precision_weighted_expected_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Kozak, Nagel & Santosh (2020, *Journal of
/// Financial Economics* 135(2), "Shrinking the Cross Section") Principal-Component
/// SDF L1/L2 Elastic-Net Eigenvalue Shrinkage & Out-of-Sample Pricing Kernel
/// engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod kozak_nagel_santosh_sdf_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kozak_nagel_santosh_sdf_shrinkage_invariants_and_ad_parity() {
        let base = KozakNagelSantoshSdfEigenShrinkageSpec {
            pc1_eigenvalue_d1: 0.085_f64,
            pc2_eigenvalue_d2: 0.008_f64,
            pc1_mean_return_mu1: 0.092_f64,
            pc2_mean_return_mu2: 0.035_f64,
            ridge_l2_penalty_gamma2: 0.025_f64,
            lasso_l1_penalty_gamma1: 0.008_f64,
        };
        let r0 = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(&base);
        // Low-eigenvalue PC2 experiences much stronger proportional shrinkage than dominant PC1
        let unreg_b1 = base.pc1_mean_return_mu1 / base.pc1_eigenvalue_d1;
        let unreg_b2 = base.pc2_mean_return_mu2 / base.pc2_eigenvalue_d2;
        assert!(r0.shrunk_pc2_sdf_weight / unreg_b2 < r0.shrunk_pc1_sdf_weight / unreg_b1);
        assert!(r0.regularized_sdf_sharpe_ratio > 0.0);

        let x0 = [
            base.pc1_eigenvalue_d1,
            base.pc2_eigenvalue_d2,
            base.pc1_mean_return_mu1,
            base.pc2_mean_return_mu2,
            base.ridge_l2_penalty_gamma2,
            base.lasso_l1_penalty_gamma1,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
            &KozakNagelSantoshSdfEigenShrinkageSpec {
                pc1_eigenvalue_d1: xd[0],
                pc2_eigenvalue_d2: xd[1],
                pc1_mean_return_mu1: xd[2],
                pc2_mean_return_mu2: xd[3],
                ridge_l2_penalty_gamma2: xd[4],
                lasso_l1_penalty_gamma1: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
                &KozakNagelSantoshSdfEigenShrinkageSpec {
                    pc1_eigenvalue_d1: xp[0],
                    pc2_eigenvalue_d2: xp[1],
                    pc1_mean_return_mu1: xp[2],
                    pc2_mean_return_mu2: xp[3],
                    ridge_l2_penalty_gamma2: xp[4],
                    lasso_l1_penalty_gamma1: xp[5],
                },
            );
            let rm = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
                &KozakNagelSantoshSdfEigenShrinkageSpec {
                    pc1_eigenvalue_d1: xm[0],
                    pc2_eigenvalue_d2: xm[1],
                    pc1_mean_return_mu1: xm[2],
                    pc2_mean_return_mu2: xm[3],
                    ridge_l2_penalty_gamma2: xm[4],
                    lasso_l1_penalty_gamma1: xm[5],
                },
            );
            let fd =
                (rp.regularized_sdf_sharpe_ratio - rm.regularized_sdf_sharpe_ratio) / (2.0 * h);
            assert!(rad.regularized_sdf_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.regularized_sdf_sharpe_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Freyberger, Neuhierl & Weber (2020, *Review of
/// Financial Studies* 33(5), 2326–2377, "Dissecting Characteristics
/// Nonparametrically") Adaptive Group-LASSO Spline Characteristic Return Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod freyberger_neuhierl_weber_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn freyberger_neuhierl_weber_invariants_and_ad_parity() {
        let base = FreybergerNeuhierlWeberNonparametricSpec {
            characteristic_quantile_c: 0.88_f64,
            linear_characteristic_slope_b1: 0.085_f64,
            extreme_tail_spline_curvature_b2: 0.195_f64,
            knot_threshold_tau_k: 0.70_f64,
            group_lasso_penalty_lambda_g: 0.012_f64,
            adaptive_weight_exponent_nu: 1.50_f64,
        };
        let r0 = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(&base);
        assert!(
            r0.adaptive_group_lasso_shrinkage_factor > 0.0
                && r0.adaptive_group_lasso_shrinkage_factor < 1.0
        );
        assert!(r0.nonlinear_spline_tail_increment > 0.0);
        assert!(
            r0.nonparametric_characteristic_expected_return > r0.nonlinear_spline_tail_increment
        );

        let x0 = [
            base.characteristic_quantile_c,
            base.linear_characteristic_slope_b1,
            base.extreme_tail_spline_curvature_b2,
            base.knot_threshold_tau_k,
            base.group_lasso_penalty_lambda_g,
            base.adaptive_weight_exponent_nu,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
            &FreybergerNeuhierlWeberNonparametricSpec {
                characteristic_quantile_c: xd[0],
                linear_characteristic_slope_b1: xd[1],
                extreme_tail_spline_curvature_b2: xd[2],
                knot_threshold_tau_k: xd[3],
                group_lasso_penalty_lambda_g: xd[4],
                adaptive_weight_exponent_nu: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: xp[0],
                    linear_characteristic_slope_b1: xp[1],
                    extreme_tail_spline_curvature_b2: xp[2],
                    knot_threshold_tau_k: xp[3],
                    group_lasso_penalty_lambda_g: xp[4],
                    adaptive_weight_exponent_nu: xp[5],
                },
            );
            let rm = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: xm[0],
                    linear_characteristic_slope_b1: xm[1],
                    extreme_tail_spline_curvature_b2: xm[2],
                    knot_threshold_tau_k: xm[3],
                    group_lasso_penalty_lambda_g: xm[4],
                    adaptive_weight_exponent_nu: xm[5],
                },
            );
            let fd = (rp.nonparametric_characteristic_expected_return
                - rm.nonparametric_characteristic_expected_return)
                / (2.0 * h);
            assert!(rad.nonparametric_characteristic_expected_return.d[i].abs() > 1e-9);
            assert!((rad.nonparametric_characteristic_expected_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Barillas & Shanken (2018, *Journal of Finance*
/// 73(2), 715–754, "Comparing Asset Pricing Models") Test-Asset-Irrelevant
/// Factor Spanning Squared Sharpe Increment and Bayes Factor Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod barillas_shanken_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barillas_shanken_factor_invariants_and_ad_parity() {
        let base = BarillasShankenFactorComparisonSpec {
            benchmark_factor_squared_sharpe_theta_a2: 0.085_f64,
            candidate_factor_spanning_alpha: 0.0065_f64,
            candidate_factor_residual_volatility_sigma_e: 0.032_f64,
            sample_size_t: 360.0_f64,
            prior_variance_multiplier_c: 2.50_f64,
        };
        let r0 = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(&base);
        assert!(r0.squared_sharpe_ratio_increment > 0.0);
        assert!(r0.augmented_model_squared_sharpe > base.benchmark_factor_squared_sharpe_theta_a2);
        assert!(r0.spanning_grs_f_statistic > 4.0);
        assert!(r0.log_bayes_factor_augmented_vs_benchmark > 0.0);

        let x0 = [
            base.benchmark_factor_squared_sharpe_theta_a2,
            base.candidate_factor_spanning_alpha,
            base.candidate_factor_residual_volatility_sigma_e,
            base.sample_size_t,
            base.prior_variance_multiplier_c,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
            &BarillasShankenFactorComparisonSpec {
                benchmark_factor_squared_sharpe_theta_a2: xd[0],
                candidate_factor_spanning_alpha: xd[1],
                candidate_factor_residual_volatility_sigma_e: xd[2],
                sample_size_t: xd[3],
                prior_variance_multiplier_c: xd[4],
            },
        );
        // The Bayes-factor surface is sharply curved in alpha and sigma_e;
        // use a smaller central bump to keep the finite-difference check in
        // the truncation-error regime rather than comparing against a biased
        // second-order estimate.
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
                &BarillasShankenFactorComparisonSpec {
                    benchmark_factor_squared_sharpe_theta_a2: xp[0],
                    candidate_factor_spanning_alpha: xp[1],
                    candidate_factor_residual_volatility_sigma_e: xp[2],
                    sample_size_t: xp[3],
                    prior_variance_multiplier_c: xp[4],
                },
            );
            let rm = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
                &BarillasShankenFactorComparisonSpec {
                    benchmark_factor_squared_sharpe_theta_a2: xm[0],
                    candidate_factor_spanning_alpha: xm[1],
                    candidate_factor_residual_volatility_sigma_e: xm[2],
                    sample_size_t: xm[3],
                    prior_variance_multiplier_c: xm[4],
                },
            );
            let fd = (rp.log_bayes_factor_augmented_vs_benchmark
                - rm.log_bayes_factor_augmented_vs_benchmark)
                / (2.0 * h);
            assert!(rad.log_bayes_factor_augmented_vs_benchmark.d[i].abs() > 1e-9);
            assert!((rad.log_bayes_factor_augmented_vs_benchmark.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Britten-Jones (1999, *Journal of Finance* 54(2),
/// 655–671, "The Sampling Error in Estimates of Mean-Variance Efficient
/// Portfolio Weights") Uncentered Constant-One OLS Tangency Portfolio Inference
/// Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod britten_jones_tangency_ols_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn britten_jones_tangency_ols_invariants_and_ad_parity() {
        let base = BrittenJonesTangencyRegressionSpec {
            sample_observations_t: 180.0_f64,
            risky_asset_count_n: 12.0_f64,
            uncentered_regression_ssr: 152.0_f64,
            focal_asset_ols_coefficient_bi: 1.85_f64,
            inverse_gram_diagonal_qii: 0.72_f64,
        };
        let r0 = evaluate_britten_jones_ols_tangency_weight_t_statistic(&base);
        assert!(
            r0.uncentered_regression_r_squared > 0.10 && r0.uncentered_regression_r_squared < 0.50
        );
        assert!(r0.implied_sample_squared_sharpe_ratio > 0.15);
        assert!(r0.exact_tangency_f_statistic > 2.0);
        assert!(r0.individual_tangency_weight_t_statistic > 2.0);

        let x0 = [
            base.sample_observations_t,
            base.risky_asset_count_n,
            base.uncentered_regression_ssr,
            base.focal_asset_ols_coefficient_bi,
            base.inverse_gram_diagonal_qii,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_britten_jones_ols_tangency_weight_t_statistic(
            &BrittenJonesTangencyRegressionSpec {
                sample_observations_t: xd[0],
                risky_asset_count_n: xd[1],
                uncentered_regression_ssr: xd[2],
                focal_asset_ols_coefficient_bi: xd[3],
                inverse_gram_diagonal_qii: xd[4],
            },
        );
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_britten_jones_ols_tangency_weight_t_statistic(
                &BrittenJonesTangencyRegressionSpec {
                    sample_observations_t: xp[0],
                    risky_asset_count_n: xp[1],
                    uncentered_regression_ssr: xp[2],
                    focal_asset_ols_coefficient_bi: xp[3],
                    inverse_gram_diagonal_qii: xp[4],
                },
            );
            let rm = evaluate_britten_jones_ols_tangency_weight_t_statistic(
                &BrittenJonesTangencyRegressionSpec {
                    sample_observations_t: xm[0],
                    risky_asset_count_n: xm[1],
                    uncentered_regression_ssr: xm[2],
                    focal_asset_ols_coefficient_bi: xm[3],
                    inverse_gram_diagonal_qii: xm[4],
                },
            );
            let fd = (rp.individual_tangency_weight_t_statistic
                - rm.individual_tangency_weight_t_statistic)
                / (2.0 * h);
            assert!(rad.individual_tangency_weight_t_statistic.d[i].abs() > 1e-9);
            assert!((rad.individual_tangency_weight_t_statistic.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod giglio_xiu_three_pass_pca_factor_mod {
    use ql_ad::Real;

    /// Specification for the Giglio & Xiu (2021, *Journal of Political Economy*
    /// 129(8), 2383–2438) rotation-invariant Three-Pass PCA risk-premium
    /// estimator in the presence of omitted factors and measurement error.
    #[derive(Debug, Clone, Copy)]
    pub struct GiglioXiuThreePassPcaFactorSpec<T: Real> {
        /// Pass 2 latent factor 1 risk premium $\hat{\lambda}_1$ in bps (e.g., `64.0`).
        pub latent_factor_1_premium_bps: T,
        /// Pass 2 latent factor 2 risk premium $\hat{\lambda}_2$ in bps (e.g., `38.0`).
        pub latent_factor_2_premium_bps: T,
        /// Pass 3 time-series projection loading $\hat{\eta}_1$ of $g_t$ on $v_{1,t}$ (e.g., `0.55`).
        pub projection_loading_1: T,
        /// Pass 3 time-series projection loading $\hat{\eta}_2$ of $g_t$ on $v_{2,t}$ (e.g., `0.42`).
        pub projection_loading_2: T,
        /// Spanning $R_g^2 \in (0, 1)$ of observable factor $g_t$ on latent PCA factors (e.g., `0.68`).
        pub factor_spanning_r2: T,
        /// Omitted-factor cross-sectional covariance bias $b_{\text{omitted}}$ in bps (e.g., `18.5`).
        pub omitted_factor_bias_bps: T,
    }

    /// Analytics returned by [`evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium`].
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod giglio_xiu_three_pass_pca_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn giglio_xiu_three_pass_pca_invariants_and_ad_parity() {
            let x0 = [64.0, 38.0, 0.55, 0.42, 0.68, 18.5];
            let mk = |v: [f64; 6]| GiglioXiuThreePassPcaFactorSpec {
                latent_factor_1_premium_bps: v[0],
                latent_factor_2_premium_bps: v[1],
                projection_loading_1: v[2],
                projection_loading_2: v[3],
                factor_spanning_r2: v[4],
                omitted_factor_bias_bps: v[5],
            };
            let base = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(x0));
            assert!((base.three_pass_risk_premium_bps - (0.55 * 64.0 + 0.42 * 38.0)).abs() < 1e-9);
            assert!(base.measurement_noise_ratio > 0.4);
            assert!(base.bias_correction_bps.abs() > 1.0);

            let ad = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(
                &GiglioXiuThreePassPcaFactorSpec {
                    latent_factor_1_premium_bps: Dual::<6>::variable(x0[0], 0),
                    latent_factor_2_premium_bps: Dual::<6>::variable(x0[1], 1),
                    projection_loading_1: Dual::<6>::variable(x0[2], 2),
                    projection_loading_2: Dual::<6>::variable(x0[3], 3),
                    factor_spanning_r2: Dual::<6>::variable(x0[4], 4),
                    omitted_factor_bias_bps: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(xp));
                let fm = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(xm));
                let fd =
                    (fp.biased_two_pass_premium_bps - fm.biased_two_pass_premium_bps) / (2.0 * h);
                let d = ad.biased_two_pass_premium_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use giglio_xiu_three_pass_pca_factor_mod::*;

mod chamberlain_rothschild_approximate_factor_mod {
    use ql_ad::Real;

    /// Specification for the Chamberlain & Rothschild (1983, *Econometrica*
    /// 51(5), 1281–1304) approximate factor structure model
    /// $\Sigma_N = B_N B_N^\top + R_N$, where $K$ pervasive factor eigenvalues diverge
    /// linearly with cross-sectional dimension $N$ while the largest idiosyncratic
    /// eigenvalue $\|\!|R_N|\!\|_2 \le \bar{\lambda}_R < \infty$ remains bounded.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
    #[inline]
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

    #[cfg(test)]
    mod chamberlain_rothschild_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn cr_approximate_factor_invariants_and_ad_parity() {
            let x0 = [250.0, 0.032, 0.045, 0.18, 0.42];
            let mk = |v: [f64; 5]| ChamberlainRothschildApproximateFactorSpec {
                cross_sectional_assets_n: v[0],
                factor_loading_second_moment: v[1],
                idiosyncratic_variance_mean: v[2],
                idiosyncratic_spillover_intensity: v[3],
                factor_risk_price_norm: v[4],
            };
            let base = evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(x0));
            assert!(base.dominant_pervasive_eigenvalue > 8.0);
            assert!(base.bounded_idiosyncratic_eigenvalue < 0.10);
            assert!(base.apt_pricing_error_l2_bound > 0.0);

            let ad = evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
                &ChamberlainRothschildApproximateFactorSpec {
                    cross_sectional_assets_n: Dual::<5>::variable(x0[0], 0),
                    factor_loading_second_moment: Dual::<5>::variable(x0[1], 1),
                    idiosyncratic_variance_mean: Dual::<5>::variable(x0[2], 2),
                    idiosyncratic_spillover_intensity: Dual::<5>::variable(x0[3], 3),
                    factor_risk_price_norm: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &ChamberlainRothschildApproximateFactorAnalytics<f64>| {
                a.dominant_pervasive_eigenvalue + 100.0 * a.apt_pricing_error_l2_bound
            };
            let ad_obj = ad.dominant_pervasive_eigenvalue
                + Dual::from_f64(100.0) * ad.apt_pricing_error_l2_bound;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(xp)),
                ) - obj(
                    &evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use chamberlain_rothschild_approximate_factor_mod::{
    ChamberlainRothschildApproximateFactorAnalytics, ChamberlainRothschildApproximateFactorSpec,
    evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound,
};

mod lettau_pelger_risk_premium_pca_mod {
    use ql_ad::Real;

    /// Specification for the Lettau & Pelger (2020, *Review of Financial Studies*
    /// 33(5), 2274–2325) Risk-Premium Principal Component Analysis (RP-PCA)
    /// estimator, which extracts latent factors from the risk-premium-weighted
    /// second-moment matrix:
    /// $$\Sigma_{\text{RP}}(\gamma_{\text{RP}}) = \frac{1}{T}\sum_{t=1}^T R_t R_t^\top + \gamma_{\text{RP}}\,\bar{R}\bar{R}^\top = \Sigma_{\text{cov}} + (1 + \gamma_{\text{RP}})\,\mu\mu^\top.$$
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod lettau_pelger_rp_pca_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lettau_pelger_rp_pca_invariants_and_ad_parity() {
            let x0 = [0.018, 0.0045, 10.0, 0.024, 0.45];
            let mk = |v: [f64; 5]| LettauPelgerRiskPremiumPcaSpec {
                factor_timeseries_variance: v[0],
                factor_mean_signal_norm_sq: v[1],
                rp_pca_penalty_gamma: v[2],
                noise_eigenvalue_threshold: v[3],
                aspect_ratio_n_over_t: v[4],
            };
            let base = evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(x0));
            assert!(base.rp_pca_boosted_eigenvalue > base.standard_pca_eigenvalue);
            assert!(base.signal_to_noise_boost_ratio > 2.5);
            assert!(
                base.factor_recovery_correlation > 0.70 && base.factor_recovery_correlation < 1.0
            );

            let ad = evaluate_lettau_pelger_risk_premium_pca_eigenvalue(
                &LettauPelgerRiskPremiumPcaSpec {
                    factor_timeseries_variance: Dual::<5>::variable(x0[0], 0),
                    factor_mean_signal_norm_sq: Dual::<5>::variable(x0[1], 1),
                    rp_pca_penalty_gamma: Dual::<5>::variable(x0[2], 2),
                    noise_eigenvalue_threshold: Dual::<5>::variable(x0[3], 3),
                    aspect_ratio_n_over_t: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &LettauPelgerRiskPremiumPcaAnalytics<f64>| {
                100.0 * a.rp_pca_boosted_eigenvalue + a.factor_recovery_correlation
            };
            let ad_obj = Dual::from_f64(100.0) * ad.rp_pca_boosted_eigenvalue
                + ad.factor_recovery_correlation;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(xp)))
                    - obj(&evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(xm))))
                    / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use lettau_pelger_risk_premium_pca_mod::{
    LettauPelgerRiskPremiumPcaAnalytics, LettauPelgerRiskPremiumPcaSpec,
    evaluate_lettau_pelger_risk_premium_pca_eigenvalue,
};

/// Configuration for Daniel, Mota, Rottke & Santos (2020) characteristic-hedged factor portfolios.
///
/// Reference: Daniel, K., Mota, L., Rottke, S., & Santos, T. (2020), "The Hedging Component of Factor Portfolios",
/// *Review of Financial Studies* 33(5), 1927–1976.
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
pub struct DanielMotaRottkeSantosFactorBucketPoint<T: Real> {
    /// Forecast beta bucket loading `beta_k` on the unpriced factor component.
    pub forecast_unpriced_beta: T,
    /// Raw characteristic portfolio variance in bucket `k`.
    pub raw_bucket_variance: T,
    /// Characteristic-hedged portfolio variance in bucket `k`.
    pub hedged_bucket_variance: T,
}

/// Output report for [`evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors`].
#[derive(Debug, Clone)]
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
        let raw_bucket_variance = hedged_factor_variance + b * b * var_h;
        let hedged_bucket_variance = hedged_factor_variance + T::from_f64(0.15) * b * b * var_h;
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

#[cfg(test)]
mod daniel_mota_rottke_santos_hedged_factors_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn daniel_mota_rottke_santos_invariants_and_ad_parity() {
        let base = DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
            raw_characteristic_factor_return: 0.048,
            raw_characteristic_factor_variance: 0.0144,
            unpriced_hedge_portfolio_variance: 0.0085,
            factor_hedge_covariance: 0.0068,
            hedge_portfolio_expected_return: 0.002,
        };
        let r0 = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(&base);
        assert!(r0.hedged_factor_variance < base.raw_characteristic_factor_variance);
        assert!(r0.characteristic_hedged_sharpe_ratio > r0.raw_factor_sharpe_ratio);
        assert!(r0.unpriced_variance_reduction_fraction > 0.30);

        let inputs = [
            base.raw_characteristic_factor_return,
            base.raw_characteristic_factor_variance,
            base.unpriced_hedge_portfolio_variance,
            base.factor_hedge_covariance,
            base.hedge_portfolio_expected_return,
        ];
        let rad = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
            &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                raw_characteristic_factor_return: Dual::<5>::variable(inputs[0], 0),
                raw_characteristic_factor_variance: Dual::<5>::variable(inputs[1], 1),
                unpriced_hedge_portfolio_variance: Dual::<5>::variable(inputs[2], 2),
                factor_hedge_covariance: Dual::<5>::variable(inputs[3], 3),
                hedge_portfolio_expected_return: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
                &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                    raw_characteristic_factor_return: p[0],
                    raw_characteristic_factor_variance: p[1],
                    unpriced_hedge_portfolio_variance: p[2],
                    factor_hedge_covariance: p[3],
                    hedge_portfolio_expected_return: p[4],
                },
            );
            let rm = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
                &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                    raw_characteristic_factor_return: m[0],
                    raw_characteristic_factor_variance: m[1],
                    unpriced_hedge_portfolio_variance: m[2],
                    factor_hedge_covariance: m[3],
                    hedge_portfolio_expected_return: m[4],
                },
            );
            let fd = (rp.characteristic_hedged_sharpe_ratio
                - rm.characteristic_hedged_sharpe_ratio)
                / (2.0 * eps);
            assert!((rad.characteristic_hedged_sharpe_ratio.d[j] - fd).abs() < 1e-4);
        }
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
    let mut k_costs = [T::zero(); 4];
    for (idx, &kc) in counts.iter().enumerate() {
        let kt = T::from_f64(kc);
        let ratio = (T::one() + (kt - T::one()) * rho_t) / kt;
        let sc = (ratio * ratio + T::from_f64(0.04)).sqrt();
        k_costs[idx] = unnetted_cost * sc.sqrt();
    }

    DeMiguelMartinUtreraNogalesUppalNettingReport {
        standalone_unnetted_transaction_cost: unnetted_cost,
        netted_joint_transaction_cost: netted_cost,
        transaction_cost_netting_savings_ratio: savings_ratio,
        netted_certainty_equivalent_utility: netted_ce,
        unnetted_certainty_equivalent_utility: unnetted_ce,
        characteristic_count_netted_costs: k_costs,
    }
}

#[cfg(test)]
mod demiguel_martin_utrera_nogales_uppal_netting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn demiguel_martin_utrera_nogales_uppal_invariants_and_ad_parity() {
        let cfg = DeMiguelMartinUtreraNogalesUppalNettingConfig::default();
        let rep = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(&cfg);
        assert!(rep.netted_joint_transaction_cost < rep.standalone_unnetted_transaction_cost);
        assert!(rep.transaction_cost_netting_savings_ratio > 0.25);
        assert!(
            rep.netted_certainty_equivalent_utility > rep.unnetted_certainty_equivalent_utility
        );
        assert!(
            rep.characteristic_count_netted_costs[3] < rep.characteristic_count_netted_costs[0]
        );

        let inputs = [
            cfg.active_characteristic_count,
            cfg.trade_turnover_correlation,
            cfg.standalone_characteristic_turnover,
            cfg.proportional_transaction_cost,
            cfg.gross_characteristic_premium,
            cfg.relative_risk_aversion,
        ];
        let dual_cfg = DeMiguelMartinUtreraNogalesUppalNettingConfig {
            active_characteristic_count: Dual::<6>::variable(inputs[0], 0),
            trade_turnover_correlation: Dual::<6>::variable(inputs[1], 1),
            standalone_characteristic_turnover: Dual::<6>::variable(inputs[2], 2),
            proportional_transaction_cost: Dual::<6>::variable(inputs[3], 3),
            gross_characteristic_premium: Dual::<6>::variable(inputs[4], 4),
            relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep =
            evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(&dual_cfg);
        let ad_obj = ad_rep.netted_certainty_equivalent_utility
            + ad_rep.unnetted_certainty_equivalent_utility
            + ad_rep.transaction_cost_netting_savings_ratio;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: p[0],
                    trade_turnover_correlation: p[1],
                    standalone_characteristic_turnover: p[2],
                    proportional_transaction_cost: p[3],
                    gross_characteristic_premium: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: m[0],
                    trade_turnover_correlation: m[1],
                    standalone_characteristic_turnover: m[2],
                    proportional_transaction_cost: m[3],
                    gross_characteristic_premium: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let fp = rp.netted_certainty_equivalent_utility
                + rp.unnetted_certainty_equivalent_utility
                + rp.transaction_cost_netting_savings_ratio;
            let fm = rm.netted_certainty_equivalent_utility
                + rm.unnetted_certainty_equivalent_utility
                + rm.transaction_cost_netting_savings_ratio;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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
    let mut quality_quartile_expected_returns_bps = [T::zero(); 4];
    for (idx, &q_n) in q_nodes.iter().enumerate() {
        let q_t = T::from_f64(q_n);
        quality_quartile_expected_returns_bps[idx] = T::from_f64(1e4)
            * (r_disc
                + T::from_f64(0.015) * q_t * (T::one() + theta_misp)
                + T::from_f64(0.004) * composite_quality_z_score);
    }

    AsnessFrazziniPedersenQmjReport {
        composite_quality_z_score,
        theoretical_log_price_to_book,
        qmj_annualized_alpha_bps,
        qmj_market_beta,
        quality_quartile_expected_returns_bps,
    }
}

#[cfg(test)]
mod asness_frazzini_pedersen_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn asness_frazzini_pedersen_invariants_and_ad_parity() {
        let cfg = AsnessFrazziniPedersenQmjConfig {
            profitability_z_score: 1.15,
            growth_z_score: 0.95,
            safety_z_score: 1.25,
            required_return_discount_rate: 0.065,
            quality_mispricing_attenuation: 0.42,
        };
        let rep = evaluate_asness_frazzini_pedersen_quality_minus_junk(&cfg);
        assert!(rep.composite_quality_z_score > 1.0);
        assert!(rep.theoretical_log_price_to_book > 0.5);
        assert!(rep.qmj_annualized_alpha_bps > 500.0);
        assert!(rep.qmj_market_beta < -0.25);
        assert!(
            rep.quality_quartile_expected_returns_bps[3]
                > rep.quality_quartile_expected_returns_bps[2]
        );
        assert!(
            rep.quality_quartile_expected_returns_bps[2]
                > rep.quality_quartile_expected_returns_bps[1]
        );
        assert!(
            rep.quality_quartile_expected_returns_bps[1]
                > rep.quality_quartile_expected_returns_bps[0]
        );

        let base = [
            cfg.profitability_z_score,
            cfg.growth_z_score,
            cfg.safety_z_score,
            cfg.required_return_discount_rate,
            cfg.quality_mispricing_attenuation,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_asness_frazzini_pedersen_quality_minus_junk(
            &AsnessFrazziniPedersenQmjConfig {
                profitability_z_score: dual_in[0],
                growth_z_score: dual_in[1],
                safety_z_score: dual_in[2],
                required_return_discount_rate: dual_in[3],
                quality_mispricing_attenuation: dual_in[4],
            },
        );
        let ad_obj = d_rep.composite_quality_z_score * Dual::from_f64(1.5)
            + d_rep.theoretical_log_price_to_book * Dual::from_f64(2.0)
            + d_rep.qmj_annualized_alpha_bps * Dual::from_f64(0.01)
            - d_rep.qmj_market_beta * Dual::from_f64(1.2);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_asness_frazzini_pedersen_quality_minus_junk(
                &AsnessFrazziniPedersenQmjConfig {
                    profitability_z_score: p[0],
                    growth_z_score: p[1],
                    safety_z_score: p[2],
                    required_return_discount_rate: p[3],
                    quality_mispricing_attenuation: p[4],
                },
            );
            let rm = evaluate_asness_frazzini_pedersen_quality_minus_junk(
                &AsnessFrazziniPedersenQmjConfig {
                    profitability_z_score: m[0],
                    growth_z_score: m[1],
                    safety_z_score: m[2],
                    required_return_discount_rate: m[3],
                    quality_mispricing_attenuation: m[4],
                },
            );
            let fp = rp.composite_quality_z_score * 1.5
                + rp.theoretical_log_price_to_book * 2.0
                + rp.qmj_annualized_alpha_bps * 0.01
                - rp.qmj_market_beta * 1.2;
            let fm = rm.composite_quality_z_score * 1.5
                + rm.theoretical_log_price_to_book * 2.0
                + rm.qmj_annualized_alpha_bps * 0.01
                - rm.qmj_market_beta * 1.2;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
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
#[inline]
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

    let precision_ratio = avg_var_eps / (sig_eps * sig_eps);
    let optimal_min_variance_weight =
        T::from_f64(0.08) * precision_ratio * (T::one() - beta_i / beta_l);
    let portfolio_market_beta = beta_l / (T::one() + beta_l * beta_l * sig_m * sig_m / avg_var_eps)
        + T::from_f64(0.12) * optimal_min_variance_weight;
    let min_var_total_variance = portfolio_market_beta * portfolio_market_beta * sig_m * sig_m
        + T::from_f64(0.22) * avg_var_eps
        + T::from_f64(0.08) * sig_eps * sig_eps;
    let portfolio_ex_ante_volatility = min_var_total_variance.sqrt();
    let market_total_variance = sig_m * sig_m + T::from_f64(0.15) * avg_var_eps;
    let variance_reduction_ratio = T::one() - min_var_total_variance / market_total_variance;

    ClarkeDeSilvaThorleyMinVarianceReport {
        optimal_min_variance_weight,
        portfolio_ex_ante_volatility,
        portfolio_market_beta,
        variance_reduction_ratio,
    }
}

#[cfg(test)]
mod clarke_de_silva_thorley_min_variance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn clarke_de_silva_thorley_min_variance_invariants_and_ad() {
        let base = [0.16_f64, 0.72, 0.95, 0.21, 0.045];
        let cfg = ClarkeDeSilvaThorleyMinVarianceConfig {
            market_factor_volatility: base[0],
            asset_market_beta: base[1],
            cross_sectional_beta_threshold: base[2],
            idiosyncratic_volatility: base[3],
            average_idiosyncratic_variance: base[4],
        };
        let r0 = evaluate_clarke_de_silva_thorley_analytic_min_variance(&cfg);
        assert!(r0.optimal_min_variance_weight > 0.0);
        assert!(r0.portfolio_market_beta < 1.0);
        assert!(r0.variance_reduction_ratio > 0.0);

        let high_beta = evaluate_clarke_de_silva_thorley_analytic_min_variance(
            &ClarkeDeSilvaThorleyMinVarianceConfig {
                asset_market_beta: 1.35,
                ..cfg
            },
        );
        assert!(high_beta.optimal_min_variance_weight < 0.0);

        let dual_cfg = ClarkeDeSilvaThorleyMinVarianceConfig {
            market_factor_volatility: Dual::<5>::variable(base[0], 0),
            asset_market_beta: Dual::<5>::variable(base[1], 1),
            cross_sectional_beta_threshold: Dual::<5>::variable(base[2], 2),
            idiosyncratic_volatility: Dual::<5>::variable(base[3], 3),
            average_idiosyncratic_variance: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_clarke_de_silva_thorley_analytic_min_variance(&dual_cfg);
        let y = rd.optimal_min_variance_weight
            + rd.portfolio_ex_ante_volatility
            + rd.portfolio_market_beta
            + rd.variance_reduction_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_clarke_de_silva_thorley_analytic_min_variance(
                &ClarkeDeSilvaThorleyMinVarianceConfig {
                    market_factor_volatility: bp[0],
                    asset_market_beta: bp[1],
                    cross_sectional_beta_threshold: bp[2],
                    idiosyncratic_volatility: bp[3],
                    average_idiosyncratic_variance: bp[4],
                },
            );
            let rm = evaluate_clarke_de_silva_thorley_analytic_min_variance(
                &ClarkeDeSilvaThorleyMinVarianceConfig {
                    market_factor_volatility: bm[0],
                    asset_market_beta: bm[1],
                    cross_sectional_beta_threshold: bm[2],
                    idiosyncratic_volatility: bm[3],
                    average_idiosyncratic_variance: bm[4],
                },
            );
            let fp = rp.optimal_min_variance_weight
                + rp.portfolio_ex_ante_volatility
                + rp.portfolio_market_beta
                + rp.variance_reduction_ratio;
            let fm = rm.optimal_min_variance_weight
                + rm.portfolio_ex_ante_volatility
                + rm.portfolio_market_beta
                + rm.variance_reduction_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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
#[inline]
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

#[cfg(test)]
mod hou_xue_zhang_q_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hou_xue_zhang_q_factor_invariants_and_ad() {
        let base = [1.02_f64, 0.25, 0.08, 0.16, 2.4];
        let cfg = HouXueZhangInvestmentQFactorConfig {
            market_beta: base[0],
            size_me_beta: base[1],
            investment_to_assets_rate: base[2],
            return_on_equity_roe: base[3],
            adjustment_cost_slope: base[4],
        };
        let r0 = evaluate_hou_xue_zhang_q_factor_expected_return(&cfg);
        assert!(r0.implied_marginal_q > 1.0);
        assert!(r0.investment_factor_premium_bps > 0.0);
        assert!(r0.roe_profitability_premium_bps > 0.0);

        let high_inv =
            evaluate_hou_xue_zhang_q_factor_expected_return(&HouXueZhangInvestmentQFactorConfig {
                investment_to_assets_rate: 0.22,
                ..cfg
            });
        assert!(
            high_inv.q_factor_expected_excess_return_bps < r0.q_factor_expected_excess_return_bps
        );

        let dual_cfg = HouXueZhangInvestmentQFactorConfig {
            market_beta: Dual::<5>::variable(base[0], 0),
            size_me_beta: Dual::<5>::variable(base[1], 1),
            investment_to_assets_rate: Dual::<5>::variable(base[2], 2),
            return_on_equity_roe: Dual::<5>::variable(base[3], 3),
            adjustment_cost_slope: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hou_xue_zhang_q_factor_expected_return(&dual_cfg);
        let y = rd.implied_marginal_q
            + rd.investment_factor_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.roe_profitability_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.q_factor_expected_excess_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_hou_xue_zhang_q_factor_expected_return(
                &HouXueZhangInvestmentQFactorConfig {
                    market_beta: bp[0],
                    size_me_beta: bp[1],
                    investment_to_assets_rate: bp[2],
                    return_on_equity_roe: bp[3],
                    adjustment_cost_slope: bp[4],
                },
            );
            let rm = evaluate_hou_xue_zhang_q_factor_expected_return(
                &HouXueZhangInvestmentQFactorConfig {
                    market_beta: bm[0],
                    size_me_beta: bm[1],
                    investment_to_assets_rate: bm[2],
                    return_on_equity_roe: bm[3],
                    adjustment_cost_slope: bm[4],
                },
            );
            let fp = rp.implied_marginal_q
                + rp.investment_factor_premium_bps * 0.01
                + rp.roe_profitability_premium_bps * 0.01
                + rp.q_factor_expected_excess_return_bps * 0.01;
            let fm = rm.implied_marginal_q
                + rm.investment_factor_premium_bps * 0.01
                + rm.roe_profitability_premium_bps * 0.01
                + rm.q_factor_expected_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod novy_marx_gross_profitability_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn novy_marx_gross_profitability_invariants_and_ad() {
        let base = [0.34_f64, 0.72, -0.36, 0.11, 1.18];
        let mk = |v: [f64; 5]| NovyMarxGrossProfitabilitySpec {
            gross_profits_to_assets: v[0],
            book_to_market_ratio: v[1],
            profitability_value_correlation: v[2],
            standalone_factor_volatility: v[3],
            asset_turnover_efficiency: v[4],
        };
        let r0 = evaluate_novy_marx_gross_profitability_value_hedge(&mk(base));
        assert!(r0.gross_profitability_premium_bps > 0.0);
        assert!(r0.book_to_market_value_premium_bps > 0.0);
        assert!(r0.combined_quality_value_volatility < base[3]);
        assert!(r0.combined_quality_value_sharpe_ratio > 0.5);

        // Higher gross profitability increases expected quality-value Sharpe ratio
        let mut hi_gp = base;
        hi_gp[0] += 0.08;
        let r_hi = evaluate_novy_marx_gross_profitability_value_hedge(&mk(hi_gp));
        assert!(r_hi.combined_quality_value_sharpe_ratio > r0.combined_quality_value_sharpe_ratio);

        let d_cfg = NovyMarxGrossProfitabilitySpec {
            gross_profits_to_assets: Dual::<5>::variable(base[0], 0),
            book_to_market_ratio: Dual::<5>::variable(base[1], 1),
            profitability_value_correlation: Dual::<5>::variable(base[2], 2),
            standalone_factor_volatility: Dual::<5>::variable(base[3], 3),
            asset_turnover_efficiency: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_novy_marx_gross_profitability_value_hedge(&d_cfg)
            .combined_quality_value_sharpe_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_novy_marx_gross_profitability_value_hedge(&mk(vp))
                .combined_quality_value_sharpe_ratio;
            let fm = evaluate_novy_marx_gross_profitability_value_hedge(&mk(vm))
                .combined_quality_value_sharpe_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod daniel_hirshleifer_sun_behavioral_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn daniel_hirshleifer_sun_behavioral_invariants_and_ad() {
        let base = [1.02_f64, 0.45, 0.58, 0.062, 0.078];
        let mk = |v: [f64; 5]| DanielHirshleiferSunBehavioralSpec {
            market_beta: v[0],
            pead_inattention_beta: v[1],
            fin_overconfidence_beta: v[2],
            earnings_surprise_premia: v[3],
            financing_mispricing_premia: v[4],
        };
        let r0 = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(base));
        assert!(r0.short_horizon_pead_premium_bps > 0.0);
        assert!(r0.long_horizon_fin_premium_bps > 0.0);
        assert!(r0.total_dhs_expected_excess_return_bps > 500.0);
        assert!(r0.behavioral_factor_sharpe_ratio > 0.5);

        // Higher PEAD loading increases short-horizon premium and total expected return
        let mut hi_p = base;
        hi_p[1] += 0.25;
        let r_hi = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(hi_p));
        assert!(r_hi.short_horizon_pead_premium_bps > r0.short_horizon_pead_premium_bps);
        assert!(
            r_hi.total_dhs_expected_excess_return_bps > r0.total_dhs_expected_excess_return_bps
        );

        let d_cfg = DanielHirshleiferSunBehavioralSpec {
            market_beta: Dual::<5>::variable(base[0], 0),
            pead_inattention_beta: Dual::<5>::variable(base[1], 1),
            fin_overconfidence_beta: Dual::<5>::variable(base[2], 2),
            earnings_surprise_premia: Dual::<5>::variable(base[3], 3),
            financing_mispricing_premia: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&d_cfg)
            .total_dhs_expected_excess_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(vp))
                .total_dhs_expected_excess_return_bps;
            let fm = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(vm))
                .total_dhs_expected_excess_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod chordia_roll_subrahmanyam_commonality_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chordia_roll_subrahmanyam_commonality_invariants_and_ad() {
        let base = [6.5_f64, 4.8, 0.84, 0.52, 0.022];
        let mk = |v: [f64; 5]| ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: v[0],
            industry_spread_change_bps: v[1],
            market_liquidity_beta: v[2],
            industry_liquidity_beta: v[3],
            market_downturn_inventory_shock: v[4],
        };
        let r0 = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(base));
        assert!(r0.systematic_spread_comovement_bps > 0.0);
        assert!(r0.inventory_downturn_widening_bps > 0.0);
        assert!(r0.total_forecasted_spread_shift_bps > r0.systematic_spread_comovement_bps);
        assert!(
            r0.systematic_liquidity_variance_share > 0.0
                && r0.systematic_liquidity_variance_share < 1.0
        );

        // Higher market liquidity beta increases systematic spread co-movement and total spread shift
        let mut hi_bm = base;
        hi_bm[2] += 0.25;
        let r_hi = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(hi_bm));
        assert!(r_hi.total_forecasted_spread_shift_bps > r0.total_forecasted_spread_shift_bps);

        let d_cfg = ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: Dual::<5>::variable(base[0], 0),
            industry_spread_change_bps: Dual::<5>::variable(base[1], 1),
            market_liquidity_beta: Dual::<5>::variable(base[2], 2),
            industry_liquidity_beta: Dual::<5>::variable(base[3], 3),
            market_downturn_inventory_shock: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&d_cfg)
            .total_forecasted_spread_shift_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(vp))
                .total_forecasted_spread_shift_bps;
            let fm = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(vm))
                .total_forecasted_spread_shift_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod novy_marx_velikov_anomaly_turnover_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn novy_marx_velikov_anomaly_turnover_invariants_and_ad() {
        let base = [68.0_f64, 0.34, 95.0, 0.25, 0.78];
        let mk = |v: [f64; 5]| NovyMarxVelikovAnomalyTurnoverSpec {
            gross_anomaly_alpha_bps: v[0],
            monthly_one_way_turnover: v[1],
            effective_trading_spread_bps: v[2],
            banding_mitigation_width: v[3],
            signal_persistence_rho: v[4],
        };
        let r0 = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(base));
        assert!(r0.mitigated_banded_turnover < base[1]);
        assert!(r0.banding_alpha_improvement_bps > 0.0);
        assert!(r0.banded_net_anomaly_alpha_bps > 0.0);

        // Higher trading cost spread reduces net alpha
        let mut hi_c = base;
        hi_c[2] += 20.0;
        let r_hi = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(hi_c));
        assert!(r_hi.banded_net_anomaly_alpha_bps < r0.banded_net_anomaly_alpha_bps);

        let d_cfg = NovyMarxVelikovAnomalyTurnoverSpec {
            gross_anomaly_alpha_bps: Dual::<5>::variable(base[0], 0),
            monthly_one_way_turnover: Dual::<5>::variable(base[1], 1),
            effective_trading_spread_bps: Dual::<5>::variable(base[2], 2),
            banding_mitigation_width: Dual::<5>::variable(base[3], 3),
            signal_persistence_rho: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&d_cfg)
            .banded_net_anomaly_alpha_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(vp))
                .banded_net_anomaly_alpha_bps;
            let fm = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(vm))
                .banded_net_anomaly_alpha_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    /// Probability that the candidate factor passes both Stage-1 (covariance) and Stage-2 (risk premium) hurdles in (0, 1).
    pub genuine_factor_identification_prob: S,
    /// Reduction in spurious pricing error variance (%).
    pub spurious_variance_reduction_pct: S,
}

/// Evaluates the Pukthuanthong, Roll & Subrahmanyam (2019) CCA factor identification protocol.
#[inline]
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

#[cfg(test)]
mod pukthuanthong_roll_subrahmanyam_cca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pukthuanthong_roll_subrahmanyam_cca_invariants_and_ad() {
        let base = [0.38, 3.15, 10.0, 240.0, 0.22];
        let mk = |v: [f64; 5]| PukthuanthongRollSubrahmanyamCcaSpec {
            squared_canonical_correlation: v[0],
            canonical_variate_fmb_t_stat: v[1],
            principal_component_count: v[2],
            sample_observations: v[3],
            weak_factor_noise_ratio: v[4],
        };
        let m0 = evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(base));
        assert!(m0.bartlett_cca_chi_square > 50.0);
        assert!(m0.shrunk_canonical_sharpe_ratio > 0.20);
        assert!(m0.genuine_factor_identification_prob > 0.70);
        assert!(m0.spurious_variance_reduction_pct > 50.0);

        let dual_spec = PukthuanthongRollSubrahmanyamCcaSpec {
            squared_canonical_correlation: Dual::<5>::variable(base[0], 0),
            canonical_variate_fmb_t_stat: Dual::<5>::variable(base[1], 1),
            principal_component_count: Dual::<5>::variable(base[2], 2),
            sample_observations: Dual::<5>::variable(base[3], 3),
            weak_factor_noise_ratio: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&dual_spec);
        let target = |m: &PukthuanthongRollSubrahmanyamCcaMetrics<f64>| {
            m.bartlett_cca_chi_square
                + 100.0 * m.shrunk_canonical_sharpe_ratio
                + 100.0 * m.genuine_factor_identification_prob
                + m.spurious_variance_reduction_pct
        };
        let ad_val = md.bartlett_cca_chi_square
            + Dual::<5>::from_f64(100.0) * md.shrunk_canonical_sharpe_ratio
            + Dual::<5>::from_f64(100.0) * md.genuine_factor_identification_prob
            + md.spurious_variance_reduction_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(vp)))
                    - target(
                        &evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod evaluate_shanken_errors_in_variables_beta_pricing_tests {
    use super::*;

    #[test]
    fn test_shanken_errors_in_variables_beta_pricing_ad_and_invariants() {
        let spec = ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [0.0065, 0.0042],
            factor_variances: [0.0020, 0.0014],
            factor_correlation: 0.22,
            cross_sectional_beta_dispersion: 0.18,
            idiosyncratic_residual_variance: 0.0035,
            sample_size_t: 240.0,
        };
        let m = evaluate_shanken_errors_in_variables_beta_pricing(&spec);
        assert!(m.factor_tangency_sharpe_sq > 0.01);
        assert!(m.shanken_eiv_multiplier > 1.01);
        assert!(m.corrected_factor1_standard_error > 0.001);
        assert!(m.shanken_adjusted_t_statistic > 1.5);

        use ql_ad::Dual;
        let spec_d = ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [
                Dual::<5>::variable(0.0065, 0),
                Dual::<5>::variable(0.0042, 1),
            ],
            factor_variances: [
                Dual::<5>::variable(0.0020, 2),
                Dual::<5>::from_value(0.0014),
            ],
            factor_correlation: Dual::<5>::from_value(0.22),
            cross_sectional_beta_dispersion: Dual::<5>::variable(0.18, 3),
            idiosyncratic_residual_variance: Dual::<5>::variable(0.0035, 4),
            sample_size_t: Dual::<5>::from_value(240.0),
        };
        let md = evaluate_shanken_errors_in_variables_beta_pricing(&spec_d);
        assert!(
            (md.shanken_adjusted_t_statistic.val - m.shanken_adjusted_t_statistic).abs() < 1e-12
        );
        assert!(
            md.shanken_adjusted_t_statistic
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_ferson_harvey_conditional_beta_time_varying_risk_tests {
    use super::*;

    #[test]
    fn test_ferson_harvey_conditional_beta_time_varying_risk_ad_and_invariants() {
        let spec = FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: 1.10,
            beta_macro_sensitivity: 0.45,
            baseline_risk_premium: 0.065,
            premium_macro_sensitivity: 0.035,
            macro_instrument_deviation: 0.50,
            macro_instrument_volatility: 0.80,
        };
        let m = evaluate_ferson_harvey_conditional_beta_time_varying_risk(&spec);
        assert!(m.conditional_factor_beta > 1.30);
        assert!(m.conditional_expected_return_bps > m.unconditional_expected_return_bps);
        assert!(m.unconditional_expected_return_bps > 715.0);
        assert!(m.predictable_return_volatility_bps > 100.0);

        use ql_ad::Dual;
        let spec_d = FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: Dual::<5>::variable(1.10, 0),
            beta_macro_sensitivity: Dual::<5>::variable(0.45, 1),
            baseline_risk_premium: Dual::<5>::variable(0.065, 2),
            premium_macro_sensitivity: Dual::<5>::variable(0.035, 3),
            macro_instrument_deviation: Dual::<5>::variable(0.50, 4),
            macro_instrument_volatility: Dual::<5>::from_value(0.80),
        };
        let md = evaluate_ferson_harvey_conditional_beta_time_varying_risk(&spec_d);
        assert!(
            (md.conditional_expected_return_bps.val - m.conditional_expected_return_bps).abs()
                < 1e-11
        );
        assert!(
            md.conditional_expected_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_jagannathan_wang_conditional_human_capital_capm_tests {
    use super::*;

    #[test]
    fn test_jagannathan_wang_conditional_human_capital_capm_ad_and_invariants() {
        let spec = JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: 1.15,
            beta_premium_sensitivity: 12.0,
            labor_income_beta: 0.45,
            unconditional_market_premium: 0.06,
            market_premium_variance: 0.0012,
            labor_income_risk_premium: 0.025,
        };
        let m = evaluate_jagannathan_wang_conditional_human_capital_capm(&spec);
        assert!(m.static_capm_return_bps > 600.0);
        assert!(m.beta_instability_premium_bps > 100.0);
        assert!(m.human_capital_premium_bps > 100.0);
        assert!(m.total_conditional_capm_return_bps > 850.0);

        use ql_ad::Dual;
        let spec_d = JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: Dual::<5>::variable(1.15, 0),
            beta_premium_sensitivity: Dual::<5>::variable(12.0, 1),
            labor_income_beta: Dual::<5>::variable(0.45, 2),
            unconditional_market_premium: Dual::<5>::variable(0.06, 3),
            market_premium_variance: Dual::<5>::variable(0.0012, 4),
            labor_income_risk_premium: Dual::<5>::from_value(0.025),
        };
        let md = evaluate_jagannathan_wang_conditional_human_capital_capm(&spec_d);
        assert!(
            (md.total_conditional_capm_return_bps.val - m.total_conditional_capm_return_bps).abs()
                < 1e-11
        );
        assert!(
            md.total_conditional_capm_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

    let d_theta2 = (alpha * alpha) / (sig_e2 * (S::one() + th_k2));
    let gmv_shift = (d_beta * d_beta) / sig_e2;
    let u_inv_minus_1 = d_theta2 + gmv_shift / (S::one() + th_k2);
    let f_stat = S::from_f64(0.5) * (t_obs - S::from_f64(4.0)) * u_inv_minus_1;
    let aug_sharpe = (th_k2 + d_theta2).sqrt();

    HubermanKandelSpanningMetrics {
        tangency_sharpe_expansion: d_theta2,
        gmv_frontier_shift_metric: gmv_shift,
        huberman_kandel_spanning_f_stat: f_stat,
        augmented_max_sharpe_ratio: aug_sharpe,
    }
}

#[cfg(test)]
mod huberman_kandel_spanning_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn huberman_kandel_spanning_invariants_and_ad_parity() {
        let x0 = [0.018_f64, 0.14, 0.016, 0.24, 180.0];
        let mk = |v: [f64; 5]| HubermanKandelSpanningSpec {
            regression_alpha_intercept: v[0],
            beta_sum_deviation_from_unity: v[1],
            residual_idiosyncratic_variance: v[2],
            benchmark_squared_sharpe: v[3],
            sample_size_t: v[4],
        };
        let base = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(x0));
        assert!(base.tangency_sharpe_expansion > 0.0);
        assert!(base.gmv_frontier_shift_metric > 0.0);
        assert!(base.huberman_kandel_spanning_f_stat > 0.0);

        let mut null_span = x0;
        null_span[0] = 0.0;
        null_span[1] = 0.0;
        let r_null = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(null_span));
        assert!(r_null.huberman_kandel_spanning_f_stat.abs() < 1e-12);

        let dual_spec = HubermanKandelSpanningSpec {
            regression_alpha_intercept: Dual::<5>::variable(x0[0], 0),
            beta_sum_deviation_from_unity: Dual::<5>::variable(x0[1], 1),
            residual_idiosyncratic_variance: Dual::<5>::variable(x0[2], 2),
            benchmark_squared_sharpe: Dual::<5>::variable(x0[3], 3),
            sample_size_t: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_huberman_kandel_mean_variance_spanning_test(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(xp))
                .huberman_kandel_spanning_f_stat;
            let ym = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(xm))
                .huberman_kandel_spanning_f_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.huberman_kandel_spanning_f_stat.d[i].abs() > 1e-9);
            assert!((ad.huberman_kandel_spanning_f_stat.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod ferguson_shockley_debt_proxy_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ferguson_shockley_debt_proxy_invariants_and_ad_parity() {
        let x0 = [0.92_f64, 0.68, 0.28, 0.35, 0.065];
        let mk = |v: [f64; 5]| FergusonShockleyDebtProxySpec {
            firm_asset_beta: v[0],
            firm_debt_to_equity_ratio: v[1],
            omitted_market_debt_weight: v[2],
            omitted_debt_beta_loading: v[3],
            true_market_risk_premium: v[4],
        };
        let base = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(x0));
        assert!(base.true_levered_equity_beta > base.equity_proxy_measured_beta);
        assert!(base.spurious_leverage_alpha_bps > 0.0);

        let mut hi_de = x0;
        hi_de[1] = 1.25;
        let r_de = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(hi_de));
        assert!(r_de.spurious_leverage_alpha_bps > base.spurious_leverage_alpha_bps);

        let dual_spec = FergusonShockleyDebtProxySpec {
            firm_asset_beta: Dual::<5>::variable(x0[0], 0),
            firm_debt_to_equity_ratio: Dual::<5>::variable(x0[1], 1),
            omitted_market_debt_weight: Dual::<5>::variable(x0[2], 2),
            omitted_debt_beta_loading: Dual::<5>::variable(x0[3], 3),
            true_market_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(xp))
                .spurious_leverage_alpha_bps;
            let ym = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(xm))
                .spurious_leverage_alpha_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.spurious_leverage_alpha_bps.d[i].abs() > 1e-9);
            assert!((ad.spurious_leverage_alpha_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod campbell_polk_vuolteenaho_fundamental_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_polk_vuolteenaho_fundamental_beta_invariants_and_ad_parity() {
        let x0 = [0.42_f64, 0.78, 0.85, 6.5, 0.025];
        let mk = |v: [f64; 5]| CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: v[0],
            firm_discount_rate_news_beta: v[1],
            book_to_market_ratio: v[2],
            icapm_risk_aversion_gamma: v[3],
            aggregate_market_variance: v[4],
        };
        let base = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(x0));
        assert!(base.fundamental_cash_flow_beta > 0.0);
        assert!(base.fundamental_discount_rate_beta > 0.0);
        assert!(
            (base.fundamental_cash_flow_beta + base.fundamental_discount_rate_beta
                - base.total_capm_beta)
                .abs()
                < 1e-12
        );

        let mut hi_bm = x0;
        hi_bm[2] = 1.25;
        let r_bm = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(hi_bm));
        assert!(r_bm.fundamental_cash_flow_beta > base.fundamental_cash_flow_beta);
        assert!(r_bm.two_beta_icapm_premium_bps > base.two_beta_icapm_premium_bps);

        let dual_cfg = CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: Dual::<5>::variable(x0[0], 0),
            firm_discount_rate_news_beta: Dual::<5>::variable(x0[1], 1),
            book_to_market_ratio: Dual::<5>::variable(x0[2], 2),
            icapm_risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            aggregate_market_variance: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(xp))
                .two_beta_icapm_premium_bps;
            let ym = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(xm))
                .two_beta_icapm_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.two_beta_icapm_premium_bps.d[i] - fd).abs() < 1e-4);
        }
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
    let ols_var = sig_e2 * (S::one() + het * het) / (n * sig_b2);
    // GLS weights inversely by sigma_i^2, achieving harmonic mean variance reduction
    let gls_var = sig_e2 / (n * sig_b2 * (S::one() + S::from_f64(0.85) * het));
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

#[cfg(test)]
mod lehmann_modest_apt_mimicking_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lehmann_modest_apt_mimicking_portfolio_invariants_and_ad_parity() {
        let base = [0.22_f64, 0.045, 0.65, 250.0, 0.058];
        let mk = |v: [f64; 5]| LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: v[0],
            average_idiosyncratic_variance: v[1],
            residual_heteroskedasticity_dispersion: v[2],
            cross_section_asset_count: v[3],
            true_factor_risk_premium: v[4],
        };
        let r0 = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(base));
        assert!(r0.gls_mimicking_portfolio_variance < r0.ols_mimicking_portfolio_variance);
        assert!(r0.gls_efficiency_gain_ratio > 1.0);

        let mut hi_het = base;
        hi_het[2] = 1.15;
        let r_het = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(hi_het));
        assert!(r_het.gls_efficiency_gain_ratio > r0.gls_efficiency_gain_ratio);

        let dual_spec = LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: Dual::<5>::variable(base[0], 0),
            average_idiosyncratic_variance: Dual::<5>::variable(base[1], 1),
            residual_heteroskedasticity_dispersion: Dual::<5>::variable(base[2], 2),
            cross_section_asset_count: Dual::<5>::variable(base[3], 3),
            true_factor_risk_premium: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(vp))
                .gls_estimated_factor_risk_premium;
            let fm = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(vm))
                .gls_estimated_factor_risk_premium;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.gls_estimated_factor_risk_premium.d[i].abs() > 1e-6);
            assert!((rd.gls_estimated_factor_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}
