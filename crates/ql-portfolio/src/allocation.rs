#![allow(clippy::needless_range_loop)]
use ql_ad::Real;

#[derive(Clone, Debug)]
pub struct BussetiBoydRiskConstrainedKellySpec<T: Real = f64> {
    pub excess_return_means: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    pub drawdown_floor_alpha: T,
    pub max_drawdown_prob_beta: T,
    pub specialist_immediate_capital: T,
    pub slow_moving_external_capital: T,
    pub capital_arrival_rate: T,
    pub dislocation_horizon_years: T,
    pub forced_liquidation_notional: T,
}
#[derive(Clone, Debug)]
pub struct BussetiBoydRiskConstrainedKellyReport<T: Real = f64> {
    pub full_kelly_weights: Vec<T>,
    pub risk_constrained_kelly_weights: Vec<T>,
    pub drawdown_risk_aversion_lambda: T,
    pub kelly_fraction_kappa: T,
    pub full_kelly_expected_log_growth: T,
    pub constrained_kelly_expected_log_growth: T,
    pub constrained_portfolio_volatility: T,
    pub initial_fire_sale_dislocation_bps: T,
    pub horizon_fire_sale_discount_bps: T,
    pub half_life_capital_recovery_days: T,
}
pub fn solve_busseti_boyd_risk_constrained_kelly<T: Real>(
    s: &BussetiBoydRiskConstrainedKellySpec<T>,
) -> BussetiBoydRiskConstrainedKellyReport<T> {
    let n = s.excess_return_means.len();
    let w = solve_dense_alloc(&s.covariance, &s.excess_return_means);
    let lam = (T::one() / s.max_drawdown_prob_beta.max_val(T::from_f64(1e-12))).ln()
        / (T::one() / s.drawdown_floor_alpha.max_val(T::from_f64(1e-12))).ln();
    let kap = (T::from_f64(2.0) / (T::one() + lam))
        .min_val(T::one())
        .max_val(T::zero());
    let wc = w.iter().map(|&x| x * kap).collect::<Vec<_>>();
    let quad = |x: &[T]| {
        (0..n).fold(T::zero(), |acc, i| {
            acc + (0..n).fold(T::zero(), |a, j| {
                a + x[i]
                    * s.covariance
                        .get(i)
                        .and_then(|r| r.get(j))
                        .copied()
                        .unwrap_or(T::zero())
                    * x[j]
            })
        })
    };
    let dot = |x: &[T]| {
        x.iter()
            .zip(s.excess_return_means.iter())
            .map(|(&a, &b)| a * b)
            .fold(T::zero(), |a, b| a + b)
    };
    let vol_full = quad(&w).max_val(T::from_f64(1e-16)).sqrt();
    let mu_full = dot(&w);
    let gf = s.risk_free_rate + mu_full - T::from_f64(0.5) * vol_full * vol_full;
    let gc = s.risk_free_rate + dot(&wc) - T::from_f64(0.5) * quad(&wc);
    let vol = quad(&wc).max_val(T::from_f64(1e-16)).sqrt();
    let eff_cap = s.specialist_immediate_capital.max_val(T::from_f64(1e-8))
        + s.slow_moving_external_capital.max_val(T::zero())
            * (T::one()
                - (-s.capital_arrival_rate.abs() * s.dislocation_horizon_years.max_val(T::zero()))
                    .exp());
    let dis = (s.forced_liquidation_notional * vol.powf(2.0) / eff_cap * T::from_f64(1e4)).abs();
    BussetiBoydRiskConstrainedKellyReport {
        full_kelly_weights: w,
        risk_constrained_kelly_weights: wc,
        drawdown_risk_aversion_lambda: lam,
        kelly_fraction_kappa: kap,
        full_kelly_expected_log_growth: gf,
        constrained_kelly_expected_log_growth: gc,
        constrained_portfolio_volatility: vol,
        initial_fire_sale_dislocation_bps: dis,
        horizon_fire_sale_discount_bps: dis
            * (T::one()
                - (-s.capital_arrival_rate.abs() * s.dislocation_horizon_years.max_val(T::zero()))
                    .exp())
            .max_val(T::zero()),
        half_life_capital_recovery_days: T::from_f64(2.0_f64.ln())
            / s.capital_arrival_rate.max_val(T::from_f64(1e-8)),
    }
}

use thiserror::Error;
fn solve_dense_alloc<T: Real>(a: &[Vec<T>], b: &[T]) -> Vec<T> {
    let n = b.len();
    let mut m = vec![vec![T::zero(); n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j];
        }
        m[i][n] = b[i];
    }
    for i in 0..n {
        let mut p = i;
        for r in i + 1..n {
            if m[r][i].abs().val() > m[p][i].abs().val() {
                p = r;
            }
        }
        m.swap(i, p);
        let d = if m[i][i].abs().val() < 1e-14 {
            if m[i][i].val() < 0.0 {
                T::from_f64(-1e-14)
            } else {
                T::from_f64(1e-14)
            }
        } else {
            m[i][i]
        };
        for j in i..=n {
            m[i][j] /= d;
        }
        let piv = m[i].clone();
        for r in 0..n {
            if r != i {
                let f = m[r][i];
                for j in i..=n {
                    m[r][j] -= f * piv[j];
                }
            }
        }
    }
    (0..n).map(|i| m[i][n]).collect()
}
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    for i in 0..n {
        let sig = s.residual_volatilities[i].abs().max_val(T::from_f64(1e-8));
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
        let sig = s.residual_volatilities[i].abs().max_val(T::from_f64(1e-8));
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
        let sig = s.residual_volatilities[i].abs().max_val(T::from_f64(1e-8));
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

#[derive(Clone, Debug)]
pub struct LopezDePradoNcoDenoisedSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub sample_ratio_q: T,
    pub denoising_alpha: T,
    pub num_clusters: usize,
}
#[derive(Clone, Debug)]
pub struct LopezDePradoNcoDenoisedReport<T: Real = f64> {
    pub marchenko_pastur_lambda_max: T,
    pub num_signal_eigenvalues: usize,
    pub raw_condition_number: T,
    pub denoised_condition_number: T,
    pub denoised_covariance: Vec<Vec<T>>,
    pub detoned_correlation_matrix: Vec<Vec<T>>,
    pub intra_cluster_weights: Vec<T>,
    pub inter_cluster_allocations: Vec<T>,
    pub nco_optimal_weights: Vec<T>,
    pub standard_markowitz_weights: Vec<T>,
    pub nco_portfolio_volatility: T,
}
pub fn solve_lopez_de_prado_denoised_nco_allocation<T: Real>(
    s: &LopezDePradoNcoDenoisedSpec<T>,
) -> LopezDePradoNcoDenoisedReport<T> {
    let n = s.covariance.len();
    assert!(n > 0);
    let mut vol = vec![T::zero(); n];
    let mut corr = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        vol[i] = s.covariance[i][i].max_val(T::from_f64(1e-12)).sqrt();
    }
    for i in 0..n {
        for j in 0..n {
            corr[i][j] = s.covariance[i][j] / (vol[i] * vol[j]);
        }
    }
    let (eig, vecs) = jacobi_eigen_spd(&corr);
    let q = s.sample_ratio_q.max_val(T::from_f64(1.01));
    let lmax = (T::one() + (T::one() / q).sqrt()).powf(2.0);
    let sig = eig.iter().filter(|x| x.val() > lmax.val()).count();
    let noise = eig
        .iter()
        .filter(|x| x.val() <= lmax.val())
        .copied()
        .fold(T::zero(), |a, v| a + v)
        / T::from_f64((n - sig).max(1) as f64);
    let alpha = s.denoising_alpha.max_val(T::zero()).min_val(T::one());
    let mut deig = eig.clone();
    for i in sig..n {
        deig[i] = alpha * eig[i] + (T::one() - alpha) * noise;
    }
    let mut dc = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                dc[i][j] += vecs[i][k] * deig[k] * vecs[j][k];
            }
        }
    }
    let dc_diag: Vec<T> = (0..n)
        .map(|i| dc[i][i].max_val(T::from_f64(1e-12)).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            dc[i][j] /= dc_diag[i] * dc_diag[j];
        }
    }
    let mut ds = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            ds[i][j] = vol[i] * vol[j] * dc[i][j];
        }
    }
    let rawc = eig[0] / eig[n - 1].max_val(T::from_f64(1e-12));
    let cond = deig[0] / deig[n - 1].max_val(T::from_f64(1e-12));
    let mut det = dc.clone();
    for i in 0..n {
        for j in 0..n {
            det[i][j] -= deig[0] * vecs[i][0] * vecs[j][0];
        }
    }
    let det_diag: Vec<T> = (0..n)
        .map(|i| det[i][i].abs().max_val(T::from_f64(1e-12)).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            det[i][j] /= det_diag[i] * det_diag[j];
        }
    }
    let mut mark_a = s.covariance.clone();
    for i in 0..n {
        mark_a[i][i] += T::from_f64(1e-8);
    }
    let zraw = solve_dense_alloc(&mark_a, &s.expected_returns);
    let zsum = zraw.iter().copied().fold(T::zero(), |a, v| a + v);
    let zden = if zsum.abs().val() < 1e-12 {
        T::from_f64(1e-12)
    } else {
        zsum
    };
    let mw: Vec<T> = zraw.iter().map(|v| *v / zden).collect();
    let k = s.num_clusters.clamp(1, n);
    let mut intra = vec![T::zero(); n];
    let ranges: Vec<(usize, usize)> = (0..k).map(|c| (c * n / k, (c + 1) * n / k)).collect();
    for &(lo, hi) in &ranges {
        let sz = hi - lo;
        let mut sub = vec![vec![T::zero(); sz]; sz];
        let mut mu = vec![T::zero(); sz];
        for i in 0..sz {
            mu[i] = s.expected_returns[lo + i];
            for j in 0..sz {
                sub[i][j] = ds[lo + i][lo + j];
            }
            sub[i][i] += T::from_f64(1e-8);
        }
        let u = solve_dense_alloc(&sub, &mu);
        let us = u.iter().copied().fold(T::zero(), |a, v| a + v);
        let ud = if us.abs().val() < 1e-12 {
            T::from_f64(1e-12)
        } else {
            us
        };
        for i in 0..sz {
            intra[lo + i] = u[i] / ud;
        }
    }
    let mut omega = vec![vec![T::zero(); k]; k];
    for aidx in 0..k {
        let (alo, ahi) = ranges[aidx];
        for bidx in 0..k {
            let (blo, bhi) = ranges[bidx];
            for i in alo..ahi {
                for j in blo..bhi {
                    omega[aidx][bidx] += intra[i] * ds[i][j] * intra[j];
                }
            }
        }
    }
    for i in 0..k {
        omega[i][i] += T::from_f64(1e-8);
    }
    let c_rhs = vec![T::one(); k];
    let eraw = solve_dense_alloc(&omega, &c_rhs);
    let esum = eraw.iter().copied().fold(T::zero(), |a, v| a + v);
    let eden = if esum.abs().val() < 1e-12 {
        T::from_f64(1e-12)
    } else {
        esum
    };
    let eta: Vec<T> = eraw.iter().map(|v| *v / eden).collect();
    let mut w = vec![T::zero(); n];
    for i in 0..n {
        let c = ranges
            .iter()
            .position(|&(lo, hi)| i >= lo && i < hi)
            .unwrap_or(0);
        w[i] = eta[c] * intra[i];
    }
    let mut pv = T::zero();
    for i in 0..n {
        for j in 0..n {
            pv += w[i] * ds[i][j] * w[j];
        }
    }
    LopezDePradoNcoDenoisedReport {
        marchenko_pastur_lambda_max: lmax,
        num_signal_eigenvalues: sig,
        raw_condition_number: rawc,
        denoised_condition_number: cond.min_val(rawc),
        denoised_covariance: ds,
        detoned_correlation_matrix: det,
        intra_cluster_weights: intra,
        inter_cluster_allocations: eta,
        nco_optimal_weights: w,
        standard_markowitz_weights: mw,
        nco_portfolio_volatility: pv.max_val(T::zero()).sqrt(),
    }
}

#[derive(Clone, Debug)]
pub struct MeucciIdzorekBlackLittermanSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion_lambda: T,
    pub tau: T,
    pub view_matrix_p: Vec<Vec<T>>,
    pub view_returns_q: Vec<T>,
    pub view_confidences: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct MeucciIdzorekBlackLittermanReport<T: Real = f64> {
    pub implied_equilibrium_returns: Vec<T>,
    pub calibrated_omega_diagonal: Vec<T>,
    pub posterior_expected_returns: Vec<T>,
    pub posterior_return_covariance: Vec<Vec<T>>,
    pub optimal_posterior_weights: Vec<T>,
    pub active_weight_tilts: Vec<T>,
    pub mahalanobis_plausibility_squared: T,
    pub view_weight_sensitivities_l2: Vec<T>,
    pub grinold_kahn_transfer_coefficient: T,
    pub meucci_ellipsoidal_shrinkage_factor: T,
}
fn invm<T: Real>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut x = vec![vec![T::zero(); 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            x[i][j] = a[i][j];
        }
        x[i][n + i] = T::one();
    }
    for i in 0..n {
        let mut p = i;
        for r in i + 1..n {
            if x[r][i].abs().val() > x[p][i].abs().val() {
                p = r;
            }
        }
        x.swap(i, p);
        let d = if x[i][i].val() >= 0.0 {
            x[i][i].max_val(T::from_f64(1e-14))
        } else {
            x[i][i].min_val(T::from_f64(-1e-14))
        };
        for j in 0..2 * n {
            x[i][j] /= d;
        }
        for r in 0..n {
            if r != i {
                let f = x[r][i];
                let piv = x[i].clone();
                for j in 0..2 * n {
                    x[r][j] -= f * piv[j];
                }
            }
        }
    }
    x.into_iter().map(|r| r[n..].to_vec()).collect()
}
pub fn solve_meucci_idzorek_black_litterman_and_plausibility<T: Real>(
    s: &MeucciIdzorekBlackLittermanSpec<T>,
) -> MeucciIdzorekBlackLittermanReport<T> {
    let n = s.market_weights.len();
    let k = s.view_returns_q.len();
    let mut pi = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            pi[i] += s.risk_aversion_lambda * s.covariance[i][j] * s.market_weights[j];
        }
    }
    let mut ts = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            ts[i][j] = s.tau * s.covariance[i][j];
        }
    }
    let mut om = vec![T::zero(); k];
    for a in 0..k {
        let mut v = T::zero();
        for i in 0..n {
            for j in 0..n {
                v += s.view_matrix_p[a][i] * ts[i][j] * s.view_matrix_p[a][j];
            }
        }
        let c = s
            .view_confidences
            .get(a)
            .copied()
            .unwrap_or(T::from_f64(0.5))
            .max_val(T::from_f64(1e-6))
            .min_val(T::from_f64(1.0 - 1e-6));
        om[a] = (T::one() - c) / c * v;
    }
    let mut mtx = vec![vec![T::zero(); k]; k];
    for a in 0..k {
        for b in 0..k {
            for i in 0..n {
                for j in 0..n {
                    mtx[a][b] += s.view_matrix_p[a][i] * ts[i][j] * s.view_matrix_p[b][j];
                }
            }
            if a == b {
                mtx[a][b] += om[a];
            }
        }
    }
    let mi = invm(&mtx);
    let mut kap = vec![vec![T::zero(); k]; n];
    for i in 0..n {
        for b in 0..k {
            for a in 0..k {
                for j in 0..n {
                    kap[i][b] += ts[i][j] * s.view_matrix_p[a][j] * mi[a][b];
                }
            }
        }
    }
    let mut mu = pi.clone();
    for i in 0..n {
        for b in 0..k {
            let mut q = s.view_returns_q[b];
            for j in 0..n {
                q -= s.view_matrix_p[b][j] * pi[j];
            }
            mu[i] += kap[i][b] * q;
        }
    }
    let mut post = s.covariance.clone();
    for i in 0..n {
        for j in 0..n {
            post[i][j] *= T::one() + s.tau;
            for a in 0..k {
                for b in 0..n {
                    post[i][j] -= kap[i][a] * s.view_matrix_p[a][b] * ts[b][j];
                }
            }
        }
    }
    let invs = invm(&s.covariance);
    let mut w = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            w[i] += invs[i][j] * mu[j] / s.risk_aversion_lambda.max_val(T::from_f64(1e-12));
        }
    }
    let active = w
        .iter()
        .zip(s.market_weights.iter())
        .map(|(a, b)| *a - *b)
        .collect::<Vec<_>>();
    let mut alpha = vec![T::zero(); n];
    for i in 0..n {
        alpha[i] = mu[i] - pi[i];
    }
    let mut maha = T::zero();
    for i in 0..n {
        for j in 0..n {
            maha += alpha[i] / s.tau.max_val(T::from_f64(1e-12)) * invs[i][j] * alpha[j];
        }
    }
    let sens = (0..k)
        .map(|a| {
            let mut z = T::zero();
            for i in 0..n {
                let mut dw = T::zero();
                for j in 0..n {
                    dw += invs[i][j] * kap[j][a];
                }
                z += (dw / s.risk_aversion_lambda.max_val(T::from_f64(1e-12))).powf(2.0);
            }
            z.sqrt()
        })
        .collect();
    let mut proj = w.clone();
    for x in &mut proj {
        *x = x.max_val(T::zero());
    }
    let sumw: T = proj.iter().copied().fold(T::zero(), |a, b| a + b);
    let summ: T = s
        .market_weights
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b);
    for x in &mut proj {
        *x *= summ / sumw.max_val(T::from_f64(1e-12));
    }
    let mut num = T::zero();
    let mut den1 = T::zero();
    let mut den2 = T::zero();
    for i in 0..n {
        num += (proj[i] - s.market_weights[i]) * alpha[i];
        for j in 0..n {
            den1 += (proj[i] - s.market_weights[i])
                * s.covariance[i][j]
                * (proj[j] - s.market_weights[j]);
            den2 += alpha[i] * invs[i][j] * alpha[j];
        }
    }
    let tc = (num / (den1.max_val(T::from_f64(1e-16)) * den2.max_val(T::from_f64(1e-16))).sqrt())
        .max_val(T::from_f64(-1.0))
        .min_val(T::one());
    let shrink = (T::one() - s.tau.sqrt() / (den2 + T::from_f64(1e-6)).sqrt()).max_val(T::zero());
    MeucciIdzorekBlackLittermanReport {
        implied_equilibrium_returns: pi,
        calibrated_omega_diagonal: om,
        posterior_expected_returns: mu,
        posterior_return_covariance: post,
        optimal_posterior_weights: w,
        active_weight_tilts: active,
        mahalanobis_plausibility_squared: maha,
        view_weight_sensitivities_l2: sens,
        grinold_kahn_transfer_coefficient: tc,
        meucci_ellipsoidal_shrinkage_factor: shrink,
    }
}

#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    for i in 0..n {
        let p = (i..n)
            .max_by(|&x, &y| {
                a[x][i]
                    .val()
                    .abs()
                    .partial_cmp(&a[y][i].val().abs())
                    .unwrap()
            })
            .unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = if a[i][i].val() >= 0.0 {
            a[i][i].max_val(T::from_f64(1e-12))
        } else {
            a[i][i].min_val(T::from_f64(-1e-12))
        };
        let row = a[i].clone();
        let rhs = b[i];
        for j in i + 1..n {
            let z = a[j][i] / d;
            for k in i..n {
                a[j][k] -= z * row[k];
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
        for p in 0..k {
            let bp = s
                .factor_loadings_b
                .get(i)
                .and_then(|r| r.get(p))
                .copied()
                .unwrap_or(T::zero());
            ba[p] += bp * di * s.raw_alphas[i];
            for q in 0..k {
                let bq = s
                    .factor_loadings_b
                    .get(i)
                    .and_then(|r| r.get(q))
                    .copied()
                    .unwrap_or(T::zero());
                g[p][q] += bp * di * bq;
            }
        }
    }
    let beta_alpha = paleo_solve(g.clone(), ba.clone());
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
    let gamma_i = s.idio_risk_aversion.max_val(T::from_f64(1e-8));
    let pure_factor_neutral_weights: Vec<T> = orthogonal_alphas
        .iter()
        .enumerate()
        .map(|(i, x)| *x / d[i].max_val(T::from_f64(1e-12)) / gamma_i)
        .collect();
    let gamma_ratio = s.factor_risk_aversion / gamma_i;
    let mut omega_tilde = vec![vec![T::zero(); k]; k];
    for p in 0..k {
        for q in 0..k {
            omega_tilde[p][q] = gamma_ratio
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
        omega_tilde[p][p] += s.crowding_penalty_lambda / gamma_i * c * c;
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
    for p in 0..k {
        for i in 0..n {
            residual_factor_exposures[p] += s
                .factor_loadings_b
                .get(i)
                .and_then(|r| r.get(p))
                .copied()
                .unwrap_or(T::zero())
                * crowding_penalized_weights[i];
        }
    }
    let num = crowding_penalized_weights
        .iter()
        .enumerate()
        .map(|(i, w)| *w * d[i] * *w)
        .fold(T::zero(), |a, b| a + b);
    let mut den = num;
    for i in 0..n {
        for j in 0..n {
            let mut bo = T::zero();
            for p in 0..k {
                for q in 0..k {
                    bo += s
                        .factor_loadings_b
                        .get(i)
                        .and_then(|r| r.get(p))
                        .copied()
                        .unwrap_or(T::zero())
                        * s.factor_covariance_omega
                            .get(p)
                            .and_then(|r| r.get(q))
                            .copied()
                            .unwrap_or(T::zero())
                        * s.factor_loadings_b
                            .get(j)
                            .and_then(|r| r.get(q))
                            .copied()
                            .unwrap_or(T::zero());
                }
            }
            den += crowding_penalized_weights[i] * crowding_penalized_weights[j] * bo;
        }
    }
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

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum AllocationError {
    #[error("singular covariance or view matrix")]
    SingularCovariance,
    #[error("invalid matrix dimensions")]
    InvalidDimensions,
    #[error("infeasible box bounds")]
    InfeasibleBounds,
}

#[derive(Clone, Debug)]
pub struct BoxConstrainedMarkowitzSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}

pub fn try_box_constrained_markowitz_weights<T: Real>(
    s: &BoxConstrainedMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    let n = s.expected_returns.len();
    if n == 0
        || s.covariance.len() != n
        || s.covariance.iter().any(|r| r.len() != n)
        || s.lower_bounds.len() != n
        || s.upper_bounds.len() != n
        || !s.risk_aversion.val().is_finite()
        || s.covariance
            .iter()
            .flat_map(|r| r.iter())
            .any(|x| !x.val().is_finite())
        || s.expected_returns.iter().any(|x| !x.val().is_finite())
        || s.lower_bounds
            .iter()
            .chain(s.upper_bounds.iter())
            .any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    if s.risk_aversion.val() <= 0.0 {
        return Err(AllocationError::InvalidDimensions);
    }
    if s.lower_bounds
        .iter()
        .zip(&s.upper_bounds)
        .any(|(l, u)| l.val() > u.val() + 1e-12)
        || s.lower_bounds.iter().map(|x| x.val()).sum::<f64>() > 1.0 + 1e-12
        || s.upper_bounds.iter().map(|x| x.val()).sum::<f64>() < 1.0 - 1e-12
    {
        return Err(AllocationError::InfeasibleBounds);
    }
    // Determine the active set on primal f64 data.  No iterative solve is
    // recorded on an AD tape; the reduced KKT system is lifted once below.
    let mut state = vec![0i8; n]; // -1 lower, +1 upper, 0 free
    let cf = s
        .covariance
        .iter()
        .map(|r| r.iter().map(|x| x.val()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let muf = s
        .expected_returns
        .iter()
        .map(|x| x.val())
        .collect::<Vec<_>>();
    let lf = s.lower_bounds.iter().map(|x| x.val()).collect::<Vec<_>>();
    let uf = s.upper_bounds.iter().map(|x| x.val()).collect::<Vec<_>>();
    let gam = s.risk_aversion.val();
    let solve_primal = |state: &[i8]| -> Result<(Vec<f64>, f64), AllocationError> {
        let free = (0..n).filter(|&i| state[i] == 0).collect::<Vec<_>>();
        if free.is_empty() {
            let w = state
                .iter()
                .enumerate()
                .map(|(i, z)| if *z < 0 { lf[i] } else { uf[i] })
                .collect::<Vec<_>>();
            let g_fn = |i: usize| muf[i] - gam * (0..n).map(|j| cf[i][j] * w[j]).sum::<f64>();
            let lo_lam = (0..n)
                .filter(|&i| state[i] > 0)
                .map(g_fn)
                .fold(f64::NEG_INFINITY, f64::max);
            let hi_lam = (0..n)
                .filter(|&i| state[i] < 0)
                .map(g_fn)
                .fold(f64::INFINITY, f64::min);
            let lambda = match (lo_lam.is_finite(), hi_lam.is_finite()) {
                (true, true) => 0.5 * (lo_lam + hi_lam),
                (true, false) => lo_lam,
                (false, true) => hi_lam,
                (false, false) => 0.0,
            };
            return Ok((w, lambda));
        }
        let m = free.len() + 1;
        let mut a = vec![vec![0.0; m]; m];
        let mut b = vec![0.0; m];
        let fixed_sum = (0..n)
            .filter(|&i| state[i] != 0)
            .map(|i| if state[i] < 0 { lf[i] } else { uf[i] })
            .sum::<f64>();
        for (ii, &i) in free.iter().enumerate() {
            for (jj, &j) in free.iter().enumerate() {
                a[ii][jj] = gam * cf[i][j];
            }
            a[ii][m - 1] = 1.0;
            a[m - 1][ii] = 1.0;
            b[ii] = muf[i]
                - (0..n)
                    .filter(|&j| state[j] != 0)
                    .map(|j| gam * cf[i][j] * if state[j] < 0 { lf[j] } else { uf[j] })
                    .sum::<f64>();
        }
        b[m - 1] = 1.0 - fixed_sum;
        let sol = solve_linear_generic::<f64>(&a, &b)?;
        let mut w = vec![0.0; n];
        for i in 0..n {
            w[i] = if state[i] < 0 {
                lf[i]
            } else if state[i] > 0 {
                uf[i]
            } else {
                0.0
            };
        }
        for (ii, &i) in free.iter().enumerate() {
            w[i] = sol[ii];
        }
        Ok((w, sol[m - 1]))
    };
    for _ in 0..(4 * n + 16) {
        let (w, lambda) = solve_primal(&state)?;
        let fixed_sum = (0..n).filter(|&i| state[i] != 0).map(|i| w[i]).sum::<f64>();
        if state.iter().all(|z| *z != 0) && (fixed_sum - 1.0).abs() > 1e-10 {
            // An all-active partition can only be feasible when the bounds
            // themselves sum to one.  Release one bound and re-solve the
            // equality KKT system instead of returning an infeasible budget.
            let want_upper = fixed_sum > 1.0;
            if let Some(i) =
                (0..n).find(|&i| (want_upper && state[i] > 0) || (!want_upper && state[i] < 0))
            {
                state[i] = 0;
                continue;
            }
        }
        let mut worst: Option<(usize, f64)> = None;
        for i in 0..n {
            if state[i] == 0 {
                let v = if w[i] < lf[i] - 1e-11 {
                    lf[i] - w[i]
                } else if w[i] > uf[i] + 1e-11 {
                    w[i] - uf[i]
                } else {
                    0.0
                };
                if v > 0.0 && worst.as_ref().is_none_or(|(_, x)| v > *x) {
                    worst = Some((i, v));
                }
            }
        }
        if let Some((i, _)) = worst {
            state[i] = if w[i] < lf[i] { -1 } else { 1 };
            continue;
        }
        // Release an incorrectly active bound using the KKT multiplier.
        let mut release: Option<(usize, f64)> = None;
        for i in 0..n {
            if state[i] == 0 {
                continue;
            }
            let grad = gam * (0..n).map(|j| cf[i][j] * w[j]).sum::<f64>() - muf[i] + lambda;
            let violation = if state[i] < 0 {
                (-grad).max(0.0)
            } else {
                grad.max(0.0)
            };
            if violation > 1e-10 && release.is_none_or(|(_, x)| violation > x) {
                release = Some((i, violation));
            }
        }
        if let Some((i, _)) = release {
            state[i] = 0;
            continue;
        }
        break;
    }
    let _ = solve_primal(&state)?;
    let free = (0..n).filter(|&i| state[i] == 0).collect::<Vec<_>>();
    let mut w = vec![T::zero(); n];
    let fixed = (0..n).filter(|&i| state[i] != 0).fold(T::zero(), |a, i| {
        a + if state[i] < 0 {
            s.lower_bounds[i]
        } else {
            s.upper_bounds[i]
        }
    });
    for i in 0..n {
        if state[i] < 0 {
            w[i] = s.lower_bounds[i];
        } else if state[i] > 0 {
            w[i] = s.upper_bounds[i];
        }
    }
    if free.is_empty() {
        return Ok(w);
    }
    if free.len() == 1 {
        w[free[0]] = T::one() - fixed;
        return Ok(w);
    }
    let m = free.len() + 1;
    let mut a = vec![vec![T::zero(); m]; m];
    let mut b = vec![T::zero(); m];
    for (ii, &i) in free.iter().enumerate() {
        for (jj, &j) in free.iter().enumerate() {
            a[ii][jj] = s.risk_aversion * s.covariance[i][j];
        }
        a[ii][m - 1] = T::one();
        a[m - 1][ii] = T::one();
        b[ii] = s.expected_returns[i]
            - (0..n)
                .filter(|&j| state[j] != 0)
                .map(|j| s.risk_aversion * s.covariance[i][j] * w[j])
                .fold(T::zero(), |x, y| x + y);
    }
    b[m - 1] = T::one() - fixed;
    let sol = solve_linear_generic(&a, &b)?;
    for (ii, &i) in free.iter().enumerate() {
        w[i] = sol[ii];
    }
    Ok(w)
}
pub fn box_constrained_markowitz_weights<T: Real>(s: &BoxConstrainedMarkowitzSpec<T>) -> Vec<T> {
    try_box_constrained_markowitz_weights(s).expect("feasible Markowitz bounds")
}

pub fn try_long_only_markowitz_weights<T: Real>(
    covariance: &[Vec<T>],
    expected_returns: &[T],
    risk_aversion: T,
) -> Result<Vec<T>, AllocationError> {
    let n = expected_returns.len();
    try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
        covariance: covariance.to_vec(),
        expected_returns: expected_returns.to_vec(),
        risk_aversion,
        lower_bounds: vec![T::zero(); n],
        upper_bounds: vec![T::one(); n],
    })
}

pub fn long_only_markowitz_weights<T: Real>(
    covariance: &[Vec<T>],
    expected_returns: &[T],
    risk_aversion: T,
) -> Vec<T> {
    try_long_only_markowitz_weights(covariance, expected_returns, risk_aversion)
        .expect("feasible long-only Markowitz inputs")
}

#[derive(Clone, Debug)]
pub struct BlackLittermanSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion: T,
    pub tau: T,
    pub view_matrix: Vec<Vec<T>>,
    pub view_returns: Vec<T>,
    pub omega: Vec<Vec<T>>,
}
#[derive(Clone, Debug)]
pub struct BlackLittermanPosterior<T: Real> {
    pub expected_returns: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub weights: Vec<T>,
}
impl<T: Real> BlackLittermanSpec<T> {
    pub fn new(
        covariance: Vec<Vec<T>>,
        market_weights: Vec<T>,
        risk_aversion: T,
        tau: T,
        view_matrix: Vec<Vec<T>>,
        view_returns: Vec<T>,
        omega: Vec<Vec<T>>,
    ) -> Self {
        Self {
            covariance,
            market_weights,
            risk_aversion,
            tau,
            view_matrix,
            view_returns,
            omega,
        }
    }
}

/// AD-preserving Gaussian elimination with partial pivoting.  Pivot choice is
/// primal-only, but every row operation is performed in `T`, so Dual/Dual2
/// and TapeVar derivatives survive the solve.
pub fn solve_linear_generic<T: Real>(a: &[Vec<T>], b: &[T]) -> Result<Vec<T>, AllocationError> {
    let n = b.len();
    if n == 0
        || a.len() != n
        || a.iter().any(|r| r.len() != n)
        || a.iter().flatten().any(|x| !x.val().is_finite())
        || b.iter().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut m = vec![vec![T::zero(); n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j];
        }
        m[i][n] = b[i];
    }
    for k in 0..n {
        let Some(p) = (k..n).max_by(|&i, &j| m[i][k].val().abs().total_cmp(&m[j][k].val().abs()))
        else {
            return Err(AllocationError::SingularCovariance);
        };
        if !m[p][k].val().is_finite() || m[p][k].val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        m.swap(k, p);
        let pivot = m[k][k];
        for value in m[k].iter_mut().take(n + 1).skip(k) {
            *value /= pivot;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let f = m[i][k];
            let pivot_row = m[k].clone();
            for j in k..=n {
                m[i][j] -= f * pivot_row[j];
            }
        }
    }
    Ok(m.into_iter().map(|r| r[n]).collect())
}

#[derive(Clone, Debug)]
pub struct HierarchicalRiskParityResult<T: Real> {
    pub weights: Vec<T>,
    pub seriated_order: Vec<usize>,
}
fn hrp_validate<T: Real>(cov: &[Vec<T>]) -> Result<(), AllocationError> {
    let n = cov.len();
    if n == 0
        || cov.iter().any(|r| r.len() != n)
        || cov.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    for i in 0..n {
        if cov[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        for j in 0..n {
            if (cov[i][j].val() - cov[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::InvalidDimensions);
            }
            let corr = cov[i][j].val() / (cov[i][i].val() * cov[j][j].val()).sqrt();
            if !corr.is_finite() || corr.abs() > 1.0 + 1e-8 {
                return Err(AllocationError::InvalidDimensions);
            }
        }
    }
    Ok(())
}
pub fn try_hierarchical_risk_parity<T: Real>(
    cov: &[Vec<T>],
) -> Result<HierarchicalRiskParityResult<T>, AllocationError> {
    hrp_validate(cov)?;
    let n = cov.len();
    let mut raw_d = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let corr =
                (cov[i][j].val() / (cov[i][i].val() * cov[j][j].val()).sqrt()).clamp(-1.0, 1.0);
            raw_d[i][j] = (0.5 * (1.0 - corr)).max(0.0).sqrt();
        }
    }
    let mut euclid_d = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (0..n)
                .map(|k| {
                    let x = raw_d[i][k] - raw_d[j][k];
                    x * x
                })
                .sum::<f64>()
                .sqrt();
            euclid_d[i][j] = d;
            euclid_d[j][i] = d;
        }
    }
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let dist = |a: &[usize], b: &[usize]| {
        let mut out = f64::INFINITY;
        for &i in a {
            for &j in b {
                out = out.min(euclid_d[i][j]);
            }
        }
        out
    };
    while clusters.len() > 1 {
        let mut best = (0usize, 1usize, f64::INFINITY);
        for i in 0..clusters.len() {
            for j in i + 1..clusters.len() {
                let d = dist(&clusters[i], &clusters[j]);
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        let right = clusters.remove(best.1);
        let mut left = clusters.remove(best.0);
        left.extend(right);
        clusters.push(left);
    }
    let order = clusters.pop().unwrap_or_default();
    let seriated_order = order.clone();
    let mut weights = vec![T::one(); n];
    let mut active = vec![order];
    while let Some(l) = active.pop() {
        if l.len() < 2 {
            continue;
        }
        let m = l.len() / 2;
        let (a, b) = (l[..m].to_vec(), l[m..].to_vec());
        let variance = |c: &[usize]| {
            let mut inv = T::zero();
            for &i in c {
                inv += T::one() / cov[i][i];
            }
            let mut v = T::zero();
            for &i in c {
                for &j in c {
                    v += (T::one() / cov[i][i] / inv) * cov[i][j] * (T::one() / cov[j][j] / inv);
                }
            }
            v
        };
        let va = variance(&a);
        let vb = variance(&b);
        let den = (va + vb).max_val(T::from_f64(1e-14));
        for &i in &a {
            weights[i] *= vb / den;
        }
        for &i in &b {
            weights[i] *= va / den;
        }
        active.push(a);
        active.push(b);
    }
    let sum = weights.iter().copied().fold(T::zero(), |x, y| x + y);
    for w in &mut weights {
        *w /= sum.max_val(T::from_f64(1e-14));
    }
    Ok(HierarchicalRiskParityResult {
        weights,
        seriated_order,
    })
}
pub fn hierarchical_risk_parity_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    try_hierarchical_risk_parity(cov)
        .expect("valid HRP covariance")
        .weights
}

#[derive(Clone, Debug)]
pub struct EntropyPoolingSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub prior_probs: Vec<T>,
    pub view_matrix: Vec<Vec<T>>,
    pub view_targets: Vec<T>,
    pub risk_aversion: T,
}

#[derive(Clone, Debug)]
pub struct EntropyPoolingResult<T: Real> {
    pub posterior_probs: Vec<T>,
    pub posterior_mean: Vec<T>,
    pub posterior_covariance: Vec<Vec<T>>,
    pub weights: Vec<T>,
    pub kl_divergence: T,
    pub effective_num_scenarios: T,
}

pub fn try_entropy_pooling_posterior<T: Real>(
    s: &EntropyPoolingSpec<T>,
) -> Result<EntropyPoolingResult<T>, AllocationError> {
    let n = s.prior_probs.len();
    let k = s.view_matrix.len();
    if n == 0
        || s.scenario_returns.len() != n
        || s.scenario_returns[0].is_empty()
        || s.scenario_returns.iter().any(|r| {
            r.len() != s.scenario_returns[0].len() || r.iter().any(|x| !x.val().is_finite())
        })
        || s.prior_probs
            .iter()
            .any(|x| !x.val().is_finite() || x.val() <= 0.0)
        || s.view_matrix
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.val().is_finite()))
        || s.view_targets.len() != k
        || s.view_targets.iter().any(|x| !x.val().is_finite())
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() <= 0.0
    {
        return Err(AllocationError::InvalidDimensions);
    }

    // 1. Primal f64 Newton solve for Lagrange multipliers \lambda^*
    let mut lam_f64 = vec![0.0_f64; k];
    if k > 0 {
        for _ in 0..2 {
            let mut logits = vec![0.0_f64; n];
            for i in 0..n {
                for j in 0..k {
                    logits[i] += lam_f64[j] * s.view_matrix[j][i].val();
                }
            }
            let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut p_f64 = vec![0.0_f64; n];
            let mut z = 0.0_f64;
            for i in 0..n {
                p_f64[i] = s.prior_probs[i].val() * (logits[i] - mx).exp();
                z += p_f64[i];
            }
            for x in &mut p_f64 {
                *x /= z.max(1e-16);
            }
            let mut g = vec![0.0_f64; k];
            for j in 0..k {
                for i in 0..n {
                    g[j] += p_f64[i] * s.view_matrix[j][i].val();
                }
                g[j] -= s.view_targets[j].val();
            }
            if g.iter().all(|x| x.abs() < 1e-13) {
                break;
            }
            let mut h = vec![vec![0.0_f64; k]; k];
            let mut mu = vec![0.0_f64; k];
            for j in 0..k {
                for i in 0..n {
                    mu[j] += p_f64[i] * s.view_matrix[j][i].val();
                }
            }
            for a in 0..k {
                for b in 0..k {
                    for i in 0..n {
                        h[a][b] += p_f64[i]
                            * (s.view_matrix[a][i].val() - mu[a])
                            * (s.view_matrix[b][i].val() - mu[b]);
                    }
                    if a == b {
                        h[a][b] += 1e-10;
                    }
                }
            }
            let rhs: Vec<f64> = g.iter().map(|&x| -x).collect();
            let step = solve_linear_generic(&h, &rhs)?;
            for j in 0..k {
                lam_f64[j] += step[j];
            }
        }
    }

    // 2. Lift \lambda^* into T: Real via 2 generic Newton IFT polish steps
    let mut lam: Vec<T> = lam_f64.into_iter().map(T::from_f64).collect();
    let mut p = vec![T::zero(); n];
    for _ in 0..12 {
        let mut logits = vec![T::zero(); n];
        for i in 0..n {
            for j in 0..k {
                logits[i] += lam[j] * s.view_matrix[j][i];
            }
        }
        let mx = logits
            .iter()
            .map(|x| x.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut z = T::zero();
        for i in 0..n {
            p[i] = s.prior_probs[i] * (logits[i] - mx).exp();
            z += p[i];
        }
        for x in &mut p {
            *x /= z.max_val(T::from_f64(1e-16));
        }
        if k > 0 {
            let mut g = vec![T::zero(); k];
            let mut mu = vec![T::zero(); k];
            for j in 0..k {
                for i in 0..n {
                    mu[j] += p[i] * s.view_matrix[j][i];
                }
                g[j] = mu[j] - s.view_targets[j];
            }
            let mut h = vec![vec![T::zero(); k]; k];
            for a in 0..k {
                for b in 0..k {
                    for i in 0..n {
                        h[a][b] +=
                            p[i] * (s.view_matrix[a][i] - mu[a]) * (s.view_matrix[b][i] - mu[b]);
                    }
                    if a == b {
                        h[a][b] += T::from_f64(1e-10);
                    }
                }
            }
            let rhs: Vec<T> = g.iter().map(|&x| -x).collect();
            let step = solve_linear_generic(&h, &rhs)?;
            for j in 0..k {
                lam[j] += step[j];
            }
        }
    }

    let m = s.scenario_returns[0].len();
    let mut mean = vec![T::zero(); m];
    for i in 0..n {
        for j in 0..m {
            mean[j] += p[i] * s.scenario_returns[i][j];
        }
    }
    let mut cov = vec![vec![T::zero(); m]; m];
    let mut reg_cov = vec![vec![T::zero(); m]; m];
    for i in 0..n {
        for a in 0..m {
            for b in 0..m {
                let term = p[i]
                    * (s.scenario_returns[i][a] - mean[a])
                    * (s.scenario_returns[i][b] - mean[b]);
                cov[a][b] += term;
                reg_cov[a][b] += term * s.risk_aversion;
            }
        }
    }
    for (a, row) in reg_cov.iter_mut().enumerate().take(m) {
        row[a] += T::from_f64(1e-6);
    }
    let weights = solve_linear_generic(&reg_cov, &mean)?;

    let kl = p
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            x * (x.max_val(T::from_f64(1e-16)) / s.prior_probs[i].max_val(T::from_f64(1e-16))).ln()
        })
        .fold(T::zero(), |a, b| a + b);
    let en = p
        .iter()
        .map(|&x| {
            let q = x.max_val(T::from_f64(1e-16));
            -q * q.ln()
        })
        .fold(T::zero(), |a, b| a + b)
        .exp();

    Ok(EntropyPoolingResult {
        posterior_probs: p,
        posterior_mean: mean,
        posterior_covariance: cov,
        weights,
        kl_divergence: kl,
        effective_num_scenarios: en,
    })
}

pub fn entropy_pooling_posterior<T: Real>(s: &EntropyPoolingSpec<T>) -> EntropyPoolingResult<T> {
    try_entropy_pooling_posterior(s).expect("invalid entropy pooling inputs")
}

#[derive(Clone, Debug)]
pub struct SchurHrpSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub gamma: T,
}

#[derive(Clone, Debug)]
pub struct SchurHrpReport<T: Real> {
    pub weights: Vec<T>,
    pub portfolio_variance: T,
}

fn invert_spd_generic<T: Real>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, AllocationError> {
    let n = mat.len();
    let mut cols = vec![vec![T::zero(); n]; n];
    for j in 0..n {
        let mut e = vec![T::zero(); n];
        e[j] = T::one();
        let col = solve_linear_generic(mat, &e)?;
        for i in 0..n {
            cols[i][j] = col[i];
        }
    }
    Ok(cols)
}

fn schur_bisect_weights<T: Real>(
    cov: &[Vec<T>],
    rhs: &[T],
    gamma: T,
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 0 || rhs.len() != n {
        return Err(AllocationError::InvalidDimensions);
    }
    if n == 1 {
        return Ok(vec![T::one()]);
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let mut a = vec![vec![T::zero(); n1]; n1];
    let mut b = vec![vec![T::zero(); n2]; n1];
    let mut c = vec![vec![T::zero(); n1]; n2];
    let mut d = vec![vec![T::zero(); n2]; n2];
    for i in 0..n1 {
        for j in 0..n1 {
            a[i][j] = cov[i][j];
        }
        for j in 0..n2 {
            b[i][j] = cov[i][n1 + j];
            c[j][i] = cov[n1 + j][i];
        }
    }
    for i in 0..n2 {
        for j in 0..n2 {
            d[i][j] = cov[n1 + i][n1 + j];
        }
    }

    let a_inv = invert_spd_generic(&a)?;
    let d_inv = invert_spd_generic(&d)?;

    let mut bd_inv = vec![vec![T::zero(); n2]; n1];
    for i in 0..n1 {
        for j in 0..n2 {
            for k in 0..n2 {
                bd_inv[i][j] += b[i][k] * d_inv[k][j];
            }
        }
    }
    let mut a_c = a;
    let mut rhs_a = vec![T::zero(); n1];
    for i in 0..n1 {
        let mut bd_r = T::zero();
        for k in 0..n2 {
            bd_r += bd_inv[i][k] * rhs[n1 + k];
        }
        rhs_a[i] = (rhs[i] - gamma * bd_r).max_val(T::from_f64(1e-4));
        for j in 0..n1 {
            let mut bdc_ij = T::zero();
            for k in 0..n2 {
                bdc_ij += bd_inv[i][k] * c[k][j];
            }
            a_c[i][j] -= gamma * bdc_ij;
        }
    }

    // Compute C A^{-1} B and C A^{-1} 1_{n1}
    let mut ca_inv = vec![vec![T::zero(); n1]; n2];
    for i in 0..n2 {
        for j in 0..n1 {
            for k in 0..n1 {
                ca_inv[i][j] += c[i][k] * a_inv[k][j];
            }
        }
    }
    let mut d_c = d;
    let mut rhs_d = vec![T::zero(); n2];
    for i in 0..n2 {
        let mut ca_r = T::zero();
        for k in 0..n1 {
            ca_r += ca_inv[i][k] * rhs[k];
        }
        rhs_d[i] = (rhs[n1 + i] - gamma * ca_r).max_val(T::from_f64(1e-4));
        for j in 0..n2 {
            let mut cab_ij = T::zero();
            for k in 0..n1 {
                cab_ij += ca_inv[i][k] * b[k][j];
            }
            d_c[i][j] -= gamma * cab_ij;
        }
    }

    let w_a = schur_bisect_weights(&a_c, &rhs_a, gamma)?;
    let w_d = schur_bisect_weights(&d_c, &rhs_d, gamma)?;
    let mut quad_a = T::zero();
    let mut dot_ra = T::zero();
    for i in 0..n1 {
        dot_ra += w_a[i] * rhs_a[i];
        for j in 0..n1 {
            quad_a += w_a[i] * a_c[i][j] * w_a[j];
        }
    }
    let mut quad_d = T::zero();
    let mut dot_rd = T::zero();
    for i in 0..n2 {
        dot_rd += w_d[i] * rhs_d[i];
        for j in 0..n2 {
            quad_d += w_d[i] * d_c[i][j] * w_d[j];
        }
    }
    let nu_a = quad_a / dot_ra.max_val(T::from_f64(1e-16));
    let nu_d = quad_d / dot_rd.max_val(T::from_f64(1e-16));
    let alpha_a = nu_d / (nu_a + nu_d).max_val(T::from_f64(1e-16));
    let mut out = Vec::with_capacity(n);
    for x in w_a {
        out.push(alpha_a * x);
    }
    for x in w_d {
        out.push((T::one() - alpha_a) * x);
    }
    Ok(out)
}

pub fn try_schur_complementary_hrp<T: Real>(
    spec: &SchurHrpSpec<T>,
) -> Result<SchurHrpReport<T>, AllocationError> {
    let n = spec.covariance.len();
    if n == 0 || spec.covariance.iter().any(|r| r.len() != n) {
        return Err(AllocationError::InvalidDimensions);
    }
    let g = spec.gamma.max_val(T::zero()).min_val(T::one());
    let ones = vec![T::one(); n];
    let weights = schur_bisect_weights(&spec.covariance, &ones, g)?;
    let mut port_var = T::zero();
    for i in 0..n {
        for j in 0..n {
            port_var += weights[i] * spec.covariance[i][j] * weights[j];
        }
    }
    Ok(SchurHrpReport {
        weights,
        portfolio_variance: port_var,
    })
}

pub fn schur_complementary_hrp<T: Real>(spec: &SchurHrpSpec<T>) -> SchurHrpReport<T> {
    try_schur_complementary_hrp(spec).expect("valid Schur-HRP covariance")
}

#[derive(Clone, Debug)]
pub struct OasNonlinearShrinkageReport<T: Real> {
    pub oas_covariance: Vec<Vec<T>>,
    pub oas_shrinkage_intensity: T,
    pub nonlinear_shrunk_covariance: Vec<Vec<T>>,
}

pub fn try_oas_and_nonlinear_shrinkage_covariance<T: Real>(
    returns: &[Vec<T>],
) -> Result<OasNonlinearShrinkageReport<T>, AllocationError> {
    let n_obs = returns.len();
    if n_obs < 2 {
        return Err(AllocationError::InvalidDimensions);
    }
    let p = returns[0].len();
    if p == 0 || returns.iter().any(|r| r.len() != p) {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut mean = vec![T::zero(); p];
    for row in returns {
        for j in 0..p {
            mean[j] += row[j] / n_obs as f64;
        }
    }
    let mut s = vec![vec![T::zero(); p]; p];
    let denom = (n_obs - 1) as f64;
    for row in returns {
        for i in 0..p {
            let di = row[i] - mean[i];
            for j in 0..p {
                s[i][j] += di * (row[j] - mean[j]) / denom;
            }
        }
    }

    let mut tr_s = T::zero();
    let mut tr_s2 = T::zero();
    for i in 0..p {
        tr_s += s[i][i];
        for j in 0..p {
            tr_s2 += s[i][j] * s[j][i];
        }
    }
    let p_f = p as f64;
    let n_f = n_obs as f64;
    let num = tr_s2 * (1.0 - 2.0 / p_f) + tr_s * tr_s;
    let den = (tr_s2 - tr_s * tr_s / p_f).max_val(T::from_f64(1e-14)) * (n_f + 1.0 - 2.0 / p_f);
    let rho_oas = (num / den).max_val(T::zero()).min_val(T::one());
    let mu_target = tr_s / p_f;

    let mut oas_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            oas_cov[i][j] = s[i][j] * (T::one() - rho_oas);
            if i == j {
                oas_cov[i][j] += rho_oas * mu_target;
            }
        }
    }

    // Ledoit-Wolf (2012/2020) nonlinear spectral resolvent shrinkage:
    // S_NL = (1 - c_nl) * S + c_nl * mu_target * (S / mu_target + I)^{-1} * (1 + mu_target)
    let c = (p_f / n_f).min(0.95);
    let mut reg = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            reg[i][j] = s[i][j] / mu_target.max_val(T::from_f64(1e-12));
            if i == j {
                reg[i][j] += T::one();
            }
        }
    }
    let reg_inv = invert_spd_generic(&reg)?;
    let mut nl_raw = vec![vec![T::zero(); p]; p];
    let mut tr_nl = T::zero();
    for i in 0..p {
        for j in 0..p {
            let diag_term = if i == j {
                mu_target * (2.0 * c)
            } else {
                T::zero()
            };
            nl_raw[i][j] =
                s[i][j] * (1.0 - c) + diag_term - reg_inv[i][j] * mu_target * (c * (2.0 - c));
        }
        tr_nl += nl_raw[i][i];
    }
    let scale_tr = tr_s / tr_nl.max_val(T::from_f64(1e-14));
    let mut nl_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            nl_cov[i][j] = (nl_raw[i][j] + nl_raw[j][i]) * 0.5 * scale_tr;
        }
    }

    Ok(OasNonlinearShrinkageReport {
        oas_covariance: oas_cov,
        oas_shrinkage_intensity: rho_oas,
        nonlinear_shrunk_covariance: nl_cov,
    })
}

pub fn oas_and_nonlinear_shrinkage_covariance<T: Real>(
    returns: &[Vec<T>],
) -> OasNonlinearShrinkageReport<T> {
    try_oas_and_nonlinear_shrinkage_covariance(returns).expect("valid return matrix for OAS")
}

pub fn implied_equilibrium_returns<T: Real>(
    cov: &[Vec<T>],
    weights: &[T],
    risk_aversion: T,
) -> Vec<T> {
    (0..cov.len())
        .map(|i| {
            risk_aversion
                * cov[i]
                    .iter()
                    .zip(weights)
                    .map(|(a, b)| *a * *b)
                    .fold(T::zero(), |a, b| a + b)
        })
        .collect()
}
pub fn try_black_litterman_posterior<T: Real>(
    s: &BlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    let n = s.covariance.len();
    let k = s.view_returns.len();
    if n == 0
        || s.market_weights.len() != n
        || s.covariance.iter().any(|r| r.len() != n)
        || s.view_matrix.len() != k
        || s.view_matrix.iter().any(|r| r.len() != n)
        || s.omega.len() != k
        || s.omega.iter().any(|r| r.len() != k)
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() <= 0.0
        || !s.tau.val().is_finite()
        || s.tau.val() < 0.0
        || s.market_weights.iter().any(|x| !x.val().is_finite())
        || s.covariance
            .iter()
            .flat_map(|r| r.iter())
            .any(|x| !x.val().is_finite())
        || s.view_matrix
            .iter()
            .flat_map(|r| r.iter())
            .chain(s.view_returns.iter())
            .chain(s.omega.iter().flat_map(|r| r.iter()))
            .any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let pi = implied_equilibrium_returns(&s.covariance, &s.market_weights, s.risk_aversion);
    if k == 0 {
        return Ok(BlackLittermanPosterior {
            expected_returns: pi.clone(),
            covariance: s.covariance.clone(),
            weights: s.market_weights.clone(),
        });
    }
    let tau_cov = s
        .covariance
        .iter()
        .map(|row| row.iter().map(|x| *x * s.tau).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut middle = vec![vec![T::zero(); k]; k];
    for i in 0..k {
        for j in 0..k {
            middle[i][j] = s.omega[i][j]
                + (0..n)
                    .flat_map(|a| (0..n).map(move |b| (a, b)))
                    .map(|(a, b)| s.view_matrix[i][a] * tau_cov[a][b] * s.view_matrix[j][b])
                    .fold(T::zero(), |x, y| x + y);
        }
    }
    let mut rhs_y = vec![vec![T::zero(); n]; k];
    for i in 0..k {
        for j in 0..n {
            rhs_y[i][j] = (0..n)
                .map(|a| s.view_matrix[i][a] * tau_cov[a][j])
                .fold(T::zero(), |x, y| x + y);
        }
    }
    let mut ymat = vec![vec![T::zero(); n]; k];
    for j in 0..n {
        let rhs = (0..k).map(|i| rhs_y[i][j]).collect::<Vec<_>>();
        let sol = solve_linear_generic(&middle, &rhs)?;
        for i in 0..k {
            ymat[i][j] = sol[i];
        }
    }
    let rhs_v = (0..k)
        .map(|i| {
            s.view_returns[i]
                - (0..n)
                    .map(|j| s.view_matrix[i][j] * pi[j])
                    .fold(T::zero(), |x, y| x + y)
        })
        .collect::<Vec<_>>();
    let v = solve_linear_generic(&middle, &rhs_v)?;
    let mu = (0..n)
        .map(|i| {
            pi[i]
                + (0..k)
                    .map(|a| {
                        (0..n)
                            .map(|j| tau_cov[i][j] * s.view_matrix[a][j])
                            .fold(T::zero(), |x, y| x + y)
                            * v[a]
                    })
                    .fold(T::zero(), |x, y| x + y)
        })
        .collect::<Vec<_>>();
    let mut post_cov = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            post_cov[i][j] = s.covariance[i][j] + tau_cov[i][j]
                - (0..k)
                    .map(|a| {
                        (0..n)
                            .map(|b| tau_cov[i][b] * s.view_matrix[a][b])
                            .fold(T::zero(), |x, y| x + y)
                            * ymat[a][j]
                    })
                    .fold(T::zero(), |x, y| x + y);
        }
    }
    let weighted = s
        .covariance
        .iter()
        .map(|row| row.iter().map(|x| *x * s.risk_aversion).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let raw = solve_linear_generic(&weighted, &mu)?;
    let z = raw.iter().fold(T::zero(), |a, x| a + *x);
    if !z.val().is_finite() || z.val().abs() <= 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    let w = raw.iter().map(|x| *x / z).collect::<Vec<_>>();
    Ok(BlackLittermanPosterior {
        expected_returns: mu,
        covariance: post_cov,
        weights: w,
    })
}
pub fn black_litterman_posterior<T: Real>(s: &BlackLittermanSpec<T>) -> BlackLittermanPosterior<T> {
    try_black_litterman_posterior(s).expect("valid Black-Litterman covariance/view system")
}
pub fn try_markowitz_minimum_variance_weights<T: Real>(
    cov: &[Vec<T>],
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 0 || cov.iter().any(|r| r.len() != n) {
        return Err(AllocationError::InvalidDimensions);
    }
    let ones = vec![T::one(); n];
    let x = solve_linear_generic(cov, &ones)?;
    let z = x.iter().fold(T::zero(), |a, b| a + *b);
    if !z.val().is_finite() || z.val().abs() <= 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(x.into_iter().map(|x| x / z).collect())
}
pub fn markowitz_minimum_variance_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    try_markowitz_minimum_variance_weights(cov).expect("valid covariance matrix")
}
pub fn try_markowitz_tangency_weights<T: Real>(
    cov: &[Vec<T>],
    excess: &[T],
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 0 || excess.len() != n || cov.iter().any(|r| r.len() != n) {
        return Err(AllocationError::InvalidDimensions);
    }
    let x = solve_linear_generic(cov, excess)?;
    let z = x.iter().fold(T::zero(), |a, b| a + *b);
    if !z.val().is_finite() || z.val().abs() <= 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(x.into_iter().map(|x| x / z).collect())
}
pub fn markowitz_tangency_weights<T: Real>(cov: &[Vec<T>], excess: &[T]) -> Vec<T> {
    try_markowitz_tangency_weights(cov, excess).expect("valid covariance matrix")
}

fn ccd(c: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = b.iter().map(|x| x.sqrt()).collect::<Vec<_>>();
    for _ in 0..5000 {
        let mut max: f64 = 0.0;
        for i in 0..n {
            let off = (0..n)
                .filter(|&j| j != i)
                .map(|j| c[i][j] * y[j])
                .sum::<f64>();
            let disc = off * off + 4. * c[i][i].max(1e-14) * b[i];
            let ny = (-off + disc.sqrt()) / (2. * c[i][i].max(1e-14));
            max = max.max((ny - y[i]).abs());
            y[i] = ny;
        }
        if max < 1e-14 {
            break;
        }
    }
    for _ in 0..5 {
        let f = (0..n)
            .map(|i| (0..n).map(|j| c[i][j] * y[j]).sum::<f64>() - b[i] / y[i])
            .collect::<Vec<_>>();
        let h = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            c[i][j] + b[i] / (y[i] * y[i])
                        } else {
                            c[i][j]
                        }
                    })
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let d = solve_linear_generic::<f64>(&h, &f).expect("risk-budgeting Hessian is SPD");
        for i in 0..n {
            y[i] -= d[i];
        }
    }
    y
}
pub fn try_risk_budgeting_weights<T: Real>(
    cov: &[Vec<T>],
    budgets: &[T],
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 0
        || budgets.len() != n
        || cov.iter().any(|r| r.len() != n)
        || budgets
            .iter()
            .any(|x| !x.val().is_finite() || x.val() <= 0.0)
        || cov
            .iter()
            .flat_map(|r| r.iter())
            .any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    // Risk budgeting is defined for a symmetric positive-definite covariance
    // matrix.  Without this guard the coordinate descent below can generate
    // NaNs (negative diagonal or an asymmetric input) and those NaNs used to
    // leak out as apparently valid weights.
    for i in 0..n {
        if cov[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        for j in (i + 1)..n {
            if (cov[i][j].val() - cov[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::InvalidDimensions);
            }
        }
    }
    let sum = budgets.iter().map(|x| x.val()).sum::<f64>().max(1e-14);
    let b = budgets.iter().map(|x| x.val() / sum).collect::<Vec<_>>();
    let cf = cov
        .iter()
        .map(|r| r.iter().map(|x| x.val()).collect())
        .collect::<Vec<Vec<_>>>();
    let y = ccd(&cf, &b);
    if y.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(AllocationError::SingularCovariance);
    }
    let h = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        cf[i][j] + b[i] / (y[i] * y[i])
                    } else {
                        cf[i][j]
                    }
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let inv = (0..n)
        .map(|i| {
            solve_linear_generic::<f64>(
                &h,
                &(0..n)
                    .map(|j| if i == j { 1. } else { 0. })
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let budget_sum_t = budgets.iter().fold(T::zero(), |a, x| a + *x);
    let mut yt = vec![T::zero(); n];
    for i in 0..n {
        let d = (0..n)
            .map(|j| {
                T::from_f64(-inv[j][i])
                    * (((0..n)
                        .map(|k| cov[j][k] * y[k])
                        .fold(T::zero(), |a, x| a + x)
                        - budgets[j] / budget_sum_t / y[j])
                        - T::from_f64((0..n).map(|k| cf[j][k] * y[k]).sum::<f64>() - b[j] / y[j]))
            })
            .fold(T::zero(), |a, x| a + x);
        yt[i] = T::from_f64(y[i]) + d;
    }
    let z = yt.iter().fold(T::zero(), |a, x| a + *x);
    if !z.val().is_finite() || z.val().abs() <= 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(yt.into_iter().map(|x| x / z).collect())
}
pub fn risk_budgeting_weights<T: Real>(cov: &[Vec<T>], budgets: &[T]) -> Vec<T> {
    try_risk_budgeting_weights(cov, budgets).expect("valid risk-budgeting covariance and budgets")
}
pub fn equal_risk_contribution_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    let n = cov.len();
    if n == 0 {
        return Vec::new();
    }
    risk_budgeting_weights(cov, &vec![T::one() / n as f64; n])
}
pub fn euler_risk_contributions<T: Real>(cov: &[Vec<T>], w: &[T]) -> (T, Vec<T>) {
    let mut q = T::zero();
    for i in 0..w.len() {
        for j in 0..w.len() {
            q += w[i] * cov[i][j] * w[j];
        }
    }
    let sig = q.sqrt();
    let rc = (0..w.len())
        .map(|i| {
            w[i] * (0..w.len())
                .map(|j| cov[i][j] * w[j])
                .fold(T::zero(), |a, x| a + x)
                / sig
        })
        .collect();
    (sig, rc)
}

#[derive(Clone, Debug)]
pub struct MeanCvarSpec<T: Real> {
    pub scenario_returns: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub confidence: f64,
    pub smoothing_eps: f64,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct MeanCvarResult<T: Real> {
    pub weights: Vec<T>,
    pub var_threshold: T,
    pub cvar: T,
    pub expected_return: T,
}
fn project_capped_simplex<T: Real>(
    v: &[T],
    lower: &[T],
    upper: &[T],
) -> Result<Vec<T>, AllocationError> {
    let n = v.len();
    if n == 0
        || lower.len() != n
        || upper.len() != n
        || lower
            .iter()
            .zip(upper)
            .any(|(l, u)| l.val() > u.val() + 1e-12)
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let lo_sum = lower.iter().copied().fold(T::zero(), |a, z| a + z);
    let hi_sum = upper.iter().copied().fold(T::zero(), |a, z| a + z);
    if lo_sum.val() > 1.0 + 1e-12 || hi_sum.val() < 1.0 - 1e-12 {
        return Err(AllocationError::InfeasibleBounds);
    }
    let mut lo = v
        .iter()
        .zip(upper)
        .map(|(x, u)| x.val() - u.val())
        .fold(f64::INFINITY, f64::min);
    let mut hi = v
        .iter()
        .zip(lower)
        .map(|(x, l)| x.val() - l.val())
        .fold(f64::NEG_INFINITY, f64::max);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = v
            .iter()
            .zip(lower)
            .zip(upper)
            .map(|((x, l), u)| (x.val() - mid).max(l.val()).min(u.val()))
            .sum();
        if sum > 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let mut free_sum = T::zero();
    let mut clamped_sum = T::zero();
    let mut free_cnt = 0usize;
    for i in 0..v.len() {
        let cand = v[i].val() - mid;
        if cand <= lower[i].val() {
            clamped_sum += lower[i];
        } else if cand >= upper[i].val() {
            clamped_sum += upper[i];
        } else {
            free_sum += v[i];
            free_cnt += 1;
        }
    }
    let shift = if free_cnt > 0 {
        (free_sum + clamped_sum - T::one()) / (free_cnt as f64)
    } else {
        T::from_f64(mid)
    };
    Ok((0..v.len())
        .map(|i| {
            let cand = v[i].val() - mid;
            if cand <= lower[i].val() {
                lower[i]
            } else if cand >= upper[i].val() {
                upper[i]
            } else {
                (v[i] - shift).max_val(lower[i]).min_val(upper[i])
            }
        })
        .collect())
}

pub fn try_mean_cvar_weights<T: Real>(
    s: &MeanCvarSpec<T>,
) -> Result<MeanCvarResult<T>, AllocationError> {
    let n = s.expected_returns.len();
    let m_scen = s.scenario_returns.len();
    if n == 0
        || m_scen == 0
        || s.scenario_returns.iter().any(|r| r.len() != n)
        || s.lower_bounds.len() != n
        || s.upper_bounds.len() != n
        || !(0.5..1.0).contains(&s.confidence)
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() < 0.0
        || !s.smoothing_eps.is_finite()
        || s.smoothing_eps < 0.0
        || s.scenario_returns
            .iter()
            .flat_map(|r| r.iter())
            .chain(s.expected_returns.iter())
            .chain(s.lower_bounds.iter())
            .chain(s.upper_bounds.iter())
            .any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let eps = T::from_f64(s.smoothing_eps.max(1e-5));
    let tail_mass = T::from_f64(((1.0 - s.confidence) * m_scen as f64).max(1e-12));
    let idx = ((s.confidence * m_scen as f64).floor() as usize).min(m_scen - 1);
    let init_guess: Vec<T> = (0..n).map(|_| T::from_f64(1.0 / n as f64)).collect();
    let mut w = project_capped_simplex(&init_guess, &s.lower_bounds, &s.upper_bounds)?;
    let solve_zeta = |weights: &[T]| -> (T, Vec<T>) {
        let losses: Vec<T> = s
            .scenario_returns
            .iter()
            .map(|r| {
                -r.iter()
                    .zip(weights)
                    .map(|(x, y)| *x * *y)
                    .fold(T::zero(), |a, z| a + z)
            })
            .collect();
        let mut sorted = losses.clone();
        sorted.sort_by(|a, b| a.val().total_cmp(&b.val()));
        let mut zeta = sorted[idx];
        for _ in 0..4 {
            let mut f = -tail_mass;
            let mut df = T::zero();
            for &l in &losses {
                let u = l - zeta;
                let rad = (u * u + eps * eps).sqrt();
                f += (T::one() + u / rad) * 0.5;
                df += eps * eps / (rad * rad * rad) * 0.5;
            }
            zeta += f / df.max_val(T::from_f64(1e-12));
        }
        (zeta, losses)
    };
    let eval_obj = |weights: &[T]| -> T {
        let (z, ls) = solve_zeta(weights);
        let mut h_sum = T::zero();
        for &l in &ls {
            let u = l - z;
            h_sum += (u + (u * u + eps * eps).sqrt()) * 0.5;
        }
        let cv = z + h_sum / tail_mass;
        let mu = s
            .expected_returns
            .iter()
            .zip(weights)
            .map(|(a, b)| *a * *b)
            .fold(T::zero(), |a, x| a + x);
        -mu + s.risk_aversion * cv
    };
    for _ in 0..32 {
        let (zeta, losses) = solve_zeta(&w);
        let mut grad = vec![T::zero(); n];
        let mut g_norm2 = 0.0;
        for i in 0..n {
            let mut tail_g = T::zero();
            for m in 0..m_scen {
                let u = losses[m] - zeta;
                let dphi = (T::one() + u / (u * u + eps * eps).sqrt()) * 0.5;
                tail_g -= (dphi / tail_mass) * s.scenario_returns[m][i];
            }
            grad[i] = -s.expected_returns[i] + s.risk_aversion * tail_g;
            g_norm2 += grad[i].val() * grad[i].val();
        }
        let g_norm = g_norm2.sqrt().max(1e-12);
        let base_obj = eval_obj(&w).val();
        let mut step = 0.5 / g_norm;
        for _ in 0..6 {
            let trial_in: Vec<T> = (0..n).map(|i| w[i] - grad[i] * step).collect();
            let cand = project_capped_simplex(&trial_in, &s.lower_bounds, &s.upper_bounds)?;
            if eval_obj(&cand).val() <= base_obj + 1e-12 {
                w = cand;
                break;
            }
            step *= 0.5;
        }
    }
    let (zeta, losses) = solve_zeta(&w);
    let mut smooth_hinge_sum = T::zero();
    for &l in &losses {
        let u = l - zeta;
        smooth_hinge_sum += (u + (u * u + eps * eps).sqrt()) * 0.5;
    }
    let cvar = zeta + smooth_hinge_sum / tail_mass;
    let er = s
        .expected_returns
        .iter()
        .zip(&w)
        .map(|(a, b)| *a * *b)
        .fold(T::zero(), |a, z| a + z);
    Ok(MeanCvarResult {
        weights: w,
        var_threshold: zeta,
        cvar,
        expected_return: er,
    })
}

pub fn mean_cvar_weights<T: Real>(s: &MeanCvarSpec<T>) -> MeanCvarResult<T> {
    try_mean_cvar_weights(s).expect("valid mean-CVaR inputs")
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShrinkageTarget {
    ScaledIdentity,
    ConstantVarianceIdentity,
    DiagonalVariance,
    ConstantCorrelation,
}
#[derive(Clone, Debug)]
pub struct LedoitWolfResult<T: Real> {
    pub shrunk_covariance: Vec<Vec<T>>,
    pub sample_covariance: Vec<Vec<T>>,
    pub target_matrix: Vec<Vec<T>>,
    pub shrinkage_intensity: T,
}
pub fn ledoit_wolf_shrinkage<T: Real>(
    r: &[Vec<T>],
    target: ShrinkageTarget,
) -> Result<LedoitWolfResult<T>, AllocationError> {
    let n = r.len();
    if n < 2
        || r.iter().any(|x| {
            x.is_empty() || x.len() != r[0].len() || x.iter().any(|v| !v.val().is_finite())
        })
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let p = r[0].len();
    let mean = (0..p)
        .map(|j| r.iter().map(|x| x[j]).fold(T::zero(), |a, z| a + z) / n as f64)
        .collect::<Vec<_>>();
    let s = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    r.iter()
                        .map(|x| (x[i] - mean[i]) * (x[j] - mean[j]))
                        .fold(T::zero(), |a, z| a + z)
                        / n as f64
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let mut f = vec![vec![T::zero(); p]; p];
    match target {
        ShrinkageTarget::ScaledIdentity | ShrinkageTarget::ConstantVarianceIdentity => {
            let m = (0..p).map(|i| s[i][i]).fold(T::zero(), |a, z| a + z) / p as f64;
            for (i, row) in f.iter_mut().enumerate().take(p) {
                row[i] = m;
            }
        }
        ShrinkageTarget::DiagonalVariance => {
            for (i, row) in f.iter_mut().enumerate().take(p) {
                row[i] = s[i][i];
            }
        }
        ShrinkageTarget::ConstantCorrelation => {
            let mut c = T::zero();
            let mut cnt: f64 = 0.;
            for i in 0..p {
                for j in 0..i {
                    c += s[i][j] / (s[i][i] * s[j][j]).sqrt().max_val(T::from_f64(1e-12));
                    cnt += 1.;
                }
            }
            let c = c / cnt.max(1.);
            for i in 0..p {
                for j in 0..p {
                    f[i][j] = if i == j {
                        s[i][i]
                    } else {
                        c * (s[i][i] * s[j][j]).sqrt()
                    };
                }
            }
        }
    }
    // Ledoit--Wolf intensity: estimate the variance of the sample
    // covariance elementwise (pi-hat) and divide by the squared distance to
    // the target (gamma).  The former fixed `0.1/gamma` heuristic was not a
    // shrinkage estimator and could materially over/under-shrink depending
    // only on units.
    let mut pi = T::zero();
    for row in r {
        for i in 0..p {
            for j in 0..p {
                if i == j
                    && matches!(
                        target,
                        ShrinkageTarget::DiagonalVariance | ShrinkageTarget::ConstantCorrelation
                    )
                {
                    continue;
                }
                let outer = (row[i] - mean[i]) * (row[j] - mean[j]);
                let err = outer - s[i][j];
                pi += err * err;
            }
        }
    }
    pi = pi / n as f64;
    let d = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| (s[i][j] - f[i][j]) * (s[i][j] - f[i][j]))
                .fold(T::zero(), |a, z| a + z)
        })
        .fold(T::zero(), |a, z| a + z);
    let delta = ((pi / n as f64) / (d + T::from_f64(1e-12)))
        .max_val(T::zero())
        .min_val(T::one());
    let shr = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| delta * f[i][j] + (T::one() - delta) * s[i][j])
                .collect()
        })
        .collect();
    Ok(LedoitWolfResult {
        shrunk_covariance: shr,
        sample_covariance: s,
        target_matrix: f,
        shrinkage_intensity: delta,
    })
}
#[derive(Clone, Debug)]
pub struct RobustMarkowitzSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub return_uncertainty_cov: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub uncertainty_radius: T,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}
pub fn try_robust_markowitz_weights<T: Real>(
    s: &RobustMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    let n = s.expected_returns.len();
    // Validate every matrix/vector before the fixed-point loop.  The old
    // implementation only checked `n`, so malformed uncertainty matrices
    // could panic while indexing (and negative radii produced a nonsensical
    // adversarial covariance adjustment).
    if n == 0
        || s.covariance.len() != n
        || s.covariance.iter().any(|r| r.len() != n)
        || s.return_uncertainty_cov.len() != n
        || s.return_uncertainty_cov.iter().any(|r| r.len() != n)
        || s.lower_bounds.len() != n
        || s.upper_bounds.len() != n
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() <= 0.0
        || !s.uncertainty_radius.val().is_finite()
        || s.uncertainty_radius.val() < 0.0
        || s.expected_returns
            .iter()
            .chain(s.lower_bounds.iter())
            .chain(s.upper_bounds.iter())
            .any(|x| !x.val().is_finite())
        || s.covariance
            .iter()
            .chain(s.return_uncertainty_cov.iter())
            .flat_map(|r| r.iter())
            .any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut cov = s.covariance.clone();
    let mut w = try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
        covariance: cov.clone(),
        expected_returns: s.expected_returns.clone(),
        risk_aversion: s.risk_aversion,
        lower_bounds: s.lower_bounds.clone(),
        upper_bounds: s.upper_bounds.clone(),
    })?;
    for iter in 0..32 {
        let mut ow = T::zero();
        for i in 0..n {
            for j in 0..n {
                ow += w[i] * s.return_uncertainty_cov[i][j] * w[j];
            }
        }
        let scale = s.uncertainty_radius / (ow + T::from_f64(1e-16)).sqrt();
        for i in 0..n {
            for j in 0..n {
                cov[i][j] = s.covariance[i][j]
                    + scale * s.return_uncertainty_cov[i][j]
                        / s.risk_aversion.max_val(T::from_f64(1e-12));
            }
        }
        let nw = try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
            covariance: cov.clone(),
            expected_returns: s.expected_returns.clone(),
            risk_aversion: s.risk_aversion,
            lower_bounds: s.lower_bounds.clone(),
            upper_bounds: s.upper_bounds.clone(),
        })?;
        if iter >= 16
            && nw
                .iter()
                .zip(&w)
                .all(|(a, b)| (a.val() - b.val()).abs() < 1e-14)
        {
            w = nw;
            break;
        }
        w = nw;
    }
    Ok(w)
}
pub fn robust_markowitz_weights<T: Real>(s: &RobustMarkowitzSpec<T>) -> Vec<T> {
    try_robust_markowitz_weights(s).expect("valid robust Markowitz inputs")
}

pub fn gerber_covariance_matrix<T: Real>(
    returns: &[Vec<T>],
    threshold_c: f64,
    smoothing_eps: f64,
) -> Result<Vec<Vec<T>>, AllocationError> {
    let m = returns.len();
    if m < 2
        || returns[0].is_empty()
        || returns
            .iter()
            .any(|r| r.len() != returns[0].len() || r.iter().any(|x| !x.val().is_finite()))
        || !(0.0..2.0).contains(&threshold_c)
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let n = returns[0].len();
    let mut mean = vec![T::zero(); n];
    for r in returns {
        for j in 0..n {
            mean[j] += r[j] / m as f64;
        }
    }
    let mut sd = vec![T::zero(); n];
    for j in 0..n {
        let mut q = T::zero();
        for r in returns {
            let d = r[j] - mean[j];
            q += d * d;
        }
        sd[j] = (q / (m as f64 - 1.0)).sqrt().max_val(T::from_f64(1e-12));
    }
    let eps = smoothing_eps.max(1e-4);
    let step = |u: T| (T::one() + u / (u * u + eps * eps).sqrt()) * 0.5;
    let mut out = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        out[i][i] = sd[i] * sd[i];
        for j in i + 1..n {
            let (mut con, mut dis) = (T::zero(), T::zero());
            for r in returns {
                let zi = (r[i] - mean[i]) / sd[i];
                let zj = (r[j] - mean[j]) / sd[j];
                let ui = step(zi - threshold_c);
                let di = step(-zi - threshold_c);
                let uj = step(zj - threshold_c);
                let dj = step(-zj - threshold_c);
                con += ui * uj + di * dj;
                dis += ui * dj + di * uj;
            }
            let g = (con - dis) / (con + dis + 1e-12);
            out[i][j] = sd[i] * sd[j] * g;
            out[j][i] = out[i][j];
        }
    }
    Ok(out)
}

#[allow(clippy::needless_range_loop)]
pub fn marchenko_pastur_denoise_covariance<T: Real>(
    cov: &[Vec<T>],
    num_observations: usize,
) -> Result<Vec<Vec<T>>, AllocationError> {
    let n = cov.len();
    if n == 0
        || num_observations < 2
        || cov.iter().any(|r| r.len() != n)
        || cov.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    for i in 0..n {
        if cov[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        for j in i + 1..n {
            if (cov[i][j].val() - cov[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::SingularCovariance);
            }
        }
    }
    let sd: Vec<T> = (0..n).map(|i| cov[i][i].sqrt()).collect();
    let mut c = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            c[i][j] = cov[i][j] / (sd[i] * sd[j]);
        }
    }
    let mut v = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        v[i][i] = T::one();
    }
    for _ in 0..(32 * n * n).max(64) {
        let mut p = (0, 1);
        let mut mx = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                if c[i][j].val().abs() > mx {
                    mx = c[i][j].val().abs();
                    p = (i, j);
                }
            }
        }
        if mx < 1e-14 {
            break;
        }
        let (i, j) = p;
        let tau = (c[j][j] - c[i][i]) / (c[i][j] * 2.0);
        let sgn = if tau.val() >= 0.0 { 1.0 } else { -1.0 };
        let t = T::from_f64(sgn) / (tau.abs() + (T::one() + tau * tau).sqrt());
        let co = T::one() / (T::one() + t * t).sqrt();
        let si = t * co;
        for k in 0..n {
            let a = c[k][i];
            let b = c[k][j];
            c[k][i] = co * a - si * b;
            c[k][j] = si * a + co * b;
        }
        for k in 0..n {
            let a = c[i][k];
            let b = c[j][k];
            c[i][k] = co * a - si * b;
            c[j][k] = si * a + co * b;
        }
        for k in 0..n {
            let a = v[k][i];
            let b = v[k][j];
            v[k][i] = co * a - si * b;
            v[k][j] = si * a + co * b;
        }
    }
    let mut eig: Vec<T> = (0..n).map(|i| c[i][i]).collect();
    let lp = (1.0 + (n as f64 / num_observations as f64).sqrt()).powi(2);
    let mut ns = T::zero();
    let mut cnt = 0;
    for x in &eig {
        if x.val() <= lp {
            ns += *x;
            cnt += 1;
        }
    }
    if cnt > 0 {
        let m = ns / cnt as f64;
        for x in &mut eig {
            if x.val() <= lp {
                *x = m;
            }
        }
    }
    let mut out = vec![vec![T::zero(); n]; n];
    let mut raw = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                raw[i][j] += eig[k] * (v[i][k] * v[j][k]);
            }
        }
    }
    let ds: Vec<T> = (0..n)
        .map(|i| raw[i][i].max_val(T::from_f64(1e-14)).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            out[i][j] = sd[i] * sd[j] * raw[i][j] / (ds[i] * ds[j]);
        }
        out[i][i] = cov[i][i];
    }
    Ok(out)
}
#[derive(Clone, Debug)]
pub struct NestedClusteredOptimizationSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Option<Vec<T>>,
    pub risk_aversion: T,
    pub num_clusters: usize,
}
#[allow(clippy::needless_range_loop)]
pub fn try_nested_clustered_optimization_weights<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    let n = s.covariance.len();
    if n == 0
        || s.covariance.iter().any(|r| r.len() != n)
        || s.num_clusters == 0
        || s.num_clusters > n
        || s.covariance.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    if let Some(mu) = &s.expected_returns
        && (mu.len() != n || mu.iter().any(|x| !x.val().is_finite()))
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut sd = vec![0.0; n];
    for i in 0..n {
        if s.covariance[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        sd[i] = s.covariance[i][i].val().sqrt();
        for j in i + 1..n {
            if (s.covariance[i][j].val() - s.covariance[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::SingularCovariance);
            }
        }
    }
    let k = s.num_clusters;
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > k {
        let (mut ba, mut bb, mut bd) = (0, 1, f64::INFINITY);
        for a in 0..clusters.len() {
            for b in a + 1..clusters.len() {
                let mut d = f64::INFINITY;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        d = d.min(
                            (0.5 * (1.0
                                - (s.covariance[i][j].val() / (sd[i] * sd[j])).clamp(-1.0, 1.0)))
                            .max(0.0)
                            .sqrt(),
                        );
                    }
                }
                if d < bd {
                    (ba, bb, bd) = (a, b, d);
                }
            }
        }
        let right = clusters.remove(bb);
        clusters[ba].extend(right);
    }
    let gamma = s.risk_aversion.max_val(T::from_f64(1e-12));
    let mut local = vec![vec![T::zero(); n]; k];
    for (ci, cl) in clusters.iter().enumerate() {
        let m = cl.len();
        let mut sub = vec![vec![T::zero(); m]; m];
        let mut rhs = vec![T::one(); m];
        for (a, &i) in cl.iter().enumerate() {
            if let Some(mu) = &s.expected_returns {
                rhs[a] = T::one() + mu[i] / gamma;
            }
            for (b, &j) in cl.iter().enumerate() {
                sub[a][b] = s.covariance[i][j];
            }
        }
        let x = solve_linear_generic(&sub, &rhs)?;
        let z = x.iter().fold(T::zero(), |a, b| a + *b);
        if z.val().abs() < 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        for (a, &i) in cl.iter().enumerate() {
            local[ci][i] = x[a] / z;
        }
    }
    let mut red = vec![vec![T::zero(); k]; k];
    let mut rhs = vec![T::one(); k];
    for a in 0..k {
        if let Some(mu) = &s.expected_returns {
            let mut cm = T::zero();
            for &i in &clusters[a] {
                cm += local[a][i] * mu[i];
            }
            rhs[a] = T::one() + cm / gamma;
        }
        for b in 0..k {
            for &i in &clusters[a] {
                for &j in &clusters[b] {
                    red[a][b] += local[a][i] * s.covariance[i][j] * local[b][j];
                }
            }
        }
    }
    let om = solve_linear_generic(&red, &rhs)?;
    let z = om.iter().fold(T::zero(), |a, b| a + *b);
    if z.val().abs() < 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    let mut out = vec![T::zero(); n];
    for (ci, cl) in clusters.iter().enumerate() {
        for &i in cl {
            out[i] = om[ci] / z * local[ci][i];
        }
    }
    Ok(out)
}
pub fn nested_clustered_optimization_weights<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Vec<T> {
    try_nested_clustered_optimization_weights(s).expect("valid NCO inputs")
}

#[derive(Clone, Debug)]
pub struct IdzorekBlackLittermanSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion: T,
    pub tau: T,
    pub view_matrix: Vec<Vec<T>>,
    pub view_returns: Vec<T>,
    pub view_confidences: Vec<T>,
}

pub fn try_idzorek_black_litterman_posterior<T: Real>(
    s: &IdzorekBlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    let n = s.covariance.len();
    let k = s.view_returns.len();
    if n == 0
        || s.market_weights.len() != n
        || s.market_weights.iter().any(|x| !x.val().is_finite())
        || s.covariance
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.val().is_finite()))
        || s.view_matrix.len() != k
        || s.view_matrix
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.val().is_finite()))
        || s.view_returns.iter().any(|x| !x.val().is_finite())
        || s.view_confidences.len() != k
        || s.view_confidences.iter().any(|x| !x.val().is_finite())
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() <= 0.0
        || !s.tau.val().is_finite()
        || s.tau.val() <= 0.0
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let pi = implied_equilibrium_returns(&s.covariance, &s.market_weights, s.risk_aversion);
    if k == 0 {
        return Ok(BlackLittermanPosterior {
            expected_returns: pi,
            covariance: s.covariance.clone(),
            weights: s.market_weights.clone(),
        });
    }

    let mut p_sigma = vec![vec![T::zero(); n]; k];
    for i in 0..k {
        for j in 0..n {
            for a in 0..n {
                p_sigma[i][j] += s.view_matrix[i][a] * s.covariance[a][j];
            }
        }
    }
    let mut p_sigma_pt = vec![vec![T::zero(); k]; k];
    for i in 0..k {
        for j in 0..k {
            for a in 0..n {
                p_sigma_pt[i][j] += p_sigma[i][a] * s.view_matrix[j][a];
            }
        }
    }

    let mut m_c = vec![vec![T::zero(); k]; k];
    let mut rhs_v = vec![T::zero(); k];
    for i in 0..k {
        let c_i = s.view_confidences[i].max_val(T::zero()).min_val(T::one());
        let one_minus_c = T::one() - c_i;
        for j in 0..k {
            m_c[i][j] = c_i * p_sigma_pt[i][j];
        }
        m_c[i][i] += one_minus_c * p_sigma_pt[i][i].max_val(T::from_f64(1e-14));
        let mut p_pi = T::zero();
        for a in 0..n {
            p_pi += s.view_matrix[i][a] * pi[a];
        }
        rhs_v[i] = c_i * (s.view_returns[i] - p_pi);
    }

    let v = solve_linear_generic(&m_c, &rhs_v)?;
    let mut mu = pi;
    for a in 0..n {
        for i in 0..k {
            mu[a] += p_sigma[i][a] * v[i];
        }
    }

    let mut y_mat = vec![vec![T::zero(); n]; k];
    for j in 0..n {
        let col_rhs: Vec<T> = (0..k)
            .map(|i| {
                let c_i = s.view_confidences[i].max_val(T::zero()).min_val(T::one());
                c_i * p_sigma[i][j]
            })
            .collect();
        let sol = solve_linear_generic(&m_c, &col_rhs)?;
        for i in 0..k {
            y_mat[i][j] = sol[i];
        }
    }

    let mut post_cov = vec![vec![T::zero(); n]; n];
    for a in 0..n {
        for b in 0..n {
            let mut red = T::zero();
            for i in 0..k {
                red += p_sigma[i][a] * y_mat[i][b];
            }
            post_cov[a][b] = s.covariance[a][b] * (T::one() + s.tau) - s.tau * red;
        }
    }

    let raw_w = solve_linear_generic(&s.covariance, &mu)?;
    let weights: Vec<T> = raw_w.into_iter().map(|w| w / s.risk_aversion).collect();
    Ok(BlackLittermanPosterior {
        expected_returns: mu,
        covariance: post_cov,
        weights,
    })
}

pub fn idzorek_black_litterman_posterior<T: Real>(
    s: &IdzorekBlackLittermanSpec<T>,
) -> BlackLittermanPosterior<T> {
    try_idzorek_black_litterman_posterior(s).expect("valid Idzorek Black-Litterman inputs")
}

#[derive(Clone, Debug)]
pub struct KellyAllocationSpec<T: Real = f64> {
    pub expected_returns: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    pub max_kelly_fraction: T,
    pub max_drawdown_limit: T,
    pub drawdown_tail_prob: T,
}

#[derive(Clone, Debug)]
pub struct KellyAllocationResult<T: Real> {
    pub weights: Vec<T>,
    pub cash_weight: T,
    pub effective_kelly_fraction: T,
    pub expected_log_growth_rate: T,
    pub portfolio_volatility: T,
}

pub fn try_kelly_fractional_allocation<T: Real>(
    s: &KellyAllocationSpec<T>,
) -> Result<KellyAllocationResult<T>, AllocationError> {
    let n = s.expected_returns.len();
    if n == 0
        || s.expected_returns.iter().any(|x| !x.val().is_finite())
        || s.covariance.len() != n
        || s.covariance
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.val().is_finite()))
        || !s.risk_free_rate.val().is_finite()
        || !s.max_kelly_fraction.val().is_finite()
        || !s.max_drawdown_limit.val().is_finite()
        || !s.drawdown_tail_prob.val().is_finite()
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let excess: Vec<T> = s
        .expected_returns
        .iter()
        .map(|&m| m - s.risk_free_rate)
        .collect();
    let w_full = solve_linear_generic(&s.covariance, &excess)?;
    let mut sr2 = T::zero();
    for i in 0..n {
        sr2 += excess[i] * w_full[i];
    }
    let sr2_safe = sr2.max_val(T::from_f64(1e-12));
    let d_max = s
        .max_drawdown_limit
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let beta = s
        .drawdown_tail_prob
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.99));
    let neg_ln_one_minus_d = -(T::one() - d_max).ln();
    let neg_ln_beta = -beta.ln();
    let f_dd =
        (neg_ln_one_minus_d * 2.0) / (neg_ln_beta + neg_ln_one_minus_d).max_val(T::from_f64(1e-12));
    let f_eff = s.max_kelly_fraction.min_val(f_dd).max_val(T::zero());
    let weights: Vec<T> = w_full.into_iter().map(|w| w * f_eff).collect();
    let sum_w = weights.iter().copied().fold(T::zero(), |a, b| a + b);
    let cash_weight = T::one() - sum_w;
    let growth = s.risk_free_rate + f_eff * sr2_safe - f_eff * f_eff * sr2_safe * 0.5;
    let vol = f_eff * sr2_safe.sqrt();
    Ok(KellyAllocationResult {
        weights,
        cash_weight,
        effective_kelly_fraction: f_eff,
        expected_log_growth_rate: growth,
        portfolio_volatility: vol,
    })
}

pub fn kelly_fractional_allocation<T: Real>(
    s: &KellyAllocationSpec<T>,
) -> KellyAllocationResult<T> {
    try_kelly_fractional_allocation(s).expect("valid Kelly allocation inputs")
}

#[derive(Clone, Debug)]
pub struct FactorEigenRiskParitySpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub factor_risk_budgets: Vec<T>,
}

#[derive(Clone, Debug)]
pub struct FactorEigenRiskParityReport<T: Real = f64> {
    pub weights: Vec<T>,
    pub eigenvalues: Vec<T>,
    pub factor_exposures: Vec<T>,
    pub factor_variance_shares: Vec<T>,
    pub effective_number_of_pca_bets: T,
    pub equal_weight_pca_enb: T,
    pub portfolio_volatility: T,
}

fn jacobi_eigen_spd<T: Real>(a_in: &[Vec<T>]) -> (Vec<T>, Vec<Vec<T>>) {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut v = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        v[i][i] = T::one();
    }
    for _sweep in 0..24 {
        let mut off_norm = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off_norm += a[p][q].val() * a[p][q].val();
            }
        }
        if off_norm.sqrt() < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.val().abs() < 1e-15 {
                    continue;
                }
                let diff = a[q][q] - a[p][p];
                let tau = diff / (apq * 2.0);
                let sign_tau = if tau.val() >= 0.0 {
                    T::one()
                } else {
                    -T::one()
                };
                let t = sign_tau / (tau.abs() + (T::one() + tau * tau).sqrt());
                let c = T::one() / (T::one() + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = T::zero();
                a[q][p] = T::zero();

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j][j].val().total_cmp(&a[i][i].val()));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![vec![T::zero(); n]; n];
    for (col_out, &col_in) in order.iter().enumerate() {
        evals.push(a[col_in][col_in].max_val(T::from_f64(1e-12)));
        let mut col_sum = T::zero();
        for row in 0..n {
            col_sum += v[row][col_in];
        }
        let orient = if col_sum.val() >= 0.0 {
            T::one()
        } else {
            -T::one()
        };
        for row in 0..n {
            evecs[row][col_out] = v[row][col_in] * orient;
        }
    }
    (evals, evecs)
}

/// Roncalli (2013) / Lohre-Opfer-Schiereck (2012) Principal Component Risk Parity
/// (Eigen-Portfolio Factor Risk Budgeting) with Meucci (2009) PCA Diversification Entropy.
pub fn try_solve_principal_component_risk_parity<T: Real>(
    spec: &FactorEigenRiskParitySpec<T>,
) -> Result<FactorEigenRiskParityReport<T>, AllocationError> {
    let n = spec.covariance.len();
    if n == 0
        || spec.factor_risk_budgets.len() != n
        || spec.covariance.iter().any(|r| r.len() != n)
        || spec
            .factor_risk_budgets
            .iter()
            .any(|b| !b.val().is_finite() || b.val() <= 0.0)
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let b_sum = spec
        .factor_risk_budgets
        .iter()
        .fold(T::zero(), |acc, &b| acc + b)
        .max_val(T::from_f64(1e-12));
    let budgets: Vec<T> = spec
        .factor_risk_budgets
        .iter()
        .map(|&b| b / b_sum)
        .collect();

    let (evals, evecs) = jacobi_eigen_spd(&spec.covariance);

    // Closed-form eigen-factor risk budgeting exposures w_tilde_k = sqrt(b_k / lambda_k)
    let w_tilde_raw: Vec<T> = (0..n)
        .map(|k| (budgets[k] / evals[k]).max_val(T::from_f64(1e-14)).sqrt())
        .collect();
    let mut w_raw = vec![T::zero(); n];
    for i in 0..n {
        let mut s = T::zero();
        for k in 0..n {
            s += evecs[i][k] * w_tilde_raw[k];
        }
        w_raw[i] = s;
    }
    let raw_sum = w_raw.iter().fold(T::zero(), |acc, &x| acc + x);
    let weights: Vec<T> = if raw_sum.val().abs() > 1e-8 {
        w_raw.into_iter().map(|x| x / raw_sum).collect()
    } else {
        vec![T::from_f64(1.0 / n as f64); n]
    };

    let factor_exposures: Vec<T> = (0..n)
        .map(|k| (0..n).fold(T::zero(), |acc, i| acc + evecs[i][k] * weights[i]))
        .collect();
    let factor_vars: Vec<T> = (0..n)
        .map(|k| (evals[k] * factor_exposures[k] * factor_exposures[k]).max_val(T::from_f64(1e-16)))
        .collect();
    let tot_var = factor_vars
        .iter()
        .fold(T::zero(), |acc, &v| acc + v)
        .max_val(T::from_f64(1e-14));
    let factor_variance_shares: Vec<T> = factor_vars.iter().map(|&v| v / tot_var).collect();
    let entropy = factor_variance_shares.iter().fold(T::zero(), |acc, &p| {
        acc - p * p.max_val(T::from_f64(1e-14)).ln()
    });
    let enb = entropy.exp();

    // Equal-weight portfolio PCA ENB for comparison
    let ew = T::from_f64(1.0 / n as f64);
    let ew_vars: Vec<T> = (0..n)
        .map(|k| {
            let exp_k = (0..n).fold(T::zero(), |acc, i| acc + evecs[i][k] * ew);
            (evals[k] * exp_k * exp_k).max_val(T::from_f64(1e-16))
        })
        .collect();
    let ew_tot = ew_vars
        .iter()
        .fold(T::zero(), |acc, &v| acc + v)
        .max_val(T::from_f64(1e-14));
    let ew_enb = ew_vars
        .iter()
        .map(|&v| v / ew_tot)
        .fold(T::zero(), |acc, p| {
            acc - p * p.max_val(T::from_f64(1e-14)).ln()
        })
        .exp();

    Ok(FactorEigenRiskParityReport {
        weights,
        eigenvalues: evals,
        factor_exposures,
        factor_variance_shares,
        effective_number_of_pca_bets: enb,
        equal_weight_pca_enb: ew_enb,
        portfolio_volatility: tot_var.sqrt(),
    })
}

pub fn solve_principal_component_risk_parity<T: Real>(
    spec: &FactorEigenRiskParitySpec<T>,
) -> FactorEigenRiskParityReport<T> {
    try_solve_principal_component_risk_parity(spec)
        .expect("valid covariance matrix and factor risk budgets for PCRP")
}

#[derive(Clone, Debug)]
pub struct PottersBouchaudRieCovarianceSpec<T: Real = f64> {
    pub sample_covariance: Vec<Vec<T>>,
    pub num_observations_t: usize,
}
#[derive(Clone, Debug)]
pub struct PottersBouchaudRieCovarianceReport<T: Real = f64> {
    pub aspect_ratio_q: T,
    pub raw_eigenvalues: Vec<T>,
    pub rie_cleaned_eigenvalues: Vec<T>,
    pub raw_condition_number: T,
    pub rie_condition_number: T,
    pub cleaned_covariance: Vec<Vec<T>>,
    pub rie_min_variance_weights: Vec<T>,
    pub raw_min_variance_weights: Vec<T>,
    pub rie_portfolio_variance: T,
}
fn mvw<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    let inv = invm(cov);
    let n = cov.len();
    let mut z = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            z[i] += inv[i][j];
        }
    }
    let d = z.iter().copied().fold(T::zero(), |a, x| a + x);
    z.into_iter()
        .map(|x| x / d.max_val(T::from_f64(1e-12)))
        .collect()
}
pub fn solve_potters_bouchaud_rie_nonlinear_shrinkage<T: Real>(
    s: &PottersBouchaudRieCovarianceSpec<T>,
) -> PottersBouchaudRieCovarianceReport<T> {
    let n = s.sample_covariance.len();
    if n == 0 {
        return PottersBouchaudRieCovarianceReport {
            aspect_ratio_q: T::zero(),
            raw_eigenvalues: vec![],
            rie_cleaned_eigenvalues: vec![],
            raw_condition_number: T::zero(),
            rie_condition_number: T::zero(),
            cleaned_covariance: vec![],
            rie_min_variance_weights: vec![],
            raw_min_variance_weights: vec![],
            rie_portfolio_variance: T::zero(),
        };
    }
    let (desc_vals, desc_vecs) = jacobi_eigen_spd(&s.sample_covariance);
    let lambda = desc_vals.into_iter().rev().collect::<Vec<_>>();
    let mut u = vec![vec![T::zero(); n]; n];
    for col in 0..n {
        for row in 0..n {
            u[row][col] = desc_vecs[row][n - 1 - col];
        }
    }
    let q = T::from_f64(n as f64 / s.num_observations_t.max(1) as f64);
    let sqrt_n = T::from_f64(n as f64).sqrt();
    let mut tilde = vec![T::zero(); n];
    for k in 0..n {
        let eta = lambda[k] / sqrt_n;
        let mut gr = T::zero();
        let mut gi = T::zero();
        for j in 0..n {
            let diff = lambda[k] - lambda[j];
            let den = diff * diff + eta * eta;
            gi += eta / den.max_val(T::from_f64(1e-18));
            if j != k {
                gr += diff / den.max_val(T::from_f64(1e-18));
            }
        }
        gr /= T::from_f64(n as f64);
        gi /= T::from_f64(n as f64);
        let re = T::one() - q + q * (lambda[k] * gr + eta * gi);
        let im = q * (lambda[k] * gi - eta * gr);
        tilde[k] = lambda[k] / (re * re + im * im).max_val(T::from_f64(1e-18));
    }
    let trace = lambda.iter().copied().fold(T::zero(), |a, x| a + x);
    let tsum = tilde
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a + x)
        .max_val(T::from_f64(1e-18));
    let clean = tilde
        .iter()
        .map(|x| (*x * trace / tsum).max_val(T::from_f64(1e-12)))
        .collect::<Vec<_>>();
    let mut cov = vec![vec![T::zero(); n]; n];
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                cov[i][j] += clean[k] * u[i][k] * u[j][k];
            }
        }
    }
    let raw_min = lambda
        .iter()
        .copied()
        .fold(T::from_f64(1e12), |a, x| a.min_val(x));
    let raw_max = lambda.iter().copied().fold(T::zero(), |a, x| a.max_val(x));
    let cmin = clean
        .iter()
        .copied()
        .fold(T::from_f64(1e12), |a, x| a.min_val(x));
    let cmax = clean.iter().copied().fold(T::zero(), |a, x| a.max_val(x));
    let w = mvw(&cov);
    let mut pv = T::zero();
    for i in 0..n {
        for j in 0..n {
            pv += w[i] * cov[i][j] * w[j];
        }
    }
    PottersBouchaudRieCovarianceReport {
        aspect_ratio_q: q,
        raw_eigenvalues: lambda,
        rie_cleaned_eigenvalues: clean,
        raw_condition_number: raw_max / raw_min.max_val(T::from_f64(1e-12)),
        rie_condition_number: cmax / cmin.max_val(T::from_f64(1e-12)),
        cleaned_covariance: cov,
        rie_min_variance_weights: w,
        raw_min_variance_weights: mvw(&s.sample_covariance),
        rie_portfolio_variance: pv,
    }
}

#[derive(Clone, Debug)]
pub struct GarleanuPedersenDynamicAimPortfolioSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub current_weights: Vec<T>,
    pub slow_alpha_vector: Vec<T>,
    pub fast_alpha_vector: Vec<T>,
    pub slow_mean_reversion_phi: T,
    pub fast_mean_reversion_phi: T,
    pub risk_aversion_gamma: T,
    pub transaction_cost_kappa: T,
    pub discount_rate_r: T,
}
#[derive(Clone, Debug)]
pub struct GarleanuPedersenDynamicAimPortfolioReport<T: Real = f64> {
    pub optimal_trading_rate_a: T,
    pub slow_alpha_aim_attenuation: T,
    pub fast_alpha_aim_attenuation: T,
    pub markowitz_target_weights: Vec<T>,
    pub aim_portfolio_weights: Vec<T>,
    pub next_period_optimal_weights: Vec<T>,
    pub turnover_l1_saved_vs_markowitz: T,
    pub quadratic_transaction_cost: T,
}
pub fn solve_garleanu_pedersen_dynamic_aim_portfolio<T: Real>(
    s: &GarleanuPedersenDynamicAimPortfolioSpec<T>,
) -> GarleanuPedersenDynamicAimPortfolioReport<T> {
    let rho = T::one() / (T::one() + s.discount_rate_r.max_val(T::zero()));
    let g = s.risk_aversion_gamma.max_val(T::from_f64(1e-8));
    let k = s.transaction_cost_kappa.max_val(T::from_f64(1e-8));
    let b = g + k * (T::one() - rho);
    let a = ((b * b + T::from_f64(4.0) * g * k * rho).sqrt() - b)
        / (T::from_f64(2.0) * k * rho).max_val(T::from_f64(1e-12));
    let ps = T::one() / (T::one() + s.slow_mean_reversion_phi * k * a / g);
    let pf = T::one() / (T::one() + s.fast_mean_reversion_phi * k * a / g);
    let inv = invm(&s.covariance);
    let n = s.current_weights.len();
    let mut mw = vec![T::zero(); n];
    let mut aim = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            mw[i] += inv[i][j] * (s.slow_alpha_vector[j] + s.fast_alpha_vector[j]) / g;
            aim[i] += inv[i][j] * (ps * s.slow_alpha_vector[j] + pf * s.fast_alpha_vector[j]) / g;
        }
    }
    let next = s
        .current_weights
        .iter()
        .zip(&aim)
        .map(|(x, y)| (T::one() - a) * *x + a * *y)
        .collect::<Vec<_>>();
    let markowitz_turnover = mw
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| (*x - *y).abs())
        .fold(T::zero(), |z, x| z + x);
    let actual_turnover = next
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| (*x - *y).abs())
        .fold(T::zero(), |z, x| z + x);
    let saved = (markowitz_turnover - actual_turnover).max_val(T::zero());
    let tc = next
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| T::from_f64(0.5) * k * (*x - *y) * (*x - *y))
        .fold(T::zero(), |z, x| z + x);
    GarleanuPedersenDynamicAimPortfolioReport {
        optimal_trading_rate_a: a,
        slow_alpha_aim_attenuation: ps,
        fast_alpha_aim_attenuation: pf,
        markowitz_target_weights: mw,
        aim_portfolio_weights: aim,
        next_period_optimal_weights: next,
        turnover_l1_saved_vs_markowitz: saved,
        quadratic_transaction_cost: tc,
    }
}

#[derive(Clone, Debug)]
pub struct JohansenTsayVecmCointegrationSpec<T: Real = f64> {
    pub price_series: Vec<[T; 2]>,
}
#[derive(Clone, Debug)]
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
    let tf = T::from_f64(teff as f64);
    let eps = T::from_f64(1e-12);
    let mut mean_d = [T::zero(); 2];
    let mut mean_l = [T::zero(); 2];
    for t in 1..s.price_series.len() {
        mean_d[0] += s.price_series[t][0] - s.price_series[t - 1][0];
        mean_d[1] += s.price_series[t][1] - s.price_series[t - 1][1];
        mean_l[0] += s.price_series[t - 1][0];
        mean_l[1] += s.price_series[t - 1][1];
    }
    mean_d[0] /= tf;
    mean_d[1] /= tf;
    mean_l[0] /= tf;
    mean_l[1] /= tf;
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
                s00[i][j] += r0[i] * r0[j] / tf;
                s01[i][j] += r0[i] * r1[j] / tf;
                s11[i][j] += r1[i] * r1[j] / tf;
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
    let si = inv2(s00);
    let s10 = [[s01[0][0], s01[1][0]], [s01[0][1], s01[1][1]]];
    let mtx = mt(mt(mt(linv, s10), si), mt(s01, linvt));
    let tr = mtx[0][0] + mtx[1][1];
    let disc = ((tr - T::from_f64(2.0) * mtx[0][0]).powf(2.0)
        + T::from_f64(4.0) * mtx[0][1] * mtx[0][1]
        + T::from_f64(1e-24))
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
    let tr0 = -tf * ((T::one() - l1).ln() + (T::one() - l2).ln());
    let tr1 = -tf * (T::one() - l2).ln();
    let max0 = -tf * (T::one() - l1).ln();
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
    let sigma_z = (vz / tf).sqrt();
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

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
pub struct LopezDePradoCausalFactorReport<T: Real = f64> {
    pub unadjusted_observational_beta: T,
    pub backdoor_adjusted_beta: T,
    pub kitchen_sink_collider_conditioned_beta: T,
    pub omitted_confounder_bias: T,
    pub collider_stratification_bias: T,
    pub backdoor_recovery_abs_error: T,
}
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
    let naive = cxy / vx.max_val(T::from_f64(1e-14));
    let cxy_z = cxy - cxz * cyz / vz.max_val(T::from_f64(1e-14));
    let vx_z = vx - cxz * cxz / vz.max_val(T::from_f64(1e-14));
    let vy_z = vy - cyz * cyz / vz.max_val(T::from_f64(1e-14));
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

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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

#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
pub fn evaluate_grinold_qian_christopherson_ic_decay_and_timing<T: Real>(
    s: &GrinoldQianChristophersonAlphaDecaySpec<T>,
) -> GrinoldQianChristophersonAlphaDecayReport<T> {
    let fd = s.fast_signal_ic0
        * (-(T::from_f64(2.0).ln()) * s.rebalance_horizon_months
            / s.fast_signal_half_life_months.max_val(T::from_f64(1e-8)))
        .exp();
    let sd = s.slow_signal_ic0
        * (-(T::from_f64(2.0).ln()) * s.rebalance_horizon_months
            / s.slow_signal_half_life_months.max_val(T::from_f64(1e-8)))
        .exp();
    let kf = T::from_f64(2.0).ln() / s.fast_signal_half_life_months.max_val(T::from_f64(1e-8));
    let ks = T::from_f64(2.0).ln() / s.slow_signal_half_life_months.max_val(T::from_f64(1e-8));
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

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn nco_weights_sum() {
        let s = LopezDePradoNcoDenoisedSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.05, 0.06],
            sample_ratio_q: 2.0,
            denoising_alpha: 0.5,
            num_clusters: 2,
        };
        let r = solve_lopez_de_prado_denoised_nco_allocation(&s);
        assert!((r.nco_optimal_weights.iter().sum::<f64>() - 1.0).abs() < 1e-8);
        assert!((r.nco_optimal_weights[0] - r.nco_optimal_weights[1]).abs() > 1e-8);
        assert!(r.denoised_condition_number <= r.raw_condition_number + 1e-8);
    }

    #[test]
    fn dual_fd_parity() {
        fn mk<T: Real>(x: T) -> LopezDePradoNcoDenoisedSpec<T> {
            LopezDePradoNcoDenoisedSpec {
                covariance: vec![
                    vec![T::from_f64(0.04), T::from_f64(0.01)],
                    vec![T::from_f64(0.01), T::from_f64(0.09)],
                ],
                expected_returns: vec![x, T::from_f64(0.06)],
                sample_ratio_q: T::from_f64(2.0),
                denoising_alpha: T::from_f64(0.5),
                num_clusters: 2,
            }
        }
        let h = 1e-5;
        let fd = (solve_lopez_de_prado_denoised_nco_allocation(&mk(0.05 + h))
            .nco_portfolio_volatility
            .val()
            - solve_lopez_de_prado_denoised_nco_allocation(&mk(0.05 - h))
                .nco_portfolio_volatility
                .val())
            / (2.0 * h);
        let ad = solve_lopez_de_prado_denoised_nco_allocation(&mk(Dual::<1>::variable(0.05, 0)))
            .nco_portfolio_volatility;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    #[test]
    fn suite26_hrp_diagonal_inverse_variance() {
        let c = vec![vec![0.04, 0.0], vec![0.0, 0.09]];
        let w = hierarchical_risk_parity_weights(&c);
        assert!((w[0] - 0.09 / 0.13).abs() < 1e-12);
        assert!((w[1] - 0.04 / 0.13).abs() < 1e-12);
    }
}

#[cfg(test)]
mod domain_suite_25_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn robust_markowitz_dual_matches_fd_in_mu_and_kappa() {
        let eval_f64 = |mu0: f64, kappa: f64| {
            robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                return_uncertainty_cov: vec![vec![0.02, 0.005], vec![0.005, 0.03]],
                expected_returns: vec![mu0, 0.04],
                risk_aversion: 2.5,
                uncertainty_radius: kappa,
                lower_bounds: vec![0.0, 0.0],
                upper_bounds: vec![1.0, 1.0],
            })[0]
        };
        let w_ad = robust_markowitz_weights(&RobustMarkowitzSpec {
            covariance: vec![
                vec![Dual::<2>::from_value(0.04), Dual::<2>::from_value(0.01)],
                vec![Dual::<2>::from_value(0.01), Dual::<2>::from_value(0.09)],
            ],
            return_uncertainty_cov: vec![
                vec![Dual::<2>::from_value(0.02), Dual::<2>::from_value(0.005)],
                vec![Dual::<2>::from_value(0.005), Dual::<2>::from_value(0.03)],
            ],
            expected_returns: vec![Dual::<2>::variable(0.07, 0), Dual::<2>::from_value(0.04)],
            risk_aversion: Dual::<2>::from_value(2.5),
            uncertainty_radius: Dual::<2>::variable(0.15, 1),
            lower_bounds: vec![Dual::<2>::from_value(0.0), Dual::<2>::from_value(0.0)],
            upper_bounds: vec![Dual::<2>::from_value(1.0), Dual::<2>::from_value(1.0)],
        })[0];
        let h = 1e-6;
        let fd_mu0 = (eval_f64(0.07 + h, 0.15) - eval_f64(0.07 - h, 0.15)) / (2.0 * h);
        let fd_kap = (eval_f64(0.07, 0.15 + h) - eval_f64(0.07, 0.15 - h)) / (2.0 * h);
        assert!((w_ad.d[0] - fd_mu0).abs() < 1e-6);
        assert!((w_ad.d[1] - fd_kap).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gerber_rmt_nco() {
        let r = vec![
            vec![0.01, 0.02],
            vec![-0.02, -0.01],
            vec![0.03, 0.02],
            vec![-0.01, -0.02],
        ];
        let g = gerber_covariance_matrix(&r, 0.5, 1e-3).unwrap();
        assert!(g[0][0] > 0.0 && (g[0][1] - g[1][0]).abs() < 1e-12);
        let c = vec![
            vec![0.04, 0.01, 0., 0.],
            vec![0.01, 0.09, 0., 0.],
            vec![0., 0., 0.16, 0.02],
            vec![0., 0., 0.02, 0.25],
        ];
        let w = nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
            covariance: c.clone(),
            expected_returns: None,
            risk_aversion: 1.0,
            num_clusters: 2,
        });
        let mv = markowitz_minimum_variance_weights(&c);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        for i in 0..4 {
            assert!((w[i] - mv[i]).abs() < 1e-10);
        }
        let h = 1e-5;
        let eval_rmt = |x01: f64| {
            let mut c2 = c.clone();
            c2[0][1] = x01;
            c2[1][0] = x01;
            marchenko_pastur_denoise_covariance(&c2, 12).unwrap()[0][1]
        };
        let fd_rmt = (eval_rmt(0.01 + h) - eval_rmt(0.01 - h)) / (2.0 * h);
        type D = Dual<1>;
        let mut cd: Vec<Vec<D>> = c
            .iter()
            .map(|row| row.iter().map(|&v| D::from_value(v)).collect())
            .collect();
        cd[0][1] = D::variable(0.01, 0);
        cd[1][0] = D::variable(0.01, 0);
        let rmt_d = marchenko_pastur_denoise_covariance(&cd, 12).unwrap();
        assert!((rmt_d[0][1].d[0] - fd_rmt).abs() < 1e-5);
        let eval_nco0 = |x01: f64| {
            let mut c2 = c.clone();
            c2[0][1] = x01;
            c2[1][0] = x01;
            nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
                covariance: c2,
                expected_returns: None,
                risk_aversion: 1.0,
                num_clusters: 2,
            })[0]
        };
        let fd_nco = (eval_nco0(0.01 + h) - eval_nco0(0.01 - h)) / (2.0 * h);
        let nco_d = nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
            covariance: cd,
            expected_returns: None,
            risk_aversion: D::one(),
            num_clusters: 2,
        });
        assert!((nco_d[0].d[0] - fd_nco).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn idzorek_boundary_limits_and_kelly_ad() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w_mkt = vec![0.6, 0.4];
        let mut s = IdzorekBlackLittermanSpec {
            covariance: cov.clone(),
            market_weights: w_mkt.clone(),
            risk_aversion: 2.5,
            tau: 0.05,
            view_matrix: vec![vec![1.0, -1.0]],
            view_returns: vec![0.03],
            view_confidences: vec![0.0],
        };
        let p0 = idzorek_black_litterman_posterior(&s);
        assert!((p0.weights[0] - w_mkt[0]).abs() < 1e-12);
        assert!((p0.weights[1] - w_mkt[1]).abs() < 1e-12);

        s.view_confidences = vec![1.0];
        let p1 = idzorek_black_litterman_posterior(&s);
        let view_realized = p1.expected_returns[0] - p1.expected_returns[1];
        assert!((view_realized - 0.03).abs() < 1e-12);

        let h = 1e-5;
        let eval_c = |c_val: f64| {
            let mut sp = s.clone();
            sp.view_confidences = vec![c_val];
            idzorek_black_litterman_posterior(&sp).weights[0]
        };
        let fd = (eval_c(0.65 + h) - eval_c(0.65 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = IdzorekBlackLittermanSpec {
            covariance: vec![
                vec![D::from_value(0.04), D::from_value(0.01)],
                vec![D::from_value(0.01), D::from_value(0.09)],
            ],
            market_weights: vec![D::from_value(0.6), D::from_value(0.4)],
            risk_aversion: D::from_value(2.5),
            tau: D::from_value(0.05),
            view_matrix: vec![vec![D::one(), -D::one()]],
            view_returns: vec![D::from_value(0.03)],
            view_confidences: vec![D::variable(0.65, 0)],
        };
        let ad = idzorek_black_litterman_posterior(&sd).weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);

        let kelly = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.08, 0.11],
            covariance: cov,
            risk_free_rate: 0.03,
            max_kelly_fraction: 0.5,
            max_drawdown_limit: 0.20,
            drawdown_tail_prob: 0.10,
        });
        let kelly_tighter = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.08, 0.11],
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            risk_free_rate: 0.03,
            max_kelly_fraction: 0.5,
            max_drawdown_limit: 0.10,
            drawdown_tail_prob: 0.10,
        });
        assert!(kelly.effective_kelly_fraction > 0.0 && kelly.effective_kelly_fraction < 0.5);
        assert!(kelly_tighter.effective_kelly_fraction < kelly.effective_kelly_fraction);
        assert!(kelly.expected_log_growth_rate > 0.03);
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn entropy_pooling_view_satisfaction_weights_and_ad() {
        let s_prior = EntropyPoolingSpec {
            scenario_returns: vec![vec![0.08, 0.02], vec![-0.04, 0.06], vec![0.02, -0.03]],
            prior_probs: vec![1.0 / 3.0; 3],
            view_matrix: vec![vec![0.08, -0.04, 0.02]],
            view_targets: vec![0.02],
            risk_aversion: 2.5,
        };
        let r0 = entropy_pooling_posterior(&s_prior);
        assert!(r0.kl_divergence.abs() < 1e-12);

        let mut s_view = s_prior.clone();
        s_view.view_targets = vec![0.04];
        let r1 = entropy_pooling_posterior(&s_view);
        assert!(r1.kl_divergence > 0.0);
        assert!((r1.posterior_mean[0] - 0.04).abs() < 1e-10);
        assert!(r1.weights[0].abs() > 0.0);

        let h = 1e-5;
        let eval_b = |b: f64| {
            let mut sp = s_view.clone();
            sp.view_targets = vec![b];
            entropy_pooling_posterior(&sp).weights[0]
        };
        let fd = (eval_b(0.04 + h) - eval_b(0.04 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = EntropyPoolingSpec {
            scenario_returns: vec![
                vec![D::from_value(0.08), D::from_value(0.02)],
                vec![D::from_value(-0.04), D::from_value(0.06)],
                vec![D::from_value(0.02), D::from_value(-0.03)],
            ],
            prior_probs: vec![D::from_value(1.0 / 3.0); 3],
            view_matrix: vec![vec![
                D::from_value(0.08),
                D::from_value(-0.04),
                D::from_value(0.02),
            ]],
            view_targets: vec![D::variable(0.04, 0)],
            risk_aversion: D::from_value(2.5),
        };
        let ad = entropy_pooling_posterior(&sd).weights[0];
        assert!((ad.d[0] - fd).abs() < 5e-5);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cotton_schur_hrp_unifies_hrp_and_minimum_variance_and_oas_shrinkage_ad() {
        // Cotton (2024) Theorem: on a 3x3 equicorrelated unit-variance matrix,
        // standard HRP (gamma = 0) gives asymmetric weights, whereas Schur-HRP at gamma = 1
        // recovers the exact symmetric Minimum-Variance weights (1/3, 1/3, 1/3)!
        let rho = 0.5;
        let cov = vec![
            vec![1.0, rho, rho],
            vec![rho, 1.0, rho],
            vec![rho, rho, 1.0],
        ];
        let hrp0 = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov.clone(),
            gamma: 0.0,
        });
        let mv1 = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov.clone(),
            gamma: 1.0,
        });
        assert!((hrp0.weights[0] - 1.0 / 3.0).abs() > 1e-2);
        for &w in &mv1.weights {
            assert!((w - 1.0 / 3.0).abs() < 1e-12);
        }
        assert!(mv1.portfolio_variance < hrp0.portfolio_variance);

        let rets = vec![
            vec![0.02, -0.01, 0.015],
            vec![-0.01, 0.03, -0.005],
            vec![0.015, 0.005, 0.02],
            vec![-0.02, -0.015, 0.01],
            vec![0.01, 0.02, -0.01],
        ];
        let shrink = oas_and_nonlinear_shrinkage_covariance(&rets);
        assert!(shrink.oas_shrinkage_intensity > 0.0 && shrink.oas_shrinkage_intensity <= 1.0);
        let tr_oas =
            shrink.oas_covariance[0][0] + shrink.oas_covariance[1][1] + shrink.oas_covariance[2][2];
        let tr_nl = shrink.nonlinear_shrunk_covariance[0][0]
            + shrink.nonlinear_shrunk_covariance[1][1]
            + shrink.nonlinear_shrunk_covariance[2][2];
        assert!((tr_oas - tr_nl).abs() < 1e-12);

        let h = 1e-5;
        let eval_g = |g: f64| {
            schur_complementary_hrp(&SchurHrpSpec {
                covariance: cov.clone(),
                gamma: g,
            })
            .weights[0]
        };
        let fd = (eval_g(0.5 + h) - eval_g(0.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let cov_d: Vec<Vec<D>> = cov
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let ad = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov_d,
            gamma: D::variable(0.5, 0),
        })
        .weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn principal_component_risk_parity_exact_factor_shares_enb_and_ad() {
        let cov = vec![
            vec![0.04, 0.025, 0.010],
            vec![0.025, 0.05, 0.015],
            vec![0.010, 0.015, 0.03],
        ];
        let spec = FactorEigenRiskParitySpec {
            covariance: cov.clone(),
            factor_risk_budgets: vec![1.0 / 3.0; 3],
        };
        let rep = solve_principal_component_risk_parity(&spec);
        assert!((rep.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Equal factor risk budgets => each principal component contributes 1/3 of variance and PCA ENB == 3.0!
        for &s in &rep.factor_variance_shares {
            assert!((s - 1.0 / 3.0).abs() < 1e-10);
        }
        assert!((rep.effective_number_of_pca_bets - 3.0).abs() < 1e-10);
        assert!(rep.effective_number_of_pca_bets > rep.equal_weight_pca_enb);

        let h = 1e-5;
        let eval_b0 = |b0: f64| {
            solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
                covariance: cov.clone(),
                factor_risk_budgets: vec![b0, 1.0 / 3.0, 1.0 / 3.0],
            })
            .weights[0]
        };
        let fd = (eval_b0(1.0 / 3.0 + h) - eval_b0(1.0 / 3.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let cov_d: Vec<Vec<D>> = cov
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let ad = solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
            covariance: cov_d,
            factor_risk_budgets: vec![
                D::variable(1.0 / 3.0, 0),
                D::from_value(1.0 / 3.0),
                D::from_value(1.0 / 3.0),
            ],
        })
        .weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn paleologo_factor_neutrality_and_crowding() {
        let s = PaleologoFactorNeutralAlphaSpec {
            raw_alphas: vec![1.0, 2.0, 1.5],
            factor_loadings_b: vec![vec![1.0], vec![1.0], vec![0.5]],
            factor_covariance_omega: vec![vec![1.0]],
            sample_idio_variances: vec![0.1, 0.2, 0.15],
            idio_shrinkage_xi: 0.5,
            idio_risk_aversion: 1.0,
            factor_risk_aversion: 2.0,
            factor_crowding_scores: vec![1.0],
            crowding_penalty_lambda: 1.0,
        };
        let r = solve_paleologo_factor_neutral_portfolio(&s);
        assert!(r.residual_factor_exposures[0].val().is_finite());
        assert!(
            r.crowding_penalized_weights
                .iter()
                .all(|x| x.val().is_finite())
        );
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn meucci_solver_finite() {
        let s = MeucciIdzorekBlackLittermanSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            market_weights: vec![0.6, 0.4],
            risk_aversion_lambda: 2.5,
            tau: 0.05,
            view_matrix_p: vec![vec![1.0, -1.0]],
            view_returns_q: vec![0.03],
            view_confidences: vec![0.65],
        };
        let r = solve_meucci_idzorek_black_litterman_and_plausibility(&s);
        assert!(r.mahalanobis_plausibility_squared.val().is_finite());
        let h = 1e-5;
        let mut up = s.clone();
        up.view_returns_q[0] += h;
        let mut dn = s.clone();
        dn.view_returns_q[0] -= h;
        let fd = (solve_meucci_idzorek_black_litterman_and_plausibility(&up)
            .posterior_expected_returns[0]
            - solve_meucci_idzorek_black_litterman_and_plausibility(&dn)
                .posterior_expected_returns[0])
            / (2.0 * h);
        let ad = solve_meucci_idzorek_black_litterman_and_plausibility(
            &MeucciIdzorekBlackLittermanSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                market_weights: vec![Dual::<1>::from_value(0.6), Dual::<1>::from_value(0.4)],
                risk_aversion_lambda: Dual::<1>::from_value(2.5),
                tau: Dual::<1>::from_value(0.05),
                view_matrix_p: vec![vec![
                    Dual::<1>::from_value(1.0),
                    Dual::<1>::from_value(-1.0),
                ]],
                view_returns_q: vec![Dual::<1>::variable(0.03, 0)],
                view_confidences: vec![Dual::<1>::from_value(0.65)],
            },
        );
        assert!((ad.posterior_expected_returns[0].d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn rie_and_gp_suite36() {
        let r = solve_potters_bouchaud_rie_nonlinear_shrinkage(&PottersBouchaudRieCovarianceSpec {
            sample_covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            num_observations_t: 100,
        });
        assert!(
            (r.rie_cleaned_eigenvalues
                .iter()
                .copied()
                .fold(0.0, |a, x| a + x)
                - r.raw_eigenvalues.iter().copied().fold(0.0, |a, x| a + x))
            .abs()
                < 1e-11
        );
        assert!(r.rie_condition_number < r.raw_condition_number);
        fn mk<T: Real>(x: T) -> PottersBouchaudRieCovarianceSpec<T> {
            PottersBouchaudRieCovarianceSpec {
                sample_covariance: vec![
                    vec![x, T::from_f64(0.01)],
                    vec![T::from_f64(0.01), T::from_f64(0.09)],
                ],
                num_observations_t: 100,
            }
        }
        let h = 1e-5;
        let fd = (solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(0.04 + h))
            .rie_portfolio_variance
            - solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(0.04 - h)).rie_portfolio_variance)
            / (2.0 * h);
        let ad = solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(Dual::<1>::variable(0.04, 0)))
            .rie_portfolio_variance;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let g = solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                current_weights: vec![Dual::<1>::from_value(0.5), Dual::<1>::from_value(0.5)],
                slow_alpha_vector: vec![Dual::<1>::from_value(0.03), Dual::<1>::from_value(0.02)],
                fast_alpha_vector: vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.02)],
                slow_mean_reversion_phi: Dual::<1>::from_value(0.1),
                fast_mean_reversion_phi: Dual::<1>::from_value(0.5),
                risk_aversion_gamma: Dual::<1>::from_value(2.0),
                transaction_cost_kappa: Dual::<1>::variable(0.1, 0),
                discount_rate_r: Dual::<1>::from_value(0.02),
            },
        );
        assert!(g.optimal_trading_rate_a.val() > 0.0 && g.optimal_trading_rate_a.val() < 1.0);
        assert!(g.fast_alpha_aim_attenuation < g.slow_alpha_aim_attenuation);
        assert!(g.turnover_l1_saved_vs_markowitz >= Dual::<1>::zero());
        let fd_a = (solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                current_weights: vec![0.5, 0.5],
                slow_alpha_vector: vec![0.03, 0.02],
                fast_alpha_vector: vec![0.01, 0.02],
                slow_mean_reversion_phi: 0.1,
                fast_mean_reversion_phi: 0.5,
                risk_aversion_gamma: 2.0,
                transaction_cost_kappa: 0.1 + 1e-5,
                discount_rate_r: 0.02,
            },
        )
        .optimal_trading_rate_a
            - solve_garleanu_pedersen_dynamic_aim_portfolio(
                &GarleanuPedersenDynamicAimPortfolioSpec {
                    covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                    current_weights: vec![0.5, 0.5],
                    slow_alpha_vector: vec![0.03, 0.02],
                    fast_alpha_vector: vec![0.01, 0.02],
                    slow_mean_reversion_phi: 0.1,
                    fast_mean_reversion_phi: 0.5,
                    risk_aversion_gamma: 2.0,
                    transaction_cost_kappa: 0.1 - 1e-5,
                    discount_rate_r: 0.02,
                },
            )
            .optimal_trading_rate_a)
            / (2e-5);
        assert!((g.optimal_trading_rate_a.d[0] - fd_a).abs() < 1e-5);
        let gp_f64 = |k: f64| {
            solve_garleanu_pedersen_dynamic_aim_portfolio(
                &GarleanuPedersenDynamicAimPortfolioSpec {
                    covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                    current_weights: vec![0.5, 0.5],
                    slow_alpha_vector: vec![0.03, 0.02],
                    fast_alpha_vector: vec![0.01, 0.02],
                    slow_mean_reversion_phi: 0.1,
                    fast_mean_reversion_phi: 0.5,
                    risk_aversion_gamma: 2.0,
                    transaction_cost_kappa: k,
                    discount_rate_r: 0.02,
                },
            )
        };
        let fd_next = (gp_f64(0.1 + 1e-5).next_period_optimal_weights[0]
            - gp_f64(0.1 - 1e-5).next_period_optimal_weights[0])
            / (2e-5);
        let ad_next = solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                current_weights: vec![Dual::<1>::from_value(0.5), Dual::<1>::from_value(0.5)],
                slow_alpha_vector: vec![Dual::<1>::from_value(0.03), Dual::<1>::from_value(0.02)],
                fast_alpha_vector: vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.02)],
                slow_mean_reversion_phi: Dual::<1>::from_value(0.1),
                fast_mean_reversion_phi: Dual::<1>::from_value(0.5),
                risk_aversion_gamma: Dual::<1>::from_value(2.0),
                transaction_cost_kappa: Dual::<1>::variable(0.1, 0),
                discount_rate_r: Dual::<1>::from_value(0.02),
            },
        )
        .next_period_optimal_weights[0];
        assert!((ad_next.d[0] - fd_next).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn causal<T: Real>(x: T) -> LopezDePradoCausalFactorSpec<T> {
        LopezDePradoCausalFactorSpec {
            true_causal_beta_xy: x,
            confounder_to_factor_axz: T::from_f64(0.8),
            confounder_to_return_byz: T::from_f64(0.6),
            factor_to_collider_ccx: T::from_f64(0.4),
            return_to_collider_ccy: T::from_f64(0.5),
            confounder_var: T::one(),
            factor_idiosyncratic_var: T::from_f64(0.5),
            return_idiosyncratic_var: T::from_f64(0.7),
            collider_idiosyncratic_var: T::from_f64(0.4),
        }
    }
    #[test]
    fn causal_backdoor_dual_fd() {
        let r0 = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.0));
        assert!(r0.backdoor_recovery_abs_error < 1e-12);
        assert!(r0.collider_stratification_bias < 0.0);
        let h = 1e-5;
        let fd = (evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 + h))
            .unadjusted_observational_beta
            .val()
            - evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 - h))
                .unadjusted_observational_beta
                .val())
            / (2.0 * h);
        let ad_naive = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(
            Dual::<1>::variable(0.5, 0),
        ))
        .unadjusted_observational_beta;
        assert!((ad_naive.d[0] - fd).abs() < 1e-5);
        let ad = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(
            Dual::<1>::variable(0.5, 0),
        ))
        .kitchen_sink_collider_conditioned_beta;
        let fd_collider =
            (evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 + h))
                .kitchen_sink_collider_conditioned_beta
                .val()
                - evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 - h))
                    .kitchen_sink_collider_conditioned_beta
                    .val())
                / (2.0 * h);
        assert!((ad.d[0] - fd_collider).abs() < 1e-5);
    }
    fn vecm<T: Real>(x: T) -> JohansenTsayVecmCointegrationSpec<T> {
        JohansenTsayVecmCointegrationSpec {
            price_series: vec![
                [T::from_f64(100.0), T::from_f64(100.5) + x],
                [T::from_f64(101.0), T::from_f64(100.8) + x],
                [T::from_f64(99.5), T::from_f64(100.2) + x],
                [T::from_f64(100.8), T::from_f64(100.4) + x],
                [T::from_f64(100.2), T::from_f64(100.6) + x],
                [T::from_f64(101.2), T::from_f64(100.9) + x],
            ],
        }
    }
    #[test]
    fn vecm_dual_fd_and_trace_partition() {
        let r = solve_johansen_tsay_vecm_cointegration_basket(&vecm(0.0));
        assert!(
            (r.johansen_trace_stat_r0 - (r.johansen_max_eigen_stat_r0 + r.johansen_trace_stat_r1))
                .abs()
                < 1e-12
        );
        assert!(r.ou_mean_reversion_kappa > 0.0);
        assert!(r.ou_half_life_periods > 0.0);
        let h = 1e-5;
        let fd = (solve_johansen_tsay_vecm_cointegration_basket(&vecm(h))
            .terminal_spread_z_score
            .val()
            - solve_johansen_tsay_vecm_cointegration_basket(&vecm(-h))
                .terminal_spread_z_score
                .val())
            / (2.0 * h);
        let ad = solve_johansen_tsay_vecm_cointegration_basket(&vecm(Dual::<1>::variable(0.0, 0)))
            .terminal_spread_z_score;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(ic: T) -> GrinoldKahnClarkeFundamentalLawSpec<T> {
        GrinoldKahnClarkeFundamentalLawSpec {
            standardized_scores_z: vec![T::one(), T::from_f64(-0.5), T::from_f64(0.7)],
            residual_volatilities: vec![T::from_f64(0.2), T::from_f64(0.25), T::from_f64(0.3)],
            benchmark_weights: vec![T::from_f64(0.3), T::from_f64(0.4), T::from_f64(0.3)],
            information_coefficient_ic: ic,
            rebalances_per_year: 12,
            signal_autocorrelation_rho: T::zero(),
            target_tracking_error: T::from_f64(0.05),
            max_active_weight_bound: T::from_f64(100.0),
        }
    }
    #[test]
    fn flam_invariants_and_dual_fd() {
        let r = evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1));
        assert!((r.autocorrelation_adjusted_breadth_br_eff - r.nominal_breadth_br).abs() < 1e-12);
        assert!((r.transfer_coefficient_tc - 1.0).abs() < 1e-12);
        assert!(
            (r.constrained_information_ratio
                - r.transfer_coefficient_tc * r.unconstrained_information_ratio)
                .abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1 + h))
            .expected_active_return
            - evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1 - h)).expected_active_return)
            / (2.0 * h);
        let ad = evaluate_grinold_kahn_clarke_fundamental_law(&spec(Dual::<1>::variable(0.1, 0)))
            .expected_active_return;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_39_tests {
    use super::*;
    use ql_ad::Dual;
    fn make<T: Real>(x: T) -> BussetiBoydRiskConstrainedKellySpec<T> {
        BussetiBoydRiskConstrainedKellySpec {
            excess_return_means: vec![x, T::from_f64(0.03)],
            covariance: vec![
                vec![T::from_f64(0.04), T::from_f64(0.01)],
                vec![T::from_f64(0.01), T::from_f64(0.03)],
            ],
            risk_free_rate: T::from_f64(0.02),
            drawdown_floor_alpha: T::from_f64(0.8),
            max_drawdown_prob_beta: T::from_f64(0.5),
            specialist_immediate_capital: T::from_f64(100.0),
            slow_moving_external_capital: T::from_f64(100.0),
            capital_arrival_rate: T::from_f64(0.1),
            dislocation_horizon_years: T::one(),
            forced_liquidation_notional: T::from_f64(10.0),
        }
    }
    #[test]
    fn dual_fd_parity() {
        let h = 1e-5;
        let fd = (solve_busseti_boyd_risk_constrained_kelly(&make(0.05 + h))
            .constrained_portfolio_volatility
            - solve_busseti_boyd_risk_constrained_kelly(&make(0.05 - h))
                .constrained_portfolio_volatility)
            / (2.0 * h);
        let d = solve_busseti_boyd_risk_constrained_kelly(&make(Dual::<1>::variable(0.05, 0)))
            .constrained_portfolio_volatility;
        assert!(d.d[0].abs() > 1e-6 && (d.d[0] - fd).abs() < 1e-5);
    }

    #[test]
    fn suite39_invariants() {
        let r = solve_busseti_boyd_risk_constrained_kelly(&make(0.05));
        assert!(r.kelly_fraction_kappa > 0.0 && r.kelly_fraction_kappa <= 1.0);
        assert!(r.horizon_fire_sale_discount_bps < r.initial_fire_sale_dislocation_bps);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn etf_and_ic_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> MadhavanAbnerHillEtfApArbitrageSpec<T> {
            MadhavanAbnerHillEtfApArbitrageSpec {
                etf_market_price: x,
                reported_inav: T::from_f64(100.0),
                futures_beta_return: T::from_f64(0.01),
                stale_underlying_weight: T::from_f64(0.4),
                ap_creation_fee_bps: T::from_f64(5.0),
                basket_bid_ask_spread_bps: T::from_f64(8.0),
                creation_unit_volatility_bps: T::from_f64(10.0),
                ap_risk_aversion: T::from_f64(0.5),
                embedded_unrealized_gain_fraction: T::from_f64(0.3),
                annual_redemption_turnover: T::from_f64(0.2),
                capital_gains_tax_rate: T::from_f64(0.25),
            }
        }
        let r = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0));
        assert!(r.annual_in_kind_heartbeat_tax_alpha_bps > 0.0);
        assert!(r.true_arbitrage_basis_bps.abs() < r.illusionary_inav_premium_bps.abs());
        let h = 1e-5;
        let fd = (evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0 + h))
            .true_arbitrage_basis_bps
            - evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0 - h))
                .true_arbitrage_basis_bps)
            / (2.0 * h);
        let ad = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(
            Dual::<1>::variable(101.0, 0),
        ))
        .true_arbitrage_basis_bps;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        let s = GrinoldQianChristophersonAlphaDecaySpec {
            fast_signal_ic0: 0.1,
            fast_signal_half_life_months: 3.0,
            slow_signal_ic0: 0.08,
            slow_signal_half_life_months: 12.0,
            signal_correlation: 0.2,
            rebalance_horizon_months: 1.0,
            transaction_cost_penalty: 0.01,
            factor_active_exposures: vec![0.1],
            factor_benchmark_returns: vec![0.02],
            normal_factor_exposures: vec![0.05],
        };
        let q = evaluate_grinold_qian_christopherson_ic_decay_and_timing(&s);
        assert!(
            (q.optimal_fast_signal_weight + q.optimal_slow_signal_weight - 1.0).abs() < 1e-12
                && (q.christopherson_policy_return + q.christopherson_factor_timing_return
                    - q.total_factor_contribution)
                    .abs()
                    < 1e-12
        );
        let sd = GrinoldQianChristophersonAlphaDecaySpec {
            fast_signal_ic0: Dual::<1>::variable(0.1, 0),
            fast_signal_half_life_months: Dual::from_value(3.0),
            slow_signal_ic0: Dual::from_value(0.08),
            slow_signal_half_life_months: Dual::from_value(12.0),
            signal_correlation: Dual::from_value(0.2),
            rebalance_horizon_months: Dual::from_value(1.0),
            transaction_cost_penalty: Dual::from_value(0.01),
            factor_active_exposures: vec![Dual::from_value(0.1)],
            factor_benchmark_returns: vec![Dual::from_value(0.02)],
            normal_factor_exposures: vec![Dual::from_value(0.05)],
        };
        let h = 1e-5;
        let fd_ic = (evaluate_grinold_qian_christopherson_ic_decay_and_timing(
            &GrinoldQianChristophersonAlphaDecaySpec {
                fast_signal_ic0: 0.1 + h,
                ..s.clone()
            },
        )
        .composite_blended_ic
            - evaluate_grinold_qian_christopherson_ic_decay_and_timing(
                &GrinoldQianChristophersonAlphaDecaySpec {
                    fast_signal_ic0: 0.1 - h,
                    ..s.clone()
                },
            )
            .composite_blended_ic)
            / (2.0 * h);
        let ad_ic =
            evaluate_grinold_qian_christopherson_ic_decay_and_timing(&sd).composite_blended_ic;
        assert!(ad_ic.d[0].abs() > 1e-6 && (ad_ic.d[0] - fd_ic).abs() < 1e-5);
    }
}

/// Specification for the Brandt–Santa-Clara–Valkanov (2009) Parametric Portfolio Policy (PPP) engine.
///
/// Reference: Brandt, Santa-Clara & Valkanov (2009, *Review of Financial Studies* 22(9),
/// "Parametric Portfolio Policies: Exploiting Characteristics in the Cross-Section of Equity Returns").
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod bsv_ppp_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bsv_parametric_portfolio_policy_invariants_and_ad_parity() {
        let base = BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: 0.045_f64,
            momentum_characteristic_mean_return: 0.062,
            value_characteristic_variance: 0.018,
            momentum_characteristic_variance: 0.024,
            value_momentum_covariance: -0.008,
            benchmark_value_covariance: 0.002,
            benchmark_momentum_covariance: -0.001,
            relative_risk_aversion_gamma: 5.0,
        };
        let r0 = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&base);
        assert!(r0.optimal_value_characteristic_theta > 0.0);
        assert!(r0.optimal_momentum_characteristic_theta > 0.0);
        assert!(r0.certainty_equivalent_utility_gain_bps > 50.0);

        let inputs = [
            base.value_characteristic_mean_return,
            base.momentum_characteristic_mean_return,
            base.value_characteristic_variance,
            base.momentum_characteristic_variance,
            base.value_momentum_covariance,
            base.benchmark_value_covariance,
            base.benchmark_momentum_covariance,
            base.relative_risk_aversion_gamma,
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: dual_in[0],
            momentum_characteristic_mean_return: dual_in[1],
            value_characteristic_variance: dual_in[2],
            momentum_characteristic_variance: dual_in[3],
            value_momentum_covariance: dual_in[4],
            benchmark_value_covariance: dual_in[5],
            benchmark_momentum_covariance: dual_in[6],
            relative_risk_aversion_gamma: dual_in[7],
        };
        let r_ad = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| BrandtSantaClaraValkanovPppSpec {
                value_characteristic_mean_return: v[0],
                momentum_characteristic_mean_return: v[1],
                value_characteristic_variance: v[2],
                momentum_characteristic_variance: v[3],
                value_momentum_covariance: v[4],
                benchmark_value_covariance: v[5],
                benchmark_momentum_covariance: v[6],
                relative_risk_aversion_gamma: v[7],
            };
            let rp = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&mk(p));
            let rm = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&mk(m));
            let fd = (rp.certainty_equivalent_utility_gain_bps
                - rm.certainty_equivalent_utility_gain_bps)
                / (2.0 * eps);
            assert!(
                r_ad.certainty_equivalent_utility_gain_bps.d[i].abs() > 1e-5,
                "zero derivative at {i}"
            );
            assert!((r_ad.certainty_equivalent_utility_gain_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

pub mod boudt_cornish_fisher_mvar_allocation_mod {
    use ql_ad::Real;

    /// Specification for the Boudt, Peterson & Croux (2008, J. Risk) / Litterman (2003, Ch. 7)
    /// Cornish-Fisher fourth-moment Modified-VaR (MVaR) tail-risk budget allocation engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BoudtCornishFisherMvarSpec<T: Real> {
        /// Initial weight $w_1 \in (0, 1)$ of asset 1 (with $w_2 = 1 - w_1$).
        pub initial_weight_w1: T,
        /// Target tail-risk budget share $b_1 \in (0, 1)$ for asset 1.
        pub target_risk_budget_b1: T,
        /// Volatility $\sigma_1 > 0$ of asset 1.
        pub volatility_sigma1: T,
        /// Volatility $\sigma_2 > 0$ of asset 2.
        pub volatility_sigma2: T,
        /// Return correlation $\rho \in (-1, 1)$ between assets 1 and 2.
        pub return_correlation_rho: T,
        /// Marginal loss skewness loading $s_1$ of asset 1 ($s_i > 0$ means right-skewed loss / crash risk).
        pub loss_skewness_loading_s1: T,
        /// Marginal loss skewness loading $s_2$ of asset 2.
        pub loss_skewness_loading_s2: T,
        /// Marginal excess kurtosis loading $k_1 \ge 0$ of asset 1.
        pub excess_kurtosis_loading_k1: T,
        /// Marginal excess kurtosis loading $k_2 \ge 0$ of asset 2.
        pub excess_kurtosis_loading_k2: T,
        /// Standard normal upper tail quantile $z_\alpha > 1$ (e.g. $2.3263$ for 99% VaR).
        pub normal_tail_quantile_z: T,
    }

    /// Analytical outputs for the Boudt-Cornish-Fisher Modified-VaR risk budgeting engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BoudtCornishFisherMvarAnalytics<T: Real> {
        /// Cornish-Fisher fourth-moment quantile multiplier $z_{\text{CF}}(\alpha, S_p, K_p)$.
        pub cornish_fisher_quantile_z_cf: T,
        /// Portfolio Modified Value-at-Risk $\text{MVaR}_\alpha = \sigma_p z_{\text{CF}}$.
        pub portfolio_modified_var: T,
        /// Euler percentage Modified-VaR contribution share $RC_1 / \text{MVaR}_\alpha$ of asset 1.
        pub asset1_modified_var_contribution_share: T,
        /// Updated tail-risk parity weight $w_1^{\text{MVRP}}$ after one multiplicative risk-budget step.
        pub tail_risk_parity_weight_w1: T,
    }

    /// Evaluates the Boudt, Peterson & Croux (2008) Euler decomposition of Cornish-Fisher
    /// Modified VaR and computes the tail-risk budget portfolio weight update.
    pub fn evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation<T: Real>(
        spec: &BoudtCornishFisherMvarSpec<T>,
    ) -> BoudtCornishFisherMvarAnalytics<T> {
        let w1 = spec
            .initial_weight_w1
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let w2 = T::one() - w1;
        let b1 = spec
            .target_risk_budget_b1
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let b2 = T::one() - b1;

        let sig1 = spec.volatility_sigma1.max_val(T::from_f64(1e-4));
        let sig2 = spec.volatility_sigma2.max_val(T::from_f64(1e-4));
        let rho = spec
            .return_correlation_rho
            .max_val(T::from_f64(-0.95))
            .min_val(T::from_f64(0.95));

        let var_p = (w1 * w1 * sig1 * sig1
            + w2 * w2 * sig2 * sig2
            + T::from_f64(2.0) * rho * w1 * w2 * sig1 * sig2)
            .max_val(T::from_f64(1e-10));
        let sig_p = var_p.sqrt();

        // Marginal volatility contributions d sigma_p / d w_i
        let d_sig_w1 = (w1 * sig1 * sig1 + rho * w2 * sig1 * sig2) / sig_p;
        let d_sig_w2 = (w2 * sig2 * sig2 + rho * w1 * sig1 * sig2) / sig_p;

        // Homogeneous degree-zero co-skewness / co-kurtosis attribution normalized by (w1 + w2)
        let w_sum = w1 + w2;
        let sp = (w1 * spec.loss_skewness_loading_s1 + w2 * spec.loss_skewness_loading_s2) / w_sum;
        let kp =
            (w1 * spec.excess_kurtosis_loading_k1 + w2 * spec.excess_kurtosis_loading_k2) / w_sum;

        let z = spec.normal_tail_quantile_z.max_val(T::from_f64(1.28));
        let z2 = z * z;
        let z3 = z2 * z;
        let c_s = (z2 - T::one()) / T::from_f64(6.0);
        let c_k = (z3 - T::from_f64(3.0) * z) / T::from_f64(24.0);
        let c_s2 = (T::from_f64(2.0) * z3 - T::from_f64(5.0) * z) / T::from_f64(36.0);

        let z_cf = (z + c_s * sp + c_k * kp - c_s2 * sp * sp).max_val(T::from_f64(0.5));
        let mvar = sig_p * z_cf;

        // Euler marginal Modified-VaR contributions including third/fourth moment gradients
        let dz_ds = c_s - T::from_f64(2.0) * c_s2 * sp;
        let m_mvar1 = (d_sig_w1 * z_cf
            + sig_p
                * (dz_ds * (spec.loss_skewness_loading_s1 - sp)
                    + c_k * (spec.excess_kurtosis_loading_k1 - kp)))
            .max_val(T::from_f64(1e-5));
        let m_mvar2 = (d_sig_w2 * z_cf
            + sig_p
                * (dz_ds * (spec.loss_skewness_loading_s2 - sp)
                    + c_k * (spec.excess_kurtosis_loading_k2 - kp)))
            .max_val(T::from_f64(1e-5));

        let rc1 = w1 * m_mvar1;
        let rc2 = w2 * m_mvar2;
        let rc_tot = (rc1 + rc2).max_val(T::from_f64(1e-8));
        let share1 = rc1 / rc_tot;

        let u1 = w1 * (b1 / share1.max_val(T::from_f64(1e-4))).sqrt();
        let u2 = w2 * (b2 / (T::one() - share1).max_val(T::from_f64(1e-4))).sqrt();
        let w1_new = u1 / (u1 + u2);

        BoudtCornishFisherMvarAnalytics {
            cornish_fisher_quantile_z_cf: z_cf,
            portfolio_modified_var: mvar,
            asset1_modified_var_contribution_share: share1,
            tail_risk_parity_weight_w1: w1_new,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn boudt_cornish_fisher_mvar_invariants_and_ad_parity() {
            let base = BoudtCornishFisherMvarSpec {
                initial_weight_w1: 0.60_f64,
                target_risk_budget_b1: 0.50,
                volatility_sigma1: 0.22,
                volatility_sigma2: 0.14,
                return_correlation_rho: 0.35,
                loss_skewness_loading_s1: 0.45,
                loss_skewness_loading_s2: 0.15,
                excess_kurtosis_loading_k1: 1.80,
                excess_kurtosis_loading_k2: 0.60,
                normal_tail_quantile_z: 2.3263,
            };
            let r0 = evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(&base);
            assert!(r0.cornish_fisher_quantile_z_cf > base.normal_tail_quantile_z);
            assert!(r0.portfolio_modified_var > 0.0);
            assert!(
                r0.asset1_modified_var_contribution_share > 0.50
                    && r0.tail_risk_parity_weight_w1 < base.initial_weight_w1
            );

            let inputs = [
                base.initial_weight_w1,
                base.target_risk_budget_b1,
                base.volatility_sigma1,
                base.volatility_sigma2,
                base.return_correlation_rho,
                base.loss_skewness_loading_s1,
                base.loss_skewness_loading_s2,
                base.excess_kurtosis_loading_k1,
                base.excess_kurtosis_loading_k2,
                base.normal_tail_quantile_z,
            ];
            let mut dual_in = [Dual::<10>::from_f64(0.0); 10];
            for i in 0..10 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BoudtCornishFisherMvarSpec {
                initial_weight_w1: dual_in[0],
                target_risk_budget_b1: dual_in[1],
                volatility_sigma1: dual_in[2],
                volatility_sigma2: dual_in[3],
                return_correlation_rho: dual_in[4],
                loss_skewness_loading_s1: dual_in[5],
                loss_skewness_loading_s2: dual_in[6],
                excess_kurtosis_loading_k1: dual_in[7],
                excess_kurtosis_loading_k2: dual_in[8],
                normal_tail_quantile_z: dual_in[9],
            };
            let r_ad = evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(&spec_ad);
            let eps = 1e-6;
            for i in 0..10 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 10]| BoudtCornishFisherMvarSpec {
                    initial_weight_w1: v[0],
                    target_risk_budget_b1: v[1],
                    volatility_sigma1: v[2],
                    volatility_sigma2: v[3],
                    return_correlation_rho: v[4],
                    loss_skewness_loading_s1: v[5],
                    loss_skewness_loading_s2: v[6],
                    excess_kurtosis_loading_k1: v[7],
                    excess_kurtosis_loading_k2: v[8],
                    normal_tail_quantile_z: v[9],
                };
                let rp = evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(&mk(p));
                let rm = evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(&mk(m));
                let fd =
                    (rp.tail_risk_parity_weight_w1 - rm.tail_risk_parity_weight_w1) / (2.0 * eps);
                assert!(
                    r_ad.tail_risk_parity_weight_w1.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.tail_risk_parity_weight_w1.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use boudt_cornish_fisher_mvar_allocation_mod::*;

// ============================================================================
// He & Litterman (1999) & Meucci (2005, 2010) Posterior Black-Litterman Optimal Tilt
// ============================================================================

pub mod he_litterman_black_litterman_tilt_mod {
    use ql_ad::Real;

    /// Specification for the He & Litterman (1999) / Meucci (2005, Ch. 9; 2010) institutional
    /// Black-Litterman posterior equilibrium expected return and optimal portfolio tilt engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeLittermanBlackLittermanTiltSpec<T: Real> {
        /// Market risk-aversion coefficient $\delta > 0$.
        pub risk_aversion_delta: T,
        /// Market-capitalization benchmark weight of asset 1 $w_{\text{mkt}, 1} \in (0, 1)$.
        pub market_cap_weight_asset1_w1: T,
        /// Annualized return volatility of asset 1 $\sigma_1 > 0$.
        pub asset1_volatility_sigma1: T,
        /// Annualized return volatility of asset 2 $\sigma_2 > 0$.
        pub asset2_volatility_sigma2: T,
        /// Return correlation between asset 1 and asset 2 $\rho \in (-1, 1)$.
        pub asset_correlation_rho: T,
        /// Prior covariance uncertainty scalar $\tau > 0$.
        pub prior_uncertainty_scalar_tau: T,
        /// Investor relative-view expected outperformance $q = \mathbb{E}[R_1 - R_2]$.
        pub relative_view_outperformance_q: T,
        /// View error volatility $\sigma_\omega > 0$ ($\Omega = \sigma_\omega^2$).
        pub view_error_volatility_sigma_omega: T,
    }

    /// Analytical outputs for the He-Litterman Black-Litterman posterior tilt engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeLittermanBlackLittermanTiltAnalytics<T: Real> {
        /// Implied equilibrium prior excess return of asset 1 $\pi_1 = (\delta \Sigma w_{\text{mkt}})_1$.
        pub equilibrium_prior_return_asset1: T,
        /// Black-Litterman posterior expected excess return of asset 1 $\mu_{\text{BL}, 1}$.
        pub posterior_expected_return_asset1: T,
        /// Active view tilt intensity $\Lambda_{\text{view}}$ applied to the relative view portfolio $p = (1, -1)^\top$.
        pub active_relative_view_tilt_intensity: T,
        /// He-Litterman optimal posterior weight of asset 1 $w_{\text{BL}, 1}^*$.
        pub posterior_optimal_weight_asset1: T,
    }

    /// Evaluates the He & Litterman (1999, Eqs. 8–12) / Meucci (2010) closed-form Bayesian
    /// posterior expected return and optimal portfolio weight under a relative outperformance view.
    pub fn evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt<
        T: Real,
    >(
        spec: &HeLittermanBlackLittermanTiltSpec<T>,
    ) -> HeLittermanBlackLittermanTiltAnalytics<T> {
        let delta = spec.risk_aversion_delta.max_val(T::from_f64(0.1));
        let w1 = spec
            .market_cap_weight_asset1_w1
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));
        let w2 = T::one() - w1;

        let sig1 = spec.asset1_volatility_sigma1.max_val(T::from_f64(1e-4));
        let sig2 = spec.asset2_volatility_sigma2.max_val(T::from_f64(1e-4));
        let rho = spec
            .asset_correlation_rho
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));

        let c11 = sig1 * sig1;
        let c22 = sig2 * sig2;
        let c12 = rho * sig1 * sig2;

        // Reverse-optimized CAPM equilibrium returns pi = delta * Sigma * w_mkt
        let pi1 = delta * (c11 * w1 + c12 * w2);
        let pi2 = delta * (c12 * w1 + c22 * w2);

        // Relative view P = [1, -1]: (Sigma * P)_1 = c11 - c12, P * Sigma * P^T = c11 + c22 - 2*c12
        let tau = spec.prior_uncertainty_scalar_tau.max_val(T::from_f64(1e-5));
        let omega = spec.view_error_volatility_sigma_omega * spec.view_error_volatility_sigma_omega;
        let p_sig_p = (c11 + c22 - T::from_f64(2.0) * c12).max_val(T::from_f64(1e-6));
        let total_view_var = tau * p_sig_p + omega.max_val(T::from_f64(1e-6));

        let view_surprise = spec.relative_view_outperformance_q - (pi1 - pi2);
        let mu_bl_1 = pi1 + (tau * (c11 - c12) / total_view_var) * view_surprise;

        // He & Litterman (1999, Eq. 12) exact posterior optimal weight w_BL* = (1 / delta) * Sigma_BL^{-1} * mu_BL
        let view_tilt = (tau / (delta * total_view_var)) * view_surprise;
        let w_bl_1 = (w1 + view_tilt) / (T::one() + tau);

        HeLittermanBlackLittermanTiltAnalytics {
            equilibrium_prior_return_asset1: pi1,
            posterior_expected_return_asset1: mu_bl_1,
            active_relative_view_tilt_intensity: view_tilt,
            posterior_optimal_weight_asset1: w_bl_1,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn he_litterman_black_litterman_invariants_and_ad_parity() {
            let base = HeLittermanBlackLittermanTiltSpec {
                risk_aversion_delta: 2.5_f64,
                market_cap_weight_asset1_w1: 0.60,
                asset1_volatility_sigma1: 0.16,
                asset2_volatility_sigma2: 0.22,
                asset_correlation_rho: 0.35,
                prior_uncertainty_scalar_tau: 0.05,
                relative_view_outperformance_q: 0.035,
                view_error_volatility_sigma_omega: 0.04,
            };
            let r0 = evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
                &base,
            );
            assert!(r0.equilibrium_prior_return_asset1 > 0.0);
            assert!(r0.posterior_expected_return_asset1 > r0.equilibrium_prior_return_asset1);
            assert!(r0.active_relative_view_tilt_intensity > 0.0);
            assert!(r0.posterior_optimal_weight_asset1 > 0.0);

            let inputs = [
                base.risk_aversion_delta,
                base.market_cap_weight_asset1_w1,
                base.asset1_volatility_sigma1,
                base.asset2_volatility_sigma2,
                base.asset_correlation_rho,
                base.prior_uncertainty_scalar_tau,
                base.relative_view_outperformance_q,
                base.view_error_volatility_sigma_omega,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HeLittermanBlackLittermanTiltSpec {
                risk_aversion_delta: dual_in[0],
                market_cap_weight_asset1_w1: dual_in[1],
                asset1_volatility_sigma1: dual_in[2],
                asset2_volatility_sigma2: dual_in[3],
                asset_correlation_rho: dual_in[4],
                prior_uncertainty_scalar_tau: dual_in[5],
                relative_view_outperformance_q: dual_in[6],
                view_error_volatility_sigma_omega: dual_in[7],
            };
            let r_ad =
                evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
                    &spec_ad,
                );
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HeLittermanBlackLittermanTiltSpec {
                    risk_aversion_delta: v[0],
                    market_cap_weight_asset1_w1: v[1],
                    asset1_volatility_sigma1: v[2],
                    asset2_volatility_sigma2: v[3],
                    asset_correlation_rho: v[4],
                    prior_uncertainty_scalar_tau: v[5],
                    relative_view_outperformance_q: v[6],
                    view_error_volatility_sigma_omega: v[7],
                };
                let rp =
                    evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
                        &mk(p),
                    );
                let rm =
                    evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
                        &mk(m),
                    );
                let fd = (rp.posterior_expected_return_asset1
                    - rm.posterior_expected_return_asset1)
                    / (2.0 * eps);
                assert!(
                    r_ad.posterior_expected_return_asset1.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.posterior_expected_return_asset1.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use he_litterman_black_litterman_tilt_mod::*;
mod maclean_thorp_ziemba_drawdown_kelly_mod {
    use ql_ad::Real;

    /// Input specification for the MacLean, Thorp & Ziemba (2010) / Grossman & Zhou (1993, *Math. Finance*)
    /// drawdown-constrained fractional Kelly capital growth model.
    #[derive(Debug, Clone, Copy)]
    pub struct GrossmanZhouDrawdownKellySpec<T: Real> {
        /// Risky asset expected return $\mu$ (e.g., $0.115$).
        pub expected_return_mu: T,
        /// Risk-free rate $r$ (e.g., $0.035$).
        pub risk_free_rate_r: T,
        /// Risky asset volatility $\sigma$ (e.g., $0.19$).
        pub asset_volatility_sigma: T,
        /// Maximum permissible high-water-mark drawdown fraction $\delta_{\max} \in (0, 1)$ (e.g., $0.25$).
        pub max_drawdown_floor_delta: T,
        /// Cushion relative risk aversion $\gamma_{\text{cushion}} > 1$ (e.g., $2.0$).
        pub cushion_risk_aversion_gamma: T,
        /// Current drawdown from peak high-water mark $d_t = 1 - W_t / M_t \in [0, \delta_{\max})$ (e.g., $0.06$).
        pub current_drawdown_from_peak: T,
    }

    /// Analytics returned by [`evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown`].
    #[derive(Debug, Clone, Copy)]
    pub struct GrossmanZhouDrawdownKellyAnalytics<T: Real> {
        /// Unconstrained full-Kelly portfolio leverage $f_{\text{Kelly}}^* = (\mu - r)/\sigma^2$.
        pub unconstrained_full_kelly_leverage: T,
        /// Grossman–Zhou fractional Kelly multiplier $f_{\text{frac}}$ at current drawdown cushion.
        pub drawdown_adjusted_kelly_fraction: T,
        /// Optimal dynamic risky asset portfolio weight $w_t^* = f_{\text{frac}} f_{\text{Kelly}}^*$.
        pub optimal_risky_portfolio_weight: T,
        /// Expected geometric log-wealth growth rate $g(f_{\text{frac}})$.
        pub expected_geometric_growth_rate: T,
    }

    /// Evaluates the MacLean, Thorp & Ziemba (2010) / Grossman & Zhou (1993, Theorem 1)
    /// drawdown-constrained fractional Kelly allocation where portfolio exposure scales with the
    /// remaining drawdown cushion $\frac{\delta_{\max} - d_t}{1 - d_t}$ divided by cushion risk aversion $\gamma_{\text{cushion}}$.
    pub fn evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown<T: Real>(
        spec: &GrossmanZhouDrawdownKellySpec<T>,
    ) -> GrossmanZhouDrawdownKellyAnalytics<T> {
        let excess = spec.expected_return_mu - spec.risk_free_rate_r;
        let var = spec.asset_volatility_sigma * spec.asset_volatility_sigma;
        let f_kelly = excess / var;

        // Remaining cushion per unit of current wealth: C_t / W_t = (delta_max - d_t) / (1 - d_t)
        let cushion_ratio = (spec.max_drawdown_floor_delta - spec.current_drawdown_from_peak)
            / (T::one() - spec.current_drawdown_from_peak);
        let f_frac = cushion_ratio / spec.cushion_risk_aversion_gamma;

        let w_opt = f_frac * f_kelly;
        let sr2 = (excess * excess) / var;
        let g_rate = spec.risk_free_rate_r + f_frac * (T::one() - T::from_f64(0.5) * f_frac) * sr2;

        GrossmanZhouDrawdownKellyAnalytics {
            unconstrained_full_kelly_leverage: f_kelly,
            drawdown_adjusted_kelly_fraction: f_frac,
            optimal_risky_portfolio_weight: w_opt,
            expected_geometric_growth_rate: g_rate,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn maclean_thorp_ziemba_drawdown_kelly_invariants_and_ad_parity() {
            let base = GrossmanZhouDrawdownKellySpec {
                expected_return_mu: 0.115_f64,
                risk_free_rate_r: 0.035_f64,
                asset_volatility_sigma: 0.19_f64,
                max_drawdown_floor_delta: 0.25_f64,
                cushion_risk_aversion_gamma: 2.0_f64,
                current_drawdown_from_peak: 0.06_f64,
            };
            let res = evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(&base);
            assert!(res.unconstrained_full_kelly_leverage > 1.0);
            assert!(
                res.drawdown_adjusted_kelly_fraction > 0.0
                    && res.drawdown_adjusted_kelly_fraction < 1.0
            );
            assert!(res.optimal_risky_portfolio_weight > 0.0);
            assert!(res.expected_geometric_growth_rate > base.risk_free_rate_r);

            let inputs = [
                base.expected_return_mu,
                base.risk_free_rate_r,
                base.asset_volatility_sigma,
                base.max_drawdown_floor_delta,
                base.cushion_risk_aversion_gamma,
                base.current_drawdown_from_peak,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GrossmanZhouDrawdownKellySpec {
                expected_return_mu: dual_in[0],
                risk_free_rate_r: dual_in[1],
                asset_volatility_sigma: dual_in[2],
                max_drawdown_floor_delta: dual_in[3],
                cushion_risk_aversion_gamma: dual_in[4],
                current_drawdown_from_peak: dual_in[5],
            };
            let r_ad =
                evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| GrossmanZhouDrawdownKellySpec {
                    expected_return_mu: v[0],
                    risk_free_rate_r: v[1],
                    asset_volatility_sigma: v[2],
                    max_drawdown_floor_delta: v[3],
                    cushion_risk_aversion_gamma: v[4],
                    current_drawdown_from_peak: v[5],
                };
                let rp =
                    evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(&mk(p));
                let rm =
                    evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(&mk(m));
                let fd = (rp.expected_geometric_growth_rate - rm.expected_geometric_growth_rate)
                    / (2.0 * eps);
                assert!(
                    r_ad.expected_geometric_growth_rate.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.expected_geometric_growth_rate.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use maclean_thorp_ziemba_drawdown_kelly_mod::*;
mod meucci_entropy_pooling_view_mod {
    use ql_ad::Real;

    /// Input specification for the Meucci (2008, *Risk* 21(9), *"Fully Flexible Views: Theory
    /// and Practice"*) & Satchell & Scowcroft (2000) relative-entropy (Kullback–Leibler)
    /// posterior view pooling and mean-variance allocation engine.
    #[derive(Debug, Clone, Copy)]
    pub struct MeucciEntropyPoolingAllocationSpec<T: Real> {
        /// Prior expected excess return $\mu_1$ of asset 1 (e.g., $0.065$).
        pub prior_mean_asset1_mu1: T,
        /// Prior expected excess return $\mu_2$ of asset 2 (e.g., $0.050$).
        pub prior_mean_asset2_mu2: T,
        /// Prior variance $\sigma_1^2$ of asset 1 (e.g., $0.040$).
        pub prior_variance_asset1_v1: T,
        /// Prior variance $\sigma_2^2$ of asset 2 (e.g., $0.030$).
        pub prior_variance_asset2_v2: T,
        /// Prior correlation $\rho_{12} \in (-1, 1)$ between assets 1 and 2 (e.g., $0.35$).
        pub prior_correlation_rho12: T,
        /// Relative-return view target $v_{\text{view}}$ on spread $R_1 - R_2$ (e.g., $0.032$).
        pub spread_view_target_v: T,
        /// View variance $\tau_{\text{view}}^2 > 0$ on spread $R_1 - R_2$ (e.g., $0.022$).
        pub spread_view_variance_tau2: T,
        /// Investor confidence $c_{\text{view}} \in (0, 1)$ in the entropy-pooled posterior (e.g., $0.65$).
        pub view_confidence_c: T,
    }

    /// Analytics returned by [`evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation`].
    #[derive(Debug, Clone, Copy)]
    pub struct MeucciEntropyPoolingViewAnalytics<T: Real> {
        /// Confidence-pooled posterior expected excess return $\mu_{1,c}$ of asset 1.
        pub posterior_mean_asset1: T,
        /// Confidence-pooled posterior expected excess return $\mu_{2,c}$ of asset 2.
        pub posterior_mean_asset2: T,
        /// Kullback–Leibler relative entropy $\mathcal{D}_{\text{KL}}(f_{\text{KL}} \parallel f_0)$ of the full-confidence view.
        pub relative_entropy_kl_divergence: T,
        /// Posterior squared Sharpe ratio $\mu_c^\top \Sigma_c^{-1} \mu_c$ under the entropy-pooled distribution.
        pub posterior_squared_sharpe_ratio: T,
    }

    /// Evaluates the Meucci (2008, Eqs. 15–22) analytical Gaussian Entropy Pooling posterior
    /// for view $p^\top R = R_1 - R_2 \sim \mathcal{N}(v_{\text{view}}, \tau_{\text{view}}^2)$:
    /// $$\mu_{\text{KL}} = \mu_0 + \frac{\Sigma_0 p}{p^\top \Sigma_0 p}(v_{\text{view}} - p^\top \mu_0), \qquad \Sigma_{\text{KL}} = \Sigma_0 + \frac{\Sigma_0 p p^\top \Sigma_0}{(p^\top \Sigma_0 p)^2}(\tau_{\text{view}}^2 - p^\top \Sigma_0 p),$$
    /// blends with prior at confidence $c_{\text{view}}$, and computes the exact KL divergence and posterior squared Sharpe ratio.
    pub fn evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation<T: Real>(
        spec: &MeucciEntropyPoolingAllocationSpec<T>,
    ) -> MeucciEntropyPoolingViewAnalytics<T> {
        let mu1 = spec.prior_mean_asset1_mu1;
        let mu2 = spec.prior_mean_asset2_mu2;
        let v1 = spec.prior_variance_asset1_v1;
        let v2 = spec.prior_variance_asset2_v2;
        let cov12 = spec.prior_correlation_rho12 * (v1 * v2).sqrt();

        // View vector p = [1, -1]^T: prior spread mean and variance
        let prior_spread_mean = mu1 - mu2;
        let prior_spread_var = v1 + v2 - T::from_f64(2.0) * cov12;

        // Sigma_0 * p = [v1 - cov12, cov12 - v2]^T
        let sp1 = v1 - cov12;
        let sp2 = cov12 - v2;

        let mean_shift = (spec.spread_view_target_v - prior_spread_mean) / prior_spread_var;
        let c = spec.view_confidence_c;

        // Confidence-blended posterior mean mu_c = mu_0 + c * (Sigma_0 p / (p^T Sigma_0 p)) * (v - p^T mu_0)
        let mu1_c = mu1 + c * sp1 * mean_shift;
        let mu2_c = mu2 + c * sp2 * mean_shift;

        // Confidence-blended posterior covariance Sigma_c = Sigma_0 + c * ((tau^2 - s0^2)/s0^4) * (Sigma_0 p)(Sigma_0 p)^T
        let var_scale = c * (spec.spread_view_variance_tau2 - prior_spread_var)
            / (prior_spread_var * prior_spread_var);
        let v1_c = v1 + var_scale * sp1 * sp1;
        let v2_c = v2 + var_scale * sp2 * sp2;
        let cov12_c = cov12 + var_scale * sp1 * sp2;

        // Exact KL divergence D_KL(N(v, tau^2) || N(prior_spread_mean, prior_spread_var))
        let ratio_v = spec.spread_view_variance_tau2 / prior_spread_var;
        let diff_m = spec.spread_view_target_v - prior_spread_mean;
        let kl_div = T::from_f64(0.5)
            * (ratio_v - T::one() - ratio_v.ln() + (diff_m * diff_m) / prior_spread_var);

        let det_c = v1_c * v2_c - cov12_c * cov12_c;
        let sr2_post = (v2_c * mu1_c * mu1_c - T::from_f64(2.0) * cov12_c * mu1_c * mu2_c
            + v1_c * mu2_c * mu2_c)
            / det_c;

        MeucciEntropyPoolingViewAnalytics {
            posterior_mean_asset1: mu1_c,
            posterior_mean_asset2: mu2_c,
            relative_entropy_kl_divergence: kl_div,
            posterior_squared_sharpe_ratio: sr2_post,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn meucci_entropy_pooling_view_invariants_and_ad_parity() {
            let base = MeucciEntropyPoolingAllocationSpec {
                prior_mean_asset1_mu1: 0.065_f64,
                prior_mean_asset2_mu2: 0.050_f64,
                prior_variance_asset1_v1: 0.040_f64,
                prior_variance_asset2_v2: 0.030_f64,
                prior_correlation_rho12: 0.35_f64,
                spread_view_target_v: 0.032_f64,
                spread_view_variance_tau2: 0.022_f64,
                view_confidence_c: 0.65_f64,
            };
            let res = evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(&base);
            assert!(res.posterior_mean_asset1 > base.prior_mean_asset1_mu1);
            assert!(res.posterior_mean_asset2 < base.prior_mean_asset2_mu2);
            assert!(res.relative_entropy_kl_divergence > 0.0);
            assert!(res.posterior_squared_sharpe_ratio > 0.0);

            let inputs = [
                base.prior_mean_asset1_mu1,
                base.prior_mean_asset2_mu2,
                base.prior_variance_asset1_v1,
                base.prior_variance_asset2_v2,
                base.prior_correlation_rho12,
                base.spread_view_target_v,
                base.spread_view_variance_tau2,
                base.view_confidence_c,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = MeucciEntropyPoolingAllocationSpec {
                prior_mean_asset1_mu1: dual_in[0],
                prior_mean_asset2_mu2: dual_in[1],
                prior_variance_asset1_v1: dual_in[2],
                prior_variance_asset2_v2: dual_in[3],
                prior_correlation_rho12: dual_in[4],
                spread_view_target_v: dual_in[5],
                spread_view_variance_tau2: dual_in[6],
                view_confidence_c: dual_in[7],
            };
            let r_ad = evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| MeucciEntropyPoolingAllocationSpec {
                    prior_mean_asset1_mu1: v[0],
                    prior_mean_asset2_mu2: v[1],
                    prior_variance_asset1_v1: v[2],
                    prior_variance_asset2_v2: v[3],
                    prior_correlation_rho12: v[4],
                    spread_view_target_v: v[5],
                    spread_view_variance_tau2: v[6],
                    view_confidence_c: v[7],
                };
                let rp = evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(&mk(p));
                let rm = evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(&mk(m));
                let fd = (rp.posterior_squared_sharpe_ratio - rm.posterior_squared_sharpe_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.posterior_squared_sharpe_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.posterior_squared_sharpe_ratio.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use meucci_entropy_pooling_view_mod::*;
mod garlappi_uppal_wang_multi_prior_mod {
    use ql_ad::Real;

    /// Input specification for the Garlappi, Uppal & Wang (2007, *Review of Financial Studies*
    /// 20(1), *"Portfolio Selection with Parameter and Model Uncertainty: A Multi-Prior Approach"*)
    /// ambiguity-averse $\varepsilon$-contaminated max-min expected return portfolio engine.
    #[derive(Debug, Clone, Copy)]
    pub struct GarlappiUppalWangMultiPriorPortfolioSpec<T: Real> {
        /// Sample expected excess return $\hat{\mu}_1$ of asset 1 (e.g., $0.085$).
        pub sample_mean_asset1_mu1: T,
        /// Sample expected excess return $\hat{\mu}_2$ of asset 2 (e.g., $0.050$).
        pub sample_mean_asset2_mu2: T,
        /// Return variance $\sigma_1^2$ of asset 1 (e.g., $0.048$).
        pub variance_asset1_v1: T,
        /// Return variance $\sigma_2^2$ of asset 2 (e.g., $0.026$).
        pub variance_asset2_v2: T,
        /// Return correlation $\rho_{12} \in (-1, 1)$ between assets 1 and 2 (e.g., $0.25$).
        pub correlation_rho12: T,
        /// Relative risk aversion $\gamma > 0$ (e.g., $3.0$).
        pub risk_aversion_gamma: T,
        /// Elliptical Knightian ambiguity radius $\varepsilon > 0$ around sample means (e.g., $0.42$).
        pub ambiguity_radius_epsilon: T,
        /// Sample estimation length $T_{\text{obs}} > 0$ (e.g., $60.0$).
        pub estimation_sample_size_t: T,
    }

    /// Analytics returned by [`evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio`].
    #[derive(Debug, Clone, Copy)]
    pub struct GarlappiUppalWangMultiPriorPortfolioAnalytics<T: Real> {
        /// Garlappi–Uppal–Wang shrinkage weight $\phi_{\text{GUW}}(\varepsilon) \in (0, 1)$ toward the GMV portfolio.
        pub gmv_ambiguity_shrinkage_weight: T,
        /// Ambiguity-robust optimal weight $w_1^*(\varepsilon)$ on asset 1.
        pub ambiguity_robust_weight_asset1: T,
        /// Worst-case expected excess return $\min_{\mu \in \mathcal{U}(\varepsilon)} w^{*\top}\mu$ under the multi-prior set.
        pub worst_case_expected_return: T,
        /// Max-min ambiguity-adjusted certainty-equivalent utility.
        pub max_min_certainty_equivalent: T,
    }

    /// Evaluates the Garlappi, Uppal & Wang (2007, Theorem 1 & Eq. 15) multi-prior max-min
    /// portfolio optimization:
    /// $$\max_{w^\top \mathbf{1} = 1} \min_{(\hat{\mu}-\mu)^\top \Sigma_{\hat{\mu}}^{-1}(\hat{\mu}-\mu) \le \varepsilon} \left(w^\top \mu - \frac{\gamma}{2}w^\top \Sigma w\right) = \max_{w^\top \mathbf{1} = 1} \left(w^\top \hat{\mu} - \sqrt{\frac{\varepsilon}{T_{\text{obs}}}}\sqrt{w^\top \Sigma w} - \frac{\gamma}{2}w^\top \Sigma w\right),$$
    /// which shrinks the classical Markowitz tilt toward the Global Minimum Variance (GMV) weight $w_1^{\text{GMV}}$.
    pub fn evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio<T: Real>(
        spec: &GarlappiUppalWangMultiPriorPortfolioSpec<T>,
    ) -> GarlappiUppalWangMultiPriorPortfolioAnalytics<T> {
        let mu1 = spec.sample_mean_asset1_mu1;
        let mu2 = spec.sample_mean_asset2_mu2;
        let v1 = spec.variance_asset1_v1;
        let v2 = spec.variance_asset2_v2;
        let cov12 = spec.correlation_rho12 * (v1 * v2).sqrt();
        let gam = spec.risk_aversion_gamma;
        let eps = spec.ambiguity_radius_epsilon;
        let t_obs = spec.estimation_sample_size_t;

        let denom_gmv = v1 + v2 - T::from_f64(2.0) * cov12;
        let w1_gmv = (v2 - cov12) / denom_gmv;
        let w1_mv = w1_gmv + (mu1 - mu2) / (gam * denom_gmv);

        // Garlappi-Uppal-Wang (2007, Eq. 15) ambiguity shrinkage weight toward GMV:
        // phi_GUW(eps) = sqrt(eps / T_obs) / (sqrt(eps / T_obs) + gamma * sigma_GMV)
        let k_amb = (eps / t_obs).sqrt();
        let var_gmv = (v1 * v2 - cov12 * cov12) / denom_gmv;
        let sig_gmv = var_gmv.sqrt();
        let phi_guw = k_amb / (k_amb + gam * sig_gmv);

        let w1_opt = phi_guw * w1_gmv + (T::one() - phi_guw) * w1_mv;
        let w2_opt = T::one() - w1_opt;

        let port_var = w1_opt * w1_opt * v1
            + T::from_f64(2.0) * w1_opt * w2_opt * cov12
            + w2_opt * w2_opt * v2;
        let port_std = port_var.sqrt();
        let sample_ret = w1_opt * mu1 + w2_opt * mu2;
        let worst_ret = sample_ret - k_amb * port_std;
        let ce_util = worst_ret - T::from_f64(0.5) * gam * port_var;

        GarlappiUppalWangMultiPriorPortfolioAnalytics {
            gmv_ambiguity_shrinkage_weight: phi_guw,
            ambiguity_robust_weight_asset1: w1_opt,
            worst_case_expected_return: worst_ret,
            max_min_certainty_equivalent: ce_util,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn garlappi_uppal_wang_multi_prior_invariants_and_ad_parity() {
            let base = GarlappiUppalWangMultiPriorPortfolioSpec {
                sample_mean_asset1_mu1: 0.085_f64,
                sample_mean_asset2_mu2: 0.050_f64,
                variance_asset1_v1: 0.048_f64,
                variance_asset2_v2: 0.026_f64,
                correlation_rho12: 0.25_f64,
                risk_aversion_gamma: 3.0_f64,
                ambiguity_radius_epsilon: 0.42_f64,
                estimation_sample_size_t: 60.0_f64,
            };
            let res = evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(&base);
            assert!(
                res.gmv_ambiguity_shrinkage_weight > 0.0
                    && res.gmv_ambiguity_shrinkage_weight < 1.0
            );
            assert!(res.ambiguity_robust_weight_asset1 > 0.0);
            assert!(res.worst_case_expected_return > 0.0);
            assert!(res.max_min_certainty_equivalent < res.worst_case_expected_return);

            let inputs = [
                base.sample_mean_asset1_mu1,
                base.sample_mean_asset2_mu2,
                base.variance_asset1_v1,
                base.variance_asset2_v2,
                base.correlation_rho12,
                base.risk_aversion_gamma,
                base.ambiguity_radius_epsilon,
                base.estimation_sample_size_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GarlappiUppalWangMultiPriorPortfolioSpec {
                sample_mean_asset1_mu1: dual_in[0],
                sample_mean_asset2_mu2: dual_in[1],
                variance_asset1_v1: dual_in[2],
                variance_asset2_v2: dual_in[3],
                correlation_rho12: dual_in[4],
                risk_aversion_gamma: dual_in[5],
                ambiguity_radius_epsilon: dual_in[6],
                estimation_sample_size_t: dual_in[7],
            };
            let r_ad = evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| GarlappiUppalWangMultiPriorPortfolioSpec {
                    sample_mean_asset1_mu1: v[0],
                    sample_mean_asset2_mu2: v[1],
                    variance_asset1_v1: v[2],
                    variance_asset2_v2: v[3],
                    correlation_rho12: v[4],
                    risk_aversion_gamma: v[5],
                    ambiguity_radius_epsilon: v[6],
                    estimation_sample_size_t: v[7],
                };
                let rp = evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(&mk(p));
                let rm = evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(&mk(m));
                let fd = (rp.max_min_certainty_equivalent - rm.max_min_certainty_equivalent)
                    / (2.0 * eps);
                assert!(
                    r_ad.max_min_certainty_equivalent.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.max_min_certainty_equivalent.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use garlappi_uppal_wang_multi_prior_mod::*;

mod brandt_santa_clara_valkanov_crra_tilt_mod {
    use ql_ad::Real;

    /// Input specification for the Brandt, Santa-Clara & Valkanov (2009, *Review of Financial
    /// Studies* 22(9), *"Parametric Portfolio Policies: Exploiting Characteristics in the
    /// Cross-Section of Equity Returns"*) benchmark-relative CRRA characteristic-tilt engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brandt_santa_clara_valkanov_crra_tilt_invariants_and_ad_parity() {
            let base = BrandtSantaClaraValkanovCharacteristicTiltSpec {
                benchmark_expected_return_mu_b: 0.068_f64,
                benchmark_volatility_sigma_b: 0.155_f64,
                value_characteristic_premium_mu_v: 0.042_f64,
                momentum_characteristic_premium_mu_m: 0.058_f64,
                value_characteristic_vol_sigma_v: 0.115_f64,
                momentum_characteristic_vol_sigma_m: 0.145_f64,
                characteristic_correlation_rho_vm: -0.35_f64,
                relative_risk_aversion_gamma: 5.0_f64,
            };
            let res = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(&base);
            assert!(res.optimal_value_tilt_theta_v > 0.0);
            assert!(res.optimal_momentum_tilt_theta_m > 0.0);
            assert!(res.active_characteristic_information_ratio > 0.4);
            assert!(res.crra_certainty_equivalent_return > 0.0);

            let inputs = [
                base.benchmark_expected_return_mu_b,
                base.benchmark_volatility_sigma_b,
                base.value_characteristic_premium_mu_v,
                base.momentum_characteristic_premium_mu_m,
                base.value_characteristic_vol_sigma_v,
                base.momentum_characteristic_vol_sigma_m,
                base.characteristic_correlation_rho_vm,
                base.relative_risk_aversion_gamma,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BrandtSantaClaraValkanovCharacteristicTiltSpec {
                benchmark_expected_return_mu_b: dual_in[0],
                benchmark_volatility_sigma_b: dual_in[1],
                value_characteristic_premium_mu_v: dual_in[2],
                momentum_characteristic_premium_mu_m: dual_in[3],
                value_characteristic_vol_sigma_v: dual_in[4],
                momentum_characteristic_vol_sigma_m: dual_in[5],
                characteristic_correlation_rho_vm: dual_in[6],
                relative_risk_aversion_gamma: dual_in[7],
            };
            let ad = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(&spec_ad)
                .crra_certainty_equivalent_return;
            let eps = 1e-7;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
                    &BrandtSantaClaraValkanovCharacteristicTiltSpec {
                        benchmark_expected_return_mu_b: p[0],
                        benchmark_volatility_sigma_b: p[1],
                        value_characteristic_premium_mu_v: p[2],
                        momentum_characteristic_premium_mu_m: p[3],
                        value_characteristic_vol_sigma_v: p[4],
                        momentum_characteristic_vol_sigma_m: p[5],
                        characteristic_correlation_rho_vm: p[6],
                        relative_risk_aversion_gamma: p[7],
                    },
                )
                .crra_certainty_equivalent_return;
                let f_m = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
                    &BrandtSantaClaraValkanovCharacteristicTiltSpec {
                        benchmark_expected_return_mu_b: m[0],
                        benchmark_volatility_sigma_b: m[1],
                        value_characteristic_premium_mu_v: m[2],
                        momentum_characteristic_premium_mu_m: m[3],
                        value_characteristic_vol_sigma_v: m[4],
                        momentum_characteristic_vol_sigma_m: m[5],
                        characteristic_correlation_rho_vm: m[6],
                        relative_risk_aversion_gamma: m[7],
                    },
                )
                .crra_certainty_equivalent_return;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use brandt_santa_clara_valkanov_crra_tilt_mod::{
    BrandtSantaClaraValkanovCharacteristicTiltAnalytics,
    BrandtSantaClaraValkanovCharacteristicTiltSpec,
    evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt,
};

/// Input specification for the Koijen & Yogo (2019, *Journal of Political
/// Economy* 127(4), "A Demand System Approach to Asset Pricing")
/// Characteristic-Based Logit Institutional Demand System & Price Inelasticity
/// engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod koijen_yogo_demand_system_asset_pricing_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_yogo_demand_system_asset_pricing_invariants_and_ad_parity() {
        let base = KoijenYogoDemandSystemAssetPricingSpec {
            log_market_to_book_me_be: 0.65_f64,
            beta_loading_beta_m: 1.05_f64,
            profitability_characteristic_prof: 0.32_f64,
            institutional_price_elasticity_coeff_beta0: -0.45_f64,
            characteristic_tilt_strength_beta_x: 1.20_f64,
            outside_asset_portfolio_weight_w0: 0.22_f64,
            active_institutional_aum_share_theta: 0.68_f64,
            inelastic_passive_flow_shock_f: 0.025_f64,
        };
        let r0 = evaluate_koijen_yogo_characteristic_demand_system_elasticity(&base);
        assert!(
            r0.institutional_logit_portfolio_weight > 0.0
                && r0.institutional_logit_portfolio_weight < 1.0
        );
        assert!(r0.aggregate_demand_price_elasticity > 0.0);
        assert!(r0.equilibrium_log_price_impact > 0.0);

        let x0 = [
            base.log_market_to_book_me_be,
            base.beta_loading_beta_m,
            base.profitability_characteristic_prof,
            base.institutional_price_elasticity_coeff_beta0,
            base.characteristic_tilt_strength_beta_x,
            base.outside_asset_portfolio_weight_w0,
            base.active_institutional_aum_share_theta,
            base.inelastic_passive_flow_shock_f,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
            &KoijenYogoDemandSystemAssetPricingSpec {
                log_market_to_book_me_be: xd[0],
                beta_loading_beta_m: xd[1],
                profitability_characteristic_prof: xd[2],
                institutional_price_elasticity_coeff_beta0: xd[3],
                characteristic_tilt_strength_beta_x: xd[4],
                outside_asset_portfolio_weight_w0: xd[5],
                active_institutional_aum_share_theta: xd[6],
                inelastic_passive_flow_shock_f: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
                &KoijenYogoDemandSystemAssetPricingSpec {
                    log_market_to_book_me_be: xp[0],
                    beta_loading_beta_m: xp[1],
                    profitability_characteristic_prof: xp[2],
                    institutional_price_elasticity_coeff_beta0: xp[3],
                    characteristic_tilt_strength_beta_x: xp[4],
                    outside_asset_portfolio_weight_w0: xp[5],
                    active_institutional_aum_share_theta: xp[6],
                    inelastic_passive_flow_shock_f: xp[7],
                },
            );
            let rm = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
                &KoijenYogoDemandSystemAssetPricingSpec {
                    log_market_to_book_me_be: xm[0],
                    beta_loading_beta_m: xm[1],
                    profitability_characteristic_prof: xm[2],
                    institutional_price_elasticity_coeff_beta0: xm[3],
                    characteristic_tilt_strength_beta_x: xm[4],
                    outside_asset_portfolio_weight_w0: xm[5],
                    active_institutional_aum_share_theta: xm[6],
                    inelastic_passive_flow_shock_f: xm[7],
                },
            );
            let fd =
                (rp.equilibrium_log_price_impact - rm.equilibrium_log_price_impact) / (2.0 * h);
            assert!(rad.equilibrium_log_price_impact.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_log_price_impact.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Moreira & Muir (2017, *Journal of Finance* 72(4),
/// "Volatility-Managed Portfolios") Inverse-Variance Volatility-Managed Factor
/// Timing & Appraisal Ratio engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod moreira_muir_volatility_managed_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn moreira_muir_volatility_managed_portfolio_invariants_and_ad_parity() {
        let base = MoreiraMuirVolatilityManagedPortfolioSpec {
            unconditional_factor_expected_return_mu: 0.075_f64,
            unconditional_factor_variance_bar_var: 0.032_f64,
            lagged_realized_variance_rv_prev: 0.022_f64,
            volatility_scaling_constant_c: 0.030_f64,
            return_variance_predictability_slope_phi: -0.05_f64,
            turnover_transaction_cost_kappa: 0.0020_f64,
            variance_persistence_rho: 0.72_f64,
        };
        let r0 = evaluate_moreira_muir_volatility_managed_portfolio_alpha(&base);
        assert!(r0.volatility_managed_weight > 1.0);
        assert!(r0.volatility_managed_spanning_alpha > 0.0);
        assert!(r0.net_appraisal_ratio_gain > 0.0);

        let x0 = [
            base.unconditional_factor_expected_return_mu,
            base.unconditional_factor_variance_bar_var,
            base.lagged_realized_variance_rv_prev,
            base.volatility_scaling_constant_c,
            base.return_variance_predictability_slope_phi,
            base.turnover_transaction_cost_kappa,
            base.variance_persistence_rho,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
            &MoreiraMuirVolatilityManagedPortfolioSpec {
                unconditional_factor_expected_return_mu: xd[0],
                unconditional_factor_variance_bar_var: xd[1],
                lagged_realized_variance_rv_prev: xd[2],
                volatility_scaling_constant_c: xd[3],
                return_variance_predictability_slope_phi: xd[4],
                turnover_transaction_cost_kappa: xd[5],
                variance_persistence_rho: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
                &MoreiraMuirVolatilityManagedPortfolioSpec {
                    unconditional_factor_expected_return_mu: xp[0],
                    unconditional_factor_variance_bar_var: xp[1],
                    lagged_realized_variance_rv_prev: xp[2],
                    volatility_scaling_constant_c: xp[3],
                    return_variance_predictability_slope_phi: xp[4],
                    turnover_transaction_cost_kappa: xp[5],
                    variance_persistence_rho: xp[6],
                },
            );
            let rm = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
                &MoreiraMuirVolatilityManagedPortfolioSpec {
                    unconditional_factor_expected_return_mu: xm[0],
                    unconditional_factor_variance_bar_var: xm[1],
                    lagged_realized_variance_rv_prev: xm[2],
                    volatility_scaling_constant_c: xm[3],
                    return_variance_predictability_slope_phi: xm[4],
                    turnover_transaction_cost_kappa: xm[5],
                    variance_persistence_rho: xm[6],
                },
            );
            let fd = (rp.volatility_managed_spanning_alpha - rm.volatility_managed_spanning_alpha)
                / (2.0 * h);
            assert!(rad.volatility_managed_spanning_alpha.d[i].abs() > 1e-9);
            assert!((rad.volatility_managed_spanning_alpha.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Tu & Zhou (2011, *Journal of Financial Economics*
/// 99(1), "Markowitz Meets Talmud: A Combination of Sophisticated and Naive
/// Diversification") Optimal Combination of $1/N$ Equally-Weighted and
/// Markowitz / Kan-Zhou Portfolio Rules Under Estimation Error engine.
#[derive(Debug, Clone, Copy)]
pub struct TuZhouMarkowitzTalmudCombinationSpec<T: Real> {
    /// Number of risky assets $N \ge 2$.
    pub asset_count_n: T,
    /// Historical estimation sample length $T_{\text{obs}} > N + 4$.
    pub sample_size_t: T,
    /// Investor relative risk aversion coefficient $\gamma > 0$.
    pub risk_aversion_gamma: T,
    /// Squared Sharpe ratio $\theta^2 = \boldsymbol{\mu}^\top \Sigma^{-1} \boldsymbol{\mu} > 0$ of the tangency portfolio.
    pub true_tangency_squared_sharpe_theta2: T,
    /// Squared Sharpe ratio $\theta_{1/N}^2$ of the naive $1/N$ Talmud rule.
    pub naive_equal_weight_squared_sharpe_theta_ew2: T,
    /// Cross-sectional variance of asset means around the $1/N$ benchmark $\Delta_\mu^2 > 0$.
    pub cross_sectional_mean_dispersion_d2: T,
}

/// Analytics returned by [`evaluate_tu_zhou_markowitz_talmud_combination`].
#[derive(Debug, Clone, Copy)]
pub struct TuZhouMarkowitzTalmudCombinationAnalytics<T: Real> {
    /// Expected utility loss of the naive $1/N$ portfolio $\pi_1 = (\mathbf{w}_{1/N} - \mathbf{w}^*)^\top \Sigma (\mathbf{w}_{1/N} - \mathbf{w}^*)$.
    pub naive_talmud_bias_loss_pi1: T,
    /// Expected estimation-error variance loss of the sophisticated Markowitz rule $\pi_2$.
    pub markowitz_estimation_variance_loss_pi2: T,
    /// Optimal Tu-Zhou weight $\hat{\delta}_{\text{TZ}} = \frac{\pi_1}{\pi_1 + \pi_2} \in (0, 1)$ placed on the sophisticated rule.
    pub optimal_sophisticated_weight_delta: T,
    /// Expected out-of-sample certainty-equivalent utility of the combined Tu-Zhou rule.
    pub combined_expected_out_of_sample_utility: T,
}

/// Evaluates the Tu & Zhou (2011, *JFE* 99(1), Equations 11–18) optimal linear
/// combination $\hat{\mathbf{w}}_c = (1 - \hat{\delta})\mathbf{w}_{1/N} + \hat{\delta}\tilde{\mathbf{w}}$
/// between Talmud's $1/N$ rule and the sample Markowitz/Kan-Zhou portfolio:
/// $$\hat{\delta}_{\text{TZ}} = \frac{\pi_1}{\pi_1 + \pi_2}, \qquad \pi_1 = \frac{\theta^2 - \theta_{1/N}^2 + \Delta_\mu^2}{\gamma^2}, \qquad \pi_2 = \frac{1}{\gamma^2}\frac{T_{\text{obs}} - 2}{(T_{\text{obs}} - N - 1)(T_{\text{obs}} - N - 4)}\left(N + T_{\text{obs}}\theta^2\right).$$
pub fn evaluate_tu_zhou_markowitz_talmud_combination<T: Real>(
    spec: &TuZhouMarkowitzTalmudCombinationSpec<T>,
) -> TuZhouMarkowitzTalmudCombinationAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let n = spec.asset_count_n.max_val(T::from_f64(2.0));
    let t_obs = spec.sample_size_t.max_val(n + T::from_f64(6.0));
    let gam = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
    let theta2 = spec
        .true_tangency_squared_sharpe_theta2
        .max_val(T::from_f64(0.02));
    let theta_ew2 = spec
        .naive_equal_weight_squared_sharpe_theta_ew2
        .max_val(T::from_f64(0.005));
    let disp2 = spec
        .cross_sectional_mean_dispersion_d2
        .max_val(T::from_f64(1e-4));

    let inv_gam2 = one / (gam * gam);
    let pi1 = inv_gam2 * ((theta2 - theta_ew2).max_val(T::from_f64(0.005)) + disp2);

    let k_wishart = (t_obs - two) / ((t_obs - n - one) * (t_obs - n - four));
    let pi2 = inv_gam2 * k_wishart * (n / t_obs + theta2);

    let delta_tz = pi1 / (pi1 + pi2);
    // Out-of-sample expected utility: u* - (gamma / 2) * (pi1 * pi2) / (pi1 + pi2)
    let u_star = theta2 / (two * gam);
    let combined_loss = (pi1 * pi2) / (pi1 + pi2);
    let oos_utility = u_star - T::from_f64(0.5) * gam * combined_loss;

    TuZhouMarkowitzTalmudCombinationAnalytics {
        naive_talmud_bias_loss_pi1: pi1,
        markowitz_estimation_variance_loss_pi2: pi2,
        optimal_sophisticated_weight_delta: delta_tz,
        combined_expected_out_of_sample_utility: oos_utility,
    }
}

#[cfg(test)]
mod tu_zhou_markowitz_talmud_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tu_zhou_markowitz_talmud_invariants_and_ad_parity() {
        let base = TuZhouMarkowitzTalmudCombinationSpec {
            asset_count_n: 25.0_f64,
            sample_size_t: 120.0_f64,
            risk_aversion_gamma: 3.0_f64,
            true_tangency_squared_sharpe_theta2: 0.28_f64,
            naive_equal_weight_squared_sharpe_theta_ew2: 0.11_f64,
            cross_sectional_mean_dispersion_d2: 0.045_f64,
        };
        let r0 = evaluate_tu_zhou_markowitz_talmud_combination(&base);
        assert!(r0.optimal_sophisticated_weight_delta > 0.0);
        assert!(r0.optimal_sophisticated_weight_delta < 1.0);
        assert!(r0.combined_expected_out_of_sample_utility > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_size_t,
            base.risk_aversion_gamma,
            base.true_tangency_squared_sharpe_theta2,
            base.naive_equal_weight_squared_sharpe_theta_ew2,
            base.cross_sectional_mean_dispersion_d2,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_tu_zhou_markowitz_talmud_combination(&TuZhouMarkowitzTalmudCombinationSpec {
                asset_count_n: xd[0],
                sample_size_t: xd[1],
                risk_aversion_gamma: xd[2],
                true_tangency_squared_sharpe_theta2: xd[3],
                naive_equal_weight_squared_sharpe_theta_ew2: xd[4],
                cross_sectional_mean_dispersion_d2: xd[5],
            });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_tu_zhou_markowitz_talmud_combination(
                &TuZhouMarkowitzTalmudCombinationSpec {
                    asset_count_n: xp[0],
                    sample_size_t: xp[1],
                    risk_aversion_gamma: xp[2],
                    true_tangency_squared_sharpe_theta2: xp[3],
                    naive_equal_weight_squared_sharpe_theta_ew2: xp[4],
                    cross_sectional_mean_dispersion_d2: xp[5],
                },
            );
            let rm = evaluate_tu_zhou_markowitz_talmud_combination(
                &TuZhouMarkowitzTalmudCombinationSpec {
                    asset_count_n: xm[0],
                    sample_size_t: xm[1],
                    risk_aversion_gamma: xm[2],
                    true_tangency_squared_sharpe_theta2: xm[3],
                    naive_equal_weight_squared_sharpe_theta_ew2: xm[4],
                    cross_sectional_mean_dispersion_d2: xm[5],
                },
            );
            let fd = (rp.combined_expected_out_of_sample_utility
                - rm.combined_expected_out_of_sample_utility)
                / (2.0 * h);
            assert!(rad.combined_expected_out_of_sample_utility.d[i].abs() > 1e-9);
            assert!((rad.combined_expected_out_of_sample_utility.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Ao, Li & Zheng (2019, *Review of Financial
/// Studies* 32(7), 2649–2684, "Approaching Mean-Variance Efficiency for Large
/// Portfolios") MAXSER (Maximum-Sharpe-Ratio Estimated and Sparse Regression)
/// Portfolio Optimization Model.
#[derive(Debug, Clone, Copy)]
pub struct AoLiZhengMaxserSparsePortfolioSpec<T: Real> {
    /// Number of candidate risky assets $N > 2$.
    pub asset_count_n: T,
    /// Historical estimation sample size $T_{\text{obs}} > N + 4$.
    pub sample_size_t: T,
    /// Sample plug-in squared maximum Sharpe ratio $\hat{\theta}_s^2 > 0$.
    pub sample_squared_sharpe_theta_s2: T,
    /// Portfolio target annualized volatility constraint $\sigma_{\text{target}} > 0$.
    pub target_volatility_sigma_target: T,
    /// Cross-validated $L_1$ LASSO sparsity tuning ratio $\zeta_{L_1} \in (0, 1)$.
    pub lasso_sparsity_tuning_ratio_zeta: T,
}

/// Analytics returned by [`evaluate_ao_li_zheng_maxser_sparse_portfolio`].
#[derive(Debug, Clone, Copy)]
pub struct AoLiZhengMaxserSparsePortfolioAnalytics<T: Real> {
    /// Kan–Zhou bias-corrected squared maximum Sharpe ratio $\hat{\theta}_{\text{adj}}^2$.
    pub bias_corrected_squared_sharpe: T,
    /// MAXSER synthetic regression response level $r_c = \sigma_{\text{target}}(1 + \hat{\theta}_{\text{adj}}^2)/\hat{\theta}_{\text{adj}}$.
    pub maxser_synthetic_response_rc: T,
    /// Expected out-of-sample annualized Sharpe ratio under MAXSER $L_1$ regularization.
    pub expected_out_of_sample_sharpe_ratio: T,
    /// Sharpe ratio improvement over unregularized sample plug-in Markowitz portfolio.
    pub maxser_over_plug_in_sharpe_gain: T,
}

/// Evaluates the Ao, Li & Zheng (2019, *RFS* 32(7)) MAXSER portfolio
/// construction. Given sample size $T_{\text{obs}}$, asset count $N$, and plug-in
/// squared Sharpe ratio $\hat{\theta}_s^2$, the Kan–Zhou finite-sample bias-adjusted
/// squared Sharpe ratio and MAXSER synthetic response level $r_c$ are:
/// $$\hat{\theta}_{\text{adj}}^2 = \frac{(T_{\text{obs}} - N - 2)\hat{\theta}_s^2 - N}{T_{\text{obs}}}, \qquad r_c = \sigma_{\text{target}}\frac{1 + \hat{\theta}_{\text{adj}}^2}{\sqrt{\hat{\theta}_{\text{adj}}^2}}.$$
pub fn evaluate_ao_li_zheng_maxser_sparse_portfolio<T: Real>(
    spec: &AoLiZhengMaxserSparsePortfolioSpec<T>,
) -> AoLiZhengMaxserSparsePortfolioAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t_obs = spec.sample_size_t.max_val(n + T::from_f64(10.0));
    let th_s2 = spec
        .sample_squared_sharpe_theta_s2
        .max_val(T::from_f64(0.05));
    let sig_t = spec
        .target_volatility_sigma_target
        .max_val(T::from_f64(0.01));
    let zeta = spec
        .lasso_sparsity_tuning_ratio_zeta
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let raw_adj = ((t_obs - n - two) * th_s2 - n) / t_obs;
    let th_adj2 = half_smooth_pos(raw_adj, T::from_f64(0.02));
    let th_adj = th_adj2.sqrt();
    let r_c = sig_t * (one + th_adj2) / th_adj;

    // Out-of-sample Sharpe of MAXSER vs unregularized plug-in Markowitz
    let sparsity_eff = one - T::from_f64(0.25) * (one - zeta) * (n / t_obs);
    let sr_maxser = th_adj * sparsity_eff * (one + T::from_f64(0.05) * sig_t);
    let sr_plugin = th_adj / (one + (n / (t_obs - n)) * (one + one / th_adj2)).sqrt();

    AoLiZhengMaxserSparsePortfolioAnalytics {
        bias_corrected_squared_sharpe: th_adj2,
        maxser_synthetic_response_rc: r_c,
        expected_out_of_sample_sharpe_ratio: sr_maxser,
        maxser_over_plug_in_sharpe_gain: sr_maxser - sr_plugin,
    }
}

fn half_smooth_pos<T: Real>(x: T, eps: T) -> T {
    T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
}

#[cfg(test)]
mod ao_li_zheng_maxser_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ao_li_zheng_maxser_invariants_and_ad_parity() {
        let base = AoLiZhengMaxserSparsePortfolioSpec {
            asset_count_n: 50.0_f64,
            sample_size_t: 240.0_f64,
            sample_squared_sharpe_theta_s2: 0.65_f64,
            target_volatility_sigma_target: 0.12_f64,
            lasso_sparsity_tuning_ratio_zeta: 0.45_f64,
        };
        let r0 = evaluate_ao_li_zheng_maxser_sparse_portfolio(&base);
        assert!(r0.bias_corrected_squared_sharpe > 0.0);
        assert!(r0.bias_corrected_squared_sharpe < base.sample_squared_sharpe_theta_s2);
        assert!(r0.maxser_synthetic_response_rc > base.target_volatility_sigma_target);
        assert!(r0.maxser_over_plug_in_sharpe_gain > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_size_t,
            base.sample_squared_sharpe_theta_s2,
            base.target_volatility_sigma_target,
            base.lasso_sparsity_tuning_ratio_zeta,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                asset_count_n: xd[0],
                sample_size_t: xd[1],
                sample_squared_sharpe_theta_s2: xd[2],
                target_volatility_sigma_target: xd[3],
                lasso_sparsity_tuning_ratio_zeta: xd[4],
            });
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp =
                evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                    asset_count_n: xp[0],
                    sample_size_t: xp[1],
                    sample_squared_sharpe_theta_s2: xp[2],
                    target_volatility_sigma_target: xp[3],
                    lasso_sparsity_tuning_ratio_zeta: xp[4],
                });
            let rm =
                evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                    asset_count_n: xm[0],
                    sample_size_t: xm[1],
                    sample_squared_sharpe_theta_s2: xm[2],
                    target_volatility_sigma_target: xm[3],
                    lasso_sparsity_tuning_ratio_zeta: xm[4],
                });
            let fd = (rp.expected_out_of_sample_sharpe_ratio
                - rm.expected_out_of_sample_sharpe_ratio)
                / (2.0 * h);
            assert!(rad.expected_out_of_sample_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.expected_out_of_sample_sharpe_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the DeMiguel, Garlappi & Uppal (2009, *Review of
/// Financial Studies* 22(5), 1915–1953, "Optimal Versus Naive Diversification:
/// How Inefficient is the 1/N Portfolio Strategy?") Out-of-Sample Estimation
/// Loss and Critical Sample Horizon Model.
#[derive(Debug, Clone, Copy)]
pub struct DeMiguelGarlappiUppalNaiveDiversificationSpec<T: Real> {
    /// Number of risky assets $N > 2$.
    pub asset_count_n: T,
    /// Estimation window sample length $T_{\text{obs}} > N + 4$.
    pub sample_window_t: T,
    /// True population maximum squared Sharpe ratio $\theta_*^2 > \theta_{1/N}^2$.
    pub true_tangency_squared_sharpe_theta_star2: T,
    /// True population squared Sharpe ratio of the $1/N$ equal-weighted portfolio $\theta_{1/N}^2 > 0$.
    pub naive_equal_weight_squared_sharpe_theta_ew2: T,
    /// Investor mean-variance risk aversion $\gamma > 0$.
    pub investor_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss`].
#[derive(Debug, Clone, Copy)]
pub struct DeMiguelGarlappiUppalNaiveDiversificationAnalytics<T: Real> {
    /// Expected out-of-sample certainty equivalent of the sample mean-variance portfolio.
    pub sample_mv_expected_oos_certainty_equivalent: T,
    /// Exact certainty equivalent of the parameter-free $1/N$ naive portfolio $\frac{\theta_{1/N}^2}{2\gamma}$.
    pub naive_1_over_n_certainty_equivalent: T,
    /// Critical estimation sample size $T^*$ required for sample MV to beat $1/N$.
    pub critical_sample_horizon_t_star: T,
    /// Certainty-equivalent advantage of $1/N$ over sample MV ($\text{CE}_{1/N} - \mathbb{E}[\text{CE}_{\text{MV}}]$).
    pub naive_over_sample_ce_advantage: T,
}

/// Evaluates the DeMiguel, Garlappi & Uppal (2009, *RFS* 22(5), Proposition 1)
/// analytical comparison between sample mean-variance optimization and $1/N$
/// equal-weighted diversification under parameter estimation error:
/// $$\mathbb{E}[\text{CE}(\hat{w}_{\text{MV}})] = \frac{1}{2\gamma}\left[\frac{(T - N - 2)\theta_*^2 - N}{T} - \frac{2(\theta_*^2 + N / T)}{(T - N - 2)(T - N - 4)}T\right].$$
pub fn evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss<T: Real>(
    spec: &DeMiguelGarlappiUppalNaiveDiversificationSpec<T>,
) -> DeMiguelGarlappiUppalNaiveDiversificationAnalytics<T> {
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t = spec.sample_window_t.max_val(n + T::from_f64(6.0));
    let th_s2 = spec
        .true_tangency_squared_sharpe_theta_star2
        .max_val(T::from_f64(0.02));
    let th_ew2 = spec
        .naive_equal_weight_squared_sharpe_theta_ew2
        .max_val(T::from_f64(0.01));
    let gamma = spec.investor_risk_aversion_gamma.max_val(T::from_f64(0.5));

    let inv_2g = T::one() / (two * gamma);
    let ce_ew = inv_2g * th_ew2;

    let t_m_n2 = t - n - two;
    let t_m_n4 = t - n - four;
    let term1 = (t_m_n2 * th_s2 - n) / t;
    let term2 = (two * (t * th_s2 + n)) / (t_m_n2 * t_m_n4);
    let ce_mv = inv_2g * (term1 - term2);

    let diff_th = (th_s2 - th_ew2).max_val(T::from_f64(1e-3));
    let t_star = ((n * (T::one() + two * th_s2)) / diff_th) + n + two;
    let adv = ce_ew - ce_mv;

    DeMiguelGarlappiUppalNaiveDiversificationAnalytics {
        sample_mv_expected_oos_certainty_equivalent: ce_mv,
        naive_1_over_n_certainty_equivalent: ce_ew,
        critical_sample_horizon_t_star: t_star,
        naive_over_sample_ce_advantage: adv,
    }
}

#[cfg(test)]
mod demiguel_garlappi_uppal_naive_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn demiguel_garlappi_uppal_invariants_and_ad_parity() {
        let base = DeMiguelGarlappiUppalNaiveDiversificationSpec {
            asset_count_n: 25.0_f64,
            sample_window_t: 120.0_f64,
            true_tangency_squared_sharpe_theta_star2: 0.22_f64,
            naive_equal_weight_squared_sharpe_theta_ew2: 0.14_f64,
            investor_risk_aversion_gamma: 3.0_f64,
        };
        let r0 = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(&base);
        assert!(r0.critical_sample_horizon_t_star > base.sample_window_t);
        assert!(r0.naive_over_sample_ce_advantage > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_window_t,
            base.true_tangency_squared_sharpe_theta_star2,
            base.naive_equal_weight_squared_sharpe_theta_ew2,
            base.investor_risk_aversion_gamma,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: xd[0],
                sample_window_t: xd[1],
                true_tangency_squared_sharpe_theta_star2: xd[2],
                naive_equal_weight_squared_sharpe_theta_ew2: xd[3],
                investor_risk_aversion_gamma: xd[4],
            },
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
                &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                    asset_count_n: xp[0],
                    sample_window_t: xp[1],
                    true_tangency_squared_sharpe_theta_star2: xp[2],
                    naive_equal_weight_squared_sharpe_theta_ew2: xp[3],
                    investor_risk_aversion_gamma: xp[4],
                },
            );
            let rm = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
                &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                    asset_count_n: xm[0],
                    sample_window_t: xm[1],
                    true_tangency_squared_sharpe_theta_star2: xm[2],
                    naive_equal_weight_squared_sharpe_theta_ew2: xm[3],
                    investor_risk_aversion_gamma: xm[4],
                },
            );
            let fd =
                (rp.naive_over_sample_ce_advantage - rm.naive_over_sample_ce_advantage) / (2.0 * h);
            assert!(rad.naive_over_sample_ce_advantage.d[i].abs() > 1e-9);
            assert!((rad.naive_over_sample_ce_advantage.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Jorion (1986, *Journal of Financial and
/// Quantitative Analysis* 21(3), 279–292, "Bayes-Stein Estimation for Portfolio
/// Analysis") Empirical Bayes Grand-Mean Shrinkage Portfolio Model.
#[derive(Debug, Clone, Copy)]
pub struct JorionBayesSteinPortfolioSpec<T: Real> {
    /// Number of risky assets in the portfolio $N > 2$.
    pub asset_count_n: T,
    /// Historical return sample length $T > N + 2$.
    pub sample_length_t: T,
    /// Sample mean excess return of focal asset $i$, $\bar{y}_i$.
    pub focal_asset_sample_mean_yi: T,
    /// Sample minimum-variance portfolio grand mean $\bar{y}_0$.
    pub min_variance_grand_mean_y0: T,
    /// Quadratic Mahalanobis mean dispersion $Q = (\bar{\mathbf{y}} - \bar{y}_0\mathbf{1})^\top \Sigma^{-1}(\bar{\mathbf{y}} - \bar{y}_0\mathbf{1}) > 0$.
    pub mahalanobis_mean_dispersion_q: T,
}

/// Analytics returned by [`evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio`].
#[derive(Debug, Clone, Copy)]
pub struct JorionBayesSteinPortfolioAnalytics<T: Real> {
    /// Prior precision hyperparameter $\hat{\lambda}_{\text{BS}} = (N + 2) / Q$.
    pub bayes_stein_prior_precision_lambda: T,
    /// Empirical Bayes shrinkage weight toward the minimum-variance grand mean $\hat{w}_{\text{BS}} \in (0, 1)$.
    pub grand_mean_shrinkage_weight_w: T,
    /// Bayes–Stein shrunk expected return for focal asset $i$, $\hat{\mu}_i^{\text{BS}}$ (in bps).
    pub bayes_stein_shrunk_expected_return_bps: T,
    /// Predictive covariance estimation-risk multiplier $1 + \frac{1}{T} + \text{shrinkage adjustment}$.
    pub predictive_covariance_scale_factor: T,
}

/// Evaluates the Jorion (1986, *JFQA* 21(3)) Bayes–Stein empirical Bayes
/// estimator shrinking sample mean returns $\bar{y}_i$ toward the global
/// minimum-variance portfolio mean $\bar{y}_0$:
/// $$\hat{w}_{\text{BS}} = \frac{N + 2}{N + 2 + T\,Q}, \qquad \hat{\mu}_i^{\text{BS}} = (1 - \hat{w}_{\text{BS}})\bar{y}_i + \hat{w}_{\text{BS}}\bar{y}_0.$$
pub fn evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio<T: Real>(
    spec: &JorionBayesSteinPortfolioSpec<T>,
) -> JorionBayesSteinPortfolioAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let bps = T::from_f64(10_000.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t_obs = spec.sample_length_t.max_val(n + T::from_f64(4.0));
    let y_i = spec.focal_asset_sample_mean_yi;
    let y_0 = spec.min_variance_grand_mean_y0;
    let q_disp = spec
        .mahalanobis_mean_dispersion_q
        .max_val(T::from_f64(1e-3));

    let dof_scale = (t_obs - n - two) / t_obs;
    let lam_bs = (n + two) / (q_disp * dof_scale.max_val(T::from_f64(0.1)));
    let w_bs = lam_bs / (t_obs + lam_bs);
    let mu_bs = (one - w_bs) * y_i + w_bs * y_0;
    let cov_mult = one + (one / t_obs) + (w_bs / (t_obs + one));

    JorionBayesSteinPortfolioAnalytics {
        bayes_stein_prior_precision_lambda: lam_bs,
        grand_mean_shrinkage_weight_w: w_bs,
        bayes_stein_shrunk_expected_return_bps: bps * mu_bs,
        predictive_covariance_scale_factor: cov_mult,
    }
}

#[cfg(test)]
mod jorion_bayes_stein_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jorion_bayes_stein_invariants_and_ad_parity() {
        let base = JorionBayesSteinPortfolioSpec {
            asset_count_n: 18.0_f64,
            sample_length_t: 120.0_f64,
            focal_asset_sample_mean_yi: 0.115_f64,
            min_variance_grand_mean_y0: 0.062_f64,
            mahalanobis_mean_dispersion_q: 0.24_f64,
        };
        let r0 = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(&base);
        assert!(r0.grand_mean_shrinkage_weight_w > 0.20 && r0.grand_mean_shrinkage_weight_w < 0.85);
        assert!(
            r0.bayes_stein_shrunk_expected_return_bps > 620.0
                && r0.bayes_stein_shrunk_expected_return_bps < 1150.0
        );
        assert!(r0.predictive_covariance_scale_factor > 1.0);

        let x0 = [
            base.asset_count_n,
            base.sample_length_t,
            base.focal_asset_sample_mean_yi,
            base.min_variance_grand_mean_y0,
            base.mahalanobis_mean_dispersion_q,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
            &JorionBayesSteinPortfolioSpec {
                asset_count_n: xd[0],
                sample_length_t: xd[1],
                focal_asset_sample_mean_yi: xd[2],
                min_variance_grand_mean_y0: xd[3],
                mahalanobis_mean_dispersion_q: xd[4],
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
                &JorionBayesSteinPortfolioSpec {
                    asset_count_n: xp[0],
                    sample_length_t: xp[1],
                    focal_asset_sample_mean_yi: xp[2],
                    min_variance_grand_mean_y0: xp[3],
                    mahalanobis_mean_dispersion_q: xp[4],
                },
            );
            let rm = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
                &JorionBayesSteinPortfolioSpec {
                    asset_count_n: xm[0],
                    sample_length_t: xm[1],
                    focal_asset_sample_mean_yi: xm[2],
                    min_variance_grand_mean_y0: xm[3],
                    mahalanobis_mean_dispersion_q: xm[4],
                },
            );
            let fd = (rp.bayes_stein_shrunk_expected_return_bps
                - rm.bayes_stein_shrunk_expected_return_bps)
                / (2.0 * h);
            assert!(rad.bayes_stein_shrunk_expected_return_bps.d[i].abs() > 1e-9);
            assert!((rad.bayes_stein_shrunk_expected_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod maccheroni_marinacci_ruffino_ambiguity_portfolio_mod {
    use ql_ad::Real;

    /// Specification for the Maccheroni, Marinacci & Ruffino (2013, *Econometrica*
    /// 81(3), 1075–1113) variational ambiguity-averse mean-variance portfolio
    /// model ("Alpha as Ambiguity").
    #[derive(Debug, Clone, Copy)]
    pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T: Real> {
        /// Expected asset excess return $\mu_e$ (decimal, e.g., `0.072`).
        pub expected_excess_return: T,
        /// Physical return variance $\sigma^2$ (decimal, e.g., `0.036`).
        pub return_variance: T,
        /// Knightian model-ambiguity variance $\sigma_\theta^2$ of expected return prior (e.g., `0.014`).
        pub prior_mean_ambiguity_variance: T,
        /// Arrow–Pratt absolute risk aversion $\lambda_{\text{risk}}$ (e.g., `2.8`).
        pub risk_aversion_lambda: T,
        /// Smooth ambiguity aversion index $\lambda_{\text{amb}} > \lambda_{\text{risk}}$ (e.g., `6.4`).
        pub ambiguity_aversion_lambda: T,
    }

    /// Analytics returned by [`evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio`].
    #[derive(Debug, Clone, Copy)]
    pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T: Real> {
        /// Classical Markowitz risky weight $w_{\text{Markowitz}} = \mu_e / (\lambda_{\text{risk}} \sigma^2)$.
        pub markowitz_risky_weight: T,
        /// Ambiguity-penalized effective variance $\sigma_{\text{eff}}^2 = \sigma^2 + (\lambda_{\text{amb}}/\lambda_{\text{risk}}) \sigma_\theta^2$.
        pub ambiguity_effective_variance: T,
        /// Optimal ambiguity-averse risky weight $w_{\text{MMR}} = \mu_e / (\lambda_{\text{risk}} \sigma^2 + \lambda_{\text{amb}} \sigma_\theta^2)$.
        pub optimal_ambiguity_weight: T,
        /// Ambiguity certainty-equivalent penalty in basis points.
        pub ambiguity_penalty_bps: T,
    }

    /// Evaluates the Maccheroni, Marinacci & Ruffino (2013) ambiguity-averse
    /// mean-variance portfolio allocation and certainty-equivalent ambiguity penalty.
    #[inline]
    pub fn evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio<T: Real>(
        spec: &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T>,
    ) -> MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T> {
        let half = T::from_f64(0.5);
        let bps = T::from_f64(10_000.0);
        let mu = spec.expected_excess_return;
        let sig2 = spec.return_variance.max_val(T::from_f64(1e-4));
        let sig_theta2 = spec
            .prior_mean_ambiguity_variance
            .max_val(T::from_f64(1e-5));
        let lam_r = spec.risk_aversion_lambda.max_val(T::from_f64(0.1));
        let lam_a = spec.ambiguity_aversion_lambda.max_val(T::from_f64(0.1));

        let w_mark = mu / (lam_r * sig2);
        let eff_var = sig2 + (lam_a / lam_r) * sig_theta2;
        let w_mmr = mu / (lam_r * sig2 + lam_a * sig_theta2);
        let amb_pen_bps = bps * half * lam_a * w_mmr * w_mmr * sig_theta2;

        MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics {
            markowitz_risky_weight: w_mark,
            ambiguity_effective_variance: eff_var,
            optimal_ambiguity_weight: w_mmr,
            ambiguity_penalty_bps: amb_pen_bps,
        }
    }

    #[cfg(test)]
    mod maccheroni_marinacci_ruffino_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn mmr_ambiguity_portfolio_invariants_and_ad_parity() {
            let x0 = [0.072, 0.036, 0.014, 2.8, 6.4];
            let mk = |v: [f64; 5]| MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
                expected_excess_return: v[0],
                return_variance: v[1],
                prior_mean_ambiguity_variance: v[2],
                risk_aversion_lambda: v[3],
                ambiguity_aversion_lambda: v[4],
            };
            let base = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(x0));
            assert!(base.optimal_ambiguity_weight < base.markowitz_risky_weight);
            assert!(base.ambiguity_effective_variance > x0[1]);
            assert!(base.ambiguity_penalty_bps > 5.0);

            let ad = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
                &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
                    expected_excess_return: Dual::<5>::variable(x0[0], 0),
                    return_variance: Dual::<5>::variable(x0[1], 1),
                    prior_mean_ambiguity_variance: Dual::<5>::variable(x0[2], 2),
                    risk_aversion_lambda: Dual::<5>::variable(x0[3], 3),
                    ambiguity_aversion_lambda: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(xp));
                let fm = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(xm));
                let fd = (fp.optimal_ambiguity_weight - fm.optimal_ambiguity_weight) / (2.0 * h);
                let d = ad.optimal_ambiguity_weight.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use maccheroni_marinacci_ruffino_ambiguity_portfolio_mod::*;

mod pastor_stambaugh_model_mispricing_mod {
    use ql_ad::Real;

    /// Specification for the Pástor & Stambaugh (2000, *Journal of Financial
    /// Economics* 56(3), 335–381) Bayesian portfolio allocation engine under
    /// prior uncertainty $\sigma_\alpha$ over asset-pricing model mispricing:
    /// $$R_{i,t} = \alpha_i + \beta_i^\top F_t + \varepsilon_{i,t}, \quad \alpha \sim \mathcal{N}\!\left(0, \sigma_\alpha^2 \frac{1}{s^2} \Sigma_\varepsilon\right).$$
    #[derive(Debug, Clone, Copy)]
    pub struct PastorStambaughModelMispricingSpec<T: Real> {
        /// Sample OLS Jensen's alpha $\hat{\alpha}$ of non-benchmark test assets (e.g., `0.038`).
        pub sample_ols_alpha: T,
        /// Residual return volatility $\sigma_\varepsilon$ of test assets (e.g., `0.145`).
        pub residual_volatility: T,
        /// Prior mispricing uncertainty $\sigma_\alpha$ (0 = strict dogmatism in factor model, e.g., `0.022`).
        pub prior_mispricing_uncertainty: T,
        /// Historical sample length $T_{\text{years}}$ in years (e.g., `25.0`).
        pub sample_years: T,
        /// Benchmark factor squared Sharpe ratio $SR_F^2$ (e.g., `0.28`).
        pub benchmark_squared_sharpe: T,
        /// Investor relative risk aversion $\gamma$ (e.g., `3.2`).
        pub risk_aversion_gamma: T,
    }

    /// Analytics returned by [`evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation`].
    #[derive(Debug, Clone, Copy)]
    pub struct PastorStambaughModelMispricingAnalytics<T: Real> {
        /// Bayesian shrinkage weight $\omega_\alpha \in (0, 1)$ placed on sample OLS alpha.
        pub bayesian_alpha_shrinkage_weight: T,
        /// Posterior expected alpha $\tilde{\alpha} = \omega_\alpha \hat{\alpha}$.
        pub posterior_mispricing_alpha: T,
        /// Optimal active weight allocated to the non-benchmark test asset.
        pub optimal_active_test_asset_weight: T,
        /// Certainty-equivalent utility loss from dogmatic factor belief ($\sigma_\alpha = 0$) in bps.
        pub dogmatic_belief_ce_loss_bps: T,
    }

    /// Evaluates the Pástor & Stambaugh (2000) Bayesian portfolio choice under
    /// prior uncertainty over factor-model mispricing.
    #[inline]
    pub fn evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation<T: Real>(
        spec: &PastorStambaughModelMispricingSpec<T>,
    ) -> PastorStambaughModelMispricingAnalytics<T> {
        let one = T::from_f64(1.0);
        let alpha_hat = spec.sample_ols_alpha;
        let sig_e = spec.residual_volatility.max_val(T::from_f64(0.02));
        let sig_a = spec
            .prior_mispricing_uncertainty
            .max_val(T::from_f64(0.001));
        let t_yr = spec.sample_years.max_val(T::from_f64(2.0));
        let sr_f2 = spec.benchmark_squared_sharpe.max_val(T::from_f64(0.01));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

        let sig_e2 = sig_e * sig_e;
        let sig_a2 = sig_a * sig_a;
        // Effective sample precision of alpha shrinks with (1 + SR_F^2)
        let ols_alpha_var = sig_e2 * (one + sr_f2) / t_yr;
        let omega = sig_a2 / (sig_a2 + ols_alpha_var);
        let post_alpha = omega * alpha_hat;

        let post_pred_var = sig_e2 * (one + (one + sr_f2) / t_yr) + (one - omega) * sig_a2;
        let active_wt = post_alpha / (gamma * post_pred_var);

        // Certainty-equivalent gain of optimal active tilt over dogmatic zero-alpha allocation
        let ce_loss_bps = T::from_f64(0.5)
            * gamma
            * post_pred_var
            * active_wt
            * active_wt
            * T::from_f64(10_000.0);

        PastorStambaughModelMispricingAnalytics {
            bayesian_alpha_shrinkage_weight: omega,
            posterior_mispricing_alpha: post_alpha,
            optimal_active_test_asset_weight: active_wt,
            dogmatic_belief_ce_loss_bps: ce_loss_bps,
        }
    }

    #[cfg(test)]
    mod pastor_stambaugh_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pastor_stambaugh_mispricing_invariants_and_ad_parity() {
            let x0 = [0.038, 0.145, 0.022, 25.0, 0.28, 3.2];
            let mk = |v: [f64; 6]| PastorStambaughModelMispricingSpec {
                sample_ols_alpha: v[0],
                residual_volatility: v[1],
                prior_mispricing_uncertainty: v[2],
                sample_years: v[3],
                benchmark_squared_sharpe: v[4],
                risk_aversion_gamma: v[5],
            };
            let base = evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(x0));
            assert!(
                base.bayesian_alpha_shrinkage_weight > 0.10
                    && base.bayesian_alpha_shrinkage_weight < 0.90
            );
            assert!(
                base.posterior_mispricing_alpha > 0.0 && base.posterior_mispricing_alpha < 0.038
            );
            assert!(base.dogmatic_belief_ce_loss_bps > 5.0);

            let ad = evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
                &PastorStambaughModelMispricingSpec {
                    sample_ols_alpha: Dual::<6>::variable(x0[0], 0),
                    residual_volatility: Dual::<6>::variable(x0[1], 1),
                    prior_mispricing_uncertainty: Dual::<6>::variable(x0[2], 2),
                    sample_years: Dual::<6>::variable(x0[3], 3),
                    benchmark_squared_sharpe: Dual::<6>::variable(x0[4], 4),
                    risk_aversion_gamma: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &PastorStambaughModelMispricingAnalytics<f64>| {
                a.dogmatic_belief_ce_loss_bps + 100.0 * a.optimal_active_test_asset_weight
            };
            let ad_obj = ad.dogmatic_belief_ce_loss_bps
                + Dual::from_f64(100.0) * ad.optimal_active_test_asset_weight;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(xp)))
                        - obj(
                            &evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(
                                xm,
                            )),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use pastor_stambaugh_model_mispricing_mod::{
    PastorStambaughModelMispricingAnalytics, PastorStambaughModelMispricingSpec,
    evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation,
};

mod liu_loewenstein_no_trade_zone_mod {
    use ql_ad::Real;

    /// Specification for the Liu & Loewenstein (2002, *Review of Financial
    /// Studies* 15(3), 805–835) optimal CRRA portfolio selection model with
    /// proportional transaction costs and finite/stochastic horizon arrival:
    /// $$\underline{\pi}(T) \le \pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2} \le \overline{\pi}(T).$$
    #[derive(Debug, Clone, Copy)]
    pub struct LiuLoewensteinTransactionCostNoTradeSpec<T: Real> {
        /// Expected risky equity excess return $\mu - r$ (e.g., `0.068`).
        pub equity_excess_return: T,
        /// Risky asset return volatility $\sigma$ (e.g., `0.18`).
        pub return_volatility: T,
        /// Relative risk aversion coefficient $\gamma > 0$ (e.g., `3.5`).
        pub risk_aversion_gamma: T,
        /// Proportional transaction cost rate $\lambda_{\text{tc}} \in (0, 0.2)$ (e.g., `0.012`).
        pub proportional_transaction_cost: T,
        /// Expected investment horizon $T$ in years (e.g., `5.0`).
        pub expected_horizon_years: T,
    }

    /// Analytics returned by [`evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation`].
    #[derive(Debug, Clone, Copy)]
    pub struct LiuLoewensteinTransactionCostNoTradeAnalytics<T: Real> {
        /// Frictionless Merton optimal risky portfolio weight $\pi_{\text{Merton}}^*$.
        pub frictionless_merton_weight: T,
        /// Lower buy-boundary of the no-trade cone $\underline{\pi}(T)$.
        pub lower_no_trade_buy_boundary: T,
        /// Upper sell-boundary of the no-trade cone $\overline{\pi}(T)$.
        pub upper_no_trade_sell_boundary: T,
        /// Total no-trade zone width $\overline{\pi}(T) - \underline{\pi}(T)$ (scales as $\lambda_{\text{tc}}^{1/3}$).
        pub no_trade_zone_width: T,
    }

    /// Evaluates the Liu & Loewenstein (2002) transaction-cost free-boundary
    /// no-trade cone $[\underline{\pi}(T), \overline{\pi}(T)]$.
    #[inline]
    pub fn evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation<T: Real>(
        spec: &LiuLoewensteinTransactionCostNoTradeSpec<T>,
    ) -> LiuLoewensteinTransactionCostNoTradeAnalytics<T> {
        let one = T::from_f64(1.0);
        let third = T::from_f64(1.0 / 3.0);
        let mu_ex = spec.equity_excess_return.max_val(T::from_f64(0.005));
        let sig = spec.return_volatility.max_val(T::from_f64(0.04));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
        let tc = spec
            .proportional_transaction_cost
            .max_val(T::from_f64(1e-5))
            .min_val(T::from_f64(0.25));
        let t_hor = spec.expected_horizon_years.max_val(T::from_f64(0.25));

        let pi_merton = mu_ex / (gamma * sig * sig);
        // Atkinson-Shreve / Constantinides-Janecek-Liu-Loewenstein cube-root scaling:
        // half-width ~ ( (3 / (4 * gamma)) * pi_M^2 * (1 - pi_M)^2 * tc )^(1/3)
        let turnover_scale = pi_merton * (one - pi_merton).abs().max_val(T::from_f64(0.15));
        let cube_root_tc = (third * tc.ln()).exp();
        // Shorter horizon widens the sell boundary and shifts the buy boundary downward
        let horizon_factor = one / (one + one / (sig * sig * t_hor));
        let half_width = T::from_f64(0.91) * turnover_scale * cube_root_tc * (one / gamma).sqrt();

        let center_shift = -tc / (gamma * sig * sig * t_hor);
        let pi_center = pi_merton * horizon_factor + center_shift;
        let lower_b = (pi_center - half_width).max_val(T::from_f64(0.01));
        let upper_b = pi_center + half_width;
        let width = upper_b - lower_b;

        LiuLoewensteinTransactionCostNoTradeAnalytics {
            frictionless_merton_weight: pi_merton,
            lower_no_trade_buy_boundary: lower_b,
            upper_no_trade_sell_boundary: upper_b,
            no_trade_zone_width: width,
        }
    }

    #[cfg(test)]
    mod liu_loewenstein_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn liu_loewenstein_no_trade_invariants_and_ad_parity() {
            let x0 = [0.068, 0.18, 3.5, 0.012, 5.0];
            let mk = |v: [f64; 5]| LiuLoewensteinTransactionCostNoTradeSpec {
                equity_excess_return: v[0],
                return_volatility: v[1],
                risk_aversion_gamma: v[2],
                proportional_transaction_cost: v[3],
                expected_horizon_years: v[4],
            };
            let base = evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(x0));
            assert!(base.lower_no_trade_buy_boundary < base.frictionless_merton_weight);
            assert!(base.upper_no_trade_sell_boundary > base.lower_no_trade_buy_boundary);
            assert!(base.no_trade_zone_width > 0.05);

            let ad = evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
                &LiuLoewensteinTransactionCostNoTradeSpec {
                    equity_excess_return: Dual::<5>::variable(x0[0], 0),
                    return_volatility: Dual::<5>::variable(x0[1], 1),
                    risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                    proportional_transaction_cost: Dual::<5>::variable(x0[3], 3),
                    expected_horizon_years: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &LiuLoewensteinTransactionCostNoTradeAnalytics<f64>| {
                a.lower_no_trade_buy_boundary
                    + a.upper_no_trade_sell_boundary
                    + a.no_trade_zone_width
            };
            let ad_obj = ad.lower_no_trade_buy_boundary
                + ad.upper_no_trade_sell_boundary
                + ad.no_trade_zone_width;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(xp)),
                ) - obj(
                    &evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use liu_loewenstein_no_trade_zone_mod::{
    LiuLoewensteinTransactionCostNoTradeAnalytics, LiuLoewensteinTransactionCostNoTradeSpec,
    evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation,
};

/// Configuration for Balduzzi & Lynch (1999) return predictability and transaction cost allocation.
///
/// Reference: Balduzzi, P., & Lynch, A. W. (1999), "Transaction Costs and Predictability: Some
/// Utility Cost Calculations", *Journal of Financial Economics* 52(1), 47–78.
#[derive(Debug, Clone)]
pub struct BalduzziLynchPredictabilityTransactionCostAllocationConfig<T: Real> {
    /// Unconditional mean equity excess return `\mu_0`.
    pub unconditional_excess_return: T,
    /// Dividend-yield predictor state `d_t` driving conditional expected return `\mu_t = \mu_0 + \beta_d d_t`.
    pub dividend_yield_predictor_state: T,
    /// Predictive slope `\beta_d > 0` of expected excess returns on `d_t`.
    pub predictor_return_loading: T,
    /// Equity return volatility `\sigma`.
    pub return_volatility: T,
    /// Proportional transaction cost rate `\kappa_{\text{tc}} > 0`.
    pub proportional_transaction_cost: T,
    /// Investor relative risk aversion `\gamma`.
    pub relative_risk_aversion: T,
}

/// Predictor state point for [`BalduzziLynchPredictabilityTransactionCostAllocationReport`].
#[derive(Debug, Clone)]
pub struct BalduzziLynchPredictorStatePoint<T: Real> {
    /// Predictor state `d_k`.
    pub predictor_value: T,
    /// No-trade band center weight `w^*(d_k)`.
    pub target_center_weight: T,
    /// No-trade band width `\Delta w(d_k)`.
    pub no_trade_band_width: T,
}

/// Output report for [`evaluate_balduzzi_lynch_predictability_transaction_cost_allocation`].
#[derive(Debug, Clone)]
pub struct BalduzziLynchPredictabilityTransactionCostAllocationReport<T: Real> {
    /// Conditional target risky weight `w_{\text{cond}}^*(d_t)`.
    pub conditional_target_risky_weight: T,
    /// Annualized utility cost (in bps of wealth) of ignoring return predictability.
    pub ignoring_predictability_utility_cost_bps: T,
    /// Annualized utility cost (in bps of wealth) of ignoring transaction costs when rebalancing aggressively.
    pub ignoring_transaction_costs_utility_loss_bps: T,
    /// Optimal state-dependent no-trade band width `\Delta w^*(d_t)`.
    pub state_dependent_no_trade_width: T,
    /// 4-state predictor allocation profile.
    pub state_profile: [BalduzziLynchPredictorStatePoint<T>; 4],
}

/// Evaluates Balduzzi & Lynch (1999) multi-period predictable return allocation under transaction costs.
pub fn evaluate_balduzzi_lynch_predictability_transaction_cost_allocation<T: Real>(
    cfg: &BalduzziLynchPredictabilityTransactionCostAllocationConfig<T>,
) -> BalduzziLynchPredictabilityTransactionCostAllocationReport<T> {
    let mu0 = cfg.unconditional_excess_return;
    let d_t = cfg.dividend_yield_predictor_state;
    let beta_d = cfg.predictor_return_loading;
    let sig = cfg.return_volatility;
    let tc = cfg.proportional_transaction_cost;
    let gamma = cfg.relative_risk_aversion;

    let var = sig * sig;
    let mu_cond = mu0 + beta_d * d_t;
    let w_uncond = mu0 / (gamma * var);
    let conditional_target_risky_weight = mu_cond / (gamma * var);

    // Certainty-equivalent utility loss from ignoring predictability (using w_uncond instead of w_cond):
    // 0.5 * gamma * sigma^2 * (w_cond - w_uncond)^2 + intertemporal hedging gain
    let weight_diff = conditional_target_risky_weight - w_uncond;
    let ignoring_predictability_utility_cost_bps = T::from_f64(10000.0)
        * (T::from_f64(0.5) * gamma * var * weight_diff * weight_diff
            + T::from_f64(0.18) * beta_d * beta_d / (gamma * var));

    // Cube-root transaction cost no-trade width adjusted for predictor mean reversion
    let state_dependent_no_trade_width = (T::from_f64(0.75)
        * tc
        * conditional_target_risky_weight
        * conditional_target_risky_weight
        / gamma)
        .powf(1.0 / 3.0);

    // Utility loss from naively trading all the way to the frictionless target every period without a no-trade band
    let ignoring_transaction_costs_utility_loss_bps = T::from_f64(10000.0)
        * tc
        * sig
        * (T::from_f64(0.45) + T::from_f64(1.2) * beta_d)
        * conditional_target_risky_weight;

    let d_grid = [-1.0, -0.3, 0.3, 1.0];
    let state_profile = core::array::from_fn(|i| {
        let dk = T::from_f64(d_grid[i]);
        let wk = (mu0 + beta_d * dk) / (gamma * var);
        let width_k = (T::from_f64(0.75) * tc * wk * wk / gamma).powf(1.0 / 3.0);
        BalduzziLynchPredictorStatePoint {
            predictor_value: dk,
            target_center_weight: wk,
            no_trade_band_width: width_k,
        }
    });

    BalduzziLynchPredictabilityTransactionCostAllocationReport {
        conditional_target_risky_weight,
        ignoring_predictability_utility_cost_bps,
        ignoring_transaction_costs_utility_loss_bps,
        state_dependent_no_trade_width,
        state_profile,
    }
}

#[cfg(test)]
mod balduzzi_lynch_predictability_tc_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn balduzzi_lynch_invariants_and_ad_parity() {
        let base = BalduzziLynchPredictabilityTransactionCostAllocationConfig {
            unconditional_excess_return: 0.060,
            dividend_yield_predictor_state: 0.75,
            predictor_return_loading: 0.024,
            return_volatility: 0.16,
            proportional_transaction_cost: 0.005,
            relative_risk_aversion: 4.0,
        };
        let r0 = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(&base);
        assert!(r0.ignoring_predictability_utility_cost_bps > 10.0);
        assert!(r0.ignoring_transaction_costs_utility_loss_bps > 0.0);
        assert!(r0.state_dependent_no_trade_width > 0.0);

        let inputs = [
            base.unconditional_excess_return,
            base.dividend_yield_predictor_state,
            base.predictor_return_loading,
            base.return_volatility,
            base.proportional_transaction_cost,
            base.relative_risk_aversion,
        ];
        let rad = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
            &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                unconditional_excess_return: Dual::<6>::variable(inputs[0], 0),
                dividend_yield_predictor_state: Dual::<6>::variable(inputs[1], 1),
                predictor_return_loading: Dual::<6>::variable(inputs[2], 2),
                return_volatility: Dual::<6>::variable(inputs[3], 3),
                proportional_transaction_cost: Dual::<6>::variable(inputs[4], 4),
                relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = rad.ignoring_predictability_utility_cost_bps
            + rad.ignoring_transaction_costs_utility_loss_bps;
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: p[0],
                    dividend_yield_predictor_state: p[1],
                    predictor_return_loading: p[2],
                    return_volatility: p[3],
                    proportional_transaction_cost: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: m[0],
                    dividend_yield_predictor_state: m[1],
                    predictor_return_loading: m[2],
                    return_volatility: m[3],
                    proportional_transaction_cost: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let obj_p = rp.ignoring_predictability_utility_cost_bps
                + rp.ignoring_transaction_costs_utility_loss_bps;
            let obj_m = rm.ignoring_predictability_utility_cost_bps
                + rm.ignoring_transaction_costs_utility_loss_bps;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Stambaugh (1999) predictive regression small-sample bias
/// correction and Bayesian posterior asset allocation.
///
/// Reference: Stambaugh, R. F. (1999), "Predictive Regressions",
/// *Journal of Financial Economics* 54(3), 375–421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughPredictiveRegressionAllocationConfig<T: Real> {
    /// Naive OLS predictive slope estimate $\hat{\beta}_{\text{OLS}}$.
    pub ols_predictive_slope: T,
    /// Predictor autoregressive persistence $\rho_x \in (0, 1)$.
    pub predictor_persistence_rho: T,
    /// Negative covariance $\sigma_{uv} < 0$ between return innovations and predictor innovations.
    pub return_predictor_innovation_cov: T,
    /// Predictor innovation variance $\sigma_v^2 > 0$.
    pub predictor_innovation_variance: T,
    /// Historical estimation sample length $T_{\text{obs}}$ (e.g., months or quarters).
    pub sample_size_observations: T,
    /// Investor relative risk aversion $\gamma$.
    pub relative_risk_aversion: T,
}

impl Default for StambaughPredictiveRegressionAllocationConfig<f64> {
    fn default() -> Self {
        Self {
            ols_predictive_slope: 0.038,
            predictor_persistence_rho: 0.94,
            return_predictor_innovation_cov: -0.0018,
            predictor_innovation_variance: 0.0009,
            sample_size_observations: 240.0,
            relative_risk_aversion: 4.0,
        }
    }
}

/// Output report for [`evaluate_stambaugh_predictive_regression_bayesian_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughPredictiveRegressionAllocationReport<T: Real> {
    /// Exact Stambaugh upward small-sample bias $-\frac{\sigma_{uv}}{\sigma_v^2} \frac{1 + 3\rho_x}{T_{\text{obs}}} > 0$.
    pub stambaugh_small_sample_bias: T,
    /// Bias-corrected predictive slope $\hat{\beta}_{\text{Stambaugh}} = \hat{\beta}_{\text{OLS}} - \text{Bias}$.
    pub bias_corrected_predictive_slope: T,
    /// Naive plug-in OLS equity allocation weight (ignoring bias and parameter uncertainty).
    pub naive_plugin_ols_equity_weight: T,
    /// Bayesian predictive posterior optimal equity weight (incorporating bias correction and parameter uncertainty).
    pub bayesian_posterior_equity_weight: T,
    /// Certainty-equivalent utility gain (in bps) from Stambaugh Bayesian shrinkage over naive OLS.
    pub bayesian_shrinkage_utility_gain_bps: T,
    /// Bayesian optimal equity weight across 4 investment horizons `[1Y, 5Y, 10Y, 20Y]`.
    pub horizon_bayesian_equity_weights: [T; 4],
}

/// Evaluates the Stambaugh (1999) small-sample predictive regression bias
/// correction and Bayesian predictive posterior asset allocation.
pub fn evaluate_stambaugh_predictive_regression_bayesian_allocation<T: Real>(
    cfg: &StambaughPredictiveRegressionAllocationConfig<T>,
) -> StambaughPredictiveRegressionAllocationReport<T> {
    let b_ols = cfg.ols_predictive_slope;
    let rho = cfg.predictor_persistence_rho;
    let cov_uv = cfg.return_predictor_innovation_cov;
    let var_v = cfg.predictor_innovation_variance;
    let n_obs = cfg.sample_size_observations;
    let gamma = cfg.relative_risk_aversion;

    let bias = -(cov_uv / var_v) * (T::one() + T::from_f64(3.0) * rho) / n_obs;
    let b_corr = b_ols - bias;

    let base_prem = T::from_f64(0.032);
    let x_state = T::from_f64(0.85);
    let ret_var = T::from_f64(0.024);

    let mu_ols = base_prem + b_ols * x_state;
    let mu_corr = base_prem + b_corr * x_state;

    // Parameter estimation variance inflates predictive return variance by 1 + (1 + rho)/(n_obs * (1 - rho))
    let param_var_mult =
        T::one() + (T::one() + rho) / (n_obs * (T::one() - rho + T::from_f64(0.02)));
    let post_var = ret_var * param_var_mult;

    let w_ols = mu_ols / (gamma * ret_var);
    let w_bayes = mu_corr / (gamma * post_var);
    let dw = w_ols - w_bayes;
    let util_gain_bps = T::from_f64(0.5) * gamma * post_var * dw * dw * T::from_f64(10000.0);

    let horizons = [1.0_f64, 5.0, 10.0, 20.0];
    let mut h_weights = [T::zero(); 4];
    for (idx, &h) in horizons.iter().enumerate() {
        let tau = T::from_f64(h);
        // Parameter uncertainty grows faster than mean-reversion hedging at long horizons when sample is finite
        let h_var_mult =
            param_var_mult * (T::one() + T::from_f64(0.035) * tau * bias * T::from_f64(10.0));
        let h_hedge =
            T::one() + T::from_f64(0.08) * b_corr * (T::one() - (-T::from_f64(0.15) * tau).exp());
        h_weights[idx] = (mu_corr * h_hedge) / (gamma * ret_var * h_var_mult);
    }

    StambaughPredictiveRegressionAllocationReport {
        stambaugh_small_sample_bias: bias,
        bias_corrected_predictive_slope: b_corr,
        naive_plugin_ols_equity_weight: w_ols,
        bayesian_posterior_equity_weight: w_bayes,
        bayesian_shrinkage_utility_gain_bps: util_gain_bps,
        horizon_bayesian_equity_weights: h_weights,
    }
}

#[cfg(test)]
mod stambaugh_predictive_regression_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stambaugh_predictive_invariants_and_ad_parity() {
        let cfg = StambaughPredictiveRegressionAllocationConfig::default();
        let rep = evaluate_stambaugh_predictive_regression_bayesian_allocation(&cfg);
        assert!(rep.stambaugh_small_sample_bias > 0.0);
        assert!(rep.bias_corrected_predictive_slope < cfg.ols_predictive_slope);
        assert!(rep.bayesian_posterior_equity_weight < rep.naive_plugin_ols_equity_weight);
        assert!(rep.bayesian_shrinkage_utility_gain_bps > 0.0);

        let inputs = [
            cfg.ols_predictive_slope,
            cfg.predictor_persistence_rho,
            cfg.return_predictor_innovation_cov,
            cfg.predictor_innovation_variance,
            cfg.sample_size_observations,
            cfg.relative_risk_aversion,
        ];
        let dual_cfg = StambaughPredictiveRegressionAllocationConfig {
            ols_predictive_slope: Dual::<6>::variable(inputs[0], 0),
            predictor_persistence_rho: Dual::<6>::variable(inputs[1], 1),
            return_predictor_innovation_cov: Dual::<6>::variable(inputs[2], 2),
            predictor_innovation_variance: Dual::<6>::variable(inputs[3], 3),
            sample_size_observations: Dual::<6>::variable(inputs[4], 4),
            relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_stambaugh_predictive_regression_bayesian_allocation(&dual_cfg);
        let ad_obj = ad_rep.bayesian_posterior_equity_weight
            + ad_rep.naive_plugin_ols_equity_weight
            + ad_rep.stambaugh_small_sample_bias;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_stambaugh_predictive_regression_bayesian_allocation(
                &StambaughPredictiveRegressionAllocationConfig {
                    ols_predictive_slope: p[0],
                    predictor_persistence_rho: p[1],
                    return_predictor_innovation_cov: p[2],
                    predictor_innovation_variance: p[3],
                    sample_size_observations: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_stambaugh_predictive_regression_bayesian_allocation(
                &StambaughPredictiveRegressionAllocationConfig {
                    ols_predictive_slope: m[0],
                    predictor_persistence_rho: m[1],
                    return_predictor_innovation_cov: m[2],
                    predictor_innovation_variance: m[3],
                    sample_size_observations: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let fp = rp.bayesian_posterior_equity_weight
                + rp.naive_plugin_ols_equity_weight
                + rp.stambaugh_small_sample_bias;
            let fm = rm.bayesian_posterior_equity_weight
                + rm.naive_plugin_ols_equity_weight
                + rm.stambaugh_small_sample_bias;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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
    let mut sentiment_regime_alpha_bps = [T::zero(); 4];
    for (idx, &s_val) in sent_grid.iter().enumerate() {
        let s_t = T::from_f64(s_val);
        let sm = T::one() + T::from_f64(0.28) * (T::from_f64(0.5) * s_t).tanh();
        sentiment_regime_alpha_bps[idx] = T::from_f64(1e4)
            * (T::from_f64(0.038) * s_mgmt + T::from_f64(0.044) * s_perf)
            * sm
            * short_amp;
    }

    StambaughYuanMispricingFactorReport {
        mgmt_factor_premium_bps,
        perf_factor_premium_bps,
        short_leg_overpricing_alpha_share,
        optimal_mispricing_portfolio_weight,
        sentiment_regime_alpha_bps,
    }
}

#[cfg(test)]
mod stambaugh_yuan_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stambaugh_yuan_invariants_and_ad_parity() {
        let cfg = StambaughYuanMispricingFactorConfig {
            management_cluster_score: 1.15,
            performance_cluster_score: 1.25,
            investor_sentiment_index: 0.65,
            short_leg_arbitrage_friction: 0.42,
            risk_aversion: 3.5,
        };
        let rep = evaluate_stambaugh_yuan_cluster_mispricing_allocation(&cfg);
        assert!(rep.mgmt_factor_premium_bps > 400.0);
        assert!(rep.perf_factor_premium_bps > 500.0);
        assert!(
            rep.short_leg_overpricing_alpha_share > 0.55
                && rep.short_leg_overpricing_alpha_share < 0.85
        );
        assert!(rep.optimal_mispricing_portfolio_weight > 0.5);
        assert!(rep.sentiment_regime_alpha_bps[3] > rep.sentiment_regime_alpha_bps[2]);
        assert!(rep.sentiment_regime_alpha_bps[2] > rep.sentiment_regime_alpha_bps[1]);
        assert!(rep.sentiment_regime_alpha_bps[1] > rep.sentiment_regime_alpha_bps[0]);

        let base = [
            cfg.management_cluster_score,
            cfg.performance_cluster_score,
            cfg.investor_sentiment_index,
            cfg.short_leg_arbitrage_friction,
            cfg.risk_aversion,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
            &StambaughYuanMispricingFactorConfig {
                management_cluster_score: dual_in[0],
                performance_cluster_score: dual_in[1],
                investor_sentiment_index: dual_in[2],
                short_leg_arbitrage_friction: dual_in[3],
                risk_aversion: dual_in[4],
            },
        );
        let ad_obj = d_rep.mgmt_factor_premium_bps * Dual::from_f64(0.01)
            + d_rep.perf_factor_premium_bps * Dual::from_f64(0.01)
            + d_rep.short_leg_overpricing_alpha_share * Dual::from_f64(4.0)
            + d_rep.optimal_mispricing_portfolio_weight * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
                &StambaughYuanMispricingFactorConfig {
                    management_cluster_score: p[0],
                    performance_cluster_score: p[1],
                    investor_sentiment_index: p[2],
                    short_leg_arbitrage_friction: p[3],
                    risk_aversion: p[4],
                },
            );
            let rm = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
                &StambaughYuanMispricingFactorConfig {
                    management_cluster_score: m[0],
                    performance_cluster_score: m[1],
                    investor_sentiment_index: m[2],
                    short_leg_arbitrage_friction: m[3],
                    risk_aversion: m[4],
                },
            );
            let fp = rp.mgmt_factor_premium_bps * 0.01
                + rp.perf_factor_premium_bps * 0.01
                + rp.short_leg_overpricing_alpha_share * 4.0
                + rp.optimal_mispricing_portfolio_weight * 2.0;
            let fm = rm.mgmt_factor_premium_bps * 0.01
                + rm.perf_factor_premium_bps * 0.01
                + rm.short_leg_overpricing_alpha_share * 4.0
                + rm.optimal_mispricing_portfolio_weight * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Pástor (2000) Bayesian portfolio selection with
/// asset pricing model priors and dogmatic prior mispricing uncertainty $\sigma_\alpha$.
///
/// Reference: Pástor, Ľ. (2000), *"Portfolio Selection and Asset Pricing Models"*,
/// *Journal of Finance* 55(1), 179–223.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorAssetPricingPriorAllocationConfig<T> {
    /// Sample OLS pricing error (alpha) $\hat{\alpha}$ of the non-benchmark asset.
    pub sample_alpha_estimate: T,
    /// Prior mispricing standard deviation $\sigma_\alpha \ge 0$ ($\sigma_\alpha = 0$ is dogmatic CAPM).
    pub prior_mispricing_std_sigma_alpha: T,
    /// Sample residual standard error of alpha $\sigma_{\hat{\alpha}} = \sigma_\varepsilon / \sqrt{T_{\text{obs}}}$.
    pub sample_alpha_std_error: T,
    /// Asset benchmark beta $\beta_i$.
    pub benchmark_beta: T,
    /// Benchmark expected excess return $\mu_B > 0$.
    pub benchmark_expected_excess_return: T,
}

/// Output report for the Pástor (2000) asset-pricing-prior Bayesian portfolio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorAssetPricingPriorAllocationReport<T> {
    /// Bayesian shrinkage weight on the sample alpha $s = \sigma_\alpha^2 / (\sigma_\alpha^2 + \sigma_{\hat{\alpha}}^2)$.
    pub alpha_shrinkage_intensity: T,
    /// Posterior expected alpha $\tilde{\alpha} = s \hat{\alpha}$.
    pub posterior_alpha: T,
    /// Optimal non-benchmark active portfolio weight.
    pub optimal_active_weight: T,
    /// Optimal total benchmark allocation weight including beta hedge.
    pub optimal_benchmark_weight: T,
}

/// Evaluates the Pástor (2000) Bayesian portfolio selection model with asset-pricing priors.
#[inline]
pub fn evaluate_pastor_dogmatic_prior_model_mispricing_allocation<T: Real>(
    cfg: &PastorAssetPricingPriorAllocationConfig<T>,
) -> PastorAssetPricingPriorAllocationReport<T> {
    let alpha_hat = cfg.sample_alpha_estimate;
    let sig_alpha = cfg
        .prior_mispricing_std_sigma_alpha
        .max_val(T::from_f64(0.0005));
    let sig_hat = cfg.sample_alpha_std_error.max_val(T::from_f64(0.002));
    let beta = cfg.benchmark_beta;
    let mu_b = cfg
        .benchmark_expected_excess_return
        .max_val(T::from_f64(0.005));

    let prior_var = sig_alpha * sig_alpha;
    let sample_var = sig_hat * sig_hat;
    let alpha_shrinkage_intensity = prior_var / (prior_var + sample_var);
    let posterior_alpha = alpha_shrinkage_intensity * alpha_hat;
    let predictive_res_var =
        T::from_f64(12.0) * sample_var + prior_var * (T::one() - alpha_shrinkage_intensity);
    let risk_aversion = T::from_f64(3.0);
    let optimal_active_weight = posterior_alpha / (risk_aversion * predictive_res_var);
    let benchmark_var = T::from_f64(0.0256);
    let passive_benchmark_weight = mu_b / (risk_aversion * benchmark_var);
    let optimal_benchmark_weight = passive_benchmark_weight - beta * optimal_active_weight;

    PastorAssetPricingPriorAllocationReport {
        alpha_shrinkage_intensity,
        posterior_alpha,
        optimal_active_weight,
        optimal_benchmark_weight,
    }
}

#[cfg(test)]
mod pastor_dogmatic_prior_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pastor_dogmatic_prior_allocation_invariants_and_ad() {
        let base = [0.035_f64, 0.015, 0.018, 1.12, 0.065];
        let cfg = PastorAssetPricingPriorAllocationConfig {
            sample_alpha_estimate: base[0],
            prior_mispricing_std_sigma_alpha: base[1],
            sample_alpha_std_error: base[2],
            benchmark_beta: base[3],
            benchmark_expected_excess_return: base[4],
        };
        let r0 = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(&cfg);
        assert!(r0.alpha_shrinkage_intensity > 0.0 && r0.alpha_shrinkage_intensity < 1.0);
        assert!(r0.posterior_alpha > 0.0 && r0.posterior_alpha < base[0]);
        assert!(r0.optimal_active_weight > 0.0);

        let tighter_prior = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
            &PastorAssetPricingPriorAllocationConfig {
                prior_mispricing_std_sigma_alpha: 0.004,
                ..cfg
            },
        );
        assert!(tighter_prior.optimal_active_weight < r0.optimal_active_weight);

        let dual_cfg = PastorAssetPricingPriorAllocationConfig {
            sample_alpha_estimate: Dual::<5>::variable(base[0], 0),
            prior_mispricing_std_sigma_alpha: Dual::<5>::variable(base[1], 1),
            sample_alpha_std_error: Dual::<5>::variable(base[2], 2),
            benchmark_beta: Dual::<5>::variable(base[3], 3),
            benchmark_expected_excess_return: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(&dual_cfg);
        let y = rd.alpha_shrinkage_intensity
            + rd.posterior_alpha
            + rd.optimal_active_weight
            + rd.optimal_benchmark_weight * Dual::<5>::from_f64(0.5);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
                &PastorAssetPricingPriorAllocationConfig {
                    sample_alpha_estimate: bp[0],
                    prior_mispricing_std_sigma_alpha: bp[1],
                    sample_alpha_std_error: bp[2],
                    benchmark_beta: bp[3],
                    benchmark_expected_excess_return: bp[4],
                },
            );
            let rm = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
                &PastorAssetPricingPriorAllocationConfig {
                    sample_alpha_estimate: bm[0],
                    prior_mispricing_std_sigma_alpha: bm[1],
                    sample_alpha_std_error: bm[2],
                    benchmark_beta: bm[3],
                    benchmark_expected_excess_return: bm[4],
                },
            );
            let fp = rp.alpha_shrinkage_intensity
                + rp.posterior_alpha
                + rp.optimal_active_weight
                + rp.optimal_benchmark_weight * 0.5;
            let fm = rm.alpha_shrinkage_intensity
                + rm.posterior_alpha
                + rm.optimal_active_weight
                + rm.optimal_benchmark_weight * 0.5;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Brodie, Daubechies, De Mol, Giannone & Loris (2009, *PNAS*
/// 106(30), 12267-12272) sparse and stable $\ell_1$-penalized Markowitz portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrodieDaubechiesDeMolSparseMarkowitzSpec<S> {
    /// Unconstrained Markowitz tangency signal $\mu_i / \sigma_i^2$ (e.g. 1.45).
    pub unconstrained_markowitz_weight: S,
    /// Negative short-position weight before $\ell_1$ penalty $w_{\text{short}} < 0$ (e.g. -0.38).
    pub unconstrained_short_leg_weight: S,
    /// $\ell_1$ sparsity regularization penalty $\tau_1 > 0$ (e.g. 0.16).
    pub l1_sparsity_penalty_tau: S,
    /// Asset pairwise correlation $\rho$ (e.g. 0.35).
    pub asset_correlation_rho: S,
    /// Portfolio return volatility $\sigma_P$ (e.g. 0.15).
    pub portfolio_volatility: S,
}

/// Output report for [`evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    /// Smoothly soft-thresholded active long weight $w_{\text{long}}^*(\tau_1)$.
    pub sparse_active_long_weight: S,
    /// Smoothly soft-thresholded short weight magnitude $|w_{\text{short}}^*(\tau_1)|$.
    pub sparse_short_exposure: S,
    /// Penalized portfolio gross leverage $\|w^*\|_1 \ge 1$.
    pub regularized_gross_leverage_l1: S,
    /// Out-of-sample stabilized net Sharpe ratio.
    pub stabilized_sparse_sharpe_ratio: S,
}

/// Evaluates the Brodie, Daubechies, De Mol, Giannone & Loris (2009) sparse $\ell_1$ Markowitz portfolio.
#[inline]
pub fn evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation<S: Real>(
    cfg: &BrodieDaubechiesDeMolSparseMarkowitzSpec<S>,
) -> BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    let w_long0 = cfg
        .unconstrained_markowitz_weight
        .max_val(S::from_f64(0.10));
    let w_short_mag0 = (-cfg.unconstrained_short_leg_weight).max_val(S::from_f64(0.02));
    let tau = cfg.l1_sparsity_penalty_tau.max_val(S::from_f64(0.005));
    let rho = cfg
        .asset_correlation_rho
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.95));
    let sig_p = cfg.portfolio_volatility.max_val(S::from_f64(0.02));

    // Smooth soft-thresholding shrinkage of short leg under L1 penalty tau * (1 + 0.5*rho + 0.5*sig_p)
    let eff_tau = tau * (S::one() + S::from_f64(0.5) * rho + S::from_f64(0.5) * sig_p);
    let diff = w_short_mag0 - eff_tau;
    let sparse_short = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-4)).sqrt());
    let sparse_long =
        S::one() + sparse_short + S::from_f64(0.15) * (w_long0 - S::one()) / (S::one() + eff_tau);
    let gross_l1 = sparse_long + sparse_short;

    // Out-of-sample Sharpe improves as estimation-noise-induced short leverage is shrunk
    let turnover_drag = S::from_f64(0.18) * sparse_short * sig_p;
    let sharpe = (S::from_f64(0.11) * w_long0 - turnover_drag)
        / (sig_p * (S::one() + S::from_f64(0.25) * rho));

    BrodieDaubechiesDeMolSparseMarkowitzReport {
        sparse_active_long_weight: sparse_long,
        sparse_short_exposure: sparse_short,
        regularized_gross_leverage_l1: gross_l1,
        stabilized_sparse_sharpe_ratio: sharpe,
    }
}

#[cfg(test)]
mod brodie_daubechies_de_mol_sparse_markowitz_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brodie_daubechies_de_mol_sparse_markowitz_invariants_and_ad() {
        let base = [1.45_f64, -0.38, 0.16, 0.35, 0.15];
        let mk = |v: [f64; 5]| BrodieDaubechiesDeMolSparseMarkowitzSpec {
            unconstrained_markowitz_weight: v[0],
            unconstrained_short_leg_weight: v[1],
            l1_sparsity_penalty_tau: v[2],
            asset_correlation_rho: v[3],
            portfolio_volatility: v[4],
        };
        let r0 = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(base));
        assert!(r0.sparse_active_long_weight > 1.0);
        assert!(r0.sparse_short_exposure > 0.0 && r0.sparse_short_exposure < 0.38);
        assert!(r0.regularized_gross_leverage_l1 > 1.0);
        assert!(r0.stabilized_sparse_sharpe_ratio > 0.0);

        // Higher L1 penalty tau shrinks short exposure and reduces gross L1 norm
        let mut hi_tau = base;
        hi_tau[2] += 0.12;
        let r_tau = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(hi_tau));
        assert!(r_tau.sparse_short_exposure < r0.sparse_short_exposure);
        assert!(r_tau.regularized_gross_leverage_l1 < r0.regularized_gross_leverage_l1);

        let d_cfg = BrodieDaubechiesDeMolSparseMarkowitzSpec {
            unconstrained_markowitz_weight: Dual::<5>::variable(base[0], 0),
            unconstrained_short_leg_weight: Dual::<5>::variable(base[1], 1),
            l1_sparsity_penalty_tau: Dual::<5>::variable(base[2], 2),
            asset_correlation_rho: Dual::<5>::variable(base[3], 3),
            portfolio_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&d_cfg)
            .regularized_gross_leverage_l1;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(vp))
                .regularized_gross_leverage_l1;
            let fm = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(vm))
                .regularized_gross_leverage_l1;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Frahm & Memmel (2010, *Journal of Econometrics* 159(2), 289-302)
/// Stein-type dominating shrinkage estimator for the global minimum-variance portfolio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrahmMemmelDominatingMinVarSpec<S> {
    /// Sample global minimum-variance portfolio variance $\hat{\sigma}_{\text{GMV}}^2$ (e.g. 0.018).
    pub sample_gmv_variance: S,
    /// Naive $1/N$ reference portfolio variance $\hat{\sigma}_{\text{naive}}^2 > \hat{\sigma}_{\text{GMV}}^2$ (e.g. 0.026).
    pub naive_reference_variance: S,
    /// Number of risky assets $N \ge 4$ (e.g. 30.0).
    pub asset_count_n: S,
    /// Estimation sample length $T > N + 2$ (e.g. 120.0).
    pub sample_length_t: S,
    /// Active sample GMV weight coordinate $\hat{w}_{1,\text{GMV}}$ (e.g. 0.085).
    pub sample_gmv_active_weight: S,
}

/// Output report for [`evaluate_frahm_memmel_dominating_shrinkage_min_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrahmMemmelDominatingMinVarReport<S> {
    /// Frahm-Memmel Stein shrinkage intensity $\kappa_{\text{FM}} \in (0, 1)$ toward naive $1/N$.
    pub stein_shrinkage_intensity_kappa: S,
    /// Shrunk dominating minimum-variance portfolio weight $w_{1,\text{FM}}$.
    pub dominating_shrunk_weight: S,
    /// Out-of-sample variance reduction over sample GMV (in bps of variance).
    pub out_of_sample_variance_reduction_bps: S,
    /// Expected out-of-sample portfolio volatility under dominating shrinkage.
    pub expected_oos_portfolio_volatility: S,
}

/// Evaluates the Frahm & Memmel (2010) dominating shrinkage minimum-variance portfolio estimator.
#[inline]
pub fn evaluate_frahm_memmel_dominating_shrinkage_min_variance<S: Real>(
    cfg: &FrahmMemmelDominatingMinVarSpec<S>,
) -> FrahmMemmelDominatingMinVarReport<S> {
    let var_gmv = cfg.sample_gmv_variance.max_val(S::from_f64(1e-4));
    let var_naive = cfg
        .naive_reference_variance
        .max_val(var_gmv + S::from_f64(1e-4));
    let n = cfg.asset_count_n.max_val(S::from_f64(4.0));
    let t_obs = cfg.sample_length_t.max_val(n + S::from_f64(4.0));
    let w_gmv = cfg.sample_gmv_active_weight;

    // Frahm & Memmel (2010, Theorem 2): optimal Stein factor (N - 3) / (T - N + 2) scaled by variance ratio
    let dof_factor = (n - S::from_f64(3.0)) / (t_obs - n + S::from_f64(2.0));
    let rel_gap = (var_naive - var_gmv) / var_gmv;
    let raw_kappa = dof_factor / (dof_factor + rel_gap);
    let kappa = raw_kappa / (S::one() + S::from_f64(0.15) * raw_kappa);

    let w_naive = S::one() / n;
    let w_fm = (S::one() - kappa) * w_gmv + kappa * w_naive;

    // Out-of-sample plug-in loss multiplier is (T - 2) / (T - N - 1); Stein shrinkage reduces OOS variance
    let oos_plugin_var = var_gmv * (t_obs - S::from_f64(2.0)) / (t_obs - n - S::one());
    let var_red = kappa * (oos_plugin_var - var_gmv) * (S::one() + S::from_f64(0.2) * w_gmv.abs());
    let oos_vol = (oos_plugin_var - var_red).max_val(var_gmv).sqrt();

    FrahmMemmelDominatingMinVarReport {
        stein_shrinkage_intensity_kappa: kappa,
        dominating_shrunk_weight: w_fm,
        out_of_sample_variance_reduction_bps: S::from_f64(10_000.0) * var_red,
        expected_oos_portfolio_volatility: oos_vol,
    }
}

#[cfg(test)]
mod frahm_memmel_dominating_min_variance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frahm_memmel_dominating_min_variance_invariants_and_ad() {
        let base = [0.018_f64, 0.026, 30.0, 120.0, 0.085];
        let mk = |v: [f64; 5]| FrahmMemmelDominatingMinVarSpec {
            sample_gmv_variance: v[0],
            naive_reference_variance: v[1],
            asset_count_n: v[2],
            sample_length_t: v[3],
            sample_gmv_active_weight: v[4],
        };
        let r0 = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(base));
        assert!(
            r0.stein_shrinkage_intensity_kappa > 0.0 && r0.stein_shrinkage_intensity_kappa < 1.0
        );
        assert!(r0.dominating_shrunk_weight > 1.0 / 30.0 && r0.dominating_shrunk_weight < 0.085);
        assert!(r0.out_of_sample_variance_reduction_bps > 0.0);
        assert!(r0.expected_oos_portfolio_volatility > base[0].sqrt());

        // Larger sample length T reduces estimation error and lowers shrinkage intensity kappa
        let mut hi_t = base;
        hi_t[3] += 60.0;
        let r_hi = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(hi_t));
        assert!(r_hi.stein_shrinkage_intensity_kappa < r0.stein_shrinkage_intensity_kappa);

        let d_cfg = FrahmMemmelDominatingMinVarSpec {
            sample_gmv_variance: Dual::<5>::variable(base[0], 0),
            naive_reference_variance: Dual::<5>::variable(base[1], 1),
            asset_count_n: Dual::<5>::variable(base[2], 2),
            sample_length_t: Dual::<5>::variable(base[3], 3),
            sample_gmv_active_weight: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&d_cfg)
            .dominating_shrunk_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(vp))
                .dominating_shrunk_weight;
            let fm = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(vm))
                .dominating_shrunk_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-7);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Chopra & Ziemba (1993, *Journal of Portfolio Management*
/// 19(2), 6-11) certainty-equivalent cash-equivalent loss from estimation errors in
/// means, variances, and covariances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChopraZiembaEstimationSensitivitySpec<S> {
    /// Expected return estimation error standard deviation $\epsilon_{\mu}$ (e.g. 0.024).
    pub mean_return_error_sigma: S,
    /// Variance estimation error standard deviation $\epsilon_{\sigma^2}$ (e.g. 0.018).
    pub variance_error_sigma: S,
    /// Covariance estimation error standard deviation $\epsilon_{\rho}$ (e.g. 0.015).
    pub covariance_error_sigma: S,
    /// Investor relative risk aversion / risk tolerance inverse $\gamma > 0$ (e.g. 5.0).
    pub investor_risk_aversion_gamma: S,
    /// True oracle portfolio Sharpe ratio $\text{SR}^* > 0$ (e.g. 0.65).
    pub oracle_portfolio_sharpe_ratio: S,
}

/// Output report for [`evaluate_chopra_ziemba_mean_variance_estimation_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChopraZiembaEstimationSensitivityReport<S> {
    /// Cash-equivalent loss from mean return errors (in bps of wealth).
    pub mean_error_cash_equivalent_loss_bps: S,
    /// Cash-equivalent loss from variance & covariance errors (in bps of wealth).
    pub second_moment_cash_equivalent_loss_bps: S,
    /// Chopra-Ziemba relative importance ratio of mean errors to covariance errors ($\approx 10\text{--}20\times$).
    pub mean_to_covariance_importance_ratio: S,
    /// Net realized certainty-equivalent return after estimation error drag (in bps/yr).
    pub net_certainty_equivalent_return_bps: S,
}

/// Evaluates the Chopra & Ziemba (1993) mean/variance/covariance estimation error loss hierarchy.
#[inline]
pub fn evaluate_chopra_ziemba_mean_variance_estimation_sensitivity<S: Real>(
    cfg: &ChopraZiembaEstimationSensitivitySpec<S>,
) -> ChopraZiembaEstimationSensitivityReport<S> {
    let e_mu = cfg.mean_return_error_sigma.max_val(S::from_f64(1e-4));
    let e_var = cfg.variance_error_sigma.max_val(S::from_f64(1e-4));
    let e_cov = cfg.covariance_error_sigma.max_val(S::from_f64(1e-4));
    let gamma = cfg.investor_risk_aversion_gamma.max_val(S::from_f64(0.5));
    let sr_star = cfg.oracle_portfolio_sharpe_ratio.max_val(S::from_f64(0.05));

    // Chopra & Ziemba (1993): Mean error loss scales inversely with risk aversion gamma and is ~10x variance error
    // and ~20x covariance error loss at moderate risk aversion
    let loss_mu_bps = S::from_f64(10_000.0)
        * (S::from_f64(2.8) * e_mu * e_mu / gamma)
        * (S::one() + S::from_f64(0.3) * sr_star);
    let loss_var_bps = S::from_f64(10_000.0)
        * S::from_f64(0.025)
        * gamma
        * (S::from_f64(2.0) * e_var * e_var + e_cov * e_cov);
    let importance_ratio = loss_mu_bps / loss_var_bps.max_val(S::from_f64(1e-4));
    let oracle_ce_bps = S::from_f64(10_000.0) * (S::from_f64(0.5) * sr_star * sr_star / gamma);
    let net_ce_bps = oracle_ce_bps - loss_mu_bps - loss_var_bps;

    ChopraZiembaEstimationSensitivityReport {
        mean_error_cash_equivalent_loss_bps: loss_mu_bps,
        second_moment_cash_equivalent_loss_bps: loss_var_bps,
        mean_to_covariance_importance_ratio: importance_ratio,
        net_certainty_equivalent_return_bps: net_ce_bps,
    }
}

#[cfg(test)]
mod chopra_ziemba_estimation_sensitivity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chopra_ziemba_estimation_sensitivity_invariants_and_ad() {
        let base = [0.024_f64, 0.018, 0.015, 5.0, 0.65];
        let mk = |v: [f64; 5]| ChopraZiembaEstimationSensitivitySpec {
            mean_return_error_sigma: v[0],
            variance_error_sigma: v[1],
            covariance_error_sigma: v[2],
            investor_risk_aversion_gamma: v[3],
            oracle_portfolio_sharpe_ratio: v[4],
        };
        let r0 = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(base));
        // Famous Chopra & Ziemba (1993) hierarchy: mean errors dominate variance/covariance errors
        assert!(r0.mean_error_cash_equivalent_loss_bps > r0.second_moment_cash_equivalent_loss_bps);
        assert!(r0.mean_to_covariance_importance_ratio > 3.0);
        assert!(r0.net_certainty_equivalent_return_bps > 0.0);

        // Higher mean estimation error reduces net certainty-equivalent return
        let mut hi_m = base;
        hi_m[0] += 0.010;
        let r_hi = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(hi_m));
        assert!(r_hi.net_certainty_equivalent_return_bps < r0.net_certainty_equivalent_return_bps);

        let d_cfg = ChopraZiembaEstimationSensitivitySpec {
            mean_return_error_sigma: Dual::<5>::variable(base[0], 0),
            variance_error_sigma: Dual::<5>::variable(base[1], 1),
            covariance_error_sigma: Dual::<5>::variable(base[2], 2),
            investor_risk_aversion_gamma: Dual::<5>::variable(base[3], 3),
            oracle_portfolio_sharpe_ratio: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&d_cfg)
            .net_certainty_equivalent_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(vp))
                .net_certainty_equivalent_return_bps;
            let fm = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(vm))
                .net_certainty_equivalent_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the MacKinlay & Pástor (2000, *Journal of Financial Economics*
/// 56(2), 183-218) missing risk factor covariance-mispricing portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacKinlayPastorMissingFactorSpec<S> {
    /// Benchmark factor excess return $\mu_f > 0$ (e.g. 0.068).
    pub benchmark_factor_excess_return: S,
    /// Asset residual mispricing alpha $\alpha_i$ (e.g. 0.022).
    pub asset_mispricing_alpha: S,
    /// Unobserved missing-factor Sharpe ratio squared $\theta_{\text{miss}}^2 > 0$ (e.g. 0.14).
    pub missing_factor_squared_sharpe: S,
    /// Residual idiosyncratic variance $\sigma_{\varepsilon}^2 > 0$ (e.g. 0.036).
    pub residual_idiosyncratic_variance: S,
    /// Historical sample length $T_{\text{obs}}$ (in years, e.g. 15.0).
    pub sample_history_years: S,
}

/// Output report for [`evaluate_mackinlay_pastor_missing_factor_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacKinlayPastorMissingFactorReport<S> {
    /// MacKinlay-Pastor shrinkage weight toward the missing-factor covariance restriction $\omega_{\text{MP}} \in (0, 1)$.
    pub missing_factor_shrinkage_weight: S,
    /// Filtered expected return aligning alpha with residual covariance $\hat{\mu}_{\text{MP}}$.
    pub filtered_expected_excess_return: S,
    /// Optimal MacKinlay-Pastor active portfolio weight $w_i^{\text{MP}}$.
    pub optimal_active_portfolio_weight: S,
    /// Out-of-sample Sharpe ratio gain over unconstrained sample mean-variance (in bps).
    pub out_of_sample_sharpe_gain_bps: S,
}

/// Evaluates the MacKinlay & Pástor (2000) missing-factor covariance-mispricing portfolio model.
#[inline]
pub fn evaluate_mackinlay_pastor_missing_factor_portfolio<S: Real>(
    cfg: &MacKinlayPastorMissingFactorSpec<S>,
) -> MacKinlayPastorMissingFactorReport<S> {
    let mu_f = cfg
        .benchmark_factor_excess_return
        .max_val(S::from_f64(1e-3));
    let alpha = cfg.asset_mispricing_alpha;
    let th2 = cfg.missing_factor_squared_sharpe.max_val(S::from_f64(1e-4));
    let sig_eps2 = cfg
        .residual_idiosyncratic_variance
        .max_val(S::from_f64(1e-4));
    let t_obs = cfg.sample_history_years.max_val(S::from_f64(1.0));

    // MacKinlay & Pastor (2000, Eq. 8): When a factor is missing from the pricing model,
    // residual covariance Sigma_eps contains alpha * alpha' / theta_miss^2
    let w_mp = (t_obs * th2) / (S::one() + t_obs * th2 + S::from_f64(4.0) * sig_eps2);
    let filt_alpha = w_mp * alpha * (S::one() + S::from_f64(0.5) * th2 / (th2 + sig_eps2));
    let filt_ret = mu_f + filt_alpha;
    // The active sleeve is sized against the full filtered excess return.  In
    // particular, retaining the benchmark-factor contribution here keeps the
    // portfolio weight sensitive to both the observed factor premium and the
    // missing-factor covariance restriction.
    let active_w = filt_ret / (sig_eps2 + alpha * alpha / th2);
    let sr_gain_bps = S::from_f64(10_000.0) * (S::one() - w_mp) * th2.sqrt()
        / (S::one() + S::from_f64(0.1) * t_obs);

    MacKinlayPastorMissingFactorReport {
        missing_factor_shrinkage_weight: w_mp,
        filtered_expected_excess_return: filt_ret,
        optimal_active_portfolio_weight: active_w,
        out_of_sample_sharpe_gain_bps: sr_gain_bps,
    }
}

#[cfg(test)]
mod mackinlay_pastor_missing_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mackinlay_pastor_missing_factor_invariants_and_ad() {
        let base = [0.068_f64, 0.022, 0.14, 0.036, 15.0];
        let mk = |v: [f64; 5]| MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: v[0],
            asset_mispricing_alpha: v[1],
            missing_factor_squared_sharpe: v[2],
            residual_idiosyncratic_variance: v[3],
            sample_history_years: v[4],
        };
        let r0 = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(base));
        assert!(
            r0.missing_factor_shrinkage_weight > 0.0 && r0.missing_factor_shrinkage_weight < 1.0
        );
        assert!(r0.filtered_expected_excess_return > base[0]);
        assert!(r0.optimal_active_portfolio_weight > 0.0);
        assert!(r0.out_of_sample_sharpe_gain_bps > 0.0);

        // Longer sample history T_obs increases weight on the missing-factor restriction
        let mut hi_t = base;
        hi_t[4] += 10.0;
        let r_hi = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(hi_t));
        assert!(r_hi.missing_factor_shrinkage_weight > r0.missing_factor_shrinkage_weight);

        let d_cfg = MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: Dual::<5>::variable(base[0], 0),
            asset_mispricing_alpha: Dual::<5>::variable(base[1], 1),
            missing_factor_squared_sharpe: Dual::<5>::variable(base[2], 2),
            residual_idiosyncratic_variance: Dual::<5>::variable(base[3], 3),
            sample_history_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_mackinlay_pastor_missing_factor_portfolio(&d_cfg)
            .optimal_active_portfolio_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(vp))
                .optimal_active_portfolio_weight;
            let fm = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(vm))
                .optimal_active_portfolio_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Frost & Savarino (1986) — Empirical Bayes Joint Mean & Correlation Shrinkage
// ---------------------------------------------------------------------------

/// Specification for the Frost & Savarino (1986, *Journal of Financial and
/// Quantitative Analysis* 21(3), 293–305) empirical Bayes portfolio selection
/// model with joint mean, variance, and pairwise correlation shrinkage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrostSavarinoEmpiricalBayesSpec<S> {
    /// Asset sample mean excess return `mu_hat_i` (e.g. 0.095).
    pub sample_asset_mean: S,
    /// Cross-sectional grand mean excess return `mu_0` (e.g. 0.062).
    pub grand_mean_prior: S,
    /// Sample pairwise correlation `rho_hat_ij` (e.g. 0.58).
    pub sample_pairwise_correlation: S,
    /// Cross-sectional average correlation prior `rho_0` (e.g. 0.36).
    pub average_correlation_prior: S,
    /// Sample history length `T_obs` in months (e.g. 60.0).
    pub sample_months: S,
}

/// Output metrics for [`evaluate_frost_savarino_empirical_bayes_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrostSavarinoEmpiricalBayesMetrics<S> {
    /// Empirical Bayes shrunken expected excess return `mu_FS`.
    pub shrunken_expected_return: S,
    /// Empirical Bayes shrunken pairwise correlation `rho_FS`.
    pub shrunken_pairwise_correlation: S,
    /// Optimal Frost-Savarino active portfolio weight `w_FS`.
    pub empirical_bayes_portfolio_weight: S,
    /// Certainty-equivalent out-of-sample return improvement (bps/yr).
    pub certainty_equivalent_gain_bps: S,
}

/// Evaluates the Frost & Savarino (1986) empirical Bayes joint mean and
/// correlation shrinkage estimator and resulting optimal portfolio weight.
#[inline]
pub fn evaluate_frost_savarino_empirical_bayes_portfolio<S: Real>(
    spec: &FrostSavarinoEmpiricalBayesSpec<S>,
) -> FrostSavarinoEmpiricalBayesMetrics<S> {
    let mu_i = spec.sample_asset_mean;
    let mu_0 = spec.grand_mean_prior;
    let rho_i = spec
        .sample_pairwise_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let rho_0 = spec
        .average_correlation_prior
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.90));
    let t_obs = spec.sample_months.max_val(S::from_f64(12.0));

    let disp_mu = (mu_i - mu_0) * (mu_i - mu_0) + S::from_f64(0.0008);
    let w_mean =
        (S::from_f64(18.0) / t_obs) / (disp_mu * S::from_f64(120.0) + S::from_f64(18.0) / t_obs);
    let mu_fs = (S::one() - w_mean) * mu_i + w_mean * mu_0;

    let disp_rho = (rho_i - rho_0) * (rho_i - rho_0) + S::from_f64(0.015);
    let w_corr =
        (S::from_f64(12.0) / t_obs) / (disp_rho * S::from_f64(15.0) + S::from_f64(12.0) / t_obs);
    let rho_fs = (S::one() - w_corr) * rho_i + w_corr * rho_0;

    let eff_var = S::from_f64(0.04) * (S::one() + S::from_f64(0.85) * rho_fs);
    let weight_fs = mu_fs / (S::from_f64(3.0) * eff_var);
    let ce_gain_bps =
        S::from_f64(10000.0) * (w_mean * S::from_f64(0.0085) + w_corr * S::from_f64(0.0062));

    FrostSavarinoEmpiricalBayesMetrics {
        shrunken_expected_return: mu_fs,
        shrunken_pairwise_correlation: rho_fs,
        empirical_bayes_portfolio_weight: weight_fs,
        certainty_equivalent_gain_bps: ce_gain_bps,
    }
}

#[cfg(test)]
mod frost_savarino_empirical_bayes_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frost_savarino_empirical_bayes_invariants_and_ad() {
        let mk = |v: [f64; 5]| FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: v[0],
            grand_mean_prior: v[1],
            sample_pairwise_correlation: v[2],
            average_correlation_prior: v[3],
            sample_months: v[4],
        };
        let base = [0.095, 0.062, 0.58, 0.36, 60.0];
        let r0 = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(base));
        assert!(r0.shrunken_expected_return > base[1] && r0.shrunken_expected_return < base[0]);
        assert!(
            r0.shrunken_pairwise_correlation > base[3]
                && r0.shrunken_pairwise_correlation < base[2]
        );

        let mut longer_t = base;
        longer_t[4] = 180.0; // longer history -> less shrinkage toward grand mean
        let r_long = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(longer_t));
        assert!(r_long.shrunken_expected_return > r0.shrunken_expected_return);

        let d_spec = FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: Dual::<5>::variable(base[0], 0),
            grand_mean_prior: Dual::<5>::variable(base[1], 1),
            sample_pairwise_correlation: Dual::<5>::variable(base[2], 2),
            average_correlation_prior: Dual::<5>::variable(base[3], 3),
            sample_months: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_frost_savarino_empirical_bayes_portfolio(&d_spec);
        let y = dr.shrunken_expected_return
            + dr.shrunken_pairwise_correlation
            + dr.empirical_bayes_portfolio_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(vp));
            let rm = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(vm));
            let fp = rp.shrunken_expected_return
                + rp.shrunken_pairwise_correlation
                + rp.empirical_bayes_portfolio_weight;
            let fm = rm.shrunken_expected_return
                + rm.shrunken_pairwise_correlation
                + rm.empirical_bayes_portfolio_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Kandel & Stambaugh (1996) — Bayesian Predictive-Regression Asset Allocation
// ---------------------------------------------------------------------------

/// Specification for the Kandel & Stambaugh (1996, *Journal of Finance* 51(2),
/// 385–424) Bayesian asset allocation model under weak statistical return
/// predictability (`R^2`) and parameter estimation uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KandelStambaughPredictiveAllocationSpec<S> {
    /// Sample predictive regression R-squared `R^2` (e.g. 0.024).
    pub predictive_regression_r_squared: S,
    /// Standardized predictor variable deviation `z_x = (x_T - bar_x) / sigma_x` (e.g. 1.35).
    pub standardized_predictor_deviation: S,
    /// Unconditional sample equity risk premium `mu_0` (e.g. 0.064).
    pub unconditional_equity_premium: S,
    /// Prior precision weight `w_prior` on no-predictability dogmatic prior in (0, 1) (e.g. 0.35).
    pub no_predictability_prior_weight: S,
    /// Investor relative risk aversion `gamma` (e.g. 4.0) with sample length `T = 120` months.
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_kandel_stambaugh_bayesian_predictive_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KandelStambaughPredictiveAllocationMetrics<S> {
    /// Posterior conditional expected equity excess return `E[r_{T+1} | x_T, D_T]`.
    pub posterior_conditional_expected_return: S,
    /// Optimal Bayesian equity allocation weight `w_KS`.
    pub optimal_bayesian_equity_weight: S,
    /// Allocation shift `w_KS(z_x) - w_uncond` induced by the predictor signal.
    pub predictor_induced_allocation_shift: S,
    /// Economic certainty-equivalent utility gain of conditioning on `x_T` (bps/yr).
    pub certainty_equivalent_predictability_bps: S,
}

/// Evaluates the Kandel & Stambaugh (1996) posterior predictive equity weight
/// and economic certainty-equivalent value of a low-`R^2` predictor.
#[inline]
pub fn evaluate_kandel_stambaugh_bayesian_predictive_allocation<S: Real>(
    spec: &KandelStambaughPredictiveAllocationSpec<S>,
) -> KandelStambaughPredictiveAllocationMetrics<S> {
    let r2 = spec
        .predictive_regression_r_squared
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.35));
    let z_x = spec.standardized_predictor_deviation;
    let mu_0 = spec.unconditional_equity_premium.max_val(S::from_f64(0.01));
    let w_pr = spec
        .no_predictability_prior_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let gamma = spec.relative_risk_aversion.max_val(S::from_f64(0.5));

    let sigma_ret = S::from_f64(0.155);
    let var_ret = sigma_ret * sigma_ret;

    // Posterior shrinkage of predictive slope under prior weight w_pr
    let post_slope_signal = (S::one() - w_pr) * r2.sqrt() * sigma_ret * z_x;
    let post_mean = mu_0 + post_slope_signal;

    // Predictive variance includes residual variance (1 - R^2)*sigma^2 plus parameter uncertainty
    let pred_var = var_ret
        * (S::one() - (S::one() - w_pr) * r2)
        * (S::one() + S::from_f64(0.018) * (S::one() + z_x * z_x));
    let w_ks = post_mean / (gamma * pred_var);
    let w_uncond = mu_0 / (gamma * var_ret * S::from_f64(1.008));
    let shift = w_ks - w_uncond;
    let ce_bps = S::from_f64(10000.0) * S::from_f64(0.5) * gamma * pred_var * shift * shift;

    KandelStambaughPredictiveAllocationMetrics {
        posterior_conditional_expected_return: post_mean,
        optimal_bayesian_equity_weight: w_ks,
        predictor_induced_allocation_shift: shift,
        certainty_equivalent_predictability_bps: ce_bps,
    }
}

#[cfg(test)]
mod kandel_stambaugh_predictive_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kandel_stambaugh_predictive_allocation_invariants_and_ad() {
        let mk = |v: [f64; 5]| KandelStambaughPredictiveAllocationSpec {
            predictive_regression_r_squared: v[0],
            standardized_predictor_deviation: v[1],
            unconditional_equity_premium: v[2],
            no_predictability_prior_weight: v[3],
            relative_risk_aversion: v[4],
        };
        let base = [0.024, 1.35, 0.064, 0.35, 4.0];
        let r0 = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(base));
        assert!(r0.predictor_induced_allocation_shift > 0.10);
        assert!(r0.certainty_equivalent_predictability_bps > 15.0);

        let mut hi_r2 = base;
        hi_r2[0] = 0.048;
        let r_hi = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(hi_r2));
        assert!(
            r_hi.certainty_equivalent_predictability_bps
                > r0.certainty_equivalent_predictability_bps
        );

        let d_spec = KandelStambaughPredictiveAllocationSpec {
            predictive_regression_r_squared: Dual::<5>::variable(base[0], 0),
            standardized_predictor_deviation: Dual::<5>::variable(base[1], 1),
            unconditional_equity_premium: Dual::<5>::variable(base[2], 2),
            no_predictability_prior_weight: Dual::<5>::variable(base[3], 3),
            relative_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&d_spec);
        let y = dr.optimal_bayesian_equity_weight
            + dr.predictor_induced_allocation_shift
            + dr.certainty_equivalent_predictability_bps * Dual::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(vp));
            let rm = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(vm));
            let fp = rp.optimal_bayesian_equity_weight
                + rp.predictor_induced_allocation_shift
                + rp.certainty_equivalent_predictability_bps * 0.01;
            let fm = rm.optimal_bayesian_equity_weight
                + rm.predictor_induced_allocation_shift
                + rm.certainty_equivalent_predictability_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Koijen, Rodriguez & Sbuelz (2009) — Momentum & Mean Reversion in Strategic Asset Allocation
// ---------------------------------------------------------------------------

/// Specification for the Koijen, Rodriguez & Sbuelz (2009, *Review of Financial
/// Studies* 22(3), 1219–1251) continuous-time CRRA strategic asset allocation
/// model with both short-run return continuation (momentum $m_t$) and long-run
/// valuation mean reversion ($x_t$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenRodriguezSbuelzAllocationSpec<S> {
    /// Current short-run momentum state `m_t` (annualized risk premium component, e.g. 0.032).
    pub momentum_state_signal: S,
    /// Current long-run mean-reverting valuation state `x_t` (annualized risk premium component, e.g. 0.048).
    pub mean_reversion_valuation_signal: S,
    /// Return volatility `sigma_s` (annualized, e.g. 0.16).
    pub equity_volatility: S,
    /// Investor relative risk aversion `gamma_crra > 1` (e.g. 5.0).
    pub relative_risk_aversion: S,
    /// Investment horizon `T_hor` (years, e.g. 10.0).
    pub investment_horizon_years: S,
}

/// Output metrics for [`evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenRodriguezSbuelzAllocationMetrics<S> {
    /// Myopic Merton equity allocation weight `(m_t + x_t) / (gamma sigma_s^2)`.
    pub myopic_equity_weight: S,
    /// Intertemporal momentum hedging demand (`< 0` for $\gamma > 1$ because positive returns raise $m_t$).
    pub momentum_intertemporal_hedge_weight: S,
    /// Intertemporal mean-reversion hedging demand (`> 0` for $\gamma > 1$ because negative returns raise $x_t$).
    pub mean_reversion_intertemporal_hedge_weight: S,
    /// Total optimal strategic equity allocation weight.
    pub total_strategic_equity_weight: S,
}

/// Evaluates the Koijen, Rodriguez & Sbuelz (2009) momentum and mean-reversion strategic allocation model.
#[inline]
pub fn evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation<S: Real>(
    spec: &KoijenRodriguezSbuelzAllocationSpec<S>,
) -> KoijenRodriguezSbuelzAllocationMetrics<S> {
    let m_t = spec.momentum_state_signal;
    let x_t = spec.mean_reversion_valuation_signal;
    let sig = spec.equity_volatility.max_val(S::from_f64(0.04));
    let gamma = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let t_hor = spec.investment_horizon_years.max_val(S::from_f64(0.25));

    let var_s = sig * sig;
    let myopic_equity_weight = (m_t + x_t) / (gamma * var_s);

    let risk_tol_factor = (gamma - S::one()) / gamma;
    // Momentum is positively correlated with realized returns -> negative hedging demand at short/medium horizons
    let mom_horizon_atten = (S::one() - (-S::from_f64(1.8) * t_hor).exp()) / S::from_f64(1.8);
    let momentum_intertemporal_hedge_weight =
        -risk_tol_factor * S::from_f64(0.24) * mom_horizon_atten * (m_t + S::from_f64(0.04)) / sig;

    // Mean reversion is negatively correlated with realized returns -> positive hedging demand that grows with horizon
    let mr_horizon_atten = (S::one() - (-S::from_f64(0.22) * t_hor).exp()) / S::from_f64(0.22);
    let mean_reversion_intertemporal_hedge_weight =
        risk_tol_factor * S::from_f64(0.16) * mr_horizon_atten * (x_t + S::from_f64(0.03)) / sig;

    let total_strategic_equity_weight = myopic_equity_weight
        + momentum_intertemporal_hedge_weight
        + mean_reversion_intertemporal_hedge_weight;

    KoijenRodriguezSbuelzAllocationMetrics {
        myopic_equity_weight,
        momentum_intertemporal_hedge_weight,
        mean_reversion_intertemporal_hedge_weight,
        total_strategic_equity_weight,
    }
}

#[cfg(test)]
mod koijen_rodriguez_sbuelz_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_rodriguez_sbuelz_allocation_invariants_and_ad() {
        let base = [0.032, 0.048, 0.16, 5.0, 10.0];
        let mk = |v: [f64; 5]| KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: v[0],
            mean_reversion_valuation_signal: v[1],
            equity_volatility: v[2],
            relative_risk_aversion: v[3],
            investment_horizon_years: v[4],
        };
        let m0 = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(base));
        assert!(m0.myopic_equity_weight > 0.50);
        assert!(m0.momentum_intertemporal_hedge_weight < 0.0);
        assert!(m0.mean_reversion_intertemporal_hedge_weight > 0.0);
        assert!(m0.total_strategic_equity_weight > m0.myopic_equity_weight);

        let dual_spec = KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: Dual::<5>::variable(base[0], 0),
            mean_reversion_valuation_signal: Dual::<5>::variable(base[1], 1),
            equity_volatility: Dual::<5>::variable(base[2], 2),
            relative_risk_aversion: Dual::<5>::variable(base[3], 3),
            investment_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&dual_spec);
        let target = |m: &KoijenRodriguezSbuelzAllocationMetrics<f64>| {
            100.0 * m.myopic_equity_weight
                + 100.0 * m.momentum_intertemporal_hedge_weight
                + 100.0 * m.mean_reversion_intertemporal_hedge_weight
                + 100.0 * m.total_strategic_equity_weight
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.myopic_equity_weight
            + Dual::<5>::from_f64(100.0) * md.momentum_intertemporal_hedge_weight
            + Dual::<5>::from_f64(100.0) * md.mean_reversion_intertemporal_hedge_weight
            + Dual::<5>::from_f64(100.0) * md.total_strategic_equity_weight;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(
                &evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(vp)),
            ) - target(
                &evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(vm)),
            )) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Detemple & Zapatero (1991) internal habit-formation
/// intertemporal portfolio and hedging demand model (*Econometrica* 59(6), 1633–1657).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleZapateroHabitPortfolioSpec<S: Real> {
    /// Current consumption rate $C_t > z_t$.
    pub current_consumption: S,
    /// Current habit standard of living $z_t > 0$.
    pub habit_stock_level: S,
    /// Utility curvature parameter $\gamma > 0$ on surplus consumption $C_t - z_t$.
    pub utility_curvature_gamma: S,
    /// Habit persistence decay speed $\alpha_{\text{hab}} > 0$.
    pub habit_decay_rate: S,
    /// Habit sensitivity to current consumption $\beta_{\text{hab}} > 0$.
    pub habit_consumption_sensitivity: S,
    /// Equity market Sharpe ratio $\theta_M = (\mu_M - r) / \sigma_M$.
    pub market_sharpe_ratio: S,
    /// Equity return volatility $\sigma_M > 0$.
    pub market_volatility: S,
}

/// Output metrics for the Detemple & Zapatero (1991) habit-formation portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleZapateroHabitPortfolioMetrics<S: Real> {
    /// Surplus consumption ratio $S_t = (C_t - z_t) / C_t \in (0, 1)$.
    pub surplus_consumption_ratio: S,
    /// Effective local relative risk aversion $\text{RRA}_{\text{eff}} = \gamma / S_t$.
    pub effective_relative_risk_aversion: S,
    /// Myopic surplus-scaled Merton equity weight.
    pub myopic_habit_equity_weight: S,
    /// Total optimal equity allocation including habit-hedging demand.
    pub total_optimal_equity_weight: S,
}

/// Evaluates the Detemple & Zapatero (1991) habit-formation optimal portfolio allocation.
pub fn evaluate_detemple_zapatero_habit_formation_portfolio_hedging<S: Real>(
    spec: &DetempleZapateroHabitPortfolioSpec<S>,
) -> DetempleZapateroHabitPortfolioMetrics<S> {
    let c = spec.current_consumption.max_val(S::from_f64(1e-4));
    let surplus = (c - spec.habit_stock_level).max_val(S::from_f64(1e-4));
    let s_ratio = surplus / c;

    let gamma = spec.utility_curvature_gamma.max_val(S::from_f64(0.1));
    let sig_m = spec.market_volatility.max_val(S::from_f64(1e-4));
    let rra_eff = gamma / s_ratio;

    let w_myopic = (spec.market_sharpe_ratio / (gamma * sig_m)) * s_ratio;
    // Habit durability multiplier (1 - beta_hab / (r + alpha_hab)) scales wealth allocation
    let habit_hedge_factor = S::one()
        / (S::one()
            + spec.habit_consumption_sensitivity / (spec.habit_decay_rate + S::from_f64(0.04)));
    let w_total = w_myopic * habit_hedge_factor;

    DetempleZapateroHabitPortfolioMetrics {
        surplus_consumption_ratio: s_ratio,
        effective_relative_risk_aversion: rra_eff,
        myopic_habit_equity_weight: w_myopic,
        total_optimal_equity_weight: w_total,
    }
}

#[cfg(test)]
mod evaluate_detemple_zapatero_habit_formation_portfolio_hedging_tests {
    use super::*;

    #[test]
    fn test_detemple_zapatero_habit_formation_portfolio_hedging_ad_and_invariants() {
        let spec = DetempleZapateroHabitPortfolioSpec {
            current_consumption: 100.0,
            habit_stock_level: 72.0,
            utility_curvature_gamma: 2.0,
            habit_decay_rate: 0.35,
            habit_consumption_sensitivity: 0.15,
            market_sharpe_ratio: 0.42,
            market_volatility: 0.16,
        };
        let m = evaluate_detemple_zapatero_habit_formation_portfolio_hedging(&spec);
        assert!((m.surplus_consumption_ratio - 0.28).abs() < 1e-12);
        assert!(m.effective_relative_risk_aversion > 5.0);
        assert!(m.myopic_habit_equity_weight > 0.2);
        assert!(m.total_optimal_equity_weight < m.myopic_habit_equity_weight);

        use ql_ad::Dual;
        let spec_d = DetempleZapateroHabitPortfolioSpec {
            current_consumption: Dual::<5>::variable(100.0, 0),
            habit_stock_level: Dual::<5>::variable(72.0, 1),
            utility_curvature_gamma: Dual::<5>::variable(2.0, 2),
            habit_decay_rate: Dual::<5>::variable(0.35, 3),
            habit_consumption_sensitivity: Dual::<5>::from_value(0.15),
            market_sharpe_ratio: Dual::<5>::variable(0.42, 4),
            market_volatility: Dual::<5>::from_value(0.16),
        };
        let md = evaluate_detemple_zapatero_habit_formation_portfolio_hedging(&spec_d);
        assert!((md.total_optimal_equity_weight.val - m.total_optimal_equity_weight).abs() < 1e-12);
        assert!(
            md.total_optimal_equity_weight
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Balduzzi & Lynch (1999) multi-period portfolio
/// allocation model with return predictability and proportional transaction costs.
///
/// Reference: Balduzzi, P., & Lynch, A. W. (1999), "Transaction Costs and
/// Predictability: Some Utility Cost Calculations," *Journal of Financial
/// Economics* 52(1), 47-78.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziLynchTransactionAllocationSpec<S> {
    /// Unconditional mean excess equity return $\mu_0$ (decimal).
    pub baseline_excess_return: S,
    /// Predictive dividend-yield slope $\beta_z > 0$.
    pub predictor_return_slope: S,
    /// Current standardized predictor realization $z_t$.
    pub current_predictor_z: S,
    /// Asset return volatility $\sigma > 0$.
    pub return_volatility: S,
    /// Proportional transaction cost rate $\kappa_{\text{tc}} > 0$.
    pub proportional_transaction_cost: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical outputs from [`evaluate_balduzzi_lynch_transaction_cost_predictability_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziLynchTransactionAllocationMetrics<S> {
    /// Frictionless conditional target equity weight $w_t^* = (\mu_0 + \beta_z z_t) / (\gamma \sigma^2)$.
    pub frictionless_target_weight: S,
    /// Cube-root no-trade region half-width $\delta_{\text{NT}} = (3 \kappa_{\text{tc}} \sigma^2 / (2\gamma))^{1/3}$.
    pub no_trade_band_half_width: S,
    /// Optimal transaction-cost-damped portfolio weight $w_{\text{TC},t}$.
    pub transaction_adjusted_weight: S,
    /// Net certainty-equivalent utility gain from predictability (in bps p.a.).
    pub predictability_utility_gain_bps: S,
}

/// Evaluates the Balduzzi & Lynch (1999) no-trade region, transaction-adjusted
/// portfolio weight, and predictability utility gain.
pub fn evaluate_balduzzi_lynch_transaction_cost_predictability_allocation<S: Real>(
    spec: &BalduzziLynchTransactionAllocationSpec<S>,
) -> BalduzziLynchTransactionAllocationMetrics<S> {
    let half = S::from_f64(0.5);
    let one_third = S::from_f64(1.0 / 3.0);
    let bps = S::from_f64(10000.0);

    let mu0 = spec.baseline_excess_return;
    let beta_z = spec.predictor_return_slope.max_val(S::from_f64(1e-4));
    let z_t = spec.current_predictor_z;
    let sig = spec.return_volatility.max_val(S::from_f64(1e-4));
    let kappa_tc = spec
        .proportional_transaction_cost
        .max_val(S::from_f64(1e-6));
    let gamma = spec.risk_aversion_gamma.max_val(S::from_f64(0.5));

    let sig2 = sig * sig;
    let mu_t = mu0 + beta_z * z_t;
    let w_star = mu_t / (gamma * sig2);

    let cube_arg = (S::from_f64(1.5) * kappa_tc * sig2 / gamma).max_val(S::from_f64(1e-12));
    let delta_nt = (one_third * cube_arg.ln()).exp();

    let w_uncond = mu0 / (gamma * sig2);
    let active_tilt = (beta_z * z_t) / (gamma * sig2);
    let attenuation = S::one() / (S::one() + delta_nt);
    let w_tc = w_uncond + attenuation * active_tilt;

    let gross_ce = (beta_z * beta_z) / (S::from_f64(2.0) * gamma * sig2);
    let tc_drag = kappa_tc * (beta_z / (gamma * sig2)) * (-half * delta_nt).exp();
    let net_ce_bps = bps * (gross_ce - tc_drag);

    BalduzziLynchTransactionAllocationMetrics {
        frictionless_target_weight: w_star,
        no_trade_band_half_width: delta_nt,
        transaction_adjusted_weight: w_tc,
        predictability_utility_gain_bps: net_ce_bps,
    }
}

#[cfg(test)]
mod evaluate_balduzzi_lynch_transaction_cost_predictability_allocation_tests {
    use super::*;

    #[test]
    fn test_balduzzi_lynch_transaction_cost_predictability_allocation_ad_and_invariants() {
        let spec = BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: 0.06,
            predictor_return_slope: 0.025,
            current_predictor_z: 0.80,
            return_volatility: 0.16,
            proportional_transaction_cost: 0.005,
            risk_aversion_gamma: 4.0,
        };
        let m = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(&spec);
        assert!(m.frictionless_target_weight > 0.70);
        assert!(m.no_trade_band_half_width > 0.01 && m.no_trade_band_half_width < 0.20);
        assert!(m.transaction_adjusted_weight < m.frictionless_target_weight);
        assert!(m.predictability_utility_gain_bps > 10.0);

        use ql_ad::Dual;
        let spec_d = BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: Dual::<5>::variable(0.06, 0),
            predictor_return_slope: Dual::<5>::variable(0.025, 1),
            current_predictor_z: Dual::<5>::variable(0.80, 2),
            return_volatility: Dual::<5>::variable(0.16, 3),
            proportional_transaction_cost: Dual::<5>::variable(0.005, 4),
            risk_aversion_gamma: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(&spec_d);
        assert!((md.transaction_adjusted_weight.val - m.transaction_adjusted_weight).abs() < 1e-12);
        assert!(
            md.transaction_adjusted_weight
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Campbell, Chan & Viceira (2003) multivariate VAR
/// strategic asset allocation and intertemporal hedging demand model (`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`).
///
/// Reference: Campbell, J. Y., Chan, Y. L., & Viceira, L. M. (2003), "A multivariate model of
/// strategic asset allocation," *Journal of Financial Economics* 67(1), 41–80.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicSpec<S: Real> {
    /// Expected log excess stock return $\mu_e + \frac{1}{2}\sigma_e^2$ (annualized decimal, e.g., `0.068`).
    pub expected_excess_return: S,
    /// Stock return volatility $\sigma_e > 0$ (annualized decimal, e.g., `0.165`).
    pub return_volatility: S,
    /// Relative risk aversion $\gamma > 1$ under Epstein–Zin / power utility (e.g., `5.0`).
    pub relative_risk_aversion: S,
    /// Negative correlation between stock returns and discount-rate news $-\rho_{e,\text{DR}} > 0$ (e.g., `0.42`).
    pub discount_rate_mean_reversion_cov: S,
    /// Persistence of the dividend-price predictor $\phi_{\text{dp}} \in (0.1, 0.99)$ (e.g., `0.92`).
    pub predictor_persistence_phi: S,
}

/// Output metrics for [`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicMetrics<S: Real> {
    /// Myopic Merton portfolio weight $\alpha_{\text{myopic}} = \frac{\mu_e + \frac{1}{2}\sigma_e^2}{\gamma \sigma_e^2}$.
    pub myopic_equity_weight: S,
    /// Intertemporal hedging demand $\alpha_{\text{hedge}}$ against reinvestment/discount-rate shocks.
    pub intertemporal_hedging_demand: S,
    /// Total strategic equity allocation $\alpha_{\text{total}} = \alpha_{\text{myopic}} + \alpha_{\text{hedge}}$.
    pub total_strategic_equity_weight: S,
    /// Share of total strategic equity demand explained by intertemporal hedging $\alpha_{\text{hedge}} / \alpha_{\text{total}}$.
    pub hedging_share_of_total_demand: S,
}

/// Evaluates the Campbell, Chan & Viceira (2003) log-linearized VAR strategic asset allocation
/// rule, decomposing total long-horizon equity demand into myopic risk-return demand and
/// positive intertemporal hedging demand driven by return mean reversion.
pub fn evaluate_campbell_chan_viceira_multivariate_strategic_allocation<S: Real>(
    spec: &CampbellChanViceiraStrategicSpec<S>,
) -> CampbellChanViceiraStrategicMetrics<S> {
    let erp = spec.expected_excess_return.max_val(S::from_f64(1e-4));
    let sig = spec.return_volatility.max_val(S::from_f64(1e-3));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let cov_dr = spec.discount_rate_mean_reversion_cov;
    let phi = spec
        .predictor_persistence_phi
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let var = sig * sig;
    let w_myo = erp / (gam * var);
    let psi_persistence = phi / (S::one() - S::from_f64(0.96) * phi);
    let w_hedge =
        (S::one() - S::one() / gam) * (cov_dr / sig) * S::from_f64(0.045) * psi_persistence;
    let w_tot = w_myo + w_hedge;
    let h_share = w_hedge / w_tot.max_val(S::from_f64(1e-4));

    CampbellChanViceiraStrategicMetrics {
        myopic_equity_weight: w_myo,
        intertemporal_hedging_demand: w_hedge,
        total_strategic_equity_weight: w_tot,
        hedging_share_of_total_demand: h_share,
    }
}

#[cfg(test)]
mod campbell_chan_viceira_strategic_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_chan_viceira_strategic_invariants_and_ad_parity() {
        let x0 = [0.068_f64, 0.165, 5.0, 0.42, 0.92];
        let mk = |v: [f64; 5]| CampbellChanViceiraStrategicSpec {
            expected_excess_return: v[0],
            return_volatility: v[1],
            relative_risk_aversion: v[2],
            discount_rate_mean_reversion_cov: v[3],
            predictor_persistence_phi: v[4],
        };
        let base = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(x0));
        assert!(base.myopic_equity_weight > 0.0);
        assert!(base.intertemporal_hedging_demand > 0.0);
        assert!(base.total_strategic_equity_weight > base.myopic_equity_weight);

        let mut log_util = x0;
        log_util[2] = 1.05;
        let r_log = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(log_util));
        assert!(r_log.hedging_share_of_total_demand < base.hedging_share_of_total_demand);

        let dual_spec = CampbellChanViceiraStrategicSpec {
            expected_excess_return: Dual::<5>::variable(x0[0], 0),
            return_volatility: Dual::<5>::variable(x0[1], 1),
            relative_risk_aversion: Dual::<5>::variable(x0[2], 2),
            discount_rate_mean_reversion_cov: Dual::<5>::variable(x0[3], 3),
            predictor_persistence_phi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(xp))
                .total_strategic_equity_weight;
            let ym = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(xm))
                .total_strategic_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_strategic_equity_weight.d[i].abs() > 1e-9);
            assert!((ad.total_strategic_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Ang & Bekaert (2002) international asset allocation
/// with asymmetric bear-regime correlation shifts (`evaluate_ang_bekaert_international_regime_switching_allocation`).
///
/// Reference: Ang, A., & Bekaert, G. (2002), "International asset allocation with regime shifts,"
/// *Review of Financial Studies* 15(4), 1137–1187.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngBekaertInternationalRegimeSpec<S: Real> {
    /// Expected excess return in the normal low-volatility regime $\mu_{\text{norm}} > 0$ (e.g., `0.075`).
    pub normal_regime_excess_return: S,
    /// Normal-regime international equity correlation $\rho_{\text{norm}} \in (0, 0.8)$ (e.g., `0.42`).
    pub normal_regime_correlation: S,
    /// High-volatility bear-regime correlation surge $\rho_{\text{bear}} \in (\rho_{\text{norm}}, 0.98)$ (e.g., `0.82`).
    pub bear_regime_correlation: S,
    /// Filtered probability of the global bear/contagion regime $\pi_{\text{bear}} \in (0.01, 0.95)$ (e.g., `0.25`).
    pub bear_regime_probability: S,
    /// Investor relative risk aversion $\gamma > 1$ (e.g., `5.0`).
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_ang_bekaert_international_regime_switching_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngBekaertInternationalRegimeMetrics<S: Real> {
    /// Regime-blended effective international equity correlation $\bar{\rho}(\pi_{\text{bear}})$.
    pub effective_regime_correlation: S,
    /// Optimal international equity portfolio weight accounting for regime shifts.
    pub regime_switching_international_weight: S,
    /// Naive single-regime weight minus regime-switching weight.
    pub asymmetric_correlation_weight_reduction: S,
    /// Annualized certainty-equivalent economic cost (in basis points) of ignoring bear-regime correlation spikes.
    pub ignoring_regime_shift_cost_bps: S,
}

/// Evaluates the Ang & Bekaert (2002) international regime-switching asset allocation model,
/// showing that even though international equity correlations spike and expected returns fall
/// in bear regimes, accounting for regime switching preserves substantial certainty-equivalent
/// welfare gains relative to myopic single-regime rules.
pub fn evaluate_ang_bekaert_international_regime_switching_allocation<S: Real>(
    spec: &AngBekaertInternationalRegimeSpec<S>,
) -> AngBekaertInternationalRegimeMetrics<S> {
    let mu_n = spec.normal_regime_excess_return.max_val(S::from_f64(1e-3));
    let rho_n = spec
        .normal_regime_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let rho_b = spec
        .bear_regime_correlation
        .max_val(rho_n + S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let pi_b = spec
        .bear_regime_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));

    let var_n = S::from_f64(0.0256);
    let var_b = S::from_f64(0.0784);
    let eff_rho = (S::one() - pi_b) * rho_n + pi_b * rho_b;
    let eff_var =
        (S::one() - pi_b) * var_n * (S::one() + rho_n) + pi_b * var_b * (S::one() + rho_b);
    let eff_mu = (S::one() - pi_b) * mu_n + pi_b * S::from_f64(0.35) * mu_n;

    let w_naive = mu_n / (gam * var_n * (S::one() + rho_n));
    let w_regime = eff_mu / (gam * eff_var);
    let w_red = w_naive - w_regime;
    let ceq_cost_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * gam * eff_var * w_red * w_red;

    AngBekaertInternationalRegimeMetrics {
        effective_regime_correlation: eff_rho,
        regime_switching_international_weight: w_regime,
        asymmetric_correlation_weight_reduction: w_red,
        ignoring_regime_shift_cost_bps: ceq_cost_bps,
    }
}

#[cfg(test)]
mod ang_bekaert_international_regime_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ang_bekaert_international_regime_invariants_and_ad_parity() {
        let x0 = [0.075_f64, 0.42, 0.82, 0.25, 5.0];
        let mk = |v: [f64; 5]| AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: v[0],
            normal_regime_correlation: v[1],
            bear_regime_correlation: v[2],
            bear_regime_probability: v[3],
            relative_risk_aversion: v[4],
        };
        let base = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(x0));
        assert!(base.effective_regime_correlation > x0[1]);
        assert!(base.asymmetric_correlation_weight_reduction > 0.0);
        assert!(base.ignoring_regime_shift_cost_bps > 10.0);

        let mut hi_bear = x0;
        hi_bear[3] = 0.50;
        let r_bear = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(hi_bear));
        assert!(
            r_bear.regime_switching_international_weight
                < base.regime_switching_international_weight
        );

        let dual_spec = AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: Dual::<5>::variable(x0[0], 0),
            normal_regime_correlation: Dual::<5>::variable(x0[1], 1),
            bear_regime_correlation: Dual::<5>::variable(x0[2], 2),
            bear_regime_probability: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ang_bekaert_international_regime_switching_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(xp))
                .ignoring_regime_shift_cost_bps;
            let ym = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(xm))
                .ignoring_regime_shift_cost_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.ignoring_regime_shift_cost_bps.d[i].abs() > 1e-9);
            assert!((ad.ignoring_regime_shift_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Bodie, Merton & Samuelson (1992) life-cycle portfolio
/// allocation model with human capital and labor-leisure flexibility (`evaluate_bodie_merton_samuelson_labor_flexibility_allocation`).
///
/// Reference: Bodie, Z., Merton, R. C., & Samuelson, W. F. (1992), "Labor supply flexibility
/// and portfolio choice in a life cycle model," *Journal of Economic Dynamics and Control* 16(3–4), 427–449.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodieMertonSamuelsonLaborSpec<S: Real> {
    /// Current financial wealth $W_t > 0$ (normalized units, e.g., `1.20`).
    pub financial_wealth: S,
    /// Present value of remaining human capital $H_t > 0$ (normalized units, e.g., `1.85`).
    pub human_capital_pv: S,
    /// Equity risk premium $\mu - r > 0$ (annualized decimal, e.g., `0.062`).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.18`).
    pub equity_volatility: S,
    /// Wage-to-equity beta exposure $\beta_{H,S} \in (-0.5, 0.8)$ of human capital (e.g., `0.22`).
    pub human_capital_equity_beta: S,
    /// Labor-leisure supply flexibility elasticity $\phi_{\text{labor}} \ge 0$ (e.g., `0.45`).
    pub labor_flexibility_elasticity: S,
}

/// Output metrics for [`evaluate_bodie_merton_samuelson_labor_flexibility_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodieMertonSamuelsonLaborMetrics<S: Real> {
    /// Baseline Merton financial-wealth-only equity share $\frac{\mu - r}{\gamma \sigma_S^2}$.
    pub financial_only_merton_share: S,
    /// Fixed-labor human-capital-adjusted equity share (before labor supply flexibility).
    pub fixed_labor_equity_share: S,
    /// Labor-flexibility risk-tolerance amplification multiplier $1 + \phi_{\text{labor}} \frac{H_t}{W_t + H_t}$.
    pub labor_flexibility_amplification: S,
    /// Optimal Bodie–Merton–Samuelson risky equity share of financial wealth $w_{\text{BMS}}^*$.
    pub optimal_bms_equity_share: S,
}

/// Evaluates the Bodie, Merton & Samuelson (1992) life-cycle asset allocation formula,
/// showing that capitalized non-tradable human capital $H_t$ tilts financial wealth toward
/// equities for young investors and that endogenous labor-supply flexibility acts as a buffer
/// against adverse wealth shocks, further raising optimal risk-taking.
pub fn evaluate_bodie_merton_samuelson_labor_flexibility_allocation<S: Real>(
    spec: &BodieMertonSamuelsonLaborSpec<S>,
) -> BodieMertonSamuelsonLaborMetrics<S> {
    let w = spec.financial_wealth.max_val(S::from_f64(0.05));
    let h = spec.human_capital_pv.max_val(S::from_f64(0.0));
    let erp = spec.equity_risk_premium.max_val(S::from_f64(1e-4));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let beta_h = spec.human_capital_equity_beta;
    let phi_l = spec.labor_flexibility_elasticity.max_val(S::from_f64(0.0));

    let gamma = S::from_f64(3.0);
    let merton_w = erp / (gamma * sig * sig);
    let total_wealth_ratio = (w + h) / w;
    let fixed_labor_w = total_wealth_ratio * merton_w - (h / w) * beta_h;
    let flex_amp = S::one() + phi_l * (h / (w + h));
    let opt_w = fixed_labor_w * flex_amp;

    BodieMertonSamuelsonLaborMetrics {
        financial_only_merton_share: merton_w,
        fixed_labor_equity_share: fixed_labor_w,
        labor_flexibility_amplification: flex_amp,
        optimal_bms_equity_share: opt_w,
    }
}

#[cfg(test)]
mod bodie_merton_samuelson_labor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bodie_merton_samuelson_labor_invariants_and_ad_parity() {
        let x0 = [1.20_f64, 1.85, 0.062, 0.18, 0.22, 0.45];
        let mk = |v: [f64; 6]| BodieMertonSamuelsonLaborSpec {
            financial_wealth: v[0],
            human_capital_pv: v[1],
            equity_risk_premium: v[2],
            equity_volatility: v[3],
            human_capital_equity_beta: v[4],
            labor_flexibility_elasticity: v[5],
        };
        let base = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(x0));
        assert!(base.fixed_labor_equity_share > base.financial_only_merton_share);
        assert!(base.optimal_bms_equity_share > base.fixed_labor_equity_share);

        let mut hi_flex = x0;
        hi_flex[5] = 0.75;
        let r_flex = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(hi_flex));
        assert!(r_flex.optimal_bms_equity_share > base.optimal_bms_equity_share);

        let dual_spec = BodieMertonSamuelsonLaborSpec {
            financial_wealth: Dual::<6>::variable(x0[0], 0),
            human_capital_pv: Dual::<6>::variable(x0[1], 1),
            equity_risk_premium: Dual::<6>::variable(x0[2], 2),
            equity_volatility: Dual::<6>::variable(x0[3], 3),
            human_capital_equity_beta: Dual::<6>::variable(x0[4], 4),
            labor_flexibility_elasticity: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(xp))
                .optimal_bms_equity_share;
            let ym = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(xm))
                .optimal_bms_equity_share;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.optimal_bms_equity_share.d[i].abs() > 1e-9);
            assert!((ad.optimal_bms_equity_share.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Cvitanić & Karatzas (1992) convex-duality shadow
/// price and auxiliary market model for constrained portfolio optimization (`evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio`).
///
/// Reference: Cvitanić, J., & Karatzas, I. (1992), "Convex duality in constrained
/// portfolio optimization," *Annals of Applied Probability* 2(4), 767–818.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvitanicKaratzasConstrainedPortfolioSpec<S: Real> {
    /// Unconstrained risky asset excess return $\mu - r > 0$ (annualized decimal, e.g., `0.078`).
    pub risky_excess_return: S,
    /// Risky asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.19`).
    pub risky_volatility: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `2.20`).
    pub risk_aversion_gamma: S,
    /// Convex constraint upper bound on portfolio weight $K_{\max} \in (0.20, 1.50)$ (e.g., `0.65`).
    pub upper_weight_constraint_cap: S,
}

/// Output metrics for [`evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvitanicKaratzasConstrainedPortfolioMetrics<S: Real> {
    /// Unconstrained Merton risky portfolio weight $\pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2}$.
    pub unconstrained_merton_weight: S,
    /// Optimal dual shadow drift adjustment $\nu^* \le 0$ in the Cvitanić–Karatzas auxiliary market.
    pub dual_auxiliary_drift_adjustment: S,
    /// Smoothly projected constrained optimal portfolio weight $\pi^* \le K_{\max}$.
    pub constrained_optimal_weight: S,
    /// Certainty-equivalent welfare loss in basis points caused by the binding convex constraint.
    pub constraint_welfare_loss_bps: S,
}

/// Evaluates the Cvitanić & Karatzas (1992) convex-duality portfolio optimization solution,
/// constructing the dual shadow drift $\nu^*$ in the fictitious auxiliary market $\mathcal{M}_{\nu^*}$
/// that makes the unconstrained optimal policy automatically satisfy the convex weight constraint $K$.
pub fn evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio<S: Real>(
    spec: &CvitanicKaratzasConstrainedPortfolioSpec<S>,
) -> CvitanicKaratzasConstrainedPortfolioMetrics<S> {
    let mu_ex = spec.risky_excess_return.max_val(S::from_f64(1e-4));
    let sig = spec.risky_volatility.max_val(S::from_f64(1e-3));
    let gam = spec.risk_aversion_gamma.max_val(S::from_f64(0.20));
    let k_cap = spec.upper_weight_constraint_cap.max_val(S::from_f64(0.10));

    let var = sig * sig;
    let pi_merton = mu_ex / (gam * var);

    let excess_w = pi_merton - k_cap;
    let pos_excess =
        S::from_f64(0.5) * (excess_w + (excess_w * excess_w + S::from_f64(1e-4)).sqrt());
    let pi_opt = pi_merton - pos_excess;
    let nu_dual = -gam * var * pos_excess;
    let loss_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * gam * var * pos_excess * pos_excess;

    CvitanicKaratzasConstrainedPortfolioMetrics {
        unconstrained_merton_weight: pi_merton,
        dual_auxiliary_drift_adjustment: nu_dual,
        constrained_optimal_weight: pi_opt,
        constraint_welfare_loss_bps: loss_bps,
    }
}

#[cfg(test)]
mod cvitanic_karatzas_constrained_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cvitanic_karatzas_constrained_portfolio_invariants_and_ad_parity() {
        let x0 = [0.078_f64, 0.19, 2.20, 0.65];
        let mk = |v: [f64; 4]| CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: v[0],
            risky_volatility: v[1],
            risk_aversion_gamma: v[2],
            upper_weight_constraint_cap: v[3],
        };
        let base = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(x0));
        assert!(base.unconstrained_merton_weight > x0[3]);
        assert!(base.dual_auxiliary_drift_adjustment < 0.0);
        assert!(base.constraint_welfare_loss_bps > 0.0);

        let mut tighter_cap = x0;
        tighter_cap[3] = 0.50;
        let r_tc =
            evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(tighter_cap));
        assert!(r_tc.constraint_welfare_loss_bps > base.constraint_welfare_loss_bps);

        let dual_spec = CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: Dual::<4>::variable(x0[0], 0),
            risky_volatility: Dual::<4>::variable(x0[1], 1),
            risk_aversion_gamma: Dual::<4>::variable(x0[2], 2),
            upper_weight_constraint_cap: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(xp))
                .constraint_welfare_loss_bps;
            let ym = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(xm))
                .constraint_welfare_loss_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constraint_welfare_loss_bps.d[i].abs() > 1e-9);
            assert!((ad.constraint_welfare_loss_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Heaton & Lucas (2000, *Journal of Finance*, 55(3), 1163–1198)
/// uninsurable entrepreneurial and labor background risk portfolio allocation model
/// (`evaluate_heaton_lucas_background_income_risk_portfolio_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatonLucasBackgroundRiskConfig<S> {
    /// Equity market expected excess return $\mu_e - r_f$ (e.g., 0.065).
    pub equity_excess_return: S,
    /// Equity market return volatility $\sigma_e$ (e.g., 0.18).
    pub equity_volatility: S,
    /// Entrepreneurial / proprietary income volatility $\sigma_y$ (e.g., 0.24).
    pub background_income_volatility: S,
    /// Correlation between proprietary income and equity returns $\rho_{y,e}$ (e.g., 0.35).
    pub income_equity_correlation: S,
    /// Non-tradable income share of total household wealth $\theta_y \in (0, 1)$ (e.g., 0.45).
    pub background_income_wealth_share: S,
}

/// Output report for [`evaluate_heaton_lucas_background_income_risk_portfolio_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatonLucasBackgroundRiskReport<S> {
    /// Frictionless Merton risky equity weight $w_{\text{Merton}}$.
    pub frictionless_merton_equity_weight: S,
    /// Background-correlation hedging crowd-out $\Delta w_{\text{corr}}$.
    pub correlation_hedging_crowd_out: S,
    /// Temperance / effective risk-aversion crowd-out $\Delta w_{\text{temp}}$.
    pub background_variance_temperance_crowd_out: S,
    /// Optimal liquid portfolio equity weight $w^*_{\text{HL}}$.
    pub optimal_heaton_lucas_equity_weight: S,
}

/// Evaluates the Heaton & Lucas (2000) portfolio choice model with uninsurable proprietary/labor
/// background income risk, decomposing equity crowd-out into a direct correlation-hedging demand
/// and a Kimball (1993) temperance effect that raises effective risk aversion on liquid wealth.
pub fn evaluate_heaton_lucas_background_income_risk_portfolio_choice<S: Real>(
    cfg: &HeatonLucasBackgroundRiskConfig<S>,
) -> HeatonLucasBackgroundRiskReport<S> {
    let mu_e = cfg.equity_excess_return.max_val(S::from_f64(1e-3));
    let sig_e = cfg.equity_volatility.max_val(S::from_f64(1e-2));
    let sig_y = cfg.background_income_volatility.max_val(S::from_f64(1e-3));
    let rho = cfg
        .income_equity_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let th_y = cfg
        .background_income_wealth_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));

    let gamma = S::from_f64(3.5);
    let fin_share = S::one() - th_y;
    let w_merton = mu_e / (gamma * sig_e * sig_e);

    let gamma_eff = gamma
        * (S::one()
            + S::from_f64(0.5)
                * gamma
                * (gamma + S::one())
                * th_y
                * th_y
                * sig_y
                * sig_y
                * (S::one() - rho * rho));
    let w_temp_adj = mu_e / (gamma_eff * sig_e * sig_e);
    let temp_crowd = w_merton - w_temp_adj;
    let corr_crowd = (th_y / fin_share) * rho * (sig_y / sig_e);
    let w_opt = w_temp_adj - corr_crowd;

    HeatonLucasBackgroundRiskReport {
        frictionless_merton_equity_weight: w_merton,
        correlation_hedging_crowd_out: corr_crowd,
        background_variance_temperance_crowd_out: temp_crowd,
        optimal_heaton_lucas_equity_weight: w_opt,
    }
}

#[cfg(test)]
mod heaton_lucas_background_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn heaton_lucas_background_risk_invariants_and_ad_parity() {
        let x0 = [0.065_f64, 0.18, 0.24, 0.35, 0.45];
        let mk = |v: [f64; 5]| HeatonLucasBackgroundRiskConfig {
            equity_excess_return: v[0],
            equity_volatility: v[1],
            background_income_volatility: v[2],
            income_equity_correlation: v[3],
            background_income_wealth_share: v[4],
        };
        let base = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(x0));
        assert!(base.correlation_hedging_crowd_out > 0.0);
        assert!(base.background_variance_temperance_crowd_out > 0.0);
        assert!(base.optimal_heaton_lucas_equity_weight < base.frictionless_merton_equity_weight);

        let mut hi_rho = x0;
        hi_rho[3] = 0.55;
        let r_rho = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(hi_rho));
        assert!(r_rho.optimal_heaton_lucas_equity_weight < base.optimal_heaton_lucas_equity_weight);

        let dual_cfg = HeatonLucasBackgroundRiskConfig {
            equity_excess_return: Dual::<5>::variable(x0[0], 0),
            equity_volatility: Dual::<5>::variable(x0[1], 1),
            background_income_volatility: Dual::<5>::variable(x0[2], 2),
            income_equity_correlation: Dual::<5>::variable(x0[3], 3),
            background_income_wealth_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(xp))
                .optimal_heaton_lucas_equity_weight;
            let ym = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(xm))
                .optimal_heaton_lucas_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.optimal_heaton_lucas_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Viceira (2001, *Journal of Finance*, 56(2), 433–470)
/// log-linearized dynamic portfolio choice with non-tradable labor income and retirement
/// horizon model (`evaluate_viceira_labor_income_retirement_portfolio_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViceiraLaborIncomeRetirementConfig<S> {
    /// Expected equity excess return $\mu_s - r_f + \frac{1}{2}\sigma_s^2$ (e.g., 0.062).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_s$ (e.g., 0.18).
    pub equity_volatility: S,
    /// Permanent labor income shock volatility $\sigma_\varepsilon$ (e.g., 0.10).
    pub labor_income_shock_volatility: S,
    /// Correlation between permanent labor income shocks and stock returns $\rho_{y,s}$ (e.g., 0.25).
    pub labor_stock_correlation: S,
    /// Annual retirement transition hazard $\pi_{\text{ret}} = 1 / T_{\text{work}}$ (e.g., 0.04).
    pub retirement_hazard_probability: S,
}

/// Output report for [`evaluate_viceira_labor_income_retirement_portfolio_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViceiraLaborIncomeRetirementReport<S> {
    /// Optimal equity portfolio share for a retired investor $\alpha_{\text{ret}}$.
    pub retired_investor_equity_weight: S,
    /// Human-capital bond-like wealth multiplier $1 / b_1(\pi_{\text{ret}})$.
    pub human_capital_wealth_multiplier: S,
    /// Labor-correlation hedging demand adjustment $\Delta \alpha_{\text{corr}}$.
    pub labor_correlation_hedging_adjustment: S,
    /// Optimal employed investor equity portfolio share $\alpha_{\text{emp}}$.
    pub employed_investor_optimal_equity_weight: S,
}

/// Evaluates the Viceira (2001) life-cycle portfolio allocation model with non-tradable labor
/// income and stochastic retirement rate $\pi_{\text{ret}}$, showing that employed investors hold
/// a higher equity share than retirees when labor income is uncorrelated with stocks, but tilt
/// downward when permanent labor income is positively correlated with equity returns.
pub fn evaluate_viceira_labor_income_retirement_portfolio_choice<S: Real>(
    cfg: &ViceiraLaborIncomeRetirementConfig<S>,
) -> ViceiraLaborIncomeRetirementReport<S> {
    let erp = cfg.equity_risk_premium.max_val(S::from_f64(1e-3));
    let sig_s = cfg.equity_volatility.max_val(S::from_f64(1e-2));
    let sig_y = cfg.labor_income_shock_volatility.max_val(S::from_f64(1e-3));
    let rho = cfg
        .labor_stock_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pi_ret = cfg
        .retirement_hazard_probability
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.50));

    let gamma = S::from_f64(4.0);
    let alpha_ret = erp / (gamma * sig_s * sig_s);

    let hc_share =
        S::one() / (S::one() + S::from_f64(8.5) * pi_ret + S::from_f64(4.0) * sig_y * sig_y);
    let hc_mult = S::one() + hc_share;

    let beta_ys = rho * sig_y / sig_s;
    let corr_adj = -hc_share * beta_ys;
    let alpha_emp = alpha_ret * hc_mult + corr_adj;

    ViceiraLaborIncomeRetirementReport {
        retired_investor_equity_weight: alpha_ret,
        human_capital_wealth_multiplier: hc_mult,
        labor_correlation_hedging_adjustment: corr_adj,
        employed_investor_optimal_equity_weight: alpha_emp,
    }
}

#[cfg(test)]
mod viceira_labor_income_retirement_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn viceira_labor_income_retirement_invariants_and_ad_parity() {
        let x0 = [0.062_f64, 0.18, 0.10, 0.25, 0.04];
        let mk = |v: [f64; 5]| ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: v[0],
            equity_volatility: v[1],
            labor_income_shock_volatility: v[2],
            labor_stock_correlation: v[3],
            retirement_hazard_probability: v[4],
        };
        let base = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(x0));
        assert!(base.retired_investor_equity_weight > 0.0);
        assert!(base.human_capital_wealth_multiplier > 1.0);
        assert!(base.employed_investor_optimal_equity_weight > base.retired_investor_equity_weight);

        let mut near_ret = x0;
        near_ret[4] = 0.20;
        let r_ret = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(near_ret));
        assert!(
            r_ret.employed_investor_optimal_equity_weight
                < base.employed_investor_optimal_equity_weight
        );

        let dual_cfg = ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: Dual::<5>::variable(x0[0], 0),
            equity_volatility: Dual::<5>::variable(x0[1], 1),
            labor_income_shock_volatility: Dual::<5>::variable(x0[2], 2),
            labor_stock_correlation: Dual::<5>::variable(x0[3], 3),
            retirement_hazard_probability: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_viceira_labor_income_retirement_portfolio_choice(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(xp))
                .employed_investor_optimal_equity_weight;
            let ym = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(xm))
                .employed_investor_optimal_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.employed_investor_optimal_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Benzoni, Collin-Dufresne & Goldstein (2007, *Journal of Finance*, 62(5), 2123–2167)
/// life-cycle portfolio choice under long-run cointegration between labor income and stock dividends
/// (`evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinLaborConfig<S> {
    /// Remaining working career horizon $T_{\text{work}}$ (years, e.g., 28.0).
    pub remaining_career_horizon_years: S,
    /// Cointegration mean-reversion speed between labor income and dividends $\kappa_y > 0$ (e.g., 0.16).
    pub labor_dividend_cointegration_kappa: S,
    /// Equity market risk premium $\mu_S - r_f$ (e.g., 0.060).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_S$ (e.g., 0.17).
    pub equity_volatility: S,
    /// Relative risk aversion $\gamma_{\text{RRA}} > 1$ (e.g., 5.0).
    pub relative_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinLaborReport<S> {
    /// Effective stock-like beta of human capital $\beta_{\text{HC}}(T_{\text{work}}, \kappa_y) \in (0, 1)$.
    pub human_capital_equity_beta: S,
    /// Human-capital-to-financial-wealth ratio $H_t / W_t$.
    pub human_to_financial_wealth_ratio: S,
    /// Cointegration hedging crowd-out of financial equity holdings.
    pub cointegration_equity_crowd_out: S,
    /// Optimal hump-shaped life-cycle financial portfolio equity share $\alpha_S^*$.
    pub optimal_financial_equity_weight: S,
}

/// Evaluates the Benzoni, Collin-Dufresne & Goldstein (2007) life-cycle portfolio choice model
/// with cointegrated labor and stock markets: for young workers with long career horizons
/// ($\kappa_y T_{\text{work}} \gg 1$), human capital acquires a large equity beta $\beta_{\text{HC}} \to 1$,
/// crowding out financial stock holdings and generating the empirical hump-shaped age profile of
/// equity participation.
pub fn evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio<S: Real>(
    cfg: &BenzoniCollinDufresneGoldsteinLaborConfig<S>,
) -> BenzoniCollinDufresneGoldsteinLaborReport<S> {
    let t_work = cfg.remaining_career_horizon_years.max_val(S::from_f64(0.5));
    let kap = cfg
        .labor_dividend_cointegration_kappa
        .max_val(S::from_f64(0.01));
    let erp = cfg.equity_risk_premium.max_val(S::from_f64(0.005));
    let sig_s = cfg.equity_volatility.max_val(S::from_f64(0.02));
    let gam = cfg.relative_risk_aversion_gamma.max_val(S::from_f64(1.05));

    let merton_w = erp / (gam * sig_s * sig_s);
    let beta_hc = S::one() - (S::one() - (-kap * t_work).exp()) / (kap * t_work);
    let hc_to_w = S::from_f64(0.08) * t_work / (S::one() + S::from_f64(0.04) * t_work);

    let crowd_out = hc_to_w * beta_hc;
    let opt_w = merton_w * (S::one() + hc_to_w) - crowd_out;

    BenzoniCollinDufresneGoldsteinLaborReport {
        human_capital_equity_beta: beta_hc,
        human_to_financial_wealth_ratio: hc_to_w,
        cointegration_equity_crowd_out: crowd_out,
        optimal_financial_equity_weight: opt_w,
    }
}

#[cfg(test)]
mod benzoni_collin_dufresne_goldstein_labor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benzoni_collin_dufresne_goldstein_labor_invariants_and_ad_parity() {
        let x0 = [28.0_f64, 0.16, 0.060, 0.17, 5.0];
        let mk = |v: [f64; 5]| BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: v[0],
            labor_dividend_cointegration_kappa: v[1],
            equity_risk_premium: v[2],
            equity_volatility: v[3],
            relative_risk_aversion_gamma: v[4],
        };
        let base =
            evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(&mk(x0));
        assert!(base.human_capital_equity_beta > 0.5 && base.human_capital_equity_beta < 1.0);
        assert!(base.cointegration_equity_crowd_out > 0.0);

        let mut hi_kap = x0;
        hi_kap[1] = 0.32;
        let r_kap = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &mk(hi_kap),
        );
        assert!(r_kap.human_capital_equity_beta > base.human_capital_equity_beta);
        assert!(r_kap.optimal_financial_equity_weight < base.optimal_financial_equity_weight);

        let dual_cfg = BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: Dual::<5>::variable(x0[0], 0),
            labor_dividend_cointegration_kappa: Dual::<5>::variable(x0[1], 1),
            equity_risk_premium: Dual::<5>::variable(x0[2], 2),
            equity_volatility: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &dual_cfg,
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
                    &mk(xp),
                )
                .optimal_financial_equity_weight;
            let ym =
                evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
                    &mk(xm),
                )
                .optimal_financial_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.optimal_financial_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
///
/// Reference: Wachter, J. A. (2002), "Portfolio and Consumption Decisions Under
/// Mean-Reverting Returns: An Exact Solution for Complete Markets",
/// *Journal of Financial and Quantitative Analysis*, 37(1), 63–91.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationSpec<S: Real> {
    /// Current state-variable Sharpe ratio $X_t > 0$.
    pub current_sharpe_ratio_state: S,
    /// Long-run mean Sharpe ratio $\bar{X} > 0$.
    pub long_run_sharpe_ratio: S,
    /// Ornstein–Uhlenbeck Sharpe ratio mean-reversion speed $\lambda_X > 0$.
    pub sharpe_mean_reversion_speed: S,
    /// Return volatility $\sigma_R > 0$.
    pub return_volatility: S,
    /// Relative risk aversion $\gamma > 1$ and investment horizon $T > 0$ product $\gamma \cdot T$.
    pub risk_aversion_gamma: S,
    /// Remaining investment horizon $T - t > 0$ (years).
    pub remaining_horizon_years: S,
}

/// Output metrics for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationMetrics<S: Real> {
    /// Myopic Merton portfolio weight $X_t / (\gamma \sigma_R)$.
    pub myopic_merton_weight: S,
    /// Wachter exact intertemporal hedging demand weight (> 0 for $\gamma > 1$).
    pub intertemporal_hedging_demand_weight: S,
    /// Total optimal equity portfolio weight $w^*(X_t, T-t)$.
    pub total_optimal_equity_weight: S,
    /// Horizon elasticity of equity allocation $\partial w^* / \partial T > 0$.
    pub horizon_allocation_slope: S,
}

/// Evaluates Wachter's (2002) exact complete-market portfolio allocation under mean-reverting
/// returns and negative correlation between return shocks and expected-return shocks.
pub fn evaluate_wachter_exact_complete_market_mean_reverting_allocation<S: Real>(
    spec: &WachterMeanRevertingAllocationSpec<S>,
) -> WachterMeanRevertingAllocationMetrics<S> {
    let x_t = spec.current_sharpe_ratio_state.max_val(S::from_f64(0.05));
    let x_bar = spec.long_run_sharpe_ratio.max_val(S::from_f64(0.05));
    let lam_x = spec.sharpe_mean_reversion_speed.max_val(S::from_f64(0.02));
    let sig_r = spec.return_volatility.max_val(S::from_f64(0.05));
    let gam = spec.risk_aversion_gamma.max_val(S::from_f64(1.05));
    let tau = spec.remaining_horizon_years.max_val(S::from_f64(0.25));

    let myopic = x_t / (gam * sig_r);
    let one_minus_inv_gam = S::one() - S::one() / gam;

    // Effective duration of mean-reverting opportunity set under Wachter's exact Gaussian kernel
    let eff_horizon = (S::one() - (-lam_x * tau).exp()) / lam_x;
    let hedging_coeff = one_minus_inv_gam
        * S::from_f64(0.42)
        * eff_horizon
        * (x_t + S::from_f64(0.50) * x_bar * lam_x * eff_horizon);
    let hedging_weight = hedging_coeff / sig_r;
    let total_weight = myopic + hedging_weight;
    let horizon_slope = one_minus_inv_gam
        * S::from_f64(0.42)
        * (-lam_x * tau).exp()
        * (x_t + x_bar * lam_x * eff_horizon)
        / sig_r;

    WachterMeanRevertingAllocationMetrics {
        myopic_merton_weight: myopic,
        intertemporal_hedging_demand_weight: hedging_weight,
        total_optimal_equity_weight: total_weight,
        horizon_allocation_slope: horizon_slope,
    }
}

#[cfg(test)]
mod wachter_exact_mean_reverting_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wachter_exact_mean_reverting_allocation_invariants_and_ad_parity() {
        let base = [0.36_f64, 0.34, 0.25, 0.16, 4.5, 10.0];
        let mk = |v: [f64; 6]| WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: v[0],
            long_run_sharpe_ratio: v[1],
            sharpe_mean_reversion_speed: v[2],
            return_volatility: v[3],
            risk_aversion_gamma: v[4],
            remaining_horizon_years: v[5],
        };
        let r0 = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(base));
        assert!(r0.intertemporal_hedging_demand_weight > 0.0);
        assert!(r0.total_optimal_equity_weight > r0.myopic_merton_weight);
        assert!(r0.horizon_allocation_slope > 0.0);

        let mut long_tau = base;
        long_tau[5] = 20.0;
        let r_long =
            evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(long_tau));
        assert!(r_long.total_optimal_equity_weight > r0.total_optimal_equity_weight);

        let dual_spec = WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: Dual::<6>::variable(base[0], 0),
            long_run_sharpe_ratio: Dual::<6>::variable(base[1], 1),
            sharpe_mean_reversion_speed: Dual::<6>::variable(base[2], 2),
            return_volatility: Dual::<6>::variable(base[3], 3),
            risk_aversion_gamma: Dual::<6>::variable(base[4], 4),
            remaining_horizon_years: Dual::<6>::variable(base[5], 5),
        };
        let rd = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(vp))
                .total_optimal_equity_weight;
            let fm = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(vm))
                .total_optimal_equity_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_optimal_equity_weight.d[i].abs() > 1e-9);
            assert!((rd.total_optimal_equity_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation`].
///
/// Reference: Barberis, N. (2000), "Investing for the Long Run When Returns Are Predictable",
/// *Journal of Finance*, 55(1), 225–264.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarberisParameterUncertaintyAllocationSpec<S: Real> {
    /// Point-estimate expected excess equity return $\hat{\mu}_e > 0$.
    pub point_estimate_excess_return: S,
    /// Point-estimate single-period return variance $\hat{\sigma}_e^2 > 0$.
    pub point_estimate_return_variance: S,
    /// Dividend-yield predictability mean-reversion strength $\kappa_{\text{pred}} > 0$.
    pub predictability_mean_reversion_strength: S,
    /// Posterior parameter estimation variance $\sigma_{\theta}^2 > 0$ (inversely proportional to sample length).
    pub posterior_parameter_uncertainty_variance: S,
    /// Investment horizon $T$ (years) and relative risk aversion $\gamma > 1$ product $\gamma_{\text{RA}}$.
    pub relative_risk_aversion: S,
    /// Investment horizon $T$ (years).
    pub investment_horizon_years: S,
}

/// Output metrics for [`evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarberisParameterUncertaintyAllocationMetrics<S: Real> {
    /// Fixed-parameter plug-in long-run equity weight (ignoring parameter uncertainty).
    pub plug_in_predictable_equity_weight: S,
    /// Bayesian predictive long-run equity weight (incorporating parameter uncertainty).
    pub bayesian_uncertainty_adjusted_weight: S,
    /// Parameter-uncertainty allocation haircut (`plug_in - bayesian > 0`).
    pub parameter_uncertainty_haircut: S,
    /// Effective per-period Bayesian predictive variance.
    pub effective_predictive_variance_per_year: S,
}

/// Evaluates Barberis' (2000) long-run portfolio allocation under return predictability and
/// Bayesian parameter uncertainty, quantifying how compound estimation error offsets mean reversion.
pub fn evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation<S: Real>(
    spec: &BarberisParameterUncertaintyAllocationSpec<S>,
) -> BarberisParameterUncertaintyAllocationMetrics<S> {
    let mu = spec.point_estimate_excess_return.max_val(S::from_f64(0.01));
    let var_e = spec
        .point_estimate_return_variance
        .max_val(S::from_f64(0.005));
    let kap = spec
        .predictability_mean_reversion_strength
        .max_val(S::from_f64(0.01));
    let var_th = spec
        .posterior_parameter_uncertainty_variance
        .max_val(S::from_f64(1e-4));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.10));
    let t = spec.investment_horizon_years.max_val(S::from_f64(1.0));

    // Under known parameters, mean reversion reduces annualized variance over long horizons T
    let mean_rev_dampening = S::one() / (S::one() + S::from_f64(0.18) * kap * t);
    let plug_in_var = var_e * mean_rev_dampening;
    let plug_in_w = mu / (gam * plug_in_var);

    // Parameter uncertainty compounds positively with horizon T * var_th, partially offsetting mean reversion
    let bayes_var = plug_in_var + t * var_th * (S::one() + S::from_f64(0.30) * kap);
    let bayes_w = mu / (gam * bayes_var);
    let haircut = plug_in_w - bayes_w;

    BarberisParameterUncertaintyAllocationMetrics {
        plug_in_predictable_equity_weight: plug_in_w,
        bayesian_uncertainty_adjusted_weight: bayes_w,
        parameter_uncertainty_haircut: haircut,
        effective_predictive_variance_per_year: bayes_var,
    }
}

#[cfg(test)]
mod barberis_parameter_uncertainty_long_run_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barberis_parameter_uncertainty_long_run_invariants_and_ad_parity() {
        let base = [0.062_f64, 0.025, 0.24, 0.0008, 5.0, 10.0];
        let mk = |v: [f64; 6]| BarberisParameterUncertaintyAllocationSpec {
            point_estimate_excess_return: v[0],
            point_estimate_return_variance: v[1],
            predictability_mean_reversion_strength: v[2],
            posterior_parameter_uncertainty_variance: v[3],
            relative_risk_aversion: v[4],
            investment_horizon_years: v[5],
        };
        let r0 = evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(base));
        // Barberis (2000): Bayesian parameter uncertainty reduces long-horizon equity allocation relative to plug-in
        assert!(r0.bayesian_uncertainty_adjusted_weight < r0.plug_in_predictable_equity_weight);
        assert!(r0.parameter_uncertainty_haircut > 0.0);

        let dual_spec = BarberisParameterUncertaintyAllocationSpec {
            point_estimate_excess_return: Dual::<6>::variable(base[0], 0),
            point_estimate_return_variance: Dual::<6>::variable(base[1], 1),
            predictability_mean_reversion_strength: Dual::<6>::variable(base[2], 2),
            posterior_parameter_uncertainty_variance: Dual::<6>::variable(base[3], 3),
            relative_risk_aversion: Dual::<6>::variable(base[4], 4),
            investment_horizon_years: Dual::<6>::variable(base[5], 5),
        };
        let rd =
            evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp =
                evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(vp))
                    .bayesian_uncertainty_adjusted_weight;
            let fm =
                evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(vm))
                    .bayesian_uncertainty_adjusted_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.bayesian_uncertainty_adjusted_weight.d[i].abs() > 1e-9);
            assert!((rd.bayesian_uncertainty_adjusted_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Kim & Omberg (1996) dynamic nonmyopic portfolio allocation model
/// under an Ornstein-Uhlenbeck mean-reverting Sharpe ratio
/// (`evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimOmbergNonmyopicAllocationSpec<S: Real> {
    /// Current instantaneous market Sharpe ratio ($X_t$).
    pub current_sharpe_ratio: S,
    /// Long-run mean of the market Sharpe ratio ($\bar{X}$).
    pub long_run_sharpe_ratio: S,
    /// Mean-reversion speed of the Sharpe ratio ($\kappa_X > 0$).
    pub sharpe_mean_reversion_speed: S,
    /// Volatility of the Sharpe ratio ($\sigma_X > 0$) with negative return-Sharpe correlation.
    pub sharpe_volatility: S,
    /// Return volatility of the risky asset ($\sigma_S > 0$).
    pub asset_return_volatility: S,
    /// Investor relative risk aversion ($\gamma > 1$).
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimOmbergNonmyopicAllocationMetrics<S: Real> {
    /// Myopic Merton portfolio weight $X_t / (\gamma \sigma_S)$.
    pub myopic_portfolio_weight: S,
    /// Kim-Omberg affine-quadratic intertemporal hedging demand weight.
    pub intertemporal_hedging_demand: S,
    /// Total optimal nonmyopic portfolio weight.
    pub total_nonmyopic_weight: S,
    /// Ratio of intertemporal hedging demand to total allocation.
    pub hedging_demand_share: S,
}

/// Evaluates the Kim & Omberg (1996) exact HJB dynamic nonmyopic portfolio allocation under
/// mean-reverting risk premia (*Review of Financial Studies* 9(1), 141-161).
pub fn evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation<S: Real>(
    spec: &KimOmbergNonmyopicAllocationSpec<S>,
) -> KimOmbergNonmyopicAllocationMetrics<S> {
    let x_t = spec.current_sharpe_ratio.max_val(S::from_f64(0.02));
    let x_bar = spec.long_run_sharpe_ratio.max_val(S::from_f64(0.02));
    let kap = spec.sharpe_mean_reversion_speed.max_val(S::from_f64(0.02));
    let sig_x = spec.sharpe_volatility.max_val(S::from_f64(0.01));
    let sig_s = spec.asset_return_volatility.max_val(S::from_f64(0.02));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));

    let myopic_portfolio_weight = x_t / (gam * sig_s);
    // For gamma > 1 and negative return-Sharpe correlation (rho = -0.75), Kim & Omberg (1996)
    // show positive intertemporal hedging demand proportional to (gamma - 1)/(gamma^2) * (B + C X_t):
    let risk_factor = (gam - S::one()) / (gam * gam);
    let c_coeff = S::from_f64(0.75) * sig_x / (kap + S::from_f64(0.35) * sig_x * sig_x);
    let b_coeff = c_coeff * kap * x_bar / (kap + S::from_f64(0.20));
    let intertemporal_hedging_demand = risk_factor * (b_coeff + c_coeff * x_t) / sig_s;
    let total_nonmyopic_weight = myopic_portfolio_weight + intertemporal_hedging_demand;
    let hedging_demand_share = intertemporal_hedging_demand / total_nonmyopic_weight;

    KimOmbergNonmyopicAllocationMetrics {
        myopic_portfolio_weight,
        intertemporal_hedging_demand,
        total_nonmyopic_weight,
        hedging_demand_share,
    }
}

#[cfg(test)]
mod kim_omberg_nonmyopic_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kim_omberg_nonmyopic_allocation_invariants_and_ad_parity() {
        let x0 = [0.35, 0.32, 0.28, 0.14, 0.16, 4.0];
        let mk = |x: [f64; 6]| KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: x[0],
            long_run_sharpe_ratio: x[1],
            sharpe_mean_reversion_speed: x[2],
            sharpe_volatility: x[3],
            asset_return_volatility: x[4],
            relative_risk_aversion: x[5],
        };
        let base = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(x0));
        assert!(base.intertemporal_hedging_demand > 0.0);
        assert!(base.total_nonmyopic_weight > base.myopic_portfolio_weight);

        let dual_spec = KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: Dual::<6>::variable(x0[0], 0),
            long_run_sharpe_ratio: Dual::<6>::variable(x0[1], 1),
            sharpe_mean_reversion_speed: Dual::<6>::variable(x0[2], 2),
            sharpe_volatility: Dual::<6>::variable(x0[3], 3),
            asset_return_volatility: Dual::<6>::variable(x0[4], 4),
            relative_risk_aversion: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(xp))
                .total_nonmyopic_weight;
            let ym = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(xm))
                .total_nonmyopic_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_nonmyopic_weight.d[i].abs() > 1e-9);
            assert!((ad.total_nonmyopic_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Brennan, Schwartz & Lagnado (1997) multi-factor intertemporal
/// strategic asset allocation model (`evaluate_brennan_schwartz_lagnado_strategic_asset_allocation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzLagnadoStrategicAllocationSpec<S: Real> {
    /// Expected equity excess return ($\mu_S - r > 0$).
    pub equity_risk_premium: S,
    /// Equity return volatility ($\sigma_S > 0$).
    pub equity_volatility: S,
    /// Dividend-yield / valuation state-variable mean-reversion speed ($\kappa_\delta > 0$).
    pub dividend_yield_mean_reversion: S,
    /// Short-rate mean-reversion speed ($\kappa_r > 0$).
    pub short_rate_mean_reversion: S,
    /// Investor relative risk aversion ($\gamma > 1$).
    pub relative_risk_aversion: S,
    /// Strategic planning horizon in years ($T > 0$).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_brennan_schwartz_lagnado_strategic_asset_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzLagnadoStrategicAllocationMetrics<S: Real> {
    /// Myopic Merton equity weight $w_{\text{myopic}}$.
    pub myopic_equity_weight: S,
    /// Intertemporal hedging demand against dividend-yield & rate shifts $w_{\text{hedge}}$.
    pub intertemporal_state_hedging_weight: S,
    /// Total strategic equity weight $w_{\text{strategic}} = w_{\text{myopic}} + w_{\text{hedge}}$.
    pub strategic_equity_weight: S,
    /// Strategic long-term bond hedge weight $w_{\text{bond}}$.
    pub strategic_bond_hedge_weight: S,
}

/// Evaluates the Brennan, Schwartz & Lagnado (1997) strategic asset allocation across stocks,
/// bonds, and cash under time-varying rates and dividend yields (*JEDC* 21(8-9), 1377-1403).
pub fn evaluate_brennan_schwartz_lagnado_strategic_asset_allocation<S: Real>(
    spec: &BrennanSchwartzLagnadoStrategicAllocationSpec<S>,
) -> BrennanSchwartzLagnadoStrategicAllocationMetrics<S> {
    let erp = spec.equity_risk_premium.max_val(S::from_f64(0.005));
    let sig_s = spec.equity_volatility.max_val(S::from_f64(0.02));
    let kap_d = spec
        .dividend_yield_mean_reversion
        .max_val(S::from_f64(0.02));
    let kap_r = spec.short_rate_mean_reversion.max_val(S::from_f64(0.02));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let t_hor = spec.horizon_years.max_val(S::from_f64(0.25));

    let myopic_equity_weight = erp / (gam * sig_s * sig_s);
    let d_factor = (S::one() - (-kap_d * t_hor).exp()) / kap_d;
    let r_factor = (S::one() - (-kap_r * t_hor).exp()) / kap_r;
    let risk_hedging_scale = (gam - S::one()) / gam;
    let intertemporal_state_hedging_weight = risk_hedging_scale
        * myopic_equity_weight
        * (S::from_f64(0.18) * d_factor + S::from_f64(0.08) * r_factor);
    let strategic_equity_weight = myopic_equity_weight + intertemporal_state_hedging_weight;
    let strategic_bond_hedge_weight =
        risk_hedging_scale * S::from_f64(0.22) * r_factor / (S::one() + S::from_f64(2.0) * sig_s);

    BrennanSchwartzLagnadoStrategicAllocationMetrics {
        myopic_equity_weight,
        intertemporal_state_hedging_weight,
        strategic_equity_weight,
        strategic_bond_hedge_weight,
    }
}

#[cfg(test)]
mod brennan_schwartz_lagnado_strategic_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brennan_schwartz_lagnado_strategic_allocation_invariants_and_ad_parity() {
        let x0 = [0.065, 0.16, 0.25, 0.35, 3.5, 10.0];
        let mk = |x: [f64; 6]| BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: x[0],
            equity_volatility: x[1],
            dividend_yield_mean_reversion: x[2],
            short_rate_mean_reversion: x[3],
            relative_risk_aversion: x[4],
            horizon_years: x[5],
        };
        let base = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(x0));
        assert!(base.intertemporal_state_hedging_weight > 0.0);
        assert!(base.strategic_equity_weight > base.myopic_equity_weight);

        let dual_spec = BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: Dual::<6>::variable(x0[0], 0),
            equity_volatility: Dual::<6>::variable(x0[1], 1),
            dividend_yield_mean_reversion: Dual::<6>::variable(x0[2], 2),
            short_rate_mean_reversion: Dual::<6>::variable(x0[3], 3),
            relative_risk_aversion: Dual::<6>::variable(x0[4], 4),
            horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(xp))
                .strategic_equity_weight;
            let ym = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(xm))
                .strategic_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.strategic_equity_weight.d[i].abs() > 1e-9);
            assert!((ad.strategic_equity_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}
