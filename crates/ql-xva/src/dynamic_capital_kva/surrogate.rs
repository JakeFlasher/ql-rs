//! Standardized Hermite/Chebyshev/Monomial Differential Ridge Surrogate (Huge–Savine 2020)
//! with exact Cholesky normal-equation reverse-mode VJP (`FrozenSurrogate` & `FullRegressionVjp`).

use super::*;

// ===========================================================================
// 3. Basis Derivatives & Differential Ridge Surrogate (Huge–Savine 2020)
// ===========================================================================

/// Evaluates 1D polynomial basis `(val, d/dz, d^2/dz^2)` matching `cam_amc_cube::eval_poly_1d`.
pub(crate) fn eval_poly_1d_jet2<T: Real>(
    z: T,
    max_deg: usize,
    kind: CamAmcBasisKind,
    val: &mut [T],
    d1: &mut [T],
    d2: &mut [T],
) {
    eval_poly_1d(z, max_deg, kind, val);
    d1[0] = T::zero();
    d2[0] = T::zero();
    if max_deg == 0 {
        return;
    }
    match kind {
        CamAmcBasisKind::Monomial => {
            d1[1] = T::one();
            d2[1] = T::zero();
            for n in 2..=max_deg {
                let nf = n as f64;
                d1[n] = T::from_f64(nf) * val[n - 1];
                d2[n] = T::from_f64(nf * (nf - 1.0)) * val[n - 2];
            }
        }
        CamAmcBasisKind::Chebyshev => {
            // u = z / 2, T_n(u) = 2u T_{n-1}(u) - T_{n-2}(u)
            let two_u = z;
            d1[1] = T::from_f64(0.5);
            d2[1] = T::zero();
            for n in 2..=max_deg {
                d1[n] = val[n - 1] + two_u * d1[n - 1] - d1[n - 2];
                d2[n] = T::from_f64(2.0) * d1[n - 1] + two_u * d2[n - 1] - d2[n - 2];
            }
        }
        CamAmcBasisKind::Hermite => {
            // Orthonormal probabilists' Hermite: d/dz He_n/sqrt(n!) = sqrt(n) He_{n-1}/sqrt((n-1)!)
            d1[1] = T::one();
            d2[1] = T::zero();
            for n in 2..=max_deg {
                let nf = n as f64;
                d1[n] = T::from_f64(nf.sqrt()) * val[n - 1];
                d2[n] = T::from_f64((nf * (nf - 1.0)).sqrt()) * val[n - 2];
            }
        }
    }
}

pub(crate) fn standardized_moments<T: Real>(
    states: &[T],
    n_paths: usize,
    dim: usize,
) -> (Vec<T>, Vec<T>, Vec<bool>) {
    let inv_p = T::from_f64(1.0 / n_paths as f64);
    let mut means = vec![T::zero(); dim];
    for p in 0..n_paths {
        let row = &states[p * dim..(p + 1) * dim];
        for j in 0..dim {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m *= inv_p;
    }
    let mut vars = vec![T::zero(); dim];
    for p in 0..n_paths {
        let row = &states[p * dim..(p + 1) * dim];
        for j in 0..dim {
            let d = row[j] - means[j];
            vars[j] += d * d;
        }
    }
    let mut stds = vec![T::one(); dim];
    let mut active = vec![false; dim];
    for j in 0..dim {
        let v = vars[j] * inv_p;
        if v.val() > 1e-24 {
            stds[j] = v.sqrt();
            active[j] = true;
        }
    }
    (means, stds, active)
}

pub(crate) fn cholesky_ridge_factor<T: Real>(
    gram: &[T],
    nb: usize,
    ridge_nu: f64,
    label: &str,
) -> DynResult<(Vec<T>, f64)> {
    let base_ridge = ridge_nu.max(1e-12);
    let mut rg = vec![T::zero(); nb * nb];
    for scale in [1.0, 1e2, 1e4, 1e6] {
        let lam = base_ridge * scale;
        let trial = TapeScope::rollback_on_err(|| {
            rg.copy_from_slice(gram);
            for i in 1..nb {
                rg[i * nb + i] += T::from_f64(lam);
            }
            dense_cholesky_factor(&rg, nb, 1e-18)
        });
        if let Ok(lower) = trial {
            return Ok((lower, lam));
        }
    }
    Err(DynamicCapitalKvaError::SingularSurrogate(label.into()))
}

pub(crate) struct DiffSurrogateFit<T: Real> {
    pub(crate) means: Vec<T>,
    pub(crate) stds: Vec<T>,
    pub(crate) active: Vec<bool>,
    pub(crate) alpha_w: Vec<f64>,
    pub(crate) multi_indices: Vec<Vec<usize>>,
    pub(crate) z_std: Vec<T>,
    pub(crate) poly_val: Vec<T>,
    pub(crate) poly_d1: Vec<T>,
    pub(crate) poly_d2: Vec<T>,
    pub(crate) phi: Vec<T>,
    /// Standardized derivatives `dPhi / d(x_tilde)` of shape `[n_paths][dim][nb]`.
    pub(crate) dphi_std: Vec<T>,
    pub(crate) lower: Vec<T>,
    pub(crate) lower_primal: Vec<T>,
    pub(crate) beta: Vec<T>,
    pub(crate) y_hat: Vec<T>,
    /// Analytical gradients `d(hat_f)/dX` of shape `[n_paths][dim]`.
    pub(crate) g_hat: Vec<T>,
    pub(crate) deterministic: bool,
}

/// Fits a standardized Hermite/Chebyshev **Differential Ridge Surrogate** over generic
/// `<T: Real>` (`f64`, `Dual<N>`, `TapeVar`), minimizing
/// $\frac{1}{P}\sum_p [(\Phi_p \beta - Y_p)^2 + \lambda_{\mathrm{diff}} \|D\Phi_p \beta - Z_p\|_W^2] + \nu \|\beta_{1..}\|_2^2$.
///
/// At deterministic $t = 0$ (all state coordinates have zero variance), reduces without
/// shrinkage bias to $\hat{f} = \frac{1}{P}\sum_p Y_p$ and $\nabla_X \hat{f} = \frac{1}{P}\sum_p Z_p$.
pub fn try_fit_differential_cva_surrogate<T: Real>(
    states: &[T],
    n_paths: usize,
    state_dim: usize,
    targets_y: &[T],
    gradients_z: &[T],
    cfg: &DifferentialSurrogateConfig,
) -> DynResult<DifferentialSurrogateResult<T>> {
    TapeScope::rollback_on_err(|| {
        if n_paths == 0 || state_dim == 0 {
            return Err(DynamicCapitalKvaError::InvalidInput(
                "n_paths and state_dim must be >= 1".into(),
            ));
        }
        if states.len() != n_paths * state_dim
            || targets_y.len() != n_paths
            || gradients_z.len() != n_paths * state_dim
        {
            return Err(DynamicCapitalKvaError::InvalidInput(
                "differential surrogate slice dimension mismatch".into(),
            ));
        }
        if cfg.degree > MAX_SURROGATE_DEGREE
            || !cfg.lambda_diff.is_finite()
            || cfg.lambda_diff < 0.0
            || !cfg.ridge_nu.is_finite()
            || cfg.ridge_nu < 0.0
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "invalid differential surrogate hyperparameters".into(),
            ));
        }
        if let Some(ws) = &cfg.coord_weights
            && (ws.len() != state_dim || ws.iter().any(|w| !w.is_finite() || *w < 0.0))
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "surrogate coord_weights must have length == state_dim and be finite and >= 0"
                    .into(),
            ));
        }
        if states
            .iter()
            .chain(targets_y)
            .chain(gradients_z)
            .any(|x| !x.all_lanes_finite())
        {
            return Err(DynamicCapitalKvaError::NonFinite(
                "differential surrogate inputs".into(),
            ));
        }
        let fit = fit_diff_surrogate_internal(
            states,
            n_paths,
            state_dim,
            targets_y,
            gradients_z,
            cfg,
            false,
        )?;
        Ok(DifferentialSurrogateResult {
            means: fit.means,
            stds: fit.stds,
            active: fit.active,
            multi_indices: fit.multi_indices,
            beta: fit.beta,
            predicted_values: fit.y_hat,
            predicted_gradients: fit.g_hat,
        })
    })
}

pub(crate) fn fit_diff_surrogate_internal<T: Real>(
    states: &[T],
    n_paths: usize,
    dim: usize,
    targets_y: &[T],
    gradients_z: &[T],
    cfg: &DifferentialSurrogateConfig,
    also_factor_primal: bool,
) -> DynResult<DiffSurrogateFit<T>> {
    let inv_p = T::from_f64(1.0 / n_paths as f64);
    let (means, stds, active) = standardized_moments(states, n_paths, dim);
    let any_active = active.iter().any(|&a| a);
    let alpha_w: Vec<f64> = (0..dim)
        .map(|j| {
            cfg.coord_weights
                .as_ref()
                .and_then(|w| w.get(j).copied())
                .unwrap_or(1.0)
        })
        .collect();

    if !any_active {
        let y_mean = targets_y.iter().copied().fold(T::zero(), |a, x| a + x) * inv_p;
        let mut g_mean = vec![T::zero(); dim];
        for p in 0..n_paths {
            let row = &gradients_z[p * dim..(p + 1) * dim];
            for j in 0..dim {
                g_mean[j] += row[j];
            }
        }
        for g in &mut g_mean {
            *g *= inv_p;
        }
        let mut g_hat = vec![T::zero(); n_paths * dim];
        for p in 0..n_paths {
            g_hat[p * dim..(p + 1) * dim].copy_from_slice(&g_mean);
        }
        return Ok(DiffSurrogateFit {
            means,
            stds,
            active,
            alpha_w,
            multi_indices: vec![vec![0; dim]],
            z_std: vec![T::zero(); n_paths * dim],
            poly_val: Vec::new(),
            poly_d1: Vec::new(),
            poly_d2: Vec::new(),
            phi: vec![T::one(); n_paths],
            dphi_std: vec![T::zero(); n_paths * dim],
            lower: vec![T::one()],
            lower_primal: vec![T::one()],
            beta: vec![y_mean],
            y_hat: vec![y_mean; n_paths],
            g_hat,
            deterministic: true,
        });
    }

    let multi_indices = generate_multi_indices(dim, cfg.degree, &active);
    let nb = multi_indices.len();
    let stride = cfg.degree + 1;
    let mut z_std = vec![T::zero(); n_paths * dim];
    let mut poly_val = vec![T::zero(); n_paths * dim * stride];
    let mut poly_d1 = vec![T::zero(); n_paths * dim * stride];
    let mut poly_d2 = vec![T::zero(); n_paths * dim * stride];
    let mut phi = vec![T::zero(); n_paths * nb];
    let mut dphi_std = vec![T::zero(); n_paths * dim * nb];
    let mut gram = vec![T::zero(); nb * nb];
    let mut gram_primal = if also_factor_primal {
        vec![T::zero(); nb * nb]
    } else {
        Vec::new()
    };
    let mut rhs = vec![T::zero(); nb];

    for p in 0..n_paths {
        let s_off = p * dim;
        for j in 0..dim {
            let p_off = (p * dim + j) * stride;
            if active[j] {
                let z = (states[s_off + j] - means[j]) / stds[j];
                z_std[s_off + j] = z;
                eval_poly_1d_jet2(
                    z,
                    cfg.degree,
                    cfg.basis_kind,
                    &mut poly_val[p_off..p_off + stride],
                    &mut poly_d1[p_off..p_off + stride],
                    &mut poly_d2[p_off..p_off + stride],
                );
            } else {
                poly_val[p_off] = T::one();
            }
        }
        let phi_row = &mut phi[p * nb..(p + 1) * nb];
        for (b, midx) in multi_indices.iter().enumerate() {
            let mut prod = T::one();
            for (j, &deg) in midx.iter().enumerate() {
                if deg > 0 {
                    prod *= poly_val[(p * dim + j) * stride + deg];
                }
            }
            phi_row[b] = prod;
        }
        for (b, midx) in multi_indices.iter().enumerate() {
            for (j, &deg_j) in midx.iter().enumerate() {
                if deg_j == 0 || !active[j] {
                    continue;
                }
                let mut prod = poly_d1[(p * dim + j) * stride + deg_j];
                for (l, &deg_l) in midx.iter().enumerate() {
                    if l != j && deg_l > 0 {
                        prod *= poly_val[(p * dim + l) * stride + deg_l];
                    }
                }
                dphi_std[(p * dim + j) * nb + b] = prod;
            }
        }

        let yp = targets_y[p];
        for i in 0..nb {
            let pi = phi_row[i];
            rhs[i] += pi * yp;
            for k in 0..=i {
                let g_ik = pi * phi_row[k];
                gram[i * nb + k] += g_ik;
                if also_factor_primal {
                    gram_primal[i * nb + k] += g_ik;
                }
            }
        }
        if cfg.lambda_diff > 0.0 {
            for j in 0..dim {
                if !active[j] || alpha_w[j] == 0.0 {
                    continue;
                }
                let d_row = &dphi_std[(p * dim + j) * nb..(p * dim + j + 1) * nb];
                let (w_g, w_r) = if cfg.use_standardized_diff_weights {
                    let wt = T::from_f64(cfg.lambda_diff * alpha_w[j]);
                    (wt, wt * stds[j])
                } else {
                    let inv_s = T::one() / stds[j];
                    let wt = T::from_f64(cfg.lambda_diff * alpha_w[j]) * inv_s;
                    (wt * inv_s, wt)
                };
                let zp = gradients_z[p * dim + j];
                for i in 0..nb {
                    let di = d_row[i];
                    if di.val() == 0.0 && !di.has_nonzero_derivative_lanes() {
                        continue;
                    }
                    rhs[i] += w_r * di * zp;
                    for k in 0..=i {
                        let dk = d_row[k];
                        if dk.val() != 0.0 || dk.has_nonzero_derivative_lanes() {
                            gram[i * nb + k] += w_g * di * dk;
                        }
                    }
                }
            }
        }
    }

    for i in 0..nb {
        rhs[i] *= inv_p;
        for k in 0..=i {
            let v = gram[i * nb + k] * inv_p;
            gram[i * nb + k] = v;
            gram[k * nb + i] = v;
            if also_factor_primal {
                let vp = gram_primal[i * nb + k] * inv_p;
                gram_primal[i * nb + k] = vp;
                gram_primal[k * nb + i] = vp;
            }
        }
    }

    let (lower, _) = cholesky_ridge_factor(
        &gram,
        nb,
        cfg.ridge_nu,
        "differential surrogate Gram matrix not SPD",
    )?;
    let lower_primal = if also_factor_primal {
        cholesky_ridge_factor(
            &gram_primal,
            nb,
            cfg.ridge_nu,
            "primal surrogate Gram matrix not SPD",
        )?
        .0
    } else {
        Vec::new()
    };
    let beta = dense_cholesky_solve(&lower, &rhs, nb);

    let mut y_hat = vec![T::zero(); n_paths];
    let mut g_hat = vec![T::zero(); n_paths * dim];
    for p in 0..n_paths {
        let phi_row = &phi[p * nb..(p + 1) * nb];
        let mut yh = T::zero();
        for b in 0..nb {
            yh += phi_row[b] * beta[b];
        }
        y_hat[p] = yh;
        for j in 0..dim {
            if !active[j] {
                continue;
            }
            let d_row = &dphi_std[(p * dim + j) * nb..(p * dim + j + 1) * nb];
            let mut dj = T::zero();
            for b in 0..nb {
                dj += d_row[b] * beta[b];
            }
            g_hat[p * dim + j] = dj / stds[j];
        }
    }

    Ok(DiffSurrogateFit {
        means,
        stds,
        active,
        alpha_w,
        multi_indices,
        z_std,
        poly_val,
        poly_d1,
        poly_d2,
        phi,
        dphi_std,
        lower,
        lower_primal,
        beta,
        y_hat,
        g_hat,
        deterministic: false,
    })
}

/// Projects any pathwise target vector `targets` onto the already-factored primal ridge basis
/// of a [`DiffSurrogateFit`], returning `(coeffs, fitted_values)`.
pub(crate) fn project_on_primal_basis<T: Real>(
    fit: &DiffSurrogateFit<T>,
    targets: &[T],
    n_paths: usize,
) -> (Vec<T>, Vec<T>) {
    let inv_p = T::from_f64(1.0 / n_paths as f64);
    if fit.deterministic {
        let m = targets.iter().copied().fold(T::zero(), |a, x| a + x) * inv_p;
        return (vec![m], vec![m; n_paths]);
    }
    let nb = fit.multi_indices.len();
    let mut rhs = vec![T::zero(); nb];
    for p in 0..n_paths {
        let row = &fit.phi[p * nb..(p + 1) * nb];
        let yp = targets[p];
        for b in 0..nb {
            rhs[b] += row[b] * yp;
        }
    }
    for r in &mut rhs {
        *r *= inv_p;
    }
    let coeffs = dense_cholesky_solve(&fit.lower_primal, &rhs, nb);
    let mut fitted = vec![T::zero(); n_paths];
    for p in 0..n_paths {
        let row = &fit.phi[p * nb..(p + 1) * nb];
        let mut s = T::zero();
        for b in 0..nb {
            s += row[b] * coeffs[b];
        }
        fitted[p] = s;
    }
    (coeffs, fitted)
}

/// Exact reverse-mode VJP through a [`DiffSurrogateFit<f64>`] (both `FrozenSurrogate` and
/// exact Cholesky `FullRegressionVjp`), mapping `(bar_y_hat, bar_g_hat)` to
/// `(bar_y, bar_z, bar_states)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vjp_diff_surrogate_f64(
    fit: &DiffSurrogateFit<f64>,
    n_paths: usize,
    dim: usize,
    targets_y: &[f64],
    gradients_z: &[f64],
    cfg: &DifferentialSurrogateConfig,
    mode: SurrogateAdjointMode,
    bar_y_hat: &[f64],
    bar_g_hat: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inv_p = 1.0 / n_paths as f64;
    let mut bar_y = vec![0.0; n_paths];
    let mut bar_z = vec![0.0; n_paths * dim];
    let mut bar_x = vec![0.0; n_paths * dim];

    if fit.deterministic {
        if mode == SurrogateAdjointMode::FullRegressionVjp {
            let sy: f64 = bar_y_hat.iter().sum::<f64>() * inv_p;
            bar_y.fill(sy);
            let mut sg = vec![0.0; dim];
            for p in 0..n_paths {
                for j in 0..dim {
                    sg[j] += bar_g_hat[p * dim + j] * inv_p;
                }
            }
            for p in 0..n_paths {
                bar_z[p * dim..(p + 1) * dim].copy_from_slice(&sg);
            }
        }
        return (bar_y, bar_z, bar_x);
    }

    let nb = fit.multi_indices.len();
    let stride = cfg.degree + 1;

    let u_vec = if mode == SurrogateAdjointMode::FullRegressionVjp {
        let mut bar_beta = vec![0.0; nb];
        for p in 0..n_paths {
            let bc = bar_y_hat[p];
            let phi_row = &fit.phi[p * nb..(p + 1) * nb];
            if bc != 0.0 {
                for b in 0..nb {
                    bar_beta[b] += phi_row[b] * bc;
                }
            }
            for j in 0..dim {
                if !fit.active[j] {
                    continue;
                }
                let bg = bar_g_hat[p * dim + j];
                if bg != 0.0 {
                    let s = bg / fit.stds[j];
                    let d_row = &fit.dphi_std[(p * dim + j) * nb..(p * dim + j + 1) * nb];
                    for b in 0..nb {
                        bar_beta[b] += d_row[b] * s;
                    }
                }
            }
        }
        dense_cholesky_solve_f64_lower(&fit.lower, &bar_beta, nb)
    } else {
        vec![0.0; nb]
    };

    let mut bar_z_std = vec![0.0; n_paths * dim];
    let mut bar_sigma_direct = vec![0.0; dim];
    let mut bar_phi_row = vec![0.0; nb];
    let mut bar_dphi_row = vec![0.0; nb];

    for p in 0..n_paths {
        let phi_row = &fit.phi[p * nb..(p + 1) * nb];
        let mut tilde_c = 0.0;
        if mode == SurrogateAdjointMode::FullRegressionVjp {
            for b in 0..nb {
                tilde_c += phi_row[b] * u_vec[b];
            }
            bar_y[p] = inv_p * tilde_c;
        }
        let dc = bar_y_hat[p] - inv_p * tilde_c;
        let res_y = if mode == SurrogateAdjointMode::FullRegressionVjp {
            inv_p * (targets_y[p] - fit.y_hat[p])
        } else {
            0.0
        };
        for b in 0..nb {
            bar_phi_row[b] = dc * fit.beta[b] + res_y * u_vec[b];
        }
        for (b, midx) in fit.multi_indices.iter().enumerate() {
            let gb = bar_phi_row[b];
            if gb == 0.0 {
                continue;
            }
            for (j, &deg_j) in midx.iter().enumerate() {
                if deg_j == 0 || !fit.active[j] {
                    continue;
                }
                let mut prod = fit.poly_d1[(p * dim + j) * stride + deg_j];
                for (l, &deg_l) in midx.iter().enumerate() {
                    if l != j && deg_l > 0 {
                        prod *= fit.poly_val[(p * dim + l) * stride + deg_l];
                    }
                }
                bar_z_std[p * dim + j] += gb * prod;
            }
        }

        for k in 0..dim {
            if !fit.active[k] {
                continue;
            }
            let d_row = &fit.dphi_std[(p * dim + k) * nb..(p * dim + k + 1) * nb];
            let sig_k = fit.stds[k];
            let bg_k = bar_g_hat[p * dim + k];
            let tilde_a = fit.g_hat[p * dim + k] * sig_k;
            if bg_k != 0.0 && mode == SurrogateAdjointMode::FullRegressionVjp {
                bar_sigma_direct[k] -= bg_k * tilde_a / (sig_k * sig_k);
            }
            let (mut dg_k, mut res_z_k) = (bg_k / sig_k, 0.0);
            if mode == SurrogateAdjointMode::FullRegressionVjp
                && cfg.lambda_diff > 0.0
                && fit.alpha_w[k] > 0.0
            {
                let mut tilde_b = 0.0;
                for b in 0..nb {
                    tilde_b += d_row[b] * u_vec[b];
                }
                let lam_a = cfg.lambda_diff * fit.alpha_w[k];
                let zp = gradients_z[p * dim + k];
                if cfg.use_standardized_diff_weights {
                    bar_z[p * dim + k] = inv_p * lam_a * sig_k * tilde_b;
                    dg_k -= inv_p * lam_a * tilde_b;
                    res_z_k = inv_p * lam_a * (sig_k * zp - tilde_a);
                    bar_sigma_direct[k] += inv_p * lam_a * tilde_b * zp;
                } else {
                    let inv_s = 1.0 / sig_k;
                    let inv_s2 = inv_s * inv_s;
                    bar_z[p * dim + k] = inv_p * lam_a * inv_s * tilde_b;
                    dg_k -= inv_p * lam_a * inv_s2 * tilde_b;
                    res_z_k = inv_p * lam_a * (inv_s * zp - inv_s2 * tilde_a);
                    bar_sigma_direct[k] += inv_p
                        * lam_a
                        * (-inv_s2 * tilde_b * zp + 2.0 * inv_s2 * inv_s * tilde_b * tilde_a);
                }
            }
            if dg_k == 0.0 && res_z_k == 0.0 {
                continue;
            }
            for b in 0..nb {
                bar_dphi_row[b] = dg_k * fit.beta[b] + res_z_k * u_vec[b];
            }
            // Differentiate dphi_std[p, k, b] wrt z_std[p, j] for every active coordinate j.
            for (b, midx) in fit.multi_indices.iter().enumerate() {
                let gb = bar_dphi_row[b];
                let deg_k = midx[k];
                if gb == 0.0 || deg_k == 0 {
                    continue;
                }
                for (j, &deg_j) in midx.iter().enumerate() {
                    if deg_j == 0 || !fit.active[j] {
                        continue;
                    }
                    let prod = if j == k {
                        let mut pr = fit.poly_d2[(p * dim + k) * stride + deg_k];
                        for (l, &deg_l) in midx.iter().enumerate() {
                            if l != k && deg_l > 0 {
                                pr *= fit.poly_val[(p * dim + l) * stride + deg_l];
                            }
                        }
                        pr
                    } else {
                        let mut pr = fit.poly_d1[(p * dim + k) * stride + deg_k]
                            * fit.poly_d1[(p * dim + j) * stride + deg_j];
                        for (l, &deg_l) in midx.iter().enumerate() {
                            if l != k && l != j && deg_l > 0 {
                                pr *= fit.poly_val[(p * dim + l) * stride + deg_l];
                            }
                        }
                        pr
                    };
                    bar_z_std[p * dim + j] += gb * prod;
                }
            }
        }
    }

    if mode == SurrogateAdjointMode::FrozenSurrogate {
        for p in 0..n_paths {
            for j in 0..dim {
                if fit.active[j] {
                    bar_x[p * dim + j] = bar_z_std[p * dim + j] / fit.stds[j];
                }
            }
        }
    } else {
        for j in 0..dim {
            if !fit.active[j] {
                continue;
            }
            let (mut s_g, mut s_gz) = (0.0, 0.0);
            for p in 0..n_paths {
                let g = bar_z_std[p * dim + j];
                s_g += g;
                s_gz += g * fit.z_std[p * dim + j];
            }
            let (mg, mgz, inv_s) = (s_g * inv_p, s_gz * inv_p, 1.0 / fit.stds[j]);
            for p in 0..n_paths {
                let g = bar_z_std[p * dim + j];
                let z = fit.z_std[p * dim + j];
                bar_x[p * dim + j] = (g - mg - z * mgz) * inv_s + (z * inv_p) * bar_sigma_direct[j];
            }
        }
    }
    (bar_y, bar_z, bar_x)
}

/// Exact reverse-mode VJP through a primal ridge projection onto `fit.lower_primal`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vjp_primal_projection_f64(
    fit: &DiffSurrogateFit<f64>,
    n_paths: usize,
    dim: usize,
    degree: usize,
    targets: &[f64],
    coeffs: &[f64],
    fitted: &[f64],
    mode: SurrogateAdjointMode,
    bar_fitted: &[f64],
    bar_targets_out: &mut [f64],
    bar_states_out: &mut [f64],
) {
    let inv_p = 1.0 / n_paths as f64;
    if fit.deterministic {
        if mode == SurrogateAdjointMode::FullRegressionVjp {
            let s = bar_fitted.iter().sum::<f64>() * inv_p;
            for bt in bar_targets_out.iter_mut() {
                *bt += s;
            }
        }
        return;
    }
    let nb = fit.multi_indices.len();
    let stride = degree + 1;
    let u_vec = if mode == SurrogateAdjointMode::FullRegressionVjp {
        let mut bar_c = vec![0.0; nb];
        for p in 0..n_paths {
            let bf = bar_fitted[p];
            if bf != 0.0 {
                let row = &fit.phi[p * nb..(p + 1) * nb];
                for b in 0..nb {
                    bar_c[b] += row[b] * bf;
                }
            }
        }
        dense_cholesky_solve_f64_lower(&fit.lower_primal, &bar_c, nb)
    } else {
        vec![0.0; nb]
    };

    let mut bar_z_std = vec![0.0; n_paths * dim];
    for p in 0..n_paths {
        let row = &fit.phi[p * nb..(p + 1) * nb];
        let mut tc = 0.0;
        if mode == SurrogateAdjointMode::FullRegressionVjp {
            for b in 0..nb {
                tc += row[b] * u_vec[b];
            }
            bar_targets_out[p] += inv_p * tc;
        }
        let dc = bar_fitted[p] - inv_p * tc;
        let res = if mode == SurrogateAdjointMode::FullRegressionVjp {
            inv_p * (targets[p] - fitted[p])
        } else {
            0.0
        };
        if dc == 0.0 && res == 0.0 {
            continue;
        }
        for (b, midx) in fit.multi_indices.iter().enumerate() {
            let gb = dc * coeffs[b] + res * u_vec[b];
            if gb == 0.0 {
                continue;
            }
            for (j, &deg_j) in midx.iter().enumerate() {
                if deg_j == 0 || !fit.active[j] {
                    continue;
                }
                let mut prod = fit.poly_d1[(p * dim + j) * stride + deg_j];
                for (l, &deg_l) in midx.iter().enumerate() {
                    if l != j && deg_l > 0 {
                        prod *= fit.poly_val[(p * dim + l) * stride + deg_l];
                    }
                }
                bar_z_std[p * dim + j] += gb * prod;
            }
        }
    }

    if mode == SurrogateAdjointMode::FrozenSurrogate {
        for p in 0..n_paths {
            for j in 0..dim {
                if fit.active[j] {
                    bar_states_out[p * dim + j] += bar_z_std[p * dim + j] / fit.stds[j];
                }
            }
        }
    } else {
        for j in 0..dim {
            if !fit.active[j] {
                continue;
            }
            let (mut s_g, mut s_gz) = (0.0, 0.0);
            for p in 0..n_paths {
                let g = bar_z_std[p * dim + j];
                s_g += g;
                s_gz += g * fit.z_std[p * dim + j];
            }
            let (mg, mgz, inv_s) = (s_g * inv_p, s_gz * inv_p, 1.0 / fit.stds[j]);
            for p in 0..n_paths {
                let g = bar_z_std[p * dim + j];
                let z = fit.z_std[p * dim + j];
                bar_states_out[p * dim + j] += (g - mg - z * mgz) * inv_s;
            }
        }
    }
}

pub(crate) fn lift_fit_to_f64<T: Real>(fit: &DiffSurrogateFit<T>) -> DiffSurrogateFit<f64> {
    let f = |s: &[T]| s.iter().map(|x| x.val()).collect();
    DiffSurrogateFit {
        means: f(&fit.means),
        stds: f(&fit.stds),
        active: fit.active.clone(),
        alpha_w: fit.alpha_w.clone(),
        multi_indices: fit.multi_indices.clone(),
        z_std: f(&fit.z_std),
        poly_val: f(&fit.poly_val),
        poly_d1: f(&fit.poly_d1),
        poly_d2: f(&fit.poly_d2),
        phi: f(&fit.phi),
        dphi_std: f(&fit.dphi_std),
        lower: f(&fit.lower),
        lower_primal: f(&fit.lower_primal),
        beta: f(&fit.beta),
        y_hat: f(&fit.y_hat),
        g_hat: f(&fit.g_hat),
        deterministic: fit.deterministic,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_trade_cva_surrogates<T: Real>(
    fit: &DiffSurrogateFit<T>,
    np: usize,
    dim: usize,
    total_tr: usize,
    cfg: &DifferentialSurrogateConfig,
    y_tr: &[T],
    z_tr: &[T],
    cs_tr: &[T],
    m: usize,
    nt: usize,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let inv_p = T::from_f64(1.0 / np as f64);
    let mut ty = vec![T::zero(); total_tr * np];
    let mut tg = vec![T::zero(); total_tr * np * dim];
    let mut tcs = vec![T::zero(); total_tr * np * 5];

    if fit.deterministic {
        for ti in 0..total_tr {
            let mut ym = T::zero();
            let mut gm = vec![T::zero(); dim];
            let mut csm = [T::zero(); 5];
            for p in 0..np {
                let idx = (ti * nt + m) * np + p;
                ym += y_tr[idx];
                for j in 0..dim {
                    gm[j] += z_tr[idx * dim + j];
                }
                for b in 0..5 {
                    csm[b] += cs_tr[idx * 5 + b];
                }
            }
            ym *= inv_p;
            for g in &mut gm {
                *g *= inv_p;
            }
            for c_s in &mut csm {
                *c_s *= inv_p;
            }
            for p in 0..np {
                ty[ti * np + p] = ym;
                tg[(ti * np + p) * dim..(ti * np + p + 1) * dim].copy_from_slice(&gm);
                tcs[(ti * np + p) * 5..(ti * np + p + 1) * 5].copy_from_slice(&csm);
            }
        }
        return (ty, tg, tcs);
    }

    let nb = fit.multi_indices.len();
    let mut rhs = vec![T::zero(); nb];
    let mut cs_buf = vec![T::zero(); np];
    for ti in 0..total_tr {
        rhs.fill(T::zero());
        for p in 0..np {
            let idx = (ti * nt + m) * np + p;
            let yp = y_tr[idx];
            let phi_row = &fit.phi[p * nb..(p + 1) * nb];
            for i in 0..nb {
                rhs[i] += phi_row[i] * yp;
            }
            if cfg.lambda_diff > 0.0 {
                for j in 0..dim {
                    if !fit.active[j] || fit.alpha_w[j] == 0.0 {
                        continue;
                    }
                    let w_r = if cfg.use_standardized_diff_weights {
                        T::from_f64(cfg.lambda_diff * fit.alpha_w[j]) * fit.stds[j]
                    } else {
                        T::from_f64(cfg.lambda_diff * fit.alpha_w[j]) / fit.stds[j]
                    };
                    let zp = z_tr[idx * dim + j];
                    let d_row = &fit.dphi_std[(p * dim + j) * nb..(p * dim + j + 1) * nb];
                    for i in 0..nb {
                        rhs[i] += w_r * d_row[i] * zp;
                    }
                }
            }
        }
        for r in &mut rhs {
            *r *= inv_p;
        }
        let bi = dense_cholesky_solve(&fit.lower, &rhs, nb);
        for p in 0..np {
            let phi_row = &fit.phi[p * nb..(p + 1) * nb];
            let mut yh = T::zero();
            for b in 0..nb {
                yh += phi_row[b] * bi[b];
            }
            ty[ti * np + p] = yh;
            for j in 0..dim {
                if !fit.active[j] {
                    continue;
                }
                let d_row = &fit.dphi_std[(p * dim + j) * nb..(p * dim + j + 1) * nb];
                let mut dj = T::zero();
                for b in 0..nb {
                    dj += d_row[b] * bi[b];
                }
                tg[(ti * np + p) * dim + j] = dj / fit.stds[j];
            }
        }
        for b in 0..5 {
            for p in 0..np {
                cs_buf[p] = cs_tr[((ti * nt + m) * np + p) * 5 + b];
            }
            let (_, fit_b) = project_on_primal_basis(fit, &cs_buf, np);
            for p in 0..np {
                tcs[(ti * np + p) * 5 + b] = fit_b[p];
            }
        }
    }
    (ty, tg, tcs)
}
