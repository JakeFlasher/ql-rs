use ql_ad::Real;
use ql_math::checked_small_solve;
use ql_mc::PhiloxRng;
use thiserror::Error;

/// Typed failures for matrix-factorization and correlation-risk service APIs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DmlError {
    #[error("invalid DML input: {0}")]
    InvalidInput(String),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanSavineHybridPwLrmSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub volatility: T,
    pub expiry: T,
    pub digital_smoothing_eps: T,
    pub dml_differential_weight_gamma: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanSavineHybridPwLrmReport<T: Real = f64> {
    pub exact_bs_digital_delta: T,
    pub pathwise_digital_delta: T,
    pub lrm_score_digital_delta: T,
    pub optimal_hybrid_mixing_lambda: T,
    pub hybrid_pw_lrm_digital_delta: T,
    pub pathwise_estimator_variance: T,
    pub lrm_estimator_variance: T,
    pub hybrid_optimal_variance: T,
    pub variance_reduction_ratio: T,
    pub standard_regression_delta_error: T,
    pub differential_ml_surrogate_delta_error: T,
}
fn integrate_panels<T: Real>(lo: T, hi: T, panels: usize, mut apply: impl FnMut(T, T)) {
    let rule = ql_math::quadrature::gauss_legendre(24);
    let half = (hi - lo) / (2. * panels as f64);
    for j in 0..panels {
        let center = lo + half * (2. * j as f64 + 1.);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            apply(center + half * node, half * weight);
        }
    }
}

// Split in terminal log-moneyness so quadrature nodes resolve the logistic
// transition even when it is much narrower than a standard deviation.
fn logistic_digital<T: Real>(
    mean: T,
    sd: T,
    width: T,
    mut observe: impl FnMut(T, T, T, T),
) -> (T, T) {
    let mut value = T::zero();
    let mut slope = T::zero();
    let mut lo = mean - sd * 10.;
    let end = mean + sd * 10.;
    for cut in [-40., -8., 0., 8., 40., f64::INFINITY] {
        let hi = if cut.is_finite() {
            let shift = width * cut;
            if shift.val() <= -1. {
                continue;
            }
            shift.ln_1p().min_val(end)
        } else {
            end
        };
        if hi.val() <= lo.val() {
            continue;
        }
        let panels = ((hi.val() - lo.val()) / sd.val() / 4.).ceil().clamp(1., 8.) as usize;
        integrate_panels(lo, hi, panels, |m, dm| {
            let z = (m - mean) / sd;
            let weight = dm / sd * z.norm_pdf();
            let u = m.exp_m1() / width;
            let positive = u.val() >= 0.;
            let q = if positive { -u } else { u }.exp();
            let inv = T::one() / (T::one() + q);
            let payoff = if positive { inv } else { q * inv };
            let derivative = (q * inv * inv) * m.exp() / width;
            value += weight * payoff;
            slope += weight * derivative;
            observe(weight, z, payoff, sd * derivative);
        });
        if hi.val() == end.val() {
            break;
        }
        lo = hi;
    }
    (value, slope)
}

/// The reference Delta is for a binary cash payoff. Both estimators and
/// regression fits use the same logistic payoff, with width in cash units.
/// The likelihood-ratio score uses the unconditional mean as a baseline.
pub fn evaluate_glasserman_savine_hybrid_pw_lrm_and_dml<T: Real>(
    s: &GlassermanSavineHybridPwLrmSpec<T>,
) -> GlassermanSavineHybridPwLrmReport<T> {
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let df = (-s.rate * t).exp();
    let drift = (s.rate - s.div_yield - s.volatility * s.volatility * 0.5) * t;
    let sd = s.volatility * t.sqrt();
    let mean = (s.spot / s.strike).ln() + drift;
    let width = if s.digital_smoothing_eps.val() > 0. {
        s.digital_smoothing_eps
    } else {
        T::from_f64(1e-8)
    };
    let width = width / s.strike;
    let scale = (df / sd) / s.spot;
    let exact = scale * (mean / sd).norm_pdf();
    let mut rows = Vec::new();
    let (gbar, slope) = logistic_digital(mean, sd, width, |w, z, g, p| rows.push((w, z, g, p)));
    // Work in dimensionless score units until after the variance minimization.
    let pw = sd * slope;
    let lr = rows
        .iter()
        .fold(T::zero(), |sum, &(w, z, g, _)| sum + w * z * (g - gbar));
    let mut vp = T::zero();
    let mut vl = T::zero();
    let mut cov = T::zero();
    for (w, z, g, p) in rows {
        let p = p - pw;
        let l = z * (g - gbar) - lr;
        vp += w * p * p;
        vl += w * l * l;
        cov += w * p * l;
    }
    let den = vp + vl - cov * 2.;
    let lam = if den.val() > 0. {
        ((vl - cov) / den).max_val(T::zero()).min_val(T::one())
    } else {
        T::zero()
    };
    let other = T::one() - lam;
    let var = lam * lam * vp + other * other * vl + lam * other * cov * 2.;
    let best = vp.min_val(vl);
    let ratio = if best.val() > 0. {
        (var / best).min_val(T::one())
    } else {
        T::one()
    };
    let pw = scale * pw;
    let lr = scale * lr;

    // Cubic surrogate in the dimensionless coordinate u = (S - S0) / S0.
    let mut a_val = [[T::zero(); 4]; 4];
    let mut b_val = [T::zero(); 4];
    let mut a_diff = [[T::zero(); 4]; 4];
    let mut b_diff = [T::zero(); 4];
    for u in [-0.15_f64, -0.10, -0.05, 0., 0.05, 0.10, 0.15] {
        let (g, dg) = if u == 0. {
            (gbar, slope)
        } else {
            logistic_digital(mean + u.ln_1p(), sd, width, |_, _, _, _| {})
        };
        let phi = [1., u, u * u, u * u * u];
        let dphi = [0., 1., 2. * u, 3. * u * u];
        let y = df * g;
        let del = df * dg / (1. + u);
        for j in 0..4 {
            b_val[j] += y * phi[j];
            b_diff[j] += del * dphi[j];
            for l in 0..4 {
                a_val[j][l] += T::from_f64(phi[j] * phi[l]);
                a_diff[j][l] += T::from_f64(dphi[j] * dphi[l]);
            }
        }
    }
    let error = |gamma: T| {
        let mut a = a_val;
        let mut b = b_val;
        for j in 0..4 {
            b[j] += gamma * b_diff[j];
            for l in 0..4 {
                a[j][l] += gamma * a_diff[j][l];
            }
            if j != 0 {
                a[j][j] += T::from_f64(1e-8);
            }
        }
        checked_small_solve(a, b)
            .map(|c| (c[1] / s.spot - pw).abs())
            .unwrap_or_else(|| T::from_f64(f64::NAN))
    };
    GlassermanSavineHybridPwLrmReport {
        exact_bs_digital_delta: exact,
        pathwise_digital_delta: pw,
        lrm_score_digital_delta: lr,
        optimal_hybrid_mixing_lambda: lam,
        hybrid_pw_lrm_digital_delta: lam * pw + other * lr,
        pathwise_estimator_variance: vp * scale * scale,
        lrm_estimator_variance: vl * scale * scale,
        hybrid_optimal_variance: var * scale * scale,
        variance_reduction_ratio: ratio,
        standard_regression_delta_error: error(T::zero()),
        differential_ml_surrogate_delta_error: error(
            s.dml_differential_weight_gamma.max_val(T::zero()),
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IftCalibratedExoticHedgeSpec<T: Real = f64> {
    pub spot: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub calibration_strikes: [T; 3],
    pub market_implied_vols: [T; 3],
    pub exotic_strike: T,
    pub exotic_power_p: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IftCalibratedExoticHedgeReport<T: Real = f64> {
    pub calibrated_smile_params: [T; 3],
    pub calibration_max_abs_residual: T,
    pub exotic_option_price: T,
    pub direct_model_param_sensitivities: [T; 3],
    pub adjoint_ift_multiplier_lambda: [T; 3],
    pub market_quote_vega_hedges: [T; 3],
    pub hedged_parameter_residual_l2: T,
}
fn solve3<T: Real>(a: [[T; 3]; 3], b: [T; 3]) -> [T; 3] {
    checked_small_solve(a, b).unwrap_or([T::from_f64(f64::NAN); 3])
}
/// The payoff is max(S_T^p − K, 0). The fitted volatility is floored at
/// 1e−8 and the log standard deviation of S_T^p is |p| sigma sqrt(T).
pub fn evaluate_ift_calibrated_exotic_quote_hedge<T: Real>(
    s: &IftCalibratedExoticHedgeSpec<T>,
) -> IftCalibratedExoticHedgeReport<T> {
    let mut j = [[T::zero(); 3]; 3];
    for i in 0..3 {
        let x = (s.calibration_strikes[i] / s.spot).ln();
        j[i] = [T::one(), x, x * x];
    }
    let th = solve3(j, s.market_implied_vols);
    let mut maxr = T::zero();
    for i in 0..3 {
        let x = j[i][1];
        let x2 = j[i][2];
        maxr = (th[0] + th[1] * x + th[2] * x2 - s.market_implied_vols[i])
            .abs()
            .max_val(maxr);
    }
    let x = (s.exotic_strike / s.spot).ln();
    let fitted = th[0] + th[1] * x + th[2] * x * x;
    let sig = fitted.max_val(T::from_f64(1e-8));
    let p = s.exotic_power_p;
    let fp = s.spot.pow(p)
        * ((p * s.risk_free_rate + T::from_f64(0.5) * p * (p - T::one()) * sig * sig) * s.expiry)
            .exp();
    let disc = (-s.risk_free_rate * s.expiry).exp();
    let width = p.abs() * s.expiry.sqrt();
    let std_dev = sig * width;
    let (price, dprice_dsig) = if std_dev.val() == 0. {
        (disc * (fp - s.exotic_strike).max_val(T::zero()), T::zero())
    } else {
        let d1 = (fp / s.exotic_strike).ln() / std_dev + std_dev * 0.5;
        let d2 = d1 - std_dev;
        let cdf = d1.norm_cdf();
        let price = disc * (fp * cdf - s.exotic_strike * d2.norm_cdf());
        let vega = if fitted.val() < 1e-8 {
            T::zero()
        } else {
            disc * fp * (cdf * p * (p - T::one()) * sig * s.expiry + d1.norm_pdf() * width)
        };
        (price, vega)
    };
    let g = [dprice_dsig, dprice_dsig * x, dprice_dsig * x * x];
    let lam = solve3(
        [
            [j[0][0], j[1][0], j[2][0]],
            [j[0][1], j[1][1], j[2][1]],
            [j[0][2], j[1][2], j[2][2]],
        ],
        g,
    );
    let mut res = T::zero();
    for i in 0..3 {
        let mut z = g[i];
        for k in 0..3 {
            z -= j[k][i] * lam[k];
        }
        res += z * z;
    }
    IftCalibratedExoticHedgeReport {
        calibrated_smile_params: th,
        calibration_max_abs_residual: maxr,
        exotic_option_price: price,
        direct_model_param_sensitivities: g,
        adjoint_ift_multiplier_lambda: lam,
        market_quote_vega_hedges: lam,
        hedged_parameter_residual_l2: res.sqrt(),
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GlassermanMalliavinCheckpointedMcSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub base_vol: T,
    pub local_vol_skew: T,
    pub expiry: T,
    pub num_steps: usize,
    pub num_checkpoints: usize,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GlassermanMalliavinCheckpointedMcReport<T: Real = f64> {
    pub call_price: T,
    pub digital_call_price: T,
    pub checkpointed_delta: T,
    pub checkpointed_vega: T,
    pub full_tape_delta: T,
    pub full_tape_vega: T,
    pub checkpoint_vs_full_tape_max_error: T,
    pub vibrato_digital_delta: T,
    pub vibrato_digital_vega: T,
    pub peak_memory_states_saved_ratio: f64,
}
/// Deterministic quadrature diagnostic for log-Euler local volatility. The
/// first n−1 increments share one normalized Gaussian factor. The final
/// shock is independent and integrated analytically for both payoffs.
/// This reproduces the constant-volatility law and approximates skewed paths.
pub fn evaluate_glasserman_malliavin_checkpointed_aad<T: Real>(
    s: &GlassermanMalliavinCheckpointedMcSpec<T>,
) -> GlassermanMalliavinCheckpointedMcReport<T> {
    let n_steps = s.num_steps.max(1);
    let prefix = n_steps - 1;
    let block_len = prefix.div_ceil(s.num_checkpoints.max(1)).max(1);
    let checkpoints = prefix.div_ceil(block_len);
    let mut full_tape = Vec::<T>::new();
    let mut checkpoint_states = Vec::new();
    let mut local_tape = Vec::new();
    if full_tape.try_reserve_exact(prefix).is_err()
        || checkpoint_states.try_reserve_exact(checkpoints).is_err()
        || local_tape.try_reserve_exact(block_len).is_err()
    {
        let missing = T::from_f64(f64::NAN);
        return GlassermanMalliavinCheckpointedMcReport {
            call_price: missing,
            digital_call_price: missing,
            checkpointed_delta: missing,
            checkpointed_vega: missing,
            full_tape_delta: missing,
            full_tape_vega: missing,
            checkpoint_vs_full_tape_max_error: missing,
            vibrato_digital_delta: missing,
            vibrato_digital_vega: missing,
            peak_memory_states_saved_ratio: f64::NAN,
        };
    }
    let dt = s.expiry / n_steps as f64;
    let sqrt_dt = dt.sqrt();
    let df = (-s.rate * s.expiry).exp();
    let carry = (s.rate - s.div_yield) * dt;
    let x0 = s.spot.ln();
    let ln_strike = s.strike.ln();
    let local_vol = |x: T| {
        let th = (x - x0).tanh();
        let shape = T::one() + s.local_vol_skew * th;
        let sigma = s.base_vol * shape;
        if sigma.val() <= 0. {
            (T::zero(), T::zero(), T::zero())
        } else {
            (
                sigma,
                s.base_vol * s.local_vol_skew * (T::one() - th * th),
                shape,
            )
        }
    };
    let mut totals = [T::zero(); 8];
    let mut path = |z: f64, weight: f64| {
        let dw = sqrt_dt * (z / (prefix.max(1) as f64).sqrt());
        let advance = |x: T| {
            let sigma = local_vol(x).0;
            x + carry + sigma * (dw - sigma * dt * 0.5)
        };
        let pullback = |x: T, adj: &mut [T; 3]| {
            let (sigma, dx, dv) = local_vol(x);
            let d = adj[0] * (dw - sigma * dt);
            adj[0] += d * dx;
            adj[1] -= d * dx;
            adj[2] += d * dv;
        };
        full_tape.clear();
        checkpoint_states.clear();
        let mut x = x0;
        for step in 0..prefix {
            if step % block_len == 0 {
                checkpoint_states.push(x);
            }
            full_tape.push(x);
            x = advance(x);
        }

        let (sigma, dx, dv) = local_vol(x);
        let std_dev = sigma * sqrt_dt;
        let forward = (x + carry).exp();
        let log_m = x - ln_strike + carry;
        let (call, digital, cx, cv, px, pv) = if std_dev.val() == 0. {
            let itm = log_m.val() > 0.;
            let hit = if itm { T::one() } else { T::zero() };
            (
                (forward - s.strike) * hit,
                hit,
                forward * hit,
                T::zero(),
                T::zero(),
                T::zero(),
            )
        } else {
            let d1 = log_m / std_dev + std_dev * 0.5;
            let d2 = d1 - std_dev;
            let hit = d2.norm_cdf();
            let cx = forward * d1.norm_cdf();
            let phi = d2.norm_pdf();
            (
                cx - s.strike * hit,
                hit,
                cx,
                forward * d1.norm_pdf() * sqrt_dt,
                phi / std_dev,
                -phi * d1 / sigma,
            )
        };
        // Adjoint coordinates are current log spot, original log spot and base volatility.
        let seed = |spot_bar: T, vol_bar: T| [spot_bar + vol_bar * dx, -vol_bar * dx, vol_bar * dv];
        let mut full = seed(cx, cv);
        let mut check = full;
        let mut vibrato = seed(px, pv);
        for &state in full_tape.iter().rev() {
            pullback(state, &mut full);
            pullback(state, &mut vibrato);
        }
        // Recreate one block at a time using only its saved starting state.
        for (i, &start) in checkpoint_states.iter().enumerate().rev() {
            let mut state = start;
            local_tape.clear();
            for _ in 0..block_len.min(prefix - i * block_len) {
                local_tape.push(state);
                state = advance(state);
            }
            for &state in local_tape.iter().rev() {
                pullback(state, &mut check);
            }
        }
        let delta = |adj: [T; 3]| (adj[0] + adj[1]) / s.spot;
        let values = [
            call,
            digital,
            delta(full),
            full[2],
            delta(check),
            check[2],
            delta(vibrato),
            vibrato[2],
        ];
        let w = df * weight;
        for (sum, v) in totals.iter_mut().zip(values) {
            *sum += w * v;
        }
    };
    if prefix == 0 || s.expiry.val() == 0. || s.base_vol.val() == 0. {
        path(0., 1.);
    } else {
        // The last-step digital transition narrows like 1 / sqrt(n).
        let panels = (2.5 * (prefix as f64).sqrt()).ceil().max(4.) as usize;
        integrate_panels(-10., 10., panels, |z, w| path(z, w * ql_math::norm_pdf(z)));
    }
    let [
        call_price,
        digital_call_price,
        full_tape_delta,
        full_tape_vega,
        checkpointed_delta,
        checkpointed_vega,
        vibrato_digital_delta,
        vibrato_digital_vega,
    ] = totals;
    GlassermanMalliavinCheckpointedMcReport {
        call_price,
        digital_call_price,
        checkpointed_delta,
        checkpointed_vega,
        full_tape_delta,
        full_tape_vega,
        checkpoint_vs_full_tape_max_error: (checkpointed_delta - full_tape_delta)
            .abs()
            .max_val((checkpointed_vega - full_tape_vega).abs()),
        vibrato_digital_delta,
        vibrato_digital_vega,
        peak_memory_states_saved_ratio: n_steps as f64 / (checkpoints + block_len) as f64,
    }
}

pub fn cholesky_lower_generic<T: Real>(c: &[Vec<T>]) -> Result<Vec<Vec<T>>, String> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = c.len();
        if n == 0 || c.iter().any(|r| r.len() != n) {
            return Err("non-square matrix".into());
        }
        let mut scales = Vec::with_capacity(n);
        for (i, row) in c.iter().enumerate() {
            if !row[i].all_lanes_finite() {
                return Err("matrix contains non-finite entries".into());
            }
            if row[i].val() <= 0.0 {
                return Err("matrix is not positive definite".into());
            }
            scales.push(row[i].val().sqrt());
        }
        // Check each covariance in correlation units before symmetrizing.
        let wide = ql_ad::ScaledJetCoeff::from_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                if !c[i][j].all_lanes_finite()
                    || !c[j][i].all_lanes_finite()
                    || (c[i][j].val() - c[j][i].val()).abs() > 1e-11 * scales[i] * scales[j]
                {
                    return Err("matrix must be symmetric".into());
                }
                // Rounding a square root and its reciprocal can turn a dependent
                // pair into a spurious positive pivot.
                let cov = c[i][j].val().midpoint(c[j][i].val());
                if (wide(c[i][i].val()) * c[j][j].val() - wide(cov) * cov).hi <= 0.0 {
                    return Err("matrix is not positive definite".into());
                }
            }
            // A covariance tangent can overflow or vanish in correlation units even
            // when the square-root tangent fits. Only subnormal rows need rescaling.
            if c[i][i].val().is_normal() {
                scales[i] = 1.0;
            }
        }
        let half = wide(0.5);
        let mut l = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            for j in 0..=i {
                let entry = if i == j {
                    c[i][i]
                } else {
                    T::sum_products(&[(half, [c[i][j]]), (half, [c[j][i]])])
                };
                let mut sum = entry / scales[i] / scales[j];
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    if sum.val() <= 0.0 || !sum.val().is_finite() {
                        return Err("matrix is not positive definite".into());
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        for (row, scale) in l.iter_mut().zip(scales) {
            for value in row {
                *value = *value * scale;
                if !value.all_lanes_finite() {
                    return Err("non-finite Cholesky factor".into());
                }
            }
        }
        Ok(l)
    })
}
pub fn cholesky_lower(c: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = c.len();
    if n == 0 || c.iter().any(|r| r.len() != n) {
        return Err("non-square correlation".into());
    }
    for i in 0..n {
        if !c[i][i].is_finite() {
            return Err("invalid correlation matrix".into());
        }
        if (c[i][i] - 1.0).abs() > 1e-12 {
            return Err("correlation diagonal must be one".into());
        }
        for j in (i + 1)..n {
            let upper = c[i][j];
            let lower = c[j][i];
            if !upper.is_finite() || !lower.is_finite() || (upper - lower).abs() > 1e-12 {
                return Err("invalid correlation matrix".into());
            }
            if upper.abs() > 1.0 || lower.abs() > 1.0 {
                return Err("correlation entry outside [-1,1]".into());
            }
            if upper.abs() == 1.0 || lower.abs() == 1.0 {
                return Err("matrix is not positive definite".into());
            }
        }
    }
    let mut l = vec![vec![0.; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = c[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if !s.is_finite() || s <= 0. {
                    return Err("matrix is not positive definite".into());
                }
                l[i][j] = s.sqrt()
            } else {
                l[i][j] = s / l[j][j]
            }
        }
    }
    Ok(l)
}
pub fn cholesky_adjoint(c: &[Vec<f64>], inbar: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let l = cholesky_lower(c)?;
    let n = l.len();
    if inbar.len() != n || inbar.iter().any(|r| r.len() != n) {
        return Err("invalid adjoint shape".into());
    }
    let mut bar = inbar.to_vec();
    cholesky_pullback(&l, &mut bar);
    if bar.iter().flatten().any(|x| !x.is_finite()) {
        return Err("non-finite Cholesky adjoint".into());
    }
    Ok(bar)
}

// Reverse the lower triangle in place. Each output goes in the upper
// triangle once the corresponding input adjoint has been consumed.
fn cholesky_pullback(l: &[Vec<f64>], bar: &mut [Vec<f64>]) {
    let n = l.len();
    for i in (0..n).rev() {
        for j in (i..n).rev() {
            let sb = if i == j {
                bar[i][i] / (2. * l[i][i])
            } else {
                let v = bar[j][i] / l[i][i];
                bar[i][i] -= l[j][i] * v;
                v
            };
            for k in 0..i {
                bar[i][k] -= l[j][k] * sb;
                bar[j][k] -= l[i][k] * sb;
            }
            bar[i][j] = 0.0 + sb; // Keep exact zero adjoints positive.
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            bar[j][i] = bar[i][j];
        }
    }
}

/// Correlation CEGA sensitivities with fixed unit diagonal.  Off-diagonal
/// entries are total derivatives for a simultaneous symmetric bump.
pub fn cholesky_corr_cega_adjoint(
    c: &[Vec<f64>],
    l_bar: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, String> {
    let mut out = cholesky_adjoint(c, l_bar)?;
    for (i, row) in out.iter_mut().enumerate() {
        row[i] = 0.0;
    }
    Ok(out)
}
#[derive(Clone, Debug, PartialEq)]
pub struct BasketCorrelationRiskReport {
    pub price: f64,
    pub spot_deltas: Vec<f64>,
    pub corr_sensitivities: Vec<Vec<f64>>,
    pub corr_stderr: Vec<Vec<f64>>,
}
#[allow(clippy::too_many_arguments)]
pub fn price_correlated_basket_call_aad(
    spots: &[f64],
    vols: &[f64],
    weights: &[f64],
    corr: &[Vec<f64>],
    rate: f64,
    expiry: f64,
    strike: f64,
    n_paths: usize,
    n_bins: usize,
    smoothing_eps: f64,
    seed: u64,
) -> Result<BasketCorrelationRiskReport, String> {
    let n = spots.len();
    if n == 0
        || n_paths == 0
        || n_bins == 0
        || vols.len() != n
        || weights.len() != n
        || corr.len() != n
        || corr.iter().any(|r| r.len() != n)
        || !expiry.is_finite()
        || expiry < 0.0
        || !rate.is_finite()
        || !strike.is_finite()
        || !smoothing_eps.is_finite()
        || smoothing_eps < 0.0
        || spots.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || vols.iter().any(|x| !x.is_finite() || *x < 0.0)
        || weights.iter().any(|x| !x.is_finite())
    {
        return Err("dimension mismatch".into());
    }
    let l = cholesky_lower(corr)?;
    let rng = PhiloxRng::new(seed);
    // A rounded-up bin width can leave a short final bin or unused bins.
    let per = n_paths.div_ceil(n_bins);
    let bins = n_paths.div_ceil(per);
    if bins > isize::MAX as usize / size_of::<Vec<Vec<f64>>>() {
        return Err("basket bin count overflow".into());
    }
    // Keep path sums in cash units unless their scale threatens the mean.
    let magnitude = spots
        .iter()
        .copied()
        .fold(strike.abs().max(smoothing_eps), f64::max);
    let unit = if (1e-150..=1e150).contains(&magnitude) {
        1.
    } else {
        ql_ad::scalbn_bits(1., ql_ad::frexp_bits(magnitude).1 - 1)
    };
    let spots = spots.iter().map(|s| s / unit).collect::<Vec<_>>();
    let strike = strike / unit;
    let smoothing_eps = smoothing_eps / unit;
    let mut price_sum = 0.0;
    let mut deltas_final = vec![0.; n];
    let mut bin_deltas = vec![0.; n];
    let mut bin = vec![vec![0.; n]; n];
    let mut cs = vec![vec![0.; n]; n];
    // Pull back one bin at a time. Only distinct pairwise derivatives
    // are needed for the second pass over sampling errors.
    let pairs = n.checked_mul(n - 1).ok_or("basket pair count overflow")? / 2;
    let mut corrbins = Vec::new();
    corrbins
        .try_reserve_exact(bins.checked_mul(pairs).ok_or("basket bin count overflow")?)
        .map_err(|_| "basket bin allocation failed")?;
    let mut u = vec![0.; n];
    let mut growth = vec![0.; n];
    let sqrt_t = expiry.sqrt();
    let df = (-rate * expiry).exp();
    if !df.is_finite() || df <= 0. {
        return Err("unrepresentable basket discount factor".into());
    }
    let drift: Vec<f64> = vols
        .iter()
        .map(|vol| (rate - 0.5 * vol * vol) * expiry)
        .collect();
    let diffusion: Vec<f64> = vols.iter().map(|vol| vol * sqrt_t).collect();
    let total_paths = n_paths as f64;
    for start in (0..n_paths).step_by(per) {
        let count = per.min(n_paths - start);
        bin_deltas.fill(0.);
        for row in &mut bin {
            row.fill(0.);
        }
        for p in start..start + count {
            for (i, u_i) in u.iter_mut().enumerate() {
                *u_i = rng.normal4(p as u64, i as u32)[0];
            }
            let mut basket = 0.;
            for i in 0..n {
                let mut z = 0.;
                for j in 0..=i {
                    z += l[i][j] * u[j];
                }
                growth[i] = (drift[i] + diffusion[i] * z).exp();
                basket += weights[i] * (spots[i] * growth[i]);
            }
            let (payoff, ind) = ql_ad::smooth_positive_part(basket - strike, smoothing_eps);
            price_sum += payoff * df;
            for i in 0..n {
                let d_st = ind * df * weights[i];
                let dw_st = d_st * (spots[i] * growth[i]);
                let dz = dw_st * diffusion[i];
                bin_deltas[i] += if spots[i].is_normal() && dw_st.is_normal() {
                    dw_st / spots[i]
                } else {
                    d_st * growth[i]
                };
                for j in 0..=i {
                    bin[i][j] += dz * u[j];
                }
            }
        }
        let scale = 1. / count as f64;
        for value in bin.iter_mut().flatten() {
            *value *= scale;
        }
        cholesky_pullback(&l, &mut bin);
        for i in 0..n {
            deltas_final[i] += bin_deltas[i];
            for j in i + 1..n {
                corrbins.push(bin[i][j]);
                cs[i][j] += bin[i][j] * count as f64 / total_paths;
            }
        }
    }
    let mean = price_sum / total_paths * unit;
    let mut stderr = vec![vec![0.0_f64; n]; n];
    if bins > 1 && pairs > 0 {
        // Weighted standard error of independent bin means, including a short last bin.
        for (b, bin) in corrbins.chunks_exact(pairs).enumerate() {
            let count = per.min(n_paths - b * per);
            let scale = (count as f64 / total_paths / (bins - 1) as f64).sqrt();
            let mut k = 0;
            for i in 0..n {
                for j in i + 1..n {
                    stderr[i][j] = stderr[i][j].hypot((bin[k] - cs[i][j]) * scale);
                    k += 1;
                }
            }
        }
    }
    for i in 0..n {
        deltas_final[i] /= total_paths;
        for j in i + 1..n {
            cs[i][j] *= unit;
            cs[j][i] = cs[i][j];
            stderr[i][j] *= unit;
            stderr[j][i] = stderr[i][j];
        }
    }
    if !mean.is_finite()
        || deltas_final
            .iter()
            .chain(cs.iter().flatten())
            .chain(stderr.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err("non-finite basket price or risk".into());
    }
    Ok(BasketCorrelationRiskReport {
        price: mean,
        spot_deltas: deltas_final,
        corr_sensitivities: cs,
        corr_stderr: stderr,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GilesCapriottiMultilevelMcAadSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub volatility: T,
    pub local_vol_skew: T,
    pub maturity: T,
    pub base_steps_m0: usize,
    pub target_rmse_epsilon: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GilesCapriottiMultilevelMcAadReport<T: Real = f64> {
    pub level_mean_corrections: [T; 3],
    pub level_coupled_variances: [T; 3],
    pub level_costs: [T; 3],
    pub optimal_sample_allocations_n_star: [T; 3],
    pub mlmc_telescoping_price: T,
    pub mlmc_telescoping_delta: T,
    pub mlmc_telescoping_vega: T,
    pub telescoping_identity_abs_error: T,
    pub total_mlmc_computational_cost: T,
    pub standard_mc_computational_cost: T,
    pub mlmc_cost_speedup_factor: T,
}
/// Three coupled levels on sixteen deterministic pilot paths. Allocations
/// and costs are continuous estimates for the requested error tolerance.
/// An unrepresentable path length returns an all-NaN report.
pub fn evaluate_giles_capriotti_multilevel_mc_aad<T: Real>(
    s: &GilesCapriottiMultilevelMcAadSpec<T>,
) -> GilesCapriottiMultilevelMcAadReport<T> {
    const Z_PATH: [f64; 16] = [
        -2.153875, -1.534121, -1.150349, -0.864173, -0.616455, -0.395725, -0.192213, -0.062707,
        0.062707, 0.192213, 0.395725, 0.616455, 0.864173, 1.150349, 1.534121, 2.153875,
    ];
    let m0 = s.base_steps_m0.max(2);
    let mut increments = Vec::new();
    let Some(size) = m0
        .checked_mul(7)
        .filter(|&n| increments.try_reserve_exact(n).is_ok())
    else {
        let missing = T::from_f64(f64::NAN);
        return GilesCapriottiMultilevelMcAadReport {
            level_mean_corrections: [missing; 3],
            level_coupled_variances: [missing; 3],
            level_costs: [missing; 3],
            optimal_sample_allocations_n_star: [missing; 3],
            mlmc_telescoping_price: missing,
            mlmc_telescoping_delta: missing,
            mlmc_telescoping_vega: missing,
            telescoping_identity_abs_error: missing,
            total_mlmc_computational_cost: missing,
            standard_mc_computational_cost: missing,
            mlmc_cost_speedup_factor: missing,
        };
    };
    increments.resize(size, T::zero());
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let sig0 = s.volatility.abs().max_val(T::from_f64(1e-8));
    let dsig0 = if s.volatility.val().abs() < 1e-8 {
        0.
    } else {
        s.volatility.val().signum()
    };
    let skew = s.local_vol_skew;
    let m2 = 4 * m0;
    let dt2 = t / T::from_f64(m2 as f64);
    let sdt2 = dt2.sqrt();
    let inv_sqrt_m2 = 1.0 / (m2 as f64).sqrt();
    let dt0 = t / T::from_f64(m0 as f64);
    let dt1 = t / T::from_f64((2 * m0) as f64);
    let spot_safe = if s.spot.val() > 0. {
        s.spot
    } else {
        T::from_f64(1e-8)
    };
    let df = (-s.rate * t).exp();
    let evolve = |dw_steps: &[T], dt_l: T| -> (T, T, T) {
        let mut st = s.spot;
        let mut vega = T::zero();
        for &dw in dw_steps {
            let moneyness = (st / spot_safe).ln();
            let th = moneyness.tanh();
            let shape = T::one() + skew * th;
            let raw_vol = sig0 * shape;
            let (sig_loc, dsig) = if raw_vol.val() >= 1e-4 {
                (
                    raw_vol,
                    shape * dsig0 + sig0 * skew * (T::one() - th * th) * vega / st,
                )
            } else {
                (T::from_f64(1e-4), T::zero())
            };
            let growth = ((s.rate - sig_loc * sig_loc * 0.5) * dt_l + sig_loc * dw).exp();
            vega = growth * (vega + st * (dw - sig_loc * dt_l) * dsig);
            st *= growth;
        }
        let diff = st - s.strike;
        let (positive, ind) = ql_ad::smooth_positive_part(diff, 1e-4);
        let pay = df * positive;
        let d_spot = df * ind * (st / spot_safe);
        let d_vega = df * ind * vega;
        (pay, d_spot, d_vega)
    };
    let mut y_vals = [[T::zero(); 16]; 3];
    let mut p2_vals = [T::zero(); 16];
    let mut delta_sum = T::zero();
    let mut vega_sum = T::zero();
    let (dw2, coarser) = increments.split_at_mut(m2);
    let (dw1, dw0) = coarser.split_at_mut(2 * m0);
    for p in 0..16 {
        for (k, dw) in dw2.iter_mut().enumerate() {
            let idx = (p + 5 * k) % 16;
            let sign = if ((p + k) & 1) == 0 { 1.0 } else { -1.0 };
            let osc = ((k as f64 + 1.0) * (p as f64 + 1.0) * 0.73).sin() * 0.15;
            let z_step = Z_PATH[p] * inv_sqrt_m2 + sign * osc * Z_PATH[idx] * inv_sqrt_m2;
            *dw = sdt2 * T::from_f64(z_step);
        }
        for (dw, pair) in dw1.iter_mut().zip(dw2.as_chunks::<2>().0) {
            *dw = pair[0] + pair[1];
        }
        for (dw, pair) in dw0.iter_mut().zip(dw1.as_chunks::<2>().0) {
            *dw = pair[0] + pair[1];
        }
        let (p0, d0, v0) = evolve(dw0, dt0);
        let (p1, d1, v1) = evolve(dw1, dt1);
        let (p2, d2, v2) = evolve(dw2, dt2);
        y_vals[0][p] = p0;
        y_vals[1][p] = p1 - p0;
        y_vals[2][p] = p2 - p1;
        p2_vals[p] = p2;
        delta_sum += d0 + (d1 - d0) + (d2 - d1);
        vega_sum += v0 + (v1 - v0) + (v2 - v1);
    }
    let inv_p = T::from_f64(1.0 / 16.0);
    let mut means = [T::zero(); 3];
    let mut vars = [T::zero(); 3];
    for l in 0..3 {
        let mut sum = T::zero();
        for value in y_vals[l].iter().take(16) {
            sum += *value;
        }
        means[l] = sum * inv_p;
        let mut ss = T::zero();
        for value in y_vals[l].iter().take(16) {
            let d = *value - means[l];
            ss += d * d;
        }
        vars[l] = (ss * inv_p).max_val(T::zero());
    }
    let mut direct_fine = T::zero();
    for value in p2_vals.iter().take(16) {
        direct_fine += *value;
    }
    direct_fine *= inv_p;
    let mut var_p2 = T::zero();
    for value in p2_vals.iter().take(16) {
        let d = *value - direct_fine;
        var_p2 += d * d;
    }
    var_p2 = (var_p2 * inv_p).max_val(T::zero());
    let costs = [
        T::from_f64(m0 as f64),
        T::from_f64((3 * m0) as f64),
        T::from_f64((6 * m0) as f64),
    ];
    let eps = s.target_rmse_epsilon.max_val(T::from_f64(1e-8));
    let sum_vc =
        (vars[0] * costs[0]).sqrt() + (vars[1] * costs[1]).sqrt() + (vars[2] * costs[2]).sqrt();
    let mut alloc = [T::zero(); 3];
    for i in 0..3 {
        alloc[i] = T::from_f64(2.0) / (eps * eps) * (vars[i] / costs[i]).sqrt() * sum_vc;
    }
    let telesc = means[0] + means[1] + means[2];
    let identity = (telesc - direct_fine).abs();
    let total = alloc[0] * costs[0] + alloc[1] * costs[1] + alloc[2] * costs[2];
    let std_cost = T::from_f64(2.0) / (eps * eps) * var_p2 * T::from_f64((4 * m0) as f64);
    GilesCapriottiMultilevelMcAadReport {
        level_mean_corrections: means,
        level_coupled_variances: vars,
        level_costs: costs,
        optimal_sample_allocations_n_star: alloc,
        mlmc_telescoping_price: telesc,
        mlmc_telescoping_delta: delta_sum * inv_p,
        mlmc_telescoping_vega: vega_sum * inv_p,
        telescoping_identity_abs_error: identity,
        total_mlmc_computational_cost: total,
        standard_mc_computational_cost: std_cost,
        mlmc_cost_speedup_factor: if total.val() == 0. {
            T::zero()
        } else {
            std_cost / total
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanSaddlepointIsStratifiedLhsSpec<T: Real = f64> {
    pub spot: T,
    pub deep_otm_strike: T,
    pub risk_free_rate: T,
    pub volatility: T,
    pub maturity: T,
    pub num_strata: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassermanSaddlepointIsStratifiedLhsReport<T: Real = f64> {
    pub optimal_drift_shift_theta_star: T,
    pub importance_sampled_call_price: T,
    pub analytical_bs_call_price: T,
    pub is_price_abs_error: T,
    pub is_second_moment: T,
    pub naive_mc_second_moment: T,
    pub is_variance_reduction_factor: T,
    pub stratified_lhs_variance_reduction_factor: T,
    pub is_pathwise_delta: T,
    pub is_likelihood_ratio_vega: T,
}
/// Shift the Gaussian proposal to the maximum of payoff times density.
/// The LHS gain is incremental to importance sampling at equal sample cost.
/// Each stratum has probability 1/m under the shifted proposal.
/// If m exceeds the exact integer range of f64, only the LHS gain is missing.
pub fn evaluate_glasserman_saddlepoint_is_and_stratified_lhs_aad<T: Real>(
    s: &GlassermanSaddlepointIsStratifiedLhsSpec<T>,
) -> GlassermanSaddlepointIsStratifiedLhsReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let v = s.volatility.max_val(T::from_f64(1e-8));
    let rt = t.sqrt();
    let a = v * rt;
    let discount = (-s.risk_free_rate * t).exp();
    let k = (s.deep_otm_strike / s.spot) * discount;
    let z0 = k.ln() / a + a * 0.5;
    let bs = s.spot * ((a - z0).norm_cdf() - k * (-z0).norm_cdf());

    // theta (1 - exp(-a (theta-z0))) = a. Divide by a to keep a simple root.
    let lo = z0.val().max(0.);
    let theta = ql_math::brent_solve_ad_analytic(
        |x| {
            let d = x - z0;
            x * d * ql_math::ou_moments::decay_ratio(a * d) - T::one()
        },
        |x| {
            let d = T::from_f64(x) - z0;
            let density = (-a * d).exp();
            (
                d * ql_math::ou_moments::decay_ratio(a * d) + density * x,
                (2. - a.val() * x) * density.val(),
            )
        },
        lo,
        lo + 1. + a.val(),
        0.,
        128,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN));

    let mut lower = z0.max_val(T::from_f64(-10.));
    let upper = (T::from_f64(10.) + a * 2.).max_val(lower + 10.);
    let mut moments = [T::zero(); 5];
    let mut stratum_means_sq = T::zero();
    let distinct = (s.num_strata as u64) <= 1_u64 << f64::MANTISSA_DIGITS;
    let m = if distinct { s.num_strata.max(1) } else { 1 };
    for j in 1..=m {
        let next = if j == m {
            upper
        } else {
            (theta + ql_math::inv_norm_cdf_f64(j as f64 / m as f64)).min_val(upper)
        };
        if next.val() <= lower.val() {
            continue;
        }
        let panels = ((next.val() - lower.val()) / 4.).ceil().clamp(1., 64.) as usize;
        let mut mass = T::zero();
        integrate_panels(lower, next, panels, |z, w| {
            let u = a * (z - z0);
            let payoff = k * u.exp_m1();
            let likelihood = (-theta * (z - theta * 0.5)).exp();
            let density = z.norm_pdf();
            let weight = w * density;
            let price = weight * payoff;
            // Under the proposal, one likelihood factor cancels the density shift.
            let sq = price * payoff;
            mass += price;
            moments[0] += price;
            moments[1] += sq * likelihood;
            moments[2] += sq;
            moments[3] += weight * (payoff + k);
            moments[4] += price * ((z * z - T::one()) / v - rt * z);
        });
        stratum_means_sq += mass * mass;
        if next.val() == upper.val() {
            break;
        }
        lower = next;
    }
    let [price, second, naive, delta, vega] = moments;
    let is_variance = second - price * price;
    // Remove the between-strata variance using the conditional means m * mass.
    let within = second - stratum_means_sq * m as f64;
    let value = price * s.spot;
    GlassermanSaddlepointIsStratifiedLhsReport {
        optimal_drift_shift_theta_star: theta,
        importance_sampled_call_price: value,
        analytical_bs_call_price: bs,
        is_price_abs_error: (value - bs).abs(),
        is_second_moment: second * s.spot * s.spot,
        naive_mc_second_moment: naive * s.spot * s.spot,
        is_variance_reduction_factor: (naive - price * price) / is_variance,
        stratified_lhs_variance_reduction_factor: if distinct {
            is_variance / within
        } else {
            T::from_f64(f64::NAN)
        },
        is_pathwise_delta: delta,
        is_likelihood_ratio_vega: vega * s.spot,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FournieLasryLionsMalliavinBelSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
    pub localization_bandwidth: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FournieLasryLionsMalliavinBelReport<T: Real = f64> {
    pub call_malliavin_delta: T,
    pub call_malliavin_gamma: T,
    pub call_malliavin_vega: T,
    pub call_analytic_delta: T,
    pub call_analytic_gamma: T,
    pub call_analytic_vega: T,
    pub digital_malliavin_delta: T,
    pub digital_malliavin_gamma: T,
    pub digital_analytic_delta: T,
    pub localization_variance_reduction_ratio: T,
}
// Divide both squared estimators by the squared terminal growth. This tilts
// the normal by 2σ√T. In the upper tail also factor out the density at the
// exercise boundary and integrate in units of its decay length.
fn bel_variance_ratio<T: Real>(
    s: &FournieLasryLionsMalliavinBelSpec<T>,
    carry: T,
    vs: T,
    d1: T,
    d2: T,
) -> T {
    let edge = -d2 - vs * 2.;
    let shift = edge.max_val(T::zero());
    let rate = shift.max_val(T::one());
    let base = edge.min_val(T::zero());
    let mean = d1.norm_cdf();
    let complement = (-d1).norm_cdf();
    // Below the strike both estimators are zero but the centered square
    // still contributes. Mills' ratio removes the small common tail density.
    let mut unlocalized = (-d2).norm_cdf()
        * if edge.val() > 0. {
            let mills = ql_math::normal_mills_ratio_ad(-d1);
            d2.norm_pdf() * mills * mills
        } else {
            mean * mean * (-(vs * vs)).exp() * std::f64::consts::TAU.sqrt()
        };
    let mut localized = unlocalized;
    let bandwidth = s.localization_bandwidth.abs();
    let mut lo = base.max_val(T::from_f64(-10.));
    let end = T::from_f64(if rate.val() > 1. { 48. } else { 10. });
    for cut in [8., 40., f64::INFINITY] {
        let hi = if cut.is_finite() {
            let at_strike = ql_math::scaled_math::mul_ratio(bandwidth * cut, s.spot, s.strike);
            (base + (vs * at_strike).ln_1p() / vs * rate).min_val(end)
        } else {
            end
        };
        if hi.val() <= lo.val() {
            continue;
        }
        let panels = ((hi.val() - lo.val()) / 3.).ceil() as usize;
        integrate_panels(lo, hi, panels, |x, w| {
            let y = x / rate;
            let z = shift + y + vs * 2.;
            let weight = w / rate * (-y * (shift + y * 0.5)).exp();
            let log_growth = vs * (z - vs * 0.5);
            let inv = (-log_growth).exp();
            let distance = y - base;
            let payoff = distance * ql_math::ou_moments::decay_ratio(vs * distance);
            let raw = payoff * z;
            let adjusted_growth = if d1.val() > 0. {
                -(-log_growth).exp_m1() + complement * inv
            } else {
                T::one() - mean * inv
            };
            let u = if bandwidth.val() > 0. {
                payoff * (log_growth + carry).exp() / bandwidth
            } else {
                T::from_f64(f64::INFINITY)
            };
            let tail = (-u).exp();
            let local = if tail.val() == 0. {
                adjusted_growth
            } else {
                adjusted_growth + (raw + u - T::one()) * tail
            };
            let centered = raw - mean * inv;
            unlocalized += weight * centered * centered;
            localized += weight * local * local;
        });
        if hi.val() == end.val() {
            break;
        }
        lo = hi;
    }
    unlocalized / localized
}

/// Gaussian integration by parts evaluates the BEL scores for a lognormal
/// call and a cash digital. The first call score integrates exactly to
/// exp(−qT) Φ(d1). At zero time or volatility, call risk follows
/// Black's intrinsic convention. ATM digital Greeks and deterministic
/// variance ratios are undefined.
pub fn evaluate_fournie_lasry_lions_malliavin_bel_greeks<T: Real>(
    s: &FournieLasryLionsMalliavinBelSpec<T>,
) -> FournieLasryLionsMalliavinBelReport<T> {
    let t = s.expiry.max_val(T::zero());
    let rt = t.sqrt();
    let vs = s.vol.max_val(T::zero()) * rt;
    let st = s.spot;
    let carry = (s.rate - s.div_yield) * t;
    let df_q = (-s.div_yield * t).exp();
    if vs.val() == 0. {
        let forward = st.val() * carry.val().exp();
        let atm = forward == s.strike.val();
        let missing = T::from_f64(f64::NAN);
        let delta = if atm {
            df_q * 0.5
        } else if forward > s.strike.val() {
            df_q
        } else {
            T::zero()
        };
        let gamma = if atm && t.val() > 0. {
            missing
        } else {
            T::zero()
        };
        let vega = if atm && t.val() > 0. {
            st * df_q * rt * ql_math::norm_pdf(0.)
        } else {
            T::zero()
        };
        let digital = if atm { missing } else { T::zero() };
        return FournieLasryLionsMalliavinBelReport {
            call_malliavin_delta: delta,
            call_malliavin_gamma: gamma,
            call_malliavin_vega: vega,
            call_analytic_delta: delta,
            call_analytic_gamma: gamma,
            call_analytic_vega: vega,
            digital_malliavin_delta: digital,
            digital_malliavin_gamma: digital,
            digital_analytic_delta: digital,
            localization_variance_reduction_ratio: missing,
        };
    }
    let log_m = ql_math::scaled_math::forward_log_ratio(st, s.strike, carry) / vs;
    let d1 = log_m + vs * 0.5;
    let d2 = log_m - vs * 0.5;
    let df_r = (-s.rate * t).exp();
    let call_delta = df_q * d1.norm_cdf();
    let density = df_r * d2.norm_pdf();
    let dig_delta = density / vs / st;
    // At k = -d2, the integrals of z and z² - 1 above k are φ(k) and
    // k φ(k). The call's second score leaves only its strike boundary.
    let boundary = ql_math::scaled_math::mul_ratio(density, s.strike, st);
    let pdf_d1 = df_q * d1.norm_pdf();
    FournieLasryLionsMalliavinBelReport {
        call_malliavin_delta: call_delta,
        call_malliavin_gamma: boundary / vs / st,
        call_malliavin_vega: s.strike * density * rt,
        call_analytic_delta: call_delta,
        call_analytic_gamma: pdf_d1 / vs / st,
        call_analytic_vega: st * pdf_d1 * rt,
        digital_malliavin_delta: dig_delta,
        digital_malliavin_gamma: -dig_delta * (d1 / vs) / st,
        digital_analytic_delta: pdf_d1 / vs / s.strike,
        localization_variance_reduction_ratio: bel_variance_ratio(s, carry, vs, d1, d2),
    }
}

/// Typed adapters for callers that need matchable failures without changing
/// the established textual compatibility APIs.
pub fn cholesky_lower_generic_typed<T: Real>(c: &[Vec<T>]) -> Result<Vec<Vec<T>>, DmlError> {
    cholesky_lower_generic(c).map_err(DmlError::InvalidInput)
}

pub fn cholesky_lower_typed(c: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, DmlError> {
    cholesky_lower(c).map_err(DmlError::InvalidInput)
}

pub fn cholesky_adjoint_typed(
    c: &[Vec<f64>],
    inbar: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, DmlError> {
    cholesky_adjoint(c, inbar).map_err(DmlError::InvalidInput)
}

pub fn cholesky_corr_cega_adjoint_typed(
    c: &[Vec<f64>],
    l_bar: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, DmlError> {
    cholesky_corr_cega_adjoint(c, l_bar).map_err(DmlError::InvalidInput)
}

#[allow(clippy::too_many_arguments)]
pub fn price_correlated_basket_call_aad_typed(
    spots: &[f64],
    vols: &[f64],
    weights: &[f64],
    corr: &[Vec<f64>],
    rate: f64,
    expiry: f64,
    strike: f64,
    n_paths: usize,
    n_bins: usize,
    smoothing_eps: f64,
    seed: u64,
) -> Result<BasketCorrelationRiskReport, DmlError> {
    price_correlated_basket_call_aad(
        spots,
        vols,
        weights,
        corr,
        rate,
        expiry,
        strike,
        n_paths,
        n_bins,
        smoothing_eps,
        seed,
    )
    .map_err(DmlError::InvalidInput)
}
