//! Weighted least-squares fit for FMM and the one- and two-factor Cheyette models.
//! Instrument grouping, physical parameter bounds and initial guesses remain model-specific.

use crate::sv_cheyette::{Jet1, displaced_black_option};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, ScaledJetCoeff};
use ql_math::{MathError, levenberg_marquardt, scaled_math::mul_ratio};

pub(crate) fn bachelier_cash<T: Real>(
    notional: T,
    float_leg: T,
    annuity: T,
    strike: T,
    vol: T,
    expiry: f64,
    payer: bool,
) -> Option<T> {
    if !annuity.all_lanes_finite() || annuity.val() <= 0. {
        return None;
    }
    bachelier_forward_cash(
        notional,
        float_leg / annuity,
        annuity,
        strike,
        vol,
        expiry,
        payer,
    )
}

pub(crate) fn bachelier_forward_cash<T: Real>(
    notional: T,
    forward: T,
    annuity: T,
    strike: T,
    vol: T,
    expiry: f64,
    payer: bool,
) -> Option<T> {
    if !notional.all_lanes_finite()
        || notional.val() <= 0.
        || !annuity.all_lanes_finite()
        || annuity.val() <= 0.
        || !forward.all_lanes_finite()
    {
        return None;
    }
    // Let the normal tail kernel apply the cash multiplier before rounding.
    let pv = |df| ql_vol::bachelier_price(forward, strike, vol, T::from_f64(expiry), df, payer);
    let scale = notional.val() * annuity.val();
    let width = vol.val() * expiry.sqrt();
    let price = if scale.is_normal() {
        pv(notional * annuity)
    } else if scale.is_infinite()
        && width.is_normal()
        && (forward.val() - strike.val()).abs() >= 8. * width
    {
        // Even the larger factor alone can round the tail to zero.
        displaced_black_option(
            forward,
            strike,
            vol * expiry.sqrt(),
            T::zero(),
            payer,
            [notional, annuity],
        )
    } else if (notional.val() < annuity.val()) == scale.is_infinite() {
        // Start with the larger factor on overflow and the smaller on underflow.
        pv(annuity) * notional
    } else {
        pv(notional) * annuity
    };
    price.all_lanes_finite().then_some(price)
}

pub(crate) struct Calibration<T, E> {
    market: Vec<T>,
    weights: Vec<f64>,
    fit_weights: Vec<f64>,
    failure: fn(String) -> E,
}

pub(crate) struct Fit {
    pub(crate) theta: Vec<f64>,
    jac: DMatrix<f64>,
    inv_h: DMatrix<f64>,
    pub(crate) condition_number: f64,
    pub(crate) sensitivity: IftSystemSensitivity,
    max_scaled_error: f64,
}

struct Evaluation {
    residual: DVector<f64>,
    jac: DMatrix<f64>,
    hessian: DMatrix<f64>,
}

impl Evaluation {
    fn cost(&self) -> f64 {
        self.residual.iter().map(|r| r * r).sum()
    }

    fn gradient_norm(&self) -> f64 {
        let grad = self.jac.transpose() * &self.residual;
        let mut acc = 0.0;
        for a in 0..grad.len() {
            let g = grad[a] / self.jac.column(a).norm().max(1e-30);
            acc += g * g;
        }
        acc.sqrt()
    }
}

// A common direction can affect several instruments with opposite signs.
fn add_directions<T: Real>(
    theta: &mut [T],
    rhs: &[T],
    jac: &DMatrix<f64>,
    sign: f64,
    overlap: bool,
) {
    let shifts: Vec<_> = rhs
        .iter()
        .enumerate()
        .filter(|(_, x)| x.has_nonzero_derivative_lanes())
        .map(|(i, &x)| (i, x - x.val()))
        .collect();
    let mut terms = Vec::new();
    for (a, v) in theta.iter_mut().enumerate() {
        terms.clear();
        let mut correction = T::zero();
        for &(i, dx) in &shifts {
            let w = sign * jac[(a, i)];
            if w == 0. {
                continue;
            }
            if overlap {
                terms.push((ScaledJetCoeff::from_f64(w), [dx]));
            } else {
                correction += dx * w;
            }
        }
        *v += if overlap {
            T::sum_products(&terms)
        } else {
            correction
        };
    }
}

const PRICE_LANES: usize = 4;
pub(crate) type PriceJet = Jet1<Dual2<PRICE_LANES>>;

// When only quote prices move, the fitted parameters are the sole live
// inputs to the model. Record each price and its tangent as local jets
// instead of retaining the entire pricing graph in a wide Hessian sweep.
fn record_prices<T: Real, E>(
    theta: &[T],
    active: Option<usize>,
    price: &impl Fn(&[PriceJet]) -> Result<Vec<PriceJet>, E>,
) -> Result<Vec<Jet1<T>>, E> {
    // Every pair of half-width blocks supplies one mixed Hessian block.
    // The first appearance of each block also supplies its diagonal and gradient.
    const WIDTH: usize = PRICE_LANES / 2;
    let mut result = Vec::new();
    let mut inputs = Vec::with_capacity(PRICE_LANES);
    let mut seeds = Vec::with_capacity(theta.len());
    for b in 1..theta.len().div_ceil(WIDTH).max(2) {
        for a in 0..b {
            inputs.clear();
            seeds.clear();
            for (i, &p) in theta.iter().enumerate() {
                let v = if i / WIDTH == a || i / WIDTH == b {
                    inputs.push(p);
                    Dual2::variable(p.val(), inputs.len() - 1)
                } else {
                    Dual2::from_value(p.val())
                };
                seeds.push(if active == Some(i) {
                    PriceJet::variable(v)
                } else {
                    PriceJet::constant(v)
                });
            }
            let diagonal = |i| if i < WIDTH { b == 1 } else { a == 0 };
            let coefficient = |keep, x| {
                if keep {
                    ScaledJetCoeff::from_f64(x)
                } else {
                    ScaledJetCoeff::ZERO
                }
            };
            let lift = |x: Dual2<PRICE_LANES>| {
                T::lift_jet2_fn(
                    &inputs,
                    if b == 1 { x.val } else { 0. },
                    |i| coefficient(diagonal(i), x.d1[i]),
                    |i, j| coefficient(diagonal(i) || i / WIDTH != j / WIDTH, x.d2[i][j]),
                )
            };
            for (i, q) in price(&seeds)?.into_iter().enumerate() {
                let tile = Jet1 {
                    v: lift(q.v),
                    dv: if active.is_some() {
                        lift(q.dv)
                    } else {
                        T::zero()
                    },
                };
                if b == 1 {
                    result.push(tile);
                } else {
                    result[i] += tile;
                }
            }
        }
    }
    Ok(result)
}

impl<T: Real, E> Calibration<T, E> {
    pub(crate) fn new(quotes: impl Iterator<Item = (T, f64)>, failure: fn(String) -> E) -> Self {
        let (market, weights): (Vec<_>, Vec<_>) = quotes.unzip();
        // A common rescaling of the weighted equations preserves their stationary
        // point. Keep the Hessian and its squared row norms in range, including
        // in the live IFT pass. Diagnostics retain the original cash units.
        let weight_scale = weights.iter().copied().fold(0., f64::max);
        let unit = market
            .iter()
            .zip(&weights)
            .map(|(v, &w)| mul_ratio(v.val().abs(), w, weight_scale))
            .fold(0., f64::max);
        let fit_weights = if unit > 0. && !(1e-6..=2_f64.powi(200)).contains(&unit) {
            // Inverse notional weights can underflow on their own even for
            // quotes with identical weighted exposure. Combine the two scales.
            let scale = ScaledJetCoeff::from_f64(weight_scale) * unit.max(f64::MIN_POSITIVE);
            weights
                .iter()
                .map(|&w| (ScaledJetCoeff::from_f64(w) / scale).to_f64())
                .collect()
        } else {
            weights.iter().map(|w| w / weight_scale).collect()
        };
        Self {
            market,
            weights,
            fit_weights,
            failure,
        }
    }

    fn relative_weight(&self, i: usize) -> f64 {
        self.fit_weights[i]
    }

    fn jacobian(
        &self,
        theta: &[f64],
        price: &impl Fn(&[Dual<8>]) -> Result<Vec<Dual<8>>, E>,
    ) -> Result<(DVector<f64>, DMatrix<f64>), E> {
        let m = self.market.len();
        let p = theta.len();
        let mut residual = DVector::zeros(m);
        let mut jac = DMatrix::zeros(m, p);
        let mut params: Vec<_> = theta.iter().copied().map(Dual::<8>::from_value).collect();
        for start in (0..p).step_by(8) {
            let count = (p - start).min(8);
            for c in 0..count {
                params[start + c] = Dual::variable(theta[start + c], c);
            }
            for (i, pv) in price(&params)?.iter().enumerate() {
                if start == 0 {
                    residual[i] = self.relative_weight(i) * (pv.val - self.market[i].val());
                }
                for c in 0..count {
                    jac[(i, start + c)] = self.relative_weight(i) * pv.d[c];
                }
            }
            for c in 0..count {
                params[start + c] = Dual::from_value(theta[start + c]);
            }
        }
        Ok((residual, jac))
    }

    pub(crate) fn solve(
        &self,
        initial: Vec<f64>,
        price: impl Fn(&[Dual<8>]) -> Result<Vec<Dual<8>>, E>,
        tol: f64,
        max_iter: usize,
    ) -> Result<DVector<f64>, MathError> {
        let m = self.market.len();
        levenberg_marquardt(
            DVector::from_vec(initial),
            |u| {
                self.jacobian(u.as_slice(), &price).unwrap_or_else(|_| {
                    // Invalid trial points must be rejected by the LM solver.
                    (
                        DVector::from_element(m, f64::NAN),
                        DMatrix::zeros(m, u.len()),
                    )
                })
            },
            tol,
            max_iter,
        )
    }

    fn second_order<const N: usize>(
        &self,
        theta: &[f64],
        price: &impl Fn(&[Dual2<N>]) -> Result<Vec<Dual2<N>>, E>,
    ) -> Result<Evaluation, E> {
        let m = self.market.len();
        let p = theta.len();
        let mut residual = DVector::zeros(m);
        let mut jac = DMatrix::zeros(m, p);
        let mut hessian = DMatrix::zeros(p, p);
        let mut params: Vec<_> = theta.iter().copied().map(Dual2::from_value).collect();
        // One evaluation when all parameters fit in N lanes. Otherwise seed
        // pairs of half-width blocks and visit only the upper triangle.
        let width = if p <= N { N } else { N / 2 };
        for a in (0..p).step_by(width) {
            let a_end = (a + width).min(p);
            for j in a..a_end {
                params[j] = Dual2::variable(theta[j], j - a);
            }
            for b in (a..p).step_by(width) {
                let b_end = (b + width).min(p);
                let offset = if a == b { 0 } else { width };
                for k in b..b_end {
                    params[k] = Dual2::variable(theta[k], offset + (k - b));
                }
                // Accumulate J'J + sum_i r_i H_i in quote order with one
                // p-by-p Hessian, regardless of the number of quotes.
                for (i, pv) in price(&params)?.iter().enumerate() {
                    let w = self.relative_weight(i);
                    if b == 0 {
                        residual[i] = w * (pv.val - self.market[i].val());
                    }
                    for j in a..a_end {
                        if a == b {
                            jac[(i, j)] = w * pv.d1[j - a];
                        }
                        for k in b.max(j)..b_end {
                            let lane = offset + (k - b);
                            hessian[(j, k)] += jac[(i, j)] * (w * pv.d1[lane])
                                + residual[i] * (w * pv.d2[j - a][lane]);
                        }
                    }
                }
                if a != b {
                    for k in b..b_end {
                        params[k] = Dual2::from_value(theta[k]);
                    }
                }
            }
            for j in a..a_end {
                params[j] = Dual2::from_value(theta[j]);
                for k in j + 1..p {
                    hessian[(k, j)] = hessian[(j, k)];
                }
            }
        }
        Ok(Evaluation {
            residual,
            jac,
            hessian,
        })
    }

    /// Refine physical parameters before differentiating the stationary point.
    pub(crate) fn polish<const N: usize>(
        &self,
        mut theta: Vec<f64>,
        tol: f64,
        feasible: impl Fn(&[f64]) -> bool,
        price: impl Fn(&[Dual<8>]) -> Result<Vec<Dual<8>>, E>,
        price2: impl Fn(&[Dual2<N>]) -> Result<Vec<Dual2<N>>, E>,
    ) -> Result<Fit, E> {
        let m = self.market.len();
        let mkt_norm = (0..m)
            .map(|i| self.relative_weight(i) * self.market[i].val())
            .fold(0., f64::hypot)
            .max(1e-12);
        // Stop at quote precision only when the residual itself is that small.
        // A small gradient alone can still mask a useful Newton correction.
        let precision = 8. * f64::EPSILON * mkt_norm;
        let gauss_newton = |th: &[f64]| {
            let (residual, jac) = self.jacobian(th, &price)?;
            let hessian = jac.transpose() * &jac;
            Ok(Evaluation {
                residual,
                jac,
                hessian,
            })
        };
        let gn = polish_stage(
            &mut theta,
            &feasible,
            precision,
            None,
            &gauss_newton,
            gauss_newton,
        )?;
        // At an exact fit the residual-weighted Hessian term is identically zero.
        let eval = if gn.residual.iter().all(|&x| x == 0.) {
            gn
        } else {
            polish_stage(
                &mut theta,
                &feasible,
                precision,
                Some(tol),
                &gauss_newton,
                |th| self.second_order(th, &price2),
            )?
        };
        let (inv_h, condition_number) = self.inverse(&eval.hessian)?;
        // A nonsingular stationary point can be a maximum or a saddle.
        if eval.hessian.clone().cholesky().is_none() {
            return Err((self.failure)(
                "calibration Hessian is not positive definite".into(),
            ));
        }

        // Reject non-stationary and boundary-clamped solutions before lifting sensitivities.
        let p = theta.len();
        let cost = eval.cost();
        let r_norm = cost.sqrt();
        let stat_tol = (tol * 1e4).clamp(1e-6, 1e-4);
        if r_norm > 1e-9 * mkt_norm {
            for a in 0..p {
                let mut col_sq = 0.0;
                let mut grad = 0.0;
                for i in 0..m {
                    let j = eval.jac[(i, a)];
                    col_sq += j * j;
                    grad += j * eval.residual[i];
                }
                let col_norm = col_sq.sqrt();
                if !col_norm.is_finite() || col_norm <= 1e-30 {
                    return Err((self.failure)(
                        "unidentifiable parameter in calibration".into(),
                    ));
                }
                let g = grad.abs() / (col_norm * r_norm);
                if !g.is_finite() || g > stat_tol {
                    return Err((self.failure)(
                        "calibration did not reach a physical stationary point".into(),
                    ));
                }
            }
        }
        // Row-equilibrate the Hessian and quote derivatives together for JVP/VJP.
        let mut h_eq = Vec::with_capacity(p * p);
        let mut jq_eq = Vec::with_capacity(p * m);
        for a in 0..p {
            let scale = eval.hessian[(a, a)].abs().sqrt().max(1e-30);
            h_eq.extend((0..p).map(|b| eval.hessian[(a, b)] / scale));
            jq_eq.extend(
                (0..m).map(|i| mul_ratio(-self.relative_weight(i), eval.jac[(i, a)], scale)),
            );
        }
        let sensitivity = IftSystemSensitivity::from_matrices(&h_eq, p, p, &jq_eq, m);
        Ok(Fit {
            theta,
            jac: eval.jac,
            inv_h,
            condition_number,
            sensitivity,
            max_scaled_error: eval
                .residual
                .iter()
                .map(|r| r.abs())
                .fold(0.0_f64, f64::max),
        })
    }

    fn inverse(&self, mat: &DMatrix<f64>) -> Result<(DMatrix<f64>, f64), E> {
        svd_guarded_inverse(mat).map_err(|e| (self.failure)(e.into()))
    }

    /// Report in the caller's original weight units. Scale the norm before
    /// squaring to avoid overflow for representable cash residuals.
    pub(crate) fn diagnostics(&self, prices: &[T]) -> Result<(Vec<T>, f64, f64), E> {
        let residuals: Vec<_> = prices
            .iter()
            .enumerate()
            .map(|(i, &price)| (price - self.market[i]) * self.weights[i])
            .collect();
        if residuals.iter().any(|r| !r.all_lanes_finite()) {
            return Err((self.failure)(
                "non-finite weighted calibration residual".into(),
            ));
        }
        let max_abs = residuals.iter().map(|r| r.val().abs()).fold(0., f64::max);
        let rmse = if max_abs > 0. {
            let ss: f64 = residuals.iter().map(|r| (r.val() / max_abs).powi(2)).sum();
            max_abs * (ss / residuals.len() as f64).sqrt()
        } else {
            0.
        };
        Ok((residuals, rmse, max_abs))
    }

    fn residuals(&self, prices: &[T]) -> Vec<T> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - self.market[i]) * self.relative_weight(i))
            .collect()
    }

    /// Differentiate the square pricing equations or, for least squares, the
    /// optimality equations J' r. Both factors in J' r must carry live AD lanes.
    pub(crate) fn lift(
        &self,
        fit: &Fit,
        live_non_market_inputs: bool,
        price: impl Fn(&[T]) -> Result<Vec<T>, E>,
        price_jet: impl Fn(&[Jet1<T>]) -> Result<Vec<Jet1<T>>, E>,
        local: impl Fn(&[PriceJet]) -> Result<Vec<PriceJet>, E>,
    ) -> Result<Vec<T>, E> {
        let mut theta: Vec<_> = fit.theta.iter().copied().map(T::from_f64).collect();
        // Independent quote lanes need no compensation against one another.
        // On a reverse tape the mask conservatively treats live quotes as shared.
        let mut lanes = 0;
        let overlap = self.market.iter().any(|q| {
            let mask = q.nonzero_derivative_lane_mask();
            let shared = mask & lanes != 0;
            lanes |= mask;
            shared
        });
        let mut passes = T::derivative_order().max(1);
        if !live_non_market_inputs {
            if lanes == 0 {
                return Ok(theta);
            }
            // The converged quote Jacobian gives the first pass, even for
            // an inexact least-squares fit. Fall back to the scaled equations
            // when a derivative per unit cash is unrepresentable.
            let jq = fit.sensitivity.jacobian_dtheta_dq();
            if jq.iter().all(|v| v.is_finite()) {
                add_directions(&mut theta, &self.market, &jq, 1., overlap);
                passes -= 1;
                if passes == 0 {
                    return self.checked_theta(theta);
                }
            }
        }
        let p = theta.len();
        let compact = !live_non_market_inputs
            && overlap
            && self.market.iter().any(|q| q.shares_recorded_node(q));
        let square = self.market.len() == p
            && fit.max_scaled_error
                <= 1e-7
                    * (1.0
                        + self
                            .market
                            .iter()
                            .zip(&self.fit_weights)
                            .map(|(v, w)| v.val().abs() * w)
                            .fold(0.0_f64, f64::max));
        let inv = if square {
            &self.inverse(&fit.jac)?.0
        } else {
            &fit.inv_h
        };
        for _ in 0..passes {
            let rhs = if square {
                let prices = if compact {
                    record_prices(&theta, None, &local)?
                        .into_iter()
                        .map(|q| q.v)
                        .collect()
                } else {
                    price(&theta)?
                };
                self.residuals(&prices)
            } else {
                let mut gradient = Vec::with_capacity(p);
                let mut jets: Vec<_> = theta.iter().copied().map(Jet1::constant).collect();
                let mut terms = Vec::new();
                for a in 0..p {
                    let prices = if compact {
                        record_prices(&theta, Some(a), &local)?
                    } else {
                        jets[a] = Jet1::variable(theta[a]);
                        let result = price_jet(&jets)?;
                        jets[a] = Jet1::constant(theta[a]);
                        result
                    };
                    terms.clear();
                    let mut acc = T::zero();
                    for (i, pv) in prices.iter().enumerate() {
                        let w = self.relative_weight(i);
                        if overlap {
                            // Subtracting the quote first can erase the model
                            // risk before two opposing quote shifts cancel.
                            let w2 = ScaledJetCoeff::from_f64(w) * w;
                            terms.push((w2, [pv.dv, pv.v]));
                            terms.push((-w2, [pv.dv, self.market[i]]));
                        } else {
                            acc += (pv.dv * w) * ((pv.v - self.market[i]) * w);
                        }
                    }
                    gradient.push(if overlap {
                        T::sum_products(&terms)
                    } else {
                        acc
                    });
                }
                gradient
            };
            add_directions(&mut theta, &rhs, inv, -1., overlap);
        }
        self.checked_theta(theta)
    }

    fn checked_theta(&self, theta: Vec<T>) -> Result<Vec<T>, E> {
        if theta.iter().any(|v| !v.all_lanes_finite()) {
            return Err((self.failure)(
                "non-finite lifted parameter in IFT calibration".into(),
            ));
        }
        Ok(theta)
    }
}

/// Gauss-Newton reduces the weighted cost. Full Newton then drives the
/// stationarity residual to zero even with a nonzero least-squares residual.
fn polish_stage<E>(
    theta: &mut Vec<f64>,
    feasible: &impl Fn(&[f64]) -> bool,
    precision: f64,
    newton_tolerance: Option<f64>,
    trial: &impl Fn(&[f64]) -> Result<Evaluation, E>,
    evaluate: impl Fn(&[f64]) -> Result<Evaluation, E>,
) -> Result<Evaluation, E> {
    let newton = newton_tolerance.is_some();
    let (iterations, trials, step_tol) = if newton {
        (6, 4, 1e-14)
    } else {
        (12, 6, 1e-15)
    };
    let mut current = evaluate(theta)?;
    'iteration: for _ in 0..iterations {
        let cost = current.cost();
        let g = current.gradient_norm();
        let residual = cost.sqrt();
        // For noisy fits require both quote precision and the requested
        // orthogonality of the residual to the price Jacobian.
        let gradient_tol = match newton_tolerance {
            Some(tol) => precision.min(tol * residual),
            None => 1e-14 * (1. + residual),
        };
        if residual <= precision || g <= gradient_tol {
            break;
        }
        let Ok((inverse, _)) = svd_guarded_inverse(&current.hessian) else {
            break;
        };
        let step = -inverse * (current.jac.transpose() * &current.residual);
        if step.norm() <= step_tol * (1.0 + DVector::from_column_slice(theta).norm()) {
            break;
        }
        let mut alpha = 1.0;
        for _ in 0..trials {
            let cand: Vec<_> = theta
                .iter()
                .enumerate()
                .map(|(i, &v)| v + alpha * step[i])
                .collect();
            if feasible(&cand)
                && let Ok(next) = trial(&cand)
            {
                let next_cost = next.cost();
                let accept = if newton {
                    next.gradient_norm() < g && next_cost <= cost * (1.0 + 1e-8) + 1e-24
                } else {
                    next_cost < cost
                        || (next_cost <= cost * (1.0 + 1e-10) + 1e-28 && next.gradient_norm() < g)
                };
                if accept {
                    // Price derivatives suffice to screen a trial. Form the
                    // full Newton Hessian only for an accepted step.
                    current = if newton {
                        let Ok(full) = evaluate(&cand) else {
                            alpha *= 0.5;
                            continue;
                        };
                        full
                    } else {
                        next
                    };
                    *theta = cand;
                    continue 'iteration;
                }
            }
            alpha *= 0.5;
        }
        break;
    }
    Ok(current)
}

/// Equilibrated SVD-guarded matrix inverse returning `(A^{-1}, cond_number)` using
/// diagonal scaling (`A = D_r * A_tilde * D_c`) so multi-scale parameter Jacobians
/// (e.g., `sigma ~ 1e-2` alongside `skew_b ~ 1e1`) maintain O(1) column/row norms.
fn svd_guarded_inverse(mat: &DMatrix<f64>) -> Result<(DMatrix<f64>, f64), &'static str> {
    let n = mat.nrows();
    if n == 0 || mat.ncols() != n || mat.iter().any(|v| !v.is_finite()) {
        return Err("invalid or non-finite IFT Jacobian matrix");
    }
    let mut row_scale = vec![1.0; n];
    let mut col_scale = vec![1.0; n];
    let mut scaled = mat.clone();

    let is_sym = (0..n).all(|i| {
        (i + 1..n).all(|j| {
            (mat[(i, j)] - mat[(j, i)]).abs()
                <= 1e-10 * (mat[(i, j)].abs() + mat[(j, i)].abs() + 1e-30)
        })
    });
    if is_sym {
        let max_entry = mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_entry.is_finite() || max_entry <= 1e-30 {
            return Err("singular or ill-conditioned calibration optimality Jacobian");
        }
        for i in 0..n {
            let rn = mat.row(i).norm();
            if !rn.is_finite() || rn <= 1e-24 * max_entry {
                return Err("singular or ill-conditioned calibration optimality Jacobian");
            }
            let d = mat[(i, i)].abs().sqrt();
            let s = if d > 1e-30 && d.is_finite() {
                d
            } else {
                rn.sqrt().max(1e-30)
            };
            row_scale[i] = s;
            col_scale[i] = s;
        }
        for i in 0..n {
            for j in 0..n {
                scaled[(i, j)] = mat[(i, j)] / (row_scale[i] * col_scale[j]);
            }
        }
    } else {
        // Ruiz row/column equilibration: 4 passes normalize every row and column norm to 1.
        for _ in 0..4 {
            for i in 0..n {
                let rn = scaled.row(i).norm();
                if rn > 1e-30 && rn.is_finite() {
                    row_scale[i] *= rn;
                    for j in 0..n {
                        scaled[(i, j)] /= rn;
                    }
                }
            }
            for j in 0..n {
                let cn = scaled.column(j).norm();
                if cn > 1e-30 && cn.is_finite() {
                    col_scale[j] *= cn;
                    for i in 0..n {
                        scaled[(i, j)] /= cn;
                    }
                }
            }
        }
    }

    let svd = scaled.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    if !s_max.is_finite() || s_max <= 1e-18 {
        return Err("singular calibration optimality Jacobian");
    }
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tol = 1e-12 * s_max;
    if !s_min.is_finite() || s_min <= tol {
        return Err("singular or ill-conditioned calibration optimality Jacobian");
    }
    let cond = s_max / s_min;
    let inv_scaled = svd
        .pseudo_inverse(tol)
        .map_err(|_| "SVD pseudo-inverse failed in IFT")?;
    let mut inv = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            inv[(i, j)] = inv_scaled[(i, j)] / (col_scale[i] * row_scale[j]);
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err("non-finite SVD inverse in IFT");
    }
    Ok((inv, cond))
}
