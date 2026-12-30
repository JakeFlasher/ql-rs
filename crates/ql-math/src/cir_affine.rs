//! Integrated square-root (CIR) affine transform under a constant unit killing rate.

use crate::ou_moments::log_ratio;
use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff as Wide};
use thiserror::Error;

/// `B'=1−κB−σ²B²/2`, `B(0)=0`. The CIR log survival from state `x`
/// is `−x b−κθ integral`; the maturity hazard is `x b_prime+κθ b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CirRiccati<T = f64> {
    pub b: T,
    /// Integral of `B` from zero to the elapsed time.
    pub integral: T,
    pub b_prime: T,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CirRiccatiError {
    #[error("CIR speed, volatility and elapsed time must be finite and nonnegative")]
    InvalidInput,
    #[error("CIR coefficient or derivative outside representable range")]
    Unrepresentable,
}

// Dimensionless coefficients in the independent coordinates (a, v) =
// (κ L, σ² L²/2). Near the origin use the regular Riccati power series,
// not derivatives of sqrt(κ²+2σ²) at its conical singularity.
fn short<T: Real>(a: T, v: T, steps: usize) -> [T; 3] {
    let h = 2.0_f64.powi(-(steps as i32));
    let (ah, vh2) = (a * h, v * (h * h));
    let mut coeff = [T::zero(); 20];
    coeff[1] = T::one();
    for n in 1..coeff.len() - 1 {
        let mut square = T::zero();
        for j in 1..n {
            square += coeff[j] * coeff[n - j];
        }
        coeff[n + 1] = -(ah * coeff[n] + vh2 * square) / (n + 1) as f64;
    }
    let (mut b, mut i) = (T::zero(), T::zero());
    for (n, &c) in coeff.iter().enumerate().skip(1).rev() {
        b += c;
        i += c / (n + 1) as f64;
    }
    b = b * h;
    i = i * (h * h);
    // Exact Riccati semigroup at equal half-steps.
    let mut d = T::one() - b * (a + v * b);
    for _ in 0..steps {
        let b2 = b * b;
        let u = v * b2;
        let ratio = d / (T::one() + u);
        i = i * 2.0 + b2 * log_ratio(u);
        b += ratio * b;
        d = ratio * ratio;
    }
    [b, i, -(a + v * i * 2.0)]
}

// L = 1/max(κ,σ), w = τ/L. Return B/L, I/(τ L), log B'.
// r=σ²/[γ(γ+κ)] never needs subtraction of γ−κ at low volatility.
fn long<T: Real>(a: T, v: T, w: f64) -> [T; 3] {
    let g = (a * a + v * 4.0).sqrt();
    let sum = a + g;
    // Beyond this range exp(−γτ) cannot be restored by even a binary64
    // second-order seed and the dimensional powers of τ or 1/max(κ,σ).
    let (arg, one_minus_e) = if w > 10_000.0 {
        (T::from_f64(f64::NEG_INFINITY), T::one())
    } else {
        let arg = -g * w;
        (arg, -arg.exp_m1())
    };
    let u = (v * 2.0 / (g * sum)) * one_minus_e;
    let b = one_minus_e / (g * (T::one() - u));
    let i = (T::one() - (one_minus_e / g) * log_ratio(-u) * (1.0 / w)) * 2.0 / sum;
    [b, i, arg - (-u).ln_1p() * 2.0]
}

struct Coordinates {
    l: Wide,
    a: f64,
    v: f64,
    w: f64,
    short_steps: usize,
}

impl Coordinates {
    fn new(k: f64, s: f64, t: f64) -> Self {
        let rate = k.max(s);
        let w = rate * t;
        let (l, a, vol) = if w <= 1.0 {
            (Wide::from_f64(t), k * t, s * t)
        } else {
            (Wide::from_f64(1.0) / rate, k / rate, s / rate)
        };
        // At the local expansion point max(κ,σ)h ≤ 1/16.
        let short_steps = if w <= 0.0625 { 0 } else { 4 };
        Self {
            l,
            a,
            v: (vol * vol) * 0.5,
            w,
            short_steps,
        }
    }

    fn evaluate<T: Real>(&self, a: T, v: T) -> [T; 3] {
        if self.w <= 1.0 {
            short(a, v, self.short_steps)
        } else {
            long(a, v, self.w)
        }
    }

    fn nested<T: Real>(&self, k: T, s: T, tau: T) -> [T; 3] {
        // Hold the normalization and the evaluation time fixed for parameter
        // risk, including at the short/long and max(kappa, sigma) boundaries.
        let a = T::sum_products(&[(self.l, [k - k.val()])]) + self.a;
        let v = T::sum_products(&[(self.l * self.l * 0.5, [s, s])]);
        let [b, i, log_d] = self.evaluate(a, (v - v.val()) + self.v);
        let b = T::sum_products(&[(self.l, [b])]);
        let i = T::sum_products(&[(self.l * tau.val(), [i])]);
        if !tau.has_nonzero_derivative_lanes() {
            return [b, i, log_d.exp()];
        }

        let h = tau - tau.val();
        let d = Wide::from_log_product(1., log_d.val());
        if d.is_zero() {
            return [b, i + b * h, T::zero()];
        }

        // D = B' = exp(−k t − s² I). Separate the two exponent increments
        // so a small volatility correction survives the contact k t = 1.
        let unit = Wide::from_f64(1.);
        let w = T::sum_products(&[(unit, [s, s, i])]);
        let drift = (-(k - k.val()) * tau.val()).exp();
        let vol = (-(w - w.val())).exp();

        // D' = −g D, g = k + s² B, g' = s² D. Generate the Taylor
        // coefficients of D(t+h)/D(t) in normalized time. The factored
        // quadratic preserves the inflection at k=s and t close to zero.
        // For pure maturity risk keep even tiny speeds in the external
        // coefficient. Dividing a live parameter by that small scale can
        // overflow its higher derivatives before contraction.
        let floor = if k.has_nonzero_derivative_lanes() || s.has_nonzero_derivative_lanes() {
            1.
        } else {
            f64::MIN_POSITIVE
        };
        let rate = k.val().max(s.val()).max(floor);
        let (a, v) = (k / rate, s / rate);
        let x = v * (s * b);
        let g = a + x;
        let hess = (a - v) * (a + v) + x * (a * 3. + x * 1.5);
        let gp = v * v * log_d.exp();
        let mut coeff = vec![T::one(), -g, hess * 0.5];
        for n in 3..=T::derivative_order() {
            let square = (1..n).fold(T::zero(), |sum, j| {
                sum + coeff[j - 1] * coeff[n - 1 - j] / j as f64
            });
            coeff.push(-(g * coeff[n - 1] + gp * square) / n as f64);
        }

        // Integrate zero, one or two times for D, B and I. Contract the
        // powers of h against D before rounding, even when D underflows.
        let increment = |integrations: usize| {
            let one = T::one();
            let mut powers = [one; 4];
            powers[..integrations].fill(h);
            let mut scale = d;
            let mut terms = Vec::new();
            for (n, &c) in coeff.iter().enumerate().take(coeff.len() - integrations) {
                let mut weight = if n == 1 { -d } else { scale };
                for j in n + 1..=n + integrations {
                    weight = weight / j as f64;
                }
                let [h1, h2, h3, h4] = powers;
                let mut add = |a, b, c| {
                    terms.push((weight, [drift, vol, a, b, c, h1, h2, h3, h4]));
                };
                if n == 1 {
                    add(k, one, one);
                    add(s, s, b);
                } else {
                    add(c, one, one);
                }
                scale = scale * rate;
                powers[(n + integrations) % powers.len()] *= h;
            }
            T::sum_products(&terms)
        };
        [b + increment(1), i + b * h + increment(2), increment(0)]
    }
}

/// Solve the CIR Riccati equation with time and both parameters live. Boundary
/// risks at zero are the smooth one-sided limits. No Feller condition is needed.
/// The survival-conditioned transform also composes over intervals: for terminal
/// load `z≥0`, the new loading is `b + z b_prime/(1+σ² b z/2)`.
pub fn cir_riccati<T: Real>(kappa: T, sigma: T, tau: T) -> Result<CirRiccati<T>, CirRiccatiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let inputs = [kappa, sigma, tau];
        if inputs
            .iter()
            .any(|x| x.val() < 0.0 || !x.all_lanes_finite())
        {
            return Err(CirRiccatiError::InvalidInput);
        }
        let [k, s, t] = inputs.map(Real::val);
        let c = Coordinates::new(k, s, t);
        let scales = [c.l, c.l * t, Wide::from_f64(1.0)];
        let [b, integral, b_prime] = if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
            let [b, i, ld] = c.evaluate(c.a, c.v);
            [(scales[0] * b).to_f64(), (scales[1] * i).to_f64(), ld.exp()].map(T::from_f64)
        } else if T::derivative_order() > 2 {
            c.nested(kappa, sigma, tau)
        } else {
            let f = c.evaluate(Dual2::<2>::variable(c.a, 0), Dual2::variable(c.v, 1));
            let val = [
                scales[0] * f[0].val,
                scales[1] * f[1].val,
                Wide::from_log_product(1., f[2].val),
            ];
            if val.iter().any(|v| !v.to_f64().is_finite()) {
                return Err(CirRiccatiError::Unrepresentable);
            }
            let mut jet = [Jet2Term::<3>::zero(); 3];
            let l2 = c.l * c.l;
            let dus = [c.l, l2 * s];
            for n in 0..3 {
                let g = if n == 2 { val[2] } else { scales[n] };
                let f = f[n];
                for j in 0..2 {
                    jet[n].grad[j] = g * f.d1[j] * dus[j];
                    for m in 0..2 {
                        let h = if n == 2 {
                            f.d1[j].mul_add(f.d1[m], f.d2[j][m])
                        } else {
                            f.d2[j][m]
                        };
                        jet[n].hess[j][m] = g * h * dus[j] * dus[m];
                    }
                }
                jet[n].hess[1][1] = jet[n].hess[1][1] + g * f.d1[1] * l2;
            }
            // Add maturity derivatives from the ODE itself. Differencing or
            // differentiating rounded asymptotes would suppress exponential tails.
            let s2 = Wide::from_f64(s) * s;
            let speed = Wide::from_f64(k) + s2 * val[0];
            let dt_d = -speed * val[2];
            for (n, dt) in [val[2], val[0], dt_d].into_iter().enumerate() {
                jet[n].grad[2] = dt;
            }
            // Preserve the deterministic contact κτ=1 and the inflection at κ=σ,
            // τ=0. Subtracting two rounded order-one terms can erase real risk.
            let k = Wide::from_f64(k);
            let s = Wide::from_f64(s);
            let mixed_d = [
                (k * t - Wide::from_f64(1.0)
                    + s2 * (val[0] * t + speed * jet[1].grad[0] - jet[0].grad[0]))
                    * val[2],
                -(val[0] * s * 2.0 + s2 * jet[0].grad[1]) * val[2] - speed * jet[2].grad[1],
            ];
            for (j, d) in mixed_d.into_iter().enumerate() {
                for (n, term) in [jet[2].grad[j], jet[0].grad[j], d].into_iter().enumerate() {
                    jet[n].hess[j][2] = term;
                    jet[n].hess[2][j] = term;
                }
            }
            jet[0].hess[2][2] = dt_d;
            jet[1].hess[2][2] = val[2];
            jet[2].hess[2][2] =
                ((k - s) * (k + s) + (k * 3.0 + s2 * val[0] * 1.5) * (s2 * val[0])) * val[2];
            std::array::from_fn(|n| T::lift_jet2(&inputs, val[n].to_f64(), &jet[n]))
        };
        if [b, integral, b_prime].iter().any(|y| !y.all_lanes_finite()) {
            return Err(CirRiccatiError::Unrepresentable);
        }
        Ok(CirRiccati {
            b,
            integral,
            b_prime,
        })
    })
}
