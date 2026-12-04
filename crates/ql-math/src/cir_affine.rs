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
