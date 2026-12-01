//! Decision-date expectation over a common Black multiplier exp(s Z - s²/2).
//! Each branch has its own forward, residual total standard deviation and cash DF.
mod integrate;
mod regions;
use ql_ad::Real;
use ql_vol::black::black76_with_difference;

#[derive(Debug, Copy, Clone)]
pub struct DecisionVanilla<T: Real = f64> {
    pub is_call: bool,
    /// Forward to this branch's expiry *before* the common first diffusion (not its median).
    pub forward: T,
    pub strike: T,
    /// From decision to branch payment.
    pub discount: T,
    pub stddev: T,
}
#[derive(Debug, Copy, Clone)]
pub enum EquityDecisionLaw<T: Real = f64> {
    Compound {
        is_call: bool,
        underlying: DecisionVanilla<T>,
        exercise_price: T,
    },
    Chooser {
        call: DecisionVanilla<T>,
        put: DecisionVanilla<T>,
    },
    HolderExtendible {
        initial: DecisionVanilla<T>,
        extended: DecisionVanilla<T>,
        fee: T,
    },
    WriterExtendible {
        initial: DecisionVanilla<T>,
        extended: DecisionVanilla<T>,
    },
}
#[derive(Debug, Clone, Copy)]
pub struct EquityDecisionExpectation<T: Real = f64> {
    pub value: T,
    pub first_probability: T,
    pub second_probability: T,
    pub lapse_probability: T,
    /// The deterministic observation, or a positive-probability flat region,
    /// has tied eligible alternatives. Its selected-branch jets are a tie
    /// convention, not unique smooth sensitivities of the election.
    pub indifference_at_atom: bool,
}
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum EquityDecisionError {
    #[error("invalid conditional option, total deviation, or branch terms")]
    Terms,
    #[error("unrepresentable decision boundary or sensitivity")]
    Boundary,
    #[error("conditional expectation did not resolve numerically")]
    Numerical,
}
use EquityDecisionError as E;
fn finite<T: Real>(x: T) -> Result<T, E> {
    x.all_lanes_finite().then_some(x).ok_or(E::Numerical)
}
fn log_ratio<T: Real>(a: T, b: T) -> T {
    if (a.val() - b.val()).abs() < 0.5 * b.val() {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}
#[derive(Copy, Clone, Debug)]
struct Branch<T: Real> {
    v: Option<DecisionVanilla<T>>,
    sign: f64,
    cash: T,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Pick {
    First,
    Second,
    Lapse,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Mode {
    Compound,
    Chooser,
    Holder,
    Writer,
}
#[derive(Copy, Clone)]
struct Choices<T: Real> {
    a: Branch<T>,
    b: Branch<T>,
    mode: Mode,
}
impl<T: Real> DecisionVanilla<T> {
    fn valid(self) -> bool {
        [self.forward, self.strike, self.discount, self.stddev]
            .iter()
            .all(|x| x.all_lanes_finite())
            && self.forward.val() > 0.
            && self.strike.val() >= 0.
            && self.discount.val() > 0.
            && self.stddev.val() >= 0.
    }
    fn phi(self) -> f64 {
        if self.is_call { 1. } else { -1. }
    }
    fn raw(self) -> DecisionVanilla<f64> {
        DecisionVanilla {
            is_call: self.is_call,
            forward: self.forward.val(),
            strike: self.strike.val(),
            discount: self.discount.val(),
            stddev: self.stddev.val(),
        }
    }
}
impl<T: Real> Branch<T> {
    fn zero() -> Self {
        Self {
            v: None,
            sign: 0.,
            cash: T::zero(),
        }
    }
    fn from(v: DecisionVanilla<T>, sign: f64, cash: T) -> Self {
        Self {
            v: Some(v),
            sign,
            cash,
        }
    }
    fn raw(self) -> Branch<f64> {
        Branch {
            v: self.v.map(|x| x.raw()),
            sign: self.sign,
            cash: self.cash.val(),
        }
    }
    // Discounted intrinsic affine coefficients in the common multiplier + remaining time value.
    fn parts(self, x: T, m: T, n: T) -> (T, T, T) {
        let Some(v) = self.v else {
            return (T::zero(), self.cash, T::zero());
        };
        let f = v.forward * m;
        let k = v.strike * n;
        let d = scaled_diff(v.forward, v.strike, x, m, n);
        let itm = if v.is_call {
            d.val() > 0.
        } else {
            d.val() < 0.
        };
        let phi = v.phi() * self.sign;
        let (a, b) = if itm {
            (
                v.forward * v.discount * phi,
                self.cash - v.discount * v.strike * phi,
            )
        } else {
            (T::zero(), self.cash)
        };
        let tv = if v.stddev.val() > 0. && v.strike.val() > 0. {
            black76_with_difference(
                f,
                k,
                d,
                v.stddev,
                T::one(),
                d.val() < 0. || d.val() == 0. && v.is_call,
            ) * v.discount
                * self.sign
        } else {
            T::zero()
        };
        (a, b, tv)
    }
    fn limits(self, upper: bool) -> (f64, f64) {
        let c = self.cash.val();
        let Some(v) = self.v else { return (0., c) };
        if upper || v.strike.val() == 0. {
            if v.is_call {
                (
                    self.sign * v.discount.val() * v.forward.val(),
                    c - self.sign * v.discount.val() * v.strike.val(),
                )
            } else {
                (0., c)
            }
        } else if v.is_call {
            (0., c)
        } else {
            (
                -self.sign * v.discount.val() * v.forward.val(),
                c + self.sign * v.discount.val() * v.strike.val(),
            )
        }
    }
    fn slopes(self, x: f64, m: f64) -> (T, f64) {
        let Some(v) = self.v else {
            return (T::zero(), 0.);
        };
        let df = v.discount * v.forward * m;
        let (delta, gamma) = if v.strike.val() == 0. {
            (T::from_f64(f64::from(v.is_call)), 0.)
        } else {
            let log = log_ratio(v.forward, v.strike) + x;
            if v.stddev.val() == 0. {
                (
                    T::from_f64(if v.phi() * log.val() > 0. {
                        v.phi()
                    } else {
                        0.
                    }),
                    0.,
                )
            } else {
                let d = log / v.stddev + v.stddev * 0.5;
                (
                    (d * v.phi()).norm_cdf() * v.phi(),
                    d.val().norm_pdf() / v.stddev.val(),
                )
            }
        };
        (
            df * delta * self.sign,
            df.val() * (delta.val() + gamma) * self.sign,
        )
    }
}
fn scaled_diff<T: Real>(a: T, b: T, x: T, m: T, n: T) -> T {
    // n and m have common scale times 1 and exp(x), respectively.
    if x.val().abs() < 0.5 {
        (a - b) * n + (a * n) * x.exp_m1()
    } else {
        a * m - b * n
    }
}
/// Difference scaled by exp(-max(logMultiplier,0)). Cancels affine slopes before
/// evaluation (deep ITM continuation vs intrinsic can differ by a tail premium only).
fn gap<T: Real>(a: Branch<T>, b: Branch<T>, x: T) -> T {
    let (m, n) = if x.val() > 0. {
        (T::one(), (-x).exp())
    } else {
        (x.exp(), T::one())
    };
    let (aa, ab, at) = a.parts(x, m, n);
    let (ba, bb, bt) = b.parts(x, m, n);
    scaled_diff(aa - ba, bb - ab, x, m, n) + (at - bt)
}
impl<T: Real> EquityDecisionLaw<T> {
    /// Fees/compound strikes are nonnegative decision-date values. Compound first
    /// means exercised; chooser ties select call; holder ties select immediate if
    /// strictly owed, else lapse at zero. Writer extends at equality. At s=0
    /// return the stated tie branch (not a differentiable exercise probability).
    pub fn expectation(self, first_stddev: T) -> Result<EquityDecisionExpectation<T>, E> {
        let s = first_stddev;
        if !s.all_lanes_finite() || s.val() < 0. {
            return Err(E::Terms);
        }
        let pos = |x: T| x.all_lanes_finite() && x.val() >= 0.;
        let z = T::zero();
        let (a, b, mode) = match self {
            Self::Compound {
                is_call,
                underlying,
                exercise_price: k,
            } if underlying.valid() && pos(k) => {
                let ph = if is_call { 1. } else { -1. };
                (
                    Branch::from(underlying, ph, k * (-ph)),
                    Branch::zero(),
                    Mode::Compound,
                )
            }
            Self::Chooser { call, put }
                if call.valid() && put.valid() && call.is_call && !put.is_call =>
            {
                (
                    Branch::from(call, 1., z),
                    Branch::from(put, 1., z),
                    Mode::Chooser,
                )
            }
            Self::HolderExtendible {
                initial,
                extended,
                fee,
            } if initial.valid()
                && extended.valid()
                && initial.is_call == extended.is_call
                && initial.stddev.val() == 0.
                && pos(fee) =>
            {
                (
                    Branch::from(initial, 1., z),
                    Branch::from(extended, 1., -fee),
                    Mode::Holder,
                )
            }
            Self::WriterExtendible { initial, extended }
                if initial.valid()
                    && extended.valid()
                    && initial.is_call == extended.is_call
                    && initial.stddev.val() == 0. =>
            {
                (
                    Branch::from(initial, 1., z),
                    Branch::from(extended, 1., z),
                    Mode::Writer,
                )
            }
            _ => return Err(E::Terms),
        };
        let q = Choices { a, b, mode };
        if [a, b]
            .iter()
            .filter_map(|br| br.v)
            .any(|v| v.stddev.val() == 0. && v.stddev.has_nonzero_derivative_lanes())
        {
            // At the support switch election probabilities can jump while the
            // cash may have distinct one-sided curvature; zero residual is a
            // fixed model boundary here, not a volatility Greek.
            return Err(E::Boundary);
        }
        if s.val() == 0. {
            let (pick, tie) = q.pick(0.)?;
            let chosen = q.branch(pick);
            let chosen_kink = chosen.v.is_some_and(|v| {
                v.stddev.val() == 0.
                    && v.strike.val() > 0.
                    && (v.forward - v.strike).val() == 0.
                    && ((v.forward - v.strike).has_nonzero_derivative_lanes()
                        || s.has_nonzero_derivative_lanes())
            });
            if chosen_kink || (tie && s.has_nonzero_derivative_lanes()) {
                return Err(E::Boundary);
            }
            let v = chosen.whole(s);
            return Ok(EquityDecisionExpectation {
                value: finite(v)?,
                first_probability: T::from_f64(f64::from(pick == Pick::First)),
                second_probability: T::from_f64(f64::from(pick == Pick::Second)),
                lapse_probability: T::from_f64(f64::from(pick == Pick::Lapse)),
                indifference_at_atom: tie,
            });
        }
        q.price(s)
    }
}
impl<T: Real> Choices<T> {
    fn branch(self, p: Pick) -> Branch<T> {
        match p {
            Pick::First => self.a,
            Pick::Second => self.b,
            Pick::Lapse => Branch::zero(),
        }
    }
    fn pick(self, x: f64) -> Result<(Pick, bool), E> {
        let a = self.a.raw();
        let b = self.b.raw();
        let ab = finite(gap(a, b, x))?;
        let a0 = finite(gap(a, Branch::zero(), x))?;
        // In a strict Black tail the conditional option is positive even if its rounded mark is zero.
        let positive = |p: Branch<f64>| {
            p.sign > 0.
                && p.cash == 0.
                && p.v
                    .is_some_and(|v| v.stddev > 0. && (v.is_call || v.strike > 0.))
        };
        Ok(match self.mode {
            Mode::Compound => (
                if a0 > 0. || a0 == 0. && positive(a) {
                    Pick::First
                } else {
                    Pick::Lapse
                },
                a0 == 0. && !positive(a),
            ),
            Mode::Chooser => (if ab >= 0. { Pick::First } else { Pick::Second }, ab == 0.),
            Mode::Writer => (
                if a0 > 0. { Pick::First } else { Pick::Second },
                a.v.is_some_and(|v| v.strike > 0. && log_ratio(v.forward, v.strike) + x == 0.),
            ),
            Mode::Holder => {
                let b0 = finite(gap(b, Branch::zero(), x))?;
                let (m, n) = if x > 0. {
                    (1., (-x).exp())
                } else {
                    (x.exp(), 1.)
                };
                let (aa, ac, _) = a.parts(x, m, n);
                let (ba, bc, _) = b.parts(x, m, n);
                let pure_time_value = ab == 0.
                    && scaled_diff(aa - ba, bc - ac, x, m, n) == 0.
                    && b.v.is_some_and(|v| v.stddev > 0. && v.strike > 0.);
                let intrinsic_kink =
                    a.v.is_some_and(|v| v.strike > 0. && log_ratio(v.forward, v.strike) + x == 0.);
                if pure_time_value {
                    (Pick::Second, false)
                } else if ab >= 0. && a0 > 0. {
                    (Pick::First, ab == 0.)
                } else if b0 > 0. || b0 == 0. && positive(b) {
                    (Pick::Second, false)
                } else {
                    (Pick::Lapse, b0 == 0. || intrinsic_kink)
                }
            }
        })
    }
}
