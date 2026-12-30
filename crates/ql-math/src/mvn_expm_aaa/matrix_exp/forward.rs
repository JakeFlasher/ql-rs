//! Recover forward coefficients that cannot survive a common matrix scale.

use super::{MvnExpmAaaError, expm_frechet1, expm_frechet2, expm_pade13, finite, frechet, shift};
use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, Jet1, Real};

type MatrixResult<T> = Result<DMatrix<T>, MvnExpmAaaError>;

pub(super) fn recover<T: Real + 'static>(
    a: &DMatrix<T>,
    powers: &[i32],
    s: i32,
    extreme: bool,
) -> Option<MatrixResult<T>> {
    // Reject reverse and mixed reverse types before any trial arithmetic.
    if !T::supported() || T::derivative_order() == 0 {
        return None;
    }
    // A one-way entry can disappear in a power before a large
    // reverse direction restores its units.
    let tiny = a
        .iter()
        .any(|x| x.val() != 0. && x.val().abs() < f64::MIN_POSITIVE.sqrt());
    // Ordinary forward lanes have binary exponents within ±128.
    // Leave room for products and the small Padé coefficients.
    let limit = 960 / T::derivative_order() as i32;
    if !tiny && !extreme && powers.iter().all(|p| 128 + s + 2 * p.abs() <= limit) {
        return None;
    }
    let margin = 1022 - limit;
    let lost = a.column_iter().enumerate().any(|(j, col)| {
        col.iter().enumerate().any(|(i, &x)| {
            if !x.has_nonzero_derivative_lanes() {
                return false;
            }
            let k = powers[j] - powers[i] - s;
            let d = x - x.val();
            if tiny || !shift(d, k + margin).all_lanes_finite() {
                return true;
            }
            // Round-trip the smaller of the original and scaled perturbations.
            let k = k.min(0) - margin;
            !shift(shift(d, k), -k).same_value_and_risk(&d)
        })
    });
    lost.then(|| {
        let y = T::contract(std::slice::from_ref(a))?;
        finite(&y)?;
        Ok(y)
    })
}

// contract([A, E, ...]) evaluates the corresponding multilinear
// derivative. Each forward layer differentiates that same expression.
trait Contract: Real + 'static {
    fn supported() -> bool;
    fn contract(args: &[DMatrix<Self>]) -> MatrixResult<Self>;
}

impl<T: Real + 'static> Contract for T {
    default fn supported() -> bool {
        false
    }
    default fn contract(_: &[DMatrix<Self>]) -> MatrixResult<Self> {
        Err(MvnExpmAaaError::ConvergenceFailed)
    }
}

// Share the same scalar instantiation for third and fourth derivatives.
type Third = Jet1<Jet1<Dual<1>>>;
fn seed(val: f64, [x, y, z]: [f64; 3]) -> Third {
    Jet1 {
        v: Jet1 {
            v: Dual { val, d: [x] },
            dv: Dual::from_value(y),
        },
        dv: Jet1::from_f64(z),
    }
}

impl Contract for f64 {
    fn supported() -> bool {
        true
    }
    fn contract(args: &[DMatrix<Self>]) -> MatrixResult<Self> {
        let result = match args {
            [a] => return expm_pade13(a),
            [a, e] => expm_frechet1(a, e),
            [a, e, f] => expm_frechet2(a, e, f),
            [a, e, f, g] => frechet(
                a,
                [e, f, g],
                |val, d| Jet1::<Third>::constant(seed(val, d)),
                |v| v.v.dv.dv.d[0],
            ),
            [a, e, f, g, h] => frechet(
                a,
                [e, f, g, h],
                |val, [x, y, z, w]| Jet1::<Third> {
                    v: seed(val, [x, y, z]),
                    dv: Third::from_f64(w),
                },
                |v| v.dv.dv.dv.d[0],
            ),
            _ => return Err(MvnExpmAaaError::ConvergenceFailed),
        }?;
        Ok(result.1)
    }
}

fn derivative<T: Real + 'static>(
    args: &mut Vec<DMatrix<T>>,
    delta: impl Fn(usize) -> DMatrix<T>,
) -> MatrixResult<T> {
    // Differentiating A gains one direction. Each other slot is linear.
    let mut result = DMatrix::from_element(args[0].nrows(), args[0].ncols(), T::zero());
    for r in 0..args.len() {
        let mut d = delta(r);
        if d.iter()
            .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes())
        {
            continue;
        }
        let y = if r == 0 {
            args.push(d);
            let y = T::contract(args)?;
            args.pop();
            y
        } else {
            std::mem::swap(&mut args[r], &mut d);
            let y = T::contract(args)?;
            args[r] = d;
            y
        };
        result.zip_apply(&y, |x, b| *x += b);
    }
    Ok(result)
}

impl<const N: usize> Contract for Dual<N> {
    fn supported() -> bool {
        true
    }
    fn contract(args: &[DMatrix<Self>]) -> MatrixResult<Self> {
        let mut base: Vec<_> = args.iter().map(|m| m.map(Real::val)).collect();
        let mut r = f64::contract(&base)?.map(Self::from_value);
        for k in 0..N {
            let d = derivative(&mut base, |i| args[i].map(|x| x.d[k]))?;
            r.zip_apply(&d, |v, y| v.d[k] = y);
        }
        Ok(r)
    }
}

impl<const N: usize> Contract for Dual2<N> {
    fn supported() -> bool {
        true
    }
    fn contract(args: &[DMatrix<Self>]) -> MatrixResult<Self> {
        let mut base: Vec<_> = args
            .iter()
            .map(|m| {
                m.map(|x| Dual {
                    val: x.val,
                    d: x.d1,
                })
            })
            .collect();
        let mut r = Dual::<N>::contract(&base)?.map(|x| Self {
            val: x.val,
            d1: x.d,
            ..Default::default()
        });
        for k in 0..N {
            let d = derivative(&mut base, |i| {
                args[i].map(|x| Dual {
                    val: x.d1[k],
                    d: x.d2[k],
                })
            })?;
            r.zip_apply(&d, |v, y| v.d2[k] = y.d);
        }
        Ok(r)
    }
}

impl<T: Real + 'static, const D2: bool> Contract for Jet1<T, D2> {
    fn supported() -> bool {
        T::supported() && Self::derivative_order() <= 4
    }
    fn contract(args: &[DMatrix<Self>]) -> MatrixResult<Self> {
        let mut base: Vec<_> = args.iter().map(|m| m.map(|x| x.v)).collect();
        let v = T::contract(&base)?;
        let dv = derivative(&mut base, |i| args[i].map(|x| x.dv))?;
        Ok(v.zip_map(&dv, |v, dv| Self { v, dv }))
    }
}
