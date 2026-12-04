//! Exact binary-input strike/cash geometry and outward bounds for −2 log(x).
use super::{Error, Res};
use num_bigint::BigInt as I;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use ql_ad::ScaledJetCoeff as Wide;
pub(super) fn q(x: f64) -> Q {
    Q::from_float(x).expect("finite input")
}
pub(super) fn two() -> Q {
    Q::from_integer(2.into())
}
pub(super) fn pow2(x: &Q, e: i64) -> Q {
    if e >= 0 {
        Q::new(x.numer() << e as usize, x.denom().clone())
    } else {
        Q::new(x.numer().clone(), x.denom() << (-e) as usize)
    }
}
pub(super) fn binary(x: Wide) -> Res<Q> {
    if !x.hi.is_finite() || !x.lo.is_finite() {
        return Err(Error::Numerical);
    }
    Ok(pow2(&(q(x.hi) + q(x.lo)), x.exp2))
}
pub(super) fn display(x: &Q) -> Res<f64> {
    x.to_f64().filter(|v| v.is_finite()).ok_or(Error::Numerical)
}
pub(super) fn rounded(x: &Q, up: bool) -> Res<f64> {
    let f = display(x)?;
    let z = q(f);
    Ok(if up && z < *x {
        f.next_up()
    } else if !up && z > *x {
        f.next_down()
    } else {
        f
    })
}
fn exponent(x: &Q) -> i64 {
    i64::try_from(x.numer().bits()).unwrap() - i64::try_from(x.denom().bits()).unwrap()
}

pub(super) struct LogBounds {
    bits: i64,
    unit: I,
    ln2: (I, I),
}
impl LogBounds {
    pub(super) fn new(tol: &Q) -> Self {
        let bits = (48 - exponent(tol)).max(116);
        let unit = I::one() << bits as usize;
        let ln2 = Self::series(&unit, &(Q::one() / Q::from_integer(3.into())));
        Self { bits, unit, ln2 }
    }
    // log(m) = 2 atanh(z), z=(m−1)/(m+1) in [0,1/3]. Bound every
    // fixed-point multiply/divide outwards; the omitted series ≤ 3·z^(2n+1).
    fn series(u: &I, z: &Q) -> (I, I) {
        let ceil = |n: I, d: &I| -> I { (n + d - I::one()) / d };
        let n = z.numer() * u;
        let l = &n / z.denom();
        let h: I = ceil(n, z.denom());
        let l2 = &l * &l / u;
        let h2 = ceil(&h * &h, u);
        let (mut a, mut b) = (l, h);
        let (mut sl, mut sh) = (I::zero(), I::zero());
        let mut d = I::one();
        while b > I::one() {
            sl += &a / &d;
            sh += ceil(b.clone(), &d);
            a = a * &l2 / u;
            b = ceil(b * &h2, u);
            d += 2;
        }
        (sl * 2, sh * 2 + 3 * b)
    }
    pub(super) fn value(&self, x: &Q) -> (Q, Q) {
        if x.is_one() {
            return (Q::zero(), Q::zero());
        }
        debug_assert!(x.is_positive());
        let mut e = exponent(x);
        let mut m = pow2(x, -e);
        if m < Q::one() {
            m *= I::from(2);
            e -= 1;
        }
        let (a, b) = Self::series(&self.unit, &((&m - Q::one()) / (m + Q::one())));
        let (l, h) = if e >= 0 {
            (&self.ln2.0, &self.ln2.1)
        } else {
            (&self.ln2.1, &self.ln2.0)
        };
        (
            pow2(&Q::from_integer(-2 * (b + h * I::from(e))), -self.bits),
            pow2(&Q::from_integer(-2 * (a + l * I::from(e))), -self.bits),
        )
    }
}
