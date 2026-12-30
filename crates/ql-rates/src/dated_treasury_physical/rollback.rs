//! Certified 1D adapted Gaussian rollback for signed multi-notice physical delivery.
//!
//! Under a single auxiliary terminal-bond numeraire $N(t) = P(t, T^*)$ ($T^* \ge \max_j D_j$),
//! every deliverable cashflow at $q_k$ has $P(0, T^*) N(q_k)$-deflated profile
//! $\sum_r m_r \exp(-h_r Z_{q_k} - \frac{1}{2} h_r^2)$ with signed loading $h_r$ in
//! standardized $\mathbb{Q}^{T^*}$ state $Z_{q_k}$. On each cell $[l, u]$:
//! - Negative curvature of any reachable branch is bounded below by
//!   $-H([l, u]) = -\sum_{m_r < 0} |m_r| (\rho h_r)^2 \sup_{z \in [l, u]} \exp(-\rho h_r z - \frac{1}{2}(\rho h_r)^2)$,
//!   making $F(z) + \frac{1}{2} H (z - m)^2$ convex even across kinks and adapted stopping switches.
//! - Neighboring chords give certified upper bounds and opposite-half extrapolated chords give
//!   certified lower bounds without clipping negative compulsory obligations at zero.
//! - On cells certified kink-free with positive innovation variance, dimensionless Hermite cubics
//!   with certified Peano quartic remainders $\pm \frac{M_4}{24}(z - l)^2(z - u)^2$ intersect with
//!   the convex-shifted bounds for fourth-order convergence.

use super::{TreasuryPhysicalError, abs, finite, of, outward};
use ql_ad::ScaledJetCoeff as Wide;
use ql_math::gaussian_envelope::GaussianEnvelopeOptions;
use ql_math::{erfc, norm_cdf, normal_log_cdf};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

type Result<T> = std::result::Result<T, TreasuryPhysicalError>;

const EPS: f64 = f64::EPSILON;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

// 6-point Gauss-Legendre nodes and weights on [-1, 1] (exact through degree 11).
const GL6: [(f64, f64); 6] = [
    (-0.932_469_514_203_152, 0.171_324_492_379_170_4),
    (-0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (-0.238_619_186_083_196_9, 0.467_913_934_572_691),
    (0.238_619_186_083_196_9, 0.467_913_934_572_691),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_4),
];

// 8-point Gauss-Legendre nodes and weights on [-1, 1] (exact through degree 15).
const GL8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    (-0.796_666_477_413_626_8, 0.222_381_034_453_374_48),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_27),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_27),
    (0.796_666_477_413_626_8, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Nonoverlapping `Wide` expansion preserving small residuals across large cancellations.
#[derive(Clone, Default)]
pub(super) struct ExactSum(Vec<Wide>);

impl ExactSum {
    pub(super) fn add_wide(&mut self, x: Wide) {
        self.add_limb(of(x.hi).scale_exp2(x.exp2));
        self.add_limb(of(x.lo).scale_exp2(x.exp2));
    }

    pub(super) fn add_product(&mut self, x: Wide, y: f64) {
        self.add_wide(of(x.hi).scale_exp2(x.exp2) * y);
        self.add_wide(of(x.lo).scale_exp2(x.exp2) * y);
    }

    fn add_limb(&mut self, mut x: Wide) {
        let mut j = 0;
        for i in 0..self.0.len() {
            let mut y = self.0[i];
            if x.is_zero() || x.exp2 < y.exp2 || (x.exp2 == y.exp2 && x.hi.abs() < y.hi.abs()) {
                std::mem::swap(&mut x, &mut y);
            }
            if y.is_zero() {
                continue;
            }
            let low = if x.exp2 - y.exp2 > 54 {
                y
            } else {
                let s = x + y;
                x = of(s.hi).scale_exp2(s.exp2);
                of(s.lo).scale_exp2(s.exp2)
            };
            if !low.is_zero() {
                self.0[j] = low;
                j += 1;
            }
        }
        self.0.truncate(j);
        if !x.is_zero() {
            self.0.push(x);
        }
    }

    pub(super) fn plus(&mut self, other: &Self, sign: f64) {
        for &limb in &other.0 {
            self.add_limb(if sign < 0.0 { -limb } else { limb });
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn negative(&self) -> bool {
        self.0.last().is_some_and(|x| x.hi < 0.0)
    }

    pub(super) fn gt(&self, other: &Self) -> bool {
        let mut diff = self.clone();
        diff.plus(other, -1.0);
        !diff.is_empty() && !diff.negative()
    }

    pub(super) fn to_wide_with_rad(&self) -> (Wide, Wide) {
        let mut it = self.0.iter().rev();
        let mut mid = it.next().copied().unwrap_or(Wide::ZERO);
        let mut rad = Wide::ZERO;
        if let Some(&v) = it.next() {
            if mid.exp2 - v.exp2 < 1000 {
                mid = mid + v;
            } else {
                rad = abs(v);
            }
        }
        for &v in it {
            rad = rad + abs(v) + abs(v).scale_exp2(-90);
        }
        (mid, rad)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ExpTerm {
    pub(super) h: f64,
    pub(super) m: f64,
    pub(super) m_wide: Wide,
    pub(super) m_rad: Wide,
}

#[derive(Clone)]
pub(super) struct ExpRow {
    pub(super) terms: Vec<ExpTerm>,
}

impl ExpRow {
    pub(super) fn from_grouped(groups: BTreeMap<i64, ExactSum>) -> Result<Self> {
        let mut terms = Vec::with_capacity(groups.len());
        for (k, sum) in groups {
            if sum.is_empty() {
                continue;
            }
            let h = key_to_loading(k);
            let (m_wide, m_rad) = sum.to_wide_with_rad();
            let m = finite(m_wide)?;
            let round_diff = abs(m_wide - of(m)) + m_rad;
            terms.push(ExpTerm {
                h,
                m,
                m_wide,
                m_rad: round_diff,
            });
        }
        Ok(Self { terms })
    }

    fn difference(&self, other: &Self) -> Result<Self> {
        let mut groups: BTreeMap<i64, ExactSum> = BTreeMap::new();
        for t in &self.terms {
            let e = groups.entry(loading_to_key(t.h)).or_default();
            e.add_wide(t.m_wide);
        }
        for t in &other.terms {
            let e = groups.entry(loading_to_key(t.h)).or_default();
            e.add_wide(-t.m_wide);
        }
        Self::from_grouped(groups)
    }

    /// Returns `(lo, hi, d_lo, d_hi)` enclosing `row(z)` and `row'(z)`.
    fn eval_with_deriv(&self, z: f64) -> Result<(f64, f64, f64, f64)> {
        let mut val = Wide::ZERO;
        let mut dval = Wide::ZERO;
        let mut err_v = Wide::ZERO;
        let mut err_d = Wide::ZERO;
        for t in &self.terms {
            if t.h == 0.0 {
                val = val + t.m_wide;
                err_v = err_v + t.m_rad;
                continue;
            }
            let arg = -t.h * (z + 0.5 * t.h);
            if arg > 708.0 {
                return Err(TreasuryPhysicalError::Numerical);
            }
            let ex = if arg < -740.0 { 0.0 } else { arg.exp() };
            let term = t.m_wide * ex;
            let rel = (8.0 + 3.0 * (arg.abs() + 0.5 * t.h * t.h)) * EPS;
            let te = abs(term) * rel + t.m_rad * ex;
            val = val + term;
            err_v = err_v + te;

            let dterm = term * (-t.h);
            let de = te * t.h.abs() + abs(dterm) * (2.0 * EPS);
            dval = dval + dterm;
            err_d = err_d + de;
        }
        let pad_v = err_v + abs(val).scale_exp2(-96);
        let pad_d = err_d + abs(dval).scale_exp2(-96);
        Ok((
            outward(val - pad_v, false)?,
            outward(val + pad_v, true)?,
            outward(dval - pad_d, false)?,
            outward(dval + pad_d, true)?,
        ))
    }

    /// Certified upper bound on `max(0, -row''(z))` across `z in [l, u]`.
    fn neg_curv_bound(&self, l: f64, u: f64) -> Result<f64> {
        let mut total = 0.0f64;
        for t in &self.terms {
            let m_neg = (-t.m) + t.m_rad.to_f64();
            if m_neg > 0.0 && t.h != 0.0 {
                let z_sup = if t.h > 0.0 { l } else { u };
                let arg = -t.h * (z_sup + 0.5 * t.h);
                if arg > 708.0 {
                    return Err(TreasuryPhysicalError::Numerical);
                }
                let ex = if arg < -740.0 {
                    0.0
                } else {
                    arg.exp() * (1.0 + (12.0 + 3.0 * arg.abs()) * EPS)
                };
                total += m_neg * (t.h * t.h) * ex;
            }
        }
        total *= 1.0 + 8.0 * EPS;
        total
            .is_finite()
            .then_some(total)
            .ok_or(TreasuryPhysicalError::Numerical)
    }

    fn jets_at_with_err(&self, y: f64) -> Result<([f64; 5], [f64; 4])> {
        let mut j = [0.0f64; 5];
        let mut mag = [0.0f64; 4];
        for t in &self.terms {
            let arg = -t.h * (y + 0.5 * t.h);
            if arg > 708.0 {
                return Err(TreasuryPhysicalError::Numerical);
            }
            let ex = if arg < -740.0 { 0.0 } else { arg.exp() };
            let mut v = t.m * ex;
            let mut e = t.m_rad.to_f64() * ex
                + v.abs() * ((10.0 + 3.0 * (arg.abs() + 0.5 * t.h * t.h)) * EPS);
            j[0] += v;
            mag[0] += e;
            for q in 1..5 {
                v *= -t.h;
                j[q] += v;
                if q < 4 {
                    e = e * t.h.abs() + 4.0 * EPS * v.abs();
                    mag[q] += e;
                }
            }
        }
        if j.iter().all(|x| x.is_finite()) && mag.iter().all(|x| x.is_finite()) {
            Ok((j, mag))
        } else {
            Err(TreasuryPhysicalError::Numerical)
        }
    }

    fn max_abs_h(&self) -> f64 {
        self.terms.iter().map(|t| t.h.abs()).fold(0.0, f64::max)
    }
}

pub(super) fn loading_to_key(h: f64) -> i64 {
    if h == 0.0 {
        0
    } else {
        let bits = h.to_bits() as i64;
        if bits < 0 {
            bits ^ 0x7fff_ffff_ffff_ffff
        } else {
            bits
        }
    }
}

fn key_to_loading(k: i64) -> f64 {
    if k == 0 {
        0.0
    } else {
        let bits = if k < 0 {
            (k ^ 0x7fff_ffff_ffff_ffff) as u64
        } else {
            k as u64
        };
        f64::from_bits(bits)
    }
}

#[inline]
fn norm_pdf(x: f64) -> f64 {
    if x.abs() > 39.0 {
        0.0
    } else {
        (-0.5 * x * x).exp() * INV_SQRT_2PI
    }
}

#[inline]
fn norm_tail_wide(x: f64) -> (Wide, Wide) {
    if x == f64::INFINITY {
        return (Wide::ZERO, Wide::ZERO);
    }
    if x == f64::NEG_INFINITY {
        return (of(1.0), Wide::ZERO);
    }
    if x > 64.0 {
        return (Wide::ZERO, Wide::from_log_product(1.0, -2047.0));
    }
    if x < -64.0 {
        return (of(1.0), Wide::from_log_product(1.0, -2047.0));
    }
    let v = if x < 0.0 {
        of(1.0) - of(0.5 * erfc((-x) * std::f64::consts::FRAC_1_SQRT_2))
    } else if x < 26.0 {
        of(0.5 * erfc(x * std::f64::consts::FRAC_1_SQRT_2))
    } else {
        Wide::from_log_product(1.0, normal_log_cdf(-x))
    };
    let rel = (12.0 + 3.0 * x * x) * EPS;
    (v, abs(v) * rel)
}

/// Certified `[mid - rad, mid + rad]` for `Phi(r) - Phi(l)` (`l <= r`).
fn phi_mass_wide(l: f64, r: f64) -> (Wide, Wide) {
    if l >= r {
        return (Wide::ZERO, Wide::ZERO);
    }
    if l == f64::NEG_INFINITY && r == f64::INFINITY {
        return (of(1.0), Wide::ZERO);
    }
    let width = r - l;
    if width.is_finite() && width * (1.0 + l.abs().max(r.abs())) < 0.25 {
        let m = l + 0.5 * width;
        if m.abs() > 64.0 {
            return (Wide::ZERO, of(width) * Wide::from_log_product(1.0, -2047.0));
        }
        let mut q = 0.0;
        for (t, g) in [
            (0.238_619_186_083_196_9, 0.467_913_934_572_691),
            (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
            (0.932_469_514_203_152, 0.171_324_492_379_170_4),
        ] {
            let z = width * (0.5 * t);
            q += g * (-0.5 * z * z).exp() * (m * z).cosh();
        }
        let v = Wide::from_log_product(1.0, -0.5 * m * m) * (INV_SQRT_2PI * width * q);
        return (v, abs(v) * ((14.0 + 3.0 * m * m) * EPS));
    }
    if r <= 0.0 {
        let (tr, rr) = norm_tail_wide(-r);
        let (tl, rl) = norm_tail_wide(-l);
        let d = tr - tl;
        (d, rr + rl + (abs(tr) + abs(tl)).scale_exp2(-92))
    } else if l >= 0.0 {
        let (tl, rl) = norm_tail_wide(l);
        let (tr, rr) = norm_tail_wide(r);
        let d = tl - tr;
        (d, rl + rr + (abs(tl) + abs(tr)).scale_exp2(-92))
    } else {
        let (tl, rl) = norm_tail_wide(-l);
        let (tr, rr) = norm_tail_wide(r);
        let d = of(1.0) - tl - tr;
        (d, rl + rr + of(1.0).scale_exp2(-92))
    }
}

#[derive(Clone, Copy)]
struct HermiteParams {
    fl: f64,
    dul: f64,
    fu: f64,
    dur: f64,
    q: f64,
}

#[derive(Clone)]
enum Piece {
    Exp {
        a: f64,
        b: f64,
        row: ExpRow,
    },
    Hermite {
        a: f64,
        b: f64,
        lo: HermiteParams,
        hi: HermiteParams,
    },
    Quad {
        a: f64,
        b: f64,
        lo: [f64; 3],
        hi: [f64; 3],
    },
}

impl Piece {
    #[inline]
    fn bounds(&self) -> (f64, f64) {
        match *self {
            Self::Exp { a, b, .. } | Self::Hermite { a, b, .. } | Self::Quad { a, b, .. } => (a, b),
        }
    }

    fn eval_point(&self, y: f64) -> Result<(f64, f64)> {
        match self {
            Self::Exp { row, .. } => {
                let (lo, hi, _, _) = row.eval_with_deriv(y)?;
                Ok((lo, hi))
            }
            Self::Hermite { a, b, lo, hi } => {
                let mid = 0.5 * (a + b);
                let d = 0.5 * (b - a);
                let t = if d > 0.0 {
                    ((y - mid) / d).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let p0l = 0.25 * (1.0 - t) * (1.0 - t) * (2.0 + t);
                let p0r = 0.25 * (1.0 + t) * (1.0 + t) * (2.0 - t);
                let p1l = 0.25 * (1.0 - t) * (1.0 - t) * (1.0 + t);
                let p1r = 0.25 * (1.0 + t) * (1.0 + t) * (1.0 - t);
                let p4 = (1.0 - t * t) * (1.0 - t * t);
                let eval_h = |p: &HermiteParams| -> (f64, f64) {
                    let v = p.fl * p0l + p.fu * p0r + p.dul * p1l - p.dur * p1r + p.q * p4;
                    let mag = p.fl.abs() * p0l
                        + p.fu.abs() * p0r
                        + p.dul.abs() * p1l
                        + p.dur.abs() * p1r
                        + p.q.abs() * p4;
                    (v, 8.0 * EPS * mag)
                };
                let (vl, el) = eval_h(lo);
                let (vh, eh) = eval_h(hi);
                Ok(((vl - el).next_down(), (vh + eh).next_up()))
            }
            Self::Quad { a, b, lo, hi } => {
                let mid = 0.5 * (a + b);
                let d = 0.5 * (b - a);
                let t = if d > 0.0 {
                    ((y - mid) / d).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let vl = lo[0] + t * (lo[1] + t * lo[2]);
                let vh = hi[0] + t * (hi[1] + t * hi[2]);
                let el = 6.0 * EPS * (lo[0].abs() + lo[1].abs() + lo[2].abs());
                let eh = 6.0 * EPS * (hi[0].abs() + hi[1].abs() + hi[2].abs());
                Ok(((vl - el).next_down(), (vh + eh).next_up()))
            }
        }
    }

    fn side_jets(&self, at_right: bool, upper: bool) -> Result<([f64; 5], [f64; 4])> {
        match self {
            Self::Exp { a, b, row } => row.jets_at_with_err(if at_right { *b } else { *a }),
            Self::Hermite { a, b, lo, hi } => {
                let p = if upper { hi } else { lo };
                let d = 0.5 * (b - a);
                let t = if at_right { 1.0 } else { -1.0 };
                let b2 = 0.25 * (p.dur - p.dul) - 2.0 * p.q;
                let b3 = 0.25 * (p.dul + p.dur) - 0.25 * (p.fu - p.fl);
                let b4 = p.q;
                let d2 = d * d;
                let j = [
                    if at_right { p.fu } else { p.fl },
                    (if at_right { p.dur } else { p.dul }) / d,
                    (2.0 * b2 + t * (6.0 * b3 + t * 12.0 * b4)) / d2,
                    (6.0 * b3 + t * 24.0 * b4) / (d2 * d),
                    24.0 * b4 / (d2 * d2),
                ];
                let scale = p.fl.abs().max(p.fu.abs()) + p.dul.abs() + p.dur.abs() + p.q.abs();
                let err = [
                    8.0 * EPS * scale,
                    16.0 * EPS * scale / d,
                    32.0 * EPS * scale / d2,
                    64.0 * EPS * scale / (d2 * d),
                ];
                if j.iter().all(|x| x.is_finite()) && err.iter().all(|x| x.is_finite()) {
                    Ok((j, err))
                } else {
                    Err(TreasuryPhysicalError::Numerical)
                }
            }
            Self::Quad { a, b, lo, hi } => {
                let c = if upper { hi } else { lo };
                let d = 0.5 * (b - a);
                let t = if at_right { 1.0 } else { -1.0 };
                let d2 = d * d;
                let j = [
                    c[0] + t * (c[1] + t * c[2]),
                    (c[1] + 2.0 * c[2] * t) / d,
                    2.0 * c[2] / d2,
                    0.0,
                    0.0,
                ];
                let scale = c[0].abs() + c[1].abs() + c[2].abs();
                let err = [
                    8.0 * EPS * scale,
                    16.0 * EPS * scale / d,
                    16.0 * EPS * c[2].abs() / d2,
                    0.0,
                ];
                if j.iter().all(|x| x.is_finite()) && err.iter().all(|x| x.is_finite()) {
                    Ok((j, err))
                } else {
                    Err(TreasuryPhysicalError::Numerical)
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DerivBounds {
    lo_min: f64,
    lo_max: f64,
    hi_min: f64,
    hi_max: f64,
}

fn integrate_exp_gaussian_wide(
    row: &ExpRow,
    a: f64,
    b: f64,
    mu: f64,
    s: f64,
    need_deriv: bool,
) -> Result<(Wide, Wide, f64, f64)> {
    let mut val = Wide::ZERO;
    let mut rad = Wide::ZERO;
    let mut dmu = 0.0f64;
    let mut dmu_err = 0.0f64;
    let rho_sq = (1.0 - s) * (1.0 + s);
    for t in &row.terms {
        let arg = -t.h * mu - 0.5 * t.h * t.h * rho_sq;
        if arg > 708.0 {
            return Err(TreasuryPhysicalError::Numerical);
        }
        let ex_w = if arg == 0.0 {
            of(1.0)
        } else if arg < -2040.0 {
            Wide::ZERO
        } else {
            Wide::from_log_product(1.0, arg)
        };
        let ex_rel = if arg == 0.0 {
            0.0
        } else {
            (10.0 + 3.0 * arg.abs()) * EPS
        };
        let shift = t.h * s * s;
        let aa = if a.is_infinite() {
            a
        } else {
            (a - mu + shift) / s
        };
        let bb = if b.is_infinite() {
            b
        } else {
            (b - mu + shift) / s
        };
        let (mw, mr) = phi_mass_wide(aa, bb);
        let fac = t.m_wide * ex_w;
        let fac_rad = abs(fac) * ex_rel + t.m_rad * abs(ex_w);
        let term = fac * mw;
        let term_rad = abs(fac) * mr + fac_rad * abs(mw) + fac_rad * mr + abs(term).scale_exp2(-92);
        val = val + term;
        rad = rad + term_rad;
        if need_deriv {
            let ex_f = ex_w.to_f64();
            if ex_f != 0.0 && ex_f.is_finite() {
                let mass_f = mw.to_f64();
                let mass_err = mr.to_f64() + EPS * mass_f.abs();
                let (pa, pa_err) = if aa.is_infinite() {
                    (0.0, 0.0)
                } else if aa.abs() > 39.0 {
                    (0.0, 2.0e-300)
                } else {
                    let p = norm_pdf(aa);
                    (p, (8.0 + 1.5 * aa * aa) * EPS * p)
                };
                let (pb, pb_err) = if bb.is_infinite() {
                    (0.0, 0.0)
                } else if bb.abs() > 39.0 {
                    (0.0, 2.0e-300)
                } else {
                    let p = norm_pdf(bb);
                    (p, (8.0 + 1.5 * bb * bb) * EPS * p)
                };
                let dm = (pa - pb) / s;
                let dv = t.m * ex_f * (-t.h * mass_f + dm);
                let mag_m = t.m.abs() * ex_f;
                dmu += dv;
                dmu_err += mag_m
                    * (t.h.abs() * (mass_err + (ex_rel + 8.0 * EPS) * mass_f.abs())
                        + (pa_err + pb_err + (ex_rel + 12.0 * EPS) * (pa + pb)) / s)
                    + t.m_rad.to_f64() * ex_f * (t.h.abs() * mass_f.abs() + (pa + pb) / s);
            }
        }
    }
    Ok((
        val,
        rad,
        if need_deriv {
            (dmu - dmu_err).next_down()
        } else {
            0.0
        },
        if need_deriv {
            (dmu + dmu_err).next_up()
        } else {
            0.0
        },
    ))
}

fn poly_piece_max_abs(piece: &Piece) -> f64 {
    match piece {
        Piece::Exp { .. } => 0.0,
        Piece::Hermite { lo, hi, .. } => {
            let b = |p: &HermiteParams| {
                p.fl.abs().max(p.fu.abs()) + 0.30 * (p.dul.abs() + p.dur.abs()) + p.q.abs()
            };
            b(lo).max(b(hi))
        }
        Piece::Quad { lo, hi, .. } => {
            (lo[0].abs() + lo[1].abs() + lo[2].abs()).max(hi[0].abs() + hi[1].abs() + hi[2].abs())
        }
    }
}

fn integrate_poly_gl8(
    a: f64,
    b: f64,
    mu: f64,
    s: f64,
    need_deriv: bool,
    max_abs_on_cell: f64,
    eval_unit: impl Fn(f64) -> (f64, f64, f64),
) -> Result<(Wide, Wide, DerivBounds)> {
    let mid = 0.5 * (a + b);
    let d = 0.5 * (b - a);
    let inv_s = 1.0 / s;
    let u_a = (a - mu) * inv_s;
    let u_b = (b - mu) * inv_s;
    // Outside 10.5 standard deviations (Phi(-10.5) < 4.5e-26), bound directly by max_abs * tail mass!
    if u_a >= 10.5 || u_b <= -10.5 {
        let (mw, mr) = phi_mass_wide(u_a, u_b);
        let bound = (mw + mr) * max_abs_on_cell;
        let d_bound = if need_deriv {
            max_abs_on_cell * (norm_pdf(u_a) + norm_pdf(u_b)) * inv_s * 1.01
        } else {
            0.0
        };
        return Ok((
            -bound,
            bound,
            DerivBounds {
                lo_min: -d_bound,
                lo_max: d_bound,
                hi_min: -d_bound,
                hi_max: d_bound,
            },
        ));
    }
    // Clip wide cells to [mu - 10.5*s, mu + 10.5*s] and bound clipped wings analytically!
    let a_clip = a.max(mu - 10.5 * s);
    let b_clip = b.min(mu + 10.5 * s);
    let mut wing_val = Wide::ZERO;
    let mut wing_dmu = 0.0f64;
    if a < a_clip {
        let (mw, mr) = phi_mass_wide(u_a, (a_clip - mu) * inv_s);
        wing_val = wing_val + (mw + mr) * max_abs_on_cell;
        if need_deriv {
            wing_dmu += max_abs_on_cell * (norm_pdf(u_a) + norm_pdf((a_clip - mu) * inv_s)) * inv_s;
        }
    }
    if b_clip < b {
        let (mw, mr) = phi_mass_wide((b_clip - mu) * inv_s, u_b);
        wing_val = wing_val + (mw + mr) * max_abs_on_cell;
        if need_deriv {
            wing_dmu += max_abs_on_cell * (norm_pdf((b_clip - mu) * inv_s) + norm_pdf(u_b)) * inv_s;
        }
    }

    let t_lo = if a_clip <= a || d <= 0.0 {
        -1.0
    } else {
        (((a_clip - mid) / d) - 4.0 * EPS * (1.0 + a_clip.abs() / d)).clamp(-1.0, 1.0)
    };
    let t_hi = if b_clip >= b || d <= 0.0 {
        1.0
    } else {
        (((b_clip - mid) / d) + 4.0 * EPS * (1.0 + b_clip.abs() / d)).clamp(-1.0, 1.0)
    };
    let width_s = (b_clip - a_clip) * inv_s;
    let n_sub = ((width_s / 0.60).ceil() as usize).max(1);
    let rule: &[(f64, f64)] = if n_sub == 1 && width_s <= 0.12 {
        &GL6
    } else {
        &GL8
    };
    let mut w_sum = 0.0f64;
    let mut dw_sum = 0.0f64;
    let mut v_lo = 0.0f64;
    let mut v_hi = 0.0f64;
    let mut v_mag = 0.0f64;
    let mut d_flo = 0.0f64;
    let mut d_fhi = 0.0f64;
    let mut dm_mag = 0.0f64;
    for k in 0..n_sub {
        let t0 = t_lo + (t_hi - t_lo) * (k as f64) / (n_sub as f64);
        let t1 = t_lo + (t_hi - t_lo) * ((k + 1) as f64) / (n_sub as f64);
        let tm = 0.5 * (t0 + t1);
        let td = 0.5 * (t1 - t0);
        let jac = d * td * inv_s;
        for &(gn, gw) in rule {
            let t = tm + td * gn;
            let y = mid + d * t;
            let u = (y - mu) * inv_s;
            let ph = norm_pdf(u);
            if ph == 0.0 {
                continue;
            }
            let w = gw * jac * ph;
            let (flo, fhi, f_abs) = eval_unit(t);
            w_sum += w;
            v_lo += w * flo;
            v_hi += w * fhi;
            v_mag += w * f_abs;
            if need_deriv {
                let dw = w * u * inv_s;
                dw_sum += dw.abs();
                d_flo += dw * flo;
                d_fhi += dw * fhi;
                dm_mag += dw.abs() * f_abs;
            }
        }
    }
    let pad = 8.0 * EPS * v_mag + 4.0 * EPS * max_abs_on_cell * w_sum;
    let dpad = 12.0 * EPS * dm_mag + 8.0 * EPS * max_abs_on_cell * dw_sum + 1.01 * wing_dmu;
    let db = if need_deriv {
        DerivBounds {
            lo_min: (d_flo - dpad).next_down(),
            lo_max: (d_flo + dpad).next_up(),
            hi_min: (d_fhi - dpad).next_down(),
            hi_max: (d_fhi + dpad).next_up(),
        }
    } else {
        DerivBounds::default()
    };
    Ok((
        of((v_lo - pad).next_down()) - wing_val,
        of((v_hi + pad).next_up()) + wing_val,
        db,
    ))
}

fn integrate_piece_gaussian_wide(
    piece: &Piece,
    mu: f64,
    s: f64,
    need_deriv: bool,
) -> Result<(Wide, Wide, DerivBounds)> {
    let p_max = poly_piece_max_abs(piece);
    match piece {
        Piece::Exp { a, b, row } => {
            let (v, r, dl, dh) = integrate_exp_gaussian_wide(row, *a, *b, mu, s, need_deriv)?;
            Ok((
                v - r,
                v + r,
                DerivBounds {
                    lo_min: dl,
                    lo_max: dh,
                    hi_min: dl,
                    hi_max: dh,
                },
            ))
        }
        Piece::Hermite { a, b, lo, hi } => {
            integrate_poly_gl8(*a, *b, mu, s, need_deriv, p_max, |t| {
                let p0l = 0.25 * (1.0 - t) * (1.0 - t) * (2.0 + t);
                let p0r = 0.25 * (1.0 + t) * (1.0 + t) * (2.0 - t);
                let p1l = 0.25 * (1.0 - t) * (1.0 - t) * (1.0 + t);
                let p1r = 0.25 * (1.0 + t) * (1.0 + t) * (1.0 - t);
                let p4 = (1.0 - t * t) * (1.0 - t * t);
                let flo = lo.fl * p0l + lo.fu * p0r + lo.dul * p1l - lo.dur * p1r + lo.q * p4;
                let fhi = hi.fl * p0l + hi.fu * p0r + hi.dul * p1l - hi.dur * p1r + hi.q * p4;
                let term_abs = lo.fl.abs().max(hi.fl.abs()) * p0l
                    + lo.fu.abs().max(hi.fu.abs()) * p0r
                    + lo.dul.abs().max(hi.dul.abs()) * p1l
                    + lo.dur.abs().max(hi.dur.abs()) * p1r
                    + lo.q.abs().max(hi.q.abs()) * p4;
                (flo, fhi, term_abs)
            })
        }
        Piece::Quad { a, b, lo, hi } => integrate_poly_gl8(*a, *b, mu, s, need_deriv, p_max, |t| {
            let flo = lo[0] + t * (lo[1] + t * lo[2]);
            let fhi = hi[0] + t * (hi[1] + t * hi[2]);
            let term_abs = lo[0].abs().max(hi[0].abs())
                + lo[1].abs().max(hi[1].abs()) * t.abs()
                + lo[2].abs().max(hi[2].abs()) * (t * t);
            (flo, fhi, term_abs)
        }),
    }
}

struct StageEnclosure {
    l_cut: f64,
    u_cut: f64,
    exp_indices: Vec<usize>,
    pieces: Vec<Piece>,
    max_poly_abs: f64,
    sum_c4_width_lo: f64,
    sum_c4_width_hi: f64,
    sum_jump_mag_lo: [f64; 4],
    sum_jump_mag_hi: [f64; 4],
    tail_lo: ExpRow,
    tail_hi: ExpRow,
    jumps_lo: Vec<(f64, [f64; 4])>,
    jumps_hi: Vec<(f64, [f64; 4])>,
}

impl StageEnclosure {
    fn new(
        l_cut: f64,
        u_cut: f64,
        pieces: Vec<Piece>,
        tail_lo: ExpRow,
        tail_hi: ExpRow,
        need_jumps: bool,
    ) -> Result<Self> {
        let mut max_poly_abs = 0.0f64;
        let mut sum_c4_width_lo = 0.0f64;
        let mut sum_c4_width_hi = 0.0f64;
        for p in &pieces {
            max_poly_abs = max_poly_abs.max(poly_piece_max_abs(p));
            if let Piece::Hermite { a, b, lo, hi } = p {
                let d = 0.5 * (b - a);
                let d4 = (d * d) * (d * d);
                if d4 > 0.0 {
                    sum_c4_width_lo += (24.0 * lo.q / d4).abs() * (b - a);
                    sum_c4_width_hi += (24.0 * hi.q / d4).abs() * (b - a);
                }
            }
        }
        let exp_indices = pieces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| matches!(p, Piece::Exp { .. }).then_some(i))
            .collect();
        let (jumps_lo, jumps_hi) = if need_jumps {
            (
                Self::build_jumps(l_cut, u_cut, &pieces, &tail_lo, false)?,
                Self::build_jumps(l_cut, u_cut, &pieces, &tail_hi, true)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let sum_jumps = |jl: &[(f64, [f64; 4])]| -> [f64; 4] {
            let mut s = [0.0f64; 4];
            for &(_, dj) in jl {
                for q in 0..4 {
                    s[q] += dj[q].abs();
                }
            }
            s
        };
        let sum_jump_mag_lo = sum_jumps(&jumps_lo);
        let sum_jump_mag_hi = sum_jumps(&jumps_hi);
        Ok(Self {
            l_cut,
            u_cut,
            exp_indices,
            pieces,
            max_poly_abs,
            sum_c4_width_lo,
            sum_c4_width_hi,
            sum_jump_mag_lo,
            sum_jump_mag_hi,
            tail_lo,
            tail_hi,
            jumps_lo,
            jumps_hi,
        })
    }

    fn build_jumps(
        l_cut: f64,
        u_cut: f64,
        pieces: &[Piece],
        tail: &ExpRow,
        upper: bool,
    ) -> Result<Vec<(f64, [f64; 4])>> {
        let mut out = Vec::with_capacity(pieces.len() + 1);
        let (lj0, le0) = tail.jets_at_with_err(l_cut)?;
        let (rj0, re0) = pieces[0].side_jets(false, upper)?;
        out.push((
            l_cut,
            std::array::from_fn(|q| (rj0[q] - lj0[q]).abs() + le0[q] + re0[q]),
        ));
        for w in pieces.windows(2) {
            let x = w[0].bounds().1;
            let (lj, le) = w[0].side_jets(true, upper)?;
            let (rj, re) = w[1].side_jets(false, upper)?;
            out.push((
                x,
                std::array::from_fn(|q| (rj[q] - lj[q]).abs() + le[q] + re[q]),
            ));
        }
        let (ljn, len) = pieces.last().unwrap().side_jets(true, upper)?;
        let (rjn, ren) = tail.jets_at_with_err(u_cut)?;
        out.push((
            u_cut,
            std::array::from_fn(|q| (rjn[q] - ljn[q]).abs() + len[q] + ren[q]),
        ));
        Ok(out)
    }

    fn eval_point(&self, y: f64) -> Result<(f64, f64)> {
        if y < self.l_cut || y > self.u_cut {
            let (lo, _, _, _) = self.tail_lo.eval_with_deriv(y)?;
            let (_, hi, _, _) = self.tail_hi.eval_with_deriv(y)?;
            return Ok((lo, hi));
        }
        let idx = self
            .pieces
            .partition_point(|p| p.bounds().1 < y)
            .min(self.pieces.len() - 1);
        self.pieces[idx].eval_point(y)
    }

    /// Returns `(lo, hi)` as `Wide` bounds and separate derivative bounds wrt `z` for `lo` and `hi`.
    fn convolve_wide(
        &self,
        rho: f64,
        s: f64,
        z: f64,
        need_deriv: bool,
    ) -> Result<(Wide, Wide, DerivBounds)> {
        let mu = rho * z;
        if s == 0.0 {
            let (vl, vh) = self.eval_point(mu)?;
            return Ok((of(vl), of(vh), DerivBounds::default()));
        }
        let (vl_l, rl_l, dml_l_min, dml_l_max) = integrate_exp_gaussian_wide(
            &self.tail_lo,
            f64::NEG_INFINITY,
            self.l_cut,
            mu,
            s,
            need_deriv,
        )?;
        let (vh_l, rh_l, dmh_l_min, dmh_l_max) = integrate_exp_gaussian_wide(
            &self.tail_hi,
            f64::NEG_INFINITY,
            self.l_cut,
            mu,
            s,
            need_deriv,
        )?;
        let (vl_r, rl_r, dml_r_min, dml_r_max) = integrate_exp_gaussian_wide(
            &self.tail_lo,
            self.u_cut,
            f64::INFINITY,
            mu,
            s,
            need_deriv,
        )?;
        let (vh_r, rh_r, dmh_r_min, dmh_r_max) = integrate_exp_gaussian_wide(
            &self.tail_hi,
            self.u_cut,
            f64::INFINITY,
            mu,
            s,
            need_deriv,
        )?;

        let mut lo_acc = (vl_l - rl_l) + (vl_r - rl_r);
        let mut hi_acc = (vh_l + rh_l) + (vh_r + rh_r);
        let mut d_lo_min = dml_l_min + dml_r_min;
        let mut d_lo_max = dml_l_max + dml_r_max;
        let mut d_hi_min = dmh_l_min + dmh_r_min;
        let mut d_hi_max = dmh_l_max + dmh_r_max;

        // 1. Integrate all merged exponential pieces across (-inf, inf) with exact shifted tails.
        for &idx in &self.exp_indices {
            if let Piece::Exp { a, b, row } = &self.pieces[idx] {
                let (v, r, dl, dh) = integrate_exp_gaussian_wide(row, *a, *b, mu, s, need_deriv)?;
                lo_acc = lo_acc + (v - r);
                hi_acc = hi_acc + (v + r);
                d_lo_min += dl;
                d_lo_max += dh;
                d_hi_min += dl;
                d_hi_max += dh;
            }
        }

        // 2. Binary-search only non-exponential polynomial pieces inside [mu - 10.5*s, mu + 10.5*s].
        let win_lo = mu - 10.5 * s;
        let win_hi = mu + 10.5 * s;
        if self.max_poly_abs > 0.0 {
            let poly_tail = of(self.max_poly_abs * 1.0e-25);
            lo_acc = lo_acc - poly_tail;
            hi_acc = hi_acc + poly_tail;
            if need_deriv {
                let d_tail = self.max_poly_abs * 1.0e-24 / s;
                d_lo_min -= d_tail;
                d_lo_max += d_tail;
                d_hi_min -= d_tail;
                d_hi_max += d_tail;
            }
        }
        let start = self.pieces.partition_point(|p| p.bounds().1 < win_lo);
        for p in &self.pieces[start..] {
            let (a, _) = p.bounds();
            if a > win_hi {
                break;
            }
            if matches!(p, Piece::Exp { .. }) {
                continue;
            }
            let (pl, ph, db) = integrate_piece_gaussian_wide(p, mu, s, need_deriv)?;
            lo_acc = lo_acc + pl;
            hi_acc = hi_acc + ph;
            d_lo_min += db.lo_min;
            d_lo_max += db.lo_max;
            d_hi_min += db.hi_min;
            d_hi_max += db.hi_max;
        }
        let scale_rho = |mn: f64, mx: f64| -> (f64, f64) {
            let pad = 16.0 * EPS * (mn.abs() + mx.abs());
            if rho >= 0.0 {
                ((rho * (mn - pad)).next_down(), (rho * (mx + pad)).next_up())
            } else {
                ((rho * (mx + pad)).next_down(), (rho * (mn - pad)).next_up())
            }
        };
        let (lo_min, lo_max) = scale_rho(d_lo_min, d_lo_max);
        let (hi_min, hi_max) = scale_rho(d_hi_min, d_hi_max);
        Ok((
            lo_acc,
            hi_acc,
            DerivBounds {
                lo_min,
                lo_max,
                hi_min,
                hi_max,
            },
        ))
    }

    fn d4_bounds_pair(&self, rho: f64, s: f64, l: f64, u: f64) -> Result<(f64, f64)> {
        if rho == 0.0 {
            return Ok((0.0, 0.0));
        }
        let sup_hp = |r_ord: usize, w_lo: f64, w_hi: f64| -> f64 {
            if w_lo > 39.0 || w_hi < -39.0 {
                return 0.0;
            }
            let crits: &[f64] = match r_ord {
                0 => &[0.0],
                1 => &[-1.0, 1.0],
                2 => &[-1.732_050_807_568_877_2, 0.0, 1.732_050_807_568_877_2],
                _ => &[
                    -2.334_414_218_338_977_3,
                    -0.741_963_784_302_725_9,
                    0.741_963_784_302_725_9,
                    2.334_414_218_338_977_3,
                ],
            };
            let eval_at = |w: f64| -> f64 {
                if w.abs() > 39.0 {
                    return 0.0;
                }
                let ph = norm_pdf(w);
                let he = match r_ord {
                    0 => 1.0,
                    1 => w,
                    2 => w * w - 1.0,
                    _ => w * (w * w - 3.0),
                };
                he.abs() * ph
            };
            let mut mx = eval_at(w_lo).max(eval_at(w_hi));
            for &c in crits {
                if w_lo < c && c < w_hi {
                    mx = mx.max(eval_at(c));
                }
            }
            mx
        };

        let rl = (rho * l).min(rho * u);
        let ru = (rho * l).max(rho * u);
        let inv_s = 1.0 / s;
        let exp_seg_d4 = |row: &ExpRow, a: f64, b: f64| -> Result<f64> {
            let mut bd = 0.0f64;
            for t in &row.terms {
                if t.h == 0.0 {
                    continue;
                }
                let hr = t.h * rho;
                let z_sup = if hr > 0.0 { l } else { u };
                let arg = -hr * (z_sup + 0.5 * hr);
                if arg > 708.0 {
                    return Err(TreasuryPhysicalError::Numerical);
                }
                let ex = if arg < -740.0 { 0.0 } else { arg.exp() };
                let a_min = if a.is_infinite() {
                    a
                } else {
                    (a - ru + t.h * s * s) * inv_s
                };
                let b_max = if b.is_infinite() {
                    b
                } else {
                    (b - rl + t.h * s * s) * inv_s
                };
                let pm = if b_max < -5.5 {
                    norm_cdf(b_max)
                } else if a_min > 5.5 {
                    norm_cdf(-a_min)
                } else if a.is_finite() && b.is_finite() {
                    let sup_ph = if b_max < 0.0 {
                        norm_pdf(b_max)
                    } else if a_min > 0.0 {
                        norm_pdf(a_min)
                    } else {
                        INV_SQRT_2PI
                    };
                    ((b - a) * inv_s * sup_ph).min(1.0)
                } else {
                    1.0
                };
                let h2 = t.h * t.h;
                bd += (t.m.abs() + t.m_rad.to_f64()) * (h2 * h2) * ex * pm;
            }
            Ok(bd)
        };

        let mut exp_mid = 0.0f64;
        for &idx in &self.exp_indices {
            if let Piece::Exp { a, b, row } = &self.pieces[idx] {
                exp_mid += exp_seg_d4(row, *a, *b)?;
            }
        }
        let mut tot_lo = exp_mid
            + exp_seg_d4(&self.tail_lo, f64::NEG_INFINITY, self.l_cut)?
            + exp_seg_d4(&self.tail_lo, self.u_cut, f64::INFINITY)?;
        let mut tot_hi = exp_mid
            + exp_seg_d4(&self.tail_hi, f64::NEG_INFINITY, self.l_cut)?
            + exp_seg_d4(&self.tail_hi, self.u_cut, f64::INFINITY)?;

        let s2 = s * s;
        let inv_spow = [1.0 / (s2 * s2), 1.0 / (s2 * s), 1.0 / s2, inv_s];
        // Pieces & jumps beyond 8.0*s satisfy phi(8.0) < 5.1e-15 and |He_r(8.0)|*phi(8.0) < 2.5e-12.
        tot_lo += self.sum_c4_width_lo * (5.1e-15 * inv_s);
        tot_hi += self.sum_c4_width_hi * (5.1e-15 * inv_s);
        for q in 0..4 {
            let fac = inv_spow[q] * 2.5e-12;
            tot_lo += self.sum_jump_mag_lo[q] * fac;
            tot_hi += self.sum_jump_mag_hi[q] * fac;
        }

        let win_lo = rl - 8.0 * s;
        let win_hi = ru + 8.0 * s;
        let p_start = self.pieces.partition_point(|p| p.bounds().1 < win_lo);
        for p in &self.pieces[p_start..] {
            let (a, b) = p.bounds();
            if a > win_hi {
                break;
            }
            if let Piece::Hermite { lo, hi, .. } = p
                && (lo.q != 0.0 || hi.q != 0.0)
            {
                let d = 0.5 * (b - a);
                let d2 = d * d;
                let inv_d4 = 24.0 / (d2 * d2);
                let a_min = (a - ru) * inv_s;
                let b_max = (b - rl) * inv_s;
                let sup_ph = if b_max < 0.0 {
                    norm_pdf(b_max)
                } else if a_min > 0.0 {
                    norm_pdf(a_min)
                } else {
                    INV_SQRT_2PI
                };
                let pm = ((b - a) * inv_s * sup_ph).min(1.0);
                tot_lo += (lo.q * inv_d4).abs() * pm;
                tot_hi += (hi.q * inv_d4).abs() * pm;
            }
        }

        let j_start = self.jumps_lo.partition_point(|&(x, _)| x < win_lo);
        for idx in j_start..self.jumps_lo.len() {
            let (x_m, djl) = self.jumps_lo[idx];
            if x_m > win_hi {
                break;
            }
            let (_, djh) = self.jumps_hi[idx];
            let w_lo = (x_m - ru) * inv_s;
            let w_hi = (x_m - rl) * inv_s;
            for q in 0..4 {
                let dql = djl[q].abs();
                let dqh = djh[q].abs();
                if dql > 0.0 || dqh > 0.0 {
                    let k_sup = inv_spow[q] * sup_hp(3 - q, w_lo, w_hi);
                    tot_lo += dql * k_sup;
                    tot_hi += dqh * k_sup;
                }
            }
        }

        let r4 = (rho * rho) * (rho * rho) * (1.0 + 32.0 * EPS);
        let bl = r4 * tot_lo;
        let bh = r4 * tot_hi;
        if bl.is_finite() && bh.is_finite() {
            Ok((bl, bh))
        } else {
            Err(TreasuryPhysicalError::Numerical)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quad_half_pieces(
    l: f64,
    u: f64,
    fl_lo: f64,
    fl_hi: f64,
    fm_lo: f64,
    fm_hi: f64,
    fu_lo: f64,
    fu_hi: f64,
    h_curv: f64,
) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let d = 0.5 * (u - l);
    let hd2 = 0.5 * h_curv * d * d * (1.0 + 4.0 * EPS);
    let gl_hi = fl_hi + hd2;
    let gu_hi = fu_hi + hd2;

    let pad = 8.0
        * EPS
        * (fl_lo
            .abs()
            .max(fl_hi.abs())
            .max(fm_lo.abs())
            .max(fm_hi.abs())
            .max(fu_lo.abs())
            .max(fu_hi.abs())
            + hd2);

    let lo1 = [
        (1.5 * fm_lo - 0.5 * gu_hi - 0.25 * hd2 - pad).next_down(),
        0.5 * (gu_hi - fm_lo) + 0.5 * hd2,
        -0.25 * hd2,
    ];
    let hi1 = [
        (0.5 * (fm_hi + gl_hi) - 0.25 * hd2 + pad).next_up(),
        0.5 * (fm_hi - gl_hi) + 0.5 * hd2,
        -0.25 * hd2,
    ];
    let lo2 = [
        (1.5 * fm_lo - 0.5 * gl_hi - 0.25 * hd2 - pad).next_down(),
        0.5 * (fm_lo - gl_hi) - 0.5 * hd2,
        -0.25 * hd2,
    ];
    let hi2 = [
        (0.5 * (fm_hi + gu_hi) - 0.25 * hd2 + pad).next_up(),
        0.5 * (gu_hi - fm_hi) - 0.5 * hd2,
        -0.25 * hd2,
    ];
    (lo1, hi1, lo2, hi2)
}

#[inline]
fn min_quad_unit(c: [f64; 3]) -> f64 {
    let mut mn = (c[0] - c[1] + c[2]).min(c[0] + c[1] + c[2]);
    if c[2] > 0.0 {
        let ts = -c[1] / (2.0 * c[2]);
        if -1.0 < ts && ts < 1.0 {
            mn = mn.min(c[0] + ts * (c[1] + ts * c[2]));
        }
    }
    mn - 8.0 * EPS * (c[0].abs() + c[1].abs() + c[2].abs())
}

#[derive(Clone, Copy)]
struct NodeEval {
    b_lo: f64,
    b_hi: f64,
    db: DerivBounds,
    best_issue: usize,
    c_lo: f64,
    c_hi: f64,
    dc: DerivBounds,
}

struct CellItem {
    priority_gap: f64,
    l: f64,
    u: f64,
    id: usize,
    pieces: Vec<Piece>,
    exact_issue: Option<usize>,
}

impl PartialEq for CellItem {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for CellItem {}
impl PartialOrd for CellItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CellItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority_gap
            .total_cmp(&other.priority_gap)
            .then_with(|| other.id.cmp(&self.id))
    }
}

pub(super) struct StageSpec {
    pub(super) y_theta_pos: bool,
    pub(super) rho_in: f64,
    pub(super) s_in: f64,
    pub(super) rho_next: f64,
    pub(super) s_next: f64,
    pub(super) rows_q: Vec<ExpRow>,
    // Current issues are the first rows of the reachable profile list.
    pub(super) issue_count: usize,
    pub(super) reachable_theta_rows: Vec<ExpRow>,
    pub(super) pos_theta_row: ExpRow,
    pub(super) pos_q_row: ExpRow,
}

#[allow(clippy::too_many_arguments)]
fn build_stage_enclosure(
    l_cut: f64,
    u_cut: f64,
    rows_theta: &[ExpRow],
    diff_matrix: &[Vec<Option<ExpRow>>],
    b_lag_enc: Option<&StageEnclosure>,
    rho_in: f64,
    s_in: f64,
    c_next: Option<&StageEnclosure>,
    rho_nx: f64,
    s_nx: f64,
    reach_rows: &[ExpRow],
    pos_row: &ExpRow,
    stage_disc_tol: f64,
    need_jumps: bool,
    work_used: &mut usize,
    max_work: usize,
) -> Result<StageEnclosure> {
    let need_deriv = b_lag_enc.is_some_and(|_| s_in > 0.0) || c_next.is_some_and(|_| s_nx > 0.0);
    let mut node_cache: BTreeMap<u64, NodeEval> = BTreeMap::new();

    let mut eval_node = |z: f64| -> Result<NodeEval> {
        let key = if z == 0.0 { 0 } else { z.to_bits() };
        if let Some(&cached) = node_cache.get(&key) {
            return Ok(cached);
        }
        let (b_lo, b_hi, db, best_issue) = if let Some(b_enc) = b_lag_enc {
            let (wl, wh, db) = b_enc.convolve_wide(rho_in, s_in, z, need_deriv)?;
            (outward(wl, false)?, outward(wh, true)?, db, 0)
        } else {
            let mut best = 0;
            let (mut blo, mut bhi, mut dblo, mut dbhi) = rows_theta[0].eval_with_deriv(z)?;
            let mut best_mid = 0.5 * (blo + bhi);
            for (i, r) in rows_theta.iter().enumerate().skip(1) {
                let (lo, hi, dl, dh) = r.eval_with_deriv(z)?;
                let mid = 0.5 * (lo + hi);
                if mid > best_mid {
                    best = i;
                    best_mid = mid;
                }
                blo = blo.max(lo);
                bhi = bhi.max(hi);
                if best == i {
                    dblo = dl;
                    dbhi = dh;
                }
            }
            (
                blo,
                bhi,
                DerivBounds {
                    lo_min: dblo,
                    lo_max: dbhi,
                    hi_min: dblo,
                    hi_max: dbhi,
                },
                best,
            )
        };

        let (c_lo, c_hi, dc) = if let Some(c_enc) = c_next {
            let (wl, wh, dc) = c_enc.convolve_wide(rho_nx, s_nx, z, need_deriv)?;
            (outward(wl, false)?, outward(wh, true)?, dc)
        } else {
            (f64::NEG_INFINITY, f64::NEG_INFINITY, DerivBounds::default())
        };

        let ev = NodeEval {
            b_lo,
            b_hi,
            db,
            best_issue,
            c_lo,
            c_hi,
            dc,
        };
        node_cache.insert(key, ev);
        Ok(ev)
    };

    let mut next_id = 0usize;
    let mut analyze_cell = |l: f64, u: f64, work_used: &mut usize| -> Result<CellItem> {
        if *work_used >= max_work {
            return Err(TreasuryPhysicalError::WorkLimit);
        }
        *work_used += 1;
        let id = next_id;
        next_id += 1;

        let m = 0.5 * (l + u);
        let d = 0.5 * (u - l);
        let nl = eval_node(l)?;
        let nm = eval_node(m)?;
        let nu = eval_node(u)?;

        let hb = if b_lag_enc.is_none() {
            let mut mx = 0.0f64;
            for r in rows_theta {
                mx = mx.max(r.neg_curv_bound(l, u)?);
            }
            mx
        } else {
            let mut sm = 0.0f64;
            for r in rows_theta {
                sm += r.neg_curv_bound(l, u)?;
            }
            sm
        };
        let (blo1, bhi1, blo2, bhi2) = quad_half_pieces(
            l, u, nl.b_lo, nl.b_hi, nm.b_lo, nm.b_hi, nu.b_lo, nu.b_hi, hb,
        );

        let mut only_b = c_next.is_none();
        let mut only_c = false;
        let mut hc = 0.0f64;
        let mut c_quads = ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);

        if c_next.is_some() {
            for r in reach_rows {
                hc += r.neg_curv_bound(l, u)?;
            }
            c_quads = quad_half_pieces(
                l, u, nl.c_lo, nl.c_hi, nm.c_lo, nm.c_hi, nu.c_lo, nu.c_hi, hc,
            );
            let b_minus_c1 = std::array::from_fn(|q| blo1[q] - c_quads.1[q]);
            let b_minus_c2 = std::array::from_fn(|q| blo2[q] - c_quads.3[q]);
            if min_quad_unit(b_minus_c1) >= 0.0 && min_quad_unit(b_minus_c2) >= 0.0 {
                only_b = true;
            } else {
                let c_minus_b1 = std::array::from_fn(|q| c_quads.0[q] - bhi1[q]);
                let c_minus_b2 = std::array::from_fn(|q| c_quads.2[q] - bhi2[q]);
                if min_quad_unit(c_minus_b1) >= 0.0 && min_quad_unit(c_minus_b2) >= 0.0 {
                    only_c = true;
                }
            }
        }

        let mass = phi_mass_wide(l, u).0.to_f64().max(0.0);
        let sup_phi = if l <= 0.0 && 0.0 <= u {
            INV_SQRT_2PI
        } else {
            norm_pdf(l.abs().min(u.abs()))
        };
        let upper_mass = ((u - l) * sup_phi).max(mass);
        let hermite_gaps =
            |hlo: &HermiteParams, hhi: &HermiteParams, deriv_rad: f64| -> (f64, f64) {
                let dfl = (hhi.fl - hlo.fl).max(0.0);
                let dfu = (hhi.fu - hlo.fu).max(0.0);
                let dq = (hhi.q - hlo.q).max(0.0);
                let stage_disc = upper_mass * ((1.0 / 6.0) * deriv_rad + (16.0 / 15.0) * dq);
                let tot = mass
                    * (0.5 * (dfl + dfu)
                        + (1.0 / 6.0)
                            * ((hhi.dul - hlo.dul).max(0.0) + (hlo.dur - hhi.dur).max(0.0))
                        + (8.0 / 15.0) * dq);
                (stage_disc.max(0.0), tot.max(0.0))
            };
        let quad_gaps =
            |plist: &[Piece], avg_nodal_width: f64, scale_mag: f64| -> Result<(f64, f64)> {
                let mut lo = Wide::ZERO;
                let mut hi = Wide::ZERO;
                for p in plist {
                    let (pl, ph, _) = integrate_piece_gaussian_wide(p, 0.0, 1.0, false)?;
                    lo = lo + pl;
                    hi = hi + ph;
                }
                let tot = outward(hi - lo, true)?.max(0.0);
                let floor = (avg_nodal_width + 32.0 * EPS * (1.0 + scale_mag)) * mass
                    + 4.0 * f64::MIN_POSITIVE;
                Ok(((tot - floor).max(0.0), tot))
            };

        if only_b {
            if b_lag_enc.is_none() {
                let bi = nm.best_issue;
                let mut dominated = true;
                for (i, maybe_diff) in diff_matrix[bi].iter().enumerate() {
                    if i == bi {
                        continue;
                    }
                    let dr = maybe_diff.as_ref().unwrap();
                    let hd = dr.neg_curv_bound(l, u)?;
                    let (dl0, dh0, _, _) = dr.eval_with_deriv(l)?;
                    let (dm0, dhm, _, _) = dr.eval_with_deriv(m)?;
                    let (du0, dhu, _, _) = dr.eval_with_deriv(u)?;
                    let (dlo1, _, dlo2, _) =
                        quad_half_pieces(l, u, dl0, dh0, dm0, dhm, du0, dhu, hd);
                    if min_quad_unit(dlo1) < 0.0 || min_quad_unit(dlo2) < 0.0 {
                        dominated = false;
                        break;
                    }
                }
                if dominated {
                    return Ok(CellItem {
                        priority_gap: 0.0,
                        l,
                        u,
                        id,
                        pieces: vec![Piece::Exp {
                            a: l,
                            b: u,
                            row: rows_theta[bi].clone(),
                        }],
                        exact_issue: Some(bi),
                    });
                }
            } else if let Some(b_enc) = b_lag_enc
                && s_in > 0.0
                && d >= 2e-4
            {
                let (m4l, m4h) = b_enc.d4_bounds_pair(rho_in, s_in, l, u)?;
                let d2 = d * d;
                let d4_24 = (d2 * d2) / 24.0 * (1.0 + 8.0 * EPS);
                let hlo = HermiteParams {
                    fl: nl.b_lo,
                    dul: d * nl.db.lo_min,
                    fu: nu.b_lo,
                    dur: d * nu.db.lo_max,
                    q: -(m4l * d4_24),
                };
                let hhi = HermiteParams {
                    fl: nl.b_hi,
                    dul: d * nl.db.hi_max,
                    fu: nu.b_hi,
                    dur: d * nu.db.hi_min,
                    q: m4h * d4_24,
                };
                let deriv_rad = d
                    * ((nl.db.lo_max - nl.db.lo_min).max(0.0)
                        + (nu.db.lo_max - nu.db.lo_min).max(0.0)
                        + (nl.db.hi_max - nl.db.hi_min).max(0.0)
                        + (nu.db.hi_max - nu.db.hi_min).max(0.0));
                let hp = vec![Piece::Hermite {
                    a: l,
                    b: u,
                    lo: hlo,
                    hi: hhi,
                }];
                let qp = vec![
                    Piece::Quad {
                        a: l,
                        b: m,
                        lo: blo1,
                        hi: bhi1,
                    },
                    Piece::Quad {
                        a: m,
                        b: u,
                        lo: blo2,
                        hi: bhi2,
                    },
                ];
                let nod =
                    0.25 * ((nl.b_hi - nl.b_lo) + 2.0 * (nm.b_hi - nm.b_lo) + (nu.b_hi - nu.b_lo));
                let b_mag = nl
                    .b_hi
                    .abs()
                    .max(nl.b_lo.abs())
                    .max(nu.b_hi.abs().max(nu.b_lo.abs()));
                let (dh, th) = hermite_gaps(&hlo, &hhi, deriv_rad);
                let (dq, tq) = quad_gaps(&qp, nod, b_mag)?;
                return if th <= tq {
                    Ok(CellItem {
                        priority_gap: dh,
                        l,
                        u,
                        id,
                        pieces: hp,
                        exact_issue: None,
                    })
                } else {
                    Ok(CellItem {
                        priority_gap: dq,
                        l,
                        u,
                        id,
                        pieces: qp,
                        exact_issue: None,
                    })
                };
            }
            let qp = vec![
                Piece::Quad {
                    a: l,
                    b: m,
                    lo: blo1,
                    hi: bhi1,
                },
                Piece::Quad {
                    a: m,
                    b: u,
                    lo: blo2,
                    hi: bhi2,
                },
            ];
            let nod =
                0.25 * ((nl.b_hi - nl.b_lo) + 2.0 * (nm.b_hi - nm.b_lo) + (nu.b_hi - nu.b_lo));
            let b_mag = nl
                .b_hi
                .abs()
                .max(nl.b_lo.abs())
                .max(nu.b_hi.abs().max(nu.b_lo.abs()));
            let (dq, _) = quad_gaps(&qp, nod, b_mag)?;
            return Ok(CellItem {
                priority_gap: dq,
                l,
                u,
                id,
                pieces: qp,
                exact_issue: None,
            });
        }

        if only_c {
            let c_enc = c_next.unwrap();
            if s_nx == 0.0 && rho_nx == 1.0 && l >= c_enc.l_cut && u <= c_enc.u_cut {
                // Zero-innovation deterministic transition: pass through an enclosing exact Exp piece directly!
                let idx = c_enc
                    .pieces
                    .partition_point(|p| p.bounds().1 < m)
                    .min(c_enc.pieces.len() - 1);
                if let Piece::Exp { a, b, row } = &c_enc.pieces[idx]
                    && *a <= l
                    && u <= *b
                {
                    return Ok(CellItem {
                        priority_gap: 0.0,
                        l,
                        u,
                        id,
                        pieces: vec![Piece::Exp {
                            a: l,
                            b: u,
                            row: row.clone(),
                        }],
                        exact_issue: None,
                    });
                }
            }
            let nod =
                0.25 * ((nl.c_hi - nl.c_lo) + 2.0 * (nm.c_hi - nm.c_lo) + (nu.c_hi - nu.c_lo));
            let c_mag = nl
                .c_hi
                .abs()
                .max(nl.c_lo.abs())
                .max(nu.c_hi.abs().max(nu.c_lo.abs()));
            let qp = vec![
                Piece::Quad {
                    a: l,
                    b: m,
                    lo: c_quads.0,
                    hi: c_quads.1,
                },
                Piece::Quad {
                    a: m,
                    b: u,
                    lo: c_quads.2,
                    hi: c_quads.3,
                },
            ];
            if s_nx > 0.0 && d >= 2e-4 {
                let (m4l, m4h) = c_enc.d4_bounds_pair(rho_nx, s_nx, l, u)?;
                let d2 = d * d;
                let d4_24 = (d2 * d2) / 24.0 * (1.0 + 8.0 * EPS);
                let hlo = HermiteParams {
                    fl: nl.c_lo,
                    dul: d * nl.dc.lo_min,
                    fu: nu.c_lo,
                    dur: d * nu.dc.lo_max,
                    q: -(m4l * d4_24),
                };
                let hhi = HermiteParams {
                    fl: nl.c_hi,
                    dul: d * nl.dc.hi_max,
                    fu: nu.c_hi,
                    dur: d * nu.dc.hi_min,
                    q: m4h * d4_24,
                };
                let deriv_rad = d
                    * ((nl.dc.lo_max - nl.dc.lo_min).max(0.0)
                        + (nu.dc.lo_max - nu.dc.lo_min).max(0.0)
                        + (nl.dc.hi_max - nl.dc.hi_min).max(0.0)
                        + (nu.dc.hi_max - nu.dc.hi_min).max(0.0));
                let hp = vec![Piece::Hermite {
                    a: l,
                    b: u,
                    lo: hlo,
                    hi: hhi,
                }];
                let (dh, th) = hermite_gaps(&hlo, &hhi, deriv_rad);
                let (dq, tq) = quad_gaps(&qp, nod, c_mag)?;
                if th <= tq {
                    return Ok(CellItem {
                        priority_gap: dh,
                        l,
                        u,
                        id,
                        pieces: hp,
                        exact_issue: None,
                    });
                }
                return Ok(CellItem {
                    priority_gap: dq,
                    l,
                    u,
                    id,
                    pieces: qp,
                    exact_issue: None,
                });
            }
            let (dq, _) = quad_gaps(&qp, nod, c_mag)?;
            return Ok(CellItem {
                priority_gap: dq,
                l,
                u,
                id,
                pieces: qp,
                exact_issue: None,
            });
        }

        let hu = hb.max(hc);
        let ul_lo = nl.b_lo.max(nl.c_lo);
        let ul_hi = nl.b_hi.max(nl.c_hi);
        let um_lo = nm.b_lo.max(nm.c_lo);
        let um_hi = nm.b_hi.max(nm.c_hi);
        let uu_lo = nu.b_lo.max(nu.c_lo);
        let uu_hi = nu.b_hi.max(nu.c_hi);
        let (ulo1, uhi1, ulo2, uhi2) =
            quad_half_pieces(l, u, ul_lo, ul_hi, um_lo, um_hi, uu_lo, uu_hi, hu);
        let up = vec![
            Piece::Quad {
                a: l,
                b: m,
                lo: ulo1,
                hi: uhi1,
            },
            Piece::Quad {
                a: m,
                b: u,
                lo: ulo2,
                hi: uhi2,
            },
        ];
        let nod = 0.25 * ((ul_hi - ul_lo) + 2.0 * (um_hi - um_lo) + (uu_hi - uu_lo));
        let u_mag = ul_hi
            .abs()
            .max(ul_lo.abs())
            .max(uu_hi.abs().max(uu_lo.abs()));
        let (du, _) = quad_gaps(&up, nod, u_mag)?;
        Ok(CellItem {
            priority_gap: du,
            l,
            u,
            id,
            pieces: up,
            exact_issue: None,
        })
    };

    let init_splits: Vec<(f64, f64)> = if max_work >= 16 {
        let n0 = 8usize;
        (0..n0)
            .map(|i| {
                let a = l_cut + (u_cut - l_cut) * (i as f64) / (n0 as f64);
                let b = if i + 1 == n0 {
                    u_cut
                } else {
                    l_cut + (u_cut - l_cut) * ((i + 1) as f64) / (n0 as f64)
                };
                (a, b)
            })
            .collect()
    } else if l_cut < 0.0 && 0.0 < u_cut && max_work >= 2 {
        vec![(l_cut, 0.0), (0.0, u_cut)]
    } else {
        vec![(l_cut, u_cut)]
    };

    let mut heap = BinaryHeap::with_capacity(64);
    let mut locked_cells: Vec<CellItem> = Vec::new();
    let mut disc_sum = 0.0f64;
    for (a, b) in init_splits {
        let item = analyze_cell(a, b, work_used)?;
        disc_sum += item.priority_gap;
        heap.push(item);
    }

    while disc_sum > stage_disc_tol {
        let Some(top) = heap.peek() else {
            break;
        };
        if top.priority_gap <= 0.0 {
            break;
        }
        let min_width = 16.0 * EPS * (1.0 + top.l.abs().max(top.u.abs()));
        if top.u - top.l <= min_width {
            locked_cells.push(heap.pop().unwrap());
            continue;
        }
        if max_work.saturating_sub(*work_used) < 2 {
            return Err(TreasuryPhysicalError::WorkLimit);
        }
        let item = heap.pop().unwrap();
        let mid = 0.5 * item.l + 0.5 * item.u;
        if !(item.l < mid && mid < item.u) {
            locked_cells.push(item);
            continue;
        }
        disc_sum = (disc_sum - item.priority_gap).max(0.0);
        let left = analyze_cell(item.l, mid, work_used)?;
        let right = analyze_cell(mid, item.u, work_used)?;
        disc_sum += left.priority_gap + right.priority_gap;
        heap.push(left);
        heap.push(right);
    }

    let mut cells: Vec<CellItem> = heap.into_vec();
    cells.extend(locked_cells);
    cells.sort_by(|a, b| a.l.total_cmp(&b.l));

    let mut merged: Vec<Piece> = Vec::with_capacity(cells.len());
    let mut prev_issue: Option<usize> = None;
    for cell in cells {
        if let (Some(iss), Some(last_iss)) = (cell.exact_issue, prev_issue)
            && iss == last_iss
            && let Some(Piece::Exp { b, .. }) = merged.last_mut()
        {
            *b = cell.u;
            continue;
        }
        prev_issue = cell.exact_issue;
        merged.extend(cell.pieces);
    }

    let upper_tail = if c_next.is_none() && b_lag_enc.is_none() && rows_theta.len() == 1 {
        rows_theta[0].clone()
    } else {
        pos_row.clone()
    };

    StageEnclosure::new(
        l_cut,
        u_cut,
        merged,
        rows_theta[0].clone(),
        upper_tail,
        need_jumps,
    )
}

fn build_diff_matrix(rows: &[ExpRow]) -> Result<Vec<Vec<Option<ExpRow>>>> {
    let n = rows.len();
    let mut out = vec![vec![None; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                out[i][j] = Some(rows[i].difference(&rows[j])?);
            }
        }
    }
    Ok(out)
}

/// Evaluates certified `(mid_100, rad_100, intervals_used)` in points per 100 contract face.
pub(super) fn solve_adapted_window(
    stages: &[StageSpec],
    options: GaussianEnvelopeOptions,
) -> Result<(Wide, Wide, usize)> {
    let mut total_work = 0usize;
    let mut target_scale = 0.25f64;
    loop {
        let rem_budget = options
            .max_intervals
            .checked_sub(total_work)
            .filter(|&r| r > 0)
            .ok_or(TreasuryPhysicalError::WorkLimit)?;
        let internal_opts = GaussianEnvelopeOptions {
            abs_tolerance: (options.abs_tolerance * target_scale).max(f64::MIN_POSITIVE),
            max_intervals: rem_budget,
        };
        let (mid, rad, used) =
            solve_adapted_window_once(stages, internal_opts, options.abs_tolerance)?;
        total_work = total_work
            .checked_add(used.max(1))
            .ok_or(TreasuryPhysicalError::WorkLimit)?;
        let rad_f = outward(rad, true)?;
        if rad_f <= options.abs_tolerance {
            return Ok((mid, rad, total_work));
        }
        if target_scale < 1e-3 {
            return Err(TreasuryPhysicalError::Numerical);
        }
        if options.max_intervals.saturating_sub(total_work) < 4 {
            return Err(TreasuryPhysicalError::WorkLimit);
        }
        target_scale *= 0.125;
    }
}

fn solve_adapted_window_once(
    stages: &[StageSpec],
    internal: GaussianEnvelopeOptions,
    outer_tol: f64,
) -> Result<(Wide, Wide, usize)> {
    let m = stages.len();
    let mut work_used = 0usize;

    // Choose tail cutoff pad so shifted exponential currency tails are well below outer_tol.
    let mut max_abs_m = 1.0f64;
    let mut max_abs_h = 0.0f64;
    for st in stages {
        for r in &st.reachable_theta_rows {
            for t in &r.terms {
                max_abs_m += t.m.abs();
                max_abs_h = max_abs_h.max(t.h.abs());
            }
        }
        for r in &st.rows_q {
            max_abs_h = max_abs_h.max(r.max_abs_h());
        }
    }
    let ratio = (outer_tol * 0.004 / max_abs_m.max(1.0)).clamp(1e-300, 0.25);
    let base_z = (-2.0 * ratio.ln()).sqrt().clamp(8.5, 36.5);
    let pad = base_z + max_abs_h + 1.25;

    let mut l_dom = vec![-pad; m];
    let mut u_dom = vec![pad; m];
    for j in 1..m {
        let r = stages[j - 1].rho_next;
        let s = stages[j - 1].s_next;
        let rl = (r * l_dom[j - 1]).min(r * u_dom[j - 1]);
        let ru = (r * l_dom[j - 1]).max(r * u_dom[j - 1]);
        l_dom[j] = (-pad).min(rl - pad * s);
        u_dom[j] = pad.max(ru + pad * s);
    }

    let stochastic_stages = stages
        .iter()
        .map(|st| usize::from(st.y_theta_pos) + usize::from(st.s_in > 0.0))
        .sum::<usize>()
        .max(1);
    let per_stage_tol =
        (internal.abs_tolerance / (stochastic_stages as f64)).max(f64::MIN_POSITIVE);

    let mut c_enc: Option<StageEnclosure> = None;
    let mut c_det_point: Option<(Wide, Wide)> = None;

    for j in (0..m).rev() {
        let st = &stages[j];
        let rows_theta = &st.reachable_theta_rows[..st.issue_count];
        let b_lag_enc = if st.s_in > 0.0 {
            let rl = (st.rho_in * l_dom[j]).min(st.rho_in * u_dom[j]);
            let ru = (st.rho_in * l_dom[j]).max(st.rho_in * u_dom[j]);
            let lq = (-pad).min(rl - pad * st.s_in);
            let uq = pad.max(ru + pad * st.s_in);
            let diff_q = build_diff_matrix(&st.rows_q)?;
            Some(build_stage_enclosure(
                lq,
                uq,
                &st.rows_q,
                &diff_q,
                None,
                1.0,
                0.0,
                None,
                1.0,
                0.0,
                &st.rows_q,
                &st.pos_q_row,
                per_stage_tol,
                st.y_theta_pos,
                &mut work_used,
                internal.max_intervals,
            )?)
        } else {
            None
        };

        if !st.y_theta_pos {
            if work_used >= internal.max_intervals {
                return Err(TreasuryPhysicalError::WorkLimit);
            }
            work_used += 1;

            let (b_lo, b_hi) = if let Some(b_enc) = &b_lag_enc {
                let (wl, wh, _) = b_enc.convolve_wide(0.0, 1.0, 0.0, false)?;
                (wl, wh)
            } else {
                let mut best_lo = Wide::ZERO;
                let mut best_hi = Wide::ZERO;
                for (idx, r) in rows_theta.iter().enumerate() {
                    let mut v = Wide::ZERO;
                    let mut rad = Wide::ZERO;
                    for t in &r.terms {
                        if t.h == 0.0 {
                            v = v + t.m_wide;
                            rad = rad + t.m_rad;
                        } else {
                            let arg = -0.5 * t.h * t.h;
                            let ex = Wide::from_log_product(1.0, arg);
                            let term = t.m_wide * ex;
                            v = v + term;
                            rad = rad
                                + abs(term) * ((10.0 + 3.0 * arg.abs()) * EPS)
                                + t.m_rad * abs(ex);
                        }
                    }
                    let lo = v - rad;
                    let hi = v + rad;
                    if idx == 0 {
                        best_lo = lo;
                        best_hi = hi;
                    } else {
                        if (lo - best_lo).hi > 0.0 {
                            best_lo = lo;
                        }
                        if (hi - best_hi).hi > 0.0 {
                            best_hi = hi;
                        }
                    }
                }
                (best_lo, best_hi)
            };

            let (u_lo, u_hi) = if j == m - 1 {
                (b_lo, b_hi)
            } else if let Some(next_enc) = &c_enc {
                let (cl, ch, _) = next_enc.convolve_wide(0.0, st.s_next, 0.0, false)?;
                let lo = if (cl - b_lo).hi > 0.0 { cl } else { b_lo };
                let hi = if (ch - b_hi).hi > 0.0 { ch } else { b_hi };
                (lo, hi)
            } else {
                let (cl, ch) = c_det_point.unwrap();
                let lo = if (cl - b_lo).hi > 0.0 { cl } else { b_lo };
                let hi = if (ch - b_hi).hi > 0.0 { ch } else { b_hi };
                (lo, hi)
            };

            c_enc = None;
            c_det_point = Some((u_lo, u_hi));
            continue;
        }

        let diff_th = build_diff_matrix(rows_theta)?;
        let need_jumps = j > 0 && stages[j - 1].y_theta_pos && stages[j - 1].s_next > 0.0;
        let enc = build_stage_enclosure(
            l_dom[j],
            u_dom[j],
            rows_theta,
            &diff_th,
            b_lag_enc.as_ref(),
            st.rho_in,
            st.s_in,
            c_enc.as_ref(),
            st.rho_next,
            st.s_next,
            &st.reachable_theta_rows,
            &st.pos_theta_row,
            per_stage_tol,
            need_jumps,
            &mut work_used,
            internal.max_intervals,
        )?;
        c_enc = Some(enc);
    }

    let (lo_w, hi_w) = if let Some((lo, hi)) = c_det_point {
        (lo, hi)
    } else {
        let enc0 = c_enc.as_ref().unwrap();
        let (lo, hi, _) = enc0.convolve_wide(0.0, 1.0, 0.0, false)?;
        (lo, hi)
    };

    let mid = (lo_w + hi_w) * 0.5;
    let rad = abs(hi_w - lo_w) * 0.5 + (abs(lo_w) + abs(hi_w)).scale_exp2(-94);
    Ok((mid, rad, work_used))
}
