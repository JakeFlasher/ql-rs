//! Cuchiero, Gazzani, Möller & Svaluto-Ferro (2025) Signature-Based Stochastic
//! Volatility (`SigVol`) for joint SPX and VIX pricing and calibration.
//!
//! Instantaneous volatility is a linear functional of the time-augmented Stratonovich
//! signature of a primary Ornstein–Uhlenbeck process $dX_t = -\lambda X_t\,dt + \eta\,dW_t$:
//! $$\sigma_t = \langle \ell, \operatorname{Sig}^{\le N}(t, X)_{0, t} \rangle.$$
//! By the shuffle product, $\sigma_t^2 = \langle \ell \mathbin{\sqcup\mkern-3.2mu\sqcup} \ell,
//! \operatorname{Sig}^{\le 2N}(t, X)_{0, t} \rangle$, yielding an exact closed
//! lower-triangular polynomial-signature generator $A$ and exact positive-semidefinite
//! quadratic form $\operatorname{VIX}_T^2(\omega) = \ell^\top Q(\omega; T, \Delta)\,\ell$.
//! SPX strips are priced via Romano–Touzi conditional Black–Scholes with martingale
//! control-variate renormalization, and joint SPX+VIX calibration lifts exact 1st- and
//! 2nd-order `<T: Real>` IFT sensitivities through damped Levenberg–Marquardt.

use crate::{cross_asset_model::apply_log_growth, short_rate::decay_integral_ratio};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, ScaledJetCoeff, TapeScope, sum_products};
use ql_math::{GaussianQuadratureRule, PhiloxRng, expm_real, levenberg_marquardt};
use std::{borrow::Cow, sync::OnceLock};
use thiserror::Error;

/// Maximum truncation level $N$ for full 2D time-augmented `(t, X_t)` signature models.
pub const MAX_SIG_VOL_LEVEL: usize = 3;

/// Maximum polynomial degree $D$ for pure-$X$ Ornstein–Uhlenbeck volatility models.
pub const MAX_PURE_X_DEGREE: usize = 5;

/// Smooth correlation bound $\rho_{\max} < 1$ used in $\rho(u) = \rho_{\max} \tanh(u)$.
pub const SIG_VOL_RHO_MAX: f64 = 0.995;

/// Maximum word length supported by 2D signature operations ($2 N_{\max} = 6$).
const MAX_SIG_WORD_DEGREE: usize = 2 * MAX_SIG_VOL_LEVEL;

/// Errors returned by signature-based stochastic volatility routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SignatureVolError {
    /// Financial, structural, or numerical input violated domain bounds.
    #[error("invalid signature-vol input: {0}")]
    InvalidInput(&'static str),
    /// Vector, signature, or matrix dimension did not match the requested truncation level.
    #[error("signature-vol dimension mismatch")]
    DimensionMismatch,
    /// Non-finite primal value or AD derivative lane encountered.
    #[error("non-finite signature-vol value: {0}")]
    NonFinite(&'static str),
    /// Joint calibration solver or IFT Hessian inversion failed.
    #[error("signature-vol calibration failed: {0}")]
    CalibrationFailed(String),
}

type SigResult<R> = Result<R, SignatureVolError>;

#[inline]
fn check_finite<T: Real>(x: T, msg: &'static str) -> SigResult<T> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(SignatureVolError::NonFinite(msg))
    }
}

#[inline]
fn check_pos<T: Real>(x: T, msg: &'static str) -> SigResult<T> {
    check_finite(x, msg)?;
    if x.val() > 0.0 {
        Ok(x)
    } else {
        Err(SignatureVolError::InvalidInput(msg))
    }
}

#[inline]
fn check_nonneg<T: Real>(x: T, msg: &'static str) -> SigResult<T> {
    check_finite(x, msg)?;
    if x.val() >= 0.0 {
        Ok(x)
    } else {
        Err(SignatureVolError::InvalidInput(msg))
    }
}

#[inline]
fn check_rho<T: Real>(rho: T) -> SigResult<T> {
    check_finite(rho, "rho must be finite")?;
    if rho.val().abs() < 1.0 {
        Ok(rho)
    } else {
        Err(SignatureVolError::InvalidInput("|rho| must be < 1"))
    }
}

// ============================================================================
// Alphabet {1, 2} Word Enumeration, Chen's Identity, Shuffle & Fawcett Formula
// ============================================================================

/// Total number of words of length `<= level` over the binary alphabet `{1, 2}`:
/// $D(N) = 2^{N + 1} - 1$ (`1, 3, 7, 15, 31, 63, 127` for `level = 0..=6`).
/// Saturates at `usize::MAX` for unrepresentable counts.
#[inline]
pub const fn signature_word_count(level: usize) -> usize {
    if level >= usize::BITS as usize - 1 {
        usize::MAX
    } else {
        (1usize << (level + 1)) - 1
    }
}

#[inline]
fn word_index_to_len_bits(index: usize) -> (usize, usize) {
    let Some(p) = index.checked_add(1) else {
        // The largest index is the first word of length usize::BITS.
        return (usize::BITS as usize, 0);
    };
    let len = (usize::BITS - 1 - p.leading_zeros()) as usize;
    let bits = p - (1usize << len);
    (len, bits)
}

#[inline]
const fn len_bits_to_word_index(len: usize, bits: usize) -> usize {
    ((1usize << len) - 1) + bits
}

/// Converts a word over alphabet `{1, 2}` (where `1 = t`, `2 = X_t`) to its canonical
/// length-lexicographic index (`[] -> 0`, `[1] -> 1`, `[2] -> 2`, `[1, 1] -> 3`, ...).
pub fn word_to_index(word: &[u8]) -> SigResult<usize> {
    if word.len() > 2 * MAX_PURE_X_DEGREE {
        return Err(SignatureVolError::InvalidInput(
            "word length exceeds maximum supported degree",
        ));
    }
    let mut bits = 0usize;
    for &letter in word {
        let bit = match letter {
            1 => 0usize,
            2 => 1usize,
            _ => {
                return Err(SignatureVolError::InvalidInput(
                    "signature alphabet letters must be 1 or 2",
                ));
            }
        };
        bits = (bits << 1) | bit;
    }
    Ok(len_bits_to_word_index(word.len(), bits))
}

/// Converts a canonical length-lexicographic word index back to its `{1, 2}` letters.
pub fn index_to_word(index: usize) -> Vec<u8> {
    let (len, bits) = word_index_to_len_bits(index);
    let mut out = Vec::with_capacity(len);
    for shift in (0..len).rev() {
        out.push((((bits >> shift) & 1) as u8) + 1);
    }
    out
}

fn checked_signature<T: Real>(data: Vec<T>) -> SigResult<Vec<T>> {
    if data.iter().all(Real::all_lanes_finite) {
        Ok(data)
    } else {
        Err(SignatureVolError::NonFinite("non-finite signature output"))
    }
}

// One coefficient of exp_tensor(t e₁ + x e_w), with w = 2 or 22.
// Form the whole product before rounding when the letters have very
// different units. Equivalent words then agree even for tiny prefixes.
fn tensor_term<T: Real>(t: T, a: usize, x: T, b: usize) -> T {
    const FACT: [f64; 7] = [1., 1., 2., 6., 24., 120., 720.];
    let mut factors = [T::one(); MAX_SIG_WORD_DEGREE];
    factors[..a].fill(t);
    factors[a..a + b].fill(x);
    sum_products(&[(ScaledJetCoeff::from_f64(1. / FACT[a + b]), factors)])
}

/// Exact Chen step tensor exponential $\exp_{\otimes}(\Delta t\,e_1 + \Delta X\,e_2)$
/// truncated at `level` (`<= 6`) for a linear segment $(\Delta t, \Delta X)$.
pub fn step_signature<T: Real>(dt: T, dx: T, level: usize) -> SigResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        if level > MAX_SIG_WORD_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "step_signature level exceeds 2 * MAX_SIG_VOL_LEVEL",
            ));
        }
        check_finite(dt, "dt must be finite")?;
        check_finite(dx, "dx must be finite")?;
        checked_signature(step_signature_unchecked(dt, dx, level))
    })
}

fn step_signature_unchecked<T: Real>(dt: T, dx: T, level: usize) -> Vec<T> {
    let dim = signature_word_count(level);
    let mut out = vec![T::zero(); dim];
    out[0] = T::one();
    let (a, b) = (dt.val().abs(), dx.val().abs());
    if level > 1 && a.min(b) < 1e-50 && a.max(b) > 1. {
        for (i, slot) in out.iter_mut().enumerate().skip(1) {
            let (len, bits) = word_index_to_len_bits(i);
            let nx = bits.count_ones() as usize;
            *slot = tensor_term(dt, len - nx, dx, nx);
        }
        return out;
    }
    for k in 1..=level {
        let inv_k = 1.0 / (k as f64);
        let prev_base = (1usize << (k - 1)) - 1;
        let cur_base = (1usize << k) - 1;
        let prev_count = 1usize << (k - 1);
        for b in 0..prev_count {
            let parent = out[prev_base + b] * inv_k;
            out[cur_base + (b << 1)] = parent * dt;
            out[cur_base + ((b << 1) | 1)] = parent * dx;
        }
    }
    out
}

/// Exact Chen tensor product $a \otimes b$ truncated at `level` (`<= 6`).
pub fn chen_multiply<T: Real>(a: &[T], b: &[T], level: usize) -> SigResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        if level > MAX_SIG_WORD_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "chen_multiply level exceeds 2 * MAX_SIG_VOL_LEVEL",
            ));
        }
        let dim = signature_word_count(level);
        if a.len() != dim || b.len() != dim {
            return Err(SignatureVolError::DimensionMismatch);
        }
        if a.iter().any(|x| !x.all_lanes_finite()) || b.iter().any(|x| !x.all_lanes_finite()) {
            return Err(SignatureVolError::NonFinite(
                "chen_multiply inputs must be finite",
            ));
        }
        checked_signature(chen_multiply_unchecked(a, b, level))
    })
}

fn chen_multiply_unchecked<T: Real>(a: &[T], b: &[T], level: usize) -> Vec<T> {
    let dim = signature_word_count(level);
    let mut out = vec![T::zero(); dim];
    out[0] = a[0] * b[0];
    for k in 1..=level {
        let base = (1usize << k) - 1;
        let count = 1usize << k;
        for bits in 0..count {
            let mut acc = T::zero();
            for r in 0..=k {
                let s = k - r;
                let pref_bits = bits >> s;
                let suff_mask = (1usize << s) - 1;
                let suff_bits = bits & suff_mask;
                let idx_a = len_bits_to_word_index(r, pref_bits);
                let idx_b = len_bits_to_word_index(s, suff_bits);
                acc += a[idx_a] * b[idx_b];
            }
            out[base + bits] = acc;
        }
    }
    out
}

fn shuffle_bits_rec(l1: usize, b1: usize, l2: usize, b2: usize, acc_bits: usize, out: &mut [f64]) {
    if l1 == 0 {
        out[(acc_bits << l2) | b2] += 1.0;
        return;
    }
    if l2 == 0 {
        out[(acc_bits << l1) | b1] += 1.0;
        return;
    }
    let top1 = (b1 >> (l1 - 1)) & 1;
    let rem1 = b1 & ((1usize << (l1 - 1)) - 1);
    shuffle_bits_rec(l1 - 1, rem1, l2, b2, (acc_bits << 1) | top1, out);

    let top2 = (b2 >> (l2 - 1)) & 1;
    let rem2 = b2 & ((1usize << (l2 - 1)) - 1);
    shuffle_bits_rec(l1, b1, l2 - 1, rem2, (acc_bits << 1) | top2, out);
}

/// Exact shuffle product $w_1 \mathbin{\sqcup\mkern-3.2mu\sqcup} w_2$ of two canonical word
/// indices over `{1, 2}`, returned as sorted coalesced `(word_index, multiplicity)` pairs.
pub fn shuffle_product_words(w1: usize, w2: usize) -> SigResult<Vec<(usize, f64)>> {
    let (l1, b1) = word_index_to_len_bits(w1);
    let (l2, b2) = word_index_to_len_bits(w2);
    let total_len = l1 + l2;
    if total_len > 2 * MAX_PURE_X_DEGREE {
        return Err(SignatureVolError::InvalidInput(
            "shuffle product total word length exceeds maximum supported degree",
        ));
    }
    let mut counts = vec![0.0_f64; 1usize << total_len];
    shuffle_bits_rec(l1, b1, l2, b2, 0, &mut counts);
    let base = (1usize << total_len) - 1;
    let mut terms = Vec::new();
    for (bits, &c) in counts.iter().enumerate() {
        if c != 0.0 {
            terms.push((base + bits, c));
        }
    }
    Ok(terms)
}

type ShuffleTerms = Vec<(usize, f64)>;
type ShuffleTable = Vec<Vec<ShuffleTerms>>;

/// Cached upper-triangular shuffle table for all word pairs `(a, b)` with `0 <= a <= b < D(MAX_SIG_VOL_LEVEL)`.
fn cached_shuffle_table() -> &'static [Vec<ShuffleTerms>] {
    static TABLE: OnceLock<ShuffleTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let d_max = signature_word_count(MAX_SIG_VOL_LEVEL);
        let mut tbl = vec![vec![Vec::new(); d_max]; d_max];
        for (a, row) in tbl.iter_mut().enumerate().take(d_max) {
            for (b, cell) in row.iter_mut().enumerate().take(d_max).skip(a) {
                *cell = shuffle_product_words(a, b).expect("valid shuffle pair");
            }
        }
        tbl
    })
}

/// Exact expected Stratonovich signature of `(t, eta * W_t)` on `[0, t]` via Fawcett's
/// formula $\exp_{\otimes}\!\big(t(e_1 + \frac{\eta^2}{2} e_{22})\big)$ up to `max_degree <= 6`.
pub fn expected_brownian_signature<T: Real>(t: T, eta: T, max_degree: usize) -> SigResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        if max_degree > MAX_SIG_WORD_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "expected_brownian_signature max_degree exceeds 2 * MAX_SIG_VOL_LEVEL",
            ));
        }
        check_nonneg(t, "expiry t must be >= 0")?;
        check_pos(eta, "eta must be > 0")?;

        let dim = signature_word_count(max_degree);
        let half_var = if max_degree >= 2 {
            sum_products(&[(ScaledJetCoeff::from_f64(0.5), [t, eta, eta])])
        } else {
            T::zero()
        };
        let mut out = vec![T::zero(); dim];
        for (idx, slot) in out.iter_mut().enumerate() {
            let (len, mut bits) = word_index_to_len_bits(idx);
            let mut pairs = 0;
            while bits != 0 {
                if bits & 1 == 0 {
                    bits >>= 1;
                } else if bits & 3 == 3 {
                    pairs += 1;
                    bits >>= 2;
                } else {
                    break;
                }
            }
            if bits == 0 {
                *slot = tensor_term(t, len - 2 * pairs, half_var, pairs);
            }
        }
        checked_signature(out)
    })
}

// ============================================================================
// Closed Lower-Triangular Polynomial-Signature Generator A & Propagators
// ============================================================================

/// Basis element $B(m, w) = X_t^m S_w(t)$ of the closed OU polynomial-signature space.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PolySigBasisElement {
    /// Monomial power $m \ge 0$ of $X_t$.
    pub power_m: usize,
    /// Canonical word index of $w$.
    pub word_index: usize,
    /// Word length $|w|$.
    pub word_len: usize,
    /// Bit encoding of $w$ (`0 = 1`, `1 = 2`).
    pub word_bits: usize,
}

/// Dimension $K(M) = 2^{M+2} - M - 3$ of the closed polynomial-signature basis
/// $\{X^m S_w : m + |w| \le M\}$ (`1, 11, 57, 247` for $M = 0, 2, 4, 6$).
/// Saturates at `usize::MAX` for unrepresentable counts.
#[inline]
pub const fn poly_sig_basis_dim(max_degree: usize) -> usize {
    if max_degree > usize::BITS as usize - 2 {
        usize::MAX
    } else {
        signature_word_count(max_degree + 1) - max_degree - 2
    }
}

/// O(1) index of $B(m, w)$ under `(m + |w|, |w|, bits(w))` ordering.
#[inline]
const fn poly_sig_index(m: usize, word_len: usize, word_bits: usize) -> usize {
    let d = m + word_len;
    let deg_offset = (1usize << (d + 1)) - 2 - d;
    let len_offset = (1usize << word_len) - 1;
    deg_offset + len_offset + word_bits
}

/// Enumerates the closed polynomial-signature basis ordered by `(m + |w|, |w|, bits)`.
pub fn poly_sig_basis(max_degree: usize) -> SigResult<Vec<PolySigBasisElement>> {
    if max_degree > MAX_SIG_WORD_DEGREE {
        return Err(SignatureVolError::InvalidInput(
            "poly_sig_basis max_degree exceeds 2 * MAX_SIG_VOL_LEVEL",
        ));
    }
    let mut basis = Vec::with_capacity(poly_sig_basis_dim(max_degree));
    for d in 0..=max_degree {
        for k in 0..=d {
            let m = d - k;
            let count = 1usize << k;
            for bits in 0..count {
                basis.push(PolySigBasisElement {
                    power_m: m,
                    word_index: len_bits_to_word_index(k, bits),
                    word_len: k,
                    word_bits: bits,
                });
            }
        }
    }
    Ok(basis)
}

#[derive(Clone, Copy)]
struct SparseLowerRow<T: Real> {
    cols: [usize; 6],
    vals: [T; 6],
    len: usize,
}

impl<T: Real> SparseLowerRow<T> {
    #[inline]
    fn empty() -> Self {
        Self {
            cols: [0; 6],
            vals: [T::zero(); 6],
            len: 0,
        }
    }

    #[inline]
    fn add_entry(&mut self, col: usize, val: T) {
        for idx in 0..self.len {
            if self.cols[idx] == col {
                self.vals[idx] += val;
                return;
            }
        }
        let pos = self.len;
        self.cols[pos] = col;
        self.vals[pos] = val;
        self.len = pos + 1;
    }
}

// Form ΔA directly. η² can overflow before multiplication by a
// short observation clock, while η²Δ and the propagator stay finite.
fn build_ou_poly_sig_sparse_rows<T: Real>(
    lambda: T,
    eta: T,
    delta: T,
    max_degree: usize,
) -> Vec<SparseLowerRow<T>> {
    let k_dim = poly_sig_basis_dim(max_degree);
    let mut rows = vec![SparseLowerRow::empty(); k_dim];
    let lambda = lambda * delta;
    let eta2 = sum_products(&[(ScaledJetCoeff::from_f64(1.), [eta, eta, delta])]);
    let half_eta2 = eta2 * 0.5;

    for d in 0..=max_degree {
        for k in 0..=d {
            let m = d - k;
            let count = 1usize << k;
            for bits in 0..count {
                let row_idx = poly_sig_index(m, k, bits);
                let row = &mut rows[row_idx];
                if m >= 1 {
                    row.add_entry(row_idx, -lambda * (m as f64));
                }
                if m >= 2 {
                    let c = (m * (m - 1)) as f64;
                    row.add_entry(poly_sig_index(m - 2, k, bits), half_eta2 * c);
                }
                if k >= 1 {
                    let last_bit = bits & 1;
                    let pref_bits = bits >> 1;
                    if last_bit == 0 {
                        row.add_entry(poly_sig_index(m, k - 1, pref_bits), delta);
                    } else {
                        row.add_entry(poly_sig_index(m + 1, k - 1, pref_bits), -lambda);
                        if k >= 2 && (bits & 3) == 3 {
                            row.add_entry(poly_sig_index(m, k - 2, bits >> 2), half_eta2);
                        }
                        if m >= 1 {
                            row.add_entry(
                                poly_sig_index(m - 1, k - 1, pref_bits),
                                eta2 * (m as f64),
                            );
                        }
                    }
                }
            }
        }
    }
    rows
}

fn build_pure_x_ou_sparse_rows<T: Real>(
    lambda: T,
    variance: T,
    center: T,
    max_power: usize,
) -> Vec<SparseLowerRow<T>> {
    let mut rows = vec![SparseLowerRow::empty(); max_power + 1];
    let half_eta2 = variance * 0.5;
    for (m, row) in rows.iter_mut().enumerate().take(max_power + 1) {
        if m >= 1 {
            row.add_entry(m, -lambda * (m as f64));
            if !crate::cos::passive_zero(center) {
                // Y = X - center has drift -λ(Y + center).
                row.add_entry(m - 1, -lambda * center * (m as f64));
            }
        }
        if m >= 2 {
            let c = (m * (m - 1)) as f64;
            row.add_entry(m - 2, half_eta2 * c);
        }
    }
    rows
}

#[inline]
const fn lt_idx(i: usize, j: usize) -> usize {
    (i * (i + 1)) / 2 + j
}

/// Exact scaling-and-squaring computation of $E(\Delta) = e^{\Delta A}$ and
/// $\Phi_1(\Delta) = \frac{1}{\Delta} \int_0^\Delta e^{s A}\,ds$ for a sparse
/// lower-triangular generator $A$. Smooth at $\lambda = 0$ and fully `<T: Real>` AD-safe.
fn lower_tri_expm_and_phi1<T: Real>(rows: &[SparseLowerRow<T>]) -> SigResult<(Vec<T>, Vec<T>)> {
    let n = rows.len();
    let packed_len = (n * (n + 1)) / 2;

    let mut norm_inf = 0.0_f64;
    for row in rows {
        let row_sum: f64 = row.vals.iter().take(row.len).map(|v| v.val().abs()).sum();
        if row_sum > norm_inf {
            norm_inf = row_sum;
        }
    }

    if !norm_inf.is_finite() {
        return Err(SignatureVolError::NonFinite(
            "generator norm overflow in scaling-and-squaring",
        ));
    }
    let s: u32 = if norm_inf <= 0.5 {
        0
    } else {
        let raw = (norm_inf / 0.5).log2().ceil();
        if !raw.is_finite() || raw > 60.0 {
            return Err(SignatureVolError::InvalidInput(
                "generator norm too large for scaling-and-squaring",
            ));
        }
        raw as u32
    };
    let h = 1. / ((1u64 << s) as f64);

    let mut e = vec![T::zero(); packed_len];
    let mut phi1 = vec![T::zero(); packed_len];
    let mut power = vec![T::zero(); packed_len];
    for i in 0..n {
        let diag = lt_idx(i, i);
        e[diag] = T::one();
        phi1[diag] = T::one();
        power[diag] = T::one();
    }

    let mut next_power = vec![T::zero(); packed_len];
    for deg in 1..=16usize {
        let scale = h / (deg as f64);
        let inv_deg_p1 = 1.0 / ((deg + 1) as f64);
        for (i, row) in rows.iter().enumerate() {
            let row_off = (i * (i + 1)) / 2;
            for j in 0..=i {
                let mut acc = T::zero();
                for entry in 0..row.len {
                    let c = row.cols[entry];
                    if c >= j {
                        acc += row.vals[entry] * power[lt_idx(c, j)];
                    }
                }
                let term = acc * scale;
                next_power[row_off + j] = term;
                e[row_off + j] += term;
                phi1[row_off + j] += term * inv_deg_p1;
            }
        }
        std::mem::swap(&mut power, &mut next_power);
    }

    let mut tmp_phi = vec![T::zero(); packed_len];
    let mut tmp_e = vec![T::zero(); packed_len];
    for _ in 0..s {
        for i in 0..n {
            let row_i = (i * (i + 1)) / 2;
            for j in 0..=i {
                let mut prod_phi = T::zero();
                let mut prod_e = T::zero();
                for k in j..=i {
                    let e_ik = e[row_i + k];
                    let kj = lt_idx(k, j);
                    prod_phi += e_ik * phi1[kj];
                    prod_e += e_ik * e[kj];
                }
                tmp_phi[row_i + j] = (phi1[row_i + j] + prod_phi) * 0.5;
                tmp_e[row_i + j] = prod_e;
            }
        }
        std::mem::swap(&mut phi1, &mut tmp_phi);
        std::mem::swap(&mut e, &mut tmp_e);
    }

    if e.iter().any(|x| !x.all_lanes_finite()) || phi1.iter().any(|x| !x.all_lanes_finite()) {
        return Err(SignatureVolError::NonFinite(
            "non-finite propagator output in scaling-and-squaring",
        ));
    }
    Ok((e, phi1))
}

fn unpack_lower_tri<T: Real + 'static>(packed: &[T], n: usize) -> DMatrix<T> {
    let mut mat = DMatrix::from_element(n, n, T::zero());
    for i in 0..n {
        let row_off = (i * (i + 1)) / 2;
        for j in 0..=i {
            mat[(i, j)] = packed[row_off + j];
        }
    }
    mat
}

/// Builds the exact closed lower-triangular polynomial-signature generator matrix $A$
/// on $\{B(m, w) = X_t^m S_w(t) : m + |w| \le \text{max\_degree}\}$ (`max_degree <= 6`).
pub fn build_ou_poly_sig_generator<T: Real + 'static>(
    lambda: T,
    eta: T,
    max_degree: usize,
) -> SigResult<DMatrix<T>> {
    TapeScope::rollback_on_err(|| {
        if max_degree > MAX_SIG_WORD_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "generator max_degree exceeds 2 * MAX_SIG_VOL_LEVEL",
            ));
        }
        check_nonneg(lambda, "lambda must be >= 0")?;
        check_pos(eta, "eta must be > 0")?;

        dense_ou_generator(lambda, eta, T::one(), max_degree)
    })
}

fn dense_ou_generator<T: Real + 'static>(
    lambda: T,
    eta: T,
    delta: T,
    max_degree: usize,
) -> SigResult<DMatrix<T>> {
    let rows = build_ou_poly_sig_sparse_rows(lambda, eta, delta, max_degree);
    let n = rows.len();
    let mut mat = DMatrix::from_element(n, n, T::zero());
    for (i, row) in rows.iter().enumerate() {
        for entry in 0..row.len {
            mat[(i, row.cols[entry])] =
                check_finite(row.vals[entry], "non-finite OU generator entry")?;
        }
    }
    Ok(mat)
}

/// Exact propagator $\exp(\Delta A)$ via `ql_math::expm_real` for `max_degree <= 4`
/// ($N \le 2$, $K \le 57$).
pub fn ou_signature_propagator_expm<T: Real + 'static>(
    lambda: T,
    eta: T,
    delta: T,
    max_degree: usize,
) -> SigResult<DMatrix<T>> {
    TapeScope::rollback_on_err(|| {
        if max_degree > 4 {
            return Err(SignatureVolError::InvalidInput(
                "ou_signature_propagator_expm supports max_degree <= 4",
            ));
        }
        check_nonneg(lambda, "lambda must be >= 0")?;
        check_pos(eta, "eta must be > 0")?;
        check_pos(delta, "delta must be > 0")?;

        let a = dense_ou_generator(lambda, eta, delta, max_degree)?;
        expm_real(&a)
            .map_err(|_| SignatureVolError::NonFinite("expm_real failed on OU signature generator"))
    })
}

/// Exact propagator pair `(E(delta), Phi_1(delta))` where $E(\Delta) = e^{\Delta A}$ and
/// $\Phi_1(\Delta) = \frac{1}{\Delta} \int_0^\Delta e^{s A}\,ds$, computed by degree-16
/// Taylor base step ($\|h A\|_\infty \le 0.5$) and lower-triangular scaling-and-squaring.
/// Supports up to `max_degree <= 6` ($N \le 3$, $K \le 247$), smooth at $\lambda = 0$.
pub fn ou_signature_time_averaged_propagator<T: Real + 'static>(
    lambda: T,
    eta: T,
    delta: T,
    max_degree: usize,
) -> SigResult<(DMatrix<T>, DMatrix<T>)> {
    TapeScope::rollback_on_err(|| {
        if max_degree > MAX_SIG_WORD_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "propagator max_degree exceeds 2 * MAX_SIG_VOL_LEVEL",
            ));
        }
        check_nonneg(lambda, "lambda must be >= 0")?;
        check_pos(eta, "eta must be > 0")?;
        check_pos(delta, "delta must be > 0")?;

        let rows = build_ou_poly_sig_sparse_rows(lambda, eta, delta, max_degree);
        let n = rows.len();
        let (e_packed, phi1_packed) = lower_tri_expm_and_phi1(&rows)?;
        Ok((
            unpack_lower_tri(&e_packed, n),
            unpack_lower_tri(&phi1_packed, n),
        ))
    })
}

/// Computes the exact symmetric $D(N) \times D(N)$ quadratic form matrix $Q(\omega; T, \Delta)$
/// such that $\operatorname{VIX}_T^2(\omega) = \ell^\top Q(\omega; T, \Delta)\,\ell \ge 0$.
pub fn vix2_quadratic_form_matrix<T: Real + 'static>(
    sig_2n_at_t: &[T],
    x_at_t: T,
    phi1_avg: &DMatrix<T>,
    level: usize,
) -> SigResult<DMatrix<T>> {
    TapeScope::rollback_on_err(|| {
        if level > MAX_SIG_VOL_LEVEL {
            return Err(SignatureVolError::InvalidInput(
                "level exceeds MAX_SIG_VOL_LEVEL",
            ));
        }
        let max_deg = 2 * level;
        let d_n = signature_word_count(level);
        let d_2n = signature_word_count(max_deg);
        let k_dim = poly_sig_basis_dim(max_deg);

        if sig_2n_at_t.len() != d_2n || phi1_avg.nrows() != k_dim || phi1_avg.ncols() != k_dim {
            return Err(SignatureVolError::DimensionMismatch);
        }
        check_finite(x_at_t, "x_at_t must be finite")?;
        if sig_2n_at_t.iter().any(|x| !x.all_lanes_finite())
            || phi1_avg.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(SignatureVolError::NonFinite(
                "vix2_quadratic_form_matrix inputs must be finite",
            ));
        }

        let avg = average_signature(sig_2n_at_t, x_at_t, level, |i, j| phi1_avg[(i, j)]);
        let entries = checked_signature(symmetric_vix_matrix(&avg, level))?;
        Ok(DMatrix::from_vec(d_n, d_n, entries))
    })
}

// Chen's identity joins the realized signature to the conditional average
// over the VIX window. Full and packed matrices use the same basis.
fn average_signature<T: Real>(
    sig: &[T],
    x: T,
    level: usize,
    phi: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let degree = 2 * level;
    let mut x_pows = [T::one(); MAX_SIG_WORD_DEGREE + 1];
    for m in 1..=degree {
        x_pows[m] = x_pows[m - 1] * x;
    }
    let mut psi_bar = vec![T::zero(); signature_word_count(degree)];
    for (word, slot) in psi_bar.iter_mut().enumerate() {
        let (len, bits) = word_index_to_len_bits(word);
        let row = poly_sig_index(0, len, bits);
        for (m, &power) in x_pows.iter().enumerate().take(len + 1) {
            *slot += phi(row, poly_sig_index(m, 0, 0)) * power;
        }
    }
    chen_multiply_unchecked(sig, &psi_bar, degree)
}

fn packed_average<T: Real>(sig: &[f64], x: f64, phi: &[T], level: usize) -> Vec<T> {
    let sig = sig.iter().copied().map(T::from_f64).collect::<Vec<_>>();
    average_signature(&sig, T::from_f64(x), level, |i, j| phi[lt_idx(i, j)])
}

fn for_each_vix_entry<T: Real>(avg: &[T], level: usize, mut visit: impl FnMut(usize, usize, T)) {
    let d = signature_word_count(level);
    let shuffles = cached_shuffle_table();
    for (a, row) in shuffles.iter().enumerate().take(d) {
        for (b, terms) in row.iter().enumerate().take(d).skip(a) {
            let mut entry = T::zero();
            for &(word, coeff) in terms {
                entry += avg[word] * coeff;
            }
            visit(a, b, entry);
        }
    }
}

fn symmetric_vix_matrix<T: Real>(avg: &[T], level: usize) -> Vec<T> {
    let d = signature_word_count(level);
    let mut q = vec![T::zero(); d * d];
    for_each_vix_entry(avg, level, |i, j, v| {
        q[i * d + j] = v;
        q[j * d + i] = v;
    });
    q
}

fn vix2_from_packed_phi1<T: Real>(sig: &[f64], x: f64, phi: &[T], level: usize, ell: &[T]) -> T {
    let avg = packed_average(sig, x, phi, level);
    let mut value = T::zero();
    for_each_vix_entry(&avg, level, |i, j, v| {
        let term = ell[i] * ell[j] * v;
        value += if i == j { term } else { term * 2. };
    });
    value
}

// ============================================================================
// Pure-X OU Polynomial Volatility Model (Stein-Stein D=1 to Quintic OU D=5)
// ============================================================================

/// Cached 64-point probabilists' Gauss–Hermite quadrature rule for $Z \sim \mathcal{N}(0, 1)$.
fn cached_gh64() -> &'static GaussianQuadratureRule {
    static GH64: OnceLock<GaussianQuadratureRule> = OnceLock::new();
    GH64.get_or_init(|| {
        ql_math::probabilist_gauss_hermite(64).expect("64-point Gauss-Hermite rule")
    })
}

/// Smooth symmetric call/put payoff maintaining exact put–call parity $c_\varepsilon - p_\varepsilon = v - K$
/// identically for every $\varepsilon \ge 0$.
#[inline]
fn smooth_vix_call_put<T: Real>(vix: T, strike: T, eps: f64) -> (T, T) {
    let diff = vix - strike;
    if eps == 0.0 {
        return (diff.max_val(T::zero()), (-diff).max_val(T::zero()));
    }
    // Compute the smaller payoff, then add intrinsic value on the other side.
    let small = ql_ad::smooth_positive_part(-diff.abs(), eps).0;
    if diff.val() >= 0. {
        (diff + small, small)
    } else {
        (small, small - diff)
    }
}

/// Derivative of [`smooth_vix_call_put`] with respect to `vix`.
#[inline]
fn smooth_vix_payoff_dv<T: Real>(vix: T, strike: T, is_call: bool, eps: f64) -> T {
    if is_call {
        ql_ad::smooth_positive_part(vix - strike, eps).1
    } else {
        -ql_ad::smooth_positive_part(strike - vix, eps).1
    }
}

/// Pure-$X$ Ornstein–Uhlenbeck polynomial stochastic volatility model:
/// $$\sigma_t = \sum_{k=0}^D c_k X_t^k, \qquad dX_t = -\lambda X_t\,dt + \eta\,dW_t, \quad X_0 = 0,$$
/// supporting up to quintic OU ($D \le 5$). Equivalent to a signature model with
/// $\ell_{2^{\otimes k}} = k!\,c_k$.
#[derive(Clone, Debug, PartialEq)]
pub struct PureOuPolynomialVolModel<T: Real = f64> {
    /// Polynomial coefficients `[c_0, c_1, ..., c_D]` (`1 <= len <= MAX_PURE_X_DEGREE + 1`).
    pub coeffs: Vec<T>,
    /// Mean-reversion rate $\lambda \ge 0$ ($\lambda = 0$ reduces to scaled Brownian motion).
    pub lambda: T,
    /// OU diffusion scale $\eta > 0$.
    pub eta: T,
    /// Spot–vol correlation $|\rho| < 1$.
    pub rho: T,
}

impl<T: Real> PureOuPolynomialVolModel<T> {
    /// Validates parameters and degree bounds.
    pub fn validate(&self) -> SigResult<()> {
        if self.coeffs.is_empty() || self.coeffs.len() - 1 > MAX_PURE_X_DEGREE {
            return Err(SignatureVolError::InvalidInput(
                "PureOuPolynomialVolModel degree must lie in 0..=MAX_PURE_X_DEGREE",
            ));
        }
        if self.coeffs.iter().any(|c| !c.all_lanes_finite()) {
            return Err(SignatureVolError::NonFinite(
                "PureOuPolynomialVolModel coefficients must be finite",
            ));
        }
        check_nonneg(self.lambda, "lambda must be >= 0")?;
        check_pos(self.eta, "eta must be > 0")?;
        check_rho(self.rho)?;
        Ok(())
    }

    /// Converts a pure-$X$ polynomial of degree $D \le \text{MAX\_SIG\_VOL\_LEVEL}$ into
    /// its exact equivalent 2D signature weight vector $\ell$ (`ell_{2^{\otimes k}} = k! c_k`).
    pub fn to_signature_ell(&self, level: usize) -> SigResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let deg = self.coeffs.len() - 1;
            if level > MAX_SIG_VOL_LEVEL || deg > level {
                return Err(SignatureVolError::InvalidInput(
                    "signature level must satisfy deg <= level <= MAX_SIG_VOL_LEVEL",
                ));
            }
            let mut ell = vec![T::zero(); signature_word_count(level)];
            let mut fact = 1.0_f64;
            for (k, &c_k) in self.coeffs.iter().enumerate() {
                if k >= 2 {
                    fact *= k as f64;
                }
                let word_bits = (1usize << k) - 1; // all 2s
                let idx = len_bits_to_word_index(k, word_bits);
                ell[idx] = check_finite(c_k * fact, "non-finite signature coefficient")?;
            }
            Ok(ell)
        })
    }

    /// Exact coefficients $[a_0, \dots, a_{2D}]$ of the conditional $\operatorname{VIX}_T^2(x)
    /// = \sum_{j=0}^{2D} a_j x^j$ polynomial over window `vix_window` ($\Delta > 0$), computed
    /// via the fast $(2D+1)\times(2D+1)$ OU monomial generator.
    pub fn vix2_polynomial_coeffs(&self, vix_window: T) -> SigResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            check_pos(vix_window, "vix_window must be > 0")?;

            let scale = self.state_scale(vix_window).max(1.);
            let mut out = self.conditional_polynomial(vix_window, scale, T::zero())?;
            if scale != 1. {
                for (j, slot) in out.iter_mut().enumerate() {
                    for _ in 0..j {
                        *slot /= T::from_f64(scale);
                    }
                    check_finite(*slot, "non-finite VIX² polynomial coefficient")?;
                }
            }
            Ok(out)
        })
    }

    fn state_scale(&self, t: T) -> f64 {
        (self.eta.val() * t.val().sqrt()).clamp(f64::MIN_POSITIVE, f64::MAX)
    }

    fn scaled_variance(&self, t: T, scale: f64) -> T {
        let w = ScaledJetCoeff::from_f64(scale);
        sum_products(&[(
            ScaledJetCoeff::from_f64(1.) / w / w,
            [self.eta, self.eta, t],
        )])
    }

    // Work in unit time and Y = X/scale − center. Transform the
    // volatility polynomial before squaring it to preserve the units.
    fn conditional_polynomial(&self, vix_window: T, scale: f64, center: T) -> SigResult<Vec<T>> {
        let mut coeffs = self.coeffs.clone();
        let scale_t = T::from_f64(scale);
        for (i, a) in coeffs.iter_mut().enumerate() {
            for _ in 0..i {
                *a *= scale_t;
            }
        }
        if !crate::cos::passive_zero(center) {
            for start in (0..coeffs.len() - 1).rev() {
                for j in start..coeffs.len() - 1 {
                    coeffs[j] = coeffs[j + 1].mul_add(center, coeffs[j]);
                }
            }
        }
        let max_pow = 2 * (coeffs.len() - 1);
        let mut sq = vec![T::zero(); max_pow + 1];
        for (i, &ci) in coeffs.iter().enumerate() {
            for (j, &cj) in coeffs.iter().enumerate() {
                sq[i + j] += ci * cj;
            }
        }
        let rows = build_pure_x_ou_sparse_rows(
            self.lambda * vix_window,
            self.scaled_variance(vix_window, scale),
            center,
            max_pow,
        );
        let (_, phi1) = lower_tri_expm_and_phi1(&rows)?;

        let mut out = vec![T::zero(); max_pow + 1];
        for (j, slot) in out.iter_mut().enumerate().take(max_pow + 1) {
            let mut acc = T::zero();
            for (m, &bm) in sq.iter().enumerate().take(max_pow + 1).skip(j) {
                acc += bm * phi1[lt_idx(m, j)];
            }
            *slot = check_finite(acc, "non-finite VIX² polynomial coefficient")?;
        }
        Ok(out)
    }

    /// Exact pointwise conditional $\operatorname{VIX}_T^2(x)$ at state $X_T = x$.
    pub fn vix2_at_state(&self, x_t: T, vix_window: T) -> SigResult<T> {
        TapeScope::rollback_on_err(|| {
            check_finite(x_t, "x_t must be finite")?;
            self.validate()?;
            check_pos(vix_window, "vix_window must be > 0")?;
            // Near a root in a short window, translate to the current
            // state to keep the small innovation term.
            let scale = self.state_scale(vix_window).max(x_t.val().abs());
            let x = x_t / scale;
            let center = if self.lambda.val() * vix_window.val() < 0.25 {
                x
            } else {
                T::zero()
            };
            let coeffs = self.conditional_polynomial(vix_window, scale, center)?;
            let acc = coeffs
                .iter()
                .rev()
                .fold(T::zero(), |a, &b| a * (x - center) + b);
            check_finite(acc, "non-finite VIX² at state")
        })
    }

    /// Exact 64-point probabilists' Gauss–Hermite VIX futures and options strip pricer
    /// for pure-$X$ OU polynomial models (Stein–Stein through quintic OU).
    /// Supports full analytic `<T: Real>` AD with respect to `(coeffs, lambda, eta, expiry,
    /// vix_window, strikes, discount_factor)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_price_vix_strip_gauss_hermite(
        &self,
        expiry: T,
        vix_window: T,
        strikes: &[T],
        discount_factor: T,
        vix_scale: f64,
        payoff_smoothing_eps: f64,
    ) -> SigResult<VixStripResult<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            check_pos(expiry, "expiry must be > 0")?;
            check_pos(vix_window, "vix_window must be > 0")?;
            check_pos(discount_factor, "discount_factor must be > 0")?;
            check_pos(vix_scale, "vix_scale must be > 0")?;
            check_nonneg(payoff_smoothing_eps, "payoff_smoothing_eps must be >= 0")?;
            for &k in strikes {
                check_pos(k, "VIX strike must be > 0")?;
            }

            let scale = self.state_scale(expiry).max(self.state_scale(vix_window));
            let poly = self.conditional_polynomial(vix_window, scale, T::zero())?;
            let std_x_t = (self.scaled_variance(expiry, scale)
                * decay_integral_ratio(self.lambda * expiry * 2.0))
            .sqrt();
            check_finite(std_x_t, "non-finite OU standard deviation")?;
            let gh = cached_gh64();
            let nodes = gh.nodes().iter().zip(gh.weights()).map(|(&z, &weight)| {
                let x = std_x_t * z;
                let vix2 = poly.iter().rev().fold(T::zero(), |acc, &a| acc * x + a);
                Ok((vix2, weight))
            });
            vix_strip_from_nodes(
                nodes,
                strikes,
                discount_factor,
                vix_scale,
                payoff_smoothing_eps,
            )
        })
    }
}

// ============================================================================
// Signature Volatility Model & Precomputed Antithetic Path Bank
// ============================================================================

/// Full 2D time-augmented signature stochastic volatility model:
/// $\sigma_t = \langle \ell, \operatorname{Sig}^{\le N}(t, X)_{0, t} \rangle$ with
/// $dX_t = -\lambda X_t\,dt + \eta\,dW_t$ ($X_0 = 0$) and spot–vol correlation $\rho$.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureVolModel<T: Real = f64> {
    /// Linear signature functional weights $\ell \in \mathbb{R}^{D(N)}$.
    pub ell: Vec<T>,
    /// Spot–volatility Brownian correlation $|\rho| < 1$.
    pub rho: T,
    /// Primary OU mean-reversion rate $\lambda \ge 0$.
    pub lambda: T,
    /// Primary OU diffusion scale $\eta > 0$.
    pub eta: T,
    /// Truncation level $N \in \{0, 1, 2, 3\}$.
    pub level: usize,
}

impl<T: Real> SignatureVolModel<T> {
    /// Validates model dimension, finiteness, and financial domain bounds.
    pub fn validate(&self) -> SigResult<()> {
        if self.level > MAX_SIG_VOL_LEVEL {
            return Err(SignatureVolError::InvalidInput(
                "level exceeds MAX_SIG_VOL_LEVEL",
            ));
        }
        if self.ell.len() != signature_word_count(self.level) {
            return Err(SignatureVolError::DimensionMismatch);
        }
        if self.ell.iter().any(|x| !x.all_lanes_finite()) {
            return Err(SignatureVolError::NonFinite("ell weights must be finite"));
        }
        check_rho(self.rho)?;
        check_nonneg(self.lambda, "lambda must be >= 0")?;
        check_pos(self.eta, "eta must be > 0")?;
        Ok(())
    }
}

/// Cancellation-free evaluation of $\phi(2x) - \phi(x)^2$ where $\phi(x) = (1 - e^{-x})/x$.
/// Identically $0$ at $x = 0$ and strictly positive for $x > 0$.
fn ou_residual_var_ratio(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x.abs() < 0.25 {
        // Exact Taylor expansion of sum_{m>=2} (2^m/(m+1)! - sum_{j=0}^m 1/((j+1)!(m-j+1)!)) (-x)^m
        let mut fact = [1.0_f64; 16];
        for k in 1..16 {
            fact[k] = fact[k - 1] * (k as f64);
        }
        let mut sum = 0.0_f64;
        let mut neg_x_pow = (-x) * (-x);
        for m in 2..=13usize {
            let term1 = (1u64 << m) as f64 / fact[m + 1];
            let mut conv = 0.0_f64;
            for j in 0..=m {
                conv += 1.0 / (fact[j + 1] * fact[m - j + 1]);
            }
            sum += (term1 - conv) * neg_x_pow;
            neg_x_pow *= -x;
        }
        sum.max(0.0)
    } else {
        let phi_x = decay_integral_ratio(x);
        let phi_2x = decay_integral_ratio(2.0 * x);
        (phi_2x - phi_x * phi_x).max(0.0)
    }
}

/// Joint transition for the driving Brownian motion and the OU process.
#[derive(Clone, Copy)]
struct OuStep {
    dt: f64,
    decay: f64,
    sqrt_dt: f64,
    c1: f64,
    c2: f64,
}

impl OuStep {
    fn new(lambda: f64, eta: f64, dt: f64) -> SigResult<Self> {
        let sqrt_dt = dt.sqrt();
        let x = lambda * dt;
        let c1 = eta * sqrt_dt * decay_integral_ratio(x);
        let c2 = eta * sqrt_dt * ou_residual_var_ratio(x).sqrt();
        if !x.is_finite() || !c1.is_finite() || !c2.is_finite() {
            return Err(SignatureVolError::NonFinite("non-finite OU transition"));
        }
        Ok(Self {
            dt,
            decay: (-x).exp(),
            sqrt_dt,
            c1,
            c2,
        })
    }

    fn innovations(self, rng: PhiloxRng, pair: usize, k: usize) -> (f64, f64) {
        let [z1, z2, _, _] = rng.normal4(pair as u64, k as u32);
        (self.sqrt_dt * z1, self.c1 * z1 + self.c2 * z2)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FrozenOuInputs {
    lambda: f64,
    eta: f64,
    seed: u64,
    time_grid: Box<[f64]>,
}

/// Deterministic `PhiloxRng` antithetic Monte Carlo path bank storing precomputed
/// `(X_t, dW_t, Sig^{<= N}(t, X)_{0, t})` trajectories at frozen `(lambda, eta)` on a
/// fixed `f64` time grid for fast pricing and calibration.
/// Off-grid expiries reuse the cell's normal draws for a shorter final step.
/// For jointly sampled observations, include each observation time in the grid.
/// Checked queries reject edits to the simulation inputs after paths are drawn.
///
/// # AD Contract
/// Because the underlying OU trajectories are frozen at `(bank.lambda, bank.eta)` on a
/// fixed `f64` time grid, pricing and calibration entry points using `SignaturePathBank`
/// deliver exact `<T: Real>` derivatives with respect to `(ell, rho, spot, strikes, rate,
/// dividend, vix_window, discount_factor, market_prices)` and explicitly reject active
/// derivative lanes on `model.lambda`, `model.eta`, or `expiry` with
/// [`SignatureVolError::InvalidInput`] (with zero leaked tape ops). For full analytic
/// `<T: Real>` AD with respect to `(lambda, eta, expiry)`, use [`PureOuPolynomialVolModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct SignaturePathBank {
    pub lambda: f64,
    pub eta: f64,
    pub level: usize,
    pub time_grid: Vec<f64>,
    pub n_paths: usize,
    pub seed: u64,
    frozen: FrozenOuInputs,
    x_paths: Vec<f64>,
    dw_paths: Vec<f64>,
    sig_n_paths: Vec<f64>,
}

impl SignaturePathBank {
    fn check_grid(grid: &[f64]) -> SigResult<()> {
        if grid.first() != Some(&0.0) {
            return Err(SignatureVolError::InvalidInput(
                "time_grid must start at 0.0",
            ));
        }
        if grid.windows(2).any(|w| !w[1].is_finite() || w[1] <= w[0]) {
            return Err(SignatureVolError::InvalidInput(
                "time_grid must be finite and strictly increasing",
            ));
        }
        Ok(())
    }

    fn check_dimensions(n_steps: usize, n_paths: usize, level: usize) -> SigResult<usize> {
        if level > MAX_SIG_VOL_LEVEL {
            return Err(SignatureVolError::InvalidInput(
                "level exceeds MAX_SIG_VOL_LEVEL",
            ));
        }
        if n_paths < 2 || !n_paths.is_multiple_of(2) {
            return Err(SignatureVolError::InvalidInput(
                "n_paths must be an even integer >= 2 for antithetic pairing",
            ));
        }
        if n_steps == 0 || u32::try_from(n_steps - 1).is_err() {
            return Err(SignatureVolError::InvalidInput(
                "steps must be nonempty and fit the Philox counter",
            ));
        }
        let dim = signature_word_count(level);
        let count = n_steps
            .checked_add(1)
            .and_then(|n| n.checked_mul(n_paths))
            .and_then(|n| n.checked_mul(dim));
        if count.is_none_or(|n| n > isize::MAX as usize / size_of::<f64>()) {
            return Err(SignatureVolError::DimensionMismatch);
        }
        Ok(dim)
    }

    /// Simulates an even number `n_paths >= 2` of antithetic OU paths on a uniform time
    /// grid `[0, t_max]` with `n_steps >= 1` steps.
    pub fn try_simulate_uniform(
        lambda: f64,
        eta: f64,
        t_max: f64,
        n_steps: usize,
        n_paths: usize,
        level: usize,
        seed: u64,
    ) -> SigResult<Self> {
        check_pos(t_max, "t_max must be > 0")?;
        Self::check_dimensions(n_steps, n_paths, level)?;
        let mut grid = Vec::with_capacity(n_steps + 1);
        for k in 0..=n_steps {
            grid.push(t_max * (k as f64) / (n_steps as f64));
        }
        Self::try_simulate_on_grid(lambda, eta, grid, n_paths, level, seed)
    }

    /// Simulates an even number `n_paths >= 2` of antithetic OU paths on an explicit
    /// strictly increasing `time_grid` starting at `0.0`.
    pub fn try_simulate_on_grid(
        lambda: f64,
        eta: f64,
        time_grid: Vec<f64>,
        n_paths: usize,
        level: usize,
        seed: u64,
    ) -> SigResult<Self> {
        check_nonneg(lambda, "lambda must be >= 0")?;
        check_pos(eta, "eta must be > 0")?;
        let n_nodes = time_grid.len();
        let n_steps = n_nodes.saturating_sub(1);
        let d_n = Self::check_dimensions(n_steps, n_paths, level)?;
        Self::check_grid(&time_grid)?;
        let steps = time_grid
            .windows(2)
            .map(|w| OuStep::new(lambda, eta, w[1] - w[0]))
            .collect::<SigResult<Vec<_>>>()?;

        let mut x_paths = vec![0.0_f64; n_paths * n_nodes];
        let mut dw_paths = vec![0.0_f64; n_paths * n_steps];
        let mut sig_n_paths = vec![0.0_f64; n_paths * n_nodes * d_n];
        let rng = PhiloxRng::new(seed);

        for p in (0..n_paths).step_by(2) {
            sig_n_paths[p * n_nodes * d_n] = 1.0;
            sig_n_paths[(p + 1) * n_nodes * d_n] = 1.0;
            for (k, step) in steps.iter().enumerate() {
                let (dw, xi) = step.innovations(rng, p / 2, k);
                for (path, dw, xi) in [(p, dw, xi), (p + 1, -dw, -xi)] {
                    let node = path * n_nodes + k;
                    let x = x_paths[node];
                    let next = step.decay * x + xi;
                    dw_paths[path * n_steps + k] = dw;
                    x_paths[node + 1] = next;
                    let inc = step_signature_unchecked(step.dt, next - x, level);
                    let off = (node + 1) * d_n;
                    let sig = chen_multiply_unchecked(&sig_n_paths[off - d_n..off], &inc, level);
                    if !next.is_finite() || sig.iter().any(|v| !v.is_finite()) {
                        return Err(SignatureVolError::NonFinite("non-finite signature path"));
                    }
                    sig_n_paths[off..off + d_n].copy_from_slice(&sig);
                }
            }
        }

        Ok(Self {
            frozen: FrozenOuInputs {
                lambda,
                eta,
                seed,
                time_grid: time_grid.as_slice().into(),
            },
            lambda,
            eta,
            level,
            time_grid,
            n_paths,
            seed,
            x_paths,
            dw_paths,
            sig_n_paths,
        })
    }

    /// Number of time steps in the grid.
    #[inline]
    pub fn n_steps(&self) -> usize {
        self.time_grid.len().saturating_sub(1)
    }

    /// Terminal horizon $T_{\max}$ of the path bank.
    #[inline]
    pub fn t_max(&self) -> f64 {
        *self.time_grid.last().unwrap_or(&0.0)
    }

    /// Returns $X_{t_{\text{step}}}$ on path `path`.
    #[inline]
    pub fn path_state_at_step(&self, path: usize, step: usize) -> f64 {
        let n_nodes = self.time_grid.len();
        self.x_paths[path * n_nodes + step]
    }

    /// Returns $\operatorname{Sig}^{\le N}(t, X)_{0, t_{\text{step}}}$ on path `path`.
    #[inline]
    pub fn path_sig_n_at_step(&self, path: usize, step: usize) -> &[f64] {
        let n_nodes = self.time_grid.len();
        let d_n = signature_word_count(self.level);
        let off = (path * n_nodes + step) * d_n;
        &self.sig_n_paths[off..off + d_n]
    }

    /// Full steps followed by an optional shortened transition to expiry.
    fn locate_time(&self, expiry: f64) -> SigResult<(usize, Option<OuStep>)> {
        check_pos(expiry, "expiry must be > 0")?;
        check_nonneg(self.lambda, "lambda must be >= 0")?;
        check_pos(self.eta, "eta must be > 0")?;
        if self.lambda != self.frozen.lambda
            || self.eta != self.frozen.eta
            || self.seed != self.frozen.seed
            || self.time_grid.as_slice() != self.frozen.time_grid.as_ref()
        {
            return Err(SignatureVolError::InvalidInput(
                "SignaturePathBank inputs have changed since simulation",
            ));
        }
        let dim = Self::check_dimensions(self.n_steps(), self.n_paths, self.level)?;
        let states = self.n_paths * self.time_grid.len();
        if self.x_paths.len() != states
            || self.dw_paths.len() != self.n_paths * self.n_steps()
            || self.sig_n_paths.len() != states * dim
        {
            return Err(SignatureVolError::DimensionMismatch);
        }
        // Use the same roundoff allowance at the horizon and at interior nodes.
        let tol = 1e-12 * expiry.min(1.0);
        if expiry - self.t_max() > tol {
            return Err(SignatureVolError::InvalidInput(
                "expiry exceeds SignaturePathBank t_max",
            ));
        }
        let k = self
            .time_grid
            .partition_point(|&t| t <= expiry)
            .saturating_sub(1);
        // Avoid drawing a new shock for roundoff in a nominal grid date.
        if k == self.n_steps() || expiry - self.time_grid[k] <= tol {
            return Ok((k, None));
        }
        if self.time_grid[k + 1] - expiry <= tol {
            return Ok((k + 1, None));
        }
        let partial = OuStep::new(self.lambda, self.eta, expiry - self.time_grid[k])?;
        Ok((k, Some(partial)))
    }

    fn shortened_step(&self, path: usize, k: usize, step: OuStep) -> (f64, f64) {
        let (dw, xi) = step.innovations(PhiloxRng::new(self.seed), path / 2, k);
        let x = step.decay * self.path_state_at_step(path, k);
        if path.is_multiple_of(2) {
            (dw, x + xi)
        } else {
            (-dw, x - xi)
        }
    }

    /// Reconstructs exact group-like `(X_T, Sig^{<= 2N}(t, X)_{0, T})` at `expiry` on path `path`.
    pub fn path_sig_2n_at_time(&self, path: usize, expiry: f64) -> SigResult<(f64, Vec<f64>)> {
        if path >= self.n_paths {
            return Err(SignatureVolError::InvalidInput("path index out of bounds"));
        }
        let (step, partial) = self.locate_time(expiry)?;
        self.path_signature(path, step, partial)
    }

    fn path_signature(
        &self,
        path: usize,
        step: usize,
        partial: Option<OuStep>,
    ) -> SigResult<(f64, Vec<f64>)> {
        let deg_2n = 2 * self.level;
        let d_2n = signature_word_count(deg_2n);
        let n_nodes = self.time_grid.len();
        let x_off = path * n_nodes;

        let mut sig = vec![0.0_f64; d_2n];
        sig[0] = 1.0;
        for k in 0..step {
            let dt = self.time_grid[k + 1] - self.time_grid[k];
            let dx = self.x_paths[x_off + k + 1] - self.x_paths[x_off + k];
            let inc = step_signature_unchecked(dt, dx, deg_2n);
            sig = chen_multiply_unchecked(&sig, &inc, deg_2n);
        }
        let mut x_t = self.x_paths[x_off + step];
        if let Some(last) = partial {
            let (_, next) = self.shortened_step(path, step, last);
            let inc = step_signature_unchecked(last.dt, next - x_t, deg_2n);
            sig = chen_multiply_unchecked(&sig, &inc, deg_2n);
            x_t = next;
        }
        if !x_t.is_finite() || sig.iter().any(|v| !v.is_finite()) {
            return Err(SignatureVolError::NonFinite("non-finite signature path"));
        }
        Ok((x_t, sig))
    }

    // A degree-N variance uses products up to η^(2N), while the generator
    // norm grows as η². For extreme units work in X/η on the same frozen
    // states and Brownian increments. No Philox addresses are changed.
    fn pricing_bank(&self) -> SigResult<(Cow<'_, Self>, f64)> {
        if self.level == 0 || (1e-40..=1e3).contains(&self.eta) {
            return Ok((Cow::Borrowed(self), 1.));
        }
        self.locate_time(self.t_max())?;
        let mut unit = self.clone();
        unit.eta = 1.;
        unit.frozen.eta = 1.;
        for x in &mut unit.x_paths {
            *x /= self.eta;
        }
        let dim = signature_word_count(self.level);
        if self.eta.powi(self.level as i32).is_normal() {
            for sig in unit.sig_n_paths.chunks_exact_mut(dim) {
                for (i, x) in sig.iter_mut().enumerate() {
                    for _ in 0..word_index_to_len_bits(i).1.count_ones() {
                        *x /= self.eta;
                    }
                }
            }
        } else {
            // An underflowed higher word needs its original path increments.
            let nodes = unit.time_grid.len();
            for p in 0..unit.n_paths {
                for k in 1..nodes {
                    let i = p * nodes + k;
                    let inc = step_signature_unchecked(
                        unit.time_grid[k] - unit.time_grid[k - 1],
                        unit.x_paths[i] - unit.x_paths[i - 1],
                        unit.level,
                    );
                    let sig = chen_multiply_unchecked(
                        &unit.sig_n_paths[(i - 1) * dim..i * dim],
                        &inc,
                        unit.level,
                    );
                    unit.sig_n_paths[i * dim..(i + 1) * dim].copy_from_slice(&sig);
                }
            }
        }
        Ok((Cow::Owned(unit), self.eta))
    }

    /// Precomputes per-path linear Itô weights $\alpha^{(p)}$ ($J_T^{(p)} = \ell^\top \alpha^{(p)}$)
    /// and symmetric PSD trapezoidal variance matrices $M^{(p)}$ ($I_T^{(p)} = \ell^\top M^{(p)} \ell$)
    /// for a given `expiry`.
    fn precompute_spx_path_summaries(&self, expiry: f64) -> SigResult<SpxPathSummaryCache> {
        let (step, partial) = self.locate_time(expiry)?;
        let d_n = signature_word_count(self.level);
        let n_steps = self.n_steps();

        let mut alpha = vec![0.0_f64; self.n_paths * d_n];
        let mut m_mats = vec![0.0_f64; self.n_paths * d_n * d_n];

        for p in 0..self.n_paths {
            let a_slice = &mut alpha[p * d_n..(p + 1) * d_n];
            let m_slice = &mut m_mats[p * d_n * d_n..(p + 1) * d_n * d_n];
            let mut accumulate = |dt: f64, dw: f64, s0: &[f64], s1: &[f64]| {
                let half_dt = 0.5 * dt;
                for a in 0..d_n {
                    a_slice[a] += s0[a] * dw;
                    let s0a = s0[a];
                    let s1a = s1[a];
                    for b in a..d_n {
                        let contrib = half_dt * (s0a * s0[b] + s1a * s1[b]);
                        m_slice[a * d_n + b] += contrib;
                    }
                }
            };
            for k in 0..step {
                accumulate(
                    self.time_grid[k + 1] - self.time_grid[k],
                    self.dw_paths[p * n_steps + k],
                    self.path_sig_n_at_step(p, k),
                    self.path_sig_n_at_step(p, k + 1),
                );
            }
            if let Some(last) = partial {
                let (dw, next) = self.shortened_step(p, step, last);
                let s0 = self.path_sig_n_at_step(p, step);
                let dx = next - self.path_state_at_step(p, step);
                let inc = step_signature_unchecked(last.dt, dx, self.level);
                let s1 = chen_multiply_unchecked(s0, &inc, self.level);
                accumulate(last.dt, dw, s0, &s1);
            }
            for a in 0..d_n {
                for b in (a + 1)..d_n {
                    m_slice[b * d_n + a] = m_slice[a * d_n + b];
                }
            }
        }

        Ok(SpxPathSummaryCache {
            d_n,
            n_paths: self.n_paths,
            alpha,
            m_mats,
        })
    }
}

struct SpxPathSummaryCache {
    d_n: usize,
    n_paths: usize,
    alpha: Vec<f64>,
    m_mats: Vec<f64>,
}

struct SpxWeights<T> {
    variances: Vec<T>,
    weights: Vec<T>,
    relative: Vec<T>,
    sum: T,
    max_log_weight: f64,
}

impl SpxPathSummaryCache {
    // All pricing and calibration paths use the same Itô integral, variance
    // and martingale weights. The optimality gradient also needs M * ell.
    fn conditional_weights<T: Real>(
        &self,
        ell: &[T],
        rho: T,
        mut record: impl FnMut(&[f64], &[T], T, T),
    ) -> SpxWeights<T> {
        let d = self.d_n;
        let half_rho2 = rho * rho * 0.5;
        let mut variances = Vec::with_capacity(self.n_paths);
        let mut weights = Vec::with_capacity(self.n_paths);
        let mut max_log_weight = f64::NEG_INFINITY;
        let mut product = [T::zero(); 16];
        for p in 0..self.n_paths {
            let alpha = &self.alpha[p * d..(p + 1) * d];
            let matrix = &self.m_mats[p * d * d..(p + 1) * d * d];
            let mut j = T::zero();
            let mut variance = T::zero();
            for a in 0..d {
                j += ell[a] * alpha[a];
                let mut row = T::zero();
                for b in 0..d {
                    row += ell[b] * matrix[a * d + b];
                }
                product[a] = row;
                variance += ell[a] * row;
            }
            record(alpha, &product[..d], j, variance);
            let log_weight = rho * j - half_rho2 * variance;
            max_log_weight = max_log_weight.max(log_weight.val());
            variances.push(variance);
            weights.push(log_weight);
        }
        // A path's normalized weight can round to one even though its
        // displacement determines moneyness at the option's volatility scale.
        let mut relative = Vec::new();
        if weights.iter().all(|w| max_log_weight - w.val() < 1e-5) {
            let mut sum = T::zero();
            for &w in &weights {
                let d = (w - max_log_weight).exp_m1();
                relative.push(d);
                sum += d;
            }
            let mean = sum / self.n_paths as f64;
            for d in &mut relative {
                *d = (*d - mean) / (T::one() + mean);
            }
        }
        let mut sum = T::zero();
        for w in &mut weights {
            *w = (*w - max_log_weight).exp();
            sum += *w;
        }
        SpxWeights {
            variances,
            weights,
            relative,
            sum,
            max_log_weight,
        }
    }
}

fn conditional_gap<T: Real>(
    spot: T,
    strike: T,
    carry: T,
    forward: T,
    effective: T,
    relative: Option<&T>,
) -> T {
    match relative {
        Some(&x) => x.mul_add(
            forward,
            ql_math::scaled_math::forward_gap(spot, strike, carry, forward),
        ),
        None => effective - strike,
    }
}

// A word with j factor letters receives η^j. The same diagonal map
// pulls the pricing gradient back to the original coefficient units.
fn scale_factor_words<T: Real>(v: &mut [T], scale: f64) {
    if scale != 1. {
        for (i, x) in v.iter_mut().enumerate() {
            for _ in 0..word_index_to_len_bits(i).1.count_ones() {
                *x *= T::from_f64(scale);
            }
        }
    }
}

fn pricing_ell<T: Real>(ell: &[T], scale: f64) -> Cow<'_, [T]> {
    let mut result = Cow::Borrowed(ell);
    if scale != 1. {
        scale_factor_words(result.to_mut(), scale);
    }
    result
}

fn constant_vol<T: Real>(ell: &[T]) -> bool {
    ell[1..]
        .iter()
        .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes())
}

fn spx_residual_volatility<T: Real>(ell: &[T], one_m_rho2: T, expiry: T) -> impl Fn(T) -> T {
    // Keep a constant coefficient unsquared to preserve its Hessian and scale.
    let constant = constant_vol(ell).then(|| ell[0].abs() * one_m_rho2.sqrt());
    move |integrated| {
        if let Some(vol) = constant {
            vol
        } else if integrated.val() > 0.0 {
            (one_m_rho2 * integrated / expiry).sqrt()
        } else {
            T::zero()
        }
    }
}

fn mean_path_weight<T: Real>(sum: T, count: usize) -> T {
    let n = count as f64;
    // Center at unit weight without dropping the derivative of the normalizer.
    if sum.val() == n {
        T::one() + (sum - n) / n
    } else {
        sum / n
    }
}

// ============================================================================
// Romano-Touzi Conditional Black-Scholes SPX Pricing & Exact VIX Strip Pricing
// ============================================================================

/// Output of [`try_price_spx_strip`] under Romano–Touzi conditional Black–Scholes
/// with exact martingale control-variate renormalization.
#[derive(Clone, Debug, PartialEq)]
pub struct SpxStripResult<T: Real = f64> {
    pub forward: T,
    pub discount_factor: T,
    pub raw_effective_forward_mean: T,
    pub call_prices: Vec<T>,
    pub put_prices: Vec<T>,
    pub call_standard_errors: Vec<f64>,
    pub put_standard_errors: Vec<f64>,
}

/// Output of [`try_price_vix_strip`] or [`PureOuPolynomialVolModel::try_price_vix_strip_gauss_hermite`].
#[derive(Clone, Debug, PartialEq)]
pub struct VixStripResult<T: Real = f64> {
    pub vix_future: T,
    pub vix_variance_swap_strike: T,
    pub discount_factor: T,
    pub call_prices: Vec<T>,
    pub put_prices: Vec<T>,
    /// Minimum raw primal $\ell^\top Q(\omega)\,\ell$ across all paths / quadrature nodes.
    pub min_vix2: f64,
}

// Use normalized weights for quadrature and paths alike. Summing VIX²
// before dividing by the path count can overflow even with a finite mean.
fn vix_strip_from_nodes<T: Real>(
    nodes: impl Iterator<Item = SigResult<(T, f64)>>,
    strikes: &[T],
    discount_factor: T,
    vix_scale: f64,
    smoothing: f64,
) -> SigResult<VixStripResult<T>> {
    let vix = |x: T| (x.max_val(T::zero()) + T::from_f64(1e-30)).sqrt() * vix_scale;
    let mut vix_future = T::zero();
    let mut vix2_mean = T::zero();
    let mut min_vix2 = f64::INFINITY;
    let mut call_prices = vec![T::zero(); strikes.len()];
    let mut put_prices = vec![T::zero(); strikes.len()];
    for node in nodes {
        let (vix2, weight) = node?;
        check_finite(vix2, "non-finite VIX²")?;
        min_vix2 = min_vix2.min(vix2.val());
        let vix_t = vix(vix2);
        vix_future += vix_t * weight;
        vix2_mean += vix2 * weight;
        for (j, &k) in strikes.iter().enumerate() {
            let (call, put) = smooth_vix_call_put(vix_t, k, smoothing);
            call_prices[j] += call * weight;
            put_prices[j] += put * weight;
        }
    }
    for c in &mut call_prices {
        *c = check_finite(*c * discount_factor, "non-finite VIX call price")?;
    }
    for p in &mut put_prices {
        *p = check_finite(*p * discount_factor, "non-finite VIX put price")?;
    }
    check_finite(vix_future, "non-finite VIX future")?;
    check_finite(vix2_mean, "non-finite mean VIX²")?;
    let vix_variance_swap_strike =
        check_finite(vix(vix2_mean), "non-finite VIX variance swap strike")?;
    Ok(VixStripResult {
        vix_future,
        vix_variance_swap_strike,
        discount_factor,
        call_prices,
        put_prices,
        min_vix2,
    })
}

fn validate_model_matches_bank<T: Real>(
    model: &SignatureVolModel<T>,
    bank: &SignaturePathBank,
) -> SigResult<()> {
    model.validate()?;
    if model.level != bank.level {
        return Err(SignatureVolError::DimensionMismatch);
    }
    if model.lambda.has_nonzero_derivative_lanes() || model.eta.has_nonzero_derivative_lanes() {
        return Err(SignatureVolError::InvalidInput(
            "SignaturePathBank has frozen (lambda, eta); pass constant lambda/eta or use PureOuPolynomialVolModel for OU-parameter AD",
        ));
    }
    // A fixed absolute tolerance can admit orders of magnitude of factor mismatch.
    let mismatched = |x: f64, frozen: f64| (x - frozen).abs() > 1e-10 * frozen.min(1.);
    if mismatched(model.lambda.val(), bank.lambda) || mismatched(model.eta.val(), bank.eta) {
        return Err(SignatureVolError::InvalidInput(
            "model (lambda, eta) must match SignaturePathBank (lambda, eta)",
        ));
    }
    Ok(())
}

/// Prices a strip of European SPX calls and puts under [`SignatureVolModel`] via
/// Romano–Touzi conditional Black–Scholes with shifted log-sum-exp martingale
/// renormalization $S_{\text{eff, adj}} = F_T \cdot N w_p / \sum_q w_q$ and paired
/// antithetic delta-method Monte Carlo standard errors.
///
/// Exact `<T: Real>` AD is supported with respect to `(ell, rho, spot, rate, div, strikes)`.
/// Because `bank` holds frozen trajectories at `(bank.lambda, bank.eta)` on a fixed `f64`
/// time grid, active AD lanes on `model.lambda`, `model.eta`, or `expiry` are rejected with
/// [`SignatureVolError::InvalidInput`] (use [`PureOuPolynomialVolModel`] for OU-parameter and
/// expiry AD).
#[allow(clippy::too_many_arguments)]
pub fn try_price_spx_strip<T: Real>(
    model: &SignatureVolModel<T>,
    bank: &SignaturePathBank,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    strikes: &[T],
) -> SigResult<SpxStripResult<T>> {
    TapeScope::rollback_on_err(|| {
        validate_model_matches_bank(model, bank)?;
        check_pos(spot, "spot must be > 0")?;
        check_finite(rate, "rate must be finite")?;
        check_finite(div, "div must be finite")?;
        check_pos(expiry, "expiry must be > 0")?;
        if expiry.has_nonzero_derivative_lanes() {
            return Err(SignatureVolError::InvalidInput(
                "SignaturePathBank queries a fixed f64 time grid; pass constant expiry",
            ));
        }
        for &k in strikes {
            check_pos(k, "SPX strike must be > 0")?;
        }

        let df_r = check_finite((-rate * expiry).exp(), "non-finite SPX discount")?;
        let carry = (rate - div) * expiry;
        let forward = check_finite(apply_log_growth(spot, carry), "non-finite SPX forward")?;
        let rho = model.rho;
        if rho.val() == 0. && !rho.has_nonzero_derivative_lanes() && constant_vol(&model.ell) {
            // Every conditional path has unit weight and the same volatility.
            // Retain the original spot and carry even when F rounds to K.
            bank.locate_time(expiry.val())?;
            let sigma = model.ell[0].abs();
            let prices = |call| {
                strikes
                    .iter()
                    .map(|&k| {
                        check_finite(
                            ql_vol::black_scholes_price(spot, k, sigma, expiry, rate, div, call),
                            "non-finite SPX option price",
                        )
                    })
                    .collect::<SigResult<Vec<_>>>()
            };
            return Ok(SpxStripResult {
                forward,
                discount_factor: df_r,
                raw_effective_forward_mean: forward,
                call_prices: prices(true)?,
                put_prices: prices(false)?,
                call_standard_errors: vec![0.; strikes.len()],
                put_standard_errors: vec![0.; strikes.len()],
            });
        }
        let (bank, scale) = bank.pricing_bank()?;
        let ell = pricing_ell(&model.ell, scale);
        let summary = bank.precompute_spx_path_summaries(expiry.val())?;
        let n_paths = summary.n_paths;
        let residual_vol = spx_residual_volatility(&ell, T::one() - rho * rho, expiry);
        let SpxWeights {
            variances: i_t_vec,
            weights: w_vec,
            relative,
            sum: w_sum,
            max_log_weight,
        } = summary.conditional_weights(&ell, rho, |_, _, _, _| {});
        if i_t_vec.iter().any(|v| !v.all_lanes_finite()) {
            return Err(SignatureVolError::NonFinite(
                "non-finite path integrated variance",
            ));
        }
        check_pos(w_sum, "non-positive conditional forward normalization")?;
        let inv_n = 1.0 / (n_paths as f64);
        let w_mean = mean_path_weight(w_sum, n_paths);
        let log_mean_w = T::from_f64(max_log_weight) + w_mean.ln();
        let raw_effective_forward_mean = check_finite(
            apply_log_growth(forward, log_mean_w),
            "non-finite raw SPX forward",
        )?;
        let fwd_scale = forward / w_mean;

        let n_k = strikes.len();
        let n_pairs = n_paths / 2;
        // Move the normalization inside the reduction only for large
        // cash levels where even a bounded mean can overflow its sum.
        let limit = f64::MAX * inv_n;
        let (weight, finish) = if forward.val().max(raw_effective_forward_mean.val()) > limit
            || strikes.iter().any(|k| k.val() > limit)
        {
            (inv_n, 1.)
        } else {
            (1., inv_n)
        };
        let w_mean_v = w_mean.val();
        let df_r_v = df_r.val();
        let exp_v = expiry.val();
        let mut call_sum = vec![T::zero(); n_k];
        let mut put_sum = vec![T::zero(); n_k];
        let mut w_pair_rel = Vec::with_capacity(n_pairs);
        let mut call_pair_bars = vec![0.0_f64; n_pairs * n_k];
        let mut put_pair_bars = vec![0.0_f64; n_pairs * n_k];
        let mut d_call_sum = vec![0.0_f64; n_k];
        let mut d_put_sum = vec![0.0_f64; n_k];
        let mut single_pair_call_diff = vec![0.0_f64; n_k];
        let mut single_pair_put_diff = vec![0.0_f64; n_k];

        for m in 0..n_pairs {
            let p0 = 2 * m;
            let p1 = p0 + 1;
            let s_eff_0 = fwd_scale * w_vec[p0];
            let s_eff_1 = fwd_scale * w_vec[p1];
            let sigma_res_0 = residual_vol(i_t_vec[p0]);
            let sigma_res_1 = residual_vol(i_t_vec[p1]);
            w_pair_rel.push(if relative.is_empty() {
                0.5 * (w_vec[p0].val() + w_vec[p1].val()) / w_mean_v - 1.0
            } else {
                relative[p0].val().midpoint(relative[p1].val())
            });
            let s0_v = s_eff_0.val();
            let s1_v = s_eff_1.val();
            let sig0_v = sigma_res_0.val();
            let sig1_v = sigma_res_1.val();
            let pair_off = m * n_k;
            for (j, &k) in strikes.iter().enumerate() {
                let gap0 = conditional_gap(spot, k, carry, forward, s_eff_0, relative.get(p0));
                let gap1 = conditional_gap(spot, k, carry, forward, s_eff_1, relative.get(p1));
                let price = |s, gap, vol, call| {
                    ql_vol::black76_price_with_difference(s, k, gap, vol, expiry, df_r, call)
                };
                let c0 = price(s_eff_0, gap0, sigma_res_0, true);
                let put0 = price(s_eff_0, gap0, sigma_res_0, false);
                let c1 = price(s_eff_1, gap1, sigma_res_1, true);
                let put1 = price(s_eff_1, gap1, sigma_res_1, false);
                call_sum[j] += c0 * weight;
                call_sum[j] += c1 * weight;
                put_sum[j] += put0 * weight;
                put_sum[j] += put1 * weight;

                // Swapping forward and strike turns d₂ into −d₁.
                let delta = |f, gap: f64, vol: f64, call: bool| {
                    ql_vol::black76_digital_with_difference(
                        k.val(),
                        f,
                        -gap,
                        vol * exp_v.sqrt(),
                        1.,
                        !call,
                    )
                };
                let sensitivity = |call| {
                    df_r_v
                        * (delta(s0_v, gap0.val(), sig0_v, call) * (s0_v * weight)
                            + delta(s1_v, gap1.val(), sig1_v, call) * (s1_v * weight))
                };
                d_call_sum[j] += sensitivity(true);
                d_put_sum[j] -= sensitivity(false);

                let c0v = c0.val();
                let c1v = c1.val();
                let p0v = put0.val();
                let p1v = put1.val();
                if n_pairs == 1 {
                    single_pair_call_diff[j] = 0.5 * (c0v - c1v);
                    single_pair_put_diff[j] = 0.5 * (p0v - p1v);
                } else {
                    call_pair_bars[pair_off + j] = c0v.midpoint(c1v);
                    put_pair_bars[pair_off + j] = p0v.midpoint(p1v);
                }
            }
        }

        let mut call_prices = Vec::with_capacity(n_k);
        let mut put_prices = Vec::with_capacity(n_k);
        let mut call_standard_errors = Vec::with_capacity(n_k);
        let mut put_standard_errors = Vec::with_capacity(n_k);
        // Pair influence functions include the estimated normalizer. The
        // moment accumulator rescales before squaring cash-sized samples.
        let error = |j: usize, bars: &[f64], mean: f64, sensitivity: f64| {
            let mut stats = ql_math::sample_moments::MonteCarloMoments::default();
            let invalid = |_| SignatureVolError::NonFinite("non-finite SPX sampling error");
            for (m, &relative) in w_pair_rel.iter().enumerate() {
                let influence = (bars[m * n_k + j] - mean) - sensitivity * relative;
                stats.push(influence).map_err(invalid)?;
            }
            stats.estimate().map(|(_, se)| se).map_err(invalid)
        };
        let dw0_single = if n_pairs == 1 {
            relative
                .first()
                .map_or_else(|| w_vec[0].val() / w_mean_v - 1., |x| x.val())
        } else {
            0.0
        };

        for j in 0..n_k {
            let cm = call_sum[j] * finish;
            let pm = put_sum[j] * finish;
            check_finite(cm, "non-finite SPX call price")?;
            check_finite(pm, "non-finite SPX put price")?;
            call_prices.push(cm);
            put_prices.push(pm);
            let d_call = d_call_sum[j] * finish;
            let d_put = d_put_sum[j] * finish;
            if n_pairs >= 2 {
                call_standard_errors.push(error(j, &call_pair_bars, cm.val(), d_call)?);
                put_standard_errors.push(error(j, &put_pair_bars, pm.val(), d_put)?);
            } else {
                let single = |diff: f64, d: f64| {
                    check_finite(
                        (diff - d * dw0_single).abs(),
                        "non-finite SPX sampling error",
                    )
                };
                call_standard_errors.push(single(single_pair_call_diff[j], d_call)?);
                put_standard_errors.push(single(single_pair_put_diff[j], d_put)?);
            }
        }

        Ok(SpxStripResult {
            forward,
            discount_factor: df_r,
            raw_effective_forward_mean,
            call_prices,
            put_prices,
            call_standard_errors,
            put_standard_errors,
        })
    })
}

/// Prices a VIX future and VIX call/put option strip on a precomputed [`SignaturePathBank`]
/// using the exact positive-semidefinite quadratic form $\operatorname{VIX}_T^2(\omega)
/// = \ell^\top Q(\omega; T, \Delta)\,\ell$.
///
/// Exact `<T: Real>` AD is supported with respect to `(ell, vix_window, strikes,
/// discount_factor)`. Because `bank` holds frozen trajectories at `(bank.lambda, bank.eta)`
/// on a fixed `f64` time grid, active AD lanes on `model.lambda`, `model.eta`, or `expiry`
/// are rejected with [`SignatureVolError::InvalidInput`] (use [`PureOuPolynomialVolModel`]
/// for full OU-parameter and expiry AD).
#[allow(clippy::too_many_arguments)]
pub fn try_price_vix_strip<T: Real>(
    model: &SignatureVolModel<T>,
    bank: &SignaturePathBank,
    expiry: T,
    vix_window: T,
    strikes: &[T],
    discount_factor: T,
    vix_scale: f64,
    payoff_smoothing_eps: f64,
) -> SigResult<VixStripResult<T>> {
    TapeScope::rollback_on_err(|| {
        validate_model_matches_bank(model, bank)?;
        check_pos(expiry, "expiry must be > 0")?;
        if expiry.has_nonzero_derivative_lanes() {
            return Err(SignatureVolError::InvalidInput(
                "SignaturePathBank queries a fixed f64 time grid; pass constant expiry",
            ));
        }
        check_pos(vix_window, "vix_window must be > 0")?;
        check_pos(discount_factor, "discount_factor must be > 0")?;
        check_pos(vix_scale, "vix_scale must be > 0")?;
        check_nonneg(payoff_smoothing_eps, "payoff_smoothing_eps must be >= 0")?;
        for &k in strikes {
            check_pos(k, "VIX strike must be > 0")?;
        }
        // Validate expiry within path bank horizon before computing propagator.
        let (bank, scale) = bank.pricing_bank()?;
        let ell = pricing_ell(&model.ell, scale);
        let (step, partial) = bank.locate_time(expiry.val())?;

        let max_deg = 2 * model.level;
        // λ and η are frozen by the bank. Compute the large triangular
        // propagator in scalar arithmetic unless the window itself is seeded.
        let phi1_packed = if vix_window.has_nonzero_derivative_lanes() {
            let rows =
                build_ou_poly_sig_sparse_rows(model.lambda, model.eta / scale, vix_window, max_deg);
            lower_tri_expm_and_phi1(&rows)?.1
        } else {
            let rows = build_ou_poly_sig_sparse_rows(
                model.lambda.val(),
                model.eta.val() / scale,
                vix_window.val(),
                max_deg,
            );
            lower_tri_expm_and_phi1(&rows)?
                .1
                .into_iter()
                .map(T::from_f64)
                .collect()
        };

        let inv_n = 1.0 / bank.n_paths as f64;
        let nodes = (0..bank.n_paths).map(|p| {
            let (x_t, sig_2n) = bank.path_signature(p, step, partial)?;
            let vix2 = vix2_from_packed_phi1(&sig_2n, x_t, &phi1_packed, model.level, &ell);
            Ok((vix2, inv_n))
        });
        vix_strip_from_nodes(
            nodes,
            strikes,
            discount_factor,
            vix_scale,
            payoff_smoothing_eps,
        )
    })
}

// ============================================================================
// Joint SPX + VIX Calibration with Exact 1st- and 2nd-Order IFT Sensitivity Lifting
// ============================================================================

/// Market European SPX option quote for joint signature-volatility calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpxOptionQuote<T: Real = f64> {
    pub expiry: f64,
    pub strike: T,
    pub is_call: bool,
    pub market_price: T,
    pub weight: f64,
}

/// Market VIX futures quote for joint signature-volatility calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VixFutureQuote<T: Real = f64> {
    pub expiry: f64,
    pub vix_window: f64,
    pub market_price: T,
    pub weight: f64,
}

/// Market European VIX option quote for joint signature-volatility calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VixOptionQuote<T: Real = f64> {
    pub expiry: f64,
    pub vix_window: f64,
    pub strike: T,
    pub discount_factor: T,
    pub is_call: bool,
    pub market_price: T,
    pub weight: f64,
}

/// Configuration for [`try_calibrate_signature_vol_joint_ift`].
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureVolCalibrationConfig {
    /// Whether to calibrate spot–vol correlation $\rho = \rho_{\max} \tanh(u)$ jointly with $\ell$.
    pub calibrate_rho: bool,
    /// Tikhonov ridge regularization weight $\mu \ge 0$ on $\frac{\mu}{2}\|\ell - \ell_{\text{prior}}\|_2^2$.
    pub ridge_lambda: f64,
    /// Optional prior vector $\ell_{\text{prior}}$ (defaults to the zero vector).
    pub ell_prior: Option<Vec<f64>>,
    /// Solver gradient / residual tolerance.
    pub tol: f64,
    /// Maximum Levenberg–Marquardt iterations.
    pub max_iter: usize,
    /// VIX scaling factor (`1.0` for decimal vol, `100.0` for CBOE index points).
    pub vix_scale: f64,
    /// Smooth payoff mollifier $\varepsilon \ge 0$ for VIX options (default `1e-4`).
    pub payoff_smoothing_eps: f64,
}

impl Default for SignatureVolCalibrationConfig {
    fn default() -> Self {
        Self {
            calibrate_rho: true,
            ridge_lambda: 0.0,
            ell_prior: None,
            tol: 1e-10,
            max_iter: 80,
            vix_scale: 1.0,
            payoff_smoothing_eps: 1e-4,
        }
    }
}

/// Output of [`try_calibrate_signature_vol_joint_ift`] carrying exact 1st- and 2nd-order
/// `<T: Real>` IFT-lifted calibrated parameters and diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureVolCalibrationResult<T: Real = f64> {
    pub model: SignatureVolModel<T>,
    pub spx_model_prices: Vec<T>,
    pub vix_future_model_prices: Vec<T>,
    pub vix_option_model_prices: Vec<T>,
    pub rmse: T,
    pub objective: T,
    pub grad_norm: f64,
    pub hessian_condition_number: f64,
    pub min_vix2: f64,
    /// Primal sensitivity matrix $\frac{\partial \theta_{\text{phys}}^*}{\partial q}$
    /// in physical coordinates $(\ell_0, \dots, \ell_{D-1}[, \rho])$.
    pub ift_jacobian_dtheta_dq: DMatrix<f64>,
}

struct SpxGroupCache {
    expiry: f64,
    summary: SpxPathSummaryCache,
    quote_indices: Vec<usize>,
}

struct VixGroupCache {
    expiry: f64,
    vix_window: f64,
    n_paths: usize,
    /// Flat per-path symmetric $D(N)\times D(N)$ matrices $Q(\omega; T, \Delta)$.
    q_mats: Vec<f64>,
    future_indices: Vec<usize>,
    option_indices: Vec<usize>,
}

struct JointCalibrationCache {
    factor_scale: f64,
    d_n: usize,
    spx_groups: Vec<SpxGroupCache>,
    vix_groups: Vec<VixGroupCache>,
}

impl JointCalibrationCache {
    fn build<T: Real>(
        bank: &SignaturePathBank,
        spx_quotes: &[SpxOptionQuote<T>],
        vix_future_quotes: &[VixFutureQuote<T>],
        vix_option_quotes: &[VixOptionQuote<T>],
    ) -> SigResult<Self> {
        let (bank, factor_scale) = bank.pricing_bank()?;
        let d_n = signature_word_count(bank.level);
        let max_deg = 2 * bank.level;

        let mut spx_groups: Vec<SpxGroupCache> = Vec::new();
        for (idx, q) in spx_quotes.iter().enumerate() {
            if let Some(g) = spx_groups.iter_mut().find(|g| g.expiry == q.expiry) {
                g.quote_indices.push(idx);
            } else {
                let summary = bank.precompute_spx_path_summaries(q.expiry)?;
                spx_groups.push(SpxGroupCache {
                    expiry: q.expiry,
                    summary,
                    quote_indices: vec![idx],
                });
            }
        }

        let mut vix_groups: Vec<VixGroupCache> = Vec::new();
        let get_or_insert_vix_group =
            |groups: &mut Vec<VixGroupCache>, expiry: f64, vix_window: f64| -> SigResult<usize> {
                if let Some(pos) = groups
                    .iter()
                    .position(|g| g.expiry == expiry && g.vix_window == vix_window)
                {
                    return Ok(pos);
                }
                let (step, partial) = bank.locate_time(expiry)?;
                let rows =
                    build_ou_poly_sig_sparse_rows(bank.lambda, bank.eta, vix_window, max_deg);
                let (_, phi1_packed) = lower_tri_expm_and_phi1(&rows)?;
                let mut q_mats = Vec::with_capacity(bank.n_paths * d_n * d_n);
                for p in 0..bank.n_paths {
                    let (x_t, sig_2n) = bank.path_signature(p, step, partial)?;
                    let avg = packed_average(&sig_2n, x_t, &phi1_packed, bank.level);
                    q_mats.extend(symmetric_vix_matrix(&avg, bank.level));
                }
                let pos = groups.len();
                groups.push(VixGroupCache {
                    expiry,
                    vix_window,
                    n_paths: bank.n_paths,
                    q_mats,
                    future_indices: Vec::new(),
                    option_indices: Vec::new(),
                });
                Ok(pos)
            };

        for (idx, q) in vix_future_quotes.iter().enumerate() {
            let pos = get_or_insert_vix_group(&mut vix_groups, q.expiry, q.vix_window)?;
            vix_groups[pos].future_indices.push(idx);
        }
        for (idx, q) in vix_option_quotes.iter().enumerate() {
            let pos = get_or_insert_vix_group(&mut vix_groups, q.expiry, q.vix_window)?;
            vix_groups[pos].option_indices.push(idx);
        }

        Ok(Self {
            factor_scale,
            d_n,
            spx_groups,
            vix_groups,
        })
    }
}

/// Evaluates all SPX, VIX future, and VIX option model prices from precomputed path caches
/// (used with `Dual<4/8/16>` inside LM for exact forward-mode Jacobians and final reporting).
#[allow(clippy::too_many_arguments)]
fn eval_joint_prices_from_cache<T: Real>(
    cache: &JointCalibrationCache,
    ell: &[T],
    rho: T,
    spot: T,
    rate: T,
    div: T,
    spx_quotes: &[SpxOptionQuote<T>],
    vix_future_quotes: &[VixFutureQuote<T>],
    vix_option_quotes: &[VixOptionQuote<T>],
    vix_scale: f64,
    payoff_eps: f64,
) -> (Vec<T>, Vec<T>, Vec<T>, f64) {
    let scaled = pricing_ell(ell, cache.factor_scale);
    let ell = scaled.as_ref();
    let d_n = cache.d_n;
    let one_m_rho2 = T::one() - rho * rho;

    let mut spx_out = vec![T::zero(); spx_quotes.len()];
    for g in &cache.spx_groups {
        let t_exp = T::from_f64(g.expiry);
        let df_r = (-rate * t_exp).exp();
        let carry = (rate - div) * t_exp;
        let forward = apply_log_growth(spot, carry);
        let n_paths = g.summary.n_paths;
        let inv_n = 1.0 / (n_paths as f64);

        let SpxWeights {
            variances: i_t_vec,
            weights: w_vec,
            relative,
            sum: w_sum,
            ..
        } = g.summary.conditional_weights(ell, rho, |_, _, _, _| {});
        let fwd_scale = forward / mean_path_weight(w_sum, n_paths);
        let residual_vol = spx_residual_volatility(ell, one_m_rho2, t_exp);
        for p in 0..n_paths {
            let s_eff_adj = fwd_scale * w_vec[p];
            let sigma_res = residual_vol(i_t_vec[p]);
            for &q_idx in &g.quote_indices {
                let q = &spx_quotes[q_idx];
                let gap =
                    conditional_gap(spot, q.strike, carry, forward, s_eff_adj, relative.get(p));
                let price_p = ql_vol::black76_price_with_difference(
                    s_eff_adj, q.strike, gap, sigma_res, t_exp, df_r, q.is_call,
                );
                spx_out[q_idx] += price_p * inv_n;
            }
        }
    }

    let mut vix_fut_out = vec![T::zero(); vix_future_quotes.len()];
    let mut vix_opt_out = vec![T::zero(); vix_option_quotes.len()];
    let mut min_vix2 = f64::INFINITY;

    for g in &cache.vix_groups {
        let n_paths = g.n_paths;
        let inv_n = 1.0 / (n_paths as f64);
        let mut fut_sum = T::zero();
        for p in 0..n_paths {
            let q_mat = &g.q_mats[p * d_n * d_n..(p + 1) * d_n * d_n];
            let mut vix2 = T::zero();
            for a in 0..d_n {
                let la = ell[a];
                let row_off = a * d_n;
                let mut q_la = T::zero();
                for b in 0..d_n {
                    q_la += ell[b] * q_mat[row_off + b];
                }
                vix2 += la * q_la;
            }
            let raw = vix2.val();
            if raw < min_vix2 {
                min_vix2 = raw;
            }
            let vix_t = (vix2.max_val(T::zero()) + T::from_f64(1e-30)).sqrt() * vix_scale;
            fut_sum += vix_t;
            for &opt_idx in &g.option_indices {
                let q = &vix_option_quotes[opt_idx];
                let (c, put) = smooth_vix_call_put(vix_t, q.strike, payoff_eps);
                let payoff = if q.is_call { c } else { put };
                vix_opt_out[opt_idx] += payoff * q.discount_factor * inv_n;
            }
        }
        let fut = fut_sum * inv_n;
        for &fut_idx in &g.future_indices {
            vix_fut_out[fut_idx] = fut;
        }
    }
    if min_vix2.is_infinite() {
        min_vix2 = 0.0;
    }

    (spx_out, vix_fut_out, vix_opt_out, min_vix2)
}

/// Evaluates the exact optimality gradient $G(\theta, q) = \nabla_\theta \mathcal{L}(\theta, q) \in T^p$
/// in unconstrained optimization coordinates $\theta = (\ell_0, \dots, \ell_{D-1}[, u_\rho])$,
/// using exact closed-form analytical derivatives of SPX and VIX prices in `<T: Real>` so that
/// both 1st- and 2nd-order AD (`Dual`, `Dual2`, `TapeVar`) propagate exact derivatives through $G$.
#[allow(clippy::too_many_arguments)]
fn eval_optimality_gradient_t<T: Real>(
    cache: &JointCalibrationCache,
    theta: &[T],
    fixed_rho: T,
    calibrate_rho: bool,
    spot: T,
    rate: T,
    div: T,
    spx_quotes: &[SpxOptionQuote<T>],
    vix_future_quotes: &[VixFutureQuote<T>],
    vix_option_quotes: &[VixOptionQuote<T>],
    ridge_lambda: f64,
    ell_prior: &[f64],
    vix_scale: f64,
    payoff_eps: f64,
) -> Vec<T> {
    let d_n = cache.d_n;
    let p_dim = theta.len();
    let scaled = pricing_ell(&theta[..d_n], cache.factor_scale);
    let ell = scaled.as_ref();
    let (rho, drho_du) = if calibrate_rho {
        let th = theta[d_n].tanh();
        (th * SIG_VOL_RHO_MAX, (T::one() - th * th) * SIG_VOL_RHO_MAX)
    } else {
        (fixed_rho, T::zero())
    };
    let one_m_rho2 = T::one() - rho * rho;

    let mut grad = vec![T::zero(); p_dim];

    // 1. SPX quote contributions.
    for g in &cache.spx_groups {
        let t_exp = T::from_f64(g.expiry);
        let df_r = (-rate * t_exp).exp();
        let carry = (rate - div) * t_exp;
        let forward = apply_log_growth(spot, carry);
        let n_paths = g.summary.n_paths;
        let inv_n = 1.0 / (n_paths as f64);

        let mut m_ell_vec = Vec::with_capacity(n_paths * d_n);
        let mut deta_vec = Vec::with_capacity(n_paths * p_dim);
        let SpxWeights {
            variances: i_t_vec,
            weights: w_vec,
            relative,
            sum: w_sum,
            ..
        } = g
            .summary
            .conditional_weights(ell, rho, |alpha, product, j, variance| {
                m_ell_vec.extend_from_slice(product);
                for a in 0..d_n {
                    deta_vec.push(rho * alpha[a] - rho * rho * product[a]);
                }
                if calibrate_rho {
                    deta_vec.push((j - rho * variance) * drho_du);
                }
            });
        let mut dw_sum = vec![T::zero(); p_dim];
        for (p, &weight) in w_vec.iter().enumerate() {
            for a in 0..p_dim {
                dw_sum[a] += weight * deta_vec[p * p_dim + a];
            }
        }

        let inv_w_sum = T::one() / w_sum;
        let mean_deta: Vec<T> = dw_sum.iter().map(|&v| v * inv_w_sum).collect();
        let fwd_scale = forward / mean_path_weight(w_sum, n_paths);

        let n_gq = g.quote_indices.len();
        let mut model_prices = vec![T::zero(); n_gq];
        let mut dm_dtheta = vec![T::zero(); n_gq * p_dim];
        let residual_vol = spx_residual_volatility(ell, one_m_rho2, t_exp);
        let sqrt_t = t_exp.sqrt();

        for p in 0..n_paths {
            let s_eff_adj = fwd_scale * w_vec[p];
            let sigma_res = residual_vol(i_t_vec[p]);
            let s_p = sigma_res * sqrt_t;
            let has_vol = s_p.val() > 0.0;

            let mut ds_eff = [T::zero(); 16];
            let mut ds_vol = [T::zero(); 16];
            let deta_off = p * p_dim;
            let m_ell_off = p * d_n;
            for a in 0..p_dim {
                ds_eff[a] = s_eff_adj * (deta_vec[deta_off + a] - mean_deta[a]);
            }
            if has_vol {
                if d_n == 1 {
                    let sign = if ell[0].val() < 0.0 { -1.0 } else { 1.0 };
                    ds_vol[0] = one_m_rho2.sqrt() * sqrt_t * sign;
                } else {
                    for a in 0..d_n {
                        ds_vol[a] = one_m_rho2 * m_ell_vec[m_ell_off + a] / s_p;
                    }
                }
                if calibrate_rho {
                    ds_vol[d_n] = -rho * s_p * drho_du / one_m_rho2;
                }
            }

            for (loc, &q_idx) in g.quote_indices.iter().enumerate() {
                let q = &spx_quotes[q_idx];
                let gap =
                    conditional_gap(spot, q.strike, carry, forward, s_eff_adj, relative.get(p));
                let price_p = ql_vol::black76_price_with_difference(
                    s_eff_adj, q.strike, gap, sigma_res, t_exp, df_r, q.is_call,
                );
                model_prices[loc] += price_p * inv_n;

                let (db_df, db_ds) = if has_vol && s_eff_adj.val() > 0.0 {
                    let log_ratio = if gap.val().abs() <= 0.5 * q.strike.val() {
                        (gap / q.strike).ln_1p()
                    } else {
                        ql_math::scaled_math::log_ratio(s_eff_adj, q.strike)
                    };
                    let d1 = log_ratio / s_p + s_p * 0.5;
                    if d1.val().abs() > 38.0 {
                        let cdf = if d1.val() > 0.0 { T::one() } else { T::zero() };
                        let delta = if q.is_call { cdf } else { cdf - T::one() };
                        (delta, T::zero())
                    } else {
                        let pdf = d1.norm_pdf();
                        let delta = if q.is_call {
                            d1.norm_cdf()
                        } else {
                            -(-d1).norm_cdf()
                        };
                        (delta, s_eff_adj * pdf)
                    }
                } else {
                    let itm = gap.val() > 0.;
                    let delta = if q.is_call {
                        if itm { T::one() } else { T::zero() }
                    } else if itm {
                        T::zero()
                    } else {
                        -T::one()
                    };
                    (delta, T::zero())
                };

                let scale = df_r * inv_n;
                let row_off = loc * p_dim;
                for a in 0..p_dim {
                    dm_dtheta[row_off + a] += (db_df * ds_eff[a] + db_ds * ds_vol[a]) * scale;
                }
            }
        }

        for (loc, &q_idx) in g.quote_indices.iter().enumerate() {
            let q = &spx_quotes[q_idx];
            let res = (model_prices[loc] - q.market_price) * q.weight;
            let row_off = loc * p_dim;
            for a in 0..p_dim {
                grad[a] += res * dm_dtheta[row_off + a];
            }
        }
    }

    // 2. VIX futures and VIX option quote contributions.
    for g in &cache.vix_groups {
        let n_paths = g.n_paths;
        let inv_n = 1.0 / (n_paths as f64);
        let n_opt = g.option_indices.len();

        let mut fut_val = T::zero();
        let mut dfut_dell = vec![T::zero(); d_n];
        let mut opt_vals = vec![T::zero(); n_opt];
        let mut dopt_dell = vec![T::zero(); n_opt * d_n];

        for p in 0..n_paths {
            let q_mat = &g.q_mats[p * d_n * d_n..(p + 1) * d_n * d_n];
            let mut q_ell = [T::zero(); 16];
            let mut vix2 = T::zero();
            for a in 0..d_n {
                let row_off = a * d_n;
                let mut acc = T::zero();
                for b in 0..d_n {
                    acc += ell[b] * q_mat[row_off + b];
                }
                q_ell[a] = acc;
                vix2 += ell[a] * acc;
            }
            let pos_branch = vix2.val() >= 0.0;
            let sqrt_vix2 = (vix2.max_val(T::zero()) + T::from_f64(1e-30)).sqrt();
            let vix_t = sqrt_vix2 * vix_scale;
            let inv_sqrt = if pos_branch {
                T::from_f64(vix_scale) / sqrt_vix2
            } else {
                T::zero()
            };

            fut_val += vix_t * inv_n;
            let dv_scale = inv_sqrt * inv_n;
            for a in 0..d_n {
                dfut_dell[a] += q_ell[a] * dv_scale;
            }

            for (loc, &opt_idx) in g.option_indices.iter().enumerate() {
                let q = &vix_option_quotes[opt_idx];
                let (c, put) = smooth_vix_call_put(vix_t, q.strike, payoff_eps);
                let payoff = if q.is_call { c } else { put };
                opt_vals[loc] += payoff * q.discount_factor * inv_n;

                let dpay_dv = smooth_vix_payoff_dv(vix_t, q.strike, q.is_call, payoff_eps);
                let factor = dpay_dv * q.discount_factor * dv_scale;
                let row_off = loc * d_n;
                for a in 0..d_n {
                    dopt_dell[row_off + a] += q_ell[a] * factor;
                }
            }
        }

        for &fut_idx in &g.future_indices {
            let q = &vix_future_quotes[fut_idx];
            let res = (fut_val - q.market_price) * q.weight;
            for a in 0..d_n {
                grad[a] += res * dfut_dell[a];
            }
        }
        for (loc, &opt_idx) in g.option_indices.iter().enumerate() {
            let q = &vix_option_quotes[opt_idx];
            let res = (opt_vals[loc] - q.market_price) * q.weight;
            let row_off = loc * d_n;
            for a in 0..d_n {
                grad[a] += res * dopt_dell[row_off + a];
            }
        }
    }

    // 3. Tikhonov ridge regularization is in physical units.
    scale_factor_words(&mut grad[..d_n], cache.factor_scale);
    if ridge_lambda > 0.0 {
        for a in 0..d_n {
            grad[a] += (theta[a] - ell_prior[a]) * ridge_lambda;
        }
    }

    grad
}

type LiftedQuotes<U> = (
    Vec<SpxOptionQuote<U>>,
    Vec<VixFutureQuote<U>>,
    Vec<VixOptionQuote<U>>,
);

fn lift_primal_quotes<U: Real>(
    spx: &[SpxOptionQuote<f64>],
    vix_f: &[VixFutureQuote<f64>],
    vix_o: &[VixOptionQuote<f64>],
) -> LiftedQuotes<U> {
    let spx_u = spx
        .iter()
        .map(|q| SpxOptionQuote {
            expiry: q.expiry,
            strike: U::from_f64(q.strike),
            is_call: q.is_call,
            market_price: U::from_f64(q.market_price),
            weight: q.weight,
        })
        .collect();
    let vix_f_u = vix_f
        .iter()
        .map(|q| VixFutureQuote {
            expiry: q.expiry,
            vix_window: q.vix_window,
            market_price: U::from_f64(q.market_price),
            weight: q.weight,
        })
        .collect();
    let vix_o_u = vix_o
        .iter()
        .map(|q| VixOptionQuote {
            expiry: q.expiry,
            vix_window: q.vix_window,
            strike: U::from_f64(q.strike),
            discount_factor: U::from_f64(q.discount_factor),
            is_call: q.is_call,
            market_price: U::from_f64(q.market_price),
            weight: q.weight,
        })
        .collect();
    (spx_u, vix_f_u, vix_o_u)
}

/// Evaluates primal residuals & exact forward-mode `Dual<N>` Jacobian for Levenberg–Marquardt.
#[allow(clippy::too_many_arguments)]
fn eval_lm_residual_dual<const N: usize>(
    cache: &JointCalibrationCache,
    theta: &DVector<f64>,
    fixed_rho: f64,
    calibrate_rho: bool,
    spot: f64,
    rate: f64,
    div: f64,
    spx_quotes: &[SpxOptionQuote<f64>],
    vix_future_quotes: &[VixFutureQuote<f64>],
    vix_option_quotes: &[VixOptionQuote<f64>],
    ridge_lambda: f64,
    ell_prior: &[f64],
    vix_scale: f64,
    payoff_eps: f64,
) -> (DVector<f64>, DMatrix<f64>) {
    let d_n = cache.d_n;
    let p_dim = theta.nrows();

    let ell_d: Vec<Dual<N>> = (0..d_n).map(|a| Dual::<N>::variable(theta[a], a)).collect();
    let rho_d = if calibrate_rho {
        Dual::<N>::variable(theta[d_n], d_n).tanh() * SIG_VOL_RHO_MAX
    } else {
        Dual::<N>::from_value(fixed_rho)
    };
    let (spx_q_d, vix_f_d, vix_o_d) =
        lift_primal_quotes::<Dual<N>>(spx_quotes, vix_future_quotes, vix_option_quotes);

    let (spx_m, vix_f_m, vix_o_m, _) = eval_joint_prices_from_cache(
        cache,
        &ell_d,
        rho_d,
        Dual::<N>::from_value(spot),
        Dual::<N>::from_value(rate),
        Dual::<N>::from_value(div),
        &spx_q_d,
        &vix_f_d,
        &vix_o_d,
        vix_scale,
        payoff_eps,
    );

    let m_quotes = spx_quotes.len() + vix_future_quotes.len() + vix_option_quotes.len();
    let has_ridge = ridge_lambda > 0.0;
    let base_rows = m_quotes + if has_ridge { d_n } else { 0 };
    // Append one zero residual row whenever `base_rows == p_dim` so `m_rows > p_dim` and
    // `ql_math::levenberg_marquardt` runs its nonzero-residual stationarity checks cleanly.
    let m_rows = if base_rows == p_dim {
        base_rows + 1
    } else {
        base_rows
    };
    let mut r = DVector::<f64>::zeros(m_rows);
    let mut j = DMatrix::<f64>::zeros(m_rows, p_dim);

    let mut row = 0usize;
    let mut fill_block = |preds: &[Dual<N>], weights_mkts: &[(f64, f64)]| {
        for (pred, &(w, mkt)) in preds.iter().zip(weights_mkts) {
            let sw = w.sqrt();
            r[row] = sw * (pred.val - mkt);
            for col in 0..p_dim {
                j[(row, col)] = sw * pred.d[col];
            }
            row += 1;
        }
    };
    let spx_wm: Vec<_> = spx_quotes
        .iter()
        .map(|q| (q.weight, q.market_price))
        .collect();
    let vf_wm: Vec<_> = vix_future_quotes
        .iter()
        .map(|q| (q.weight, q.market_price))
        .collect();
    let vo_wm: Vec<_> = vix_option_quotes
        .iter()
        .map(|q| (q.weight, q.market_price))
        .collect();
    fill_block(&spx_m, &spx_wm);
    fill_block(&vix_f_m, &vf_wm);
    fill_block(&vix_o_m, &vo_wm);
    if has_ridge {
        let sr = ridge_lambda.sqrt();
        for a in 0..d_n {
            r[row + a] = sr * (theta[a] - ell_prior[a]);
            j[(row + a, a)] = sr;
        }
    }
    (r, j)
}

/// Computes exact symmetric Hessian $H_0 = \nabla_\theta G(\theta, q_0)$ and primal gradient $G(\theta, q_0)$
/// via a single forward-mode `Dual<N>` pass over [`eval_optimality_gradient_t`].
#[allow(clippy::too_many_arguments)]
fn eval_grad_and_hessian_dual<const N: usize>(
    cache: &JointCalibrationCache,
    theta: &[f64],
    fixed_rho: f64,
    calibrate_rho: bool,
    spot: f64,
    rate: f64,
    div: f64,
    spx_quotes: &[SpxOptionQuote<f64>],
    vix_future_quotes: &[VixFutureQuote<f64>],
    vix_option_quotes: &[VixOptionQuote<f64>],
    ridge_lambda: f64,
    ell_prior: &[f64],
    vix_scale: f64,
    payoff_eps: f64,
) -> (DVector<f64>, DMatrix<f64>) {
    let p_dim = theta.len();
    let theta_d: Vec<Dual<N>> = theta
        .iter()
        .enumerate()
        .map(|(a, &v)| Dual::<N>::variable(v, a))
        .collect();
    let (spx_q_d, vix_f_d, vix_o_d) =
        lift_primal_quotes::<Dual<N>>(spx_quotes, vix_future_quotes, vix_option_quotes);

    let g_d = eval_optimality_gradient_t(
        cache,
        &theta_d,
        Dual::<N>::from_value(fixed_rho),
        calibrate_rho,
        Dual::<N>::from_value(spot),
        Dual::<N>::from_value(rate),
        Dual::<N>::from_value(div),
        &spx_q_d,
        &vix_f_d,
        &vix_o_d,
        ridge_lambda,
        ell_prior,
        vix_scale,
        payoff_eps,
    );

    let mut g = DVector::<f64>::zeros(p_dim);
    let mut h = DMatrix::<f64>::zeros(p_dim, p_dim);
    for a in 0..p_dim {
        g[a] = g_d[a].val;
        for b in 0..p_dim {
            h[(a, b)] = g_d[a].d[b];
        }
    }
    let h_sym = (&h + h.transpose()) * 0.5;
    (g, h_sym)
}

fn invert_hessian_svd_guarded(h: &DMatrix<f64>) -> SigResult<(DMatrix<f64>, f64)> {
    let p = h.nrows();
    if h.iter().any(|x| !x.is_finite()) {
        return Err(SignatureVolError::CalibrationFailed(
            "non-finite calibration Hessian".into(),
        ));
    }
    let svd = h.clone().svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !s_max.is_finite() || s_max <= 1e-15 {
        return Err(SignatureVolError::CalibrationFailed(
            "singular zero Hessian at calibration optimum".into(),
        ));
    }
    let cond = if s_min > 0.0 {
        s_max / s_min
    } else {
        f64::INFINITY
    };
    if !cond.is_finite() || cond > 1e12 || s_min <= 1e-12 * s_max {
        return Err(SignatureVolError::CalibrationFailed(format!(
            "rank-deficient or ill-conditioned calibration Hessian (cond={cond:.3e})"
        )));
    }
    let eye = DMatrix::<f64>::identity(p, p);
    let h_inv = h
        .clone()
        .lu()
        .solve(&eye)
        .or_else(|| svd.solve(&eye, 1e-12 * s_max).ok())
        .ok_or_else(|| {
            SignatureVolError::CalibrationFailed("SVD Hessian inversion failed".into())
        })?;
    if h_inv.iter().any(|x| !x.is_finite()) {
        return Err(SignatureVolError::CalibrationFailed(
            "non-finite Hessian inverse".into(),
        ));
    }
    Ok((h_inv, cond))
}

fn apply_f64_mat_to_t_vec<T: Real>(mat: &DMatrix<f64>, vec: &[T]) -> Vec<T> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let mut out = vec![T::zero(); rows];
    for (i, slot) in out.iter_mut().enumerate().take(rows) {
        let mut acc = T::zero();
        for (j, &vj) in vec.iter().enumerate().take(cols) {
            acc = vj.mul_add(T::from_f64(mat[(i, j)]), acc);
        }
        *slot = acc;
    }
    out
}

/// Jointly calibrates [`SignatureVolModel`] $(\ell[, \rho])$ to SPX option strips, VIX futures,
/// and VIX option strips on a frozen [`SignaturePathBank`] via damped Levenberg–Marquardt
/// with exact forward-mode `Dual` Jacobians, followed by exact Newton optimality polish and
/// exact 1st- and 2nd-order `<T: Real>` IFT sensitivity lifting.
///
/// Exact `<T: Real>` IFT sensitivities are supported with respect to `(spot, rate, div,
/// strikes, discount_factor, market_prices)` and fixed `initial_model.rho` (when
/// `calibrate_rho == false`). Because `bank` freezes `(lambda, eta)` and quote expiries on
/// an `f64` grid, active AD lanes on `initial_model.lambda` or `initial_model.eta` are
/// rejected with [`SignatureVolError::InvalidInput`] (use [`PureOuPolynomialVolModel`] for
/// analytic OU-parameter AD).
#[allow(clippy::too_many_arguments)]
pub fn try_calibrate_signature_vol_joint_ift<T: Real>(
    initial_model: &SignatureVolModel<T>,
    bank: &SignaturePathBank,
    spot: T,
    rate: T,
    div: T,
    spx_quotes: &[SpxOptionQuote<T>],
    vix_future_quotes: &[VixFutureQuote<T>],
    vix_option_quotes: &[VixOptionQuote<T>],
    config: &SignatureVolCalibrationConfig,
) -> SigResult<SignatureVolCalibrationResult<T>> {
    TapeScope::rollback_on_err(|| {
        validate_model_matches_bank(initial_model, bank)?;
        check_pos(spot, "spot must be > 0")?;
        check_finite(rate, "rate must be finite")?;
        check_finite(div, "div must be finite")?;
        check_nonneg(config.ridge_lambda, "ridge_lambda must be >= 0")?;
        check_pos(config.tol, "calibration tol must be > 0")?;
        check_pos(config.vix_scale, "vix_scale must be > 0")?;
        check_nonneg(config.payoff_smoothing_eps, "payoff_smoothing_eps >= 0")?;
        if config.max_iter == 0 {
            return Err(SignatureVolError::InvalidInput("max_iter must be >= 1"));
        }

        let d_n = signature_word_count(initial_model.level);
        let p_dim = d_n + usize::from(config.calibrate_rho);
        let m_quotes = spx_quotes.len() + vix_future_quotes.len() + vix_option_quotes.len();
        if m_quotes == 0 {
            return Err(SignatureVolError::InvalidInput(
                "at least one SPX or VIX market quote is required",
            ));
        }
        if config.ridge_lambda == 0.0 && m_quotes < p_dim {
            return Err(SignatureVolError::InvalidInput(
                "unregularized calibration requires at least as many quotes as active parameters",
            ));
        }
        if config.calibrate_rho && spx_quotes.is_empty() {
            return Err(SignatureVolError::InvalidInput(
                "calibrating rho requires at least one SPX quote",
            ));
        }

        let ell_prior = match &config.ell_prior {
            Some(v) => {
                if v.len() != d_n {
                    return Err(SignatureVolError::DimensionMismatch);
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(SignatureVolError::NonFinite("ell_prior must be finite"));
                }
                v.clone()
            }
            None => vec![0.0_f64; d_n],
        };

        for q in spx_quotes {
            check_pos(q.expiry, "SPX quote expiry must be > 0")?;
            check_pos(q.strike, "SPX quote strike must be > 0")?;
            check_nonneg(q.market_price, "SPX quote market_price must be >= 0")?;
            check_pos(q.weight, "SPX quote weight must be > 0")?;
        }
        for q in vix_future_quotes {
            check_pos(q.expiry, "VIX future expiry must be > 0")?;
            check_pos(q.vix_window, "VIX future vix_window must be > 0")?;
            check_nonneg(q.market_price, "VIX future market_price must be >= 0")?;
            check_pos(q.weight, "VIX future weight must be > 0")?;
        }
        for q in vix_option_quotes {
            check_pos(q.expiry, "VIX option expiry must be > 0")?;
            check_pos(q.vix_window, "VIX option vix_window must be > 0")?;
            check_pos(q.strike, "VIX option strike must be > 0")?;
            check_pos(q.discount_factor, "VIX option discount_factor must be > 0")?;
            check_nonneg(q.market_price, "VIX option market_price must be >= 0")?;
            check_pos(q.weight, "VIX option weight must be > 0")?;
        }

        let cache =
            JointCalibrationCache::build(bank, spx_quotes, vix_future_quotes, vix_option_quotes)?;

        let (spx_primal, vix_f_primal, vix_o_primal) = (
            spx_quotes
                .iter()
                .map(|q| SpxOptionQuote {
                    expiry: q.expiry,
                    strike: q.strike.val(),
                    is_call: q.is_call,
                    market_price: q.market_price.val(),
                    weight: q.weight,
                })
                .collect::<Vec<_>>(),
            vix_future_quotes
                .iter()
                .map(|q| VixFutureQuote {
                    expiry: q.expiry,
                    vix_window: q.vix_window,
                    market_price: q.market_price.val(),
                    weight: q.weight,
                })
                .collect::<Vec<_>>(),
            vix_option_quotes
                .iter()
                .map(|q| VixOptionQuote {
                    expiry: q.expiry,
                    vix_window: q.vix_window,
                    strike: q.strike.val(),
                    discount_factor: q.discount_factor.val(),
                    is_call: q.is_call,
                    market_price: q.market_price.val(),
                    weight: q.weight,
                })
                .collect::<Vec<_>>(),
        );

        let spot0 = spot.val();
        let rate0 = rate.val();
        let div0 = div.val();
        let fixed_rho0 = initial_model.rho.val();

        let mut x0 = DVector::<f64>::zeros(p_dim);
        for a in 0..d_n {
            x0[a] = initial_model.ell[a].val();
        }
        if x0.rows(0, d_n).iter().all(|&x| x == 0.0) {
            x0[0] = 0.20;
        }
        if config.calibrate_rho {
            let scaled = (fixed_rho0 / SIG_VOL_RHO_MAX).clamp(-0.999, 0.999);
            x0[d_n] = scaled.atanh();
        }

        macro_rules! dispatch_dual {
            ($p:expr, $func:ident, $($arg:expr),+ $(,)?) => {
                if $p <= 4 {
                    $func::<4>($($arg),+)
                } else if $p <= 8 {
                    $func::<8>($($arg),+)
                } else {
                    $func::<16>($($arg),+)
                }
            };
        }

        let eval_lm = |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) {
            dispatch_dual!(
                p_dim,
                eval_lm_residual_dual,
                &cache,
                x,
                fixed_rho0,
                config.calibrate_rho,
                spot0,
                rate0,
                div0,
                &spx_primal,
                &vix_f_primal,
                &vix_o_primal,
                config.ridge_lambda,
                &ell_prior,
                config.vix_scale,
                config.payoff_smoothing_eps,
            )
        };

        let mut theta_star: Vec<f64> =
            levenberg_marquardt(x0, eval_lm, config.tol, config.max_iter)
                .map_err(|e| {
                    SignatureVolError::CalibrationFailed(format!("LM solver failed: {e:?}"))
                })?
                .iter()
                .copied()
                .collect();

        let eval_gh = |th: &[f64]| -> (DVector<f64>, DMatrix<f64>) {
            dispatch_dual!(
                p_dim,
                eval_grad_and_hessian_dual,
                &cache,
                th,
                fixed_rho0,
                config.calibrate_rho,
                spot0,
                rate0,
                div0,
                &spx_primal,
                &vix_f_primal,
                &vix_o_primal,
                config.ridge_lambda,
                &ell_prior,
                config.vix_scale,
                config.payoff_smoothing_eps,
            )
        };

        // Exact damped Newton optimality polish driving ||G(theta*, q_0)|| -> machine precision
        // so 2nd-order finite-difference checks match Dual2 IFT cleanly even at nonzero residual.
        let (mut g_primal, mut h_primal) = eval_gh(&theta_star);
        let mut grad_norm = g_primal.norm();
        for _ in 0..8 {
            if grad_norm <= 1e-13 {
                break;
            }
            let Some(step) = h_primal.clone().lu().solve(&(-&g_primal)) else {
                break;
            };
            if step.iter().any(|v| !v.is_finite()) {
                break;
            }
            let mut alpha = 1.0_f64;
            let mut improved = false;
            for _ in 0..8 {
                let cand: Vec<f64> = theta_star
                    .iter()
                    .enumerate()
                    .map(|(a, &v)| v + alpha * step[a])
                    .collect();
                let (g_cand, h_cand) = eval_gh(&cand);
                let gn_cand = g_cand.norm();
                if gn_cand.is_finite() && gn_cand < grad_norm {
                    theta_star = cand;
                    g_primal = g_cand;
                    h_primal = h_cand;
                    grad_norm = gn_cand;
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }

        let (h_inv, hessian_condition_number) = invert_hessian_svd_guarded(&h_primal)?;

        // Compute primal physical-coordinate sensitivity matrix d theta_phys* / d q = -H_0^{-1} J_q
        // using forward-mode Jacobian J_m = d m / d theta_unconstrained at theta_star.
        let (_, j_full) = eval_lm(&DVector::from_column_slice(&theta_star));
        let mut g_q = DMatrix::<f64>::zeros(p_dim, m_quotes);
        let all_weights = spx_quotes
            .iter()
            .map(|q| q.weight)
            .chain(vix_future_quotes.iter().map(|q| q.weight))
            .chain(vix_option_quotes.iter().map(|q| q.weight));
        for (q_col, w) in all_weights.enumerate() {
            let sw = w.sqrt();
            for a in 0..p_dim {
                g_q[(a, q_col)] = -sw * j_full[(q_col, a)];
            }
        }
        let mut ift_jacobian_dtheta_dq = -&h_inv * g_q;
        if config.calibrate_rho {
            let th0 = theta_star[d_n].tanh();
            let drho_du0 = SIG_VOL_RHO_MAX * (1.0 - th0 * th0);
            for col in 0..m_quotes {
                ift_jacobian_dtheta_dq[(d_n, col)] *= drho_du0;
            }
        }

        // Exact arbitrary-order <T: Real> IFT lift via residual-centering Newton passes
        // on the exact optimality gradient G(theta, q) = 0.
        let mut theta_t: Vec<T> = theta_star.iter().copied().map(T::from_f64).collect();
        let passes = T::derivative_order().max(1);
        for _ in 0..passes {
            let g_t = eval_optimality_gradient_t(
                &cache,
                &theta_t,
                initial_model.rho,
                config.calibrate_rho,
                spot,
                rate,
                div,
                spx_quotes,
                vix_future_quotes,
                vix_option_quotes,
                config.ridge_lambda,
                &ell_prior,
                config.vix_scale,
                config.payoff_smoothing_eps,
            );
            let mut active = T::derivative_order() >= 2;
            let mut g_centered = Vec::with_capacity(p_dim);
            for gv in g_t {
                check_finite(gv, "non-finite optimality gradient during IFT lift")?;
                let c = gv - T::from_f64(gv.val());
                active |= c.has_nonzero_derivative_lanes();
                g_centered.push(c);
            }
            if !active {
                break;
            }
            let delta = apply_f64_mat_to_t_vec(&h_inv, &g_centered);
            for a in 0..p_dim {
                theta_t[a] -= delta[a];
                check_finite(theta_t[a], "non-finite IFT-lifted parameter")?;
            }
        }

        let ell_lifted = theta_t[0..d_n].to_vec();
        let rho_lifted = if config.calibrate_rho {
            theta_t[d_n].tanh() * SIG_VOL_RHO_MAX
        } else {
            initial_model.rho
        };
        let calibrated_model = SignatureVolModel {
            ell: ell_lifted,
            rho: rho_lifted,
            lambda: initial_model.lambda,
            eta: initial_model.eta,
            level: initial_model.level,
        };

        let (spx_model_prices, vix_future_model_prices, vix_option_model_prices, min_vix2) =
            eval_joint_prices_from_cache(
                &cache,
                &calibrated_model.ell,
                calibrated_model.rho,
                spot,
                rate,
                div,
                spx_quotes,
                vix_future_quotes,
                vix_option_quotes,
                config.vix_scale,
                config.payoff_smoothing_eps,
            );

        let mut weighted_sq = T::zero();
        let mut unweighted_sq = T::zero();
        let mut accum_err = |pred: T, mkt: T, w: f64| {
            let d = pred - mkt;
            let d2 = d * d;
            weighted_sq += d2 * w;
            unweighted_sq += d2;
        };
        for (&p, q) in spx_model_prices.iter().zip(spx_quotes) {
            accum_err(p, q.market_price, q.weight);
        }
        for (&p, q) in vix_future_model_prices.iter().zip(vix_future_quotes) {
            accum_err(p, q.market_price, q.weight);
        }
        for (&p, q) in vix_option_model_prices.iter().zip(vix_option_quotes) {
            accum_err(p, q.market_price, q.weight);
        }
        let mut ridge_term = T::zero();
        if config.ridge_lambda > 0.0 {
            for a in 0..d_n {
                let d = calibrated_model.ell[a] - ell_prior[a];
                ridge_term += d * d;
            }
            ridge_term *= T::from_f64(config.ridge_lambda);
        }
        let objective = (weighted_sq + ridge_term) * 0.5;
        let mse = unweighted_sq / (m_quotes as f64);
        let rmse = if mse.val() > 1e-30 {
            mse.sqrt()
        } else {
            T::zero()
        };

        Ok(SignatureVolCalibrationResult {
            model: calibrated_model,
            spx_model_prices,
            vix_future_model_prices,
            vix_option_model_prices,
            rmse,
            objective,
            grad_norm,
            hessian_condition_number,
            min_vix2,
            ift_jacobian_dtheta_dq,
        })
    })
}
