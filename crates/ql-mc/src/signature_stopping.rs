//! Primal-dual path-signature optimal stopping for non-Markovian and rough processes.
//!
//! Implements the signature-based Longstaff--Schwartz primal stopping rule and
//! non-nested discrete Itô signature martingale dual upper bound of Bayer,
//! Pelizzari & Schoenmakers (`arXiv:2312.03444`, *Finance & Stochastics*),
//! including incremental $O(D)$ Chen signature updates, canonical Lyndon-word
//! Lie-algebra log-signature projection for arbitrary truncation depth $N \ge 1$
//! (capped by [`MAX_SIGNATURE_LEVEL`] and [`MAX_SIGNATURE_DIMENSION`]), filtration-adapted
//! Cholesky generators for fractional Brownian motion and rough Bergomi, and
//! `Real`-generic Envelope/Danskin sensitivities.

use crate::{
    MonteCarloMoments, PhiloxRng, SampleError,
    sample_moments::{AntitheticMean, AntitheticStats},
};
use core::fmt;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, smooth_min_slice, smooth_positive_part};

/// Maximum supported signature and log-signature truncation level.
pub const MAX_SIGNATURE_LEVEL: usize = 16;

/// Maximum allowed truncated signature tensor dimension $D = \sum_{m=0}^N c^m$ to prevent memory explosion.
pub const MAX_SIGNATURE_DIMENSION: usize = 131_072;

/// Minimum Ridge regularization floor for continuation regressions.
pub const MIN_RIDGE_LAMBDA: f64 = 1e-8;

/// Errors returned by signature optimal stopping and rough path simulation routines.
#[derive(Debug, Clone, PartialEq)]
pub enum SignatureStoppingError {
    /// Invalid model, grid, or configuration parameter.
    InvalidInput(String),
    /// Unsupported signature truncation level (must be in `1..=MAX_SIGNATURE_LEVEL`).
    InvalidTruncationLevel(usize),
    /// Inconsistent path, state, channel, or Brownian driver dimensions.
    DimensionMismatch {
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        actual: usize,
        /// Context describing the mismatched array.
        context: &'static str,
    },
    /// Invalid Hurst exponent (must lie strictly in `(0, 1)`).
    InvalidHurstExponent(f64),
    /// Continuation Ridge regression failed to produce finite weights.
    RegressionFailed(String),
    /// Smooth log-sum-exp martingale dual optimization failed.
    DualOptimizationFailed(String),
}

impl fmt::Display for SignatureStoppingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid signature stopping input: {msg}"),
            Self::InvalidTruncationLevel(level) => write!(
                f,
                "invalid signature truncation level {level}; expected 1..={MAX_SIGNATURE_LEVEL}"
            ),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidHurstExponent(h) => {
                write!(f, "invalid Hurst exponent {h}; expected 0 < H < 1")
            }
            Self::RegressionFailed(msg) => write!(f, "signature primal regression failed: {msg}"),
            Self::DualOptimizationFailed(msg) => {
                write!(f, "signature dual optimization failed: {msg}")
            }
        }
    }
}

impl std::error::Error for SignatureStoppingError {}

/// Choice of path-signature feature representation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SignatureBasisKind {
    /// Full truncated tensor-algebra signature $S^{\le N}_{0, t} \in T^{\le N}(\mathbb{R}^c)$.
    TruncatedSignature,
    /// Exact tensor logarithm $\log_{\otimes}^{\le N}(S^{\le N}_{0, t})$ projected onto
    /// the canonical Lyndon-word Lie commutator basis.
    TruncatedLogSignature,
}

/// Lifting mode from raw $d$-dimensional state paths to $c$-channel augmented paths.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StateAugmentationMode {
    /// Prepend normalized time: $\widehat{X}_{t_k} = (t_k / T, X_{t_k}) \in \mathbb{R}^{1 + d}$.
    TimeState,
    /// Prepend normalized time and append intrinsic payoff:
    /// $\widehat{X}_{t_k} = (t_k / T, X_{t_k}, g(t_k, X_{t_k})) \in \mathbb{R}^{2 + d}$.
    PayoffExtended,
    /// Prepend normalized time and append intrinsic payoff plus first two Laguerre
    /// polynomial channels: $\widehat{X}_{t_k} \in \mathbb{R}^{4 + d}$.
    PayoffAndLaguerre,
}

impl StateAugmentationMode {
    /// Augmented channel count $c$ for raw state dimension `state_dim`.
    pub fn augmented_channels(self, state_dim: usize) -> usize {
        match self {
            Self::TimeState => 1 + state_dim,
            Self::PayoffExtended => 2 + state_dim,
            Self::PayoffAndLaguerre => 4 + state_dim,
        }
    }
}

#[inline]
fn level_offsets(
    channels: usize,
    level: usize,
) -> Result<(Vec<usize>, usize), SignatureStoppingError> {
    if !(1..=MAX_SIGNATURE_LEVEL).contains(&level) {
        return Err(SignatureStoppingError::InvalidTruncationLevel(level));
    }
    if channels < 2 {
        return Err(SignatureStoppingError::InvalidInput(format!(
            "augmented path requires at least 2 channels, got {channels}"
        )));
    }
    let mut offsets = Vec::with_capacity(level + 2);
    let mut pow_c = 1usize;
    let mut total = 0usize;
    for m in 0..=level {
        offsets.push(total);
        total = total.checked_add(pow_c).ok_or_else(|| {
            SignatureStoppingError::InvalidInput("signature tensor dimension overflow".into())
        })?;
        if total > MAX_SIGNATURE_DIMENSION {
            return Err(SignatureStoppingError::InvalidInput(format!(
                "signature tensor dimension {total} exceeds cap {MAX_SIGNATURE_DIMENSION} (channels={channels}, level={level})"
            )));
        }
        if m < level {
            pow_c = pow_c.checked_mul(channels).ok_or_else(|| {
                SignatureStoppingError::InvalidInput("signature tensor power overflow".into())
            })?;
        }
    }
    offsets.push(total);
    Ok((offsets, total))
}

/// Dimension $D = \sum_{m=0}^N c^m$ of the truncated tensor algebra $T^{\le N}(\mathbb{R}^c)$.
pub fn signature_dimension(channels: usize, level: usize) -> Result<usize, SignatureStoppingError> {
    Ok(level_offsets(channels, level)?.1)
}

fn mobius(mut n: usize) -> i128 {
    let mut mu = 1i128;
    let mut p = 2usize;
    while p * p <= n {
        if n.is_multiple_of(p) {
            n /= p;
            if n.is_multiple_of(p) {
                return 0;
            }
            mu = -mu;
        }
        p += 1;
    }
    if n > 1 {
        mu = -mu;
    }
    mu
}

/// Dimension $D_{\text{log}} = \sum_{m=1}^N M(c, m)$ of the truncated free Lie algebra
/// (Witt formula $M(c, m) = \frac{1}{m}\sum_{d \mid m} \mu(d) c^{m/d}$ over Lyndon words of length $1 \dots N$).
pub fn log_signature_dimension(
    channels: usize,
    level: usize,
) -> Result<usize, SignatureStoppingError> {
    let _ = level_offsets(channels, level)?;
    let c = channels as i128;
    let mut total = 0usize;
    for m in 1..=level {
        let mut sum = 0i128;
        for d in 1..=m {
            if m.is_multiple_of(d) {
                let mu = mobius(d);
                if mu != 0 {
                    sum += mu * c.pow((m / d) as u32);
                }
            }
        }
        total += (sum / (m as i128)) as usize;
    }
    Ok(total)
}

/// Unit element $\mathbf{1} = (1, 0, \dots, 0) \in T^{\le N}(\mathbb{R}^c)$.
pub fn identity_signature(
    channels: usize,
    level: usize,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let (_, dim) = level_offsets(channels, level)?;
    let mut sig = vec![0.0; dim];
    sig[0] = 1.0;
    Ok(sig)
}

/// Advance a truncated signature $S^{\le N}_{0, t_k} \in T^{\le N}(\mathbb{R}^c)$ by one
/// piecewise-linear increment $\Delta \widehat{X}_k \in \mathbb{R}^c$ in $O(D)$ operations
/// in-place via Chen's identity $S^{\le N}_{0, t_{k+1}} = S^{\le N}_{0, t_k} \otimes \exp_{\otimes}^{\le N}(\Delta \widehat{X}_k)$.
pub fn step_signature(
    sig: &mut [f64],
    increment: &[f64],
    channels: usize,
    level: usize,
) -> Result<(), SignatureStoppingError> {
    let (offsets, dim) = level_offsets(channels, level)?;
    if sig.len() != dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: dim,
            actual: sig.len(),
            context: "step_signature tensor buffer",
        });
    }
    if increment.len() != channels {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: channels,
            actual: increment.len(),
            context: "step_signature increment",
        });
    }
    // Keep the last valid prefix available if the next tensor overflows.
    let mut next = sig.to_vec();
    step_signature_unchecked(&mut next, increment, channels, level, &offsets);
    check_signature_values(&next, "signature update")?;
    sig.copy_from_slice(&next);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn step_signature_level_rec<T: Real>(
    sig: &mut [T],
    dx: &[T],
    c: usize,
    offsets: &[usize],
    target_m: usize,
    depth: usize,
    prefix_idx: usize,
    prev_t: T,
) {
    let next_depth = depth + 1;
    if next_depth == target_m {
        let base = offsets[target_m] + prefix_idx * c;
        for i in 0..c {
            sig[base + i] += prev_t * dx[i];
        }
    } else {
        let scale = 1.0 / ((target_m - depth) as f64);
        let o_next = offsets[next_depth];
        let base_idx = prefix_idx * c;
        for i in 0..c {
            let idx = base_idx + i;
            let t_next = sig[o_next + idx] + prev_t * dx[i] * scale;
            step_signature_level_rec(sig, dx, c, offsets, target_m, next_depth, idx, t_next);
        }
    }
}

#[inline]
fn step_signature_unchecked<T: Real>(
    sig: &mut [T],
    dx: &[T],
    c: usize,
    level: usize,
    offsets: &[usize],
) {
    let s0 = sig[0];
    for target_m in (5..=level).rev() {
        step_signature_level_rec(sig, dx, c, offsets, target_m, 0, 0, s0);
    }
    let o1 = offsets[1];
    if level >= 4 {
        let o2 = offsets[2];
        let o3 = offsets[3];
        let o4 = offsets[4];
        for i1 in 0..c {
            let t1 = sig[o1 + i1] + s0 * dx[i1] * 0.25;
            for i2 in 0..c {
                let idx2 = i1 * c + i2;
                let t2 = sig[o2 + idx2] + t1 * dx[i2] * (1.0 / 3.0);
                for i3 in 0..c {
                    let idx3 = idx2 * c + i3;
                    let t3 = sig[o3 + idx3] + t2 * dx[i3] * 0.5;
                    let base4 = o4 + idx3 * c;
                    for i4 in 0..c {
                        sig[base4 + i4] += t3 * dx[i4];
                    }
                }
            }
        }
    }
    if level >= 3 {
        let o2 = offsets[2];
        let o3 = offsets[3];
        for i1 in 0..c {
            let t1 = sig[o1 + i1] + s0 * dx[i1] * (1.0 / 3.0);
            for i2 in 0..c {
                let idx2 = i1 * c + i2;
                let t2 = sig[o2 + idx2] + t1 * dx[i2] * 0.5;
                let base3 = o3 + idx2 * c;
                for i3 in 0..c {
                    sig[base3 + i3] += t2 * dx[i3];
                }
            }
        }
    }
    if level >= 2 {
        let o2 = offsets[2];
        for i1 in 0..c {
            let t1 = sig[o1 + i1] + s0 * dx[i1] * 0.5;
            let base2 = o2 + i1 * c;
            for i2 in 0..c {
                sig[base2 + i2] += t1 * dx[i2];
            }
        }
    }
    for i1 in 0..c {
        sig[o1 + i1] += s0 * dx[i1];
    }
}

/// Truncated tensor product $A \otimes B \in T^{\le N}(\mathbb{R}^c)$.
pub fn tensor_product_truncated(
    a: &[f64],
    b: &[f64],
    channels: usize,
    level: usize,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let (offsets, dim) = level_offsets(channels, level)?;
    if a.len() != dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: dim,
            actual: a.len(),
            context: "tensor_product_truncated lhs",
        });
    }
    if b.len() != dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: dim,
            actual: b.len(),
            context: "tensor_product_truncated rhs",
        });
    }
    check_signature_values(a, "tensor product input")?;
    check_signature_values(b, "tensor product input")?;
    let mut out = vec![0.0; dim];
    tensor_product_into(a, b, level, &offsets, &mut out);
    check_signature_values(&out, "tensor product")?;
    Ok(out)
}

#[inline]
fn tensor_product_into<T: Real>(a: &[T], b: &[T], level: usize, offsets: &[usize], out: &mut [T]) {
    out.fill(T::zero());
    for m in 0..=level {
        let out_base = offsets[m];
        for p in 0..=m {
            let q = m - p;
            let len_p = offsets[p + 1] - offsets[p];
            let len_q = offsets[q + 1] - offsets[q];
            let a_base = offsets[p];
            let b_base = offsets[q];
            for ru in 0..len_p {
                let av = a[a_base + ru];
                if av.val() == 0.0 && !av.has_nonzero_derivative_lanes() {
                    continue;
                }
                let dst = out_base + ru * len_q;
                for rv in 0..len_q {
                    out[dst + rv] += av * b[b_base + rv];
                }
            }
        }
    }
}

/// Truncated tensor exponential $\exp_{\otimes}^{\le N}(X) = \sum_{k=0}^N \frac{1}{k!} X^{\otimes k}$
/// for a tensor element $X \in T^{\le N}(\mathbb{R}^c)$ with zero scalar part ($X_0 = 0$).
pub fn tensor_exp_truncated(
    x: &[f64],
    channels: usize,
    level: usize,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let (offsets, dim) = level_offsets(channels, level)?;
    if x.len() != dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: dim,
            actual: x.len(),
            context: "tensor_exp_truncated input",
        });
    }
    if !x[0].is_finite() || x[0].abs() > 1e-12 {
        return Err(SignatureStoppingError::InvalidInput(
            "tensor_exp_truncated requires scalar level-0 component to be 0".into(),
        ));
    }
    let mut acc = vec![0.0; dim];
    acc[0] = 1.0;
    let mut prod = vec![0.0; dim];
    for k in (1..=level).rev() {
        tensor_product_into(x, &acc, level, &offsets, &mut prod);
        let inv_k = 1.0 / (k as f64);
        acc[0] = 1.0;
        for i in 1..dim {
            acc[i] = prod[i] * inv_k;
        }
    }
    check_signature_values(&acc, "tensor exponential")?;
    Ok(acc)
}

/// Exact truncated tensor logarithm $\log_{\otimes}^{\le N}(S) = \sum_{k=1}^N \frac{(-1)^{k-1}}{k}(S - \mathbf{1})^{\otimes k}$
/// for a group-like / unit-scalar tensor $S \in T^{\le N}(\mathbb{R}^c)$ ($S_0 = 1$).
pub fn tensor_log_truncated(
    sig: &[f64],
    channels: usize,
    level: usize,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let (offsets, dim) = level_offsets(channels, level)?;
    if sig.len() != dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: dim,
            actual: sig.len(),
            context: "tensor_log_truncated input",
        });
    }
    if !sig[0].is_finite() || (sig[0] - 1.0).abs() > 1e-7 {
        return Err(SignatureStoppingError::InvalidInput(format!(
            "tensor_log_truncated requires S_0 == 1, got {}",
            sig[0]
        )));
    }
    let mut x = vec![0.0; dim];
    let mut prod = vec![0.0; dim];
    let mut out = vec![0.0; dim];
    tensor_log_into(sig, level, &offsets, &mut x, &mut prod, &mut out);
    check_signature_values(&out, "tensor logarithm")?;
    Ok(out)
}

#[inline]
fn tensor_log_into<T: Real>(
    sig: &[T],
    level: usize,
    offsets: &[usize],
    x_scratch: &mut [T],
    prod_scratch: &mut [T],
    out: &mut [T],
) {
    let dim = offsets[level + 1];
    x_scratch[0] = T::zero();
    x_scratch[1..dim].copy_from_slice(&sig[1..dim]);
    let sign_n = if level % 2 == 1 { 1.0 } else { -1.0 };
    let coeff_n = sign_n / (level as f64);
    out[0] = T::zero();
    for i in 1..dim {
        out[i] = x_scratch[i] * coeff_n;
    }
    for k in (1..level).rev() {
        tensor_product_into(x_scratch, out, level, offsets, prod_scratch);
        let sign_k = if k % 2 == 1 { 1.0 } else { -1.0 };
        let coeff_k = sign_k / (k as f64);
        out[0] = T::zero();
        for i in 1..dim {
            out[i] = x_scratch[i] * coeff_k + prod_scratch[i];
        }
    }
}

/// Compute the sequence of truncated signatures $(S^{\le N}_{0, t_0}, \dots, S^{\le N}_{0, t_L})$
/// along a discrete piecewise-linear path $\widehat{X}_{t_0}, \dots, \widehat{X}_{t_L} \in \mathbb{R}^c$
/// in total $O(L \cdot D)$ time.
pub fn compute_path_signatures(
    augmented_path: &[Vec<f64>],
    level: usize,
) -> Result<Vec<Vec<f64>>, SignatureStoppingError> {
    compute_path_signatures_real(augmented_path, level)
}

fn check_signature_values<T: Real>(
    values: &[T],
    context: &str,
) -> Result<(), SignatureStoppingError> {
    if values.iter().any(|v| !v.all_lanes_finite()) {
        return Err(SignatureStoppingError::InvalidInput(format!(
            "non-finite value in {context}"
        )));
    }
    Ok(())
}

/// Compute every prefix signature of a path with differentiable coordinates.
/// Non-finite increments or signatures roll back any recorded tape operations.
pub fn compute_path_signatures_real<T: Real>(
    augmented_path: &[impl AsRef<[T]>],
    level: usize,
) -> Result<Vec<Vec<T>>, SignatureStoppingError> {
    let Some(initial) = augmented_path.first() else {
        return Err(SignatureStoppingError::InvalidInput(
            "augmented_path must contain at least one point".into(),
        ));
    };
    let channels = initial.as_ref().len();
    let (offsets, dim) = level_offsets(channels, level)?;
    for point in augmented_path {
        let row = point.as_ref();
        if row.len() != channels {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected: channels,
                actual: row.len(),
                context: "augmented_path channel length",
            });
        }
        check_signature_values(row, "augmented_path")?;
    }

    ql_ad::TapeScope::rollback_on_err(|| {
        let mut out = Vec::with_capacity(augmented_path.len());
        let mut sig = vec![T::zero(); dim];
        sig[0] = T::one();
        out.push(sig.clone());
        let mut dx = vec![T::zero(); channels];
        for points in augmented_path.windows(2) {
            let (prev, next) = (points[0].as_ref(), points[1].as_ref());
            for i in 0..channels {
                dx[i] = next[i] - prev[i];
            }
            check_signature_values(&dx, "path increment")?;
            step_signature_unchecked(&mut sig, &dx, channels, level, &offsets);
            check_signature_values(&sig, "path signature")?;
            out.push(sig.clone());
        }
        Ok(out)
    })
}

#[derive(Clone, Debug)]
struct LyndonWordEntry {
    word: Vec<usize>,
    flat_idx: usize,
    diag: f64,
    /// Pairs `(earlier_lyndon_idx_in_same_level, coeff_at_this_word)` for Reutenauer
    /// upper-triangular forward substitution.
    couplings: Vec<(usize, f64)>,
    /// Sparse tensor expansion `(flat_idx_in_full_tensor, coeff)` of the standard bracket $b_w$.
    bracket_terms: Vec<(usize, f64)>,
}

/// Precomputed Lyndon-word Hall/Lie basis for projecting truncated tensor logarithms
/// onto $\text{Lie}^{\le N}(\mathbb{R}^c)$ in $O(D_{\text{log}})$ operations.
#[derive(Clone, Debug)]
pub struct LyndonBasis {
    channels: usize,
    level: usize,
    offsets: Vec<usize>,
    entries_by_level: Vec<Vec<LyndonWordEntry>>,
    total_dim: usize,
}

fn is_lyndon(word: &[usize]) -> bool {
    !word.is_empty() && (1..word.len()).all(|k| word < &word[k..])
}

fn word_rel_index(word: &[usize], channels: usize) -> usize {
    let mut idx = 0usize;
    for &ch in word {
        idx = idx * channels + ch;
    }
    idx
}

fn commutator_sparse(
    u_terms: &[(usize, f64)],
    len_u: usize,
    v_terms: &[(usize, f64)],
    len_v: usize,
    channels: usize,
) -> Vec<(usize, f64)> {
    let pow_v = channels.pow(len_v as u32);
    let pow_u = channels.pow(len_u as u32);
    let mut acc = Vec::with_capacity(2 * u_terms.len() * v_terms.len());
    for &(ru, cu) in u_terms {
        for &(rv, cv) in v_terms {
            let prod = cu * cv;
            acc.push((ru * pow_v + rv, prod));
            acc.push((rv * pow_u + ru, -prod));
        }
    }
    acc.sort_unstable_by_key(|&(idx, _)| idx);
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(acc.len());
    for (idx, val) in acc {
        if let Some(last) = out.last_mut()
            && last.0 == idx
        {
            last.1 += val;
        } else {
            out.push((idx, val));
        }
    }
    out.retain(|&(_, val)| val.abs() > 1e-15);
    out
}

impl LyndonBasis {
    /// Construct the canonical Lyndon Lie basis up to `level` over `channels` ($\ge 2$).
    pub fn new(channels: usize, level: usize) -> Result<Self, SignatureStoppingError> {
        let (offsets, _) = level_offsets(channels, level)?;
        let mut entries_by_level: Vec<Vec<LyndonWordEntry>> = Vec::with_capacity(level);
        // Store relative sparse brackets `(rel_idx_in_level, coeff)` by `(m, lyndon_pos)`.
        let mut rel_brackets: Vec<Vec<Vec<(usize, f64)>>> = Vec::with_capacity(level);
        let mut total_dim = 0usize;

        for m in 1..=level {
            let total_words = channels.pow(m as u32);
            let mut word_buf = vec![0usize; m];
            let mut words_m = Vec::new();
            for rel in 0..total_words {
                let mut tmp = rel;
                for pos in (0..m).rev() {
                    word_buf[pos] = tmp % channels;
                    tmp /= channels;
                }
                if is_lyndon(&word_buf) {
                    words_m.push((rel, word_buf.clone()));
                }
            }
            let n_lyndon = words_m.len();
            let mut level_rel_brackets: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n_lyndon);
            let mut couplings_by_k: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_lyndon];

            for (j, (rel_idx, word)) in words_m.iter().enumerate() {
                let rel_terms = if m == 1 {
                    vec![(*rel_idx, 1.0)]
                } else {
                    // Standard factorization w = u v where v is the longest proper suffix that is Lyndon.
                    let split = (1..m)
                        .find(|&s| is_lyndon(&word[s..]))
                        .expect("every Lyndon word of length >= 2 has a Lyndon proper suffix");
                    let u = &word[..split];
                    let v = &word[split..];
                    let len_u = u.len();
                    let len_v = v.len();
                    let flat_u = offsets[len_u] + word_rel_index(u, channels);
                    let flat_v = offsets[len_v] + word_rel_index(v, channels);
                    let pos_u = entries_by_level[len_u - 1]
                        .binary_search_by_key(&flat_u, |e| e.flat_idx)
                        .expect("standard prefix u of a Lyndon word must be Lyndon");
                    let pos_v = entries_by_level[len_v - 1]
                        .binary_search_by_key(&flat_v, |e| e.flat_idx)
                        .expect("standard suffix v of a Lyndon word must be Lyndon");
                    commutator_sparse(
                        &rel_brackets[len_u - 1][pos_u],
                        len_u,
                        &rel_brackets[len_v - 1][pos_v],
                        len_v,
                        channels,
                    )
                };

                for &(r, c_jk) in &rel_terms {
                    if r > *rel_idx
                        && let Ok(k) = words_m.binary_search_by_key(&r, |&(rel, _)| rel)
                    {
                        couplings_by_k[k].push((j, c_jk));
                    }
                }
                level_rel_brackets.push(rel_terms);
            }

            let base_m = offsets[m];
            let mut level_entries: Vec<LyndonWordEntry> = Vec::with_capacity(n_lyndon);
            for ((rel_idx, word), (rel_terms, couplings)) in words_m
                .into_iter()
                .zip(level_rel_brackets.iter().zip(couplings_by_k))
            {
                let diag = rel_terms
                    .binary_search_by_key(&rel_idx, |&(r, _)| r)
                    .map(|idx| rel_terms[idx].1)
                    .unwrap_or(0.0);
                debug_assert!(diag.abs() > 0.5, "Lyndon bracket diagonal must be nonzero");
                let bracket_terms = rel_terms
                    .iter()
                    .map(|&(r, c)| (base_m + r, c))
                    .collect::<Vec<_>>();
                level_entries.push(LyndonWordEntry {
                    word,
                    flat_idx: base_m + rel_idx,
                    diag,
                    couplings,
                    bracket_terms,
                });
            }

            total_dim += level_entries.len();
            rel_brackets.push(level_rel_brackets);
            entries_by_level.push(level_entries);
        }

        Ok(Self {
            channels,
            level,
            offsets,
            entries_by_level,
            total_dim,
        })
    }

    /// Number of Lyndon basis elements $D_{\text{log}} = \sum_{m=1}^N M(c, m)$.
    pub fn dimension(&self) -> usize {
        self.total_dim
    }

    /// Channel count $c$.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Truncation level $N$.
    pub fn level(&self) -> usize {
        self.level
    }

    /// Canonical Lyndon words ordered by length $1 \dots N$ and lexicographically within each level.
    pub fn words(&self) -> Vec<Vec<usize>> {
        self.entries_by_level
            .iter()
            .flat_map(|lvl| lvl.iter().map(|e| e.word.clone()))
            .collect()
    }

    #[inline]
    fn extract_into<T: Real>(
        &self,
        sig: &[T],
        x_scratch: &mut [T],
        prod_scratch: &mut [T],
        log_scratch: &mut [T],
        out: &mut [T],
    ) {
        tensor_log_into(
            sig,
            self.level,
            &self.offsets,
            x_scratch,
            prod_scratch,
            log_scratch,
        );
        let mut cursor = 0usize;
        for lvl in &self.entries_by_level {
            for (k, entry) in lvl.iter().enumerate() {
                let mut val = log_scratch[entry.flat_idx];
                for &(j, c_jk) in &entry.couplings {
                    val -= out[cursor + j] * c_jk;
                }
                out[cursor + k] = val / entry.diag;
            }
            cursor += lvl.len();
        }
    }

    /// Extract canonical Lyndon Lie-bracket coordinates from a truncated signature $S^{\le N}$.
    pub fn extract(&self, sig: &[f64]) -> Result<Vec<f64>, SignatureStoppingError> {
        self.extract_real(sig)
    }

    /// Project a differentiable signature onto this basis using the sparse triangular solve.
    pub fn extract_real<T: Real>(&self, sig: &[T]) -> Result<Vec<T>, SignatureStoppingError> {
        let full_dim = self.offsets[self.level + 1];
        if sig.len() != full_dim {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected: full_dim,
                actual: sig.len(),
                context: "LyndonBasis::extract signature buffer",
            });
        }
        check_signature_values(sig, "Lyndon input signature")?;
        if (sig[0].val() - 1.0).abs() > 1e-7 {
            return Err(SignatureStoppingError::InvalidInput(format!(
                "LyndonBasis::extract requires S_0 == 1, got {}",
                sig[0].val()
            )));
        }
        ql_ad::TapeScope::rollback_on_err(|| {
            let mut x = vec![T::zero(); full_dim];
            let mut prod = vec![T::zero(); full_dim];
            let mut log_t = vec![T::zero(); full_dim];
            let mut out = vec![T::zero(); self.total_dim];
            self.extract_into(sig, &mut x, &mut prod, &mut log_t, &mut out);
            check_signature_values(&log_t, "tensor logarithm")?;
            check_signature_values(&out, "Lyndon coordinates")?;
            Ok(out)
        })
    }

    /// Reconstruct the full Lie-algebra tensor $\sum_{w \in \mathcal{L}_{\le N}} \lambda_w b_w \in T^{\le N}(\mathbb{R}^c)$
    /// from Lyndon coordinates $\lambda$.
    pub fn reconstruct_lie_tensor(
        &self,
        coords: &[f64],
    ) -> Result<Vec<f64>, SignatureStoppingError> {
        if coords.len() != self.total_dim {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected: self.total_dim,
                actual: coords.len(),
                context: "LyndonBasis::reconstruct_lie_tensor coords",
            });
        }
        let full_dim = self.offsets[self.level + 1];
        let mut tensor = vec![0.0; full_dim];
        let mut idx = 0usize;
        for lvl in &self.entries_by_level {
            for entry in lvl {
                let c = coords[idx];
                if c != 0.0 {
                    for &(flat, w) in &entry.bracket_terms {
                        tensor[flat] += c * w;
                    }
                }
                idx += 1;
            }
        }
        Ok(tensor)
    }
}

/// Compute the exact tensor logarithm $\log_{\otimes}^{\le N}(S^{\le N})$ and project it onto
/// the canonical Lyndon-word Lie commutator basis of dimension $D_{\text{log}}$.
pub fn extract_log_signature_lyndon(
    sig: &[f64],
    channels: usize,
    level: usize,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let basis = LyndonBasis::new(channels, level)?;
    basis.extract(sig)
}

fn time_span(times: &[f64]) -> Result<f64, SignatureStoppingError> {
    if times.len() < 2 || !times.windows(2).all(|t| t[0] < t[1]) {
        return Err(SignatureStoppingError::InvalidInput(
            "expected at least two strictly increasing times".into(),
        ));
    }
    let span = times[times.len() - 1] - times[0];
    if !span.is_finite() {
        return Err(SignatureStoppingError::InvalidInput(
            "non-finite time span".into(),
        ));
    }
    Ok(span)
}

/// Lift a raw state trajectory $X_{t_0}, \dots, X_{t_L} \in \mathbb{R}^d$ and intrinsic payoffs
/// $g_{t_0}, \dots, g_{t_L}$ to an augmented path $\widehat{X}_{t_0}, \dots, \widehat{X}_{t_L} \in \mathbb{R}^c$.
pub fn augment_trajectory(
    times: &[f64],
    path_states: &[Vec<f64>],
    intrinsic_payoffs: &[f64],
    mode: StateAugmentationMode,
) -> Result<Vec<Vec<f64>>, SignatureStoppingError> {
    let span = time_span(times)?;
    if path_states.len() != times.len() {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: times.len(),
            actual: path_states.len(),
            context: "augment_trajectory path_states steps",
        });
    }
    if intrinsic_payoffs.len() != times.len() {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: times.len(),
            actual: intrinsic_payoffs.len(),
            context: "augment_trajectory intrinsic_payoffs steps",
        });
    }
    let state_dim = path_states[0].len();
    if state_dim == 0 {
        return Err(SignatureStoppingError::InvalidInput(
            "state dimension must be >= 1".into(),
        ));
    }
    let t0 = times[0];
    let c = mode.augmented_channels(state_dim);
    let mut out = Vec::with_capacity(times.len());
    for (k, &tk) in times.iter().enumerate() {
        if path_states[k].len() != state_dim {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected: state_dim,
                actual: path_states[k].len(),
                context: "augment_trajectory step state_dim",
            });
        }
        let mut row = Vec::with_capacity(c);
        row.push((tk - t0) / span);
        row.extend_from_slice(&path_states[k]);
        match mode {
            StateAugmentationMode::TimeState => {}
            StateAugmentationMode::PayoffExtended => {
                row.push(intrinsic_payoffs[k]);
            }
            StateAugmentationMode::PayoffAndLaguerre => {
                let z = intrinsic_payoffs[k];
                let u = path_states[k][0];
                row.push(z);
                row.push(1.0 - u);
                row.push(1.0 - 2.0 * u + 0.5 * u * u);
            }
        }
        check_signature_values(&row, "augmented trajectory")?;
        out.push(row);
    }
    Ok(out)
}

/// Batch of discrete trajectories and adapted Brownian increments on a common time grid.
#[derive(Clone, Debug, PartialEq)]
pub struct NonMarkovianPathBatch {
    /// Grid times $t_0 < t_1 < \dots < t_L$ of length `L + 1`.
    pub times: Vec<f64>,
    /// State trajectories indexed as `[path][step][state_dim]` (`n_paths x (L + 1) x d`).
    pub states: Vec<Vec<Vec<f64>>>,
    /// Adapted zero-mean Brownian increments indexed as `[path][step][bm_dim]` (`n_paths x L x m_W`),
    /// where `brownian_increments[p][u]` represents $\Delta W_{t_u} = W_{t_{u+1}} - W_{t_u}$.
    pub brownian_increments: Vec<Vec<Vec<f64>>>,
    /// Whether consecutive path pairs `(2*m, 2*m + 1)` were generated antithetically.
    pub antithetic: bool,
}

impl NonMarkovianPathBatch {
    /// Validate internal dimensions and finiteness of the path batch.
    pub fn validate(&self) -> Result<(usize, usize, usize, usize), SignatureStoppingError> {
        time_span(&self.times)?;
        let n_paths = self.states.len();
        if n_paths == 0 {
            return Err(SignatureStoppingError::InvalidInput(
                "NonMarkovianPathBatch must contain at least 1 path".into(),
            ));
        }
        if self.brownian_increments.len() != n_paths {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected: n_paths,
                actual: self.brownian_increments.len(),
                context: "NonMarkovianPathBatch brownian_increments path count",
            });
        }
        let n_steps = self.times.len() - 1;
        let state_dim = self.states[0].first().map(Vec::len).unwrap_or(0);
        if state_dim == 0 {
            return Err(SignatureStoppingError::InvalidInput(
                "NonMarkovianPathBatch state_dim must be >= 1".into(),
            ));
        }
        let bm_dim = self.brownian_increments[0]
            .first()
            .map(Vec::len)
            .unwrap_or(0);
        if bm_dim == 0 {
            return Err(SignatureStoppingError::InvalidInput(
                "NonMarkovianPathBatch bm_dim must be >= 1".into(),
            ));
        }
        for p in 0..n_paths {
            if self.states[p].len() != n_steps + 1 {
                return Err(SignatureStoppingError::DimensionMismatch {
                    expected: n_steps + 1,
                    actual: self.states[p].len(),
                    context: "NonMarkovianPathBatch state steps",
                });
            }
            if self.brownian_increments[p].len() != n_steps {
                return Err(SignatureStoppingError::DimensionMismatch {
                    expected: n_steps,
                    actual: self.brownian_increments[p].len(),
                    context: "NonMarkovianPathBatch brownian_increments steps",
                });
            }
            for step_state in &self.states[p] {
                if step_state.len() != state_dim {
                    return Err(SignatureStoppingError::DimensionMismatch {
                        expected: state_dim,
                        actual: step_state.len(),
                        context: "NonMarkovianPathBatch state_dim",
                    });
                }
                if step_state.iter().any(|v| !v.is_finite()) {
                    return Err(SignatureStoppingError::InvalidInput(
                        "non-finite state value in NonMarkovianPathBatch".into(),
                    ));
                }
            }
            for inc in &self.brownian_increments[p] {
                if inc.len() != bm_dim {
                    return Err(SignatureStoppingError::DimensionMismatch {
                        expected: bm_dim,
                        actual: inc.len(),
                        context: "NonMarkovianPathBatch bm_dim",
                    });
                }
                if inc.iter().any(|v| !v.is_finite()) {
                    return Err(SignatureStoppingError::InvalidInput(
                        "non-finite Brownian increment in NonMarkovianPathBatch".into(),
                    ));
                }
            }
        }
        Ok((n_paths, n_steps, state_dim, bm_dim))
    }
}

fn lower_cholesky_psd(cov: &DMatrix<f64>) -> Result<DMatrix<f64>, SignatureStoppingError> {
    let n = cov.nrows();
    if cov.ncols() != n {
        return Err(SignatureStoppingError::InvalidInput(
            "covariance matrix must be square".into(),
        ));
    }
    let mut l = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        let mut sum_diag = cov[(i, i)];
        for k in 0..i {
            sum_diag -= l[(i, k)] * l[(i, k)];
        }
        let variance = cov[(i, i)].abs().min(1.0);
        if !sum_diag.is_finite() || sum_diag < -1e-9 * variance {
            return Err(SignatureStoppingError::InvalidInput(format!(
                "covariance matrix not positive semi-definite at row {i}: pivot={sum_diag}"
            )));
        }
        if sum_diag <= 1e-15 * variance {
            continue;
        }
        let diag = sum_diag.sqrt();
        l[(i, i)] = diag;
        let inv_diag = 1.0 / diag;
        for j in (i + 1)..n {
            let mut s = cov[(j, i)];
            for k in 0..i {
                s -= l[(j, k)] * l[(i, k)];
            }
            l[(j, i)] = s * inv_diag;
        }
    }
    Ok(l)
}

fn covariance_dimension(n_steps: usize, factors: usize) -> Result<usize, SignatureStoppingError> {
    n_steps
        .checked_mul(factors)
        .filter(|&n| n <= (isize::MAX as usize / size_of::<f64>()).isqrt())
        .ok_or_else(|| {
            SignatureStoppingError::InvalidInput("covariance matrix size overflow".into())
        })
}

fn uniform_time_grid(
    maturity: f64,
    n_steps: usize,
    n_paths: usize,
) -> Result<(f64, Vec<f64>), SignatureStoppingError> {
    // Philox uses a u32 step counter. Each path holds a vector per observation.
    if n_paths == 0
        || n_steps == 0
        || !maturity.is_finite()
        || maturity <= 0.0
        || u32::try_from(n_steps - 1).is_err()
        || n_steps
            .checked_add(1)
            .and_then(|n| n.checked_mul(n_paths))
            .is_none_or(|n| n > isize::MAX as usize / size_of::<Vec<f64>>())
    {
        return Err(SignatureStoppingError::InvalidInput(
            "invalid path grid dimensions or maturity".into(),
        ));
    }
    let dt = maturity / (n_steps as f64);
    let times: Vec<_> = (0..=n_steps)
        .map(|k| {
            if k == n_steps {
                maturity
            } else {
                (k as f64) * dt
            }
        })
        .collect();
    time_span(&times)?;
    Ok((dt, times))
}

#[inline]
fn antithetic_draw_index(path_idx: usize, antithetic: bool) -> (u64, f64) {
    if antithetic {
        (
            (path_idx / 2) as u64,
            if path_idx.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            },
        )
    } else {
        (path_idx as u64, 1.0)
    }
}

/// Simulate exact fractional Brownian motion $B^H_{t_k}$ via lower-triangular Cholesky
/// factorization of $R_{ij} = \frac{1}{2}(t_i^{2H} + t_j^{2H} - |t_i - t_j|^{2H})$.
///
/// Because $R = C C^\top$ with $C$ lower-triangular, $B^H_{t_n} = \sum_{u=0}^{n-1} C_{n, u+1} Z_u$
/// is strictly $\mathcal{F}_{t_n}^W$-measurable with respect to the underlying Brownian increments
/// $\Delta W_{t_u} = \sqrt{\Delta t} Z_u$, preserving exact discrete martingale orthogonality.
pub fn simulate_fbm_cholesky(
    hurst: f64,
    n_steps: usize,
    maturity: f64,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<NonMarkovianPathBatch, SignatureStoppingError> {
    if !hurst.is_finite() || hurst <= 0.0 || hurst >= 1.0 {
        return Err(SignatureStoppingError::InvalidHurstExponent(hurst));
    }
    let dim = covariance_dimension(n_steps, 1)?;
    let (dt, times) = uniform_time_grid(maturity, n_steps, n_paths)?;
    let mut cov = DMatrix::zeros(dim, dim);
    let sqrt_dt = dt.sqrt();

    let two_h = 2.0 * hurst;
    for i in 0..n_steps {
        let ti = times[i + 1];
        let ti_2h = ti.powf(two_h);
        cov[(i, i)] = ti_2h;
        for j in 0..i {
            let tj = times[j + 1];
            let val = 0.5 * (ti_2h + tj.powf(two_h) - (ti - tj).abs().powf(two_h));
            cov[(i, j)] = val;
            cov[(j, i)] = val;
        }
    }
    let chol = lower_cholesky_psd(&cov)?;
    let rng = PhiloxRng::new(seed);

    let mut states = Vec::with_capacity(n_paths);
    let mut brownian_increments = Vec::with_capacity(n_paths);
    let mut z_vec = vec![0.0; n_steps];

    for p in 0..n_paths {
        let (base_idx, sign) = antithetic_draw_index(p, antithetic);
        let mut p_inc = Vec::with_capacity(n_steps);
        for (u, z_slot) in z_vec.iter_mut().enumerate() {
            let z = rng.normal4(base_idx, u as u32)[0] * sign;
            *z_slot = z;
            p_inc.push(vec![sqrt_dt * z]);
        }
        let mut p_states = Vec::with_capacity(n_steps + 1);
        p_states.push(vec![0.0]);
        for n in 0..n_steps {
            let mut b_val = 0.0;
            for (u, &zu) in z_vec.iter().enumerate().take(n + 1) {
                b_val += chol[(n, u)] * zu;
            }
            check_signature_values(&[b_val], "fractional Brownian path")?;
            p_states.push(vec![b_val]);
        }
        states.push(p_states);
        brownian_increments.push(p_inc);
    }

    Ok(NonMarkovianPathBatch {
        times,
        states,
        brownian_increments,
        antithetic,
    })
}

// Project the unit-cell kernels K_j(x) = sqrt(2H) (j + x)^(H - 1/2)
// onto the independent spot shocks. Factor only the remaining covariance.
// See Bayer et al., https://arxiv.org/pdf/1703.05132#page=11, Lemma 4.1.
fn volterra_factors(
    n: usize,
    hurst: f64,
    rho: f64,
) -> Result<(Vec<f64>, DMatrix<f64>), SignatureStoppingError> {
    let alpha = hurst + 0.5;
    let beta = hurst - 0.5;
    let norm = (2. * hurst).sqrt();
    let mut means = vec![norm / alpha; n];
    let mut first = vec![(beta / alpha).powi(2); n];
    let rule = ql_math::quadrature::gauss_legendre(16);
    let mut centered = vec![[0.; 16]; n];

    for j in 1..n {
        // Expand (1 - (1-x)/(j+1))^beta in powers of (1-x).
        // Integrate K_0 analytically at its singular endpoint. Track
        // d_k = integral (alpha x^beta - 1) (1-x)^k dx by recurrence,
        // avoiding cancellation as H tends to the Brownian value 1/2.
        // The series ratio is at most 1/2 for all j >= 1.
        let end = (j + 1) as f64;
        let scale = norm * end.powf(beta);
        let mut coefficient = 1.;
        let mut d = 0.;
        let mut mean = 0.;
        let mut cross = 0.;
        for k in 1..=64 {
            let k = k as f64;
            coefficient *= (k - 1. - beta) / (k * end);
            d = (k * d - beta / (k + 1.)) / (k + alpha);
            mean += coefficient / (k + 1.);
            cross += coefficient * d;
            if coefficient.abs() <= f64::EPSILON * mean.abs() {
                break;
            }
        }
        means[j] = scale * (1. + mean);
        first[j] = means[0] * scale * cross;
        for (k, val) in centered[j].iter_mut().enumerate() {
            let u = (1. + rule.nodes()[k]) * 0.5;
            let shift = (beta * (-u / end).ln_1p()).exp_m1();
            *val = scale * (shift - mean) * (0.5 * rule.weights()[k]).sqrt();
        }
    }

    // Successive entries on a diagonal add one earlier, independent
    // cell. The centered kernels retain the residual for |rho| = 1.
    let mut cov = DMatrix::zeros(n, n);
    let orthogonal = (1. - rho) * (1. + rho);
    for lag in 0..n {
        let mut total = first[lag] + orthogonal * means[0] * means[lag];
        cov[(lag, 0)] = total;
        for j in 1..n - lag {
            let i = j + lag;
            let centered_cov = centered[i]
                .iter()
                .zip(&centered[j])
                .map(|(x, y)| x * y)
                .sum::<f64>();
            total += centered_cov + orthogonal * means[i] * means[j];
            cov[(i, j)] = total;
        }
    }
    for mean in &mut means {
        *mean *= rho;
    }
    Ok((means, lower_cholesky_psd(&cov)?))
}

/// Simulate the rough Bergomi model via a causal block-Cholesky factorization
/// of the joint Gaussian spot increments and Volterra driver on the grid.
///
/// State vector at each step is `[S_t, v_t]`, and `brownian_increments` has dimension 2
/// containing the orthogonal adapted Brownian increments $(\Delta B^{(1)}_u, \Delta B^{(2)}_u)$
/// used at each step. For $H = 1/2$ and $|\rho| = 1$ only the first shock
/// enters the state, while both increments remain available to the caller.
#[allow(clippy::too_many_arguments)]
pub fn simulate_rough_bergomi(
    s0: f64,
    v0: f64,
    eta: f64,
    rho: f64,
    hurst: f64,
    rate: f64,
    n_steps: usize,
    maturity: f64,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<NonMarkovianPathBatch, SignatureStoppingError> {
    if !hurst.is_finite() || hurst <= 0.0 || hurst >= 1.0 {
        return Err(SignatureStoppingError::InvalidHurstExponent(hurst));
    }
    if !s0.is_finite()
        || s0 <= 0.0
        || !v0.is_finite()
        || v0 <= 0.0
        || !eta.is_finite()
        || eta < 0.0
        || !rho.is_finite()
        || !(-1.0..=1.0).contains(&rho)
        || !rate.is_finite()
    {
        return Err(SignatureStoppingError::InvalidInput(
            "invalid rough Bergomi parameters".into(),
        ));
    }

    covariance_dimension(n_steps, 2)?;
    let (dt, times) = uniform_time_grid(maturity, n_steps, n_paths)?;
    let sqrt_dt = dt.sqrt();
    let dt_h = dt.powf(hurst);
    let (spot_loadings, chol) = volterra_factors(n_steps, hurst, rho)?;
    let rng = PhiloxRng::new(seed);
    let log_s0 = s0.ln();
    let two_h = 2.0 * hurst;

    let mut states = Vec::with_capacity(n_paths);
    let mut brownian_increments = Vec::with_capacity(n_paths);
    let mut drivers = vec![[0.; 2]; n_steps];
    for p in 0..n_paths {
        let (base_idx, sign) = antithetic_draw_index(p, antithetic);
        let mut p_inc = Vec::with_capacity(n_steps);
        let mut p_states = Vec::with_capacity(n_steps + 1);
        p_states.push(vec![s0, v0]);
        let mut log_s = log_s0;
        let mut v_curr = v0;
        for u in 0..n_steps {
            let draws = rng.normal4(base_idx, u as u32);
            drivers[u] = [draws[0] * sign, draws[1] * sign];
            let dw_spot = sqrt_dt * drivers[u][0];
            p_inc.push(vec![dw_spot, sqrt_dt * drivers[u][1]]);
            let mut w_tilde = 0.;
            for (k, &[z0, z1]) in drivers[..=u].iter().enumerate() {
                w_tilde += spot_loadings[u - k] * z0;
                w_tilde += chol[(u, k)] * z1;
            }
            w_tilde *= dt_h;
            log_s += (rate - 0.5 * v_curr) * dt + v_curr.sqrt() * dw_spot;
            let t_next = times[u + 1];
            v_curr = v0 * (eta * w_tilde - 0.5 * eta * eta * t_next.powf(two_h)).exp();
            let state = vec![log_s.exp(), v_curr];
            check_signature_values(&state, "rough Bergomi path")?;
            p_states.push(state);
        }
        states.push(p_states);
        brownian_increments.push(p_inc);
    }

    Ok(NonMarkovianPathBatch {
        times,
        states,
        brownian_increments,
        antithetic,
    })
}

/// Simulate exact geometric Brownian motion paths bundled as a [`NonMarkovianPathBatch`].
#[allow(clippy::too_many_arguments)]
pub fn simulate_gbm_batch(
    s0: f64,
    vol: f64,
    rate: f64,
    div: f64,
    n_steps: usize,
    maturity: f64,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<NonMarkovianPathBatch, SignatureStoppingError> {
    gbm_batch_from_origin(
        s0, vol, rate, div, n_steps, maturity, n_paths, antithetic, seed, 0.,
    )
}

#[allow(clippy::too_many_arguments)]
fn gbm_batch_from_origin(
    s0: f64,
    vol: f64,
    rate: f64,
    div: f64,
    n_steps: usize,
    maturity: f64,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
    origin: f64,
) -> Result<NonMarkovianPathBatch, SignatureStoppingError> {
    if !s0.is_finite()
        || s0 <= 0.0
        || !vol.is_finite()
        || vol < 0.0
        || !rate.is_finite()
        || !div.is_finite()
    {
        return Err(SignatureStoppingError::InvalidInput(
            "invalid geometric Brownian motion parameters".into(),
        ));
    }
    let (dt, times) = uniform_time_grid(maturity, n_steps, n_paths)?;
    let sqrt_dt = dt.sqrt();
    let drift_dt = crate::paths::gbm_drift(rate, div, vol, dt);
    let rng = PhiloxRng::new(seed);
    let mut states = Vec::with_capacity(n_paths);
    let mut brownian_increments = Vec::with_capacity(n_paths);

    for p in 0..n_paths {
        let (base_idx, sign) = antithetic_draw_index(p, antithetic);
        let mut s = s0 - origin;
        let mut log_growth = 0.0;
        let mut p_states = Vec::with_capacity(n_steps + 1);
        let mut p_inc = Vec::with_capacity(n_steps);
        p_states.push(vec![s]);
        for u in 0..n_steps {
            let z = rng.normal4(base_idx, u as u32)[0] * sign;
            let dw = sqrt_dt * z;
            let step = drift_dt + vol * dw;
            log_growth += step;
            s = if origin != 0. || s.is_normal() {
                crate::paths::gbm_step(s, step, origin)
            } else {
                crate::paths::spot_from_log_return(s0, log_growth)
            };
            check_signature_values(&[s + origin], "geometric Brownian path")?;
            p_inc.push(vec![dw]);
            p_states.push(vec![s]);
        }
        states.push(p_states);
        brownian_increments.push(p_inc);
    }

    Ok(NonMarkovianPathBatch {
        times,
        states,
        brownian_increments,
        antithetic,
    })
}

/// Configuration for out-of-sample signature Longstaff--Schwartz primal optimal stopping.
#[derive(Clone, Debug, PartialEq)]
pub struct SignaturePrimalConfig {
    /// Signature vs Lyndon log-signature feature basis.
    pub basis_kind: SignatureBasisKind,
    /// Truncation level $N \in [1, \text{MAX\_SIGNATURE\_LEVEL}]$.
    pub truncation_level: usize,
    /// State-to-path augmentation mode.
    pub augmentation: StateAugmentationMode,
    /// Restrict continuation regressions and early exercise to strictly positive intrinsic payoffs.
    pub itm_only: bool,
    /// Allow stopping at initial grid time $t_0 = 0$.
    pub allow_exercise_at_zero: bool,
    /// Continuous risk-free discount rate $r$ applied as $Z_{t_n} = e^{-r (t_n - t_0)} g(t_n, X_{t_n})$.
    pub discount_rate: f64,
    /// Ridge regularization parameter $\lambda_{\text{ridge}} \ge 10^{-8}$.
    pub ridge_lambda: f64,
}

impl Default for SignaturePrimalConfig {
    fn default() -> Self {
        Self {
            basis_kind: SignatureBasisKind::TruncatedSignature,
            truncation_level: 3,
            augmentation: StateAugmentationMode::PayoffExtended,
            itm_only: true,
            allow_exercise_at_zero: true,
            discount_rate: 0.0,
            ridge_lambda: 1e-4,
        }
    }
}

/// Out-of-sample primal signature stopping report.
#[derive(Clone, Debug, PartialEq)]
pub struct SignaturePrimalReport {
    /// Unbiased out-of-sample primal lower bound $\hat{y}_0^L$.
    pub lower_bound: f64,
    /// Monte Carlo standard error $\text{SE}_L$ (accounting for antithetic pairs when enabled).
    pub lower_se: f64,
    /// Empirical exercise probability at each grid index $n \in \{0, \dots, L\}$ on `eval_paths`.
    pub exercise_probabilities: Vec<f64>,
    /// Mean stopping time $\mathbb{E}[\hat{\tau}]$ on `eval_paths`.
    pub mean_stopping_time: f64,
    /// Dimension of the per-step regression basis (including intercept).
    pub feature_dimension: usize,
    /// Number of channels $c$ in the augmented path $\widehat{X}$.
    pub augmented_channels: usize,
    /// Learned regression weights per step `0..=L`.
    pub step_weights: Vec<Vec<f64>>,
    /// Optimal stopping step index $\hat{\tau}_k \in \{0, \dots, L\}$ on each evaluation path.
    pub eval_stopping_steps: Vec<usize>,
}

/// Training-set channel normalization scales so augmented coordinates remain $O(1)$.
#[derive(Clone, Debug)]
struct AugmentationScaler {
    state_center: Vec<f64>,
    state_scale: Vec<f64>,
    payoff_scale: f64,
}

fn mean(values: impl Iterator<Item = f64>) -> Result<f64, SignatureStoppingError> {
    let mut stats = MonteCarloMoments::in_path_order();
    for v in values {
        stats.push(v).map_err(invalid_sample)?;
    }
    stats.sample_mean().map_err(invalid_sample)
}

fn rms(
    values: impl Iterator<Item = f64> + Clone,
    count: usize,
) -> Result<f64, SignatureStoppingError> {
    let mean_square = values.clone().map(|x| x * x).sum::<f64>() / count as f64;
    let norm = if mean_square.is_normal() {
        mean_square.sqrt()
    } else {
        // The channel may be small enough that every unscaled square underflows.
        let scale = values.clone().map(f64::abs).fold(0.0, f64::max);
        if scale == 0. && mean_square == 0. {
            return Ok(0.);
        }
        let squares = values.map(|x| (x / scale).powi(2)).sum::<f64>();
        scale * (squares / count as f64).sqrt()
    };
    check_signature_values(&[norm], "signature normalization")?;
    Ok(norm)
}

impl AugmentationScaler {
    fn fit(
        states: &[Vec<Vec<f64>>],
        intrinsic_payoffs: &[Vec<f64>],
    ) -> Result<Self, SignatureStoppingError> {
        let count = states.len() * states[0].len();
        let state_dim = states[0][0].len();
        let mut state_center = Vec::with_capacity(state_dim);
        let mut state_scale = Vec::with_capacity(state_dim);
        let scale = |rms: f64| if rms > 0. { rms } else { 1. };
        for d in 0..state_dim {
            let center = mean(states.iter().map(|path| path[0][d]))?;
            let values = states.iter().flatten().map(|x| x[d] - center);
            state_center.push(center);
            state_scale.push(scale(rms(values, count)?));
        }
        let payoff_scale = scale(rms(intrinsic_payoffs.iter().flatten().copied(), count)?);
        Ok(Self {
            state_center,
            state_scale,
            payoff_scale,
        })
    }

    #[inline]
    fn write_augmented_point<T: Real>(
        &self,
        tau: f64,
        state: &[T],
        intrinsic: T,
        mode: StateAugmentationMode,
        out: &mut [T],
    ) {
        out[0] = T::from_f64(tau);
        let d = state.len();
        for i in 0..d {
            out[1 + i] = (state[i] - self.state_center[i]) / self.state_scale[i];
        }
        match mode {
            StateAugmentationMode::TimeState => {}
            StateAugmentationMode::PayoffExtended => {
                out[1 + d] = intrinsic / self.payoff_scale;
            }
            StateAugmentationMode::PayoffAndLaguerre => {
                let zp = intrinsic / self.payoff_scale;
                let u = out[1];
                out[1 + d] = zp;
                out[2 + d] = T::one() - u;
                out[3 + d] = T::one() - u * 2.0 + u * u * 0.5;
            }
        }
    }
}

type BatchFeatureGrid = Vec<Vec<Vec<f64>>>;
type PayoffMatrix = Vec<Vec<f64>>;

/// Precomputed signature/log-signature basis metadata shared across primal, dual, and AD passes.
struct SignatureBasisSetup {
    channels: usize,
    level: usize,
    offsets: Vec<usize>,
    feat_dim: usize,
    augmentation: StateAugmentationMode,
    lyndon: Option<LyndonBasis>,
}

impl SignatureBasisSetup {
    fn new(
        state_dim: usize,
        basis_kind: SignatureBasisKind,
        level: usize,
        augmentation: StateAugmentationMode,
    ) -> Result<Self, SignatureStoppingError> {
        let channels = augmentation.augmented_channels(state_dim);
        let (offsets, sig_dim) = level_offsets(channels, level)?;
        let (lyndon, feat_dim) = match basis_kind {
            SignatureBasisKind::TruncatedSignature => (None, sig_dim),
            SignatureBasisKind::TruncatedLogSignature => {
                let lb = LyndonBasis::new(channels, level)?;
                let dim = 1 + lb.dimension();
                (Some(lb), dim)
            }
        };
        Ok(Self {
            channels,
            level,
            offsets,
            feat_dim,
            augmentation,
            lyndon,
        })
    }

    #[inline]
    fn sig_dim(&self) -> usize {
        self.offsets[self.level + 1]
    }

    fn prepare<F: Fn(usize, f64, &[f64]) -> f64>(
        self,
        train_paths: &NonMarkovianPathBatch,
        eval_paths: &NonMarkovianPathBatch,
        discount_rate: f64,
        intrinsic_payoff: &F,
    ) -> Result<PreparedFeatureData, SignatureStoppingError> {
        let (train_raw, train_disc) =
            evaluate_payoff_tables(train_paths, discount_rate, intrinsic_payoff)?;
        let (eval_raw, eval_disc) =
            evaluate_payoff_tables(eval_paths, discount_rate, intrinsic_payoff)?;
        let scaler = AugmentationScaler::fit(&train_paths.states, &train_raw)?;
        let train_feats = compute_batch_features(train_paths, &train_raw, &scaler, &self)?;
        let eval_feats = compute_batch_features(eval_paths, &eval_raw, &scaler, &self)?;
        Ok(PreparedFeatureData {
            basis: self,
            scaler,
            train_raw,
            train_disc,
            eval_raw,
            eval_disc,
            train_feats,
            eval_feats,
        })
    }
}

/// Reusable pathwise signature/log-signature stepper buffers generic over `<T: Real>`.
struct SignatureFeatureStepper<'a, T: Real> {
    basis: &'a SignatureBasisSetup,
    scaler: &'a AugmentationScaler,
    prev_aug: Vec<T>,
    curr_aug: Vec<T>,
    dx: Vec<T>,
    sig: Vec<T>,
    x_scratch: Vec<T>,
    prod_scratch: Vec<T>,
    log_scratch: Vec<T>,
}

impl<'a, T: Real> SignatureFeatureStepper<'a, T> {
    fn new(basis: &'a SignatureBasisSetup, scaler: &'a AugmentationScaler) -> Self {
        let sig_dim = basis.sig_dim();
        let log_len = if basis.lyndon.is_some() { sig_dim } else { 0 };
        Self {
            basis,
            scaler,
            prev_aug: vec![T::zero(); basis.channels],
            curr_aug: vec![T::zero(); basis.channels],
            dx: vec![T::zero(); basis.channels],
            sig: vec![T::zero(); sig_dim],
            x_scratch: vec![T::zero(); log_len],
            prod_scratch: vec![T::zero(); log_len],
            log_scratch: vec![T::zero(); log_len],
        }
    }

    fn reset(&mut self, tau: f64, state: &[T], intrinsic: T) {
        self.sig.fill(T::zero());
        self.sig[0] = T::one();
        self.scaler.write_augmented_point(
            tau,
            state,
            intrinsic,
            self.basis.augmentation,
            &mut self.prev_aug,
        );
    }

    fn advance(&mut self, tau: f64, state: &[T], intrinsic: T, out_feat: &mut [T]) {
        let b = self.basis;
        self.scaler.write_augmented_point(
            tau,
            state,
            intrinsic,
            b.augmentation,
            &mut self.curr_aug,
        );
        for c in 0..b.channels {
            self.dx[c] = self.curr_aug[c] - self.prev_aug[c];
            self.prev_aug[c] = self.curr_aug[c];
        }
        step_signature_unchecked(&mut self.sig, &self.dx, b.channels, b.level, &b.offsets);
        match &b.lyndon {
            None => out_feat.copy_from_slice(&self.sig),
            Some(lyndon) => {
                out_feat[0] = T::one();
                lyndon.extract_into(
                    &self.sig,
                    &mut self.x_scratch,
                    &mut self.prod_scratch,
                    &mut self.log_scratch,
                    &mut out_feat[1..],
                );
            }
        }
    }
}

/// Shared payoff tables, training scaler, and per-step signature features for train/eval batches.
struct PreparedFeatureData {
    basis: SignatureBasisSetup,
    scaler: AugmentationScaler,
    train_raw: PayoffMatrix,
    train_disc: PayoffMatrix,
    eval_raw: PayoffMatrix,
    eval_disc: PayoffMatrix,
    train_feats: BatchFeatureGrid,
    eval_feats: BatchFeatureGrid,
}

/// Extract per-path, per-step feature vectors `[path][step][feat_dim]` where `feat[0] == 1.0`.
fn compute_batch_features(
    batch: &NonMarkovianPathBatch,
    intrinsic_payoffs: &[Vec<f64>],
    scaler: &AugmentationScaler,
    basis: &SignatureBasisSetup,
) -> Result<BatchFeatureGrid, SignatureStoppingError> {
    // At maturity the payoff is mandatory and the martingale has no next increment.
    let n_steps = batch.times.len() - 1;
    let t0 = batch.times[0];
    let span = time_span(&batch.times)?;
    let taus: Vec<_> = batch.times[..n_steps]
        .iter()
        .map(|t| (t - t0) / span)
        .collect();
    let mut features = Vec::with_capacity(batch.states.len());
    let mut stepper = SignatureFeatureStepper::<f64>::new(basis, scaler);
    for (states, payoffs) in batch.states.iter().zip(intrinsic_payoffs) {
        stepper.reset(0.0, &states[0], payoffs[0]);
        let mut path = vec![vec![0.0; basis.feat_dim]; n_steps];
        path[0][0] = 1.0;
        for k in 1..n_steps {
            stepper.advance(taus[k], &states[k], payoffs[k], &mut path[k]);
            check_signature_values(&path[k], "stopping features")?;
        }
        features.push(path);
    }
    Ok(features)
}

/// Standardized Ridge regression solving $\min_w \frac{1}{M}\sum_{i \in \mathcal{I}} (w^\top \phi_i - y_i)^2 + \lambda_{\text{ridge}} \|\tilde{w}_{1..}\|_2^2$.
fn fit_standardized_ridge(
    features: &[Vec<Vec<f64>>],
    step: usize,
    sample_indices: &[usize],
    targets: &[f64],
    feat_dim: usize,
    ridge_lambda: f64,
) -> Result<Vec<f64>, SignatureStoppingError> {
    let m = sample_indices.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let inv_m = 1.0 / (m as f64);
    let mut values = AntitheticMean::new(false);
    for &p in sample_indices {
        values.push(targets[p]);
    }
    let y_mean = values.finish_with_reciprocal().map_err(invalid_sample)?;
    if m == 1 || feat_dim <= 1 {
        let mut w = vec![0.0; feat_dim.max(1)];
        w[0] = y_mean;
        return Ok(w);
    }

    let mut means = vec![0.0; feat_dim];
    for &p in sample_indices {
        let row = &features[p][step];
        for j in 1..feat_dim {
            means[j] += row[j];
        }
    }
    for mu in means.iter_mut().skip(1) {
        *mu *= inv_m;
    }

    let mut stds = vec![0.0; feat_dim];
    for &p in sample_indices {
        let row = &features[p][step];
        for j in 1..feat_dim {
            let d = row[j] - means[j];
            stds[j] += d * d;
        }
    }
    let mut active_cols = Vec::with_capacity(feat_dim - 1);
    for (j, std_slot) in stds.iter_mut().enumerate().take(feat_dim).skip(1) {
        let s = (*std_slot * inv_m).sqrt();
        if s > 1e-11 && s.is_finite() {
            *std_slot = s;
            active_cols.push(j);
        } else {
            *std_slot = 0.0;
        }
    }

    let p_act = active_cols.len();
    if p_act == 0 {
        let mut w = vec![0.0; feat_dim];
        w[0] = y_mean;
        return Ok(w);
    }

    let lambda = ridge_lambda.max(MIN_RIDGE_LAMBDA);
    let mut gram = vec![0.0; p_act * p_act];
    let mut rhs = vec![0.0; p_act];
    let mut z_row = vec![0.0; p_act];

    for &p in sample_indices {
        let row = &features[p][step];
        let yc = targets[p] - y_mean;
        for (a, &col_a) in active_cols.iter().enumerate() {
            z_row[a] = (row[col_a] - means[col_a]) / stds[col_a];
        }
        for a in 0..p_act {
            let za = z_row[a];
            rhs[a] += za * yc;
            let base = a * p_act;
            for b in a..p_act {
                gram[base + b] += za * z_row[b];
            }
        }
    }

    let mut g_mat = DMatrix::<f64>::zeros(p_act, p_act);
    let mut b_vec = DVector::<f64>::zeros(p_act);
    for a in 0..p_act {
        b_vec[a] = rhs[a] * inv_m;
        g_mat[(a, a)] = gram[a * p_act + a] * inv_m + lambda;
        for b in (a + 1)..p_act {
            let v = gram[a * p_act + b] * inv_m;
            g_mat[(a, b)] = v;
            g_mat[(b, a)] = v;
        }
    }

    let beta_std = if let Some(chol) = g_mat.clone().cholesky() {
        chol.solve(&b_vec)
    } else {
        g_mat
            .svd(true, true)
            .solve(&b_vec, 1e-12)
            .map_err(|e| SignatureStoppingError::RegressionFailed(e.to_string()))?
    };

    if beta_std.iter().any(|v| !v.is_finite()) {
        return Err(SignatureStoppingError::RegressionFailed(
            "non-finite regression coefficients".into(),
        ));
    }

    let mut weights = vec![0.0; feat_dim];
    let mut intercept = y_mean;
    for (a, &col_j) in active_cols.iter().enumerate() {
        let wj = beta_std[a] / stds[col_j];
        weights[col_j] = wj;
        intercept -= wj * means[col_j];
    }
    weights[0] = intercept;
    check_signature_values(&weights, "stopping policy")?;
    Ok(weights)
}

fn invalid_sample(error: SampleError) -> SignatureStoppingError {
    SignatureStoppingError::InvalidInput(error.to_string())
}

fn mean_and_stderr(values: &[f64], antithetic: bool) -> Result<(f64, f64), SignatureStoppingError> {
    // Preserve pair-order summation for complete runs. An odd run needs the
    // individual draws to estimate the singleton contribution to variance.
    if antithetic && values.len().is_multiple_of(2) && values.len() >= 4 {
        let mut pairs = MonteCarloMoments::in_path_order();
        for &[a, b] in values.as_chunks::<2>().0 {
            pairs.push_pair(a, b).map_err(invalid_sample)?;
        }
        return pairs.estimate().map_err(invalid_sample);
    }
    let mut stats = AntitheticStats::new(antithetic);
    for &value in values {
        stats.push(value).map_err(invalid_sample)?;
    }
    stats.finish().map_err(invalid_sample)
}

fn evaluate_payoff_tables<F>(
    batch: &NonMarkovianPathBatch,
    discount_rate: f64,
    intrinsic_payoff: &F,
) -> Result<(PayoffMatrix, PayoffMatrix), SignatureStoppingError>
where
    F: Fn(usize, f64, &[f64]) -> f64,
{
    let n_paths = batch.states.len();
    let n_points = batch.times.len();
    let t0 = batch.times[0];
    let disc = batch
        .times
        .iter()
        .map(|&t| (-discount_rate * (t - t0)).exp())
        .collect::<Vec<_>>();
    let mut raw = Vec::with_capacity(n_paths);
    let mut discounted = Vec::with_capacity(n_paths);
    for p in 0..n_paths {
        let mut r_row = Vec::with_capacity(n_points);
        let mut d_row = Vec::with_capacity(n_points);
        for (k, &tk) in batch.times.iter().enumerate() {
            let g = intrinsic_payoff(k, tk, &batch.states[p][k]);
            if !g.is_finite() {
                return Err(SignatureStoppingError::InvalidInput(
                    "intrinsic_payoff returned a non-finite value".into(),
                ));
            }
            let value = g * disc[k];
            check_signature_values(&[value], "discounted stopping payoff")?;
            r_row.push(g);
            d_row.push(value);
        }
        raw.push(r_row);
        discounted.push(d_row);
    }
    Ok((raw, discounted))
}

fn validate_train_eval_batches(
    train_paths: &NonMarkovianPathBatch,
    eval_paths: &NonMarkovianPathBatch,
    check_bm_dim: bool,
) -> Result<(usize, usize), SignatureStoppingError> {
    let (_, n_steps, state_dim, bm_dim) = train_paths.validate()?;
    let (_, eval_steps, eval_state_dim, eval_bm_dim) = eval_paths.validate()?;
    for (expected, actual, context) in [
        (n_steps, eval_steps, "eval_paths n_steps"),
        (state_dim, eval_state_dim, "eval_paths state_dim"),
    ] {
        if actual != expected {
            return Err(SignatureStoppingError::DimensionMismatch {
                expected,
                actual,
                context,
            });
        }
    }
    if check_bm_dim && eval_bm_dim != bm_dim {
        return Err(SignatureStoppingError::DimensionMismatch {
            expected: bm_dim,
            actual: eval_bm_dim,
            context: "dual_eval_paths bm_dim",
        });
    }
    Ok((state_dim, bm_dim))
}

/// Solve optimal stopping on `train_paths` by backward signature Ridge regression and
/// evaluate the frozen policy on `eval_paths`. Supply independent evaluation
/// paths for an out-of-sample estimate.
pub fn solve_signature_primal_stopping<F>(
    train_paths: &NonMarkovianPathBatch,
    eval_paths: &NonMarkovianPathBatch,
    config: &SignaturePrimalConfig,
    intrinsic_payoff: F,
) -> Result<SignaturePrimalReport, SignatureStoppingError>
where
    F: Fn(usize, f64, &[f64]) -> f64,
{
    let (state_dim, _) = validate_train_eval_batches(train_paths, eval_paths, false)?;
    Ok(solve_primal_and_data(train_paths, eval_paths, state_dim, config, intrinsic_payoff)?.0)
}

fn solve_primal_and_data<F>(
    train_paths: &NonMarkovianPathBatch,
    eval_paths: &NonMarkovianPathBatch,
    state_dim: usize,
    config: &SignaturePrimalConfig,
    intrinsic_payoff: F,
) -> Result<(SignaturePrimalReport, PreparedFeatureData), SignatureStoppingError>
where
    F: Fn(usize, f64, &[f64]) -> f64,
{
    if !config.discount_rate.is_finite()
        || !config.ridge_lambda.is_finite()
        || config.ridge_lambda < MIN_RIDGE_LAMBDA
    {
        return Err(SignatureStoppingError::InvalidInput(format!(
            "ridge_lambda must be finite and >= {MIN_RIDGE_LAMBDA}, got {}",
            config.ridge_lambda
        )));
    }

    let prepared = SignatureBasisSetup::new(
        state_dim,
        config.basis_kind,
        config.truncation_level,
        config.augmentation,
    )?
    .prepare(
        train_paths,
        eval_paths,
        config.discount_rate,
        &intrinsic_payoff,
    )?;
    let report = solve_primal_from_prepared(
        train_paths,
        eval_paths,
        config,
        &prepared,
        |_step, _t, _st, raw_payoff| raw_payoff > 0.0,
    )?;
    Ok((report, prepared))
}

fn solve_primal_from_prepared<G>(
    train_paths: &NonMarkovianPathBatch,
    eval_paths: &NonMarkovianPathBatch,
    config: &SignaturePrimalConfig,
    prepared: &PreparedFeatureData,
    is_itm: G,
) -> Result<SignaturePrimalReport, SignatureStoppingError>
where
    G: Fn(usize, f64, &[f64], f64) -> bool,
{
    let n_train = train_paths.states.len();
    let n_eval = eval_paths.states.len();
    let n_steps = train_paths.times.len() - 1;
    let PreparedFeatureData {
        basis,
        train_raw,
        train_disc,
        eval_raw,
        eval_disc,
        train_feats,
        eval_feats,
        ..
    } = prepared;
    let (feat_dim, aug_channels) = (basis.feat_dim, basis.channels);

    // Backward dynamic programming on discounted cashflows cf[p] (in t_0 numeraire).
    let mut cf = (0..n_train)
        .map(|p| train_disc[p][n_steps])
        .collect::<Vec<_>>();
    let mut step_weights = vec![Vec::new(); n_steps + 1];
    let mut sample_idx = Vec::with_capacity(n_train);
    let continuation = |w: &[f64], features: &[f64]| {
        let value = w.iter().zip(features).map(|(a, b)| a * b).sum::<f64>();
        check_signature_values(&[value], "stopping continuation")?;
        Ok::<_, SignatureStoppingError>(value)
    };

    for step in (1..n_steps).rev() {
        sample_idx.clear();
        if config.itm_only {
            let tk = train_paths.times[step];
            for (p, r_row) in train_raw.iter().enumerate() {
                if is_itm(step, tk, &train_paths.states[p][step], r_row[step]) {
                    sample_idx.push(p);
                }
            }
        } else {
            sample_idx.extend(0..n_train);
        }

        let w = fit_standardized_ridge(
            train_feats,
            step,
            &sample_idx,
            &cf,
            feat_dim,
            config.ridge_lambda,
        )?;
        for &p in &sample_idx {
            let cont = continuation(&w, &train_feats[p][step])?;
            let exercise_val = train_disc[p][step];
            if exercise_val >= cont {
                cf[p] = exercise_val;
            }
        }
        step_weights[step] = w;
    }

    if config.allow_exercise_at_zero {
        let cont_zero = mean(cf.iter().copied())?;
        let mut w0 = vec![0.0; feat_dim];
        w0[0] = cont_zero;
        step_weights[0] = w0;
    }

    // Strictly out-of-sample forward stopping evaluation on eval_paths.
    let mut eval_payoffs = Vec::with_capacity(n_eval);
    let mut eval_stopping_steps = Vec::with_capacity(n_eval);
    let mut counts = vec![0usize; n_steps + 1];

    for p in 0..n_eval {
        let mut chosen_step = n_steps;
        let start_step = if config.allow_exercise_at_zero { 0 } else { 1 };
        for step in start_step..n_steps {
            let w = &step_weights[step];
            if w.is_empty() {
                continue;
            }
            if config.itm_only
                && !is_itm(
                    step,
                    eval_paths.times[step],
                    &eval_paths.states[p][step],
                    eval_raw[p][step],
                )
            {
                continue;
            }
            let cont = continuation(w, &eval_feats[p][step])?;
            if eval_disc[p][step] >= cont {
                chosen_step = step;
                break;
            }
        }
        counts[chosen_step] += 1;
        eval_stopping_steps.push(chosen_step);
        eval_payoffs.push(eval_disc[p][chosen_step]);
    }

    let (lower_bound, lower_se) = mean_and_stderr(&eval_payoffs, eval_paths.antithetic)?;
    let exercise_probabilities = counts
        .iter()
        .map(|&c| (c as f64) / (n_eval as f64))
        .collect::<Vec<_>>();
    let mean_stopping_time = mean(eval_stopping_steps.iter().map(|&s| eval_paths.times[s]))?;

    Ok(SignaturePrimalReport {
        lower_bound,
        lower_se,
        exercise_probabilities,
        mean_stopping_time,
        feature_dimension: feat_dim,
        augmented_channels: aug_channels,
        step_weights,
        eval_stopping_steps,
    })
}

/// Configuration for the non-nested discrete Itô signature martingale dual solver.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureDualConfig {
    /// Signature vs Lyndon log-signature basis for martingale integrands $\Phi_{t_u}$.
    pub basis_kind: SignatureBasisKind,
    /// Truncation level $N \in [1, \text{MAX\_SIGNATURE\_LEVEL}]$.
    pub truncation_level: usize,
    /// State-to-path augmentation mode.
    pub augmentation: StateAugmentationMode,
    /// Continuous risk-free discount rate $r$ applied as $Z_{t_n} = e^{-r (t_n - t_0)} g(t_n, X_{t_n})$.
    pub discount_rate: f64,
    /// Allow Rogers' pathwise maximum to include $t_0 = 0$.
    pub allow_exercise_at_zero: bool,
    /// $\ell_2$ penalty $\lambda_{\text{dual}} \ge 0$ on normalized martingale weights.
    pub dual_lambda: f64,
    /// Homotopy schedule of dimensionless log-sum-exp smoothing temperatures.
    pub lse_temperatures: Vec<f64>,
    /// Maximum L-BFGS iterations per homotopy temperature stage.
    pub max_iters_per_stage: usize,
}

impl Default for SignatureDualConfig {
    fn default() -> Self {
        Self {
            basis_kind: SignatureBasisKind::TruncatedSignature,
            truncation_level: 3,
            augmentation: StateAugmentationMode::PayoffExtended,
            discount_rate: 0.0,
            allow_exercise_at_zero: true,
            dual_lambda: 1e-5,
            lse_temperatures: vec![0.1, 0.02, 0.004],
            max_iters_per_stage: 60,
        }
    }
}

/// Out-of-sample non-nested signature martingale dual report.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureDualReport {
    /// Unbiased out-of-sample Rogers martingale upper bound $\hat{y}_0^U$ evaluated with the exact discrete `max`.
    pub upper_bound: f64,
    /// Monte Carlo standard error $\text{SE}_U$ (accounting for antithetic pairs when enabled).
    pub upper_se: f64,
    /// Maximum absolute empirical step drift $\max_{0 \le n < L} |\hat{\mathbb{E}}[M^*_{t_{n+1}} - M^*_{t_n}]|$ on `dual_eval_paths`.
    pub max_martingale_drift_abs: f64,
    /// Maximum absolute empirical cumulative mean $\max_{1 \le n \le L} |\hat{\mathbb{E}}[M^*_{t_n}]|$ on `dual_eval_paths`.
    pub max_martingale_mean_abs: f64,
    /// Total martingale parameter count $D_{\text{dual}} \cdot m_W$.
    pub dual_parameter_dimension: usize,
    /// Learned martingale weight vector $\hat{\alpha}^\star \in \mathbb{R}^{D_{\text{dual}} \cdot m_W}$.
    pub weights: Vec<f64>,
    /// Final smoothed log-sum-exp objective value on `dual_train_paths`.
    pub train_smooth_objective: f64,
}

/// Combined primal-dual signature optimal stopping report.
#[derive(Clone, Debug, PartialEq)]
pub struct SignaturePrimalDualReport {
    /// Out-of-sample primal lower bound $\hat{y}_0^L$.
    pub lower_bound: f64,
    /// Standard error of $\hat{y}_0^L$.
    pub lower_se: f64,
    /// Out-of-sample martingale dual upper bound $\hat{y}_0^U$.
    pub upper_bound: f64,
    /// Standard error of $\hat{y}_0^U$.
    pub upper_se: f64,
    /// Duality gap $\hat{y}_0^U - \hat{y}_0^L$.
    pub duality_gap: f64,
    /// Midpoint estimate $\frac{1}{2}(\hat{y}_0^L + \hat{y}_0^U)$.
    pub point_estimate: f64,
    /// Conservative 95% confidence interval lower endpoint $\hat{y}_0^L - 1.96\,\text{SE}_L$.
    pub ci_95_low: f64,
    /// Conservative 95% confidence interval upper endpoint $\hat{y}_0^U + 1.96\,\text{SE}_U$.
    pub ci_95_high: f64,
    /// Maximum absolute empirical step drift of the dual martingale on `eval_paths`.
    pub max_martingale_drift_abs: f64,
    /// Detailed primal stopping report.
    pub primal: SignaturePrimalReport,
    /// Detailed martingale dual report.
    pub dual: SignatureDualReport,
}

/// Build flat martingale tensor `[n_paths * (n_steps + 1) * n_params]` where
/// $M_{t_0, (d, q)} = 0$ and $M_{t_{n+1}, (d, q)} = \sum_{u=0}^n \Phi_{t_u, d}(\widehat{X}_{[0, t_u]}) \Delta W_{t_u, q}$.
fn build_martingale_basis_tensor(
    batch: &NonMarkovianPathBatch,
    features: &[Vec<Vec<f64>>],
    feat_dim: usize,
    bm_dim: usize,
) -> Vec<f64> {
    let n_paths = batch.states.len();
    let n_steps = batch.times.len() - 1;
    let n_params = feat_dim * bm_dim;
    let stride_path = (n_steps + 1) * n_params;
    let mut m_tensor = vec![0.0; n_paths * stride_path];

    for p in 0..n_paths {
        let p_base = p * stride_path;
        for u in 0..n_steps {
            let prev_base = p_base + u * n_params;
            let next_base = p_base + (u + 1) * n_params;
            m_tensor.copy_within(prev_base..(prev_base + n_params), next_base);
            let phi_u = &features[p][u];
            let dw_u = &batch.brownian_increments[p][u];
            for (d, &pd) in phi_u.iter().enumerate().take(feat_dim) {
                if pd == 0.0 {
                    continue;
                }
                let idx_base = next_base + d * bm_dim;
                for q in 0..bm_dim {
                    m_tensor[idx_base + q] += pd * dw_u[q];
                }
            }
        }
    }
    m_tensor
}

/// Evaluate smooth LSE dual objective and analytical softmax gradient with respect to scaled weights `w_scaled`.
#[allow(clippy::too_many_arguments)]
fn eval_lse_objective_and_grad(
    m_scaled: &[f64],
    payoffs_disc: &[Vec<f64>],
    n_paths: usize,
    n_steps: usize,
    start_step: usize,
    active_indices: &[usize],
    w_scaled: &[f64],
    tau: f64,
    lambda_dual: f64,
    grad_out: &mut [f64],
    a_buf: &mut [f64],
    weights_buf: &mut [f64],
) -> f64 {
    let p_act = w_scaled.len();
    let n_total_params = active_indices.len();
    debug_assert_eq!(p_act, n_total_params);
    grad_out.fill(0.0);

    let inv_paths = 1.0 / (n_paths as f64);
    let inv_tau = 1.0 / tau;
    let stride_path = (n_steps + 1) * p_act;
    let mut lse = AntitheticMean::new(false);

    for (p, z_row) in payoffs_disc.iter().enumerate().take(n_paths) {
        let p_base = p * stride_path;
        let mut a_max = f64::NEG_INFINITY;
        for n in start_step..=n_steps {
            let m_row = &m_scaled[(p_base + n * p_act)..(p_base + (n + 1) * p_act)];
            let mut dot = 0.0;
            for j in 0..p_act {
                dot += w_scaled[j] * m_row[j];
            }
            let val = z_row[n] - dot;
            a_buf[n] = val;
            if val > a_max {
                a_max = val;
            }
        }
        let mut sum_exp = 0.0;
        for n in start_step..=n_steps {
            let gap = a_buf[n] - a_max;
            let e = if inv_tau.is_finite() {
                (gap * inv_tau).exp()
            } else {
                (gap / tau).exp()
            };
            weights_buf[n] = e;
            sum_exp += e;
        }
        lse.push(a_max + tau * sum_exp.ln());
        let inv_sum = inv_paths / sum_exp;
        for n in start_step..=n_steps {
            let coeff = weights_buf[n] * inv_sum;
            let m_row = &m_scaled[(p_base + n * p_act)..(p_base + (n + 1) * p_act)];
            for j in 0..p_act {
                grad_out[j] -= coeff * m_row[j];
            }
        }
    }

    let mut reg = 0.0;
    for j in 0..p_act {
        reg += w_scaled[j] * w_scaled[j];
        grad_out[j] += lambda_dual * w_scaled[j];
    }
    lse.finish_with_reciprocal().expect("nonempty training set") + 0.5 * lambda_dual * reg
}

/// Optimize the strictly convex smooth LSE dual objective across the homotopy temperature schedule
/// using L-BFGS (`m = 12`) with Armijo backtracking line search.
#[allow(clippy::too_many_arguments)]
fn optimize_dual_lse_homotopy(
    m_scaled: &[f64],
    payoffs_disc: &[Vec<f64>],
    n_paths: usize,
    n_steps: usize,
    start_step: usize,
    active_indices: &[usize],
    temperatures: &[f64],
    lambda_dual: f64,
    max_iters_per_stage: usize,
) -> Result<(Vec<f64>, f64), SignatureStoppingError> {
    let p_act = active_indices.len();
    let m_hist = 12usize;
    let mut w = vec![0.0; p_act];
    let mut grad = vec![0.0; p_act];
    let mut next_w = vec![0.0; p_act];
    let mut next_grad = vec![0.0; p_act];
    let mut a_buf = vec![0.0; n_steps + 1];
    let mut weights_buf = vec![0.0; n_steps + 1];
    let mut final_obj = 0.0;

    for &tau in temperatures {
        let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
        let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
        let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);

        let mut obj = eval_lse_objective_and_grad(
            m_scaled,
            payoffs_disc,
            n_paths,
            n_steps,
            start_step,
            active_indices,
            &w,
            tau,
            lambda_dual,
            &mut grad,
            &mut a_buf,
            &mut weights_buf,
        );
        if !obj.is_finite() {
            return Err(SignatureStoppingError::DualOptimizationFailed(
                "non-finite initial smooth dual objective".into(),
            ));
        }

        for _iter in 0..max_iters_per_stage {
            let grad_norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if grad_norm < 1e-7 {
                break;
            }

            // Two-loop L-BFGS search direction d = -H_k grad
            let mut q = grad.clone();
            let k_len = s_hist.len();
            let mut alphas = vec![0.0; k_len];
            for i in (0..k_len).rev() {
                let dot_sq: f64 = s_hist[i].iter().zip(q.iter()).map(|(s, qi)| s * qi).sum();
                let a = rho_hist[i] * dot_sq;
                alphas[i] = a;
                for j in 0..p_act {
                    q[j] -= a * y_hist[i][j];
                }
            }
            if k_len > 0 {
                let s_last = &s_hist[k_len - 1];
                let y_last = &y_hist[k_len - 1];
                let sy: f64 = s_last.iter().zip(y_last.iter()).map(|(s, y)| s * y).sum();
                let yy: f64 = y_last.iter().map(|y| y * y).sum();
                if yy > 1e-20 && sy > 1e-20 {
                    let gamma = sy / yy;
                    for qj in &mut q {
                        *qj *= gamma;
                    }
                }
            } else {
                let scale0 = (1.0 / grad_norm.max(1.0)).min(1.0);
                for qj in &mut q {
                    *qj *= scale0;
                }
            }
            for i in 0..k_len {
                let dot_yq: f64 = y_hist[i].iter().zip(q.iter()).map(|(y, qi)| y * qi).sum();
                let beta = rho_hist[i] * dot_yq;
                let diff = alphas[i] - beta;
                for j in 0..p_act {
                    q[j] += diff * s_hist[i][j];
                }
            }

            let mut dir = q.into_iter().map(|v| -v).collect::<Vec<_>>();
            let mut dir_deriv: f64 = grad.iter().zip(dir.iter()).map(|(g, d)| g * d).sum();
            if dir_deriv >= -1e-16 {
                dir = grad.iter().map(|&g| -g).collect();
                dir_deriv = -grad.iter().map(|g| g * g).sum::<f64>();
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
            }

            let mut step_size = 1.0;
            let mut accepted = false;
            let mut cand_obj = obj;
            for _ls in 0..24 {
                for j in 0..p_act {
                    next_w[j] = w[j] + step_size * dir[j];
                }
                cand_obj = eval_lse_objective_and_grad(
                    m_scaled,
                    payoffs_disc,
                    n_paths,
                    n_steps,
                    start_step,
                    active_indices,
                    &next_w,
                    tau,
                    lambda_dual,
                    &mut next_grad,
                    &mut a_buf,
                    &mut weights_buf,
                );
                if cand_obj.is_finite() && cand_obj <= obj + 1e-4 * step_size * dir_deriv {
                    accepted = true;
                    break;
                }
                step_size *= 0.5;
            }

            if !accepted {
                break;
            }

            let s_vec = (0..p_act).map(|j| next_w[j] - w[j]).collect::<Vec<_>>();
            let y_vec = (0..p_act)
                .map(|j| next_grad[j] - grad[j])
                .collect::<Vec<_>>();
            let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(s, y)| s * y).sum();
            if sy > 1e-16 {
                if s_hist.len() == m_hist {
                    s_hist.remove(0);
                    y_hist.remove(0);
                    rho_hist.remove(0);
                }
                s_hist.push(s_vec);
                y_hist.push(y_vec);
                rho_hist.push(1.0 / sy);
            }

            let rel_improv = (obj - cand_obj).abs() / (1.0 + obj.abs());
            w.copy_from_slice(&next_w);
            grad.copy_from_slice(&next_grad);
            obj = cand_obj;
            if rel_improv < 1e-9 {
                break;
            }
        }
        final_obj = obj;
    }

    Ok((w, final_obj))
}

/// Solve Rogers' non-nested discrete Itô signature martingale dual problem via smooth LSE homotopy
/// on `dual_train_paths` and evaluate the exact discrete pathwise maximum
/// on `dual_eval_paths`. An out-of-sample bound requires independent evaluation paths
/// and martingale increments relative to the simulated path history.
pub fn solve_signature_dual_stopping<F>(
    dual_train_paths: &NonMarkovianPathBatch,
    dual_eval_paths: &NonMarkovianPathBatch,
    config: &SignatureDualConfig,
    intrinsic_payoff: F,
) -> Result<SignatureDualReport, SignatureStoppingError>
where
    F: Fn(usize, f64, &[f64]) -> f64,
{
    let (state_dim, bm_dim) = validate_train_eval_batches(dual_train_paths, dual_eval_paths, true)?;
    validate_dual_config(config)?;
    let prepared = SignatureBasisSetup::new(
        state_dim,
        config.basis_kind,
        config.truncation_level,
        config.augmentation,
    )?
    .prepare(
        dual_train_paths,
        dual_eval_paths,
        config.discount_rate,
        &intrinsic_payoff,
    )?;
    solve_dual_from_prepared(dual_train_paths, dual_eval_paths, config, bm_dim, &prepared)
}

fn validate_dual_config(config: &SignatureDualConfig) -> Result<(), SignatureStoppingError> {
    if !config.discount_rate.is_finite()
        || !config.dual_lambda.is_finite()
        || config.dual_lambda < 0.0
    {
        return Err(SignatureStoppingError::InvalidInput(
            "dual_lambda and discount_rate must be finite with dual_lambda >= 0".into(),
        ));
    }
    if config.lse_temperatures.is_empty()
        || config
            .lse_temperatures
            .iter()
            .any(|&t| !t.is_finite() || t <= 0.0)
    {
        return Err(SignatureStoppingError::InvalidInput(
            "lse_temperatures must be non-empty with positive finite temperatures".into(),
        ));
    }

    Ok(())
}

fn solve_dual_from_prepared(
    dual_train_paths: &NonMarkovianPathBatch,
    dual_eval_paths: &NonMarkovianPathBatch,
    config: &SignatureDualConfig,
    bm_dim: usize,
    prepared: &PreparedFeatureData,
) -> Result<SignatureDualReport, SignatureStoppingError> {
    let n_train = dual_train_paths.states.len();
    let n_eval = dual_eval_paths.states.len();
    let n_steps = dual_train_paths.times.len() - 1;
    let PreparedFeatureData {
        basis,
        scaler,
        train_disc,
        eval_disc,
        train_feats,
        eval_feats,
        ..
    } = prepared;
    let feat_dim = basis.feat_dim;

    let n_params = feat_dim * bm_dim;
    let train_m_raw =
        build_martingale_basis_tensor(dual_train_paths, train_feats, feat_dim, bm_dim);

    // Deterministic column RMS scaling fitted ONLY on dual_train_paths terminal martingales.
    let stride_raw = (n_steps + 1) * n_params;
    let mut col_scales = vec![0.0; n_params];
    let mut active_indices = Vec::with_capacity(n_params);
    for j in 0..n_params {
        let terminal = (0..n_train).map(|p| train_m_raw[p * stride_raw + n_steps * n_params + j]);
        let rms = rms(terminal, n_train)?;
        // The intercept integrand tracks the scale of its Brownian driver.
        if rms > 1e-12 * col_scales[j % bm_dim] {
            col_scales[j] = rms;
            active_indices.push(j);
        }
    }

    let p_act = active_indices.len();
    let stride_act = (n_steps + 1) * p_act;
    let mut train_m_scaled = vec![0.0; n_train * stride_act];
    for p in 0..n_train {
        for n in 0..=n_steps {
            let src = p * stride_raw + n * n_params;
            let dst = p * stride_act + n * p_act;
            for (a, &col_j) in active_indices.iter().enumerate() {
                train_m_scaled[dst + a] = train_m_raw[src + col_j] / col_scales[col_j];
            }
        }
    }

    let start_step = if config.allow_exercise_at_zero { 0 } else { 1 };
    let inv_payoff_scale = 1.0 / scaler.payoff_scale;
    let train_disc_norm = train_disc
        .iter()
        .map(|row| {
            row.iter()
                .map(|&v| {
                    if inv_payoff_scale.is_finite() {
                        v * inv_payoff_scale
                    } else {
                        v / scaler.payoff_scale
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let (w_unit, train_smooth_obj_norm) = optimize_dual_lse_homotopy(
        &train_m_scaled,
        &train_disc_norm,
        n_train,
        n_steps,
        start_step,
        &active_indices,
        &config.lse_temperatures,
        config.dual_lambda,
        config.max_iters_per_stage,
    )?;
    let train_smooth_objective = train_smooth_obj_norm * scaler.payoff_scale;

    // Fold deterministic training scales into raw weights \hat{\alpha}^\star.
    let mut weights = vec![0.0; n_params];
    for (a, &col_j) in active_indices.iter().enumerate() {
        weights[col_j] =
            ql_math::scaled_math::mul_ratio(w_unit[a], scaler.payoff_scale, col_scales[col_j]);
    }

    if !train_smooth_objective.is_finite() || weights.iter().any(|w| !w.is_finite()) {
        return Err(SignatureStoppingError::DualOptimizationFailed(
            "non-finite trained dual report".into(),
        ));
    }

    // Strictly out-of-sample evaluation using EXACT discrete pathwise max on dual_eval_paths.
    let mut eval_suprema = Vec::with_capacity(n_eval);
    let mut diagnostics = vec![[MonteCarloMoments::default(); 2]; n_steps];

    for p in 0..n_eval {
        let mut m_val = 0.0;
        let mut best = if start_step == 0 {
            eval_disc[p][0]
        } else {
            f64::NEG_INFINITY
        };
        for u in 0..n_steps {
            let phi_u = &eval_feats[p][u];
            let dw_u = &dual_eval_paths.brownian_increments[p][u];
            let mut dm = 0.0;
            for (d, &pd) in phi_u.iter().enumerate().take(feat_dim) {
                if pd == 0.0 {
                    continue;
                }
                let base = d * bm_dim;
                for q in 0..bm_dim {
                    dm += weights[base + q] * pd * dw_u[q];
                }
            }
            m_val += dm;
            diagnostics[u][0].push(dm).map_err(invalid_sample)?;
            diagnostics[u][1].push(m_val).map_err(invalid_sample)?;
            let cand = eval_disc[p][u + 1] - m_val;
            check_signature_values(&[cand], "discounted payoff minus martingale")?;
            if cand > best {
                best = cand;
            }
        }
        eval_suprema.push(best);
    }

    let (upper_bound, upper_se) = mean_and_stderr(&eval_suprema, dual_eval_paths.antithetic)?;
    let mut maxima = [0.0_f64; 2];
    for step in diagnostics {
        for (maximum, moments) in maxima.iter_mut().zip(step) {
            *maximum = maximum.max(moments.sample_mean().map_err(invalid_sample)?.abs());
        }
    }
    let [max_martingale_drift_abs, max_martingale_mean_abs] = maxima;

    Ok(SignatureDualReport {
        upper_bound,
        upper_se,
        max_martingale_drift_abs,
        max_martingale_mean_abs,
        dual_parameter_dimension: n_params,
        weights,
        train_smooth_objective,
    })
}

/// Compute signature primal-dual bounds on common evaluation paths. Supply
/// independent training and evaluation batches. The bounds hold in expectation
/// and finite-sample estimates can cross.
pub fn solve_signature_primal_dual_bounds<F>(
    train_paths: &NonMarkovianPathBatch,
    eval_paths: &NonMarkovianPathBatch,
    primal_config: &SignaturePrimalConfig,
    dual_config: &SignatureDualConfig,
    intrinsic_payoff: F,
) -> Result<SignaturePrimalDualReport, SignatureStoppingError>
where
    F: Fn(usize, f64, &[f64]) -> f64,
{
    if primal_config.discount_rate != dual_config.discount_rate
        || (primal_config.allow_exercise_at_zero && !dual_config.allow_exercise_at_zero)
    {
        return Err(SignatureStoppingError::InvalidInput(
            "bounds need the same discount rate and the dual must cover every primal exercise date"
                .into(),
        ));
    }
    let (state_dim, bm_dim) = validate_train_eval_batches(train_paths, eval_paths, true)?;
    validate_dual_config(dual_config)?;
    let (primal, mut prepared) = solve_primal_and_data(
        train_paths,
        eval_paths,
        state_dim,
        primal_config,
        intrinsic_payoff,
    )?;
    // Both bounds must use the same path cashflows. Only the features may differ.
    if primal_config.basis_kind != dual_config.basis_kind
        || primal_config.truncation_level != dual_config.truncation_level
        || primal_config.augmentation != dual_config.augmentation
    {
        prepared.basis = SignatureBasisSetup::new(
            state_dim,
            dual_config.basis_kind,
            dual_config.truncation_level,
            dual_config.augmentation,
        )?;
        prepared.train_feats.clear();
        prepared.eval_feats.clear();
        prepared.train_feats = compute_batch_features(
            train_paths,
            &prepared.train_raw,
            &prepared.scaler,
            &prepared.basis,
        )?;
        prepared.eval_feats = compute_batch_features(
            eval_paths,
            &prepared.eval_raw,
            &prepared.scaler,
            &prepared.basis,
        )?;
    }
    let dual = solve_dual_from_prepared(train_paths, eval_paths, dual_config, bm_dim, &prepared)?;
    let lower_bound = primal.lower_bound;
    let lower_se = primal.lower_se;
    let upper_bound = dual.upper_bound;
    let upper_se = dual.upper_se;
    let duality_gap = upper_bound - lower_bound;
    let point_estimate = lower_bound.midpoint(upper_bound);
    let ci_95_low = lower_bound - 1.96 * lower_se;
    let ci_95_high = upper_bound + 1.96 * upper_se;
    check_signature_values(&[duality_gap, ci_95_low, ci_95_high], "signature bounds")?;
    let max_martingale_drift_abs = dual.max_martingale_drift_abs;

    Ok(SignaturePrimalDualReport {
        lower_bound,
        lower_se,
        upper_bound,
        upper_se,
        duality_gap,
        point_estimate,
        ci_95_low,
        ci_95_high,
        max_martingale_drift_abs,
        primal,
        dual,
    })
}

/// `Real`-generic specification for signature Bermudan option valuation and Envelope/Danskin AD Greeks.
#[derive(Clone, Debug)]
pub struct SignatureBermudanSpec<T: Real> {
    /// Initial underlying spot price $S_0 > 0$.
    pub spot: T,
    /// Option strike $K \ge 0$.
    pub strike: T,
    /// Continuous risk-free discount rate $r$.
    pub rate: T,
    /// Continuous dividend yield $q$.
    pub dividend: T,
    /// Volatility $\sigma \ge 0$.
    pub vol: T,
    /// Time to maturity $T > 0$.
    pub maturity: T,
    /// `true` for a Bermudan call, `false` for a Bermudan put.
    pub is_call: bool,
    /// Number of Bermudan exercise intervals $L \ge 1$.
    pub n_steps: usize,
    /// Number of training paths for signature regression / dual calibration.
    pub n_train_paths: usize,
    /// Number of independent out-of-sample evaluation paths.
    pub n_eval_paths: usize,
    /// Enable antithetic variates on training and evaluation batches.
    pub antithetic: bool,
    /// Deterministic Philox base seed (`eval` batch uses `seed.wrapping_add(1_000_000)`).
    pub seed: u64,
    /// Signature vs Lyndon log-signature feature basis.
    pub basis_kind: SignatureBasisKind,
    /// Truncation level $N \in [1, \text{MAX\_SIGNATURE\_LEVEL}]$.
    pub truncation_level: usize,
    /// Path state augmentation mode.
    pub augmentation: StateAugmentationMode,
    /// Primal Ridge regularization $\lambda_{\text{ridge}} \ge 10^{-8}$.
    pub ridge_lambda: f64,
    /// Also calibrate frozen signature martingale dual weights and smooth envelope upper value.
    pub compute_dual: bool,
    /// Dual $\ell_2$ penalty $\lambda_{\text{dual}} \ge 0$.
    pub dual_lambda: f64,
    /// Temperature $\tau > 0$ for the smooth LSE dual AD envelope (`Dual` / `Dual2`).
    pub dual_smooth_tau: f64,
    /// Optional C2 hyperbolic payoff smoothing width $\varepsilon \ge 0$ (`0.0` uses exact `(x)^+`).
    pub payoff_smoothing_width: f64,
}

/// Result of `Real`-generic signature Bermudan option valuation.
#[derive(Clone, Debug)]
pub struct SignatureBermudanResult<T: Real> {
    /// Out-of-sample primal lower-bound option value with full AD sensitivities via Envelope/Danskin theorem.
    pub primal_value: T,
    /// Monte Carlo standard error of the primal lower bound.
    pub primal_se: f64,
    /// Smooth LSE dual envelope value in generic `T: Real` when `compute_dual` is enabled.
    pub dual_smooth_value: Option<T>,
    /// Exact out-of-sample discrete-max martingale upper bound $\hat{y}_0^U$ when `compute_dual` is enabled.
    pub dual_exact_upper_bound: Option<f64>,
    /// Monte Carlo standard error of the exact dual upper bound.
    pub dual_se: Option<f64>,
    /// Out-of-sample exercise probabilities by grid step $0 \dots L$.
    pub exercise_probabilities: Vec<f64>,
}

#[inline]
fn intrinsic_real<T: Real>(spot: T, strike: T, is_call: bool, smoothing_width: f64) -> T {
    let diff = if is_call {
        spot - strike
    } else {
        strike - spot
    };
    if smoothing_width > 0.0 {
        smooth_positive_part(diff, smoothing_width).0
    } else {
        diff.max_val(T::zero())
    }
}

fn smooth_envelope<T: Real>(scores: &[T], anchor_idx: usize, tau: f64) -> T {
    let anchor = scores[anchor_idx];
    let ordinary = (tau * tau).is_normal();
    if T::derivative_order() > 0 && (T::derivative_order() > 2 || !ordinary) {
        // The normalized soft minimum has the same derivatives after changing
        // signs. Keep the unnormalized scalar calculation in the same order.
        let primal: Vec<_> = scores.iter().map(|x| x.val()).collect();
        let value = smooth_envelope(&primal, anchor_idx, tau);
        let neg: Vec<_> = scores.iter().map(|&x| -x).collect();
        let normalized = smooth_min_slice(&neg, tau);
        return T::from_f64(value) - (normalized - normalized.val());
    }
    if ordinary {
        let mut sum_exp = T::zero();
        for &score in scores {
            sum_exp += ((score - anchor) / tau).exp();
        }
        return anchor + sum_exp.ln() * tau;
    }

    let mut tail = 0.;
    for (i, &score) in scores.iter().enumerate() {
        if i != anchor_idx {
            let gap = score.val() - anchor.val();
            let exponent = if gap.is_finite() {
                gap / tau
            } else {
                score.val() / tau - anchor.val() / tau
            };
            tail += exponent.exp();
        }
    }
    T::from_f64(tau.mul_add(tail.ln_1p(), anchor.val()))
}

/// Value a Bermudan option and propagate `Real`-generic (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`)
/// sensitivities by calibrating the signature stopping policy (and optional dual martingale)
/// on primal `f64` common-random-number paths and evaluating the frozen optimal stopping rule in `T`.
pub fn price_signature_bermudan_option<T: Real>(
    spec: &SignatureBermudanSpec<T>,
) -> Result<SignatureBermudanResult<T>, SignatureStoppingError> {
    ql_ad::TapeScope::rollback_on_err(|| price_signature_bermudan_option_inner(spec))
}

fn price_signature_bermudan_option_inner<T: Real>(
    spec: &SignatureBermudanSpec<T>,
) -> Result<SignatureBermudanResult<T>, SignatureStoppingError> {
    if [
        spec.spot,
        spec.strike,
        spec.rate,
        spec.dividend,
        spec.vol,
        spec.maturity,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || !spec.payoff_smoothing_width.is_finite()
        || spec.payoff_smoothing_width < 0.0
        || !spec.ridge_lambda.is_finite()
        || spec.ridge_lambda < 0.0
        || !spec.dual_lambda.is_finite()
        || spec.dual_lambda < 0.0
        || !spec.dual_smooth_tau.is_finite()
        || (spec.compute_dual && spec.dual_smooth_tau <= 0.0)
        || (!spec.compute_dual && spec.dual_smooth_tau < 0.0)
    {
        return Err(SignatureStoppingError::InvalidInput(
            "invalid SignatureBermudanSpec parameters".into(),
        ));
    }
    let s0_f = spec.spot.val();
    let k_f = spec.strike.val();
    let r_f = spec.rate.val();
    let q_f = spec.dividend.val();
    let vol_f = spec.vol.val();
    let mat_f = spec.maturity.val();

    if s0_f <= 0.0
        || k_f < 0.0
        || vol_f < 0.0
        || mat_f <= 0.0
        || spec.n_steps == 0
        || spec.n_train_paths < 4
        || spec.n_eval_paths == 0
    {
        return Err(SignatureStoppingError::InvalidInput(
            "invalid SignatureBermudanSpec parameters".into(),
        ));
    }

    let dt_f = mat_f / spec.n_steps as f64;
    let drift_f = crate::paths::gbm_drift(r_f, q_f, vol_f, dt_f);
    let origin = crate::paths::gbm_origin(
        spec.spot,
        spec.strike,
        drift_f,
        vol_f * dt_f.sqrt(),
        spec.n_steps,
    );
    let shifted_strike = spec.strike - origin;
    let k_f = shifted_strike.val();
    let simulate = |count, seed| {
        gbm_batch_from_origin(
            s0_f,
            vol_f,
            r_f,
            q_f,
            spec.n_steps,
            mat_f,
            count,
            spec.antithetic,
            seed,
            origin.val(),
        )
    };
    let train_batch = simulate(spec.n_train_paths, spec.seed)?;
    let eval_batch = simulate(spec.n_eval_paths, spec.seed.wrapping_add(1_000_000))?;

    let is_call = spec.is_call;
    let smooth_w = spec.payoff_smoothing_width;
    let payoff_fn = move |_step: usize, _t: f64, st: &[f64]| -> f64 {
        intrinsic_real(st[0], k_f, is_call, smooth_w)
    };
    let itm_filter = move |_step: usize, _t: f64, st: &[f64], raw_payoff: f64| -> bool {
        if smooth_w > 0.0 {
            let raw_diff = if is_call { st[0] - k_f } else { k_f - st[0] };
            raw_diff > -2.0 * smooth_w
        } else {
            raw_payoff > 0.0
        }
    };

    let prepared =
        SignatureBasisSetup::new(1, spec.basis_kind, spec.truncation_level, spec.augmentation)?
            .prepare(&train_batch, &eval_batch, r_f, &payoff_fn)?;

    let primal_cfg = SignaturePrimalConfig {
        basis_kind: spec.basis_kind,
        truncation_level: spec.truncation_level,
        augmentation: spec.augmentation,
        itm_only: true,
        allow_exercise_at_zero: true,
        discount_rate: r_f,
        ridge_lambda: spec.ridge_lambda.max(MIN_RIDGE_LAMBDA),
    };
    let primal_rep = solve_primal_from_prepared(
        &train_batch,
        &eval_batch,
        &primal_cfg,
        &prepared,
        itm_filter,
    )?;

    let dual_rep = if spec.compute_dual {
        let dual_cfg = SignatureDualConfig {
            basis_kind: spec.basis_kind,
            truncation_level: spec.truncation_level,
            augmentation: spec.augmentation,
            discount_rate: r_f,
            allow_exercise_at_zero: true,
            dual_lambda: spec.dual_lambda.max(0.0),
            lse_temperatures: vec![0.1, 0.02, 0.004],
            max_iters_per_stage: 60,
        };
        Some(solve_dual_from_prepared(
            &train_batch,
            &eval_batch,
            &dual_cfg,
            1,
            &prepared,
        )?)
    } else {
        None
    };
    // Retain only the frozen basis metadata & training scaler for generic T: Real propagation.
    let PreparedFeatureData { basis, scaler, .. } = prepared;

    // The stored increments already include sqrt(dt) at the valuation maturity.
    let n_steps = spec.n_steps;
    let dt = spec.maturity / T::from_f64(n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let time_scale = sqrt_dt / sqrt_dt.val();
    let drift_dt = crate::paths::gbm_drift(spec.rate, spec.dividend, spec.vol, dt);
    let diffusion = spec.vol * time_scale;
    let spot_at = |level: f64, k: usize, w: f64| {
        let log_return = drift_dt * (k as f64) + diffusion * w;
        crate::paths::replay_gbm(spec.spot, log_return, level, origin)
    };
    let mut disc_factors = Vec::with_capacity(n_steps + 1);
    disc_factors.push(T::one());
    for k in 1..n_steps {
        disc_factors.push((-spec.rate * (dt * (k as f64))).exp());
    }
    disc_factors.push((-spec.rate * spec.maturity).exp());

    let g0 = intrinsic_real(spec.spot, spec.strike, is_call, smooth_w);
    let mut primal_sum = AntitheticMean::new(false);
    let mut dual_sum = AntitheticMean::new(false);
    let mut a_steps = Vec::with_capacity(n_steps + 1);

    let mut dual_state = dual_rep.as_ref().map(|_| {
        (
            SignatureFeatureStepper::<T>::new(&basis, &scaler),
            vec![T::zero(); basis.feat_dim],
        )
    });

    for (p, &tau_idx) in primal_rep.eval_stopping_steps.iter().enumerate() {
        let increments = &eval_batch.brownian_increments[p];
        let states = &eval_batch.states[p];
        let mut chosen_payoff = g0;
        if let (Some(dual_rep), Some((stepper, phi))) = (dual_rep.as_ref(), dual_state.as_mut()) {
            a_steps.clear();
            a_steps.push(g0);
            stepper.reset(0.0, &[spec.spot - origin], g0);
            phi.fill(T::zero());
            phi[0] = T::one();
            let mut m_acc = T::zero();
            let weights = &dual_rep.weights;
            let mut w = 0.0;

            for (k, &df_k) in disc_factors.iter().enumerate().skip(1) {
                let dw = increments[k - 1][0];
                w += dw;
                let mut integrand = T::zero();
                for d in 0..basis.feat_dim {
                    let w = weights[d];
                    if w != 0.0 && (phi[d].val() != 0.0 || phi[d].has_nonzero_derivative_lanes()) {
                        integrand += phi[d] * w;
                    }
                }
                m_acc += integrand * (time_scale * dw);

                let s = spot_at(states[k][0], k, w);
                let gk = intrinsic_real(s, shifted_strike, is_call, smooth_w);
                let zk = df_k * gk;
                if k == tau_idx {
                    chosen_payoff = zk;
                }
                a_steps.push(zk - m_acc);

                if k < n_steps {
                    stepper.advance(eval_batch.times[k] / mat_f, &[s], gk, phi);
                }
            }
            let mut a_max_val = f64::NEG_INFINITY;
            let mut a_max_idx = 0usize;
            for (idx, a_val) in a_steps.iter().enumerate() {
                if a_val.val() > a_max_val {
                    a_max_val = a_val.val();
                    a_max_idx = idx;
                }
            }
            dual_sum.push(smooth_envelope(&a_steps, a_max_idx, spec.dual_smooth_tau));
        } else if tau_idx > 0 {
            let w = increments[..tau_idx].iter().map(|dw| dw[0]).sum();
            let s = spot_at(states[tau_idx][0], tau_idx, w);
            chosen_payoff =
                disc_factors[tau_idx] * intrinsic_real(s, shifted_strike, is_call, smooth_w);
        }
        primal_sum.push(chosen_payoff);
    }

    let primal_value = primal_sum
        .finish_with_reciprocal()
        .map_err(invalid_sample)?;
    if !primal_value.all_lanes_finite() {
        return Err(SignatureStoppingError::RegressionFailed(
            "non-finite primal signature stopping value".into(),
        ));
    }
    let (dual_smooth_value, dual_exact_upper_bound, dual_se) = if let Some(dual_rep) = dual_rep {
        let dv = dual_sum.finish_with_reciprocal().map_err(invalid_sample)?;
        if !dv.all_lanes_finite() {
            return Err(SignatureStoppingError::DualOptimizationFailed(
                "non-finite dual signature stopping value".into(),
            ));
        }
        (
            Some(dv),
            Some(dual_rep.upper_bound),
            Some(dual_rep.upper_se),
        )
    } else {
        (None, None, None)
    };

    Ok(SignatureBermudanResult {
        primal_value,
        primal_se: primal_rep.lower_se,
        dual_smooth_value,
        dual_exact_upper_bound,
        dual_se,
        exercise_probabilities: primal_rep.exercise_probabilities,
    })
}
