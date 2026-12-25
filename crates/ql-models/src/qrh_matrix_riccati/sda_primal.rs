use super::sda_adjoint::solve_riccati_sda_complex_adjoint;
use super::{MAX_FACTORS, QrhMatrixRiccatiModel};
use crate::{Complex, ModelsError};
use ql_ad::Real;
use std::ops::{Index, IndexMut};

// ============================================================================
// 1. Complex Matrix Primitives & Stiff-Stable Redheffer Doubling (SDA)
// ============================================================================

/// Fixed-capacity stack buffer with seamless heap fallback for large factor counts.
#[derive(Clone)]
pub(super) enum SmallBuf<V: Copy, const CAP: usize> {
    Stack([V; CAP], usize),
    Heap(Vec<V>),
}

impl<V: Copy, const CAP: usize> SmallBuf<V, CAP> {
    #[inline]
    pub(super) fn new(len: usize, fill: V) -> Self {
        if len <= CAP {
            Self::Stack([fill; CAP], len)
        } else {
            Self::Heap(vec![fill; len])
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[V] {
        match self {
            Self::Stack(arr, len) => &arr[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [V] {
        match self {
            Self::Stack(arr, len) => &mut arr[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

impl<V: Copy, const CAP: usize> Index<usize> for SmallBuf<V, CAP> {
    type Output = V;
    #[inline]
    fn index(&self, idx: usize) -> &V {
        &self.as_slice()[idx]
    }
}

impl<V: Copy, const CAP: usize> IndexMut<usize> for SmallBuf<V, CAP> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut V {
        &mut self.as_mut_slice()[idx]
    }
}

/// Zero-allocation stack snapshot of primal `f64` QRH model parameters.
pub(super) struct QrhPrimalParams {
    pub(super) n: usize,
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) c: f64,
    pub(super) lambda: f64,
    pub(super) theta0: f64,
    pub(super) eta: f64,
    pub(super) rho: f64,
    pub(super) weights: [f64; MAX_FACTORS],
    pub(super) gammas: [f64; MAX_FACTORS],
    pub(super) initial_factors: [f64; MAX_FACTORS],
}

impl QrhPrimalParams {
    #[inline]
    pub(super) fn from_model<T: Real>(model: &QrhMatrixRiccatiModel<T>) -> Self {
        let n = model.num_factors();
        let mut weights = [0.0_f64; MAX_FACTORS];
        let mut gammas = [0.0_f64; MAX_FACTORS];
        let mut initial_factors = [0.0_f64; MAX_FACTORS];
        for i in 0..n {
            weights[i] = model.weights[i].val();
            gammas[i] = model.gammas[i].val();
            initial_factors[i] = model.initial_factors[i].val();
        }
        Self {
            n,
            a: model.a.val(),
            b: model.b.val(),
            c: model.c.val(),
            lambda: model.lambda.val(),
            theta0: model.theta0.val(),
            eta: model.eta.val(),
            rho: model.rho.val(),
            weights,
            gammas,
            initial_factors,
        }
    }
}

#[inline]
fn mul_cpx_f64_t<T: Real>(a: Complex<f64>, b: Complex<T>) -> Complex<T> {
    Complex::new(b.re * a.re - b.im * a.im, b.im * a.re + b.re * a.im)
}

/// Primal complex partial-pivoting LU factorization into `lu` and `perm`.
/// Returns `det(A)`.
#[inline]
fn complex_lu_factor_f64(
    a_in: &[Complex<f64>],
    n: usize,
    lu: &mut [Complex<f64>],
    perm: &mut [usize; MAX_FACTORS],
    err_msg: &'static str,
) -> Result<Complex<f64>, ModelsError> {
    lu[..n * n].copy_from_slice(&a_in[..n * n]);
    for (i, p) in perm.iter_mut().take(n).enumerate() {
        *p = i;
    }
    let mut sign = 1.0_f64;
    for k in 0..n {
        let mut piv_row = k;
        let mut max_norm = lu[k * n + k].norm_sqr();
        for i in (k + 1)..n {
            let v = lu[i * n + k].norm_sqr();
            if v > max_norm {
                max_norm = v;
                piv_row = i;
            }
        }
        if !max_norm.is_finite() || max_norm <= 1e-300 {
            return Err(ModelsError::InvalidInput(err_msg));
        }
        if piv_row != k {
            perm.swap(k, piv_row);
            sign = -sign;
            for j in 0..n {
                lu.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                let u_kj = lu[k * n + j];
                lu[i * n + j] = lu[i * n + j] - factor * u_kj;
            }
        }
    }
    let mut det = Complex::new(sign, 0.0);
    for k in 0..n {
        det = det * lu[k * n + k];
    }
    Ok(det)
}

#[inline]
fn complex_det_2x2_f64(
    a_in: &[Complex<f64>],
    err_msg: &'static str,
) -> Result<Complex<f64>, ModelsError> {
    let (a00, a01, a10, a11) = (a_in[0], a_in[1], a_in[2], a_in[3]);
    let n00 = a00.norm_sqr();
    let n10 = a10.norm_sqr();
    let (r00, r01, r10, r11, sign) = if n10 > n00 {
        if !n10.is_finite() || n10 <= 1e-300 {
            return Err(ModelsError::InvalidInput(err_msg));
        }
        (a10, a11, a00, a01, -1.0_f64)
    } else {
        if !n00.is_finite() || n00 <= 1e-300 {
            return Err(ModelsError::InvalidInput(err_msg));
        }
        (a00, a01, a10, a11, 1.0_f64)
    };
    let u11 = r11 - (r10 / r00) * r01;
    let nu11 = u11.norm_sqr();
    if !nu11.is_finite() || nu11 <= 1e-300 {
        return Err(ModelsError::InvalidInput(err_msg));
    }
    Ok((r00 * u11) * sign)
}

/// Primal complex matrix inversion and determinant via partial-pivoting LU (zero heap
/// allocations for `n <= 8`). Writes `A^{-1}` into `inv_out` and returns `det(A)`.
#[inline]
pub(super) fn complex_lu_invert_and_det_f64(
    a_in: &[Complex<f64>],
    n: usize,
    inv_out: &mut [Complex<f64>],
) -> Result<Complex<f64>, ModelsError> {
    const ERR_MSG: &str = "singular matrix in QRH complex Riccati doubling";
    if n == 1 {
        let a00 = a_in[0];
        let norm2 = a00.norm_sqr();
        if !norm2.is_finite() || norm2 <= 1e-300 {
            return Err(ModelsError::InvalidInput(ERR_MSG));
        }
        inv_out[0] = Complex::one() / a00;
        return Ok(a00);
    }
    if n == 2 {
        let det = complex_det_2x2_f64(a_in, ERR_MSG)?;
        let inv_det = Complex::one() / det;
        inv_out[0] = a_in[3] * inv_det;
        inv_out[1] = -a_in[1] * inv_det;
        inv_out[2] = -a_in[2] * inv_det;
        inv_out[3] = a_in[0] * inv_det;
        return Ok(det);
    }

    let mut lu = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    let mut perm = [0usize; MAX_FACTORS];
    let det = complex_lu_factor_f64(a_in, n, lu.as_mut_slice(), &mut perm, ERR_MSG)?;

    let mut y = [Complex::<f64>::zero(); MAX_FACTORS];
    for col in 0..n {
        for i in 0..n {
            let mut sum = if perm[i] == col {
                Complex::one()
            } else {
                Complex::zero()
            };
            for j in 0..i {
                sum = sum - lu[i * n + j] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum = sum - lu[i * n + j] * inv_out[j * n + col];
            }
            inv_out[i * n + col] = sum / lu[i * n + i];
        }
    }
    Ok(det)
}

fn complex_det_f64(a_in: &[Complex<f64>], n: usize) -> Result<Complex<f64>, ModelsError> {
    const ERR_MSG: &str = "singular matrix in QRH complex determinant";
    if n == 1 {
        let a00 = a_in[0];
        let norm2 = a00.norm_sqr();
        if !norm2.is_finite() || norm2 <= 1e-300 {
            return Err(ModelsError::InvalidInput(ERR_MSG));
        }
        return Ok(a00);
    }
    if n == 2 {
        return complex_det_2x2_f64(a_in, ERR_MSG);
    }
    let mut lu = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    let mut perm = [0usize; MAX_FACTORS];
    complex_lu_factor_f64(a_in, n, lu.as_mut_slice(), &mut perm, ERR_MSG)
}

#[inline]
fn unwrapped_ln_det_homotopy(
    det_full: Complex<f64>,
    mut eval_det_at: impl FnMut(f64) -> Option<Complex<f64>>,
) -> Result<Complex<f64>, ModelsError> {
    let mut m = 1usize;
    while m <= 64 {
        let mut ok = true;
        let mut prev_det = Complex::new(1.0, 0.0);
        let mut total_ln = Complex::zero();
        let inv_m = 1.0 / (m as f64);
        for j in 1..=m {
            let d_j = if j == m {
                det_full
            } else if let Some(d) = eval_det_at((j as f64) * inv_m) {
                d
            } else {
                ok = false;
                break;
            };
            let ratio = d_j / prev_det;
            if !ratio.re.is_finite()
                || !ratio.im.is_finite()
                || ratio.re <= 0.0
                || ratio.im.abs() > 1.2 * ratio.re
            {
                ok = false;
                break;
            }
            total_ln = total_ln + ratio.ln();
            prev_det = d_j;
        }
        if ok {
            return Ok(total_ln);
        }
        m *= 2;
    }
    Err(ModelsError::InvalidInput(
        "Riccati determinant crossed branch cut or exploded in QRH doubling",
    ))
}

/// Branch-cut-free primal $\ln \det(I_n - B)$ via single-pass telescoping continuation along
/// $s \in [0, 1]$ using closed-form polynomial determinants for $n \le 2$ and stack buffers for $n \le 8$.
#[inline]
pub(super) fn unwrapped_ln_det_i_minus_b_f64(
    b_mat: &[Complex<f64>],
    n: usize,
    det_full: Complex<f64>,
) -> Result<Complex<f64>, ModelsError> {
    let mut frob2 = 0.0_f64;
    for v in &b_mat[..n * n] {
        frob2 += v.norm_sqr();
    }
    if frob2 < 0.25 && det_full.re > 0.25 {
        return Ok(det_full.ln());
    }

    if n == 1 {
        let b00 = b_mat[0];
        return unwrapped_ln_det_homotopy(det_full, |s| {
            let d = Complex::new(1.0 - s * b00.re, -s * b00.im);
            let dn2 = d.norm_sqr();
            (dn2.is_finite() && dn2 > 1e-300).then_some(d)
        });
    }

    if n == 2 {
        let tr_b = b_mat[0] + b_mat[3];
        let det_b = b_mat[0] * b_mat[3] - b_mat[1] * b_mat[2];
        return unwrapped_ln_det_homotopy(det_full, |s| {
            let s2 = s * s;
            let d = Complex::new(
                1.0 - s * tr_b.re + s2 * det_b.re,
                -s * tr_b.im + s2 * det_b.im,
            );
            let dn2 = d.norm_sqr();
            (dn2.is_finite() && dn2 > 1e-300).then_some(d)
        });
    }

    let mut a_j = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    unwrapped_ln_det_homotopy(det_full, |s| {
        let a_s = a_j.as_mut_slice();
        for r in 0..n {
            for c in 0..n {
                let diag = if r == c { 1.0 } else { 0.0 };
                let bv = b_mat[r * n + c];
                a_s[r * n + c] = Complex::new(diag - s * bv.re, -s * bv.im);
            }
        }
        complex_det_f64(a_j.as_slice(), n).ok()
    })
}

#[inline]
pub(super) fn sda_doubling_count(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
) -> u32 {
    let mut g_max = 0.0_f64;
    let mut w_l1 = 0.0_f64;
    for i in 0..primal.n {
        g_max = g_max.max(primal.gammas[i]);
        w_l1 += primal.weights[i].abs();
    }
    let u_abs = u_cf.abs();
    let q_abs = q.abs();
    let le_abs = (primal.lambda * primal.eta).abs();
    let sqa_val = primal.a.sqrt();
    let scale = g_max
        + primal.lambda * w_l1
        + u_abs * primal.rho.abs() * sqa_val * le_abs * (w_l1 + primal.b.abs())
        + (2.0 * q_abs * primal.a).sqrt() * le_abs * w_l1
        + 1.0;
    let target_steps = (expiry * scale / 0.01).ceil().max(1.0);
    (target_steps.log2().ceil().max(0.0) as u32).clamp(4, 56)
}

/// Storage abstraction unifying zero-allocation fixed-size arrays (`n <= 4`) and
/// dynamic `Vec` buffers (`n >= 5`) for the primal and holomorphic-adjoint SDA solvers.
pub(super) trait SdaShape: Copy {
    type VecN: Clone + Index<usize, Output = Complex<f64>> + IndexMut<usize>;
    type VecNP1: Clone + Index<usize, Output = Complex<f64>> + IndexMut<usize>;
    type MatN: Clone + Index<usize, Output = Complex<f64>> + IndexMut<usize>;
    type MatNP1: Clone + Index<usize, Output = Complex<f64>> + IndexMut<usize>;
    type SliceN: ?Sized + Index<usize, Output = Complex<f64>>;
    type SliceMatN: ?Sized + Index<usize, Output = Complex<f64>>;
    type SliceMatNP1: ?Sized + Index<usize, Output = Complex<f64>>;

    fn n(self) -> usize;
    fn np1(self) -> usize;
    fn n2(self) -> usize;
    fn np1_2(self) -> usize;

    fn vec_n(self) -> Self::VecN;
    fn vec_np1(self) -> Self::VecNP1;
    fn mat_n(self) -> Self::MatN;
    fn mat_np1(self) -> Self::MatNP1;

    fn vec_n_slice(b: &Self::VecN) -> &[Complex<f64>];
    fn vec_n_mut(b: &mut Self::VecN) -> &mut [Complex<f64>];
    fn mat_n_slice(b: &Self::MatN) -> &[Complex<f64>];
    fn mat_n_mut(b: &mut Self::MatN) -> &mut [Complex<f64>];
    fn mat_np1_slice(b: &Self::MatNP1) -> &[Complex<f64>];
    fn mat_np1_mut(b: &mut Self::MatNP1) -> &mut [Complex<f64>];

    fn view_vec_n(self, s: &[Complex<f64>]) -> &Self::SliceN;
    fn view_mat_n(self, s: &[Complex<f64>]) -> &Self::SliceMatN;
    fn view_mat_np1(self, s: &[Complex<f64>]) -> &Self::SliceMatNP1;
}

#[derive(Copy, Clone)]
pub(super) struct FixedShape<const N: usize, const NP1: usize, const N2: usize, const NP1_2: usize>;

impl<const N: usize, const NP1: usize, const N2: usize, const NP1_2: usize> SdaShape
    for FixedShape<N, NP1, N2, NP1_2>
{
    type VecN = [Complex<f64>; N];
    type VecNP1 = [Complex<f64>; NP1];
    type MatN = [Complex<f64>; N2];
    type MatNP1 = [Complex<f64>; NP1_2];
    type SliceN = [Complex<f64>; N];
    type SliceMatN = [Complex<f64>; N2];
    type SliceMatNP1 = [Complex<f64>; NP1_2];

    #[inline(always)]
    fn n(self) -> usize {
        N
    }
    #[inline(always)]
    fn np1(self) -> usize {
        NP1
    }
    #[inline(always)]
    fn n2(self) -> usize {
        N2
    }
    #[inline(always)]
    fn np1_2(self) -> usize {
        NP1_2
    }

    #[inline(always)]
    fn vec_n(self) -> Self::VecN {
        [Complex::zero(); N]
    }
    #[inline(always)]
    fn vec_np1(self) -> Self::VecNP1 {
        [Complex::zero(); NP1]
    }
    #[inline(always)]
    fn mat_n(self) -> Self::MatN {
        [Complex::zero(); N2]
    }
    #[inline(always)]
    fn mat_np1(self) -> Self::MatNP1 {
        [Complex::zero(); NP1_2]
    }

    #[inline(always)]
    fn vec_n_slice(b: &Self::VecN) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn vec_n_mut(b: &mut Self::VecN) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }
    #[inline(always)]
    fn mat_n_slice(b: &Self::MatN) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn mat_n_mut(b: &mut Self::MatN) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }
    #[inline(always)]
    fn mat_np1_slice(b: &Self::MatNP1) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn mat_np1_mut(b: &mut Self::MatNP1) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }

    #[inline(always)]
    fn view_vec_n(self, s: &[Complex<f64>]) -> &Self::SliceN {
        s.try_into().unwrap()
    }
    #[inline(always)]
    fn view_mat_n(self, s: &[Complex<f64>]) -> &Self::SliceMatN {
        s.try_into().unwrap()
    }
    #[inline(always)]
    fn view_mat_np1(self, s: &[Complex<f64>]) -> &Self::SliceMatNP1 {
        s.try_into().unwrap()
    }
}

#[derive(Copy, Clone)]
pub(super) struct DynShape {
    pub(super) n: usize,
}

impl SdaShape for DynShape {
    type VecN = Vec<Complex<f64>>;
    type VecNP1 = Vec<Complex<f64>>;
    type MatN = Vec<Complex<f64>>;
    type MatNP1 = Vec<Complex<f64>>;
    type SliceN = [Complex<f64>];
    type SliceMatN = [Complex<f64>];
    type SliceMatNP1 = [Complex<f64>];

    #[inline(always)]
    fn n(self) -> usize {
        self.n
    }
    #[inline(always)]
    fn np1(self) -> usize {
        self.n + 1
    }
    #[inline(always)]
    fn n2(self) -> usize {
        self.n * self.n
    }
    #[inline(always)]
    fn np1_2(self) -> usize {
        let np1 = self.n + 1;
        np1 * np1
    }

    #[inline]
    fn vec_n(self) -> Self::VecN {
        vec![Complex::zero(); self.n]
    }
    #[inline]
    fn vec_np1(self) -> Self::VecNP1 {
        vec![Complex::zero(); self.np1()]
    }
    #[inline]
    fn mat_n(self) -> Self::MatN {
        vec![Complex::zero(); self.n2()]
    }
    #[inline]
    fn mat_np1(self) -> Self::MatNP1 {
        vec![Complex::zero(); self.np1_2()]
    }

    #[inline(always)]
    fn vec_n_slice(b: &Self::VecN) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn vec_n_mut(b: &mut Self::VecN) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }
    #[inline(always)]
    fn mat_n_slice(b: &Self::MatN) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn mat_n_mut(b: &mut Self::MatN) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }
    #[inline(always)]
    fn mat_np1_slice(b: &Self::MatNP1) -> &[Complex<f64>] {
        b.as_slice()
    }
    #[inline(always)]
    fn mat_np1_mut(b: &mut Self::MatNP1) -> &mut [Complex<f64>] {
        b.as_mut_slice()
    }

    #[inline(always)]
    fn view_vec_n(self, s: &[Complex<f64>]) -> &Self::SliceN {
        s
    }
    #[inline(always)]
    fn view_mat_n(self, s: &[Complex<f64>]) -> &Self::SliceMatN {
        s
    }
    #[inline(always)]
    fn view_mat_np1(self, s: &[Complex<f64>]) -> &Self::SliceMatNP1 {
        s
    }
}

std::thread_local! {
    static QRH_DBL_TAPE: std::cell::RefCell<Vec<Complex<f64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
pub(super) fn with_qrh_dbl_tape<R>(
    needed: usize,
    f: impl FnOnce(&mut [Complex<f64>]) -> Result<R, ModelsError>,
) -> Result<R, ModelsError> {
    QRH_DBL_TAPE.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if buf.len() < needed {
                buf.resize(needed, Complex::zero());
            }
            f(&mut buf[..needed])
        } else {
            let mut local = vec![Complex::zero(); needed];
            f(&mut local)
        }
    })
}

#[derive(Clone)]
pub(super) struct SdaStateF64<S: SdaShape> {
    pub(super) m_hat: S::MatNP1,
    pub(super) e_mat: S::MatN,
    pub(super) e_vec: S::VecN,
    pub(super) g_mat: S::MatN,
    pub(super) alpha: Complex<f64>,
}

impl<S: SdaShape> SdaStateF64<S> {
    #[inline]
    pub(super) fn zero(shape: S) -> Self {
        Self {
            m_hat: shape.mat_np1(),
            e_mat: shape.mat_n(),
            e_vec: shape.vec_n(),
            g_mat: shape.mat_n(),
            alpha: Complex::zero(),
        }
    }

    #[inline]
    pub(super) fn initial(shape: S) -> Self {
        let mut st = Self::zero(shape);
        let n = shape.n();
        for i in 0..n {
            st.e_mat[i * n + i] = Complex::one();
        }
        st
    }

    #[inline]
    pub(super) fn fill_zero(&mut self) {
        S::mat_np1_mut(&mut self.m_hat).fill(Complex::zero());
        S::mat_n_mut(&mut self.e_mat).fill(Complex::zero());
        S::vec_n_mut(&mut self.e_vec).fill(Complex::zero());
        S::mat_n_mut(&mut self.g_mat).fill(Complex::zero());
        self.alpha = Complex::zero();
    }

    #[inline]
    pub(super) fn copy_from(&mut self, src: &Self) {
        S::mat_np1_mut(&mut self.m_hat).copy_from_slice(S::mat_np1_slice(&src.m_hat));
        S::mat_n_mut(&mut self.e_mat).copy_from_slice(S::mat_n_slice(&src.e_mat));
        S::vec_n_mut(&mut self.e_vec).copy_from_slice(S::vec_n_slice(&src.e_vec));
        S::mat_n_mut(&mut self.g_mat).copy_from_slice(S::mat_n_slice(&src.g_mat));
        self.alpha = src.alpha;
    }

    #[inline]
    pub(super) fn add_scaled(&self, shape: S, k_st: &Self, dt: f64, out: &mut Self) {
        for idx in 0..shape.np1_2() {
            out.m_hat[idx] = self.m_hat[idx] + k_st.m_hat[idx] * dt;
        }
        for idx in 0..shape.n2() {
            out.e_mat[idx] = self.e_mat[idx] + k_st.e_mat[idx] * dt;
            out.g_mat[idx] = self.g_mat[idx] + k_st.g_mat[idx] * dt;
        }
        for idx in 0..shape.n() {
            out.e_vec[idx] = self.e_vec[idx] + k_st.e_vec[idx] * dt;
        }
        out.alpha = self.alpha + k_st.alpha * dt;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rk4_update(
        &mut self,
        shape: S,
        base: &Self,
        k1: &Self,
        k2: &Self,
        k3: &Self,
        k4: &Self,
        w_rk: f64,
    ) {
        for idx in 0..shape.np1_2() {
            self.m_hat[idx] = base.m_hat[idx]
                + (k1.m_hat[idx] + k2.m_hat[idx] * 2.0 + k3.m_hat[idx] * 2.0 + k4.m_hat[idx])
                    * w_rk;
        }
        for idx in 0..shape.n2() {
            self.e_mat[idx] = base.e_mat[idx]
                + (k1.e_mat[idx] + k2.e_mat[idx] * 2.0 + k3.e_mat[idx] * 2.0 + k4.e_mat[idx])
                    * w_rk;
            self.g_mat[idx] = base.g_mat[idx]
                + (k1.g_mat[idx] + k2.g_mat[idx] * 2.0 + k3.g_mat[idx] * 2.0 + k4.g_mat[idx])
                    * w_rk;
        }
        for idx in 0..shape.n() {
            self.e_vec[idx] = base.e_vec[idx]
                + (k1.e_vec[idx] + k2.e_vec[idx] * 2.0 + k3.e_vec[idx] * 2.0 + k4.e_vec[idx])
                    * w_rk;
        }
        self.alpha = base.alpha + (k1.alpha + k2.alpha * 2.0 + k3.alpha * 2.0 + k4.alpha) * w_rk;
    }

    #[inline]
    pub(super) fn inner(&self, shape: S, other: &Self) -> Complex<f64> {
        let mut acc = self.alpha * other.alpha;
        for idx in 0..shape.np1_2() {
            acc = acc + self.m_hat[idx] * other.m_hat[idx];
        }
        for idx in 0..shape.n2() {
            acc = acc + self.e_mat[idx] * other.e_mat[idx] + self.g_mat[idx] * other.g_mat[idx];
        }
        for idx in 0..shape.n() {
            acc = acc + self.e_vec[idx] * other.e_vec[idx];
        }
        acc
    }

    #[inline]
    pub(super) fn scale_into(&self, shape: S, s: f64, dst: &mut Self) {
        for idx in 0..shape.np1_2() {
            dst.m_hat[idx] = self.m_hat[idx] * s;
        }
        for idx in 0..shape.n2() {
            dst.e_mat[idx] = self.e_mat[idx] * s;
            dst.g_mat[idx] = self.g_mat[idx] * s;
        }
        for idx in 0..shape.n() {
            dst.e_vec[idx] = self.e_vec[idx] * s;
        }
        dst.alpha = self.alpha * s;
    }

    #[inline]
    pub(super) fn comb_into(shape: S, a: &Self, sa: f64, b: &Self, sb: f64, dst: &mut Self) {
        for idx in 0..shape.np1_2() {
            dst.m_hat[idx] = a.m_hat[idx] * sa + b.m_hat[idx] * sb;
        }
        for idx in 0..shape.n2() {
            dst.e_mat[idx] = a.e_mat[idx] * sa + b.e_mat[idx] * sb;
            dst.g_mat[idx] = a.g_mat[idx] * sa + b.g_mat[idx] * sb;
        }
        for idx in 0..shape.n() {
            dst.e_vec[idx] = a.e_vec[idx] * sa + b.e_vec[idx] * sb;
        }
        dst.alpha = a.alpha * sa + b.alpha * sb;
    }

    #[inline]
    pub(super) fn add_four_in_place(&mut self, shape: S, a: &Self, b: &Self, c: &Self, d: &Self) {
        for idx in 0..shape.np1_2() {
            self.m_hat[idx] =
                self.m_hat[idx] + a.m_hat[idx] + b.m_hat[idx] + c.m_hat[idx] + d.m_hat[idx];
        }
        for idx in 0..shape.n2() {
            self.e_mat[idx] =
                self.e_mat[idx] + a.e_mat[idx] + b.e_mat[idx] + c.e_mat[idx] + d.e_mat[idx];
            self.g_mat[idx] =
                self.g_mat[idx] + a.g_mat[idx] + b.g_mat[idx] + c.g_mat[idx] + d.g_mat[idx];
        }
        for idx in 0..shape.n() {
            self.e_vec[idx] =
                self.e_vec[idx] + a.e_vec[idx] + b.e_vec[idx] + c.e_vec[idx] + d.e_vec[idx];
        }
        self.alpha = self.alpha + a.alpha + b.alpha + c.alpha + d.alpha;
    }
}

pub(super) struct SdaCoeffsF64<S: SdaShape> {
    pub(super) shape: S,
    pub(super) lam_eta: f64,
    pub(super) a_tilde: S::MatN,
    pub(super) mu_tilde: S::VecN,
    pub(super) q0_hat: S::MatNP1,
    pub(super) w_hat: [f64; MAX_FACTORS + 1],
    pub(super) y0_hat: [f64; MAX_FACTORS + 1],
    pub(super) sqrt_a: f64,
    pub(super) tilt_coeff: Complex<f64>,
    pub(super) rank1_coeff: Complex<f64>,
    pub(super) two_q_a: Complex<f64>,
}

impl<S: SdaShape> SdaCoeffsF64<S> {
    #[inline]
    pub(super) fn build(
        shape: S,
        primal: &QrhPrimalParams,
        u_cf: Complex<f64>,
        q: Complex<f64>,
    ) -> Self {
        let n = shape.n();
        let np1 = shape.np1();
        let sqrt_a = primal.a.sqrt();
        let lam_eta = primal.lambda * primal.eta;
        let tilt_coeff = u_cf * (primal.rho * sqrt_a * lam_eta);
        let rank1_coeff = tilt_coeff - primal.lambda;
        let mu_entry = Complex::from_real(primal.lambda * primal.theta0) - tilt_coeff * primal.b;

        let mut w_hat = [0.0_f64; MAX_FACTORS + 1];
        let mut y0_hat = [0.0_f64; MAX_FACTORS + 1];
        w_hat[..n].copy_from_slice(&primal.weights[..n]);
        y0_hat[..n].copy_from_slice(&primal.initial_factors[..n]);
        w_hat[n] = -primal.b;
        y0_hat[n] = 1.0;

        let mut a_tilde = shape.mat_n();
        let mut mu_tilde = shape.vec_n();
        for i in 0..n {
            mu_tilde[i] = mu_entry;
            for j in 0..n {
                let diag = if i == j {
                    Complex::from_real(-primal.gammas[i])
                } else {
                    Complex::zero()
                };
                a_tilde[i * n + j] = diag + rank1_coeff * primal.weights[j];
            }
        }

        let two_q_a = q * (primal.a * 2.0);
        let mut q0_hat = shape.mat_np1();
        for i in 0..np1 {
            for j in 0..np1 {
                q0_hat[i * np1 + j] = two_q_a * (w_hat[i] * w_hat[j]);
            }
        }

        Self {
            shape,
            lam_eta,
            a_tilde,
            mu_tilde,
            q0_hat,
            w_hat,
            y0_hat,
            sqrt_a,
            tilt_coeff,
            rank1_coeff,
            two_q_a,
        }
    }

    #[inline]
    pub(super) fn rhs_into(&self, st: &SdaStateF64<S>, out: &mut SdaStateF64<S>) {
        let n = self.shape.n();
        let np1 = self.shape.np1();
        let lam_eta = self.lam_eta;

        let mut ms = self.shape.vec_np1();
        for i in 0..np1 {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.m_hat[i * np1 + j];
            }
            ms[i] = s * lam_eta;
        }
        for i in 0..np1 {
            for j in i..np1 {
                let mut at_m = Complex::zero();
                if i < n {
                    for k in 0..n {
                        at_m = at_m + self.a_tilde[k * n + i] * st.m_hat[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        at_m = at_m + self.mu_tilde[k] * st.m_hat[k * np1 + j];
                    }
                }
                let mut m_a = Complex::zero();
                if j < n {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * self.a_tilde[k * n + j];
                    }
                } else {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * self.mu_tilde[k];
                    }
                }
                let val = self.q0_hat[i * np1 + j] + at_m + m_a + ms[i] * ms[j];
                out.m_hat[i * np1 + j] = val;
                out.m_hat[j * np1 + i] = val;
            }
        }

        let mut es = self.shape.vec_n();
        for i in 0..n {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.e_mat[i * n + j];
            }
            es[i] = s * lam_eta;
        }
        for i in 0..n {
            for j in i..n {
                let val = es[i] * es[j];
                out.g_mat[i * n + j] = val;
                out.g_mat[j * n + i] = val;
            }
        }
        for i in 0..n {
            let mut mv = Complex::zero();
            for k in 0..n {
                mv = mv + st.e_mat[i * n + k] * self.mu_tilde[k];
            }
            out.e_vec[i] = mv + es[i] * ms[n];
            for j in 0..n {
                let mut ea = Complex::zero();
                for k in 0..n {
                    ea = ea + st.e_mat[i * n + k] * self.a_tilde[k * n + j];
                }
                out.e_mat[i * n + j] = ea + es[i] * ms[j];
            }
        }
        let mut d_alpha = Complex::zero();
        for i in 0..n {
            d_alpha = d_alpha + ms[i];
        }
        out.alpha = d_alpha * (lam_eta * 0.5);
    }
}

fn solve_riccati_sda_complex_f64_impl<S: SdaShape>(
    shape: S,
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
) -> Result<Complex<f64>, ModelsError> {
    let n = shape.n();
    let np1 = shape.np1();
    let coeffs = SdaCoeffsF64::build(shape, primal, u_cf, q);
    let k_double = sda_doubling_count(primal, u_cf, q, expiry);
    let h_base = expiry * 2.0_f64.powi(-(k_double as i32));

    let mut state = SdaStateF64::initial(shape);
    let mut base_st = SdaStateF64::zero(shape);
    let mut tmp_st = SdaStateF64::zero(shape);
    let mut k1 = SdaStateF64::zero(shape);
    let mut k2 = SdaStateF64::zero(shape);
    let mut k3 = SdaStateF64::zero(shape);
    let mut k4 = SdaStateF64::zero(shape);

    let sub_dt = h_base * 0.5;
    let w_rk = sub_dt / 6.0;
    for _ in 0..2 {
        base_st.copy_from(&state);
        coeffs.rhs_into(&base_st, &mut k1);
        base_st.add_scaled(shape, &k1, sub_dt * 0.5, &mut tmp_st);
        coeffs.rhs_into(&tmp_st, &mut k2);
        base_st.add_scaled(shape, &k2, sub_dt * 0.5, &mut tmp_st);
        coeffs.rhs_into(&tmp_st, &mut k3);
        base_st.add_scaled(shape, &k3, sub_dt, &mut tmp_st);
        coeffs.rhs_into(&tmp_st, &mut k4);
        state.rk4_update(shape, &base_st, &k1, &k2, &k3, &k4, w_rk);
    }

    let mut b_mat = shape.mat_n();
    let mut i_minus_b = shape.mat_n();
    let mut w_inv = shape.mat_n();
    let mut pe = shape.mat_n();
    let mut rhs_v = shape.vec_n();
    let mut pv = shape.vec_n();
    let mut mp = shape.mat_np1();
    let mut m_new = shape.mat_np1();
    let mut e_new = shape.mat_n();
    let mut ev_new = shape.vec_n();
    let mut wg = shape.mat_n();
    let mut ewg = shape.mat_n();
    let mut g_new = shape.mat_n();

    for _ in 0..k_double {
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.g_mat[i * n + k] * state.m_hat[k * np1 + j];
                }
                b_mat[i * n + j] = s;
                let diag = if i == j {
                    Complex::one()
                } else {
                    Complex::zero()
                };
                i_minus_b[i * n + j] = diag - s;
            }
        }
        let det_ib =
            complex_lu_invert_and_det_f64(S::mat_n_slice(&i_minus_b), n, S::mat_n_mut(&mut w_inv))?;
        let ln_det = unwrapped_ln_det_i_minus_b_f64(S::mat_n_slice(&b_mat), n, det_ib)?;
        state.alpha = state.alpha * 2.0 - ln_det * 0.5;

        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.e_mat[k * n + j];
                }
                pe[i * n + j] = s;
            }
        }
        for i in 0..n {
            let mut gp = Complex::zero();
            for k in 0..n {
                gp = gp + state.g_mat[i * n + k] * state.m_hat[k * np1 + n];
            }
            rhs_v[i] = state.e_vec[i] + gp;
        }
        for i in 0..n {
            let mut s = Complex::zero();
            for k in 0..n {
                s = s + w_inv[i * n + k] * rhs_v[k];
            }
            pv[i] = s;
        }

        for i in 0..np1 {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.m_hat[i * np1 + k] * pe[k * n + j];
                }
                mp[i * np1 + j] = s;
            }
            let mut last = state.m_hat[i * np1 + n];
            for k in 0..n {
                last = last + state.m_hat[i * np1 + k] * pv[k];
            }
            mp[i * np1 + n] = last;
        }

        for i in 0..np1 {
            for j in 0..np1 {
                let mut add = Complex::zero();
                if i < n {
                    for k in 0..n {
                        add = add + state.e_mat[k * n + i] * mp[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        add = add + state.e_vec[k] * mp[k * np1 + j];
                    }
                    add = add + mp[n * np1 + j];
                }
                m_new[i * np1 + j] = state.m_hat[i * np1 + j] + add;
            }
        }
        for i in 0..np1 {
            for j in (i + 1)..np1 {
                let avg = (m_new[i * np1 + j] + m_new[j * np1 + i]) * 0.5;
                m_new[i * np1 + j] = avg;
                m_new[j * np1 + i] = avg;
            }
        }

        for i in 0..n {
            let mut sv = state.e_vec[i];
            for k in 0..n {
                sv = sv + state.e_mat[i * n + k] * pv[k];
            }
            ev_new[i] = sv;
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * pe[k * n + j];
                }
                e_new[i * n + j] = s;
            }
        }

        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.g_mat[k * n + j];
                }
                wg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * wg[k * n + j];
                }
                ewg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in i..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + ewg[i * n + k] * state.e_mat[j * n + k];
                }
                let val = state.g_mat[i * n + j] + s;
                g_new[i * n + j] = val;
                g_new[j * n + i] = val;
            }
        }

        std::mem::swap(&mut state.m_hat, &mut m_new);
        std::mem::swap(&mut state.e_mat, &mut e_new);
        std::mem::swap(&mut state.e_vec, &mut ev_new);
        std::mem::swap(&mut state.g_mat, &mut g_new);
    }

    let mut quad = Complex::zero();
    for i in 0..np1 {
        let mut row = Complex::zero();
        for j in 0..np1 {
            row = row + state.m_hat[i * np1 + j] * coeffs.y0_hat[j];
        }
        quad = quad + row * coeffs.y0_hat[i];
    }
    Ok(state.alpha + quad * 0.5)
}

/// Zero-allocation primal `Complex<f64>` Redheffer doubling Riccati solver.
/// Returns `alpha(T) + 0.5 * y0_hat^T M_hat(T) y0_hat` (excluding the `q * c * T` term).
#[inline]
pub(super) fn solve_riccati_sda_complex_f64(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
) -> Result<Complex<f64>, ModelsError> {
    match primal.n {
        1 => solve_riccati_sda_complex_f64_impl(FixedShape::<1, 2, 1, 4>, primal, u_cf, q, expiry),
        2 => solve_riccati_sda_complex_f64_impl(FixedShape::<2, 3, 4, 9>, primal, u_cf, q, expiry),
        3 => solve_riccati_sda_complex_f64_impl(FixedShape::<3, 4, 9, 16>, primal, u_cf, q, expiry),
        4 => {
            solve_riccati_sda_complex_f64_impl(FixedShape::<4, 5, 16, 25>, primal, u_cf, q, expiry)
        }
        n => solve_riccati_sda_complex_f64_impl(DynShape { n }, primal, u_cf, q, expiry),
    }
}

#[derive(Clone)]
struct SdaComplexState<T: Real> {
    /// `(n+1) x (n+1)` symmetric Riccati block `M_hat = [[M, psi], [psi^T, 2*phi_tilde]]`.
    m_hat: SmallBuf<Complex<T>, 16>,
    /// `n x n` backward transition block `E`.
    e_mat: SmallBuf<Complex<T>, 16>,
    /// `n` affine transition vector `e_v` (last column top block of `E_hat`).
    e_vec: SmallBuf<Complex<T>, 4>,
    /// `n x n` symmetric scattering variance block `G`.
    g_mat: SmallBuf<Complex<T>, 16>,
    /// Accumulated trace integral `alpha = (1/2) * int_0^tau sigma_Y^T M(s) sigma_Y ds`.
    alpha: Complex<T>,
}

impl<T: Real> SdaComplexState<T> {
    pub(super) fn new_zero(n: usize) -> Self {
        let np1 = n + 1;
        Self {
            m_hat: SmallBuf::new(np1 * np1, Complex::zero()),
            e_mat: SmallBuf::new(n * n, Complex::zero()),
            e_vec: SmallBuf::new(n, Complex::zero()),
            g_mat: SmallBuf::new(n * n, Complex::zero()),
            alpha: Complex::zero(),
        }
    }
}

/// Solves the lifted QRH complex Riccati ODE on `[0, expiry]` via RK4 base step + Redheffer doubling.
///
/// Dispatches cleanly across scalar types:
/// - passive inputs / `f64`: zero-allocation pure `Complex<f64>` Redheffer doubling;
/// - first-order active AD (`Dual<N>`, 1st-order `TapeVar`) with `a > 0`: exact holomorphic
///   `Complex<f64>` forward + reverse adjoint lifted via `T::lift_jet2_fn`;
/// - second-order AD (`Dual2<N>`, 2nd-order `TapeVar`) or `a == 0` boundary: zero-per-step-alloc
///   generic `<T>` Redheffer doubling with primal `Complex<f64>` LU + exact 2nd-order nilpotent
///   inverse and trace log-det lift.
pub(super) fn solve_riccati_sda_complex<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    u_cf: Complex<T>,
    q: Complex<T>,
    expiry: T,
) -> Result<Complex<T>, ModelsError> {
    let primal = QrhPrimalParams::from_model(model);
    let riccati_active = [
        model.a,
        model.b,
        model.lambda,
        model.theta0,
        model.eta,
        model.rho,
        expiry,
        u_cf.re,
        u_cf.im,
    ]
    .iter()
    .chain(&model.weights)
    .chain(&model.gammas)
    .chain(&model.initial_factors)
    .any(Real::has_nonzero_derivative_lanes);

    if !riccati_active {
        let u0 = Complex::new(u_cf.re.val(), u_cf.im.val());
        let q0 = Complex::new(q.re.val(), q.im.val());
        let ric = solve_riccati_sda_complex_f64(&primal, u0, q0, expiry.val())?;
        return Ok(q * (model.c * expiry) + Complex::from_f64(ric.re, ric.im));
    }

    if !T::needs_second_order() && model.a.val() > 0.0 {
        return solve_riccati_sda_complex_adjoint(model, &primal, u_cf, q, expiry);
    }

    solve_riccati_sda_complex_generic(model, &primal, u_cf, q, expiry)
}

fn solve_riccati_sda_complex_generic<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    primal: &QrhPrimalParams,
    u_cf: Complex<T>,
    q: Complex<T>,
    expiry: T,
) -> Result<Complex<T>, ModelsError> {
    let n = model.num_factors();
    let np1 = n + 1;
    let sqrt_a = model.a.sqrt();
    let lam_eta = model.lambda * model.eta;
    let tilt_coeff = u_cf * (model.rho * sqrt_a * lam_eta);

    let mut w_hat = [T::zero(); MAX_FACTORS + 1];
    w_hat[..n].copy_from_slice(&model.weights[..n]);
    w_hat[n] = -model.b;

    let mut a_tilde = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut mu_tilde = SmallBuf::<Complex<T>, 4>::new(n, Complex::zero());
    let rank1_coeff = tilt_coeff - model.lambda;
    let mu_entry = Complex::from_real(model.lambda * model.theta0) - tilt_coeff * model.b;
    for i in 0..n {
        mu_tilde[i] = mu_entry;
        for j in 0..n {
            let diag = if i == j {
                Complex::from_real(-model.gammas[i])
            } else {
                Complex::zero()
            };
            a_tilde[i * n + j] = diag + rank1_coeff * model.weights[j];
        }
    }

    let two_q_a = q * (model.a * 2.0);
    let mut q0_hat = SmallBuf::<Complex<T>, 16>::new(np1 * np1, Complex::zero());
    for i in 0..np1 {
        for j in 0..np1 {
            q0_hat[i * np1 + j] = two_q_a * (w_hat[i] * w_hat[j]);
        }
    }

    let u0 = Complex::new(u_cf.re.val(), u_cf.im.val());
    let q0 = Complex::new(q.re.val(), q.im.val());
    let k_double = sda_doubling_count(primal, u0, q0, expiry.val());
    let h_base = expiry / 2.0_f64.powi(k_double as i32);

    let mut state = SdaComplexState::new_zero(n);
    for i in 0..n {
        state.e_mat[i * n + i] = Complex::one();
    }
    let mut tmp_st = SdaComplexState::new_zero(n);
    let mut k1 = SdaComplexState::new_zero(n);
    let mut k2 = SdaComplexState::new_zero(n);
    let mut k3 = SdaComplexState::new_zero(n);
    let mut k4 = SdaComplexState::new_zero(n);

    let rhs_into = |st: &SdaComplexState<T>, out: &mut SdaComplexState<T>| {
        let mut ms = [Complex::<T>::zero(); MAX_FACTORS + 1];
        for (i, msi) in ms.iter_mut().take(np1).enumerate() {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.m_hat[i * np1 + j];
            }
            *msi = s * lam_eta;
        }
        for i in 0..np1 {
            for j in i..np1 {
                let mut at_m = Complex::zero();
                if i < n {
                    for k in 0..n {
                        at_m = at_m + a_tilde[k * n + i] * st.m_hat[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        at_m = at_m + mu_tilde[k] * st.m_hat[k * np1 + j];
                    }
                }
                let mut m_a = Complex::zero();
                if j < n {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * a_tilde[k * n + j];
                    }
                } else {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * mu_tilde[k];
                    }
                }
                let val = q0_hat[i * np1 + j] + at_m + m_a + ms[i] * ms[j];
                out.m_hat[i * np1 + j] = val;
                out.m_hat[j * np1 + i] = val;
            }
        }
        let mut es = [Complex::<T>::zero(); MAX_FACTORS];
        for (i, esi) in es.iter_mut().take(n).enumerate() {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.e_mat[i * n + j];
            }
            *esi = s * lam_eta;
        }
        for i in 0..n {
            for j in i..n {
                let val = es[i] * es[j];
                out.g_mat[i * n + j] = val;
                out.g_mat[j * n + i] = val;
            }
        }
        for i in 0..n {
            let mut mv = Complex::zero();
            for k in 0..n {
                mv = mv + st.e_mat[i * n + k] * mu_tilde[k];
            }
            out.e_vec[i] = mv + es[i] * ms[n];
            for j in 0..n {
                let mut ea = Complex::zero();
                for k in 0..n {
                    ea = ea + st.e_mat[i * n + k] * a_tilde[k * n + j];
                }
                out.e_mat[i * n + j] = ea + es[i] * ms[j];
            }
        }
        let mut d_alpha = Complex::zero();
        for ms_i in ms.iter().take(n) {
            d_alpha = d_alpha + *ms_i;
        }
        out.alpha = d_alpha * (lam_eta * 0.5);
    };

    let add_scaled_into = |base: &SdaComplexState<T>,
                           k_st: &SdaComplexState<T>,
                           dt: T,
                           out: &mut SdaComplexState<T>| {
        for idx in 0..(np1 * np1) {
            out.m_hat[idx] = base.m_hat[idx] + k_st.m_hat[idx] * dt;
        }
        for idx in 0..(n * n) {
            out.e_mat[idx] = base.e_mat[idx] + k_st.e_mat[idx] * dt;
            out.g_mat[idx] = base.g_mat[idx] + k_st.g_mat[idx] * dt;
        }
        for idx in 0..n {
            out.e_vec[idx] = base.e_vec[idx] + k_st.e_vec[idx] * dt;
        }
        out.alpha = base.alpha + k_st.alpha * dt;
    };

    let sub_dt = h_base * 0.5;
    for _ in 0..2 {
        rhs_into(&state, &mut k1);
        add_scaled_into(&state, &k1, sub_dt * 0.5, &mut tmp_st);
        rhs_into(&tmp_st, &mut k2);
        add_scaled_into(&state, &k2, sub_dt * 0.5, &mut tmp_st);
        rhs_into(&tmp_st, &mut k3);
        add_scaled_into(&state, &k3, sub_dt, &mut tmp_st);
        rhs_into(&tmp_st, &mut k4);
        let w = sub_dt / 6.0;
        let two = T::from_f64(2.0);
        for idx in 0..(np1 * np1) {
            state.m_hat[idx] = state.m_hat[idx]
                + (k1.m_hat[idx] + k2.m_hat[idx] * two + k3.m_hat[idx] * two + k4.m_hat[idx]) * w;
        }
        for idx in 0..(n * n) {
            state.e_mat[idx] = state.e_mat[idx]
                + (k1.e_mat[idx] + k2.e_mat[idx] * two + k3.e_mat[idx] * two + k4.e_mat[idx]) * w;
            state.g_mat[idx] = state.g_mat[idx]
                + (k1.g_mat[idx] + k2.g_mat[idx] * two + k3.g_mat[idx] * two + k4.g_mat[idx]) * w;
        }
        for idx in 0..n {
            state.e_vec[idx] = state.e_vec[idx]
                + (k1.e_vec[idx] + k2.e_vec[idx] * two + k3.e_vec[idx] * two + k4.e_vec[idx]) * w;
        }
        state.alpha = state.alpha + (k1.alpha + k2.alpha * two + k3.alpha * two + k4.alpha) * w;
    }

    // Preallocated scratch buffers reused across all K doublings.
    let mut b_mat = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut b0 = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    let mut i_minus_b0 = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    let mut w0 = SmallBuf::<Complex<f64>, 64>::new(n * n, Complex::zero());
    let mut db = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut e_nil = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut ew0 = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut w_inv = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut pe = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut rhs_v = [Complex::<T>::zero(); MAX_FACTORS];
    let mut pv = [Complex::<T>::zero(); MAX_FACTORS];
    let mut mp = SmallBuf::<Complex<T>, 16>::new(np1 * np1, Complex::zero());
    let mut m_new = SmallBuf::<Complex<T>, 16>::new(np1 * np1, Complex::zero());
    let mut e_new = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut ev_new = SmallBuf::<Complex<T>, 4>::new(n, Complex::zero());
    let mut wg = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut ewg = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());
    let mut g_new = SmallBuf::<Complex<T>, 16>::new(n * n, Complex::zero());

    let need_d2 = T::needs_second_order();
    for _ in 0..k_double {
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.g_mat[i * n + k] * state.m_hat[k * np1 + j];
                }
                b_mat[i * n + j] = s;
                let s0 = Complex::new(s.re.val(), s.im.val());
                b0[i * n + j] = s0;
                db[i * n + j] = s - Complex::from_f64(s0.re, s0.im);
                let diag = if i == j {
                    Complex::one()
                } else {
                    Complex::zero()
                };
                i_minus_b0[i * n + j] = diag - s0;
            }
        }

        // Primal Complex<f64> LU factorization + exact nilpotent jet lift through 2nd order:
        //   A = I - B = A0 * (I + E),  E = -W0 * dB  (primal(E) == 0)
        //   W = (I - E + E^2) * W0,  ln det(A) = ln det(A0) + tr(E) - 0.5 * tr(E^2)
        let det0 = complex_lu_invert_and_det_f64(i_minus_b0.as_slice(), n, w0.as_mut_slice())?;
        let ln_det0 = unwrapped_ln_det_i_minus_b_f64(b0.as_slice(), n, det0)?;
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s - mul_cpx_f64_t(w0[i * n + k], db[k * n + j]);
                }
                e_nil[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + mul_cpx_f64_t(w0[k * n + j], e_nil[i * n + k]);
                }
                ew0[i * n + j] = s;
                let w0_ij = w0[i * n + j];
                w_inv[i * n + j] = Complex::from_f64(w0_ij.re, w0_ij.im) - s;
            }
        }
        let mut tr_e = Complex::zero();
        for i in 0..n {
            tr_e = tr_e + e_nil[i * n + i];
        }
        let mut ln_det = Complex::from_f64(ln_det0.re, ln_det0.im) + tr_e;
        if need_d2 {
            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + e_nil[i * n + k] * ew0[k * n + j];
                    }
                    w_inv[i * n + j] = w_inv[i * n + j] + s;
                }
            }
            let mut tr_e2 = Complex::zero();
            for i in 0..n {
                for j in 0..n {
                    tr_e2 = tr_e2 + e_nil[i * n + j] * e_nil[j * n + i];
                }
            }
            ln_det = ln_det - tr_e2 * T::from_f64(0.5);
        }

        state.alpha = state.alpha * T::from_f64(2.0) - ln_det * T::from_f64(0.5);

        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.e_mat[k * n + j];
                }
                pe[i * n + j] = s;
            }
        }
        for (i, rv) in rhs_v.iter_mut().take(n).enumerate() {
            let mut gp = Complex::zero();
            for k in 0..n {
                gp = gp + state.g_mat[i * n + k] * state.m_hat[k * np1 + n];
            }
            *rv = state.e_vec[i] + gp;
        }
        for (i, pvi) in pv.iter_mut().take(n).enumerate() {
            let mut s = Complex::zero();
            for (k, &rvk) in rhs_v.iter().take(n).enumerate() {
                s = s + w_inv[i * n + k] * rvk;
            }
            *pvi = s;
        }

        for i in 0..np1 {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.m_hat[i * np1 + k] * pe[k * n + j];
                }
                mp[i * np1 + j] = s;
            }
            let mut last = state.m_hat[i * np1 + n];
            for (k, &pvk) in pv.iter().take(n).enumerate() {
                last = last + state.m_hat[i * np1 + k] * pvk;
            }
            mp[i * np1 + n] = last;
        }

        for i in 0..np1 {
            for j in 0..np1 {
                let mut add = Complex::zero();
                if i < n {
                    for k in 0..n {
                        add = add + state.e_mat[k * n + i] * mp[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        add = add + state.e_vec[k] * mp[k * np1 + j];
                    }
                    add = add + mp[n * np1 + j];
                }
                m_new[i * np1 + j] = state.m_hat[i * np1 + j] + add;
            }
        }
        for i in 0..np1 {
            for j in (i + 1)..np1 {
                let avg = (m_new[i * np1 + j] + m_new[j * np1 + i]) * T::from_f64(0.5);
                m_new[i * np1 + j] = avg;
                m_new[j * np1 + i] = avg;
            }
        }

        for i in 0..n {
            let mut sv = state.e_vec[i];
            for (k, &pvk) in pv.iter().take(n).enumerate() {
                sv = sv + state.e_mat[i * n + k] * pvk;
            }
            ev_new[i] = sv;
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * pe[k * n + j];
                }
                e_new[i * n + j] = s;
            }
        }

        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.g_mat[k * n + j];
                }
                wg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * wg[k * n + j];
                }
                ewg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in i..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + ewg[i * n + k] * state.e_mat[j * n + k];
                }
                let val = state.g_mat[i * n + j] + s;
                g_new[i * n + j] = val;
                g_new[j * n + i] = val;
            }
        }

        std::mem::swap(&mut state.m_hat, &mut m_new);
        std::mem::swap(&mut state.e_mat, &mut e_new);
        std::mem::swap(&mut state.e_vec, &mut ev_new);
        std::mem::swap(&mut state.g_mat, &mut g_new);
    }

    let mut y0_hat = [T::zero(); MAX_FACTORS + 1];
    y0_hat[..n].copy_from_slice(&model.initial_factors[..n]);
    y0_hat[n] = T::one();

    let mut quad = Complex::zero();
    for i in 0..np1 {
        let mut row = Complex::zero();
        for j in 0..np1 {
            row = row + state.m_hat[i * np1 + j] * y0_hat[j];
        }
        quad = quad + row * y0_hat[i];
    }
    Ok(q * (model.c * expiry) + state.alpha + quad * T::from_f64(0.5))
}
