use crate::NettingSetSwap;
use ql_ad::Real;
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_models::HullWhite1F;

/// Reduced deterministic balance-sheet model. Amounts are in currency
/// units, time is in years and spreads are annual decimal rates.
/// The stylised exposure and five-point Chebyshev margin profiles are
/// prescribed inputs to the funding approximation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlbaneseCrepeyZeronBalanceSheetXvaSpec<T: Real = f64> {
    pub maturity: T,
    pub num_time_steps: usize,
    pub risk_free_rate: T,
    pub cpty_hazard_rate: T,
    pub cpty_recovery: T,
    pub bank_hazard_rate: T,
    pub bank_recovery: T,
    /// Increment over the bank's own hazard times loss given default.
    pub bank_liquidity_basis: T,
    /// All-in spread on segregated posted IM, charged only through MVA.
    pub im_funding_spread: T,
    pub shareholder_hurdle_rate: T,
    pub base_unmargined_epe: T,
    pub base_ene: T,
    pub simm_delta_weight: T,
    pub simm_vega_weight: T,
    pub simm_delta_vega_corr: T,
    pub regulatory_capital_ratio: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlbaneseCrepeyZeronBalanceSheetXvaReport<T: Real = f64> {
    pub chebyshev_expected_initial_margin_t0: T,
    pub chebyshev_peak_initial_margin: T,
    pub ftd_cva: T,
    pub ftd_dva: T,
    /// Funding charge before the capital offset, excluding IM.
    pub naive_fva: T,
    pub shareholder_fva_capital_deducted: T,
    pub mva_chebyshev_simm: T,
    pub kva_retained_earnings: T,
    /// DVA plus the funding charge avoided by using capital.
    pub double_counting_overlap_eliminated: T,
    pub shareholder_funds_transfer_price_ava: T,
    /// DVA plus the funding default benefit on net unsecured borrowing.
    pub balance_sheet_wealth_transfer_to_creditors: T,
}

/// Uses right-endpoint quadrature with joint survival and discounting.
/// The initial node enters the IM summary only. Capital is a deterministic
/// fraction of EPE plus IM. Shareholders fund the positive remainder of
/// EPE at the risky spread plus the liquidity basis. Only the risky
/// spread transfers to creditors, following the fair-funding identity
/// in [Albanese et al.](https://arxiv.org/pdf/2009.00368#page=12).
/// Equality at the funding threshold selects the borrowing-side derivative.
/// This approximation omits the paper's reserve and capital recursion.
#[inline]
pub fn evaluate_albanese_crepey_zeron_balance_sheet_xva<T: Real>(
    s: &AlbaneseCrepeyZeronBalanceSheetXvaSpec<T>,
) -> AlbaneseCrepeyZeronBalanceSheetXvaReport<T> {
    let n = s.num_time_steps.max(1);
    let maturity = if s.maturity.val() > 0.0 {
        s.maturity
    } else {
        T::from_f64(1e-8)
    };
    let dt = maturity / T::from_f64(n as f64);
    let nodes = [1.0, std::f64::consts::FRAC_1_SQRT_2, 0.0];
    let mut im0 = T::zero();
    let mut peak = T::zero();
    let mut ftd_cva = T::zero();
    let mut ftd_dva = T::zero();
    let mut naive_fva = T::zero();
    let mut shareholder_deducted = T::zero();
    let mut mva = T::zero();
    let mut kva = T::zero();
    let mut creditor_windfall = T::zero();
    let mut avoided_funding = T::zero();
    let abs_ene = s.base_ene.abs();
    let cpty_lgd_rate = s.cpty_hazard_rate * (T::one() - s.cpty_recovery);
    let s_db = s.bank_hazard_rate * (T::one() - s.bank_recovery);
    let funding_spread = s_db + s.bank_liquidity_basis;
    let tot_hazard = s.cpty_hazard_rate + s.bank_hazard_rate;
    for i in 0..=n {
        let ti = dt * T::from_f64(i as f64);
        let u = T::from_f64(i as f64 / n as f64);
        let phi = (T::one() - T::from_f64(0.5) * u)
            * (T::one() + T::from_f64(4.0) * u * (T::one() - u)).sqrt();
        let mut im_bar = T::zero();
        let epe = s.base_unmargined_epe * phi;
        let ene = abs_ene * (T::one() - u);
        let sqrt_u_1m_u = (u * (T::one() - u) + T::from_f64(1e-8)).sqrt();
        let epe_vega_base = epe * (T::one() - T::from_f64(0.3) * u);
        // The integrand is even. Evaluate each magnitude once and retain
        // the five-node quadrature order.
        let margins = nodes.map(|node| {
            let x = T::from_f64(node);
            let delta = s.simm_delta_weight * (epe + T::from_f64(0.25) * abs_ene * x * sqrt_u_1m_u);
            let vega = s.simm_vega_weight * (epe_vega_base + T::from_f64(0.2) * abs_ene * x * x);
            let rho = s.simm_delta_vega_corr;
            let peak = delta.val().abs().max(vega.val().abs());
            if (1e-145..=1e145).contains(&peak) && rho.val() > -1.0 + f64::EPSILON.sqrt() {
                (delta * delta + vega * vega + T::from_f64(2.0) * rho * delta * vega).sqrt()
            } else {
                crate::sa_cva::quadratic_norm_v16(
                    2,
                    |j| [delta, vega][j],
                    |j, k| if j == k { T::one() } else { rho },
                )
                .unwrap_or_else(|_| T::from_f64(f64::NAN))
            }
        });
        for (j, weight) in [(0, 0.125), (1, 0.25), (2, 0.25), (1, 0.25), (0, 0.125)] {
            im_bar += T::from_f64(weight) * margins[j];
        }
        if i == 0 {
            im0 = im_bar;
        }
        peak = peak.max_val(im_bar);
        if i > 0 {
            let dt_df_surv = dt * (-(s.risk_free_rate + tot_hazard) * ti).exp();
            ftd_cva += dt_df_surv * cpty_lgd_rate * epe;
            ftd_dva += dt_df_surv * s_db * ene;
            let ratio = s.regulatory_capital_ratio;
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            let cap = if (epe.val() + im_bar.val()).is_finite() {
                ratio * (epe + im_bar)
            } else {
                T::sum_products(&[(one, [ratio, epe]), (one, [ratio, im_bar])])
            };
            // Recover the difference before rounding capital at the funding threshold.
            let gap = if (epe.val() - cap.val()).abs() <= 1e-8 * epe.val() {
                T::sum_products(&[
                    (one, [epe, T::one()]),
                    (-one, [ratio, epe]),
                    (-one, [ratio, im_bar]),
                ])
            } else {
                epe - cap
            };
            let borrowed = gap.max_val(T::zero());
            let funding = dt_df_surv * funding_spread;
            naive_fva += funding * epe;
            shareholder_deducted += funding * borrowed;
            avoided_funding += funding * if gap.val() >= 0. { cap } else { epe };
            mva += dt_df_surv * s.im_funding_spread * im_bar;
            kva += dt_df_surv * s.shareholder_hurdle_rate * cap;
            creditor_windfall += dt_df_surv * s_db * borrowed;
        }
    }
    let overlap = ftd_dva + avoided_funding;
    let shareholder = ftd_cva + shareholder_deducted + mva + kva;
    AlbaneseCrepeyZeronBalanceSheetXvaReport {
        chebyshev_expected_initial_margin_t0: im0,
        chebyshev_peak_initial_margin: peak,
        ftd_cva,
        ftd_dva,
        naive_fva,
        shareholder_fva_capital_deducted: shareholder_deducted,
        mva_chebyshev_simm: mva,
        kva_retained_earnings: kva,
        double_counting_overlap_eliminated: overlap,
        shareholder_funds_transfer_price_ava: shareholder,
        balance_sheet_wealth_transfer_to_creditors: ftd_dva + creditor_windfall,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevInterpolant1D {
    pub a: f64,
    pub b: f64,
    pub nodes: Vec<f64>,
    pub values: Vec<f64>,
    pub weights: Vec<f64>,
    pub coeffs: Vec<f64>,
}
impl ChebyshevInterpolant1D {
    pub fn from_fn(a: f64, b: f64, degree: usize, f: impl Fn(f64) -> f64) -> Self {
        let mut grid = Self::empty_grid(a, b, degree);
        for (&node, slot) in grid.nodes.iter().zip(&mut grid.values) {
            *slot = f(node);
        }
        lobatto_coefficients(|j| grid.values[j], &mut grid.coeffs, None);
        grid
    }
    fn empty_grid(a: f64, b: f64, degree: usize) -> Self {
        let n = if a == b { 0 } else { degree };
        let nodes = (0..=n).map(|j| lobatto_node(a, b, n, j)).collect();
        let weights = (0..=n)
            .map(|j| {
                let s = if j % 2 == 0 { 1. } else { -1. };
                s * if n > 0 && (j == 0 || j == n) { 0.5 } else { 1. }
            })
            .collect::<Vec<_>>();
        Self {
            a,
            b,
            nodes,
            values: vec![0.0; n + 1],
            weights,
            coeffs: vec![0.0; n + 1],
        }
    }
    fn valid_shape(&self) -> bool {
        let n = self.coeffs.len();
        n != 0
            && self.nodes.len() == n
            && self.values.len() == n
            && self.weights.len() == n
            && self.a.is_finite()
            && self.b.is_finite()
            && self.a <= self.b
            && (self.b - self.a).is_finite()
            && self
                .nodes
                .iter()
                .chain(&self.values)
                .chain(&self.weights)
                .chain(&self.coeffs)
                .all(|v| v.is_finite())
            && self.nodes.iter().all(|x| *x >= self.a && *x <= self.b)
            && if self.a == self.b {
                self.coeffs.iter().skip(1).all(|c| *c == 0.0)
                    && self.values.iter().all(|v| *v == self.coeffs[0])
            } else {
                self.nodes.windows(2).all(|w| w[0] > w[1])
            }
    }
    pub fn eval_barycentric(&self, x: f64) -> f64 {
        if !self.valid_shape() || !x.is_finite() {
            return f64::NAN;
        }
        if self.a == self.b {
            return self.coeffs[0];
        }
        barycentric_eval_slice(&self.nodes, &self.weights, &self.values, x)
    }
    pub fn eval_clenshaw<T: Real>(&self, x: T) -> T {
        if !self.valid_shape() || !x.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        if self.a == self.b || self.coeffs.len() == 1 {
            return T::from_f64(if self.coeffs.iter().skip(1).any(|c| *c != 0.0) {
                f64::NAN
            } else {
                self.coeffs[0]
            });
        }
        let u =
            (x - T::from_f64(self.a)) / T::from_f64(self.b - self.a) * T::from_f64(2.0) - T::one();
        let n = self.coeffs.len() - 1;
        let mut b1 = T::zero();
        let mut b2 = T::zero();
        let two_u = T::from_f64(2.) * u;
        for k in (1..=n).rev() {
            let b0 = two_u * b1 - b2 + T::from_f64(self.coeffs[k]);
            b2 = b1;
            b1 = b0;
        }
        u * b1 - b2 + T::from_f64(self.coeffs[0])
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTensor2D {
    pub x: ChebyshevInterpolant1D,
    pub y: ChebyshevInterpolant1D,
    pub values: Vec<Vec<f64>>,
    pub coeffs: Vec<Vec<f64>>,
}
impl ChebyshevTensor2D {
    pub fn from_fn(
        ax: f64,
        bx: f64,
        ay: f64,
        by: f64,
        degree: usize,
        f: impl Fn(f64, f64) -> f64,
    ) -> Self {
        let x = ChebyshevInterpolant1D::empty_grid(ax, bx, degree);
        let y = ChebyshevInterpolant1D::empty_grid(ay, by, degree);
        let values: Vec<Vec<f64>> = x
            .nodes
            .iter()
            .map(|&xx| y.nodes.iter().map(|&yy| f(xx, yy)).collect())
            .collect();
        let nx = x.nodes.len() - 1;
        let ny = y.nodes.len() - 1;
        let mut coeffs = vec![vec![0.0; ny + 1]; nx + 1];
        let cos_y = tensor_cosines(ny);
        for (src, dst) in values.iter().zip(&mut coeffs) {
            lobatto_coefficients(|j| src[j], dst, Some(&cos_y));
        }
        let cos_x = tensor_cosines(nx);
        let mut column = vec![0.0; nx + 1];
        for j in 0..=ny {
            lobatto_coefficients(|i| coeffs[i][j], &mut column, Some(&cos_x));
            for (row, &v) in coeffs.iter_mut().zip(&column) {
                row[j] = v;
            }
        }
        Self {
            x,
            y,
            values,
            coeffs,
        }
    }
    fn valid_collapsed_axes(&self) -> bool {
        self.x.valid_shape()
            && self.y.valid_shape()
            && self.coeffs.len() == self.x.nodes.len()
            && self.values.len() == self.x.nodes.len()
            && self
                .coeffs
                .iter()
                .chain(&self.values)
                .all(|row| row.len() == self.y.nodes.len() && row.iter().all(|v| v.is_finite()))
            && !self.coeffs.iter().enumerate().any(|(i, row)| {
                row.iter().enumerate().any(|(j, c)| {
                    *c != 0.0
                        && ((self.x.a == self.x.b && i != 0) || (self.y.a == self.y.b && j != 0))
                })
            })
    }
    pub fn eval_barycentric(&self, x: f64, y: f64) -> f64 {
        if !self.valid_collapsed_axes() || !x.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        let n = self.x.nodes.len();
        if n <= 32 {
            let mut vals = [0.0_f64; 32];
            for (k, row) in self.values.iter().enumerate() {
                vals[k] = barycentric_eval_slice(&self.y.nodes, &self.y.weights, row, y);
            }
            barycentric_eval_slice(&self.x.nodes, &self.x.weights, &vals[..n], x)
        } else {
            let mut vals = vec![0.0_f64; n];
            for (k, row) in self.values.iter().enumerate() {
                vals[k] = barycentric_eval_slice(&self.y.nodes, &self.y.weights, row, y);
            }
            barycentric_eval_slice(&self.x.nodes, &self.x.weights, &vals, x)
        }
    }
    pub fn eval_clenshaw<T: Real>(&self, x: T, y: T) -> T {
        if !x.val().is_finite() || !y.val().is_finite() {
            return T::from_f64(f64::NAN);
        }
        if !self.valid_collapsed_axes() {
            return T::from_f64(f64::NAN);
        }
        let coordinate = |v: T, a: f64, b: f64, constant: bool| {
            if constant || a == b {
                T::zero()
            } else {
                (v - T::from_f64(a)) / T::from_f64(b - a) * T::from_f64(2.0) - T::one()
            }
        };
        let uy = coordinate(y, self.y.a, self.y.b, self.coeffs[0].len() == 1);
        let ux = coordinate(x, self.x.a, self.x.b, self.coeffs.len() == 1);
        let two_uy = T::from_f64(2.) * uy;
        let two_ux = T::from_f64(2.) * ux;
        let eval_row = |row: &[f64]| {
            let mut row_b1 = T::zero();
            let mut row_b2 = T::zero();
            for l in (1..row.len()).rev() {
                let row_b0 = two_uy * row_b1 - row_b2 + T::from_f64(row[l]);
                row_b2 = row_b1;
                row_b1 = row_b0;
            }
            uy * row_b1 - row_b2 + T::from_f64(row[0])
        };
        let mut outer_b1 = T::zero();
        let mut outer_b2 = T::zero();
        for k in (1..self.coeffs.len()).rev() {
            let row = &self.coeffs[k];
            let row_value = eval_row(row);
            let outer_b0 = two_ux * outer_b1 - outer_b2 + row_value;
            outer_b2 = outer_b1;
            outer_b1 = outer_b0;
        }
        let row0 = eval_row(&self.coeffs[0]);
        ux * outer_b1 - outer_b2 + row0
    }
}

fn lobatto_node(a: f64, b: f64, n: usize, j: usize) -> f64 {
    match j {
        _ if n == 0 => a + 0.5 * (b - a),
        0 => b,
        _ if j == n => a,
        _ => a + 0.5 * (b - a) * (1.0 + (std::f64::consts::PI * j as f64 / n as f64).cos()),
    }
}

const MAX_TENSOR_DEGREE: usize = 256;

/// Reuse one cosine table across all lines of a tensor axis. Keep the
/// unbounded legacy 2D API linear in memory for a single long axis.
fn tensor_cosines(n: usize) -> Vec<f64> {
    if n == 0 || n > MAX_TENSOR_DEGREE {
        return Vec::new();
    }
    (0..=n)
        .flat_map(|k| {
            (0..=n).map(move |j| (std::f64::consts::PI * (j * k) as f64 / n as f64).cos())
        })
        .collect()
}

/// DCT-I of one Lobatto line. The scalar constructor and tensor constructors
/// retain their original angle and endpoint reduction orders.
fn lobatto_coefficients(get: impl Fn(usize) -> f64, out: &mut [f64], tensor: Option<&[f64]>) {
    let n = out.len() - 1;
    let first = get(0);
    if (1..=n).all(|j| get(j) == first) {
        out.fill(0.0);
        out[0] = first;
        return;
    }
    let peak = (0..=n).map(|j| get(j).abs()).fold(0.0, f64::max);
    let scale = if peak > f64::MAX / (2.0 * n as f64) || peak.is_subnormal() {
        peak
    } else {
        1.0
    };
    for (k, coeff) in out.iter_mut().enumerate() {
        let sum = (0..=n)
            .map(|j| {
                let w = if j == 0 || j == n { 0.5 } else { 1.0 };
                let cos = match tensor {
                    Some(table) if !table.is_empty() => table[k * (n + 1) + j],
                    Some(_) => (std::f64::consts::PI * (j * k) as f64 / n as f64).cos(),
                    None => (std::f64::consts::PI * j as f64 * k as f64 / n as f64).cos(),
                };
                w * (get(j) / scale) * cos
            })
            .sum::<f64>();
        let weight = if k == 0 || k == n { 1.0 } else { 2.0 };
        *coeff = if tensor.is_some() {
            sum * weight / n as f64
        } else {
            (weight / n as f64) * sum
        } * scale;
    }
}

/// Physical coordinate derivatives, in the tensor's [x, z, y] order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chebyshev3DValueGradient {
    pub value: f64,
    pub gradient: [f64; 3],
}

/// Full spatial jet in [x, z, y]; Hessian order [xx, xz, xy, zz, zy, yy].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChebyshevJet3D {
    pub value: f64,
    pub gradient: [f64; 3],
    pub hessian_upper: [f64; 6],
}

/// Third spatial jet; symmetric entries use xx,xz,xy,zz,zy,yy and
/// xxx,xxz,xxy,xzz,xzy,xyy,zzz,zzy,zyy,yyy order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChebyshevJet3DOrder3 {
    pub value: f64,
    pub gradient: [f64; 3],
    pub hessian_upper: [f64; 6],
    pub third_upper: [f64; 10],
}

const JET3_MULTI: [[usize; 3]; 20] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
    [3, 0, 0],
    [2, 1, 0],
    [2, 0, 1],
    [1, 2, 0],
    [1, 1, 1],
    [1, 0, 2],
    [0, 3, 0],
    [0, 2, 1],
    [0, 1, 2],
    [0, 0, 3],
];
const JET3_LOWER: [[usize; 20]; 3] = {
    let mut out = [[0; 20]; 3];
    let mut d = 0;
    while d < 3 {
        let mut i = 0;
        while i < 20 {
            if JET3_MULTI[i][d] > 0 {
                let mut a = JET3_MULTI[i];
                a[d] -= 1;
                let mut j = 0;
                while j < i {
                    if a[0] == JET3_MULTI[j][0]
                        && a[1] == JET3_MULTI[j][1]
                        && a[2] == JET3_MULTI[j][2]
                    {
                        out[d][i] = j;
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        d += 1;
    }
    out
};
fn clenshaw_jet3(
    n: usize,
    u: f64,
    scale: f64,
    axis: usize,
    c: impl Fn(usize) -> [f64; 20],
) -> [f64; 20] {
    let mut b1 = [0.0; 20];
    let mut b2 = b1;
    for k in (0..=n).rev() {
        let mut b0 = c(k);
        let m = if k == 0 { 1.0 } else { 2.0 };
        for i in 0..20 {
            b0[i] += m * u * b1[i] - b2[i];
            if JET3_MULTI[i][axis] != 0 {
                b0[i] += (m * JET3_MULTI[i][axis] as f64 * b1[JET3_LOWER[axis][i]]) * scale;
            }
        }
        b2 = b1;
        b1 = b0;
    }
    b1
}

fn clenshaw_jet(
    degree: usize,
    u: f64,
    scale: f64,
    axis: usize,
    coefficient: impl Fn(usize) -> ChebyshevJet3D,
) -> ChebyshevJet3D {
    let mut b1 = ChebyshevJet3D::default();
    let mut b2 = b1;
    for k in (0..=degree).rev() {
        let c = coefficient(k);
        let m = if k == 0 { 1.0 } else { 2.0 };
        let mut b0 = ChebyshevJet3D {
            value: m * u * b1.value - b2.value + c.value,
            gradient: std::array::from_fn(|d| {
                m * u * b1.gradient[d] - b2.gradient[d] + c.gradient[d]
            }),
            hessian_upper: std::array::from_fn(|d| {
                m * u * b1.hessian_upper[d] - b2.hessian_upper[d] + c.hessian_upper[d]
            }),
        };
        b0.gradient[axis] += m * scale * b1.value;
        for (h, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
            .into_iter()
            .enumerate()
        {
            if i == axis {
                b0.hessian_upper[h] += m * scale * b1.gradient[j];
            }
            if j == axis {
                b0.hessian_upper[h] += m * scale * b1.gradient[i];
            }
        }
        b2 = b1;
        b1 = b0;
    }
    b1
}

// Full-weight Clenshaw, carrying inner-contraction derivatives without buffers.
fn clenshaw_gradient(
    degree: usize,
    u: f64,
    scale: f64,
    axis: usize,
    coefficient: impl Fn(usize) -> Chebyshev3DValueGradient,
) -> Chebyshev3DValueGradient {
    let mut b1 = Chebyshev3DValueGradient::default();
    let mut b2 = b1;
    for k in (0..=degree).rev() {
        let c = coefficient(k);
        let multiplier = if k == 0 { 1.0 } else { 2.0 };
        let mut b0 = Chebyshev3DValueGradient {
            value: multiplier * u * b1.value - b2.value + c.value,
            gradient: std::array::from_fn(|d| {
                multiplier * u * b1.gradient[d] - b2.gradient[d] + c.gradient[d]
            }),
        };
        b0.gradient[axis] += multiplier * scale * b1.value;
        b2 = b1;
        b1 = b0;
    }
    b1
}

/// Dense Lobatto tensor, with y contiguous, then z, then x.
/// Construction costs O(M (nx+nz+ny)); evaluation costs O(M).
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTensor3D {
    degrees: [usize; 3],
    bounds: [(f64, f64); 3],
    coefficients: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chebyshev3DEval {
    pub value: f64,
    pub dv_dx: f64,
    pub d2v_dx2: f64,
    pub dv_dz: f64,
    pub dv_dy: f64,
    pub d2v_dxz: f64,
    pub d2v_dxy: f64,
}

impl ChebyshevTensor3D {
    fn shape(degrees: [usize; 3], bounds: [(f64, f64); 3]) -> Result<usize, &'static str> {
        let mut size = 1usize;
        for (n, (a, b)) in degrees.into_iter().zip(bounds) {
            if !a.is_finite()
                || !b.is_finite()
                || !(b - a).is_finite()
                || a > b
                || (n != 0
                    && (a == b || !((2.0 / (b - a)) * (n as f64).powi(2)).powi(2).is_finite()))
            {
                return Err("invalid Chebyshev axis (collapsed axes require degree zero)");
            }
            size = size
                .checked_mul(n.checked_add(1).ok_or("degree overflow")?)
                .ok_or("tensor size overflow")?;
        }
        // Bound both storage and the direct separable transform's work.
        if size > 1_000_000 || degrees.iter().any(|n| *n > MAX_TENSOR_DEGREE) {
            return Err("Chebyshev tensor exceeds size/degree limit");
        }
        for (n, (a, b)) in degrees.into_iter().zip(bounds) {
            let mut last = b;
            for j in 1..=n {
                let node = lobatto_node(a, b, n, j);
                if node >= last {
                    return Err("Chebyshev axis has coincident nodes");
                }
                last = node;
            }
        }
        Ok(size)
    }

    pub fn nodes(
        nx: usize,
        nz: usize,
        ny: usize,
        bounds: [(f64, f64); 3],
    ) -> Result<[Vec<f64>; 3], &'static str> {
        let degrees = [nx, nz, ny];
        Self::shape(degrees, bounds)?;
        Ok(std::array::from_fn(|d| {
            let (a, b) = bounds[d];
            let n = degrees[d];
            (0..=n).map(|j| lobatto_node(a, b, n, j)).collect()
        }))
    }

    pub fn from_values(
        nx: usize,
        nz: usize,
        ny: usize,
        bounds: [(f64, f64); 3],
        values: Vec<f64>,
    ) -> Result<Self, &'static str> {
        let degrees = [nx, nz, ny];
        let size = Self::shape(degrees, bounds)?;
        if values.len() != size || values.iter().any(|v| !v.is_finite()) {
            return Err("invalid Chebyshev values");
        }
        let mut coefficients = values;
        let lengths = [nx + 1, nz + 1, ny + 1];
        let mut line = [0.0; MAX_TENSOR_DEGREE + 1];
        for axis in 0..3 {
            let n = degrees[axis];
            if n == 0 {
                continue;
            }
            let stride = lengths[axis + 1..].iter().product::<usize>();
            let block = stride * (n + 1);
            let table = tensor_cosines(n);
            for base in (0..size).step_by(block) {
                for offset in 0..stride {
                    let index = |j| base + offset + j * stride;
                    lobatto_coefficients(|j| coefficients[index(j)], &mut line[..=n], Some(&table));
                    for (k, &v) in line[..=n].iter().enumerate() {
                        coefficients[index(k)] = v;
                    }
                }
            }
        }
        if coefficients.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite Chebyshev coefficients");
        }
        Ok(Self {
            degrees,
            bounds,
            coefficients,
        })
    }

    pub fn fit(
        nx: usize,
        nz: usize,
        ny: usize,
        bounds: [(f64, f64); 3],
        mut f: impl FnMut(f64, f64, f64) -> f64,
    ) -> Result<Self, &'static str> {
        let nodes = Self::nodes(nx, nz, ny, bounds)?;
        let mut values = Vec::with_capacity(nodes.iter().map(Vec::len).product());
        for &x in &nodes[0] {
            for &z in &nodes[1] {
                for &y in &nodes[2] {
                    values.push(f(x, z, y));
                }
            }
        }
        Self::from_values(nx, nz, ny, bounds, values)
    }

    pub fn bounds(&self) -> [(f64, f64); 3] {
        self.bounds
    }
    pub fn degrees(&self) -> [usize; 3] {
        self.degrees
    }
    pub fn coefficient_count(&self) -> usize {
        self.coefficients.len()
    }
    pub fn contains(&self, x: f64, z: f64, y: f64) -> bool {
        [x, z, y]
            .into_iter()
            .zip(self.bounds)
            .all(|(v, (a, b))| v.is_finite() && v >= a && v <= b)
    }

    #[inline]
    fn coordinates(&self, point: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let mut u = [0.0; 3];
        let mut scale = [0.0; 3];
        for d in 0..3 {
            if self.degrees[d] > 0 {
                let (a, b) = self.bounds[d];
                scale[d] = 2.0 / (b - a);
                u[d] = 2.0 * ((point[d] - a) / (b - a)) - 1.0;
            }
        }
        (u, scale)
    }

    /// Out-of-domain coordinates return NaN, never extrapolate.
    pub fn eval(&self, x: f64, z: f64, y: f64) -> f64 {
        self.eval_with_derivatives(x, z, y).value
    }

    /// Full-coefficient nested Clenshaw: O(coefficients), scalar scratch, no allocations.
    /// Degree-zero axes are constant; invalid/out-of-domain queries return NaN.
    pub fn eval_value_clenshaw(&self, x: f64, z: f64, y: f64) -> f64 {
        if !self.contains(x, z, y) {
            return f64::NAN;
        }
        let (u, _) = self.coordinates([x, z, y]);
        let [nx, nz, ny] = self.degrees;
        let row = |i: usize, j: usize| {
            let offset = (i * (nz + 1) + j) * (ny + 1);
            let (mut b1, mut b2) = (0.0, 0.0);
            for k in (1..=ny).rev() {
                let b0 = 2.0 * u[2] * b1 - b2 + self.coefficients[offset + k];
                b2 = b1;
                b1 = b0;
            }
            u[2] * b1 - b2 + self.coefficients[offset]
        };
        let plane = |i: usize| {
            let (mut b1, mut b2) = (0.0, 0.0);
            for j in (1..=nz).rev() {
                let b0 = 2.0 * u[1] * b1 - b2 + row(i, j);
                b2 = b1;
                b1 = b0;
            }
            u[1] * b1 - b2 + row(i, 0)
        };
        let (mut b1, mut b2) = (0.0, 0.0);
        for i in (1..=nx).rev() {
            let b0 = 2.0 * u[0] * b1 - b2 + plane(i);
            b2 = b1;
            b1 = b0;
        }
        u[0] * b1 - b2 + plane(0)
    }

    /// Full-coefficient value and physical gradient, with constant scratch at every admitted degree.
    pub fn eval_clenshaw(&self, x: [f64; 3]) -> Chebyshev3DValueGradient {
        if !self.contains(x[0], x[1], x[2]) {
            return Chebyshev3DValueGradient {
                value: f64::NAN,
                gradient: [f64::NAN; 3],
            };
        }
        let (u, scale) = self.coordinates(x);
        let [nx, nz, ny] = self.degrees;
        clenshaw_gradient(nx, u[0], scale[0], 0, |i| {
            clenshaw_gradient(nz, u[1], scale[1], 1, |j| {
                clenshaw_gradient(ny, u[2], scale[2], 2, |k| Chebyshev3DValueGradient {
                    value: self.coefficients[(i * (nz + 1) + j) * (ny + 1) + k],
                    gradient: [0.0; 3],
                })
            })
        })
    }

    /// Nested constant-stack-space Clenshaw, including all six physical-axis second derivatives.
    pub fn eval_jet_clenshaw(&self, coordinates: [f64; 3]) -> ChebyshevJet3D {
        if !self.contains(coordinates[0], coordinates[1], coordinates[2]) {
            return ChebyshevJet3D {
                value: f64::NAN,
                gradient: [f64::NAN; 3],
                hessian_upper: [f64::NAN; 6],
            };
        }
        let (u, scale) = self.coordinates(coordinates);
        let [nx, nz, ny] = self.degrees;
        clenshaw_jet(nx, u[0], scale[0], 0, |i| {
            clenshaw_jet(nz, u[1], scale[1], 1, |j| {
                clenshaw_jet(ny, u[2], scale[2], 2, |k| ChebyshevJet3D {
                    value: self.coefficients[(i * (nz + 1) + j) * (ny + 1) + k],
                    ..Default::default()
                })
            })
        })
    }

    /// Full-weight nested Clenshaw with twenty channels and no query allocations.
    pub fn eval_jet3_clenshaw(&self, coordinates: [f64; 3]) -> ChebyshevJet3DOrder3 {
        let v = if !self.contains(coordinates[0], coordinates[1], coordinates[2]) {
            [f64::NAN; 20]
        } else {
            let (u, scale) = self.coordinates(coordinates);
            let [nx, nz, ny] = self.degrees;
            clenshaw_jet3(nx, u[0], scale[0], 0, |i| {
                clenshaw_jet3(nz, u[1], scale[1], 1, |j| {
                    clenshaw_jet3(ny, u[2], scale[2], 2, |k| {
                        let mut c = [0.0; 20];
                        c[0] = self.coefficients[(i * (nz + 1) + j) * (ny + 1) + k];
                        c
                    })
                })
            })
        };
        ChebyshevJet3DOrder3 {
            value: v[0],
            gradient: std::array::from_fn(|i| v[1 + i]),
            hessian_upper: std::array::from_fn(|i| v[4 + i]),
            third_upper: std::array::from_fn(|i| v[10 + i]),
        }
    }

    /// Degree-zero axes have zero interpolation derivatives, not inferred model Greeks.
    pub fn eval_with_derivatives(&self, x: f64, z: f64, y: f64) -> Chebyshev3DEval {
        if !self.contains(x, z, y) {
            return Chebyshev3DEval {
                value: f64::NAN,
                dv_dx: f64::NAN,
                d2v_dx2: f64::NAN,
                dv_dz: f64::NAN,
                dv_dy: f64::NAN,
                d2v_dxz: f64::NAN,
                d2v_dxy: f64::NAN,
            };
        }
        let coords = [x, z, y];
        let basis: [Vec<[f64; 3]>; 3] = std::array::from_fn(|axis| {
            let n = self.degrees[axis];
            let mut t = vec![[1.0, 0.0, 0.0]; n + 1];
            if n == 0 {
                return t;
            }
            let (a, b) = self.bounds[axis];
            let scale = 2.0 / (b - a);
            let u = 2.0 * ((coords[axis] - a) / (b - a)) - 1.0;
            t[1] = [u, scale, 0.0];
            for k in 2..=n {
                t[k] = [
                    2.0 * u * t[k - 1][0] - t[k - 2][0],
                    2.0 * scale * t[k - 1][0] + 2.0 * u * t[k - 1][1] - t[k - 2][1],
                    4.0 * scale * t[k - 1][1] + 2.0 * u * t[k - 1][2] - t[k - 2][2],
                ];
            }
            t
        });
        let mut result = Chebyshev3DEval::default();
        let mut index = 0;
        for a in &basis[0] {
            for b in &basis[1] {
                for c in &basis[2] {
                    let w = self.coefficients[index];
                    index += 1;
                    result.value += w * a[0] * b[0] * c[0];
                    result.dv_dx += w * a[1] * b[0] * c[0];
                    result.d2v_dx2 += w * a[2] * b[0] * c[0];
                    result.dv_dz += w * a[0] * b[1] * c[0];
                    result.dv_dy += w * a[0] * b[0] * c[1];
                    result.d2v_dxz += w * a[1] * b[1] * c[0];
                    result.d2v_dxy += w * a[1] * b[0] * c[1];
                }
            }
        }
        result
    }
}

#[inline]
fn barycentric_eval_slice(nodes: &[f64], weights: &[f64], values: &[f64], u: f64) -> f64 {
    if nodes.len() == 1 && u.is_finite() {
        return values[0];
    }
    // Use exact hits and scale the nearest distance before division.
    let mut distance = f64::INFINITY;
    let mut peak = 0.0_f64;
    for (j, &node) in nodes.iter().enumerate() {
        if u == node {
            return values[j];
        }
        distance = distance.min((u - node).abs());
        peak = peak.max(values[j].abs());
    }
    let scale = if peak > f64::MAX / nodes.len() as f64 || peak.is_subnormal() {
        peak
    } else {
        1.0
    };
    let mut num = 0.0;
    let mut den = 0.0;
    for j in 0..nodes.len() {
        let q = weights[j] * (distance / (u - nodes[j]));
        num += q * (values[j] / scale);
        den += q;
    }
    (num / den) * scale
}
#[derive(Clone, Debug, PartialEq)]
pub struct DimMvaReport {
    pub times: Vec<f64>,
    pub eim_profile: Vec<f64>,
    pub pfe_im_95: Vec<f64>,
    pub mva: f64,
}
fn simulate_hw1f_short_rate_paths(
    model: &HullWhite1F<f64>,
    curve: &FlatForwardCurve<f64>,
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut states = vec![vec![0.; n_paths]; times.len()];
    let rng = ql_mc::PhiloxRng::new(seed);
    let step_terms = crate::cube::hw_step_terms(model, curve, times);
    for pid in 0..n_paths.div_ceil(2) {
        let mut x = [0.0; 2];
        for (k, &(e, sigma_std, alpha)) in step_terms.iter().enumerate() {
            let normal = rng.normal4(pid as u64, k as u32)[0];
            let row = &mut states[k];
            for (lane, x_state) in x.iter_mut().enumerate() {
                let p = 2 * pid + lane;
                if p >= n_paths {
                    continue;
                }
                let sign = if lane == 0 { 1. } else { -1. };
                *x_state = e * *x_state + sigma_std * (normal * sign);
                row[p] = alpha + *x_state;
            }
        }
    }
    states
}
fn swap_rate_sensitivity_dual(
    model: &HullWhite1F<f64>,
    curve: &FlatForwardCurve<f64>,
    swap: &NettingSetSwap,
    t: f64,
    r: f64,
) -> f64 {
    let md = HullWhite1F {
        a: ql_ad::Dual::<1>::from_value(model.a),
        sigma: ql_ad::Dual::<1>::from_value(model.sigma),
    };
    let cd = FlatForwardCurve::new(
        curve.reference_date,
        ql_ad::Dual::<1>::from_value(curve.rate),
    );
    let rd = ql_ad::Dual::<1>::variable(r, 0);
    swap.npv_at(&md, &cd, t, rd).d[0] * 1e-4
}

fn swap_rate_sensitivity_fast(
    model: &HullWhite1F<f64>,
    curve: &FlatForwardCurve<f64>,
    swap: &NettingSetSwap,
    t: f64,
    r: f64,
) -> f64 {
    // Differentiate the affine Hull--White bond representation analytically.
    let mut fixed_dv = 0.0;
    let mut floating_dv = 0.0;
    let mut last = None;
    for (i, &tm) in swap.payment_times.iter().enumerate() {
        if tm > t {
            let p = model.zcb_price(curve, t, tm, r);
            let b = model.b_factor(t, tm);
            let accrual = swap.accruals.get(i).copied().unwrap_or(1.0);
            fixed_dv += swap.fixed_rate * accrual * b * p;
            last = Some((b, p));
        }
    }
    if let Some((b, p)) = last {
        floating_dv = b * p;
    }
    let sign = if swap.is_payer { 1.0 } else { -1.0 };
    // A payer swap has NPV = (1 - P_last) - fixed_leg.  Since
    // dP/dr = -B P, both -P_last and -fixed_leg contribute positively to
    // the short-rate derivative; the receiver simply reverses the sign.
    sign * swap.notional * (floating_dv + fixed_dv) * 1e-4
}
/// Closed form of the one-bucket aggregation used by the DIM routines.
///
/// The interpolation profiles supplied here represent sensitivities to one
/// common pillar/factor.  Net those sensitivities *before* applying the SIMM
/// concentration multiplier and squaring; treating each trade as an
/// independent factor would incorrectly remove portfolio netting.  Keeping
/// this explicit one-factor aggregation also makes the convention clear to
/// callers that build profiles from several trades.
fn simm_from_iter<I>(sensitivities: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let net: f64 = sensitivities.into_iter().sum();
    let concentration = (net.abs() / 1e6).sqrt().max(1.0);
    (net * 50.0 * concentration).abs()
}
fn report_from_sens(
    times: &[f64],
    curve: &FlatForwardCurve<f64>,
    profiles: &[Vec<f64>],
    spread: f64,
) -> DimMvaReport {
    let mut eim = Vec::with_capacity(profiles.len());
    let mut pfe = Vec::with_capacity(profiles.len());
    let mut a = Vec::new();
    for v in profiles {
        if v.is_empty() {
            eim.push(0.0);
            pfe.push(0.0);
            continue;
        }
        a.clear();
        a.extend_from_slice(v);
        a.sort_by(f64::total_cmp);
        eim.push(crate::metrics::exposure_mean(&a));
        let i = (0.95 * a.len().saturating_sub(1) as f64).round() as usize;
        pfe.push(a[i.min(a.len().saturating_sub(1))]);
    }
    let mut mva = 0.;
    for k in 0..times.len() {
        let prev = if k == 0 { 0. } else { times[k - 1] };
        mva += spread * curve.discount_factor(times[k]) * eim[k] * (times[k] - prev);
    }
    DimMvaReport {
        times: times.to_vec(),
        eim_profile: eim,
        pfe_im_95: pfe,
        mva,
    }
}
#[allow(clippy::too_many_arguments)]
pub fn compute_bruteforce_dim_and_mva(
    model: &HullWhite1F<f64>,
    curve: &FlatForwardCurve<f64>,
    swaps: &[NettingSetSwap],
    times: &[f64],
    n_paths: usize,
    _degree: usize,
    spread: f64,
    seed: u64,
) -> DimMvaReport {
    let pairs = crate::cube::OffsetPairs::swaps(swaps);
    let states = simulate_hw1f_short_rate_paths(model, curve, times, n_paths, seed);
    let mut prof = vec![vec![0.; n_paths]; times.len()];
    for k in 0..times.len() {
        for p in 0..n_paths {
            prof[k][p] = simm_from_iter(
                swaps
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| pairs.keep(*i))
                    .map(|(_, s)| {
                        swap_rate_sensitivity_dual(model, curve, s, times[k], states[k][p])
                    }),
            );
        }
    }
    report_from_sens(times, curve, &prof, spread)
}
#[allow(clippy::too_many_arguments)]
pub fn compute_chebyshev_dim_and_mva(
    model: &HullWhite1F<f64>,
    curve: &FlatForwardCurve<f64>,
    swaps: &[NettingSetSwap],
    times: &[f64],
    n_paths: usize,
    degree: usize,
    spread: f64,
    seed: u64,
) -> DimMvaReport {
    let pairs = crate::cube::OffsetPairs::swaps(swaps);
    let states = simulate_hw1f_short_rate_paths(model, curve, times, n_paths, seed);
    let mut prof = vec![vec![0.; n_paths]; times.len()];
    for k in 0..times.len() {
        let rmin = states[k].iter().copied().fold(f64::INFINITY, f64::min);
        let mut rmax = states[k].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut rmin = rmin;
        if rmax > rmin && rmax - rmin < 1e-12 {
            rmin -= 1e-6;
            rmax += 1e-6;
        }
        // The SIMM input is a single common pillar.  Interpolate the already
        // netted sensitivity once rather than constructing one interpolant
        // per swap and summing those evaluations on every path.
        let interp = ChebyshevInterpolant1D::from_fn(rmin, rmax, degree, |r| {
            swaps
                .iter()
                .enumerate()
                .filter(|(i, _)| pairs.keep(*i))
                .map(|(_, s)| swap_rate_sensitivity_fast(model, curve, s, times[k], r))
                .sum::<f64>()
        });
        for p in 0..n_paths {
            prof[k][p] = simm_from_iter(std::iter::once(interp.eval_barycentric(states[k][p])));
        }
    }
    report_from_sens(times, curve, &prof, spread)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceSheetXvaDiagnosticsV16<T: Real> {
    pub report: AlbaneseCrepeyZeronBalanceSheetXvaReport<T>,
    pub non_differentiable: bool,
}

/// Checked legacy quadrature model; zero IM selects a finite norm subgradient.
#[inline]
pub fn try_evaluate_albanese_crepey_zeron_balance_sheet_xva<T: Real>(
    s: &AlbaneseCrepeyZeronBalanceSheetXvaSpec<T>,
) -> Result<BalanceSheetXvaDiagnosticsV16<T>, crate::SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use crate::SaCvaErrorV16 as E;
        let values = [
            s.maturity,
            s.risk_free_rate,
            s.cpty_hazard_rate,
            s.cpty_recovery,
            s.bank_hazard_rate,
            s.bank_recovery,
            s.bank_liquidity_basis,
            s.im_funding_spread,
            s.shareholder_hurdle_rate,
            s.base_unmargined_epe,
            s.base_ene,
            s.simm_delta_weight,
            s.simm_vega_weight,
            s.simm_delta_vega_corr,
            s.regulatory_capital_ratio,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err(E::NonFinite("balance-sheet input".into()));
        }
        if s.maturity.val() <= 0.0
            || s.simm_delta_vega_corr.val().abs() > 1.0
            || [
                s.cpty_hazard_rate,
                s.bank_hazard_rate,
                s.base_unmargined_epe,
                s.simm_delta_weight,
                s.simm_vega_weight,
                s.regulatory_capital_ratio,
            ]
            .iter()
            .any(|x| x.val() < 0.0)
            || [s.cpty_recovery, s.bank_recovery]
                .iter()
                .any(|x| !(0.0..=1.0).contains(&x.val()))
        {
            return Err(E::InvalidParameter("balance-sheet domain".into()));
        }
        let report = evaluate_albanese_crepey_zeron_balance_sheet_xva(s);
        let outputs = [
            report.chebyshev_expected_initial_margin_t0,
            report.chebyshev_peak_initial_margin,
            report.ftd_cva,
            report.ftd_dva,
            report.naive_fva,
            report.shareholder_fva_capital_deducted,
            report.mva_chebyshev_simm,
            report.kva_retained_earnings,
            report.double_counting_overlap_eliminated,
            report.shareholder_funds_transfer_price_ava,
            report.balance_sheet_wealth_transfer_to_creditors,
        ];
        if outputs.iter().any(|x| !x.all_lanes_finite()) {
            return Err(E::Numerical("balance-sheet output".into()));
        }
        let non_differentiable = report.chebyshev_expected_initial_margin_t0.val() == 0.0
            || report.chebyshev_peak_initial_margin.val() == 0.0;
        Ok(BalanceSheetXvaDiagnosticsV16 {
            report,
            non_differentiable,
        })
    })
}
