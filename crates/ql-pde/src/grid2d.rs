use crate::PdeError;
use ql_ad::Real;
use std::alloc::Layout;

// Check both allocations before constructing an individual mesh axis.
pub(crate) fn checked_grid_size(nt: usize, nx: usize, ny: usize) -> Result<usize, PdeError> {
    let size = nx.checked_mul(ny).ok_or(PdeError::InvalidGrid)?;
    Layout::array::<f64>(size).map_err(|_| PdeError::InvalidGrid)?;
    Layout::array::<(f64, f64, bool)>(nt).map_err(|_| PdeError::InvalidGrid)?;
    Ok(size)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinhGrid1D {
    pub nodes: Vec<f64>,
    pub first_minus: Vec<f64>,
    pub first_zero: Vec<f64>,
    pub first_plus: Vec<f64>,
    pub second_minus: Vec<f64>,
    pub second_zero: Vec<f64>,
    pub second_plus: Vec<f64>,
}
impl SinhGrid1D {
    pub fn new(n: usize, min: f64, max: f64, focus: f64, c: f64) -> Self {
        Self::from_nodes(Self::mesh(n, min, max, focus, c))
    }

    pub(crate) fn mesh(n: usize, min: f64, max: f64, focus: f64, c: f64) -> Vec<f64> {
        let n = n.max(3);
        let c = c.abs();
        let coordinate = |x: f64| {
            let d = x - focus;
            let ratio = d / c;
            if ratio.is_infinite() {
                (d.abs().ln() + std::f64::consts::LN_2 - c.ln()).copysign(d)
            } else {
                ratio.asinh()
            }
        };
        let lo = coordinate(min);
        let hi = coordinate(max);
        let mut nodes = Vec::with_capacity(n);
        nodes.push(min);
        for i in 1..n - 1 {
            let z = lo + (hi - lo) * i as f64 / (n - 1) as f64;
            let node = if (hi - lo).abs() < f64::MIN_POSITIVE {
                // In the linear limit even the transformed spacing can vanish.
                let w = i as f64 / (n - 1) as f64;
                (1. - w) * min + w * max
            } else if z.abs() > 709. {
                let offset = (z.abs() + c.ln() - std::f64::consts::LN_2).exp();
                focus + offset.copysign(z)
            } else {
                focus + c * z.sinh()
            };
            nodes.push(node);
        }
        nodes.push(max);
        nodes
    }

    pub(crate) fn from_nodes(nodes: Vec<f64>) -> Self {
        let n = nodes.len();
        let mut x = Self {
            nodes,
            first_minus: vec![0.; n],
            first_zero: vec![0.; n],
            first_plus: vec![0.; n],
            second_minus: vec![0.; n],
            second_zero: vec![0.; n],
            second_plus: vec![0.; n],
        };
        for i in 1..n - 1 {
            let hm = x.nodes[i] - x.nodes[i - 1];
            let hp = x.nodes[i + 1] - x.nodes[i];
            let dm = hm * (hm + hp);
            let d0 = hm * hp;
            let dp = hp * (hm + hp);
            if dm.is_normal() && d0.is_normal() && dp.is_normal() {
                x.first_minus[i] = -hp / dm;
                x.first_zero[i] = (hp - hm) / d0;
                x.first_plus[i] = hm / dp;
                x.second_minus[i] = 2. / dm;
                x.second_zero[i] = -2. / d0;
                x.second_plus[i] = 2. / dp;
            } else {
                // Divide once per derivative, keeping the step ratios bounded.
                let h = hp.max(hm);
                let sum = hm / h + hp / h;
                x.first_minus[i] = -(hp / h) / sum / hm;
                x.first_zero[i] = ((hp - hm) / h) / hp.min(hm);
                x.first_plus[i] = (hm / h) / sum / hp;
                x.second_minus[i] = (2. / sum) / h / hm;
                x.second_zero[i] = (-2. / h) / hp.min(hm);
                x.second_plus[i] = (2. / sum) / h / hp;
            }
        }
        x
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct HestonGrid2D {
    pub x: SinhGrid1D,
    pub v: SinhGrid1D,
}
impl HestonGrid2D {
    pub fn new(nx: usize, nv: usize, spot: f64, v0: f64) -> Self {
        Self::new_centered(nx, nv, spot.ln(), v0)
    }
    pub fn new_centered(nx: usize, nv: usize, center_x: f64, v0: f64) -> Self {
        Self::bounded(nx, nv, center_x, v0, center_x - 3., center_x + 3.)
    }

    pub(crate) fn bounded(
        nx: usize,
        nv: usize,
        center_x: f64,
        v0: f64,
        low: f64,
        high: f64,
    ) -> Self {
        let v_focus = if v0 > 0.1 { v0 } else { 0.04 };
        Self {
            x: SinhGrid1D::new(nx, low, high, center_x, 0.4),
            v: SinhGrid1D::new(nv, 0.0, (v_focus * 8.0).max(0.6), v_focus, 0.05),
        }
    }
}

// Match the first two moments wherever the central row is monotone.
// A drift-dominated cell uses the one-sided row with the same first moment.
pub(crate) fn monotone_rates<T: Real>(drift: T, diffusion: T, hm: T, hp: T) -> (T, T) {
    let lo = (diffusion - drift * hp) / (hm * (hm + hp));
    let hi = (diffusion + drift * hm) / (hp * (hm + hp));
    if lo.val() < 0. || hi.val() < 0. {
        (
            (-drift).max_val(T::zero()) / hm,
            drift.max_val(T::zero()) / hp,
        )
    } else {
        (lo, hi)
    }
}

// At the truncation boundary, allow variance to revert into the grid.
pub(crate) fn cir_rates<T: Real>(v: &[T], j: usize, kappa: T, theta: T, sigma: T) -> (T, T) {
    let drift = kappa * (theta - v[j]);
    if j == 0 {
        return (T::zero(), drift / (v[1] - v[0]));
    }
    let hm = v[j] - v[j - 1];
    if j + 1 == v.len() {
        return ((-drift).max_val(T::zero()) / hm, T::zero());
    }
    monotone_rates(drift, sigma * sigma * v[j], hm, v[j + 1] - v[j])
}
