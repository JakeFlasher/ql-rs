use crate::Real;
use nalgebra::{DMatrix, DVector, LU};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct MotSuperReplicationIftSpec<T: Real = f64> {
    pub support_grid: Vec<T>,
    pub marginal_t1_probs: Vec<T>,
    pub marginal_t2_probs: Vec<T>,
    pub forward_start_strike: T,
    pub entropic_regularization_eps: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MotSuperReplicationIftReport<T: Real = f64> {
    pub super_replication_upper_bound: T,
    pub sub_replication_lower_bound: T,
    pub entropic_mot_price: T,
    pub dual_static_potentials_u: Vec<T>,
    pub dual_static_potentials_v: Vec<T>,
    pub martingale_delta_hedge_h: Vec<T>,
    pub martingale_constraint_max_error: T,
    pub model_free_bound_width: T,
}

#[inline]
fn refresh_logk<T: Real>(
    logk: &mut [T],
    cost: &[T],
    support_grid: &[T],
    potentials: [&[T]; 3],
    sigma: T,
    eps: T,
) {
    let [ut, vt, ht] = potentials;
    let m = ut.len();
    for i in 0..m {
        let s_i = support_grid[i];
        let ut_i = ut[i];
        let ht_i = ht[i];
        let row = i * m;
        for j in 0..m {
            let ij = row + j;
            logk[ij] = (sigma * cost[ij] - ut_i - vt[j] - ht_i * (support_grid[j] - s_i)) / eps;
            logk[ij] = logk[ij]
                .max_val(T::from_f64(-40.0))
                .min_val(T::from_f64(40.0));
        }
    }
}

pub fn solve_mot_super_replication_bounds_and_ift<T: Real>(
    s: &MotSuperReplicationIftSpec<T>,
) -> MotSuperReplicationIftReport<T> {
    let m = s
        .support_grid
        .len()
        .min(s.marginal_t1_probs.len())
        .min(s.marginal_t2_probs.len());
    if m == 0 {
        return MotSuperReplicationIftReport {
            super_replication_upper_bound: T::zero(),
            sub_replication_lower_bound: T::zero(),
            entropic_mot_price: T::zero(),
            dual_static_potentials_u: Vec::new(),
            dual_static_potentials_v: Vec::new(),
            martingale_delta_hedge_h: Vec::new(),
            martingale_constraint_max_error: T::zero(),
            model_free_bound_width: T::zero(),
        };
    }
    if s.support_grid[..m]
        .iter()
        .any(|value| !value.val().is_finite() || value.val() == 0.0)
        || s.marginal_t1_probs[..m]
            .iter()
            .chain(s.marginal_t2_probs[..m].iter())
            .any(|value| !value.val().is_finite())
    {
        return MotSuperReplicationIftReport {
            super_replication_upper_bound: T::zero(),
            sub_replication_lower_bound: T::zero(),
            entropic_mot_price: T::zero(),
            dual_static_potentials_u: vec![T::zero(); m],
            dual_static_potentials_v: vec![T::zero(); m],
            martingale_delta_hedge_h: vec![T::zero(); m],
            martingale_constraint_max_error: T::zero(),
            model_free_bound_width: T::zero(),
        };
    }
    let mut p1 = s.marginal_t1_probs[..m].to_vec();
    let mut p2 = s.marginal_t2_probs[..m].to_vec();
    let z1 = p1.iter().copied().fold(T::zero(), |a, b| a + b);
    let z2 = p2.iter().copied().fold(T::zero(), |a, b| a + b);
    let z1 = z1.max_val(T::from_f64(1e-14));
    let z2 = z2.max_val(T::from_f64(1e-14));
    for x in &mut p1 {
        *x /= z1;
    }
    for x in &mut p2 {
        *x /= z2;
    }
    let same_marginals = p1
        .iter()
        .zip(p2.iter())
        .all(|(a, b)| (*a - *b).abs().val() < 1e-12);

    let smooth_pos = |y: T| T::from_f64(0.5) * (y + (y * y + T::from_f64(1e-10)).sqrt());
    let mut cost = vec![T::zero(); m * m];
    for i in 0..m {
        let s_i = s.support_grid[i];
        let row = i * m;
        for j in 0..m {
            cost[row + j] = smooth_pos(s.support_grid[j] / s_i - s.forward_start_strike);
        }
    }
    if same_marginals {
        let mut price = T::zero();
        for i in 0..m {
            price += p1[i] * cost[i * m + i];
        }
        return MotSuperReplicationIftReport {
            super_replication_upper_bound: price,
            sub_replication_lower_bound: price,
            entropic_mot_price: price,
            dual_static_potentials_u: vec![price * T::from_f64(0.5); m],
            dual_static_potentials_v: vec![price * T::from_f64(0.5); m],
            martingale_delta_hedge_h: vec![T::zero(); m],
            martingale_constraint_max_error: T::zero(),
            model_free_bound_width: T::zero(),
        };
    }

    let eps = s.entropic_regularization_eps.max_val(T::from_f64(0.02));
    // A direction-specific EMOT solve.  Keep the entire Sinkhorn--Newton
    // program in `T`: when `T` is a Dual this preserves the tangent of every
    // iterate instead of seeding a primal-only f64 fixed point and attempting
    // to recover sensitivities with a handful of polishing sweeps.
    let run_direction = |sigma_dir: f64| -> (T, Vec<T>, Vec<T>, Vec<T>, T) {
        let mut ut = vec![T::zero(); m];
        let mut vt = vec![T::zero(); m];
        let mut ht = vec![T::zero(); m];
        let mut logk = vec![T::zero(); m * m];
        let sigma = T::from_f64(sigma_dir);
        for _ in 0..25 {
            refresh_logk(
                &mut logk,
                &cost,
                &s.support_grid,
                [&ut, &vt, &ht],
                sigma,
                eps,
            );
            for i in 0..m {
                let q = (0..m).fold(T::zero(), |a, j| a + p2[j] * logk[i * m + j].exp());
                ut[i] += eps * q.max_val(T::from_f64(1e-15)).ln();
            }
            refresh_logk(
                &mut logk,
                &cost,
                &s.support_grid,
                [&ut, &vt, &ht],
                sigma,
                eps,
            );
            for i in 1..m.saturating_sub(1) {
                let mut r = T::zero();
                let mut m2 = T::zero();
                for j in 0..m {
                    let pij = p1[i] * p2[j] * logk[i * m + j].exp();
                    let dz = s.support_grid[j] - s.support_grid[i];
                    r += pij * dz;
                    m2 += pij * dz * dz;
                }
                ht[i] += T::from_f64(0.7) * eps * r / (m2 + T::from_f64(1e-12));
            }
            refresh_logk(
                &mut logk,
                &cost,
                &s.support_grid,
                [&ut, &vt, &ht],
                sigma,
                eps,
            );
            for j in 0..m {
                let q = (0..m).fold(T::zero(), |a, i| a + p1[i] * logk[i * m + j].exp());
                vt[j] += eps * q.max_val(T::from_f64(1e-15)).ln();
            }
        }
        let mut price = T::zero();
        let mut maxerr = T::zero();
        for i in 0..m {
            let mut row_res = T::zero();
            for j in 0..m {
                let l = (sigma * cost[i * m + j]
                    - ut[i]
                    - vt[j]
                    - ht[i] * (s.support_grid[j] - s.support_grid[i]))
                    / eps;
                let pij = p1[i]
                    * p2[j]
                    * l.max_val(T::from_f64(-40.0))
                        .min_val(T::from_f64(40.0))
                        .exp();
                price += pij * cost[i * m + j];
                row_res += pij * (s.support_grid[j] - s.support_grid[i]);
            }
            if i > 0 && i + 1 < m {
                maxerr = maxerr.max_val(row_res.abs());
            }
        }
        (price, ut, vt, ht, maxerr)
    };
    let (super_price, su, sv, sh, super_err) = run_direction(1.0);
    let (sub_price, _, _, _, sub_err) = run_direction(-1.0);
    let (ref_price, _, _, _, _) = run_direction(0.0);
    let lower = sub_price.min_val(super_price).max_val(T::zero());
    let upper = super_price.max_val(sub_price);
    MotSuperReplicationIftReport {
        super_replication_upper_bound: upper,
        sub_replication_lower_bound: lower,
        entropic_mot_price: ref_price,
        dual_static_potentials_u: su,
        dual_static_potentials_v: sv,
        martingale_delta_hedge_h: sh,
        martingale_constraint_max_error: super_err.max_val(sub_err),
        model_free_bound_width: (upper - lower).max_val(T::zero()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdError {
    SingularJacobian,
    NonFiniteJacobian,
}
impl fmt::Display for AdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingularJacobian => f.write_str("singular IFT Jacobian"),
            Self::NonFiniteJacobian => f.write_str("non-finite IFT Jacobian"),
        }
    }
}
impl std::error::Error for AdError {}

/// Lift a converged scalar root into an AD scalar. The residual is evaluated once
/// at the converged root; `f_x` is the scalar derivative with respect to the root.
pub fn ift_lift_1d<T: Real, F: FnOnce(T) -> T>(x_star: f64, residual: F, f_x: T, f_xx: f64) -> T {
    // The compatibility API returns a primal constant when a lift is invalid.
    try_ift_lift_1d(x_star, residual, f_x, f_xx).unwrap_or_else(|_| T::from_f64(x_star))
}

/// Checked implicit lift. Rejects non-finite stored lanes and restores the active
/// tape checkpoint on error. Reverse scalars check primal storage, not adjoints.
pub fn try_ift_lift_1d<T: Real, F: FnOnce(T) -> T>(
    x_star: f64,
    residual: F,
    f_x: T,
    f_xx: f64,
) -> Result<T, AdError> {
    let saved = crate::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let result = (|| {
        let fx0 = f_x.val();
        if !x_star.is_finite() || !f_x.all_lanes_finite() || !f_xx.is_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        let slope_floor = f64::MIN_POSITIVE * 1.0_f64.max(x_star.abs());
        if fx0 == 0.0 || fx0.abs() <= slope_floor {
            return Err(AdError::SingularJacobian);
        }
        // Evaluate the residual once: repeated calls would duplicate tape graphs.
        let r_eval = residual(T::from_f64(x_star));
        if !r_eval.all_lanes_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        // Form the complete Newton jet before centering it.  In particular,
        // a non-zero scalar residual contributes to mixed and second-order
        // parameter terms; squaring only the centered tangent drops those
        // contributions.
        let delta = -r_eval / f_x;
        let delta0 = delta.val();
        let x_polished = T::from_f64(x_star + delta0);
        let second = -T::from_f64(0.5 * f_xx) * delta * delta / f_x;
        let lifted =
            x_polished + (delta - T::from_f64(delta0)) + (second - T::from_f64(second.val()));
        if !lifted.all_lanes_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        Ok(lifted)
    })();
    if result.is_err()
        && let Some((len, mark)) = saved
    {
        crate::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
}

/// Checked implicit-root lift under the descriptive API name used by newer
/// callers.  This additive alias retains the legacy single-evaluation and
/// tape-checkpoint behavior of [`try_ift_lift_1d`].
#[inline(always)]
pub fn try_implicit_root_lift_1d<T: Real, F: FnOnce(T) -> T>(
    x_star: f64,
    residual: F,
    f_x: T,
    f_xx: f64,
) -> Result<T, AdError> {
    try_ift_lift_1d(x_star, residual, f_x, f_xx)
}

#[derive(Debug, Clone)]
pub struct IftSystemSensitivity {
    pub j_theta: DMatrix<f64>,
    pub j_q: DMatrix<f64>,
    pub lu: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    pub lu_t: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl PartialEq for IftSystemSensitivity {
    fn eq(&self, other: &Self) -> bool {
        // LU factors are deterministic caches derived from these Jacobians;
        // compare the source matrices rather than exposing nalgebra's
        // factorization internals to value equality.
        self.j_theta == other.j_theta && self.j_q == other.j_q
    }
}
impl IftSystemSensitivity {
    pub fn new(j_theta: DMatrix<f64>, j_q: DMatrix<f64>) -> Self {
        assert_eq!(j_theta.nrows(), j_theta.ncols(), "J_theta must be square");
        assert_eq!(j_theta.nrows(), j_q.nrows(), "IFT Jacobian row mismatch");
        let lu = j_theta.clone().lu();
        let lu_t = j_theta.transpose().lu();
        Self {
            j_theta,
            j_q,
            lu,
            lu_t,
        }
    }
    pub fn from_matrices(
        j_theta: &[f64],
        rows: usize,
        cols: usize,
        j_q: &[f64],
        q_cols: usize,
    ) -> Self {
        Self::new(
            DMatrix::from_row_slice(rows, cols, j_theta),
            DMatrix::from_row_slice(rows, q_cols, j_q),
        )
    }
    pub fn vjp(&self, pillar_adjoints: &[f64]) -> Vec<f64> {
        assert_eq!(pillar_adjoints.len(), self.j_theta.nrows());
        let b = DVector::from_column_slice(pillar_adjoints);
        // Reuse the factorization cached at construction.  Solving the
        // transposed system through a freshly-built LU both wastes work and
        // can produce different pivoting near singularity.
        let w = self.lu_t.solve(&b).unwrap_or_else(|| {
            self.j_theta
                .transpose()
                .svd(true, true)
                .solve(&b, 1e-12)
                .expect("SVD IFT solve failed")
        });
        (-self.j_q.transpose() * w).iter().copied().collect()
    }
    pub fn jvp(&self, quote_tangents: &[f64]) -> Vec<f64> {
        assert_eq!(quote_tangents.len(), self.j_q.ncols());
        let rhs = -&self.j_q * DVector::from_column_slice(quote_tangents);
        self.lu
            .solve(&rhs)
            .unwrap_or_else(|| {
                self.j_theta
                    .clone()
                    .svd(true, true)
                    .solve(&rhs, 1e-12)
                    .expect("SVD IFT solve failed")
            })
            .iter()
            .copied()
            .collect()
    }
    pub fn jacobian_dtheta_dq(&self) -> DMatrix<f64> {
        let rhs = -self.j_q.clone();
        self.lu.solve(&rhs).unwrap_or_else(|| {
            self.j_theta
                .clone()
                .svd(true, true)
                .solve(&rhs, 1e-12)
                .expect("SVD IFT solve failed")
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PenmanDamodaranResidualIncomeIerpSpec<T: Real = f64> {
    pub initial_book_value: T,
    pub forecast_roe_schedule: Vec<T>,
    pub payout_ratio_schedule: Vec<T>,
    pub terminal_roe: T,
    pub terminal_growth_rate: T,
    pub risk_free_rate: T,
    pub equity_beta: T,
    pub observed_market_price: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanDamodaranResidualIncomeIerpReport<T: Real = f64> {
    pub implied_erp: T,
    pub implied_cost_of_equity: T,
    pub riv_intrinsic_value: T,
    pub ddm_intrinsic_value: T,
    pub riv_ddm_clean_surplus_error: T,
    pub ohlson_juettner_aeg_value: T,
    pub d_ierp_d_market_price: T,
    pub d_ierp_d_risk_free_rate: T,
    pub d_ierp_d_terminal_growth: T,
}
#[derive(Clone, Copy)]
struct Jet<T: Real> {
    v: T,
    dre: T,
    dg: T,
}
fn j_const<T: Real>(v: T) -> Jet<T> {
    Jet {
        v,
        dre: T::zero(),
        dg: T::zero(),
    }
}
fn j_add<T: Real>(a: Jet<T>, b: Jet<T>) -> Jet<T> {
    Jet {
        v: a.v + b.v,
        dre: a.dre + b.dre,
        dg: a.dg + b.dg,
    }
}
fn j_sub<T: Real>(a: Jet<T>, b: Jet<T>) -> Jet<T> {
    Jet {
        v: a.v - b.v,
        dre: a.dre - b.dre,
        dg: a.dg - b.dg,
    }
}
fn j_mul<T: Real>(a: Jet<T>, b: Jet<T>) -> Jet<T> {
    Jet {
        v: a.v * b.v,
        dre: a.dre * b.v + a.v * b.dre,
        dg: a.dg * b.v + a.v * b.dg,
    }
}
fn j_div<T: Real>(a: Jet<T>, b: Jet<T>) -> Jet<T> {
    let q = b.v * b.v;
    Jet {
        v: a.v / b.v,
        dre: (a.dre * b.v - a.v * b.dre) / q,
        dg: (a.dg * b.v - a.v * b.dg) / q,
    }
}
fn j_exp<T: Real>(a: Jet<T>) -> Jet<T> {
    let e = a.v.exp();
    Jet {
        v: e,
        dre: e * a.dre,
        dg: e * a.dg,
    }
}
fn riv_val<T: Real>(s: &PenmanDamodaranResidualIncomeIerpSpec<T>, re: T) -> (T, T, T, T, T) {
    let h = s.forecast_roe_schedule.len().max(1);
    let re_j = Jet {
        v: re,
        dre: T::one(),
        dg: T::zero(),
    };
    let g_j = Jet {
        v: s.terminal_growth_rate,
        dre: T::zero(),
        dg: T::one(),
    };
    let one = j_const(T::one());
    let mut book = j_const(s.initial_book_value);
    let mut riv = j_const(s.initial_book_value);
    let mut ddm = j_const(T::zero());
    let mut aeg_sum = j_const(T::zero());
    let mut eprev = j_const(T::zero());
    let mut dprev = j_const(T::zero());
    let mut e1 = j_const(T::zero());
    let one_plus_re = j_add(one, re_j);
    let ln_one_plus_re = Jet {
        v: one_plus_re.v.ln(),
        dre: one_plus_re.dre / one_plus_re.v,
        dg: one_plus_re.dg / one_plus_re.v,
    };
    let mut df_prev = j_const(T::one());
    for i in 0..h {
        let roe = j_const(
            s.forecast_roe_schedule
                .get(i)
                .copied()
                .unwrap_or(s.terminal_roe),
        );
        let pay = j_const(
            s.payout_ratio_schedule
                .get(i)
                .copied()
                .unwrap_or(T::from_f64(0.5)),
        );
        let e = j_mul(roe, book);
        let d = j_mul(pay, e);
        let ri = j_sub(e, j_mul(re_j, book));
        let df = j_exp(j_mul(
            j_const(T::from_f64(-((i + 1) as f64))),
            ln_one_plus_re,
        ));
        riv = j_add(riv, j_mul(ri, df));
        ddm = j_add(ddm, j_mul(d, df));
        if i == 0 {
            e1 = e;
        } else {
            let g_h = j_sub(j_add(e, j_mul(re_j, dprev)), j_mul(j_add(one, re_j), eprev));
            aeg_sum = j_add(aeg_sum, j_mul(g_h, df_prev));
        }
        book = j_add(book, j_sub(e, d));
        eprev = e;
        dprev = d;
        df_prev = df;
    }
    let e_t = j_mul(j_const(s.terminal_roe), book);
    let d_t = j_sub(e_t, j_mul(g_j, book));
    let ri_t = j_sub(e_t, j_mul(re_j, book));
    let den = j_sub(re_j, g_j);
    let df_h = df_prev;
    let term = j_div(ri_t, den);
    riv = j_add(riv, j_mul(term, df_h));
    ddm = j_add(ddm, j_mul(j_div(d_t, den), df_h));
    let g_h1 = j_sub(
        j_add(e_t, j_mul(re_j, dprev)),
        j_mul(j_add(one, re_j), eprev),
    );
    let term_aeg = j_add(j_mul(g_h1, df_h), j_mul(j_div(j_mul(g_j, ri_t), den), df_h));
    let aeg = j_div(j_add(e1, j_add(aeg_sum, term_aeg)), re_j);
    (riv.v, ddm.v, aeg.v, riv.dre, riv.dg)
}

/// Checked simple-root calibration, with the financial dependence of the
/// cost-of-equity slope retained in the implicit lift.
pub fn try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift<T: Real>(
    s: &PenmanDamodaranResidualIncomeIerpSpec<T>,
) -> Result<PenmanDamodaranResidualIncomeIerpReport<T>, &'static str> {
    let fields = [
        s.initial_book_value,
        s.terminal_roe,
        s.terminal_growth_rate,
        s.risk_free_rate,
        s.equity_beta,
        s.observed_market_price,
    ];
    if fields
        .iter()
        .chain(&s.forecast_roe_schedule)
        .chain(&s.payout_ratio_schedule)
        .any(|x| !x.all_lanes_finite())
        || s.equity_beta.val() == 0.0
        || s.terminal_growth_rate.val() <= -1.0
        || s.initial_book_value.val() <= 0.0
        || s.observed_market_price.val() <= 0.0
        || s.forecast_roe_schedule.len() != s.payout_ratio_schedule.len()
    {
        return Err("invalid or unidentifiable residual-income inputs");
    }
    let scalar = PenmanDamodaranResidualIncomeIerpSpec {
        initial_book_value: s.initial_book_value.val(),
        forecast_roe_schedule: s.forecast_roe_schedule.iter().map(|x| x.val()).collect(),
        payout_ratio_schedule: s.payout_ratio_schedule.iter().map(|x| x.val()).collect(),
        terminal_roe: s.terminal_roe.val(),
        terminal_growth_rate: s.terminal_growth_rate.val(),
        risk_free_rate: s.risk_free_rate.val(),
        equity_beta: s.equity_beta.val(),
        observed_market_price: s.observed_market_price.val(),
    };
    let residual = |r| riv_val(&scalar, r).0 - scalar.observed_market_price;
    let mut lo = scalar.terminal_growth_rate.max(-1.0) + 1e-10;
    let mut hi = (lo + 1.0).max(0.25);
    let flo = residual(lo);
    for _ in 0..64 {
        if residual(hi).is_finite() && residual(hi).is_sign_positive() != flo.is_sign_positive() {
            break;
        }
        hi = 2.0 * hi + 1.0;
    }
    if !flo.is_finite()
        || !residual(hi).is_finite()
        || residual(hi).is_sign_positive() == flo.is_sign_positive()
    {
        return Err("residual-income root is not bracketed");
    }
    for _ in 0..100 {
        let mid = lo + (hi - lo) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        let f = residual(mid);
        if !f.is_finite() {
            return Err("non-finite residual-income residual");
        }
        if f.is_sign_positive() == flo.is_sign_positive() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = lo + (hi - lo) * 0.5;
    let jet_spec = PenmanDamodaranResidualIncomeIerpSpec {
        initial_book_value: crate::Dual2::<1>::from_value(scalar.initial_book_value),
        forecast_roe_schedule: scalar
            .forecast_roe_schedule
            .iter()
            .copied()
            .map(crate::Dual2::from_value)
            .collect(),
        payout_ratio_schedule: scalar
            .payout_ratio_schedule
            .iter()
            .copied()
            .map(crate::Dual2::from_value)
            .collect(),
        terminal_roe: crate::Dual2::from_value(scalar.terminal_roe),
        terminal_growth_rate: crate::Dual2::from_value(scalar.terminal_growth_rate),
        risk_free_rate: crate::Dual2::from_value(scalar.risk_free_rate),
        equity_beta: crate::Dual2::from_value(scalar.equity_beta),
        observed_market_price: crate::Dual2::from_value(scalar.observed_market_price),
    };
    let curvature = riv_val(&jet_spec, crate::Dual2::variable(root, 0)).0.d2[0][0];
    if residual(root).abs() > 1e-10 * scalar.observed_market_price.max(1.0) {
        return Err("residual-income root residual exceeds tolerance");
    }
    let slope = riv_val(s, T::from_f64(root)).3;
    let re = try_ift_lift_1d(
        root,
        |r| riv_val(s, r).0 - s.observed_market_price,
        slope,
        curvature,
    )
    .map_err(|_| "unidentifiable residual-income root")?;
    let erp = (re - s.risk_free_rate) / s.equity_beta;
    let (riv, ddm, aeg, dv, dg) = riv_val(s, re);
    let den = s.equity_beta * dv;
    let report = PenmanDamodaranResidualIncomeIerpReport {
        implied_erp: erp,
        implied_cost_of_equity: re,
        riv_intrinsic_value: riv,
        ddm_intrinsic_value: ddm,
        riv_ddm_clean_surplus_error: (riv - ddm).abs(),
        ohlson_juettner_aeg_value: aeg,
        d_ierp_d_market_price: T::one() / den,
        d_ierp_d_risk_free_rate: -T::one() / s.equity_beta,
        d_ierp_d_terminal_growth: -dg / den,
    };
    if [
        report.implied_erp,
        report.implied_cost_of_equity,
        report.riv_intrinsic_value,
        report.ddm_intrinsic_value,
        report.riv_ddm_clean_surplus_error,
        report.ohlson_juettner_aeg_value,
        report.d_ierp_d_market_price,
        report.d_ierp_d_risk_free_rate,
        report.d_ierp_d_terminal_growth,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        Err("non-finite residual-income valuation")
    } else {
        Ok(report)
    }
}

pub fn solve_penman_damodaran_riv_aeg_and_implied_erp_ift<T: Real>(
    s: &PenmanDamodaranResidualIncomeIerpSpec<T>,
) -> PenmanDamodaranResidualIncomeIerpReport<T> {
    try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(s)
        .expect("invalid residual-income calibration; use the checked sibling")
}
